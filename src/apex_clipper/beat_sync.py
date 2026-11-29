"""BGM beat & drop detection + Apex peak_moment timeline alignment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import signal

from .ffmpeg_utils import decode_audio_mono_pcm, probe_video
from .schemas import HighlightRecord


@dataclass
class BeatGrid:
    bgm_path: Path
    duration_sec: float
    bpm: float
    beats: list[float]
    strong_beats: list[float]
    drop_time_sec: float
    engine: str


@dataclass
class PlannedClip:
    record: HighlightRecord
    source_start_sec: float
    source_end_sec: float
    timeline_start_sec: float
    timeline_end_sec: float
    timeline_peak_sec: float
    aligned_beat_sec: Optional[float] = None
    beat_offset_ms: float = 0.0

    @property
    def duration_sec(self) -> float:
        return max(0.2, self.source_end_sec - self.source_start_sec)


def _detect_beats_scipy(samples: np.ndarray, sr: int) -> tuple[float, list[float], list[float], float]:
    """Pure numpy/scipy spectral-flux onset + autocorrelation tempo & beat tracker (Python 3.14 safe)."""
    duration = len(samples) / float(sr)
    if duration < 1.0 or samples.size == 0:
        return 120.0, [], [], 0.0

    nperseg = 1024
    hop = 512
    freqs, times, zxx = signal.stft(samples, fs=sr, nperseg=nperseg, noverlap=nperseg - hop)
    mag = np.abs(zxx)

    # Weight kick/bass (35-220Hz) and percussion/snare (220-4000Hz)
    bass_mask = (freqs >= 35) & (freqs <= 220)
    mid_mask = (freqs > 220) & (freqs <= 4000)

    log_mag = np.log1p(10.0 * mag)
    diff = np.maximum(0.0, np.diff(log_mag, axis=1, prepend=log_mag[:, :1]))
    flux_bass = diff[bass_mask].mean(axis=0) if np.any(bass_mask) else np.zeros(mag.shape[1])
    flux_mid = diff[mid_mask].mean(axis=0) if np.any(mid_mask) else np.zeros(mag.shape[1])
    onset_env = 0.65 * flux_bass + 0.35 * flux_mid

    # Normalize & remove DC
    if onset_env.std() > 1e-8:
        onset_env = (onset_env - onset_env.mean()) / onset_env.std()
    onset_env = np.maximum(0.0, onset_env)

    fps = sr / float(hop)

    # Estimate BPM via autocorrelation between 75 and 185 BPM
    min_lag = max(1, int(round(fps * 60.0 / 185.0)))
    max_lag = min(len(onset_env) - 1, int(round(fps * 60.0 / 75.0)))
    bpm = 120.0
    if max_lag > min_lag + 2:
        ac = signal.correlate(onset_env, onset_env, mode="full")[len(onset_env) - 1 :]
        search = ac[min_lag : max_lag + 1]
        best_lag = min_lag + int(np.argmax(search))
        bpm = float(60.0 * fps / best_lag)

    beat_period_frames = max(2, int(round(fps * 60.0 / bpm)))
    min_dist = max(1, int(round(beat_period_frames * 0.65)))
    prom = max(0.35, float(np.percentile(onset_env, 75)) * 0.45)

    peaks, props = signal.find_peaks(onset_env, distance=min_dist, prominence=prom)
    if len(peaks) < 3:
        # Fallback uniform grid if track is ambient/low-percussion
        step = 60.0 / bpm
        beats = [round(t, 3) for t in np.arange(0.0, duration, step)]
        strong_beats = beats[::4] if len(beats) >= 4 else beats
        return round(bpm, 1), beats, strong_beats, beats[0] if beats else 0.0

    beats = [round(float(times[p]), 3) for p in peaks]
    peak_heights = onset_env[peaks]

    # Pick strong beats: every 4th beat anchored on the loudest onset in the first 4 beats
    phase = int(np.argmax(peak_heights[: min(4, len(peak_heights))]))
    strong_beats = [beats[i] for i in range(phase, len(beats), 4)]
    if len(strong_beats) < 4:
        # Also include top 35% strongest onset beats
        thresh = float(np.percentile(peak_heights, 65))
        strong_beats = sorted(set(strong_beats + [beats[i] for i, h in enumerate(peak_heights) if h >= thresh]))

    # Estimate main Drop: biggest positive jump in 2-second RMS energy within 5%..60% of song
    win = max(1, int(round(2.0 * sr)))
    hop_e = max(1, int(round(0.25 * sr)))
    energies = []
    e_times = []
    for i in range(0, max(1, len(samples) - win), hop_e):
        seg = samples[i : i + win]
        energies.append(float(np.sqrt(np.mean(seg * seg))))
        e_times.append(i / float(sr))
    drop_time = strong_beats[0] if strong_beats else 0.0
    if len(energies) >= 6:
        e_arr = np.array(energies)
        # Positive jump comparing next 2s to previous 2s
        jump = np.zeros_like(e_arr)
        for i in range(2, len(e_arr) - 2):
            jump[i] = e_arr[i + 1] - e_arr[i - 2]
        lo = int(len(e_arr) * 0.05)
        hi = max(lo + 1, int(len(e_arr) * 0.60))
        drop_idx = lo + int(np.argmax(jump[lo:hi]))
        raw_drop = e_times[drop_idx]
        if strong_beats:
            drop_time = min(strong_beats, key=lambda b: abs(b - raw_drop))
        else:
            drop_time = round(raw_drop, 3)

    return round(bpm, 1), beats, strong_beats, round(float(drop_time), 3)


def analyze_bgm(bgm_path: str | Path) -> BeatGrid:
    """Analyze a BGM track to extract BPM, beat grid, strong beats, and estimated Drop."""
    path = Path(bgm_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"BGM 文件不存在: {path}")

    sr = 22050
    samples = decode_audio_mono_pcm(path, sample_rate=sr)
    duration_sec = round(len(samples) / float(sr), 3)

    try:
        import librosa  # type: ignore

        onset_env = librosa.onset.onset_strength(y=samples, sr=sr)
        tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
        bpm = float(np.atleast_1d(tempo)[0]) if np.size(tempo) else 120.0
        beat_times = [round(float(t), 3) for t in librosa.frames_to_time(beat_frames, sr=sr)]
        beat_strengths = [float(onset_env[min(len(onset_env) - 1, f)]) for f in beat_frames]
        if beat_times:
            phase = int(np.argmax(beat_strengths[: min(4, len(beat_strengths))]))
            strong_beats = [beat_times[i] for i in range(phase, len(beat_times), 4)]
        else:
            strong_beats = []

        # Drop detection via RMS energy jump
        rms = librosa.feature.rms(y=samples, frame_length=2048, hop_length=512)[0]
        rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=512)
        lo = int(len(rms) * 0.05)
        hi = max(lo + 1, int(len(rms) * 0.60))
        step = max(1, int(round(1.5 * sr / 512)))
        jumps = np.array([rms[min(len(rms) - 1, i + step)] - rms[max(0, i - step)] for i in range(len(rms))])
        raw_drop = float(rms_times[lo + int(np.argmax(jumps[lo:hi]))]) if hi > lo else 0.0
        drop_time = min(strong_beats, key=lambda b: abs(b - raw_drop)) if strong_beats else round(raw_drop, 3)

        return BeatGrid(
            bgm_path=path,
            duration_sec=duration_sec,
            bpm=round(bpm, 1),
            beats=beat_times,
            strong_beats=strong_beats,
            drop_time_sec=round(float(drop_time), 3),
            engine="librosa",
        )
    except ImportError:
        bpm, beats, strong_beats, drop_time = _detect_beats_scipy(samples, sr)
        return BeatGrid(
            bgm_path=path,
            duration_sec=duration_sec,
            bpm=bpm,
            beats=beats,
            strong_beats=strong_beats,
            drop_time_sec=drop_time,
            engine="scipy_spectral_flux",
        )


def arrange_for_montage(records: list[HighlightRecord], preserve_order: bool = False) -> list[HighlightRecord]:
    """Arrange highlights for a montage arc: strongest hook first, high energy middle, strong closer."""
    if preserve_order or len(records) <= 2:
        return list(records)

    ranked = sorted(records, key=lambda r: (r.score, r.knock_count, int(r.is_squad_wipe)), reverse=True)
    # Best clip opens (or lands on drop), second-best closes, rest flow in descending energy
    opener = ranked[0]
    closer = ranked[1]
    middle = ranked[2:]
    return [opener, *middle, closer]


def plan_timeline(
    records: list[HighlightRecord],
    *,
    beat_grid: Optional[BeatGrid] = None,
    align_drop: bool = True,
    preserve_order: bool = False,
    max_shift_sec: float = 2.0,
    lock_bounds: bool = False,
) -> tuple[list[PlannedClip], float]:
    """
    Build a contiguous montage timeline and optionally snap every clip's peak_moment
    onto the nearest BGM beat/strong beat.

    Returns:
        (planned_clips, bgm_start_sec)
    """
    if not records:
        return [], 0.0

    ordered = arrange_for_montage(records, preserve_order=preserve_order)

    # Probe source durations once to clamp safely when adjusting lead-in / tail
    src_durations: dict[str, float] = {}
    for rec in ordered:
        if rec.source_video not in src_durations:
            p = Path(rec.source_video)
            if p.exists():
                try:
                    src_durations[rec.source_video] = probe_video(p).duration_sec
                except Exception:
                    src_durations[rec.source_video] = rec.end_sec + 5.0
            else:
                src_durations[rec.source_video] = rec.end_sec + 5.0

    bgm_start_sec = 0.0
    if beat_grid and align_drop and beat_grid.drop_time_sec > 2.0:
        first_lead = max(1.0, ordered[0].peak_moment_sec - ordered[0].start_sec)
        # Start BGM so the opener's peak lands directly on the Drop!
        bgm_start_sec = max(0.0, round(beat_grid.drop_time_sec - first_lead, 3))

    # Build shifted beat timeline relative to bgm_start_sec
    shifted_strong: list[float] = []
    shifted_all: list[float] = []
    if beat_grid and beat_grid.duration_sec > 1.0:
        # Repeat beat grid up to 3x in case montage is longer than a single BGM loop
        for loop_idx in range(3):
            offset = loop_idx * beat_grid.duration_sec - bgm_start_sec
            for b in beat_grid.strong_beats:
                t = b + offset
                if t >= 0.3:
                    shifted_strong.append(round(t, 3))
            for b in beat_grid.beats:
                t = b + offset
                if t >= 0.3:
                    shifted_all.append(round(t, 3))
        shifted_strong.sort()
        shifted_all.sort()

    planned: list[PlannedClip] = []
    cursor = 0.0

    for rec in ordered:
        src_dur = src_durations.get(rec.source_video, rec.end_sec)
        src_start = max(0.0, min(rec.start_sec, src_dur - 0.5))
        src_end = max(src_start + 0.5, min(rec.end_sec, src_dur))
        peak = max(src_start, min(src_end, rec.peak_moment_sec))

        lead_in = peak - src_start
        tail = src_end - peak
        aligned_beat: Optional[float] = None
        beat_offset_ms = 0.0

        if not lock_bounds and (shifted_strong or shifted_all):
            natural_peak = cursor + lead_in
            # Prefer a strong beat within max_shift_sec; fallback to any beat
            pool = shifted_strong if shifted_strong else shifted_all
            valid_strong = [b for b in pool if (cursor + 0.8) <= b and abs(b - natural_peak) <= max_shift_sec]
            if not valid_strong and shifted_all:
                valid_strong = [b for b in shifted_all if (cursor + 0.8) <= b and abs(b - natural_peak) <= max_shift_sec]

            if valid_strong:
                target_beat = min(valid_strong, key=lambda b: abs(b - natural_peak))
                desired_lead = target_beat - cursor
                candidate_start = peak - desired_lead
                if 0.0 <= candidate_start <= peak - 0.5:
                    src_start = round(candidate_start, 3)
                    lead_in = peak - src_start
                    aligned_beat = target_beat
                    beat_offset_ms = round((cursor + lead_in - target_beat) * 1000.0, 1)

            # Optionally nudge cut-out slightly to end on a beat if close (<= 0.4s)
            natural_end = cursor + lead_in + tail
            if shifted_all:
                nearest_end = min(shifted_all, key=lambda b: abs(b - natural_end))
                if abs(nearest_end - natural_end) <= 0.40:
                    desired_tail = nearest_end - (cursor + lead_in)
                    candidate_end = peak + desired_tail
                    if peak + 0.6 <= candidate_end <= src_dur:
                        src_end = round(candidate_end, 3)

        dur = max(0.5, src_end - src_start)
        tl_start = round(cursor, 3)
        tl_end = round(cursor + dur, 3)
        tl_peak = round(cursor + (peak - src_start), 3)

        planned.append(
            PlannedClip(
                record=rec,
                source_start_sec=round(src_start, 3),
                source_end_sec=round(src_end, 3),
                timeline_start_sec=tl_start,
                timeline_end_sec=tl_end,
                timeline_peak_sec=tl_peak,
                aligned_beat_sec=aligned_beat,
                beat_offset_ms=beat_offset_ms,
            )
        )
        cursor = tl_end

    return planned, bgm_start_sec
