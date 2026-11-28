"""Tests for BGM beat/drop detection and peak_moment beat-sync planning."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from apex_clipper.beat_sync import analyze_bgm, plan_timeline
from apex_clipper.schemas import HighlightRecord


def create_synthetic_bgm_wav(path: Path, *, bpm: float = 120.0, duration_sec: float = 16.0, sr: int = 22050) -> Path:
    """Create a synthetic kick-drum WAV with a clear energy Drop at 4.0 seconds."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / sr
    y = np.zeros(n, dtype=np.float32)

    period = 60.0 / bpm
    beat_idx = 0
    bt = 0.0
    while bt < duration_sec - 0.15:
        start_i = int(round(bt * sr))
        kick_len = int(round(0.12 * sr))
        end_i = min(n, start_i + kick_len)
        kt = np.arange(end_i - start_i, dtype=np.float32) / sr

        # Quiet intro before 4.0s, loud drop from 4.0s onward
        amp = 0.20 if bt < 3.9 else (0.95 if beat_idx % 4 == 0 else 0.70)
        freq = 130.0 * np.exp(-kt * 18.0) + 45.0
        kick = amp * np.sin(2.0 * np.pi * freq * kt) * np.exp(-kt * 22.0)
        y[start_i:end_i] += kick
        bt += period
        beat_idx += 1

    y = np.clip(y, -0.98, 0.98)
    pcm16 = (y * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return path


def test_analyze_bgm_and_plan_timeline(tmp_path: Path) -> None:
    bgm = create_synthetic_bgm_wav(tmp_path / "beat_120.wav", bpm=120.0, duration_sec=16.0)
    grid = analyze_bgm(bgm)

    assert grid.duration_sec >= 15.5
    assert 112.0 <= grid.bpm <= 128.0
    assert len(grid.beats) >= 16
    assert len(grid.strong_beats) >= 4
    # Drop should be detected near 4.0s (within ~2.5s tolerance)
    assert 2.0 <= grid.drop_time_sec <= 7.0

    recs = [
        HighlightRecord(
            id=1,
            source_video="dummy_match.mp4",
            video_name="dummy_match.mp4",
            start_sec=10.0,
            end_sec=16.0,
            peak_moment_sec=13.5,
            duration_sec=6.0,
            score=9.2,
            category="灭队_残局",
            knock_count=3,
            is_squad_wipe=True,
            hook_caption="开场1v3",
        ),
        HighlightRecord(
            id=2,
            source_video="dummy_match.mp4",
            video_name="dummy_match.mp4",
            start_sec=40.0,
            end_sec=46.0,
            peak_moment_sec=43.8,
            duration_sec=6.0,
            score=8.5,
            category="一梭子锁死",
            knock_count=2,
            hook_caption="一梭子融化",
        ),
    ]

    planned, bgm_start = plan_timeline(recs, beat_grid=grid, align_drop=True)
    assert len(planned) == 2
    assert bgm_start >= 0.0
    # Contiguous, non-overlapping timeline
    assert planned[0].timeline_start_sec == 0.0
    assert abs(planned[1].timeline_start_sec - planned[0].timeline_end_sec) < 0.01
    # Every clip's peak aligned onto a beat
    assert planned[0].aligned_beat_sec is not None
    assert abs(planned[0].beat_offset_ms) < 5.0
