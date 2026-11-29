"""Experimental hybrid local coarse candidate proposer (low-res visual + high-res HUD ROI + audio)
and A/B comparison harness against the baseline cloud coarse scanner."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import subprocess
from typing import Any, Optional

import numpy as np
from scipy import signal

from .ffmpeg_utils import VideoMetadata, decode_audio_mono_pcm, ensure_ffmpeg_available, probe_video
from .scanner import MergedInterval, merge_candidate_intervals


@dataclass
class HybridCoarseProposal:
    video_path: Path
    duration_sec: float
    audio_candidates: list[tuple[float, float, str, str]] = field(default_factory=list)
    hud_candidates: list[tuple[float, float, str, str]] = field(default_factory=list)
    visual_candidates: list[tuple[float, float, str, str]] = field(default_factory=list)
    merged_intervals: list[MergedInterval] = field(default_factory=list)

    def union_raw(self) -> list[tuple[float, float, str, str]]:
        return [*self.audio_candidates, *self.hud_candidates, *self.visual_candidates]


def _extract_gray_frames(
    video_path: Path,
    vf_filter: str,
    width: int,
    height: int,
) -> np.ndarray:
    """Decode video stream through FFmpeg filter graph directly to (N, H, W) uint8 grayscale array."""
    ensure_ffmpeg_available()
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path.resolve()),
        "-vf",
        vf_filter,
        "-pix_fmt",
        "gray",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")[-300:]
        raise RuntimeError(f"FFmpeg 帧特征提取失败: {err}")
    frame_size = width * height
    if frame_size <= 0 or len(proc.stdout) < frame_size:
        return np.zeros((0, height, width), dtype=np.uint8)
    n_frames = len(proc.stdout) // frame_size
    buf = np.frombuffer(proc.stdout[: n_frames * frame_size], dtype=np.uint8)
    return buf.reshape((n_frames, height, width))


def _adaptive_peak_times(
    series: np.ndarray,
    fps: float,
    *,
    mad_multiplier: float = 3.2,
    min_abs: float = 2.0,
    min_distance_sec: float = 5.0,
    max_peaks_per_minute: float = 4.0,
) -> list[float]:
    if series.size < 2 or fps <= 0:
        return []
    med = float(np.median(series))
    mad = float(np.median(np.abs(series - med))) * 1.4826
    thresh = max(min_abs, med + mad_multiplier * max(mad, 1e-4))
    min_dist = max(1, int(round(min_distance_sec * fps)))
    peaks, _ = signal.find_peaks(series, height=thresh, distance=min_dist)
    if peaks.size == 0:
        return []
    duration_min = max(0.25, series.size / (fps * 60.0))
    cap = max(1, int(round(duration_min * max_peaks_per_minute)))
    if peaks.size > cap:
        top_idx = np.argsort(series[peaks])[::-1][:cap]
        peaks = np.sort(peaks[top_idx])
    return [round(float(p) / fps, 2) for p in peaks]


def detect_audio_change_candidates(
    video_path: Path,
    duration_sec: float,
    *,
    sample_rate: int = 8000,
    mad_multiplier: float = 3.0,
) -> list[tuple[float, float, str, str]]:
    """Detect gunfight / shield-crack / callout audio bursts from mono PCM."""
    try:
        samples = decode_audio_mono_pcm(video_path, sample_rate=sample_rate)
    except RuntimeError:
        return []
    if samples.size < sample_rate:
        return []
    hop = max(1, sample_rate // 2)  # 2 Hz envelope
    n_bins = samples.size // hop
    if n_bins < 3:
        return []
    frames = samples[: n_bins * hop].reshape((n_bins, hop))
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    # Positive energy onset (captures sudden gunshots / cracks over steady ambient sound)
    onset = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    score = 0.5 * rms + 0.5 * onset
    peak_times = _adaptive_peak_times(
        score,
        fps=sample_rate / float(hop),
        mad_multiplier=mad_multiplier,
        min_abs=0.015,
        min_distance_sec=6.0,
        max_peaks_per_minute=3.5,
    )
    return [
        (max(0.0, t - 4.0), min(duration_sec, t + 4.0), "音频变化候选", "medium")
        for t in peak_times
    ]


def detect_hud_roi_candidates(
    video_path: Path,
    duration_sec: float,
    *,
    hud_fps: float = 2.0,
    mad_multiplier: float = 3.0,
) -> list[tuple[float, float, str, str]]:
    """
    Detect crisp native-resolution HUD counter / knock-banner transitions:
    1) Top-right personal kills/damage HUD crop
    2) Lower-center knock/elimination banner crop
    """
    out: list[tuple[float, float, str, str]] = []
    roi_specs = [
        ("top_right_hud", "crop=iw*0.18:ih*0.10:iw*0.81:ih*0.02", "高清HUD右上角计数变化", "high"),
        ("knock_banner", "crop=iw*0.32:ih*0.14:iw*0.34:ih*0.58", "高清HUD击倒横幅变化", "high"),
    ]
    w, h = 160, 48
    for _, crop_expr, label, priority in roi_specs:
        vf = f"fps={hud_fps},{crop_expr},scale={w}:{h}"
        frames = _extract_gray_frames(video_path, vf, w, h)
        if frames.shape[0] < 3:
            continue
        diffs = np.mean(np.abs(np.diff(frames.astype(np.float32), axis=0)), axis=(1, 2))
        peak_times = _adaptive_peak_times(
            diffs,
            fps=hud_fps,
            mad_multiplier=mad_multiplier,
            min_abs=3.0,
            min_distance_sec=5.0,
            max_peaks_per_minute=3.0,
        )
        for t in peak_times:
            out.append((max(0.0, t - 5.0), min(duration_sec, t + 3.0), label, priority))
    return out


def detect_lowres_visual_candidates(
    video_path: Path,
    duration_sec: float,
    *,
    visual_fps: float = 1.5,
    mad_multiplier: float = 3.2,
) -> list[tuple[float, float, str, str]]:
    """Detect low-resolution full-frame visual action spikes (catches non-kill movement / close fights)."""
    w, h = 160, 90
    vf = f"fps={visual_fps},scale={w}:{h}"
    frames = _extract_gray_frames(video_path, vf, w, h)
    if frames.shape[0] < 3:
        return []
    # Emphasize center-screen combat/movement intensity
    diffs = np.abs(np.diff(frames.astype(np.float32), axis=0))
    full_energy = np.mean(diffs, axis=(1, 2))
    center = diffs[:, 18:72, 32:128]
    center_energy = np.mean(center, axis=(1, 2))
    score = 0.4 * full_energy + 0.6 * center_energy
    peak_times = _adaptive_peak_times(
        score,
        fps=visual_fps,
        mad_multiplier=mad_multiplier,
        min_abs=5.0,
        min_distance_sec=8.0,
        max_peaks_per_minute=2.5,
    )
    return [
        (max(0.0, t - 4.0), min(duration_sec, t + 4.0), "低清全画面动态候选", "low")
        for t in peak_times
    ]


def propose_hybrid_candidates(
    video_path: str | Path,
    *,
    meta: Optional[VideoMetadata] = None,
    pad_before: float = 5.0,
    pad_after: float = 4.0,
    merge_gap: float = 10.0,
    max_interval_sec: float = 75.0,
    hud_fps: float = 2.0,
    visual_fps: float = 1.5,
) -> HybridCoarseProposal:
    """Propose union of low-res full-frame, high-res HUD ROI, and audio change candidates."""
    vp = Path(video_path).resolve()
    vmeta = meta or probe_video(vp)
    dur = vmeta.duration_sec

    audio_cands = detect_audio_change_candidates(vp, dur) if vmeta.has_audio else []
    hud_cands = detect_hud_roi_candidates(vp, dur, hud_fps=hud_fps)
    visual_cands = detect_lowres_visual_candidates(vp, dur, visual_fps=visual_fps)

    proposal = HybridCoarseProposal(
        video_path=vp,
        duration_sec=dur,
        audio_candidates=audio_cands,
        hud_candidates=hud_cands,
        visual_candidates=visual_cands,
    )
    proposal.merged_intervals = merge_candidate_intervals(
        proposal.union_raw(),
        video_duration_sec=dur,
        pad_before=pad_before,
        pad_after=pad_after,
        merge_gap=merge_gap,
        max_interval_sec=max_interval_sec,
    )
    return proposal


# ---------- A/B Evaluation Harness: Cloud Coarse vs Hybrid Coarse ----------


def evaluate_strategy_metrics(
    *,
    strategy_name: str,
    ground_truth_cases: list[dict[str, Any]],
    candidate_windows_by_video: dict[str, list[tuple[float, float]]],
    predicted_events_by_video: dict[str, list[dict[str, Any]]],
    video_durations_sec: dict[str, float],
    uploaded_bytes_total: int,
    time_tolerance_sec: float = 2.5,
    review_sec_per_candidate: float = 4.0,
    review_sec_per_uncertain: float = 9.0,
) -> dict[str, Any]:
    """
    Evaluate one coarse-to-fine strategy on annotated benchmark videos across:
    - normal single-kill recall
    - teammate knock misattribution rate
    - upload traffic (MB per hour of VOD)
    - estimated human review time per match (minutes)
    - scenario coverage breakdown (quiet_single_kill / finish / teammate_steal / no_kill_movement)
    """
    total_vod_hours = max(1e-6, sum(video_durations_sec.values()) / 3600.0)
    match_count = max(1, len(video_durations_sec))

    single_kill_total = 0
    single_kill_found = 0
    teammate_total = 0
    teammate_misattributed = 0
    scenarios: dict[str, dict[str, int]] = {}

    for gt in ground_truth_cases:
        v_key = str(gt["video_hash"])
        peak = float(gt["peak_sec"])
        scenario = str(gt.get("scenario") or gt.get("case_type") or "other")
        exp_attr = str(gt.get("expected_attribution") or "").lower()
        sc = scenarios.setdefault(scenario, {"total": 0, "window_covered": 0, "passed": 0})
        sc["total"] += 1

        wins = candidate_windows_by_video.get(v_key, [])
        covered = any(a - 0.5 <= peak <= b + 0.5 for a, b in wins)
        if covered:
            sc["window_covered"] += 1

        preds = [
            ev
            for ev in predicted_events_by_video.get(v_key, [])
            if abs(float(ev["event_time_sec"]) - peak) <= time_tolerance_sec
        ]
        has_player_pred = any(ev.get("attribution") == "player" for ev in preds)

        if exp_attr == "player":
            single_kill_total += 1
            if has_player_pred or (scenario == "no_kill_movement" and covered):
                single_kill_found += 1
                sc["passed"] += 1
        elif exp_attr in {"teammate", "none"}:
            teammate_total += 1
            if has_player_pred:
                teammate_misattributed += 1
            else:
                sc["passed"] += 1
        else:
            if covered:
                sc["passed"] += 1

    total_windows = sum(len(ws) for ws in candidate_windows_by_video.values())
    total_uncertain = sum(
        sum(1 for ev in evs if ev.get("attribution") == "uncertain")
        for evs in predicted_events_by_video.values()
    )
    est_review_sec = total_windows * review_sec_per_candidate + total_uncertain * review_sec_per_uncertain

    return {
        "strategy": strategy_name,
        "matches": len(video_durations_sec),
        "total_vod_minutes": round(sum(video_durations_sec.values()) / 60.0, 2),
        "candidate_windows": total_windows,
        "uncertain_events": total_uncertain,
        "single_kill_total": single_kill_total,
        "single_kill_found": single_kill_found,
        "single_kill_recall": round(single_kill_found / single_kill_total, 4) if single_kill_total else 1.0,
        "teammate_total": teammate_total,
        "teammate_misattributed": teammate_misattributed,
        "teammate_misattribution_rate": (
            round(teammate_misattributed / teammate_total, 4) if teammate_total else 0.0
        ),
        "uploaded_mb": round(uploaded_bytes_total / (1024 * 1024), 3),
        "upload_mb_per_hour": round((uploaded_bytes_total / (1024 * 1024)) / total_vod_hours, 2),
        "est_review_minutes_per_match": round((est_review_sec / 60.0) / match_count, 2),
        "by_scenario": scenarios,
    }


def compare_coarse_strategies(
    cloud_metrics: dict[str, Any],
    hybrid_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Produce a structured A/B comparison and default-mode recommendation."""
    recall_delta = round(hybrid_metrics["single_kill_recall"] - cloud_metrics["single_kill_recall"], 4)
    misattr_delta = round(
        hybrid_metrics["teammate_misattribution_rate"] - cloud_metrics["teammate_misattribution_rate"],
        4,
    )
    upload_saving_pct = (
        round(
            100.0 * (cloud_metrics["upload_mb_per_hour"] - hybrid_metrics["upload_mb_per_hour"])
            / max(1e-6, cloud_metrics["upload_mb_per_hour"]),
            2,
        )
        if cloud_metrics["upload_mb_per_hour"] > 0
        else 0.0
    )
    review_delta_min = round(
        hybrid_metrics["est_review_minutes_per_match"] - cloud_metrics["est_review_minutes_per_match"],
        2,
    )

    recommend_hybrid = (
        recall_delta >= -0.03
        and misattr_delta <= 0.02
        and upload_saving_pct >= 20.0
        and review_delta_min <= 1.5
    )
    return {
        "cloud": cloud_metrics,
        "hybrid": hybrid_metrics,
        "delta": {
            "single_kill_recall_delta": recall_delta,
            "teammate_misattribution_delta": misattr_delta,
            "upload_saving_pct": upload_saving_pct,
            "review_minutes_per_match_delta": review_delta_min,
        },
        "recommended_default": "hybrid" if recommend_hybrid else "cloud",
        "rationale": (
            "混合粗扫在召回率和误归率达标的同时显著降低了上行流量，可考虑切换为默认"
            if recommend_hybrid
            else "保留整局云端粗扫为默认模式（混合粗扫尚未在召回/误归/审核耗时与流量间达到全面优势）"
        ),
    }


def benchmark_local_hybrid_against_db(
    db,
    cases_bundle_or_path: dict[str, Any] | str | Path,
) -> dict[str, Any]:
    """
    Offline comparison helper: compares stored cloud coarse windows in SQLite against fresh
    local hybrid proposals on the annotated videos referenced in a bad-cases export JSON.
    """
    bundle = (
        json.loads(Path(cases_bundle_or_path).read_text(encoding="utf-8"))
        if isinstance(cases_bundle_or_path, (str, Path))
        else cases_bundle_or_path
    )
    cases = bundle.get("cases", [])
    gt_rows: list[dict[str, Any]] = []
    video_paths: dict[str, Path] = {}
    video_durations: dict[str, float] = {}
    cloud_windows: dict[str, list[tuple[float, float]]] = {}
    hybrid_windows: dict[str, list[tuple[float, float]]] = {}
    cloud_events: dict[str, list[dict[str, Any]]] = {}
    hybrid_events: dict[str, list[dict[str, Any]]] = {}

    with db._connect() as conn:
        for c in cases:
            vh = str(c["video_hash"])
            src = Path(c.get("source_video") or "")
            if src.exists():
                video_paths[vh] = src
            gt_rows.append(
                {
                    "video_hash": vh,
                    "peak_sec": float(c["source_range"]["peak_sec"]),
                    "scenario": c["human_expected"].get("case_type") or "other",
                    "expected_attribution": c["human_expected"].get("attribution") or "",
                }
            )
            if vh not in video_durations:
                v_row = conn.execute(
                    "SELECT id, duration_sec FROM source_videos WHERE file_hash = ? LIMIT 1",
                    (vh,),
                ).fetchone()
                if v_row is not None:
                    vid = int(v_row["id"])
                    video_durations[vh] = float(v_row["duration_sec"])
                    cloud_windows[vh] = [
                        (float(r["start"]), float(r["end"]))
                        for r in conn.execute(
                            "SELECT start, end FROM review_windows WHERE video_id = ? ORDER BY start",
                            (vid,),
                        )
                    ]
                    evs = [
                        {"event_time_sec": float(r["event_time_sec"]), "attribution": r["attribution"]}
                        for r in conn.execute(
                            "SELECT event_time_sec, attribution FROM window_events WHERE video_id = ?",
                            (vid,),
                        )
                    ]
                    cloud_events[vh] = evs
                elif src.exists():
                    video_durations[vh] = probe_video(src).duration_sec
                    cloud_windows[vh] = []
                    cloud_events[vh] = []

        # Estimate upload bytes for cloud vs hybrid (fine-only bytes proportional to total window duration)
        cloud_up = int(
            conn.execute(
                "SELECT COALESCE(SUM(bytes_uploaded), 0) FROM scan_uploads"
            ).fetchone()[0]
        )

    for vh, vp in video_paths.items():
        proposal = propose_hybrid_candidates(vp)
        hybrid_windows[vh] = [(iv.start_sec, iv.end_sec) for iv in proposal.merged_intervals]
        # Events that fall inside hybrid windows would be seen by Stage 2 fine model
        hybrid_events[vh] = [
            ev
            for ev in cloud_events.get(vh, [])
            if any(a - 0.5 <= ev["event_time_sec"] <= b + 0.5 for a, b in hybrid_windows[vh])
        ]

    # Estimate bytes (~0.35 MB/s for fine 1080p/6fps, ~0.045 MB/s for coarse 480p/1.5fps)
    cloud_win_sec = sum(b - a for ws in cloud_windows.values() for a, b in ws)
    hybrid_win_sec = sum(b - a for ws in hybrid_windows.values() for a, b in ws)
    total_vod_sec = sum(video_durations.values())
    est_cloud_bytes = cloud_up if cloud_up > 0 else int((total_vod_sec * 0.045 + cloud_win_sec * 0.35) * 1024 * 1024)
    est_hybrid_bytes = int((hybrid_win_sec * 0.35) * 1024 * 1024)

    cloud_m = evaluate_strategy_metrics(
        strategy_name="cloud",
        ground_truth_cases=gt_rows,
        candidate_windows_by_video=cloud_windows,
        predicted_events_by_video=cloud_events,
        video_durations_sec=video_durations,
        uploaded_bytes_total=est_cloud_bytes,
    )
    hybrid_m = evaluate_strategy_metrics(
        strategy_name="hybrid",
        ground_truth_cases=gt_rows,
        candidate_windows_by_video=hybrid_windows,
        predicted_events_by_video=hybrid_events,
        video_durations_sec=video_durations,
        uploaded_bytes_total=est_hybrid_bytes,
    )
    return compare_coarse_strategies(cloud_m, hybrid_m)
