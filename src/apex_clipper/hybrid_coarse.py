"""Experimental hybrid local coarse candidate proposer (low-res visual + high-res HUD ROI + audio)
and A/B comparison harness against the baseline cloud coarse scanner."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import subprocess
from typing import Any, Callable, Optional

import numpy as np
from scipy import signal

from .attribution import evaluate_fine_result
from .config import AppConfig
from .ffmpeg_utils import (
    VideoMetadata,
    compute_fast_file_hash,
    cut_fine_proxy,
    decode_audio_mono_pcm,
    ensure_ffmpeg_available,
    probe_video,
)
from .gemini_client import GeminiVideoAnalyzer
from .intervals import MergedInterval, merge_candidate_intervals
from .prompts import FINE_SYSTEM_PROMPT, build_fine_user_prompt
from .schemas import FineScanResult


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
    upload_source: str = "measured",
    measured_upload_bytes: Optional[int] = None,
    estimated_upload_bytes: Optional[int] = None,
    upload_breakdown: Optional[dict[str, Any]] = None,
    time_tolerance_sec: float = 2.5,
    review_sec_per_candidate: float = 4.0,
    review_sec_per_uncertain: float = 9.0,
) -> dict[str, Any]:
    """
    Evaluate one coarse-to-fine strategy on annotated benchmark videos across:
    - normal single-kill recall
    - teammate knock misattribution rate
    - upload traffic (MB per hour of VOD, explicitly tagged measured vs estimated)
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
        elif exp_attr == "none":
            teammate_total += 1
            if preds:
                teammate_misattributed += 1
            else:
                sc["passed"] += 1
        elif exp_attr == "teammate":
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
        "upload_source": upload_source,
        "uploaded_mb": round(uploaded_bytes_total / (1024 * 1024), 3),
        "measured_upload_mb": (
            round(measured_upload_bytes / (1024 * 1024), 3) if measured_upload_bytes is not None else None
        ),
        "estimated_upload_mb": (
            round(estimated_upload_bytes / (1024 * 1024), 3) if estimated_upload_bytes is not None else None
        ),
        "upload_breakdown": upload_breakdown,
        "upload_mb_per_hour": round((uploaded_bytes_total / (1024 * 1024)) / total_vod_hours, 2),
        "est_review_minutes_per_match": round((est_review_sec / 60.0) / match_count, 2),
        "by_scenario": scenarios,
    }


def evaluate_window_coverage(
    *,
    strategy_name: str,
    ground_truth_cases: list[dict[str, Any]],
    candidate_windows_by_video: dict[str, list[tuple[float, float]]],
    video_durations_sec: dict[str, float],
    uploaded_bytes_total: int,
    upload_source: str,
    measured_upload_bytes: Optional[int] = None,
    estimated_upload_bytes: Optional[int] = None,
    upload_breakdown: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Offline stage-1 evaluation: compares annotated-point window coverage without faking fine-stage recall."""
    total_vod_hours = max(1e-6, sum(video_durations_sec.values()) / 3600.0)
    match_count = max(1, len(video_durations_sec))
    player_total = 0
    player_covered = 0
    covered_case_ids: list[Any] = []
    scenarios: dict[str, dict[str, int]] = {}

    for idx, gt in enumerate(ground_truth_cases):
        v_key = str(gt["video_hash"])
        peak = float(gt["peak_sec"])
        scenario = str(gt.get("scenario") or gt.get("case_type") or "other")
        exp_attr = str(gt.get("expected_attribution") or "").lower()
        sc = scenarios.setdefault(scenario, {"total": 0, "window_covered": 0})
        sc["total"] += 1

        wins = candidate_windows_by_video.get(v_key, [])
        covered = any(a - 0.5 <= peak <= b + 0.5 for a, b in wins)
        if covered:
            sc["window_covered"] += 1
            covered_case_ids.append(gt.get("case_id", idx))
        if exp_attr == "player":
            player_total += 1
            if covered:
                player_covered += 1

    total_windows = sum(len(ws) for ws in candidate_windows_by_video.values())
    window_sec_total = sum(b - a for ws in candidate_windows_by_video.values() for a, b in ws)
    return {
        "strategy": strategy_name,
        "matches": len(video_durations_sec),
        "total_vod_minutes": round(sum(video_durations_sec.values()) / 60.0, 2),
        "candidate_windows": total_windows,
        "window_minutes_per_match": round((window_sec_total / 60.0) / match_count, 2),
        "player_event_total": player_total,
        "player_event_window_covered": player_covered,
        "window_coverage_rate": round(player_covered / player_total, 4) if player_total else 1.0,
        "covered_case_ids": covered_case_ids,
        "upload_source": upload_source,
        "uploaded_mb": round(uploaded_bytes_total / (1024 * 1024), 3),
        "measured_upload_mb": (
            round(measured_upload_bytes / (1024 * 1024), 3) if measured_upload_bytes is not None else None
        ),
        "estimated_upload_mb": (
            round(estimated_upload_bytes / (1024 * 1024), 3) if estimated_upload_bytes is not None else None
        ),
        "upload_breakdown": upload_breakdown,
        "upload_mb_per_hour": round((uploaded_bytes_total / (1024 * 1024)) / total_vod_hours, 2),
        "by_scenario": scenarios,
    }


def compare_coarse_strategies(
    cloud_metrics: dict[str, Any],
    hybrid_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Produce a structured A/B comparison and default-mode recommendation from full end-to-end metrics."""
    has_valid_samples = (
        cloud_metrics.get("matches", 0) > 0
        and hybrid_metrics.get("matches", 0) > 0
        and cloud_metrics.get("total_vod_minutes", 0.0) > 0
        and (
            cloud_metrics.get("single_kill_total", 0) > 0
            or cloud_metrics.get("teammate_total", 0) > 0
        )
    )
    if not has_valid_samples:
        return {
            "evaluation_mode": "end_to_end_fine",
            "cloud": cloud_metrics,
            "hybrid": hybrid_metrics,
            "upload_sources": {
                "cloud": cloud_metrics.get("upload_source", "estimated"),
                "hybrid": hybrid_metrics.get("upload_source", "estimated"),
            },
            "delta": {
                "single_kill_recall_delta": 0.0,
                "teammate_misattribution_delta": 0.0,
                "upload_saving_pct": 0.0,
                "review_minutes_per_match_delta": 0.0,
            },
            "recommended_default": "inconclusive",
            "rationale": "缺少有效的可验证原片评测样本，无法比较策略或推荐默认模式",
        }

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
        "evaluation_mode": "end_to_end_fine",
        "cloud": cloud_metrics,
        "hybrid": hybrid_metrics,
        "upload_sources": {
            "cloud": cloud_metrics.get("upload_source", "measured"),
            "hybrid": hybrid_metrics.get("upload_source", "measured"),
        },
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


def _resolve_cloud_baseline_for_video(
    conn,
    file_hash: str,
    video_id: Optional[int],
    *,
    allow_legacy_untagged: bool = False,
) -> tuple[Optional[list[tuple[float, float]]], str, str, Optional[str]]:
    """
    Resolve pure cloud coarse baseline windows and batch run_id for one video.
    - Only a traceable completed cloud batch (coarse_scan_batches strategy='cloud') can yield an empty 0-window baseline.
    - Never-scanned videos (no cloud batch and no cloud auto windows) and hybrid-only videos are SKIPPED (returns None).
    - Legacy untagged auto windows (source_strategy='') are excluded from default-mode recommendations
      (allow_legacy_untagged=False when run_fine=True).
    Returns (windows_or_none, run_id, baseline_source, warning_or_none).
    """
    batch_row = conn.execute(
        """
        SELECT run_id, windows_json
        FROM coarse_scan_batches
        WHERE file_hash = ? AND strategy = 'cloud'
        ORDER BY created_at DESC, rowid DESC
        LIMIT 1
        """,
        (file_hash,),
    ).fetchone()
    if batch_row is not None:
        raw_wins = json.loads(batch_row["windows_json"] or "[]")
        wins = [(float(w["start"]), float(w["end"])) for w in raw_wins]
        return wins, str(batch_row["run_id"]), "cloud_batch", None

    if video_id is None:
        return (
            None,
            "",
            "missing_cloud_baseline",
            f"录像 {file_hash} 尚未运行过云端粗扫，缺少可追溯的 cloud 基线（已跳过该录像，请先运行 --coarse-strategy cloud）",
        )

    all_rows = conn.execute(
        "SELECT start, end, manual, source_strategy, coarse_run_id FROM review_windows WHERE video_id = ? ORDER BY start",
        (int(video_id),),
    ).fetchall()
    if not all_rows:
        hybrid_batch = conn.execute(
            "SELECT 1 FROM coarse_scan_batches WHERE file_hash = ? AND strategy = 'hybrid' LIMIT 1",
            (file_hash,),
        ).fetchone()
        if hybrid_batch is not None:
            return (
                None,
                "",
                "missing_cloud_baseline",
                f"录像 {file_hash} 仅有 hybrid 粗扫记录，缺少 cloud 基线（已跳过该录像，请先运行 --coarse-strategy cloud）",
            )
        return (
            None,
            "",
            "missing_cloud_baseline",
            f"录像 {file_hash} 尚未运行过云端粗扫，缺少可追溯的 cloud 基线（已跳过该录像，请先运行 --coarse-strategy cloud）",
        )

    cloud_rows = [r for r in all_rows if not r["manual"] and r["source_strategy"] == "cloud"]
    if cloud_rows:
        run_ids = [str(r["coarse_run_id"]) for r in cloud_rows if r["coarse_run_id"]]
        run_id = run_ids[-1] if run_ids else ""
        if run_id:
            cloud_rows = [r for r in cloud_rows if str(r["coarse_run_id"]) == run_id]
        return [(float(r["start"]), float(r["end"])) for r in cloud_rows], run_id, "cloud_windows", None

    hybrid_rows = [r for r in all_rows if not r["manual"] and r["source_strategy"] == "hybrid"]
    untagged_auto = [r for r in all_rows if not r["manual"] and not r["source_strategy"]]
    manual_rows = [r for r in all_rows if r["manual"]]

    if hybrid_rows and not untagged_auto:
        return (
            None,
            "",
            "missing_cloud_baseline",
            f"录像 {file_hash} 当前窗口均来自 hybrid 策略，缺少 cloud 基线（已跳过该录像，请先运行 --coarse-strategy cloud）",
        )
    if untagged_auto:
        if not allow_legacy_untagged:
            return (
                None,
                "",
                "legacy_untagged_excluded",
                f"录像 {file_hash} 仅有历史无策略标记的自动窗口，无法确认来源策略，已排除在默认策略推荐之外（请用 --coarse-strategy cloud 重跑）",
            )
        warn = f"录像 {file_hash} 使用历史无策略标记的自动窗口作为离线探索基线"
        if manual_rows:
            warn += f"（已排除 {len(manual_rows)} 个手动窗口）"
        return [(float(r["start"]), float(r["end"])) for r in untagged_auto], "", "legacy_untagged_windows", warn

    # Only manual windows exist; no traceable cloud coarse scan ever completed
    return (
        None,
        "",
        "missing_cloud_baseline",
        f"录像 {file_hash} 仅有 {len(manual_rows)} 个手动窗口、尚未运行过云端粗扫，缺少可追溯的 cloud 基线（已跳过该录像）",
    )


def _batch_cloud_upload_breakdown(
    conn,
    participating_hashes: list[str],
    cloud_run_ids: dict[str, str],
    cloud_windows: dict[str, list[tuple[float, float]]],
    video_ids_by_hash: dict[str, Optional[int]],
    video_durations: dict[str, float],
) -> dict[str, Any]:
    """
    Compute per-stage cloud upload breakdown strictly scoped to each participating video's
    evaluated scan_run_id, separating:
      - Stage 1 coarse measured vs estimated
      - Stage 2 fine measured
      - Pending / unmeasured Stage 2 fine estimated (for coarse-first, fine-later workflow)
    So coarse-only measured traffic is NEVER mislabeled as full-pipeline measured traffic.
    """
    mib = 1024.0 * 1024.0
    coarse_measured_bytes = 0
    coarse_measured_vids = 0
    coarse_est_bytes = 0
    coarse_comparable_bytes = 0
    fine_measured_bytes = 0
    fine_measured_vids = 0
    pending_fine_est_bytes = 0
    total_comparable_bytes = 0
    all_fine_complete = True
    total_cloud_windows = 0

    for vh in participating_hashes:
        run_id = cloud_run_ids.get(vh) or ""
        wins = cloud_windows.get(vh, [])
        total_cloud_windows += len(wins)
        win_sec = sum(max(0.0, b - a) for a, b in wins)
        v_coarse_est = int(video_durations.get(vh, 0.0) * 0.045 * mib)
        coarse_est_bytes += v_coarse_est

        v_coarse_measured: Optional[int] = None
        v_fine_measured = 0
        v_fine_cnt = 0
        v_fine_distinct_proxies = 0
        batch_win_meta: Optional[list[dict[str, Any]]] = None

        if run_id:
            b_row = conn.execute(
                "SELECT windows_json FROM coarse_scan_batches WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if b_row is not None:
                batch_win_meta = json.loads(b_row["windows_json"] or "[]")

            c_row = conn.execute(
                """
                SELECT COALESCE(SUM(bytes_uploaded), 0) AS total_bytes, COUNT(*) AS cnt
                FROM scan_uploads
                WHERE file_hash = ? AND scan_run_id = ? AND stage = 'stage1_coarse'
                """,
                (vh, run_id),
            ).fetchone()
            if int(c_row["cnt"] or 0) > 0:
                v_coarse_measured = int(c_row["total_bytes"] or 0)
                coarse_measured_bytes += v_coarse_measured
                coarse_measured_vids += 1

            f_row = conn.execute(
                """
                SELECT COALESCE(SUM(bytes_uploaded), 0) AS total_bytes,
                       COUNT(*) AS cnt,
                       COUNT(DISTINCT proxy_key) AS distinct_proxies
                FROM scan_uploads
                WHERE file_hash = ? AND scan_run_id = ? AND stage = 'stage2_fine'
                """,
                (vh, run_id),
            ).fetchone()
            v_fine_cnt = int(f_row["cnt"] or 0)
            v_fine_distinct_proxies = int(f_row["distinct_proxies"] or 0)
            if v_fine_cnt > 0:
                v_fine_measured = int(f_row["total_bytes"] or 0)
                fine_measured_bytes += v_fine_measured
                fine_measured_vids += 1

        if len(wins) == 0:
            v_pending_sec = 0.0
            v_fine_complete = True
        else:
            vid = video_ids_by_hash.get(vh)
            rw_status: dict[tuple[float, float], int] = {}
            if vid is not None and run_id:
                rw_rows = conn.execute(
                    """
                    SELECT start, end, pending FROM review_windows
                    WHERE video_id = ? AND manual = 0 AND coarse_run_id = ?
                    """,
                    (int(vid), run_id),
                ).fetchall()
                for r in rw_rows:
                    rw_status[(round(float(r["start"]), 3), round(float(r["end"]), 3))] = int(r["pending"])

            has_explicit_done = (
                batch_win_meta is not None
                and len(batch_win_meta) == len(wins)
                and all("fine_done" in w for w in batch_win_meta)
            )
            if has_explicit_done and batch_win_meta is not None:
                v_pending_sec = 0.0
                for w in batch_win_meta:
                    ws_k = round(float(w["start"]), 3)
                    we_k = round(float(w["end"]), 3)
                    # Authoritative per-window completion: fine_done in batch snapshot, or live review_windows pending==0
                    done = bool(w.get("fine_done")) or rw_status.get((ws_k, we_k)) == 0
                    if not done:
                        v_pending_sec += max(0.0, we_k - ws_k)
                v_fine_complete = v_pending_sec <= 0.0 and v_fine_cnt > 0
            elif rw_status:
                v_pending_sec = sum(
                    max(0.0, we_k - ws_k) for (ws_k, we_k), pend in rw_status.items() if pend != 0
                )
                v_fine_complete = v_pending_sec <= 0.0 and v_fine_cnt > 0
            elif v_fine_distinct_proxies == 0:
                v_pending_sec = win_sec
                v_fine_complete = False
            elif v_fine_distinct_proxies < len(wins):
                # Legacy batch without per-window fine_done: use distinct proxy count (retries never inflate done count)
                v_pending_sec = win_sec * (1.0 - v_fine_distinct_proxies / len(wins))
                v_fine_complete = False
            else:
                v_pending_sec = 0.0
                v_fine_complete = True

        if not v_fine_complete:
            all_fine_complete = False
        v_coarse_comp = v_coarse_measured if v_coarse_measured is not None else v_coarse_est
        coarse_comparable_bytes += v_coarse_comp
        v_pending_est = int(v_pending_sec * 0.35 * mib)
        pending_fine_est_bytes += v_pending_est
        total_comparable_bytes += v_coarse_comp + v_fine_measured + v_pending_est

    n_vids = len(participating_hashes)
    all_coarse_measured = n_vids > 0 and coarse_measured_vids == n_vids
    any_coarse_measured = coarse_measured_vids > 0
    any_fine_measured = fine_measured_vids > 0

    if all_coarse_measured and all_fine_complete:
        offline_source = "measured"
    elif all_coarse_measured and not any_fine_measured and pending_fine_est_bytes > 0:
        offline_source = "measured_coarse_plus_estimated_fine"
    elif not any_coarse_measured and any_fine_measured and all_fine_complete:
        offline_source = "estimated_coarse_plus_measured_fine"
    elif not any_coarse_measured and not any_fine_measured:
        offline_source = "estimated"
    else:
        offline_source = "partial_measured_plus_estimated"

    measured_total_bytes: Optional[int] = (
        (coarse_measured_bytes + fine_measured_bytes)
        if (any_coarse_measured or any_fine_measured)
        else None
    )
    fine_measured_mb: Optional[float]
    if any_fine_measured:
        fine_measured_mb = round(fine_measured_bytes / mib, 3)
    elif all_fine_complete and total_cloud_windows == 0 and any_coarse_measured:
        fine_measured_mb = 0.0
    else:
        fine_measured_mb = None

    return {
        "coarse_measured_bytes": coarse_measured_bytes,
        "coarse_measured_vids": coarse_measured_vids,
        "all_coarse_measured": all_coarse_measured,
        "any_coarse_measured": any_coarse_measured,
        "coarse_comparable_bytes": coarse_comparable_bytes,
        "fine_measured_bytes": fine_measured_bytes,
        "pending_fine_est_bytes": pending_fine_est_bytes,
        "total_comparable_bytes": total_comparable_bytes,
        "measured_total_bytes": measured_total_bytes,
        "offline_upload_source": offline_source,
        "breakdown_dict": {
            "coarse_measured_mb": round(coarse_measured_bytes / mib, 3) if any_coarse_measured else None,
            "coarse_estimated_mb": round(coarse_est_bytes / mib, 3),
            "fine_measured_mb": fine_measured_mb,
            "pending_fine_estimated_mb": round(pending_fine_est_bytes / mib, 3),
            "total_comparable_mb": round(total_comparable_bytes / mib, 3),
        },
    }


def _run_fine_on_windows(
    *,
    video_paths: dict[str, Path],
    windows_by_video: dict[str, list[tuple[float, float]]],
    config: AppConfig,
    analyzer: GeminiVideoAnalyzer,
    eval_cache: dict[tuple[str, float, float], tuple[list[dict[str, Any]], int]],
    progress_cb: Optional[Callable[[str], None]] = None,
) -> tuple[dict[str, list[dict[str, Any]]], int]:
    """Run Stage 2 fine analysis independently on a strategy's windows, returning (events_by_video, fine_upload_bytes)."""
    log = progress_cb or (lambda m: None)
    cache_dir = config.resolve_path(config.library.cache_dir) / "eval_coarse_fine"
    cache_dir.mkdir(parents=True, exist_ok=True)
    events_by_video: dict[str, list[dict[str, Any]]] = {}
    fine_bytes = 0

    for vh, wins in windows_by_video.items():
        vp = video_paths.get(vh)
        if vp is None or not vp.is_file():
            events_by_video[vh] = []
            continue
        meta = probe_video(vp)
        vid_events: list[dict[str, Any]] = []
        for idx, (ws, we) in enumerate(wins):
            ws_r, we_r = round(float(ws), 3), round(float(we), 3)
            key = (vh, ws_r, we_r)
            if key not in eval_cache:
                proxy_path = cut_fine_proxy(
                    video_path=vp,
                    meta=meta,
                    start_sec=ws_r,
                    end_sec=we_r,
                    output_path=cache_dir / vh / f"eval_{idx:03d}_{int(ws_r)}_{int(we_r)}.mp4",
                    cache=True,
                    target_height=config.proxy.fine_height,
                    target_fps=config.proxy.fine_fps,
                    audio_bitrate=config.proxy.fine_audio_bitrate,
                    crf=config.proxy.fine_crf,
                )
                log(f"  · 评测精析 {vp.name} [{ws_r:.1f}s - {we_r:.1f}s]...")
                raw_res, _ = analyzer.analyze_video_with_usage(
                    video_path=proxy_path,
                    system_prompt=FINE_SYSTEM_PROMPT,
                    user_prompt=build_fine_user_prompt(max(0.5, we_r - ws_r), ""),
                    response_model=FineScanResult,
                    model=config.gemini.fine_model,
                    thinking_level=config.gemini.fine_thinking_level,
                    processing_mode="static",
                    sample_fps=config.proxy.fine_fps,
                )
                ev_res = evaluate_fine_result(raw_res, window_start=ws_r, window_end=we_r)
                ev_dicts = [e.model_dump() for e in ev_res.events]
                eval_cache[key] = (ev_dicts, int(proxy_path.stat().st_size))
            cached_evs, proxy_bytes = eval_cache[key]
            fine_bytes += proxy_bytes
            vid_events.extend(cached_evs)
        events_by_video[vh] = vid_events
    return events_by_video, fine_bytes


def benchmark_local_hybrid_against_db(
    db,
    cases_bundle_or_path: dict[str, Any] | str | Path,
    *,
    run_fine: bool = False,
    config: Optional[AppConfig] = None,
    analyzer: Optional[GeminiVideoAnalyzer] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """
    Compare pure cloud coarse baseline batches stored in SQLite against fresh local hybrid
    proposals using the exact same proxy padding/merging parameters from config.

    - Only cases whose source video exists and passes hash verification (and has a valid cloud
      baseline, not hybrid-only) participate in EITHER strategy.
    - When 0 valid videos/cases remain, returns recommended_default="inconclusive".
    - Upload traffic is attributed strictly by participating video's evaluated scan_run_id;
      legacy untagged uploads fall back transparently to "estimated".
    """
    bundle = (
        json.loads(Path(cases_bundle_or_path).read_text(encoding="utf-8"))
        if isinstance(cases_bundle_or_path, (str, Path))
        else cases_bundle_or_path
    )
    cfg = config or AppConfig()
    hybrid_params = {
        "pad_before": float(cfg.proxy.fine_pad_before_sec),
        "pad_after": float(cfg.proxy.fine_pad_after_sec),
        "merge_gap": float(cfg.proxy.merge_gap_sec),
        "max_interval_sec": 75.0,
        "hud_fps": 2.0,
        "visual_fps": 1.5,
    }

    cases = bundle.get("cases", [])
    video_paths: dict[str, Path] = {}
    video_ids_by_hash: dict[str, Optional[int]] = {}
    video_durations: dict[str, float] = {}
    cloud_windows: dict[str, list[tuple[float, float]]] = {}
    cloud_run_ids: dict[str, str] = {}
    baseline_sources: dict[str, str] = {}
    hybrid_windows: dict[str, list[tuple[float, float]]] = {}
    missing_sources: list[dict[str, Any]] = []
    skipped_cases: list[dict[str, Any]] = []
    baseline_warnings: list[str] = []
    checked_hashes: dict[str, Optional[str]] = {}  # hash -> None if valid, else skip reason

    gt_rows: list[dict[str, Any]] = []

    with db._connect() as conn:
        for c in cases:
            vh = str(c.get("video_hash") or "").strip()
            src = Path(c.get("source_video") or "")
            if vh not in checked_hashes:
                matched_path: Optional[Path] = None
                if src.is_file() and (not vh or compute_fast_file_hash(src) == vh):
                    matched_path = src.resolve()
                elif vh:
                    v_lookup = conn.execute(
                        "SELECT file_path FROM source_videos WHERE file_hash = ? AND file_path IS NOT NULL LIMIT 1",
                        (vh,),
                    ).fetchone()
                    if v_lookup and v_lookup["file_path"]:
                        cand = Path(v_lookup["file_path"])
                        if cand.is_file() and compute_fast_file_hash(cand) == vh:
                            matched_path = cand.resolve()

                if matched_path is None:
                    reason = "原录像缺失或指纹不匹配"
                    checked_hashes[vh] = reason
                    missing_sources.append(
                        {"video_hash": vh, "source_video": str(src), "reason": reason}
                    )
                else:
                    v_row = conn.execute(
                        "SELECT id, duration_sec FROM source_videos WHERE file_hash = ? LIMIT 1",
                        (vh,),
                    ).fetchone()
                    vid = int(v_row["id"]) if v_row is not None else None
                    base_wins, run_id, base_src, warn = _resolve_cloud_baseline_for_video(
                        conn,
                        vh,
                        vid,
                        allow_legacy_untagged=not run_fine,
                    )
                    if warn:
                        baseline_warnings.append(warn)
                    if base_wins is None:
                        reason = warn or "缺少云端粗扫基线"
                        checked_hashes[vh] = reason
                    else:
                        checked_hashes[vh] = None
                        video_paths[vh] = matched_path
                        video_ids_by_hash[vh] = vid
                        video_durations[vh] = (
                            float(v_row["duration_sec"])
                            if v_row is not None
                            else probe_video(matched_path).duration_sec
                        )
                        cloud_windows[vh] = base_wins
                        cloud_run_ids[vh] = run_id
                        baseline_sources[vh] = base_src

            skip_reason = checked_hashes.get(vh)
            if skip_reason is not None:
                skipped_cases.append(
                    {
                        "case_id": c.get("case_id"),
                        "video_hash": vh,
                        "video_name": c.get("video_name", ""),
                        "reason": skip_reason,
                    }
                )
                continue

            gt_rows.append(
                {
                    "case_id": c.get("case_id"),
                    "video_hash": vh,
                    "peak_sec": float(c["source_range"]["peak_sec"]),
                    "scenario": c["human_expected"].get("case_type") or "other",
                    "expected_attribution": c["human_expected"].get("attribution") or "",
                }
            )

        participating_hashes = list(video_paths.keys())
        cloud_upload_info = _batch_cloud_upload_breakdown(
            conn,
            participating_hashes,
            cloud_run_ids,
            cloud_windows,
            video_ids_by_hash,
            video_durations,
        )

    # Guard: if 0 verified videos or 0 valid cases remain, NEVER recommend switching default!
    if not participating_hashes or not gt_rows:
        empty_breakdown = {
            "coarse_measured_mb": None,
            "coarse_estimated_mb": 0.0,
            "fine_measured_mb": None,
            "pending_fine_estimated_mb": 0.0,
            "total_comparable_mb": 0.0,
        }
        empty_cloud = (
            evaluate_strategy_metrics(
                strategy_name="cloud",
                ground_truth_cases=[],
                candidate_windows_by_video={},
                predicted_events_by_video={},
                video_durations_sec={},
                uploaded_bytes_total=0,
                upload_source="estimated",
                upload_breakdown=dict(empty_breakdown),
            )
            if run_fine
            else evaluate_window_coverage(
                strategy_name="cloud",
                ground_truth_cases=[],
                candidate_windows_by_video={},
                video_durations_sec={},
                uploaded_bytes_total=0,
                upload_source="estimated",
                upload_breakdown=dict(empty_breakdown),
            )
        )
        empty_hybrid = dict(empty_cloud, strategy="hybrid", upload_breakdown=dict(empty_breakdown))
        return {
            "evaluation_mode": "end_to_end_fine" if run_fine else "window_coverage_offline",
            "evaluated_videos": 0,
            "evaluated_cases": 0,
            "skipped_cases": skipped_cases,
            "missing_sources": missing_sources,
            "baseline_sources": baseline_sources,
            "baseline_warnings": baseline_warnings,
            "hybrid_params": hybrid_params,
            "cloud": empty_cloud,
            "hybrid": empty_hybrid,
            "upload_sources": {"cloud": "estimated", "hybrid": "estimated"},
            "delta": {},
            "recommended_default": "inconclusive",
            "rationale": (
                f"没有可验证原片且具备云端基线的有效评测样本（已跳过 {len(skipped_cases)} 条样本，"
                f"{len(missing_sources)} 个原片缺失/指纹不符），无法比较策略或推荐默认模式。"
            ),
        }

    for vh, vp in video_paths.items():
        proposal = propose_hybrid_candidates(vp, **hybrid_params)
        hybrid_windows[vh] = [(iv.start_sec, iv.end_sec) for iv in proposal.merged_intervals]

    # Consistent estimates (~0.35 MB/s for fine 1080p/6fps, ~0.045 MB/s for coarse 480p/1.5fps)
    mib = 1024.0 * 1024.0
    cloud_win_sec = sum(b - a for ws in cloud_windows.values() for a, b in ws)
    hybrid_win_sec = sum(b - a for ws in hybrid_windows.values() for a, b in ws)
    total_vod_sec = sum(video_durations.values())
    est_cloud_coarse_bytes = int(total_vod_sec * 0.045 * mib)
    est_cloud_bytes = int((total_vod_sec * 0.045 + cloud_win_sec * 0.35) * mib)
    est_hybrid_bytes = int((hybrid_win_sec * 0.35) * mib)

    if cloud_upload_info["offline_upload_source"] == "estimated":
        baseline_warnings.append("评测批次缺少单批次 scan_run_id 流量记录，云端上传流量已回退为估算值")
    elif cloud_upload_info["pending_fine_est_bytes"] > 0 and not run_fine:
        baseline_warnings.append(
            "部分云端候选窗口尚未完成精析，云端总流量已拆分展示：粗扫实测 + 精析实测 + 待精析估算"
        )

    if not run_fine:
        hybrid_offline_breakdown = {
            "coarse_measured_mb": 0.0,
            "coarse_estimated_mb": 0.0,
            "fine_measured_mb": None,
            "pending_fine_estimated_mb": round(est_hybrid_bytes / mib, 3),
            "total_comparable_mb": round(est_hybrid_bytes / mib, 3),
        }
        cloud_cov = evaluate_window_coverage(
            strategy_name="cloud",
            ground_truth_cases=gt_rows,
            candidate_windows_by_video=cloud_windows,
            video_durations_sec=video_durations,
            uploaded_bytes_total=cloud_upload_info["total_comparable_bytes"],
            upload_source=cloud_upload_info["offline_upload_source"],
            measured_upload_bytes=cloud_upload_info["measured_total_bytes"],
            estimated_upload_bytes=est_cloud_bytes,
            upload_breakdown=cloud_upload_info["breakdown_dict"],
        )
        hybrid_cov = evaluate_window_coverage(
            strategy_name="hybrid",
            ground_truth_cases=gt_rows,
            candidate_windows_by_video=hybrid_windows,
            video_durations_sec=video_durations,
            uploaded_bytes_total=est_hybrid_bytes,
            upload_source="estimated",
            measured_upload_bytes=None,
            estimated_upload_bytes=est_hybrid_bytes,
            upload_breakdown=hybrid_offline_breakdown,
        )
        cloud_set = set(cloud_cov["covered_case_ids"])
        hybrid_set = set(hybrid_cov["covered_case_ids"])
        return {
            "evaluation_mode": "window_coverage_offline",
            "evaluated_videos": len(participating_hashes),
            "evaluated_cases": len(gt_rows),
            "skipped_cases": skipped_cases,
            "missing_sources": missing_sources,
            "baseline_sources": baseline_sources,
            "baseline_warnings": baseline_warnings,
            "hybrid_params": hybrid_params,
            "cloud": cloud_cov,
            "hybrid": hybrid_cov,
            "upload_sources": {
                "cloud": cloud_cov["upload_source"],
                "hybrid": hybrid_cov["upload_source"],
            },
            "delta": {
                "window_coverage_delta": round(
                    hybrid_cov["window_coverage_rate"] - cloud_cov["window_coverage_rate"], 4
                ),
                "newly_covered_by_hybrid": sorted(hybrid_set - cloud_set),
                "missed_by_hybrid": sorted(cloud_set - hybrid_set),
                "estimated_upload_saving_pct": (
                    round(100.0 * (est_cloud_bytes - est_hybrid_bytes) / max(1, est_cloud_bytes), 2)
                    if est_cloud_bytes > 0
                    else 0.0
                ),
            },
            "recommended_default": "inconclusive",
            "rationale": (
                "离线阶段仅对比人工标注点的窗口覆盖率与估算/实测流量（未对混合窗口独立运行精析，"
                "无法统计混合新找回单杀的最终通过率与新窗口误报）；请加 --run-fine 对两组窗口分别运行精析后再决定默认模式。"
            ),
        }

    # Full end-to-end mode: independently run Stage 2 fine analysis on BOTH cloud and hybrid windows!
    client = analyzer or GeminiVideoAnalyzer(cfg)
    shared_eval_cache: dict[tuple[str, float, float], tuple[list[dict[str, Any]], int]] = {}
    cloud_events, cloud_fine_bytes = _run_fine_on_windows(
        video_paths=video_paths,
        windows_by_video=cloud_windows,
        config=cfg,
        analyzer=client,
        eval_cache=shared_eval_cache,
        progress_cb=progress_cb,
    )
    hybrid_events, hybrid_fine_bytes = _run_fine_on_windows(
        video_paths=video_paths,
        windows_by_video=hybrid_windows,
        config=cfg,
        analyzer=client,
        eval_cache=shared_eval_cache,
        progress_cb=progress_cb,
    )

    coarse_measured_all = cloud_upload_info["all_coarse_measured"]
    any_coarse_measured = cloud_upload_info["any_coarse_measured"]
    scoped_coarse_measured = cloud_upload_info["coarse_measured_bytes"]
    coarse_comparable_bytes = cloud_upload_info["coarse_comparable_bytes"]
    cloud_total_bytes = coarse_comparable_bytes + cloud_fine_bytes
    if coarse_measured_all:
        cloud_source = "measured"
    elif any_coarse_measured:
        cloud_source = "partial_measured_coarse_plus_measured_fine"
    else:
        cloud_source = "estimated_coarse_plus_measured_fine"
    cloud_e2e_breakdown = {
        "coarse_measured_mb": round(scoped_coarse_measured / mib, 3) if any_coarse_measured else None,
        "coarse_estimated_mb": round(est_cloud_coarse_bytes / mib, 3),
        "fine_measured_mb": round(cloud_fine_bytes / mib, 3),
        "pending_fine_estimated_mb": 0.0,
        "total_comparable_mb": round(cloud_total_bytes / mib, 3),
    }
    hybrid_e2e_breakdown = {
        "coarse_measured_mb": 0.0,
        "coarse_estimated_mb": 0.0,
        "fine_measured_mb": round(hybrid_fine_bytes / mib, 3),
        "pending_fine_estimated_mb": 0.0,
        "total_comparable_mb": round(hybrid_fine_bytes / mib, 3),
    }

    cloud_m = evaluate_strategy_metrics(
        strategy_name="cloud",
        ground_truth_cases=gt_rows,
        candidate_windows_by_video=cloud_windows,
        predicted_events_by_video=cloud_events,
        video_durations_sec=video_durations,
        uploaded_bytes_total=cloud_total_bytes,
        upload_source=cloud_source,
        measured_upload_bytes=(scoped_coarse_measured + cloud_fine_bytes) if any_coarse_measured else cloud_fine_bytes,
        estimated_upload_bytes=est_cloud_bytes,
        upload_breakdown=cloud_e2e_breakdown,
    )
    hybrid_m = evaluate_strategy_metrics(
        strategy_name="hybrid",
        ground_truth_cases=gt_rows,
        candidate_windows_by_video=hybrid_windows,
        predicted_events_by_video=hybrid_events,
        video_durations_sec=video_durations,
        uploaded_bytes_total=hybrid_fine_bytes,
        upload_source="measured",
        measured_upload_bytes=hybrid_fine_bytes,
        estimated_upload_bytes=est_hybrid_bytes,
        upload_breakdown=hybrid_e2e_breakdown,
    )
    comp = compare_coarse_strategies(cloud_m, hybrid_m)
    comp.update(
        evaluated_videos=len(participating_hashes),
        evaluated_cases=len(gt_rows),
        skipped_cases=skipped_cases,
        missing_sources=missing_sources,
        baseline_sources=baseline_sources,
        baseline_warnings=baseline_warnings,
        hybrid_params=hybrid_params,
    )
    return comp
