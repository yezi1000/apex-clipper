"""Zero-API bridge helpers for Antigravity Subagent / Workflow video analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional, Sequence
from uuid import uuid4

from .attribution import evaluate_fine_result
from .materials import record_coarse_batch, save_analysis, scene_records, store_windows, windows_for
from .config import AppConfig
from .database import HighlightDatabase
from .ffmpeg_utils import (
    compute_fast_file_hash,
    cut_fine_proxy,
    discover_videos,
    make_coarse_chunks,
    probe_video,
)
from .prompts import (
    COARSE_SYSTEM_PROMPT,
    FINE_PROMPT_VERSION,
    FINE_SYSTEM_PROMPT,
    build_coarse_user_prompt,
    build_fine_user_prompt,
)
from .scanner import merge_candidate_intervals
from .schemas import (
    CoarseScanResult,
    FINE_SCHEMA_VERSION,
    FineScanResult,
    HighlightRecord,
    inlined_json_schema,
    parse_timestamp,
)


def prepare_coarse_batch(
    input_path: str | Path | Sequence[str | Path],
    config: AppConfig,
    db: HighlightDatabase,
    *,
    force: bool = False,
    recursive: bool = True,
    output_manifest: Optional[str | Path] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> tuple[dict[str, Any], Path]:
    """
    Generate timecode-stamped Stage 1 coarse proxy chunks locally (0 API calls)
    and write a manifest JSON for Antigravity subagents to inspect in parallel.
    """
    log = progress_cb or (lambda m: None)
    if isinstance(input_path, (str, Path)):
        raw_inputs = [input_path]
    else:
        raw_inputs = list(input_path)

    videos: list[Path] = []
    seen_paths: set[Path] = set()
    for item in raw_inputs:
        for vp in discover_videos(item, recursive=recursive):
            if vp not in seen_paths:
                seen_paths.add(vp)
                videos.append(vp)
    if not videos:
        raise FileNotFoundError(f"未找到视频文件: {input_path}")

    cache_dir = config.resolve_path(config.library.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    min_rms = config.proxy.min_audio_rms_db

    video_entries: list[dict[str, Any]] = []
    skipped_videos: list[str] = []

    for vp in videos:
        meta = probe_video(vp)
        file_hash = compute_fast_file_hash(vp)

        db.upsert_video(file_path=vp, file_hash=file_hash, duration_sec=meta.duration_sec,
                        width=meta.width, height=meta.height, fps=meta.fps, rescan=force)
        if not force and db.get_scanned_video(file_hash) is not None:
            log(f"[跳过] 已扫描过 {vp.name}（使用 --force 可重扫）")
            skipped_videos.append(str(vp))
            continue

        log(f"[Prepare Stage 1] 生成带时间码低清代理块: {vp.name} ({meta.duration_sec / 60:.1f} 分钟)...")
        chunks = make_coarse_chunks(
            video_path=vp,
            meta=meta,
            cache_dir=cache_dir,
            video_hash=file_hash,
            chunk_duration_sec=config.proxy.chunk_duration_sec,
            overlap_sec=config.proxy.chunk_overlap_sec,
            target_height=config.proxy.coarse_height,
            target_fps=config.proxy.coarse_fps,
            audio_bitrate=config.proxy.coarse_audio_bitrate,
        )

        chunk_items: list[dict[str, Any]] = []
        for ch in chunks:
            if min_rms is not None and ch.rms_db is not None and ch.rms_db < min_rms:
                log(f"  · 块 {ch.index + 1} 近乎静音 ({ch.rms_db} dB)，已跳过")
                continue
            chunk_items.append(
                {
                    "chunk_index": ch.index,
                    "proxy_path": str(ch.path.resolve()),
                    "source_start_sec": round(ch.source_start_sec, 3),
                    "source_end_sec": round(ch.source_end_sec, 3),
                    "duration_sec": round(ch.duration_sec, 3),
                    "rms_db": ch.rms_db,
                    "user_prompt": build_coarse_user_prompt(ch.duration_sec, ch.index),
                }
            )

        video_entries.append(
            {
                "source_video": str(vp.resolve()),
                "video_name": vp.name,
                "file_hash": file_hash,
                "duration_sec": round(meta.duration_sec, 3),
                "width": meta.width,
                "height": meta.height,
                "fps": meta.fps,
                "chunks": chunk_items,
            }
        )

    manifest = {
        "stage": "coarse",
        "system_prompt": COARSE_SYSTEM_PROMPT,
        "schema": inlined_json_schema(CoarseScanResult),
        "skipped_videos": skipped_videos,
        "videos": video_entries,
    }

    out_path = (
        Path(output_manifest).expanduser().resolve()
        if output_manifest
        else (cache_dir / "antigravity_coarse_manifest.json").resolve()
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest, out_path


def prepare_fine_batch(
    coarse_results_path: str | Path,
    config: AppConfig,
    *,
    output_manifest: Optional[str | Path] = None,
    fine_fps: Optional[float] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> tuple[dict[str, Any], Path]:
    """
    Consume Stage 1 subagent coarse results JSON, merge candidate intervals, cut timecode-stamped
    720p fine proxy clips locally (0 API calls), and write fine_manifest.json.
    """
    log = progress_cb or (lambda m: None)
    src_json = Path(coarse_results_path).expanduser().resolve()
    data = json.loads(src_json.read_text(encoding="utf-8"))

    cache_dir = config.resolve_path(config.library.cache_dir)
    target_fps = float(fine_fps) if fine_fps is not None else config.proxy.fine_fps

    video_entries: list[dict[str, Any]] = []
    db = HighlightDatabase(config.resolve_path(config.library.db_path))
    for v_entry in data.get("videos", []):
        vp = Path(v_entry["source_video"]).resolve()
        meta = probe_video(vp)
        file_hash = compute_fast_file_hash(vp)
        if v_entry.get("file_hash", file_hash) != file_hash:
            raise ValueError(f"录像指纹与清单不符，请重新生成代理: {vp}")

        raw_intervals: list[tuple[float, float, str, str]] = []
        for ch_res in v_entry.get("chunks", []):
            ch_start = float(ch_res.get("source_start_sec", 0.0))
            ch_dur = float(ch_res.get("duration_sec", 0.0))
            parsed = CoarseScanResult.model_validate(
                {
                    "is_gameplay": ch_res.get("is_gameplay", True),
                    "candidates": ch_res.get("candidates", []),
                }
            )
            if not parsed.is_gameplay:
                continue
            for cand in parsed.candidates:
                rel_s = parse_timestamp(cand.start_time)
                rel_e = parse_timestamp(cand.end_time)
                if rel_e < rel_s:
                    rel_s, rel_e = rel_e, rel_s
                if ch_dur > 0 and rel_s >= ch_dur:
                    continue
                if ch_dur > 0:
                    rel_s = max(0.0, min(ch_dur - 1.0, rel_s))
                    rel_e = max(rel_s + 1.0, min(ch_dur, rel_e))
                abs_s = ch_start + rel_s
                abs_e = min(meta.duration_sec, ch_start + rel_e)
                raw_intervals.append((round(abs_s, 2), round(abs_e, 2), cand.brief, cand.priority))

        merged = merge_candidate_intervals(
            raw_intervals,
            video_duration_sec=meta.duration_sec,
            pad_before=config.proxy.fine_pad_before_sec,
            pad_after=config.proxy.fine_pad_after_sec,
            merge_gap=config.proxy.merge_gap_sec,
        )
        log(f"[Prepare Stage 2] {vp.name}: 合并得到 {len(merged)} 个候选团战，正在切出 {target_fps}fps 精析代理...")

        video_id = db.upsert_video(file_path=vp, file_hash=file_hash, duration_sec=meta.duration_sec,
                                   width=meta.width,height=meta.height,fps=meta.fps)
        batch_run_id = uuid4().hex
        store_windows(db, video_id, merged, reset=True, source_strategy="cloud", coarse_run_id=batch_run_id)
        record_coarse_batch(
            db,
            run_id=batch_run_id,
            video_id=video_id,
            file_hash=file_hash,
            strategy="cloud",
            intervals=merged,
            params={
                "pad_before": config.proxy.fine_pad_before_sec,
                "pad_after": config.proxy.fine_pad_after_sec,
                "merge_gap": config.proxy.merge_gap_sec,
                "mode": "antigravity_bridge",
            },
        )
        fine_dir = cache_dir / file_hash / "fine_v2"
        interval_items: list[dict[str, Any]] = []
        for idx, iv in enumerate(merged):
            clip_dur = iv.end_sec - iv.start_sec
            proxy_path = fine_dir / f"cand_{idx:03d}_{int(iv.start_sec)}_{int(iv.end_sec)}.mp4"
            proxy_path = cut_fine_proxy(
                video_path=vp,
                meta=meta,
                start_sec=iv.start_sec,
                end_sec=iv.end_sec,
                output_path=proxy_path,
                cache=True,
                target_height=config.proxy.fine_height,
                target_fps=target_fps,
                audio_bitrate=config.proxy.fine_audio_bitrate,
                crf=config.proxy.fine_crf,
            )
            interval_items.append(
                {
                    "interval_index": idx,
                    "proxy_path": str(proxy_path.resolve()),
                    "start_sec": round(iv.start_sec, 3),
                    "end_sec": round(iv.end_sec, 3),
                    "duration_sec": round(clip_dur, 3),
                    "hint": iv.hint,
                    "priority": iv.max_priority,
                    "user_prompt": build_fine_user_prompt(clip_dur, iv.hint),
                }
            )

        video_entries.append(
            {
                "source_video": str(vp),
                "video_name": vp.name,
                "file_hash": file_hash,
                "duration_sec": round(meta.duration_sec, 3),
                "width": meta.width,
                "height": meta.height,
                "fps": meta.fps,
                "intervals": interval_items,
            }
        )

    manifest = {
        "stage": "fine",
        "system_prompt": FINE_SYSTEM_PROMPT,
        "schema": inlined_json_schema(FineScanResult),
        "videos": video_entries,
    }

    out_path = (
        Path(output_manifest).expanduser().resolve()
        if output_manifest
        else (cache_dir / "antigravity_fine_manifest.json").resolve()
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest, out_path


def import_fine_results(
    fine_results_path: str | Path,
    config: AppConfig,
    db: HighlightDatabase,
    *,
    force: bool = False,
    min_score: Optional[float] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """
    Import Stage 2 FineScanResult JSON produced by Antigravity subagents (or external tools)
    into the shared SQLite highlight library with full timestamp validation & deduping.
    """
    log = progress_cb or (lambda m: None)
    src_json = Path(fine_results_path).expanduser().resolve()
    data = json.loads(src_json.read_text(encoding="utf-8"))
    score_cutoff = float(min_score) if min_score is not None else config.library.min_score_to_keep

    total_saved = 0
    saved_ids: list[int] = []
    videos_processed = 0

    for v_entry in data.get("videos", []):
        vp = Path(v_entry["source_video"]).resolve()
        meta = probe_video(vp)
        file_hash = compute_fast_file_hash(vp)
        if v_entry.get("file_hash", file_hash) != file_hash:
            raise ValueError(f"录像指纹与清单不符，请重新生成代理: {vp}")

        video_id = db.upsert_video(
            file_path=vp,
            file_hash=file_hash,
            duration_sec=meta.duration_sec,
            width=meta.width,
            height=meta.height,
            fps=meta.fps,
            rescan=force,
        )

        fine_records: list[HighlightRecord] = []
        for iv in v_entry.get("intervals", []):
            iv_start = float(iv.get("start_sec", 0.0))
            iv_end = float(iv.get("end_sec", meta.duration_sec))
            if not 0 <= iv_start < iv_end <= meta.duration_sec + 0.01:
                raise ValueError("精析区间超出原片")
            iv_end = min(meta.duration_sec, iv_end)
            raw_parsed = FineScanResult.model_validate(iv)
            evaluation = evaluate_fine_result(raw_parsed, window_start=iv_start, window_end=iv_end)
            save_analysis(
                db,
                video_id,
                iv_start,
                iv_end,
                evaluation.resolved_result,
                raw_result=raw_parsed,
                evaluation=evaluation,
                model=str(iv.get("model") or v_entry.get("model") or "antigravity"),
                prompt_version=str(iv.get("prompt_version") or FINE_PROMPT_VERSION),
                schema_version=FINE_SCHEMA_VERSION,
                rule_version=evaluation.rule_version,
            )
            for valid, record in scene_records(vp, iv_start, iv_end, evaluation.resolved_result):
                if valid and record.score >= score_cutoff:
                    fine_records.append(record)

        with db._connect() as conn:
            has_windows = conn.execute("SELECT 1 FROM coarse_runs WHERE video_id=?", (video_id,)).fetchone()
        all_windows = windows_for(db, video_id) if has_windows else []
        if any(w["pending"] for w in all_windows):
            videos_processed += 1
            log(f"[部分完成] {vp.name}：本次分析已可在审片台使用，其余区间仍待精析。")
            continue
        imported_ranges = {(round(float(iv.get("start_sec",0)),3), round(float(iv.get("end_sec",meta.duration_sec)),3))
                           for iv in v_entry.get("intervals",[])}
        batch_keys = {(r.start_sec,r.end_sec,r.peak_moment_sec) for r in fine_records}
        for w in all_windows:
            if (w["start"],w["end"]) in imported_ranges:
                continue
            for valid, record in scene_records(vp,w["start"],w["end"],FineScanResult.model_validate_json(w["result"])):
                if valid and record.score >= score_cutoff:
                    fine_records.append(record)
        saved = [r for r in db.add_highlights(video_id, fine_records, replace=force)
                 if (r.start_sec,r.end_sec,r.peak_moment_sec) in batch_keys]
        total_saved += len(saved)
        saved_ids.extend([r.id for r in saved if r.id is not None])
        videos_processed += 1
        log(f"[导入完成] {vp.name}: 共入库 {len(saved)} 条高质量高光片段。")

    return {
        "videos_processed": videos_processed,
        "highlights_saved": total_saved,
        "highlight_ids": saved_ids,
    }
