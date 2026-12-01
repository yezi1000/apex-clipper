"""Two-pass full-match Apex Legends highlight scanner with per-chunk checkpoint caching."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional
from uuid import uuid4

from .attribution import evaluate_fine_result
from .config import AppConfig
from .database import HighlightDatabase
from .ffmpeg_utils import (
    COARSE_PROXY_CRF,
    COARSE_PROXY_VERSION,
    compute_fast_file_hash,
    cut_fine_proxy,
    make_coarse_chunks,
    probe_video,
)
from .gemini_client import GeminiVideoAnalyzer, UploadedProxy
from .materials import record_coarse_batch, save_analysis, archive_scene_records, store_windows, windows_for
from .pricing import TokenUsage, UsageAccumulator
from .prompts import (
    COARSE_SYSTEM_PROMPT,
    FINE_SYSTEM_PROMPT,
    build_coarse_user_prompt,
    build_fine_user_prompt,
    compute_coarse_prompt_version,
    compute_fine_prompt_version,
)
from .schemas import (
    CoarseScanResult,
    FineScanResult,
    HighlightRecord,
    compute_schema_version,
    parse_timestamp,
)


@dataclass
class MergedInterval:
    start_sec: float
    end_sec: float
    briefs: list[str]
    max_priority: str = "medium"

    @property
    def hint(self) -> str:
        seen: list[str] = []
        for b in self.briefs:
            b = b.strip()
            if b and b not in seen:
                seen.append(b)
        return "；".join(seen[:3])


_PRIORITY_RANK = {"low": 1, "medium": 2, "high": 3}


def merge_candidate_intervals(
    raw_intervals: list[tuple[float, float, str, str]],
    *,
    video_duration_sec: float,
    pad_before: float = 5.0,
    pad_after: float = 4.0,
    merge_gap: float = 10.0,
    max_interval_sec: float = 75.0,
) -> list[MergedInterval]:
    """Pad, clamp, merge nearby Stage 1 intervals, and split any oversized interval cleanly."""
    if not raw_intervals:
        return []

    padded: list[MergedInterval] = []
    for start, end, brief, priority in raw_intervals:
        if end < start:
            start, end = end, start
        s = max(0.0, min(video_duration_sec - 1.0, start - pad_before))
        e = max(s + 1.0, min(video_duration_sec, end + pad_after))
        padded.append(MergedInterval(start_sec=s, end_sec=e, briefs=[brief], max_priority=priority))

    padded.sort(key=lambda x: x.start_sec)
    merged: list[MergedInterval] = [padded[0]]
    for item in padded[1:]:
        prev = merged[-1]
        can_merge = item.start_sec <= prev.end_sec + merge_gap
        within_limit = (max(prev.end_sec, item.end_sec) - prev.start_sec) <= max_interval_sec
        if can_merge and within_limit:
            prev.end_sec = max(prev.end_sec, item.end_sec)
            prev.briefs.extend(item.briefs)
            if _PRIORITY_RANK.get(item.max_priority, 2) > _PRIORITY_RANK.get(prev.max_priority, 2):
                prev.max_priority = item.max_priority
        else:
            merged.append(item)

    # Split any single oversized interval into overlapped sub-windows so Stage 2 stays sharp
    final_list: list[MergedInterval] = []
    for seg in merged:
        span = seg.end_sec - seg.start_sec
        if span <= max_interval_sec:
            final_list.append(seg)
            continue
        step = max(25.0, max_interval_sec - 10.0)
        t = seg.start_sec
        while t < seg.end_sec:
            sub_end = min(seg.end_sec, t + max_interval_sec)
            final_list.append(
                MergedInterval(
                    start_sec=t,
                    end_sec=sub_end,
                    briefs=list(seg.briefs),
                    max_priority=seg.max_priority,
                )
            )
            if sub_end >= seg.end_sec:
                break
            t += step

    return final_list


def _extract_chunk_intervals(
    coarse_res: CoarseScanResult,
    *,
    chunk_start_sec: float,
    chunk_duration_sec: float,
    video_duration_sec: float,
) -> list[tuple[float, float, str, str]]:
    if not coarse_res.is_gameplay:
        return []
    out: list[tuple[float, float, str, str]] = []
    for cand in coarse_res.candidates:
        rel_s = parse_timestamp(cand.start_time)
        rel_e = parse_timestamp(cand.end_time)
        if rel_e < rel_s:
            rel_s, rel_e = rel_e, rel_s
        if rel_s >= chunk_duration_sec:
            continue
        rel_s = max(0.0, min(chunk_duration_sec - 1.0, rel_s))
        rel_e = max(rel_s + 1.0, min(chunk_duration_sec, rel_e))
        abs_start = chunk_start_sec + rel_s
        abs_end = min(video_duration_sec, chunk_start_sec + rel_e)
        out.append((round(abs_start, 2), round(abs_end, 2), cand.brief, cand.priority))
    return out


def _fmt_bytes_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.2f} MB"


@dataclass
class ScanSummary:
    video_path: Path
    skipped: bool
    coarse_chunks: int = 0
    reused_chunks: int = 0
    candidate_intervals: int = 0
    saved_highlights: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cost_cny: float = 0.0
    uploaded_bytes: int = 0
    upload_count: int = 0
    duplicate_uploads: int = 0


class ApexMatchScanner:
    """Orchestrates two-pass Gemini scanning for full-match Apex VODs."""

    def __init__(
        self,
        config: AppConfig,
        db: HighlightDatabase,
        analyzer: Optional[GeminiVideoAnalyzer] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ):
        self.config = config
        self.db = db
        self.analyzer = analyzer or GeminiVideoAnalyzer(config)
        self.progress_cb = progress_cb or (lambda msg: None)

    def _log(self, msg: str) -> None:
        self.progress_cb(msg)

    def _compute_coarse_versions(self) -> tuple[str, str, str, str]:
        proxy_spec = {
            "proxy_version": COARSE_PROXY_VERSION,
            "coarse_crf": COARSE_PROXY_CRF,
            **self.config.proxy.model_dump(
                include={
                    "coarse_height",
                    "coarse_fps",
                    "coarse_audio_bitrate",
                    "chunk_duration_sec",
                    "chunk_overlap_sec",
                    "min_audio_rms_db",
                }
            ),
        }
        proxy_signature = hashlib.sha256(
            json.dumps(proxy_spec, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]
        prompt_version = compute_coarse_prompt_version(
            COARSE_SYSTEM_PROMPT,
            build_coarse_user_prompt(1.0, 0),
        )
        schema_version = compute_schema_version(CoarseScanResult, prefix="coarse_schema_v2")
        coarse_spec = {
            "proxy_signature": proxy_signature,
            "model": self.config.gemini.coarse_model,
            "thinking_level": self.config.gemini.coarse_thinking_level,
            "processing": self.config.gemini.coarse_processing,
            "max_output_tokens": self.config.gemini.max_output_tokens,
            "prompt_version": prompt_version,
            "schema_version": schema_version,
        }
        coarse_signature = hashlib.sha256(
            json.dumps(coarse_spec, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]
        return proxy_signature, prompt_version, schema_version, coarse_signature

    def scan_video(
        self,
        video_path: Path,
        *,
        force: bool = False,
        stage: str = "all",
        window_ids: set[int] | None = None,
    ) -> ScanSummary:
        video_path = video_path.resolve()
        meta = probe_video(video_path)
        file_hash = compute_fast_file_hash(video_path)

        video_id = self.db.upsert_video(
            file_path=video_path,
            file_hash=file_hash,
            duration_sec=meta.duration_sec,
            width=meta.width,
            height=meta.height,
            fps=meta.fps,
            rescan=force and not window_ids,
        )

        if stage == "all" and not force:
            existing = self.db.get_scanned_video(file_hash)
            if existing is not None:
                self._log(
                    f"[跳过] 已扫描过 {video_path.name}（库中已有 {existing['highlight_count']} 条高光，使用 --force 可重扫）"
                )
                return ScanSummary(video_path=video_path, skipped=True)

        cache_dir = self.config.resolve_path(self.config.library.cache_dir)
        video_cache = cache_dir / file_hash
        video_cache.mkdir(parents=True, exist_ok=True)

        proxy_signature, coarse_prompt_ver, coarse_schema_ver, coarse_signature = self._compute_coarse_versions()
        fine_prompt_ver = compute_fine_prompt_version(
            FINE_SYSTEM_PROMPT,
            build_fine_user_prompt(1.0, ""),
        )
        fine_schema_ver = compute_schema_version(FineScanResult, prefix="fine_schema_v2")

        acc = UsageAccumulator(usd_to_cny=self.config.gemini.usd_to_cny)
        transfer = {"uploaded_bytes": 0, "upload_count": 0, "duplicate_uploads": 0}

        def record_failed(stage_name: str, usage: TokenUsage) -> None:
            self.db.record_usage(
                video_id=video_id,
                video_name=video_path.name,
                stage=stage_name,
                usage=usage,
                response_status="invalid_response",
            )
            acc.add(stage_name, usage)

        def make_upload_cb(
            stage_name: str,
            proxy_key: str,
            scan_run_id: str = "",
        ) -> Callable[[UploadedProxy, bool, str], None]:
            def _on_upload(uploaded: UploadedProxy, is_dup: bool, reason: str) -> None:
                effective_dup = self.db.record_upload(
                    video_id=video_id,
                    video_name=video_path.name,
                    file_hash=file_hash,
                    stage=stage_name,
                    proxy_key=proxy_key,
                    proxy_path=str(uploaded.local_path),
                    bytes_uploaded=uploaded.file_size_bytes,
                    is_duplicate=is_dup,
                    remote_name=uploaded.remote_name,
                    reason=reason,
                    scan_run_id=scan_run_id,
                )
                transfer["uploaded_bytes"] += uploaded.file_size_bytes
                transfer["upload_count"] += 1
                if effective_dup:
                    transfer["duplicate_uploads"] += 1

            return _on_upload

        # ---------- Stage 1: Coarse Scan (cloud per-chunk checkpoint OR experimental local hybrid) ----------
        raw_intervals: list[tuple[float, float, str, str]] = []
        chunks_count = 0
        reused_chunks = 0
        coarse_strategy = (self.config.proxy.coarse_strategy or "cloud").strip().lower()
        coarse_run_id = uuid4().hex

        if stage != "fine" and coarse_strategy == "hybrid":
            from .hybrid_coarse import propose_hybrid_candidates

            self._log(
                f"[Stage 1 · 混合粗扫] 正在本地提取低清全画面 + 高清 HUD 局部 + 音频变化 ({video_path.name})..."
            )
            hybrid_params = {
                "pad_before": self.config.proxy.fine_pad_before_sec,
                "pad_after": self.config.proxy.fine_pad_after_sec,
                "merge_gap": self.config.proxy.merge_gap_sec,
                "max_interval_sec": 75.0,
            }
            proposal = propose_hybrid_candidates(
                video_path,
                meta=meta,
                **hybrid_params,
            )
            self._log(
                f"  -> 音频候选 {len(proposal.audio_candidates)} / HUD局部 {len(proposal.hud_candidates)} / "
                f"低清动态 {len(proposal.visual_candidates)} -> 并集合并 {len(proposal.merged_intervals)} 段（0 云端上传）"
            )
            store_windows(
                self.db,
                video_id,
                proposal.merged_intervals,
                reset=force,
                source_strategy="hybrid",
                coarse_run_id=coarse_run_id,
            )
            record_coarse_batch(
                self.db,
                run_id=coarse_run_id,
                video_id=video_id,
                file_hash=file_hash,
                strategy="hybrid",
                intervals=proposal.merged_intervals,
                params=hybrid_params,
            )
        elif stage != "fine":
            if force:
                self.db.clear_coarse_chunks(file_hash, coarse_signature=coarse_signature)

            self._log(
                f"[Stage 1] 正在准备带时间码的低清代理块 ({video_path.name}, {meta.duration_sec / 60:.1f} 分钟)..."
            )
            chunks = make_coarse_chunks(
                video_path=video_path,
                meta=meta,
                cache_dir=cache_dir,
                video_hash=file_hash,
                chunk_duration_sec=self.config.proxy.chunk_duration_sec,
                overlap_sec=self.config.proxy.chunk_overlap_sec,
                target_height=self.config.proxy.coarse_height,
                target_fps=self.config.proxy.coarse_fps,
                audio_bitrate=self.config.proxy.coarse_audio_bitrate,
            )
            chunks_count = len(chunks)
            min_rms = self.config.proxy.min_audio_rms_db

            for chunk in chunks:
                c_start = round(chunk.source_start_sec, 3)
                c_end = round(chunk.source_end_sec, 3)
                cached = self.db.get_coarse_chunk(
                    file_hash=file_hash,
                    start_sec=c_start,
                    end_sec=c_end,
                    proxy_signature=proxy_signature,
                    model=self.config.gemini.coarse_model,
                    prompt_version=coarse_prompt_ver,
                    schema_version=coarse_schema_ver,
                    coarse_signature=coarse_signature,
                )
                if cached is not None:
                    self.db.mark_coarse_chunk_reused(int(cached["id"]))
                    reused_chunks += 1
                    if cached["skipped_silence"]:
                        self._log(
                            f"  · [复用块] 块 {chunk.index + 1}/{chunks_count} "
                            f"({chunk.source_start_sec / 60:.1f}m - {chunk.source_end_sec / 60:.1f}m) 已标记静音跳过"
                        )
                        continue
                    coarse_res = CoarseScanResult.model_validate_json(cached["result_json"])
                    extracted = _extract_chunk_intervals(
                        coarse_res,
                        chunk_start_sec=chunk.source_start_sec,
                        chunk_duration_sec=chunk.duration_sec,
                        video_duration_sec=meta.duration_sec,
                    )
                    raw_intervals.extend(extracted)
                    self._log(
                        f"  · [复用块] 块 {chunk.index + 1}/{chunks_count} "
                        f"({chunk.source_start_sec / 60:.1f}m - {chunk.source_end_sec / 60:.1f}m) "
                        f"复用 {len(extracted)} 个候选交火段（0 上传 / 0 推理）"
                    )
                    continue

                if min_rms is not None and chunk.rms_db is not None and chunk.rms_db < min_rms:
                    self._log(
                        f"  · 块 {chunk.index + 1}/{chunks_count} "
                        f"({chunk.source_start_sec:.0f}s-{chunk.source_end_sec:.0f}s) 近乎静音 ({chunk.rms_db} dB)，已跳过"
                    )
                    self.db.save_coarse_chunk(
                        video_id=video_id,
                        file_hash=file_hash,
                        chunk_index=chunk.index,
                        start_sec=c_start,
                        end_sec=c_end,
                        duration_sec=chunk.duration_sec,
                        proxy_signature=proxy_signature,
                        model=self.config.gemini.coarse_model,
                        prompt_version=coarse_prompt_ver,
                        schema_version=coarse_schema_ver,
                        coarse_signature=coarse_signature,
                        result_json=CoarseScanResult(is_gameplay=False, candidates=[]).model_dump_json(),
                        skipped_silence=True,
                    )
                    continue

                self._log(
                    f"  · Gemini 粗扫块 {chunk.index + 1}/{chunks_count} "
                    f"({chunk.source_start_sec / 60:.1f}m - {chunk.source_end_sec / 60:.1f}m)..."
                )
                coarse_res, usage = self.analyzer.analyze_video_with_usage(
                    video_path=chunk.path,
                    system_prompt=COARSE_SYSTEM_PROMPT,
                    user_prompt=build_coarse_user_prompt(chunk.duration_sec, chunk.index),
                    response_model=CoarseScanResult,
                    on_invalid_usage=lambda u: record_failed("stage1_coarse", u),
                    on_upload=make_upload_cb("stage1_coarse", chunk.path.name, scan_run_id=coarse_run_id),
                    model=self.config.gemini.coarse_model,
                    thinking_level=self.config.gemini.coarse_thinking_level,
                    processing_mode=self.config.gemini.coarse_processing,
                    sample_fps=self.config.proxy.coarse_fps,
                )
                acc.add("stage1_coarse", usage)
                self.db.record_usage(
                    video_id=video_id,
                    video_name=video_path.name,
                    stage="stage1_coarse",
                    usage=usage,
                )
                self.db.save_coarse_chunk(
                    video_id=video_id,
                    file_hash=file_hash,
                    chunk_index=chunk.index,
                    start_sec=c_start,
                    end_sec=c_end,
                    duration_sec=chunk.duration_sec,
                    proxy_signature=proxy_signature,
                    model=self.config.gemini.coarse_model,
                    prompt_version=coarse_prompt_ver,
                    schema_version=coarse_schema_ver,
                    coarse_signature=coarse_signature,
                    result_json=coarse_res.model_dump_json(),
                    skipped_silence=False,
                )

                if not coarse_res.is_gameplay:
                    self._log(f"    -> 非游戏对局画面（大厅/加载），跳过 [{usage.short_str()}]")
                    continue

                extracted = _extract_chunk_intervals(
                    coarse_res,
                    chunk_start_sec=chunk.source_start_sec,
                    chunk_duration_sec=chunk.duration_sec,
                    video_duration_sec=meta.duration_sec,
                )
                raw_intervals.extend(extracted)
                self._log(f"    -> 发现 {len(extracted)} 个候选交火段 [{usage.short_str()}]")

            merged = merge_candidate_intervals(
                raw_intervals,
                video_duration_sec=meta.duration_sec,
                pad_before=self.config.proxy.fine_pad_before_sec,
                pad_after=self.config.proxy.fine_pad_after_sec,
                merge_gap=self.config.proxy.merge_gap_sec,
            )
            store_windows(
                self.db,
                video_id,
                merged,
                reset=force,
                source_strategy="cloud",
                coarse_run_id=coarse_run_id,
            )
            record_coarse_batch(
                self.db,
                run_id=coarse_run_id,
                video_id=video_id,
                file_hash=file_hash,
                strategy="cloud",
                intervals=merged,
                params={
                    "pad_before": self.config.proxy.fine_pad_before_sec,
                    "pad_after": self.config.proxy.fine_pad_after_sec,
                    "merge_gap": self.config.proxy.merge_gap_sec,
                    "coarse_fps": self.config.proxy.coarse_fps,
                    "coarse_model": self.config.gemini.coarse_model,
                },
            )

        windows = windows_for(self.db, video_id)
        if window_ids and not window_ids.issubset({w["id"] for w in windows}):
            raise ValueError("区间 ID 与当前录像不符")
        if force and window_ids:
            with self.db._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                changed = conn.executemany(
                    "UPDATE review_windows SET pending=1 WHERE id=? AND video_id=?",
                    [(wid, video_id) for wid in window_ids],
                )
                if changed.rowcount != len(window_ids):
                    raise ValueError("区间 ID 与当前录像不符")
                conn.execute("UPDATE source_videos SET scan_complete=0 WHERE id=?", (video_id,))
        if (
            stage == "fine"
            and not force
            and self.db.get_scanned_video(file_hash)
            and not any(w["pending"] for w in windows)
        ):
            return ScanSummary(video_path, skipped=True)
        if stage == "coarse":
            self._log("粗扫区间：" + ", ".join(str(w["id"]) for w in windows))
            return ScanSummary(
                video_path=video_path,
                skipped=False,
                coarse_chunks=chunks_count,
                reused_chunks=reused_chunks,
                candidate_intervals=len(windows),
                saved_highlights=0,
                input_tokens=acc.total_input_tokens,
                output_tokens=acc.total_output_tokens,
                cost_usd=acc.total_cost_usd,
                cost_cny=acc.total_cost_cny,
                uploaded_bytes=transfer["uploaded_bytes"],
                upload_count=transfer["upload_count"],
                duplicate_uploads=transfer["duplicate_uploads"],
            )

        self._log(f"[Stage 2] 合并后共 {len(windows)} 个候选团战，开始高帧率精析与打分...")

        # ---------- Stage 2: Fine Analysis ----------
        fine_dir = video_cache / "fine_v2"
        fine_records: list[HighlightRecord] = []

        for idx, window in enumerate(windows):
            if window_ids and window["id"] not in window_ids:
                continue
            if not window["pending"] and not force:
                continue
            interval = MergedInterval(window["start"], window["end"], [window["hint"]])
            clip_dur = interval.end_sec - interval.start_sec
            fine_proxy_path = fine_dir / f"cand_{idx:03d}_{int(interval.start_sec)}_{int(interval.end_sec)}.mp4"
            fine_proxy_path = cut_fine_proxy(
                video_path=video_path,
                meta=meta,
                start_sec=interval.start_sec,
                end_sec=interval.end_sec,
                output_path=fine_proxy_path,
                cache=True,
                target_height=self.config.proxy.fine_height,
                target_fps=self.config.proxy.fine_fps,
                audio_bitrate=self.config.proxy.fine_audio_bitrate,
                crf=self.config.proxy.fine_crf,
            )

            self._log(
                f"  · 精析候选 {idx + 1}/{len(windows)} "
                f"[{interval.start_sec:.1f}s - {interval.end_sec:.1f}s] ({interval.hint or '团战'})..."
            )
            raw_fine_res, usage = self.analyzer.analyze_video_with_usage(
                video_path=fine_proxy_path,
                system_prompt=FINE_SYSTEM_PROMPT,
                user_prompt=build_fine_user_prompt(clip_dur, interval.hint),
                response_model=FineScanResult,
                on_invalid_usage=lambda u: record_failed("stage2_fine", u),
                on_upload=make_upload_cb(
                    "stage2_fine",
                    fine_proxy_path.name,
                    scan_run_id=str(window.get("coarse_run_id") or ""),
                ),
                model=self.config.gemini.fine_model,
                thinking_level=self.config.gemini.fine_thinking_level,
                processing_mode="static",
                sample_fps=self.config.proxy.fine_fps,
            )
            acc.add("stage2_fine", usage)
            self.db.record_usage(
                video_id=video_id,
                video_name=video_path.name,
                stage="stage2_fine",
                usage=usage,
            )
            self._log(f"    -> 完成精析 [{usage.short_str()}]")

            if compute_fast_file_hash(video_path) != file_hash:
                raise RuntimeError(f"扫描期间录像发生变化: {video_path}")
            evaluation = evaluate_fine_result(
                raw_fine_res,
                window_start=interval.start_sec,
                window_end=interval.end_sec,
            )
            save_analysis(
                self.db,
                video_id,
                interval.start_sec,
                interval.end_sec,
                evaluation.resolved_result,
                interval.hint,
                window_id=window["id"],
                raw_result=raw_fine_res,
                evaluation=evaluation,
                model=self.config.gemini.fine_model,
                prompt_version=fine_prompt_ver,
                schema_version=fine_schema_ver,
                rule_version=evaluation.rule_version,
            )

        windows = windows_for(self.db, video_id)
        saved = []
        if not any(w["pending"] for w in windows):
            for window in windows:
                fine_records.extend(archive_scene_records(video_path, window, self.config.library.min_score_to_keep))
            saved = self.db.add_highlights(
                video_id, fine_records, replace=bool(windows) or force, preserve_on_empty_scan=not windows,
            )
        self._log(
            f"[完成] {video_path.name} 共入库 {len(saved)} 条高质量高光片段 | "
            f"模型消耗: in={acc.total_input_tokens / 1000:.1f}K, out+think={acc.total_output_tokens / 1000:.1f}K, "
            f"约 ${acc.total_cost_usd:.4f} (¥{acc.total_cost_cny:.2f}) | "
            f"上传流量: {_fmt_bytes_mb(transfer['uploaded_bytes'])} "
            f"(上传 {transfer['upload_count']} 次, 重复 {transfer['duplicate_uploads']} 次, 复用块 {reused_chunks})"
        )
        return ScanSummary(
            video_path=video_path,
            skipped=False,
            coarse_chunks=chunks_count,
            reused_chunks=reused_chunks,
            candidate_intervals=len(windows),
            saved_highlights=len(saved),
            input_tokens=acc.total_input_tokens,
            output_tokens=acc.total_output_tokens,
            cost_usd=acc.total_cost_usd,
            cost_cny=acc.total_cost_cny,
            uploaded_bytes=transfer["uploaded_bytes"],
            upload_count=transfer["upload_count"],
            duplicate_uploads=transfer["duplicate_uploads"],
        )
