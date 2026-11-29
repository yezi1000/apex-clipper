"""Two-pass full-match Apex Legends highlight scanner with checkpoint caching."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable, Optional

from .materials import save_analysis, scene_records, store_windows, windows_for
from .config import AppConfig
from .database import HighlightDatabase
from .ffmpeg_utils import (
    compute_fast_file_hash,
    cut_fine_proxy,
    make_coarse_chunks,
    probe_video,
)
from .gemini_client import GeminiVideoAnalyzer
from .pricing import TokenUsage, UsageAccumulator
from .prompts import (
    COARSE_SYSTEM_PROMPT,
    FINE_SYSTEM_PROMPT,
    build_coarse_user_prompt,
    build_fine_user_prompt,
)
from .schemas import CoarseScanResult, FineScanResult, HighlightRecord, parse_timestamp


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


@dataclass
class ScanSummary:
    video_path: Path
    skipped: bool
    coarse_chunks: int = 0
    candidate_intervals: int = 0
    saved_highlights: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cost_cny: float = 0.0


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

    def scan_video(self, video_path: Path, *, force: bool = False, stage: str = "all",
                   window_ids: set[int] | None = None) -> ScanSummary:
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
            rescan=force,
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
        coarse_settings = (
            self.config.proxy.model_dump(include={
                "coarse_height", "coarse_fps", "coarse_audio_bitrate", "chunk_duration_sec",
                "chunk_overlap_sec", "min_audio_rms_db",
            }),
            self.config.gemini.model_dump(include={
                "coarse_model", "coarse_thinking_level", "coarse_processing", "max_output_tokens",
            }),
            COARSE_SYSTEM_PROMPT, build_coarse_user_prompt(1.0, 0), CoarseScanResult.model_json_schema(),
        )
        signature = hashlib.sha256(json.dumps(coarse_settings, sort_keys=True).encode()).hexdigest()[:16]
        coarse_cache_file = video_cache / f"stage1_candidates_{signature}.json"

        acc = UsageAccumulator(usd_to_cny=self.config.gemini.usd_to_cny)

        def record_failed(stage: str, usage: TokenUsage) -> None:
            self.db.record_usage(video_id=video_id, video_name=video_path.name, stage=stage,
                                 usage=usage, response_status="invalid_response")
            acc.add(stage, usage)

        # ---------- Stage 1: Coarse Scan ----------
        raw_intervals: list[tuple[float, float, str, str]] = []
        chunks_count = 0

        if stage != "fine":
            if force:
                coarse_cache_file.unlink(missing_ok=True)
            try:
                cached = json.loads(coarse_cache_file.read_text(encoding="utf-8"))
            except FileNotFoundError:
                cached = None
            if cached is not None:
                raw_intervals = [tuple(x) for x in cached.get("raw_intervals", [])]
                chunks_count = int(cached.get("chunks_count", 0))
                self._log(f"[Stage 1 命中缓存] 复用 {len(raw_intervals)} 个粗筛候选段")
            else:
                self._log(
                    f"[Stage 1] 正在生成带时间码的低清代理块 ({video_path.name}, {meta.duration_sec / 60:.1f} 分钟)..."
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
                    if min_rms is not None and chunk.rms_db is not None and chunk.rms_db < min_rms:
                        self._log(
                            f"  · 块 {chunk.index + 1}/{chunks_count} ({chunk.source_start_sec:.0f}s-{chunk.source_end_sec:.0f}s) 近乎静音 ({chunk.rms_db} dB)，已跳过"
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
                        on_invalid_usage=lambda usage: record_failed("stage1_coarse", usage),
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

                    if not coarse_res.is_gameplay:
                        self._log(f"    -> 非游戏对局画面（大厅/加载），跳过 [{usage.short_str()}]")
                        continue

                    valid_in_chunk = 0
                    for cand in coarse_res.candidates:
                        rel_s = parse_timestamp(cand.start_time)
                        rel_e = parse_timestamp(cand.end_time)
                        if rel_e < rel_s:
                            rel_s, rel_e = rel_e, rel_s
                        # Strictly clamp to this chunk's real duration
                        if rel_s >= chunk.duration_sec:
                            continue
                        rel_s = max(0.0, min(chunk.duration_sec - 1.0, rel_s))
                        rel_e = max(rel_s + 1.0, min(chunk.duration_sec, rel_e))

                        abs_start = chunk.source_start_sec + rel_s
                        abs_end = min(meta.duration_sec, chunk.source_start_sec + rel_e)
                        raw_intervals.append((round(abs_start, 2), round(abs_end, 2), cand.brief, cand.priority))
                        valid_in_chunk += 1

                    self._log(f"    -> 发现 {valid_in_chunk} 个候选交火段 [{usage.short_str()}]")

                with NamedTemporaryFile(mode="w", encoding="utf-8", dir=video_cache, delete=False) as checkpoint:
                    json.dump({"chunks_count": chunks_count, "raw_intervals": raw_intervals}, checkpoint)
                Path(checkpoint.name).replace(coarse_cache_file)

            merged = merge_candidate_intervals(
                raw_intervals,
                video_duration_sec=meta.duration_sec,
                pad_before=self.config.proxy.fine_pad_before_sec,
                pad_after=self.config.proxy.fine_pad_after_sec,
                merge_gap=self.config.proxy.merge_gap_sec,
            )
            store_windows(self.db, video_id, merged, reset=force)
        windows = windows_for(self.db, video_id)
        if window_ids and not window_ids.issubset({w["id"] for w in windows}):
            raise ValueError("区间 ID 与当前录像不符")
        if stage == "fine" and not force and self.db.get_scanned_video(file_hash) and not any(w["pending"] for w in windows):
            return ScanSummary(video_path, skipped=True)
        if stage == "coarse":
            self._log("粗扫区间：" + ", ".join(str(w["id"]) for w in windows))
            return ScanSummary(video_path, False, chunks_count, len(windows), 0, acc.total_input_tokens,
                               acc.total_output_tokens, acc.total_cost_usd, acc.total_cost_cny)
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
            fine_res, usage = self.analyzer.analyze_video_with_usage(
                video_path=fine_proxy_path,
                system_prompt=FINE_SYSTEM_PROMPT,
                user_prompt=build_fine_user_prompt(clip_dur, interval.hint),
                response_model=FineScanResult,
                on_invalid_usage=lambda usage: record_failed("stage2_fine", usage),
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
            save_analysis(self.db, video_id, interval.start_sec, interval.end_sec, fine_res, interval.hint,
                          window_id=window["id"])

        windows = windows_for(self.db, video_id)
        saved = []
        if not any(w["pending"] for w in windows):
            for window in windows:
                result = FineScanResult.model_validate_json(window["result"])
                for valid, record in scene_records(video_path, window["start"], window["end"], result):
                    if valid and record.score >= self.config.library.min_score_to_keep:
                        fine_records.append(record)
            saved = self.db.add_highlights(video_id, fine_records, replace=True)
        self._log(
            f"[完成] {video_path.name} 共入库 {len(saved)} 条高质量高光片段 | "
            f"本次消耗: in={acc.total_input_tokens / 1000:.1f}K, out+think={acc.total_output_tokens / 1000:.1f}K, "
            f"约 ${acc.total_cost_usd:.4f} (¥{acc.total_cost_cny:.2f})"
        )
        return ScanSummary(
            video_path=video_path,
            skipped=False,
            coarse_chunks=chunks_count,
            candidate_intervals=len(windows),
            saved_highlights=len(saved),
            input_tokens=acc.total_input_tokens,
            output_tokens=acc.total_output_tokens,
            cost_usd=acc.total_cost_usd,
            cost_cny=acc.total_cost_cny,
        )
