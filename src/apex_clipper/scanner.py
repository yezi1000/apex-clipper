"""Two-pass full-match Apex Legends highlight scanner with checkpoint caching."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .config import AppConfig
from .database import HighlightDatabase
from .ffmpeg_utils import (
    compute_fast_file_hash,
    cut_fine_proxy,
    make_coarse_chunks,
    probe_video,
)
from .gemini_client import GeminiVideoAnalyzer
from .pricing import UsageAccumulator
from .prompts import (
    COARSE_SYSTEM_PROMPT,
    FINE_SYSTEM_PROMPT,
    build_coarse_user_prompt,
    build_fine_user_prompt,
)
from .schemas import CoarseScanResult, FineScanResult, HighlightRecord, KillEvent, parse_timestamp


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

    def scan_video(self, video_path: Path, *, force: bool = False) -> ScanSummary:
        video_path = video_path.resolve()
        meta = probe_video(video_path)
        file_hash = compute_fast_file_hash(video_path)

        if not force:
            existing = self.db.get_scanned_video(file_hash)
            if existing is not None:
                self._log(
                    f"[跳过] 已扫描过 {video_path.name}（库中已有 {existing['highlight_count']} 条高光，使用 --force 可重扫）"
                )
                return ScanSummary(video_path=video_path, skipped=True)

        cache_dir = self.config.resolve_path(self.config.library.cache_dir)
        video_cache = cache_dir / file_hash
        video_cache.mkdir(parents=True, exist_ok=True)
        coarse_cache_file = video_cache / "stage1_candidates_v2.json"

        video_id = self.db.upsert_video(
            file_path=video_path,
            file_hash=file_hash,
            duration_sec=meta.duration_sec,
            width=meta.width,
            height=meta.height,
            fps=meta.fps,
            clear_existing_highlights=force,
        )
        acc = UsageAccumulator(usd_to_cny=self.config.gemini.usd_to_cny)

        # ---------- Stage 1: Coarse Scan ----------
        raw_intervals: list[tuple[float, float, str, str]] = []
        chunks_count = 0

        if coarse_cache_file.exists() and not force:
            cached = json.loads(coarse_cache_file.read_text(encoding="utf-8"))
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

            coarse_cache_file.write_text(
                json.dumps(
                    {"chunks_count": chunks_count, "raw_intervals": raw_intervals},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

        merged = merge_candidate_intervals(
            raw_intervals,
            video_duration_sec=meta.duration_sec,
            pad_before=self.config.proxy.fine_pad_before_sec,
            pad_after=self.config.proxy.fine_pad_after_sec,
            merge_gap=self.config.proxy.merge_gap_sec,
        )
        self._log(f"[Stage 2] 合并后共 {len(merged)} 个候选团战，开始高帧率精析与打分...")

        # ---------- Stage 2: Fine Analysis ----------
        fine_dir = video_cache / "fine_v2"
        fine_records: list[HighlightRecord] = []

        for idx, interval in enumerate(merged):
            clip_dur = interval.end_sec - interval.start_sec
            fine_proxy_path = fine_dir / f"cand_{idx:03d}_{int(interval.start_sec)}_{int(interval.end_sec)}.mp4"
            cut_fine_proxy(
                video_path=video_path,
                meta=meta,
                start_sec=interval.start_sec,
                end_sec=interval.end_sec,
                output_path=fine_proxy_path,
                target_height=self.config.proxy.fine_height,
                target_fps=self.config.proxy.fine_fps,
                audio_bitrate=self.config.proxy.fine_audio_bitrate,
            )

            self._log(
                f"  · 精析候选 {idx + 1}/{len(merged)} "
                f"[{interval.start_sec:.1f}s - {interval.end_sec:.1f}s] ({interval.hint or '团战'})..."
            )
            fine_res, usage = self.analyzer.analyze_video_with_usage(
                video_path=fine_proxy_path,
                system_prompt=FINE_SYSTEM_PROMPT,
                user_prompt=build_fine_user_prompt(clip_dur, interval.hint),
                response_model=FineScanResult,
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

            for hl in fine_res.highlights:
                if not hl.is_valid_highlight:
                    continue
                if hl.score < self.config.library.min_score_to_keep:
                    continue

                raw_s = parse_timestamp(hl.clip_start)
                raw_e = parse_timestamp(hl.clip_end)
                raw_p = parse_timestamp(hl.peak_moment)
                if raw_e < raw_s:
                    raw_s, raw_e = raw_e, raw_s

                rel_start = max(0.0, min(clip_dur - 0.5, raw_s))
                rel_end = max(rel_start + 1.0, min(clip_dur, raw_e))
                rel_peak = max(rel_start, min(rel_end, raw_p))

                abs_start = max(0.0, min(meta.duration_sec - 0.5, interval.start_sec + rel_start))
                abs_end = max(abs_start + 1.0, min(meta.duration_sec, interval.start_sec + rel_end))
                abs_peak = max(abs_start, min(abs_end, interval.start_sec + rel_peak))

                abs_kills: list[KillEvent] = []
                for k in hl.kills:
                    k_rel = parse_timestamp(k.time)
                    kt = max(abs_start, min(abs_end, interval.start_sec + k_rel))
                    abs_kills.append(
                        KillEvent(
                            time_sec=round(kt, 2),
                            event_type=k.event_type,
                            is_headshot=k.is_headshot,
                            is_one_clip=k.is_one_clip,
                            weapon=k.weapon,
                            note=k.note,
                        )
                    )

                fine_records.append(
                    HighlightRecord(
                        source_video=str(video_path),
                        video_name=video_path.name,
                        start_sec=round(abs_start, 2),
                        end_sec=round(abs_end, 2),
                        peak_moment_sec=round(abs_peak, 2),
                        duration_sec=round(abs_end - abs_start, 2),
                        score=round(hl.score, 2),
                        category=hl.category,
                        knock_count=hl.knock_count,
                        headshot_count=hl.headshot_count,
                        is_squad_wipe=hl.is_squad_wipe,
                        is_clutch=hl.is_clutch,
                        is_shield_swap=hl.is_shield_swap,
                        has_movement_tech=hl.has_movement_tech,
                        legend=hl.legend,
                        weapons=hl.weapons,
                        tags=hl.tags,
                        hook_caption=hl.hook_caption,
                        reason=hl.reason,
                        kills=abs_kills,
                    )
                )

        saved = self.db.add_highlights(video_id, fine_records)
        self._log(
            f"[完成] {video_path.name} 共入库 {len(saved)} 条高质量高光片段 | "
            f"本次消耗: in={acc.total_input_tokens / 1000:.1f}K, out+think={acc.total_output_tokens / 1000:.1f}K, "
            f"约 ${acc.total_cost_usd:.4f} (¥{acc.total_cost_cny:.2f})"
        )
        return ScanSummary(
            video_path=video_path,
            skipped=False,
            coarse_chunks=chunks_count,
            candidate_intervals=len(merged),
            saved_highlights=len(saved),
            input_tokens=acc.total_input_tokens,
            output_tokens=acc.total_output_tokens,
            cost_usd=acc.total_cost_usd,
            cost_cny=acc.total_cost_cny,
        )
