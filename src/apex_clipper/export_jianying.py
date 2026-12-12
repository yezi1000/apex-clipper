"""JianYing (CapCut) native draft exporter built on pyJianYingDraft 0.3.x."""

from __future__ import annotations

import shutil
import threading
from tempfile import TemporaryDirectory
from uuid import uuid4
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from pyJianYingDraft import (
    AudioMaterial,
    AudioSegment,
    ClipSettings,
    DraftFolder,
    SEC,
    TextBorder,
    TextSegment,
    TextStyle,
    Timerange,
    TrackSpec,
    TrackType,
    VideoMaterial,
    VideoSegment,
)

from .beat_sync import PlannedClip
from .config import AppConfig
from .ffmpeg_utils import ExportCancelledError


def _sec_to_us(seconds: float) -> int:
    return max(0, int(round(seconds * SEC)))


def export_jianying_draft(
    planned_clips: list[PlannedClip],
    config: AppConfig,
    *,
    draft_name: Optional[str] = None,
    draft_root: Optional[str | Path] = None,
    bgm_path: Optional[str | Path] = None,
    bgm_start_sec: float = 0.0,
    aspect: str = "16:9",
    fps: Optional[int] = None,
    add_captions: bool = True,
    allow_replace: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
    event_cb: Optional[Callable[[dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Path:
    """
    Generate a native JianYing draft referencing original HD Apex VODs directly (zero quality loss),
    aligned to BGM beats with volume ducking keyframes and Apex kill captions.
    """
    log = progress_cb or (lambda m: None)
    if cancel_event is not None and cancel_event.is_set():
        raise ExportCancelledError("导出已取消")
    if not planned_clips:
        raise ValueError("没有可导出到剪映草稿的高光片段。")

    root = Path(draft_root).expanduser().resolve() if draft_root else config.resolve_jianying_draft_root()
    root.mkdir(parents=True, exist_ok=True)

    name = draft_name or f"Apex集锦_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if not name.strip() or Path(name).name != name or name.endswith((".", " ")):
        raise ValueError("草稿名必须是单个文件夹名称")
    target = root / name
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        raise ValueError(f"草稿目标不是普通目录: {target}")
    if target.exists() and not allow_replace:
        raise FileExistsError(f"草稿已存在: {target}。请换名或显式使用 --overwrite")
    if target.exists() and not (target / "draft_content.json").is_file():
        raise ValueError(f"同名目录缺少 draft_content.json，无法覆盖: {target}")
    with TemporaryDirectory(dir=root, prefix=".apex-build-") as staging:
        staged = _build_draft(
            planned_clips,
            config,
            Path(staging),
            name,
            bgm_path,
            bgm_start_sec,
            aspect,
            fps,
            add_captions,
            log,
            event_cb=event_cb,
            cancel_event=cancel_event,
        )
        if cancel_event is not None and cancel_event.is_set():
            raise ExportCancelledError("导出已取消")
        if event_cb is not None:
            event_cb(
                {
                    "stage": "finalizing",
                    "stage_label": "正在提交剪映草稿目录...",
                    "progress": 96.0,
                    "clip_index": len(planned_clips),
                    "clip_total": len(planned_clips),
                }
            )
        backup = root / f".apex-backup-{uuid4().hex}"
        if allow_replace and target.exists():
            target.rename(backup)
        try:
            staged.rename(target)
        except OSError:
            if backup.exists() and not target.exists():
                backup.rename(target)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    if event_cb is not None:
        event_cb(
            {
                "stage": "finalizing",
                "stage_label": "剪映草稿已生成",
                "progress": 100.0,
                "clip_index": len(planned_clips),
                "clip_total": len(planned_clips),
            }
        )
    log(f"剪映草稿已生成: {target}")
    return target


def _build_draft(
    planned_clips: list[PlannedClip],
    config: AppConfig,
    root: Path,
    name: str,
    bgm_path: Optional[str | Path],
    bgm_start_sec: float,
    aspect: str,
    fps: Optional[int],
    add_captions: bool,
    log: Callable[[str], None],
    *,
    event_cb: Optional[Callable[[dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Path:
    total_clips = len(planned_clips)

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise ExportCancelledError("导出已取消")

    def _emit(stage: str, stage_label: str, progress: float, clip_index: int = 0) -> None:
        if event_cb is not None:
            event_cb(
                {
                    "stage": stage,
                    "stage_label": stage_label,
                    "progress": round(max(0.0, min(100.0, progress)), 1),
                    "clip_index": clip_index,
                    "clip_total": total_clips,
                }
            )

    target_fps = fps or config.export.default_fps
    width, height = (1080, 1920) if aspect == "9:16" else (1920, 1080)

    _emit("building_draft", "正在初始化剪映工程与轨道...", 5.0, 0)
    folder = DraftFolder(str(root))
    script = folder.create_draft(
        name,
        width=width,
        height=height,
        fps=target_fps,
        maintrack_adsorb=True,
    )

    video_track = script.append_track(TrackSpec(TrackType.video, "apex_main"))
    text_track = script.append_track(TrackSpec(TrackType.text, "apex_captions")) if add_captions else None
    bgm_track = script.append_track(TrackSpec(TrackType.audio, "bgm_track")) if bgm_path else None

    # Cache VideoMaterial per source file to avoid redundant mediainfo probes
    video_materials: dict[str, VideoMaterial] = {}
    cursor_us = 0
    peak_offsets_us: list[int] = []
    last_text_end_us = 0

    for idx, clip in enumerate(planned_clips):
        _check_cancel()
        src_path = str(Path(clip.record.source_video).resolve())
        if not Path(src_path).exists():
            raise FileNotFoundError(f"原视频不存在: {src_path}")

        if src_path not in video_materials:
            video_materials[src_path] = VideoMaterial(src_path)
        mat = video_materials[src_path]

        src_start_us = _sec_to_us(clip.source_start_sec)
        src_end_us = _sec_to_us(clip.source_end_sec)
        # Clamp strictly within material duration reported by mediainfo
        src_end_us = min(src_end_us, mat.duration)
        if src_start_us >= src_end_us:
            src_start_us = max(0, src_end_us - _sec_to_us(1.0))
        dur_us = src_end_us - src_start_us
        if dur_us <= 100_000:  # < 0.1s
            continue

        clip_settings = None
        if aspect == "9:16" and mat.width > mat.height:
            # Zoom 16:9 Apex gameplay to fill 9:16 vertical frame centered on crosshair
            scale = (height / float(mat.height)) / (width / float(mat.width))
            clip_settings = ClipSettings(scale_x=round(scale, 3), scale_y=round(scale, 3))

        v_seg = VideoSegment(
            mat,
            target_timerange=Timerange(cursor_us, dur_us),
            source_timerange=Timerange(src_start_us, dur_us),
            volume=config.export.game_audio_volume,
            clip_settings=clip_settings,
        )
        script.add_segment(v_seg, video_track)

        rel_peak_us = _sec_to_us(max(0.0, clip.timeline_peak_sec - clip.timeline_start_sec))
        rel_peak_us = min(rel_peak_us, dur_us)
        tl_peak_us = cursor_us + rel_peak_us
        peak_offsets_us.append(tl_peak_us)

        if text_track is not None and clip.record.hook_caption.strip():
            # Show caption starting right before peak_moment without overlapping previous text segment
            txt_start_us = max(last_text_end_us + 50_000, tl_peak_us - _sec_to_us(0.5))
            txt_dur_us = min(_sec_to_us(2.2), (cursor_us + dur_us) - txt_start_us)
            if txt_dur_us >= _sec_to_us(0.6):
                caption = clip.record.hook_caption.strip()
                t_seg = TextSegment(
                    caption,
                    Timerange(txt_start_us, txt_dur_us),
                    style=TextStyle(size=8.5, bold=True, color=(1.0, 1.0, 1.0), align=1),
                    border=TextBorder(color=(0.0, 0.0, 0.0), width=45.0),
                    clip_settings=ClipSettings(transform_y=-0.68 if aspect == "16:9" else -0.52),
                )
                script.add_segment(t_seg, text_track)
                last_text_end_us = txt_start_us + txt_dur_us

        clip_label = clip.record.hook_caption or clip.record.category
        log(f"  · 写入剪映轨道 {idx + 1}/{total_clips}: #{clip.record.id} {clip_label}")
        _emit(
            "building_draft",
            f"正在写入剪映轨道 {idx + 1}/{total_clips}: {clip_label}",
            10.0 + 70.0 * ((idx + 1) / max(1, total_clips)),
            idx + 1,
        )
        cursor_us += dur_us

    total_dur_us = cursor_us

    if bgm_track is not None and bgm_path is not None and total_dur_us > 0:
        _check_cancel()
        _emit("writing_bgm", "正在写入 BGM 节拍与击杀闪避关键帧...", 85.0, total_clips)
        bgm_resolved = str(Path(bgm_path).expanduser().resolve())
        bgm_mat = AudioMaterial(bgm_resolved)
        bgm_cursor_us = 0
        first_src_start_us = min(_sec_to_us(bgm_start_sec), max(0, bgm_mat.duration - _sec_to_us(1.0)))
        seg_idx = 0

        while bgm_cursor_us < total_dur_us:
            _check_cancel()
            remaining_us = total_dur_us - bgm_cursor_us
            src_start = first_src_start_us if seg_idx == 0 else 0
            avail_us = max(0, bgm_mat.duration - src_start)
            if avail_us <= 100_000:
                src_start = 0
                avail_us = bgm_mat.duration
            piece_us = min(remaining_us, avail_us)
            if piece_us <= 100_000:
                break

            a_seg = AudioSegment(
                bgm_mat,
                target_timerange=Timerange(bgm_cursor_us, piece_us),
                source_timerange=Timerange(src_start, piece_us),
                volume=config.export.bgm_volume,
            )

            # Fade in on first segment and fade out on last segment
            fade_in = min(_sec_to_us(0.5), piece_us // 4) if seg_idx == 0 else 0
            fade_out = min(_sec_to_us(1.5), piece_us // 3) if (bgm_cursor_us + piece_us) >= total_dur_us else 0
            if fade_in > 0 or fade_out > 0:
                a_seg.add_fade(fade_in, fade_out)

            # Add automatic BGM ducking keyframes around Apex peak moments
            if config.export.duck_bgm_on_peak:
                base_v = config.export.bgm_volume
                duck_v = round(base_v * config.export.duck_bgm_factor, 3)
                win_us = _sec_to_us(config.export.duck_window_sec)
                for pt_us in peak_offsets_us:
                    if bgm_cursor_us < pt_us < (bgm_cursor_us + piece_us):
                        rel_pt = pt_us - bgm_cursor_us
                        t0 = max(0, rel_pt - int(win_us * 0.6))
                        t1 = max(t0 + 20_000, rel_pt - int(win_us * 0.2))
                        t2 = min(piece_us, rel_pt + int(win_us * 0.4))
                        t3 = min(piece_us, rel_pt + int(win_us * 0.9))
                        a_seg.add_keyframe(t0, base_v)
                        a_seg.add_keyframe(t1, duck_v)
                        a_seg.add_keyframe(t2, duck_v)
                        a_seg.add_keyframe(t3, base_v)

            script.add_segment(a_seg, bgm_track)
            bgm_cursor_us += piece_us
            seg_idx += 1

    _check_cancel()
    _emit("finalizing", "正在保存草稿工程文件...", 92.0, total_clips)
    script.save()
    return root / name
