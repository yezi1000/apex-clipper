"""FFmpeg exporters: (1) categorized lossless archive clips, (2) full auto-montage MP4."""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional

from .beat_sync import PlannedClip
from .config import AppConfig
from .database import HighlightDatabase
from .ffmpeg_utils import (
    cut_clip,
    detect_best_encoder,
    encoder_quality_args,
    ensure_ffmpeg_available,
    probe_video,
    replace_file_atomic,
    validate_video_clip,
)
from .schemas import CATEGORY_FOLDER_MAP, HighlightRecord


def _sanitize_filename(text: str, max_len: int = 36) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", text).strip(" ._")
    if not cleaned:
        cleaned = "highlight"
    return cleaned[:max_len]


def _find_windows_cjk_font() -> Optional[Path]:
    candidates = [
        Path("C:/Windows/Fonts/msyhbd.ttc"),
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _escape_drawtext_path(p: Path) -> str:
    # FFmpeg filtergraph requires escaping ':' and '\'
    s = str(p.resolve()).replace("\\", "/")
    return s.replace(":", r"\:")


def _escape_drawtext_text(text: str) -> str:
    return (
        text.replace("\\", r"\\")
        .replace(":", r"\:")
        .replace("'", r"\'")
        .replace("%", r"\%")
    )


def _run_ffmpeg(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        tail = "\n".join(err.splitlines()[-15:])
        raise RuntimeError(f"FFmpeg 渲染失败:\n{tail}")


def _run_ffmpeg_atomic(
    cmd_without_output: list[str],
    destination: Path,
    *,
    expected_duration_sec: Optional[float] = None,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.stem}.tmp_",
        suffix=destination.suffix or ".mp4",
        delete=False,
    ) as tmp:
        staging = Path(tmp.name)
    try:
        _run_ffmpeg([*cmd_without_output, str(staging)])
        ok, reason = validate_video_clip(
            staging,
            expected_duration_sec=expected_duration_sec,
            min_duration_ratio=0.90,
        )
        if not ok:
            raise RuntimeError(f"合集导出校验失败 ({destination.name}): {reason}")
        replace_file_atomic(staging, destination)
    finally:
        staging.unlink(missing_ok=True)


def _expected_clip_duration(rec: HighlightRecord, src_duration_sec: Optional[float]) -> float:
    start = max(0.0, float(rec.start_sec))
    end = float(rec.end_sec)
    if src_duration_sec is not None and src_duration_sec > 0 and start < src_duration_sec:
        end = min(end, src_duration_sec)
    return max(0.5, end - start)


def archive_highlights(
    db: HighlightDatabase,
    records: list[HighlightRecord],
    config: AppConfig,
    *,
    lossless: bool = True,
    overwrite: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> list[Path]:
    """Export individual categorized clips into output/library/<category>/ and update SQLite."""
    log = progress_cb or (lambda m: None)
    archive_root = config.resolve_path(config.library.archive_dir)
    archive_root.mkdir(parents=True, exist_ok=True)
    exported: list[Path] = []
    src_duration_cache: dict[Path, Optional[float]] = {}

    for idx, rec in enumerate(records):
        src = Path(rec.source_video)
        if not src.exists():
            log(f"  [跳过] 找不到原视频: {src}")
            continue

        src_key = src.resolve()
        if src_key not in src_duration_cache:
            try:
                src_duration_cache[src_key] = probe_video(src_key).duration_sec
            except Exception:
                src_duration_cache[src_key] = None
        expected_dur = _expected_clip_duration(rec, src_duration_cache[src_key])

        cat_folder = CATEGORY_FOLDER_MAP.get(rec.category, f"99_{_sanitize_filename(rec.category)}")
        dest_dir = archive_root / cat_folder
        dest_dir.mkdir(parents=True, exist_ok=True)

        wipe_tag = "_灭队" if rec.is_squad_wipe else ""
        caption_slug = _sanitize_filename(rec.hook_caption or rec.category, max_len=24)
        fname = f"{rec.tier}_{rec.score:.1f}_{rec.knock_count}K{wipe_tag}_id{rec.id or idx:04d}_{caption_slug}.mp4"
        out_path = dest_dir / fname

        reuse_existing = False
        if out_path.exists() and not overwrite:
            ok, reason = validate_video_clip(out_path, expected_duration_sec=expected_dur)
            if ok:
                reuse_existing = True
                log(f"  · [{idx + 1}/{len(records)}] 已存在且校验通过，跳过: {out_path.name}")
            else:
                log(
                    f"  · [{idx + 1}/{len(records)}] 旧归档校验未通过（{reason}），重新切片: "
                    f"{cat_folder}/{out_path.name}"
                )

        if not reuse_existing:
            if not out_path.exists() or overwrite:
                log(f"  · [{idx + 1}/{len(records)}] 切出归档: {cat_folder}/{out_path.name}")
            cut_clip(
                video_path=src,
                start_sec=rec.start_sec,
                end_sec=rec.end_sec,
                output_path=out_path,
                lossless=lossless,
                encoder=config.export.video_encoder,
                crf=config.export.crf,
                expected_duration_sec=expected_dur,
            )

        if rec.id is not None:
            db.update_archive_path(rec.id, str(out_path.resolve()))
        exported.append(out_path)

    return exported


def _build_bgm_duck_expr(
    base_vol: float,
    peak_times: list[float],
    duck_factor: float,
    window_sec: float,
) -> str:
    """Build an FFmpeg volume expression that briefly ducks BGM around every peak/kill moment."""
    if not peak_times or duck_factor >= 0.99:
        return f"{base_vol:.3f}"
    # Keep expression compact (cap at 40 peaks)
    conds = [
        f"between(t\\,{max(0.0, pt - window_sec * 0.4):.2f}\\,{pt + window_sec * 0.6:.2f})"
        for pt in peak_times[:40]
    ]
    joined = "+".join(conds)
    ducked = base_vol * duck_factor
    return f"if(gt({joined}\\,0)\\,{ducked:.3f}\\,{base_vol:.3f})"


def export_montage_mp4(
    planned_clips: list[PlannedClip],
    output_path: str | Path,
    config: AppConfig,
    *,
    bgm_path: Optional[str | Path] = None,
    bgm_start_sec: float = 0.0,
    aspect: str = "16:9",
    fps: Optional[int] = None,
    add_captions: bool = True,
    flash_on_peak: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """Render a complete Apex montage MP4 with optional BGM beat-sync, peak ducking, and captions."""
    ensure_ffmpeg_available()
    log = progress_cb or (lambda m: None)
    if not planned_clips:
        raise ValueError("没有可导出的高光片段。")

    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    target_fps = fps or config.export.default_fps
    if aspect == "9:16":
        width, height = 1080, 1920
    else:
        width, height = 1920, 1080

    encoder = detect_best_encoder(config.export.video_encoder)
    font_path = _find_windows_cjk_font() if add_captions else None
    log(f"使用编码器: {encoder} | 分辨率: {width}x{height}@{target_fps}fps | 片段数: {len(planned_clips)}")

    with tempfile.TemporaryDirectory(prefix="apex_montage_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        seg_paths: list[Path] = []

        for idx, clip in enumerate(planned_clips):
            src = Path(clip.record.source_video)
            if not src.exists():
                raise FileNotFoundError(f"原视频不存在: {src}")
            meta = probe_video(src)
            seg_out = tmp_dir / f"seg_{idx:03d}.mp4"
            seg_dur = clip.duration_sec
            rel_peak = max(0.1, min(seg_dur - 0.1, clip.timeline_peak_sec - clip.timeline_start_sec))

            vf_parts: list[str] = []
            if aspect == "9:16":
                # Center-crop gameplay around crosshair and fill 9:16 vertical frame
                vf_parts.append(f"scale=-2:{height},crop={width}:{height}:(iw-{width})/2:0")
            else:
                vf_parts.append(
                    f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                    f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black"
                )
            vf_parts.append(f"fps={target_fps},setsar=1")

            if flash_on_peak:
                vf_parts.append(
                    f"eq=brightness='if(between(t,{max(0.0, rel_peak - 0.04):.2f},{rel_peak + 0.08:.2f}),0.22,0)':eval=frame"
                )

            if add_captions and font_path and clip.record.hook_caption.strip():
                caption = _escape_drawtext_text(clip.record.hook_caption.strip())
                font_esc = _escape_drawtext_path(font_path)
                t_show_start = max(0.0, rel_peak - 0.6)
                t_show_end = min(seg_dur, t_show_start + 2.4)
                font_size = 54 if aspect == "9:16" else 48
                y_expr = "h*0.76" if aspect == "9:16" else "h*0.84"
                vf_parts.append(
                    f"drawtext=fontfile='{font_esc}':text='{caption}':"
                    f"fontsize={font_size}:fontcolor=white:borderw=4:bordercolor=black@0.85:"
                    f"x=(w-text_w)/2:y={y_expr}:"
                    f"enable='between(t,{t_show_start:.2f},{t_show_end:.2f})'"
                )

            # Subtle short fade in/out on first/last clip
            if idx == 0 and seg_dur > 0.6:
                vf_parts.append("fade=t=in:st=0:d=0.25")
            if idx == len(planned_clips) - 1 and seg_dur > 0.8:
                vf_parts.append(f"fade=t=out:st={max(0.0, seg_dur - 0.4):.2f}:d=0.4")

            vf = ",".join(vf_parts)
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{clip.source_start_sec:.3f}",
                "-t",
                f"{seg_dur:.3f}",
                "-i",
                str(src),
            ]

            if meta.has_audio:
                af = f"volume={config.export.game_audio_volume:.2f},aresample=48000"
                cmd.extend(["-vf", vf, "-af", af, "-ac", "2", "-ar", "48000"])
            else:
                cmd.extend(
                    [
                        "-f",
                        "lavfi",
                        "-t",
                        f"{seg_dur:.3f}",
                        "-i",
                        "anullsrc=channel_layout=stereo:sample_rate=48000",
                        "-map",
                        "0:v:0",
                        "-map",
                        "1:a:0",
                        "-vf",
                        vf,
                    ]
                )

            cmd.extend(
                [
                    *encoder_quality_args(encoder, crf=config.export.crf),
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-shortest",
                    str(seg_out),
                ]
            )
            log(f"  · 渲染片段 {idx + 1}/{len(planned_clips)}: #{clip.record.id} {clip.record.hook_caption or clip.record.category}")
            _run_ffmpeg(cmd)
            seg_paths.append(seg_out)

        # Write concat list
        concat_txt = tmp_dir / "concat.txt"
        lines = [f"file '{p.as_posix()}'" for p in seg_paths]
        concat_txt.write_text("\n".join(lines), encoding="utf-8")
        total_dur = planned_clips[-1].timeline_end_sec

        if bgm_path is None:
            log("正在无损拼接最终 MP4...")
            _run_ffmpeg_atomic(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_txt),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                ],
                out,
                expected_duration_sec=total_dur,
            )
            return out

        # Concat video+game audio first, then mix looped/trimmed BGM with peak ducking
        merged_no_bgm = tmp_dir / "merged_game.mp4"
        _run_ffmpeg(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_txt),
                "-c",
                "copy",
                str(merged_no_bgm),
            ]
        )

        peak_times = [c.timeline_peak_sec for c in planned_clips]
        if config.export.duck_bgm_on_peak:
            vol_expr = _build_bgm_duck_expr(
                base_vol=config.export.bgm_volume,
                peak_times=peak_times,
                duck_factor=config.export.duck_bgm_factor,
                window_sec=config.export.duck_window_sec,
            )
        else:
            vol_expr = f"{config.export.bgm_volume:.3f}"

        fade_out_start = max(0.0, total_dur - 1.5)
        bgm_filter = (
            f"[1:a]atrim=start={bgm_start_sec:.3f},asetpts=PTS-STARTPTS,"
            f"aloop=loop=-1:size=2e9,atrim=0:{total_dur:.3f},"
            f"aresample=48000,aformat=channel_layouts=stereo,"
            f"volume='{vol_expr}':eval=frame,"
            f"afade=t=in:st=0:d=0.4,afade=t=out:st={fade_out_start:.2f}:d=1.5[bgm];"
            f"[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
        )

        log("正在混音 BGM（含击杀瞬间闪避）并封装最终 MP4...")
        _run_ffmpeg_atomic(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(merged_no_bgm),
                "-i",
                str(Path(bgm_path).expanduser().resolve()),
                "-filter_complex",
                bgm_filter,
                "-map",
                "0:v:0",
                "-map",
                "[aout]",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "256k",
                "-movflags",
                "+faststart",
            ],
            out,
            expected_duration_sec=total_dur,
        )
        return out
