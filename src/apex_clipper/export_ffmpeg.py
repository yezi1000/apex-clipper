"""FFmpeg exporters: (1) categorized lossless archive clips, (2) full auto-montage MP4."""

from __future__ import annotations

import ctypes
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from .beat_sync import PlannedClip
from .config import AppConfig
from .database import HighlightDatabase
from .ffmpeg_utils import (
    ExportCancelledError,
    cut_clip,
    detect_best_encoder,
    encoder_quality_args,
    ensure_ffmpeg_available,
    probe_video,
    replace_file_atomic,
    unlink_file_retry,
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


if sys.platform.startswith("win"):
    import ctypes.wintypes as _wt

    _TH32CS_SNAPPROCESS = 0x00000002
    _PROCESS_TERMINATE = 0x0001
    _SYNCHRONIZE = 0x00100000
    _INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    class _PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", _wt.DWORD),
            ("cntUsage", _wt.DWORD),
            ("th32ProcessID", _wt.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", _wt.DWORD),
            ("cntThreads", _wt.DWORD),
            ("th32ParentProcessID", _wt.DWORD),
            ("pcPriClassBase", _wt.LONG),
            ("dwFlags", _wt.DWORD),
            ("szExeFile", _wt.WCHAR * 260),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, _wt.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = _wt.HANDLE
    _kernel32.AssignProcessToJobObject.argtypes = [_wt.HANDLE, _wt.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = _wt.BOOL
    _kernel32.TerminateJobObject.argtypes = [_wt.HANDLE, _wt.UINT]
    _kernel32.TerminateJobObject.restype = _wt.BOOL
    _kernel32.CreateToolhelp32Snapshot.argtypes = [_wt.DWORD, _wt.DWORD]
    _kernel32.CreateToolhelp32Snapshot.restype = _wt.HANDLE
    _kernel32.Process32FirstW.argtypes = [_wt.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    _kernel32.Process32FirstW.restype = _wt.BOOL
    _kernel32.Process32NextW.argtypes = [_wt.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
    _kernel32.Process32NextW.restype = _wt.BOOL
    _kernel32.OpenProcess.argtypes = [_wt.DWORD, _wt.BOOL, _wt.DWORD]
    _kernel32.OpenProcess.restype = _wt.HANDLE
    _kernel32.TerminateProcess.argtypes = [_wt.HANDLE, _wt.UINT]
    _kernel32.TerminateProcess.restype = _wt.BOOL
    _kernel32.WaitForSingleObject.argtypes = [_wt.HANDLE, _wt.DWORD]
    _kernel32.WaitForSingleObject.restype = _wt.DWORD
    _kernel32.CloseHandle.argtypes = [_wt.HANDLE]
    _kernel32.CloseHandle.restype = _wt.BOOL


def _win_attach_job(proc: subprocess.Popen[Any]) -> Optional[int]:
    """Attach a Windows subprocess to an anonymous Job Object so all descendants are tracked."""
    if not sys.platform.startswith("win"):
        return None
    proc_handle = getattr(proc, "_handle", None)
    if not proc_handle:
        return None
    job = _kernel32.CreateJobObjectW(None, None)
    if not job:
        return None
    if not _kernel32.AssignProcessToJobObject(job, int(proc_handle)):
        _kernel32.CloseHandle(job)
        return None
    return int(job)


def _win_close_handle(handle: Optional[int]) -> None:
    if sys.platform.startswith("win") and handle:
        try:
            _kernel32.CloseHandle(handle)
        except OSError:
            pass


def _win_descendant_pids(root_pid: int) -> list[int]:
    """Return all descendant PIDs of root_pid in bottom-up (children-first) order via Toolhelp32."""
    if not sys.platform.startswith("win"):
        return []
    snap = _kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if not snap or snap == _INVALID_HANDLE_VALUE:
        return []
    children: dict[int, list[int]] = {}
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        ok = _kernel32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            children.setdefault(int(entry.th32ParentProcessID), []).append(int(entry.th32ProcessID))
            ok = _kernel32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        _kernel32.CloseHandle(snap)

    order: list[int] = []
    visited: set[int] = {int(root_pid)}

    def _dfs(pid: int) -> None:
        for child in children.get(pid, ()):
            if child in visited:
                continue
            visited.add(child)
            _dfs(child)
            order.append(child)

    _dfs(int(root_pid))
    return order


def _terminate_process(proc: subprocess.Popen[Any], *, job_handle: Optional[int] = None) -> None:
    """Terminate an FFmpeg process and its entire child process tree (e.g. Windows choco/scoop shims)."""
    if sys.platform.startswith("win"):
        # Capture descendant handles BEFORE terminating the parent shim so we can both kill
        # and synchronously WaitForSingleObject on every child (ensuring file handles are released).
        desc_handles: list[int] = []
        for pid in _win_descendant_pids(proc.pid):
            h = _kernel32.OpenProcess(_PROCESS_TERMINATE | _SYNCHRONIZE, False, pid)
            if h:
                desc_handles.append(int(h))

        try:
            if job_handle:
                _kernel32.TerminateJobObject(job_handle, 1)
            for h in desc_handles:
                _kernel32.TerminateProcess(h, 1)
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
            for h in desc_handles:
                _kernel32.WaitForSingleObject(h, 3000)
        finally:
            for h in desc_handles:
                _win_close_handle(h)

        if proc.poll() is None:
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                pass
        return

    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=3.0)
        return
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=3.0)
            return
        except (OSError, subprocess.SubprocessError):
            pass
    except OSError:
        pass

    try:
        proc.terminate()
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=3.0)
        except Exception:
            pass
    except OSError:
        pass


def _parse_progress_time_sec(key: str, value: str) -> Optional[float]:
    val = value.strip()
    if not val or val == "N/A":
        return None
    if key in {"out_time_us", "out_time_ms"}:
        try:
            us = int(val)
        except ValueError:
            return None
        return max(0.0, us / 1_000_000.0)
    if key == "out_time":
        parts = val.split(":")
        if len(parts) == 3:
            try:
                return max(0.0, int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2]))
            except ValueError:
                return None
    return None


def _run_ffmpeg_step(
    cmd: list[str],
    *,
    expected_duration_sec: Optional[float] = None,
    on_fraction: Optional[Callable[[float], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> None:
    if cancel_event is None and on_fraction is None:
        _run_ffmpeg(cmd)
        return
    if cancel_event is not None and cancel_event.is_set():
        raise ExportCancelledError("导出已取消")

    run_cmd = list(cmd)
    if on_fraction is not None and run_cmd and run_cmd[0] == "ffmpeg":
        run_cmd = [run_cmd[0], "-nostats", "-progress", "pipe:1", *run_cmd[1:]]

    popen_kwargs: dict[str, Any] = {}
    if not sys.platform.startswith("win"):
        popen_kwargs["start_new_session"] = True

    with tempfile.TemporaryFile(mode="w+b") as stderr_tmp:
        proc = subprocess.Popen(
            run_cmd,
            stdout=subprocess.PIPE if on_fraction is not None else subprocess.DEVNULL,
            stderr=stderr_tmp,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            **popen_kwargs,
        )
        job_handle = _win_attach_job(proc)

        reader: Optional[threading.Thread] = None
        if on_fraction is not None and proc.stdout is not None:
            dur = float(expected_duration_sec or 0.0)

            def _drain_progress() -> None:
                last_frac = -1.0
                assert proc.stdout is not None
                try:
                    for raw_line in proc.stdout:
                        line = raw_line.strip()
                        if "=" not in line:
                            continue
                        key, val = line.split("=", 1)
                        if key == "progress" and val.strip() == "end":
                            if last_frac < 1.0:
                                last_frac = 1.0
                                on_fraction(1.0)
                            continue
                        if dur > 0.0:
                            elapsed = _parse_progress_time_sec(key, val)
                            if elapsed is not None:
                                frac = max(0.0, min(0.99, elapsed / dur))
                                if frac - last_frac >= 0.01:
                                    last_frac = frac
                                    on_fraction(frac)
                except (OSError, ValueError):
                    pass

            reader = threading.Thread(target=_drain_progress, daemon=True)
            reader.start()

        try:
            while proc.poll() is None:
                if cancel_event is not None:
                    if cancel_event.wait(0.08):
                        _terminate_process(proc, job_handle=job_handle)
                        raise ExportCancelledError("导出已取消")
                else:
                    proc.wait()
        finally:
            if proc.poll() is None or (cancel_event is not None and cancel_event.is_set()):
                _terminate_process(proc, job_handle=job_handle)
            _win_close_handle(job_handle)
            if reader is not None:
                reader.join(timeout=2.0)
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass

        if cancel_event is not None and cancel_event.is_set():
            raise ExportCancelledError("导出已取消")

        if proc.returncode != 0:
            stderr_tmp.seek(0)
            err = stderr_tmp.read().decode("utf-8", errors="replace").strip()
            tail = "\n".join(err.splitlines()[-15:])
            raise RuntimeError(f"FFmpeg 渲染失败:\n{tail}")


def _run_ffmpeg_atomic(
    cmd_without_output: list[str],
    destination: Path,
    *,
    expected_duration_sec: Optional[float] = None,
    on_fraction: Optional[Callable[[float], None]] = None,
    on_validating: Optional[Callable[[], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ExportCancelledError("导出已取消")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.stem}.tmp_",
        suffix=destination.suffix or ".mp4",
        delete=False,
    ) as tmp:
        staging = Path(tmp.name)
    try:
        _run_ffmpeg_step(
            [*cmd_without_output, str(staging)],
            expected_duration_sec=expected_duration_sec,
            on_fraction=on_fraction,
            cancel_event=cancel_event,
        )
        if cancel_event is not None and cancel_event.is_set():
            raise ExportCancelledError("导出已取消")
        if on_validating is not None:
            on_validating()
        ok, reason = validate_video_clip(
            staging,
            expected_duration_sec=expected_duration_sec,
            min_duration_ratio=0.90,
        )
        if not ok:
            raise RuntimeError(f"合集导出校验失败 ({destination.name}): {reason}")
        if cancel_event is not None and cancel_event.is_set():
            raise ExportCancelledError("导出已取消")
        replace_file_atomic(staging, destination)
    finally:
        unlink_file_retry(staging)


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
    event_cb: Optional[Callable[[dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Path:
    """Render a complete Apex montage MP4 with optional BGM beat-sync, peak ducking, and captions."""
    ensure_ffmpeg_available()
    log = progress_cb or (lambda m: None)
    if cancel_event is not None and cancel_event.is_set():
        raise ExportCancelledError("导出已取消")
    if not planned_clips:
        raise ValueError("没有可导出的高光片段。")

    total_clips = len(planned_clips)

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise ExportCancelledError("导出已取消")

    def _emit(
        stage: str,
        stage_label: str,
        progress: float,
        *,
        clip_index: int = 0,
    ) -> None:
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

    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    target_fps = fps or config.export.default_fps
    if aspect == "9:16":
        width, height = 1080, 1920
    else:
        width, height = 1920, 1080

    _emit("preparing", "正在探测显卡编码器...", 2.0)
    encoder = detect_best_encoder(config.export.video_encoder)
    font_path = _find_windows_cjk_font() if add_captions else None
    log(f"使用编码器: {encoder} | 分辨率: {width}x{height}@{target_fps}fps | 片段数: {total_clips}")
    _emit("rendering_clips", f"准备渲染 {total_clips} 个片段（{encoder}）", 5.0)

    total_clip_dur = max(0.1, sum(c.duration_sec for c in planned_clips))
    done_dur = 0.0

    with tempfile.TemporaryDirectory(prefix="apex_montage_", ignore_cleanup_errors=True) as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        seg_paths: list[Path] = []

        for idx, clip in enumerate(planned_clips):
            _check_cancel()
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
            clip_label = clip.record.hook_caption or clip.record.category
            log(f"  · 渲染片段 {idx + 1}/{total_clips}: #{clip.record.id} {clip_label}")
            clip_start_pct = 5.0 + 77.0 * (done_dur / total_clip_dur)
            _emit(
                "rendering_clips",
                f"正在渲染片段 {idx + 1}/{total_clips}: {clip_label}",
                clip_start_pct,
                clip_index=idx + 1,
            )

            def _on_clip_frac(
                frac: float,
                *,
                base_done: float = done_dur,
                dur_sec: float = seg_dur,
                c_idx: int = idx + 1,
                c_label: str = clip_label,
            ) -> None:
                pct = 5.0 + 77.0 * ((base_done + frac * dur_sec) / total_clip_dur)
                _emit(
                    "rendering_clips",
                    f"正在渲染片段 {c_idx}/{total_clips}: {c_label}",
                    pct,
                    clip_index=c_idx,
                )

            _run_ffmpeg_step(
                cmd,
                expected_duration_sec=seg_dur,
                on_fraction=_on_clip_frac if event_cb is not None else None,
                cancel_event=cancel_event,
            )
            done_dur += seg_dur
            seg_paths.append(seg_out)

        _check_cancel()
        # Write concat list
        concat_txt = tmp_dir / "concat.txt"
        lines = [f"file '{p.as_posix()}'" for p in seg_paths]
        concat_txt.write_text("\n".join(lines), encoding="utf-8")
        total_dur = planned_clips[-1].timeline_end_sec

        if bgm_path is None:
            log("正在无损拼接最终 MP4...")
            _emit("muxing", "正在无损拼接最终 MP4...", 84.0, clip_index=total_clips)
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
                on_fraction=(
                    (lambda f: _emit("muxing", "正在无损拼接最终 MP4...", 84.0 + 11.0 * f, clip_index=total_clips))
                    if event_cb is not None
                    else None
                ),
                on_validating=lambda: _emit("finalizing", "正在校验 MP4 完整性并原子写入...", 96.0, clip_index=total_clips),
                cancel_event=cancel_event,
            )
            _emit("finalizing", "MP4 集锦导出完成", 100.0, clip_index=total_clips)
            return out

        # Concat video+game audio first, then mix looped/trimmed BGM with peak ducking
        _emit("muxing", "正在拼接视频轨...", 83.0, clip_index=total_clips)
        merged_no_bgm = tmp_dir / "merged_game.mp4"
        _run_ffmpeg_step(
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
            ],
            expected_duration_sec=total_dur,
            on_fraction=(
                (lambda f: _emit("muxing", "正在拼接视频轨...", 83.0 + 4.0 * f, clip_index=total_clips))
                if event_cb is not None
                else None
            ),
            cancel_event=cancel_event,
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
        _emit("muxing", "正在混音 BGM 并封装最终 MP4...", 87.0, clip_index=total_clips)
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
            on_fraction=(
                (lambda f: _emit("muxing", "正在混音 BGM 并封装最终 MP4...", 87.0 + 9.0 * f, clip_index=total_clips))
                if event_cb is not None
                else None
            ),
            on_validating=lambda: _emit("finalizing", "正在校验 MP4 完整性并原子写入...", 96.0, clip_index=total_clips),
            cancel_event=cancel_event,
        )
        _emit("finalizing", "MP4 集锦导出完成", 100.0, clip_index=total_clips)
        return out
