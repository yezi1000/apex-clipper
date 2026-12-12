"""Shared export pipeline, managed BGM storage, and background job queue for Web UI & CLI."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Optional
from uuid import uuid4

from .beat_sync import BeatGrid, analyze_bgm, plan_timeline
from .config import AppConfig
from .export_ffmpeg import export_montage_mp4
from .export_jianying import export_jianying_draft
from .ffmpeg_utils import (
    AUDIO_EXTENSIONS,
    ExportCancelledError,
    probe_audio_file,
    replace_file_atomic,
)
from .schemas import HighlightRecord

MAX_BGM_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_RETAINED_JOBS = 30
MAX_LOG_LINES = 80
_INVALID_NAME_RE = re.compile(r'[\\/:*?"<>|\r\n\t\x00]')
_HASH_PREFIX_RE = re.compile(r"^[0-9a-f]{10}_(.+)$")


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _sanitize_stem(text: str, max_len: int = 40, fallback: str = "apex_export") -> str:
    cleaned = _INVALID_NAME_RE.sub("_", str(text or "")).strip(" ._")
    cleaned = re.sub(r"\s+", "_", cleaned)
    return (cleaned[:max_len].strip(" ._")) or fallback


def validate_single_filename(raw: str, *, default_ext: str = "") -> str:
    """Validate a single-segment filename with no directory traversal or invalid Windows characters."""
    name = str(raw or "").strip()
    if not name:
        return ""
    if (
        len(name) > 120
        or name in {".", ".."}
        or ".." in name
        or _INVALID_NAME_RE.search(name)
        or Path(name).name != name
        or name.endswith((".", " "))
    ):
        raise ValueError("文件名只能是单个有效文件名称，不能包含路径分隔符或特殊字符")
    if default_ext and not name.lower().endswith(default_ext.lower()):
        name = name + default_ext
    return name


def validate_draft_name(raw: str) -> str:
    """Validate a single-segment JianYing draft folder name."""
    name = str(raw or "").strip()
    if not name:
        return ""
    if (
        len(name) > 100
        or name in {".", ".."}
        or ".." in name
        or _INVALID_NAME_RE.search(name)
        or Path(name).name != name
        or name.endswith((".", " "))
    ):
        raise ValueError("剪映草稿名必须是单个有效文件夹名称，不能包含路径或特殊字符")
    return name


def bgm_storage_dir(config: AppConfig) -> Path:
    """Persistent managed BGM directory (separate from data/cache so JianYing refs survive cache clears)."""
    return config.resolve_path("data/bgm")


def _bgm_display_name(stored_name: str) -> str:
    m = _HASH_PREFIX_RE.match(stored_name)
    return m.group(1) if m else stored_name


def list_managed_bgm(config: AppConfig, *, limit: int = 50) -> list[dict[str, Any]]:
    """List uploaded BGM tracks stored in the managed data/bgm directory."""
    root = bgm_storage_dir(config)
    if not root.is_dir():
        return []
    entries: list[tuple[float, dict[str, Any]]] = []
    for item in root.iterdir():
        if not item.is_file() or item.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        try:
            st = item.stat()
        except OSError:
            continue
        entries.append(
            (
                st.st_mtime,
                {
                    "id": item.name,
                    "name": _bgm_display_name(item.name),
                    "path": str(item.resolve()),
                    "size_bytes": int(st.st_size),
                },
            )
        )
    entries.sort(key=lambda pair: (-pair[0], pair[1]["name"]))
    return [item for _, item in entries[:limit]]


def save_uploaded_bgm(config: AppConfig, filename: str, raw_bytes: bytes) -> dict[str, Any]:
    """Validate and persist a browser-uploaded BGM audio file under data/bgm/."""
    if not raw_bytes:
        raise ValueError("上传的 BGM 文件为空")
    if len(raw_bytes) > MAX_BGM_UPLOAD_BYTES:
        raise ValueError(f"BGM 文件超过大小限制（最大 {MAX_BGM_UPLOAD_BYTES // (1024 * 1024)} MB）")

    base = Path(str(filename or "").replace("\\", "/")).name.strip()
    ext = Path(base).suffix.lower()
    if ext not in AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(AUDIO_EXTENSIONS))
        raise ValueError(f"不支持的音频格式 '{ext or '无扩展名'}'，仅支持: {allowed}")

    stem = _sanitize_stem(Path(base).stem, max_len=60, fallback="bgm")
    digest = hashlib.sha256(raw_bytes).hexdigest()[:10]
    stored_name = f"{digest}_{stem}{ext}"

    root = bgm_storage_dir(config)
    root.mkdir(parents=True, exist_ok=True)
    dest = (root / stored_name).resolve()

    with tempfile.NamedTemporaryFile(
        dir=root,
        prefix=".bgm_upload_",
        suffix=ext,
        delete=False,
    ) as tmp:
        staging = Path(tmp.name)
        tmp.write(raw_bytes)

    try:
        meta = probe_audio_file(staging)
        replace_file_atomic(staging, dest)
    except Exception as exc:
        staging.unlink(missing_ok=True)
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"上传文件不是有效的音频文件: {exc}") from exc
    finally:
        staging.unlink(missing_ok=True)

    return {
        "id": stored_name,
        "name": f"{stem}{ext}",
        "path": str(dest),
        "size_bytes": int(meta["size_bytes"]),
        "duration_sec": float(meta["duration_sec"]),
    }


def resolve_bgm_path(
    config: AppConfig,
    *,
    bgm_id: str = "",
    bgm_path: str = "",
    verify_audio: bool = True,
) -> Optional[Path]:
    """Resolve and validate either a managed BGM id or an explicit local BGM file path."""
    bid = str(bgm_id or "").strip()
    if bid:
        safe_id = validate_single_filename(bid)
        root = bgm_storage_dir(config).resolve()
        candidate = (root / safe_id).resolve()
        if candidate.parent != root or not candidate.is_file():
            raise FileNotFoundError(f"已上传 BGM 不存在: {safe_id}")
        if candidate.suffix.lower() not in AUDIO_EXTENSIONS:
            raise ValueError(f"不支持的音频格式: {candidate.suffix}")
        if verify_audio:
            probe_audio_file(candidate)
        return candidate

    raw_path = str(bgm_path or "").strip()
    if not raw_path:
        return None
    if len(raw_path) >= 2 and raw_path[0] == raw_path[-1] and raw_path[0] in {'"', "'"}:
        raw_path = raw_path[1:-1].strip()
    if not raw_path:
        return None
    candidate = Path(raw_path).expanduser().resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"BGM 文件不存在: {candidate}")
    if candidate.suffix.lower() not in AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(AUDIO_EXTENSIONS))
        raise ValueError(f"BGM 扩展名不受支持（{candidate.suffix or '无'}），支持: {allowed}")
    if verify_audio:
        probe_audio_file(candidate)
    return candidate


def reveal_path_in_os(target: Path) -> None:
    """Open the system file manager highlighting the exported file or draft directory."""
    resolved = target.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"导出目标已不存在: {resolved}")
    if sys.platform.startswith("win"):
        if resolved.is_file():
            subprocess.Popen(["explorer", f"/select,{resolved}"])
        else:
            subprocess.Popen(["explorer", str(resolved)])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(resolved)])
    else:
        open_target = resolved if resolved.is_dir() else resolved.parent
        subprocess.Popen(["xdg-open", str(open_target)])


def execute_export(
    records: list[HighlightRecord],
    config: AppConfig,
    *,
    target: str,
    preserve_order: bool = False,
    lock_bounds: bool = False,
    bgm_path: Optional[Path] = None,
    align_drop: bool = True,
    aspect: str = "16:9",
    fps: Optional[int] = None,
    add_captions: bool = True,
    flash_on_peak: bool = False,
    draft_name: Optional[str] = None,
    draft_root: Optional[Path] = None,
    output_path: Optional[Path] = None,
    allow_replace: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
    event_cb: Optional[Callable[[dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[Path, Optional[BeatGrid]]:
    """Unified export pipeline shared by CLI commands and the Web UI background worker."""
    log = progress_cb or (lambda m: None)
    target_clean = target.strip().lower()
    if target_clean not in {"jy", "mp4"}:
        raise ValueError(f"不支持的导出类型: {target}")
    if aspect not in {"16:9", "9:16"}:
        raise ValueError("画幅比例仅支持 16:9 或 9:16")
    if fps is not None and not (15 <= int(fps) <= 240):
        raise ValueError("输出帧率应在 15–240 之间")
    if not records:
        raise ValueError("没有可导出的高光片段。")

    total_clips = len(records)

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

    _check_cancel()
    _emit("validating", f"校验 {total_clips} 条素材与原片可用性...", 3.0)

    beat_grid: Optional[BeatGrid] = None
    if bgm_path is not None:
        _check_cancel()
        _emit("analyzing_bgm", f"正在分析 BGM 节拍: {bgm_path.name}", 6.0)
        log(f"正在分析 BGM 节拍: {bgm_path.name} ...")
        beat_grid = analyze_bgm(bgm_path)
        log(
            f"  -> BPM={beat_grid.bpm} | 鼓点={len(beat_grid.beats)} | "
            f"预计 Drop={beat_grid.drop_time_sec:.2f}s ({beat_grid.engine})"
        )
        _emit("analyzing_bgm", f"BGM 节拍分析完成 (BPM {beat_grid.bpm})", 12.0)

    _check_cancel()
    _emit("planning", "正在编排时间轴与卡点区间...", 14.0)
    planned, bgm_start = plan_timeline(
        records,
        beat_grid=beat_grid,
        align_drop=align_drop,
        preserve_order=preserve_order,
        lock_bounds=lock_bounds,
    )
    if not planned:
        raise ValueError("没有可导出的有效时间轴片段。")

    def _mapped_event(ev: dict[str, Any]) -> None:
        if event_cb is None:
            return
        sub = float(ev.get("progress", 0.0))
        mapped = round(18.0 + 0.81 * max(0.0, min(100.0, sub)), 1)
        event_cb({**ev, "progress": mapped})

    _check_cancel()
    if target_clean == "mp4":
        out = (
            Path(output_path).expanduser().resolve()
            if output_path is not None
            else (
                config.resolve_path(config.export.ffmpeg_output_dir)
                / f"apex_montage_{aspect.replace(':', 'x')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
            ).resolve()
        )
        if out.exists() and not allow_replace:
            raise FileExistsError(f"目标 MP4 已存在: {out.name}。请换名或勾选允许覆盖")
        rendered = export_montage_mp4(
            planned,
            out,
            config,
            bgm_path=bgm_path,
            bgm_start_sec=bgm_start,
            aspect=aspect,
            fps=fps,
            add_captions=add_captions,
            flash_on_peak=flash_on_peak,
            progress_cb=log,
            event_cb=_mapped_event if event_cb is not None else None,
            cancel_event=cancel_event,
        )
        _emit("done", "MP4 集锦导出完成", 100.0, clip_index=total_clips)
        return rendered, beat_grid

    draft_dir = export_jianying_draft(
        planned,
        config,
        draft_name=draft_name,
        allow_replace=allow_replace,
        draft_root=draft_root,
        bgm_path=bgm_path,
        bgm_start_sec=bgm_start,
        aspect=aspect,
        fps=fps,
        add_captions=add_captions,
        progress_cb=log,
        event_cb=_mapped_event if event_cb is not None else None,
        cancel_event=cancel_event,
    )
    _emit("done", "剪映草稿已生成", 100.0, clip_index=total_clips)
    return draft_dir, beat_grid


@dataclass
class _ExportJob:
    id: str
    target: str
    cut_list_id: int
    cut_list_name: str
    cut_list_revision: int
    clip_total: int
    records: list[HighlightRecord]
    params: dict[str, Any]
    bgm_path: Optional[Path]
    destination_path: Path
    allow_replace: bool
    draft_name: Optional[str] = None
    status: str = "queued"  # queued | running | succeeded | failed | cancelled
    stage: str = "queued"
    stage_label: str = "排队等待中..."
    progress: float = 0.0
    clip_index: int = 0
    output_path: str = ""
    logs: list[str] = field(default_factory=list)
    error: str = ""
    created_at: str = field(default_factory=_now_iso)
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    started_mono: Optional[float] = None
    finished_mono: Optional[float] = None
    cancel_requested: bool = False
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def snapshot(self) -> dict[str, Any]:
        elapsed = 0.0
        if self.started_mono is not None:
            end_mono = self.finished_mono if self.finished_mono is not None else time.monotonic()
            elapsed = max(0.0, round(end_mono - self.started_mono, 1))
        return {
            "id": self.id,
            "target": self.target,
            "status": self.status,
            "stage": self.stage,
            "stage_label": self.stage_label,
            "progress": round(float(self.progress), 1),
            "clip_index": int(self.clip_index),
            "clip_total": int(self.clip_total),
            "cut_list_id": int(self.cut_list_id),
            "cut_list_name": self.cut_list_name,
            "cut_list_revision": int(self.cut_list_revision),
            "params": dict(self.params),
            "output_path": self.output_path,
            "logs": list(self.logs),
            "error": self.error,
            "cancel_requested": bool(self.cancel_requested),
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_sec": elapsed,
        }


class ExportJobManager:
    """Single-worker FIFO background export queue for the local review server."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._jobs: dict[str, _ExportJob] = {}
        self._order: list[str] = []
        self._queue: queue.Queue[Optional[str]] = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._closed = False

    def defaults_payload(self) -> dict[str, Any]:
        mp4_dir = self.config.resolve_path(self.config.export.ffmpeg_output_dir)
        jy_root = self.config.resolve_jianying_draft_root()
        return {
            "aspect": "16:9",
            "fps": int(self.config.export.default_fps),
            "video_encoder": self.config.export.video_encoder,
            "mp4_output_dir": str(mp4_dir),
            "jianying_draft_root": str(jy_root),
            "managed_bgm": list_managed_bgm(self.config),
            "max_bgm_upload_mb": MAX_BGM_UPLOAD_BYTES // (1024 * 1024),
        }

    def _ensure_worker_locked(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="apex-clipper-export-worker",
                daemon=True,
            )
            self._worker.start()

    def _prune_locked(self) -> None:
        if len(self._order) <= MAX_RETAINED_JOBS:
            return
        removable = [
            jid
            for jid in self._order
            if self._jobs[jid].status in {"succeeded", "failed", "cancelled"}
        ]
        while len(self._order) > MAX_RETAINED_JOBS and removable:
            victim = removable.pop(0)
            self._order.remove(victim)
            self._jobs.pop(victim, None)

    def submit_cut_list_export(self, library: Any, payload: dict[str, Any]) -> dict[str, Any]:
        """Synchronously validate and snapshot a cut list, then enqueue an async export job."""
        if not isinstance(payload, dict):
            raise ValueError("导出参数格式无效")

        target = str(payload.get("target") or "").strip().lower()
        if target not in {"jy", "mp4"}:
            raise ValueError("target 必须是 jy 或 mp4")

        if "cut_list_id" not in payload or payload["cut_list_id"] is None or isinstance(payload["cut_list_id"], bool):
            raise ValueError("缺少有效的 cut_list_id")
        cut_list_id = int(payload["cut_list_id"])
        cut_list = library.get_cut_list(cut_list_id)
        if cut_list is None or not cut_list.get("items"):
            raise ValueError("剪辑单不存在或为空")

        if payload.get("revision") is not None:
            if isinstance(payload["revision"], bool):
                raise ValueError("剪辑单版本号无效")
            req_rev = int(payload["revision"])
            if req_rev != int(cut_list["revision"]):
                raise ValueError("剪辑单已更改，请刷新后再导出")

        aspect = str(payload.get("aspect") or "16:9").strip()
        if aspect not in {"16:9", "9:16"}:
            raise ValueError("画幅比例仅支持 16:9 或 9:16")

        fps_raw = payload.get("fps")
        fps: Optional[int] = None
        if isinstance(fps_raw, bool):
            raise ValueError("帧率无效")
        if fps_raw not in (None, "", 0, "0"):
            fps = int(fps_raw)
            if not (15 <= fps <= 240):
                raise ValueError("帧率应在 15–240 之间")

        captions = bool(payload.get("captions", True))
        align_drop = bool(payload.get("align_drop", True))
        flash = bool(payload.get("flash", False))
        overwrite = bool(payload.get("overwrite", False))

        bgm_id = str(payload.get("bgm_id") or "").strip()
        bgm_path_raw = str(payload.get("bgm_path") or "").strip()
        resolved_bgm = resolve_bgm_path(
            self.config,
            bgm_id=bgm_id,
            bgm_path=bgm_path_raw,
            verify_audio=True,
        )

        # Validate source video existence and fast hashes immediately before queuing.
        records = library.export_records(cut_list_id)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        short_uid = uuid4().hex[:6]
        job_id = f"exp_{ts}_{short_uid}"
        slug = _sanitize_stem(cut_list["name"], max_len=32, fallback=f"cutlist_{cut_list_id}")

        with self._lock:
            active_dests = {
                os.path.normcase(str(existing.destination_path))
                for existing in self._jobs.values()
                if existing.status in {"queued", "running"}
            }

        draft_name: Optional[str] = None
        if target == "mp4":
            out_dir = self.config.resolve_path(self.config.export.ffmpeg_output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            req_name = validate_single_filename(str(payload.get("output_name") or ""), default_ext=".mp4")
            if req_name:
                destination = (out_dir / req_name).resolve()
            else:
                auto_name = f"{slug}_{aspect.replace(':', 'x')}_{ts}.mp4"
                destination = (out_dir / auto_name).resolve()
                if destination.exists() or os.path.normcase(str(destination)) in active_dests:
                    destination = (out_dir / f"{slug}_{aspect.replace(':', 'x')}_{ts}_{short_uid}.mp4").resolve()
            if destination.parent != out_dir.resolve():
                raise ValueError("输出文件名不能超出导出目录")
            if destination.is_dir() or destination.is_symlink():
                raise ValueError(f"目标路径不是普通文件: {destination.name}")
            if destination.exists() and not overwrite:
                raise FileExistsError(f"MP4 文件已存在: {destination.name}。请更换文件名或勾选允许覆盖")
        else:
            jy_root = self.config.resolve_jianying_draft_root()
            jy_root.mkdir(parents=True, exist_ok=True)
            req_draft = validate_draft_name(str(payload.get("draft_name") or ""))
            if req_draft:
                draft_name = req_draft
                destination = (jy_root / draft_name).resolve()
            else:
                draft_name = f"{slug}_{ts}"
                destination = (jy_root / draft_name).resolve()
                if destination.exists() or os.path.normcase(str(destination)) in active_dests:
                    draft_name = f"{slug}_{ts}_{short_uid}"
                    destination = (jy_root / draft_name).resolve()
            if destination.parent != jy_root.resolve():
                raise ValueError("剪映草稿名不能超出草稿根目录")
            if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
                raise ValueError(f"草稿目标不是普通目录: {destination.name}")
            if destination.exists() and not overwrite:
                raise FileExistsError(f"剪映草稿已存在: {draft_name}。请更换名称或勾选覆盖同名旧草稿")
            if destination.exists() and not (destination / "draft_content.json").is_file():
                raise ValueError(f"同名目录缺少 draft_content.json，无法安全覆盖: {draft_name}")
        params = {
            "aspect": aspect,
            "fps": fps or int(self.config.export.default_fps),
            "captions": captions,
            "align_drop": align_drop,
            "flash": flash if target == "mp4" else False,
            "overwrite": overwrite,
            "bgm_id": bgm_id,
            "bgm_path": str(resolved_bgm) if resolved_bgm else "",
            "bgm_name": _bgm_display_name(resolved_bgm.name) if resolved_bgm else "",
            "draft_name": draft_name or "",
            "output_name": destination.name if target == "mp4" else "",
        }
        job = _ExportJob(
            id=job_id,
            target=target,
            cut_list_id=cut_list_id,
            cut_list_name=str(cut_list["name"]),
            cut_list_revision=int(cut_list["revision"]),
            clip_total=len(records),
            records=records,
            params=params,
            bgm_path=resolved_bgm,
            destination_path=destination,
            allow_replace=overwrite,
            draft_name=draft_name,
        )

        dest_norm = os.path.normcase(str(destination))
        with self._lock:
            if self._closed:
                raise RuntimeError("导出服务已关闭")
            for existing in self._jobs.values():
                if existing.status in {"queued", "running"} and os.path.normcase(
                    str(existing.destination_path)
                ) == dest_norm:
                    raise FileExistsError(f"已有进行中的任务正在导出到 {destination.name}")
            self._jobs[job.id] = job
            self._order.append(job.id)
            self._prune_locked()
            self._ensure_worker_locked()
            self._queue.put(job.id)
            return job.snapshot()

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._jobs[jid].snapshot() for jid in reversed(self._order) if jid in self._jobs]

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.snapshot() if job is not None else None

    def get_job_output_path(self, job_id: str, *, require_target: Optional[str] = None) -> Path:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            if job.status != "succeeded" or not job.output_path:
                raise ValueError("该导出任务尚未成功完成")
            if require_target and job.target != require_target:
                raise ValueError("该任务类型不支持此操作")
            out = Path(job.output_path).resolve()
        if not out.exists():
            raise FileNotFoundError(f"导出文件已不存在: {out.name}")
        return out

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            if job.status in {"succeeded", "failed", "cancelled"}:
                return job.snapshot()
            job.cancel_requested = True
            job.cancel_event.set()
            if job.status == "queued":
                job.status = "cancelled"
                job.stage = "cancelled"
                job.stage_label = "已取消"
                job.finished_at = _now_iso()
                job.finished_mono = time.monotonic()
            else:
                job.stage_label = "正在取消导出..."
            return job.snapshot()

    def shutdown(self, timeout: float = 5.0) -> None:
        with self._lock:
            self._closed = True
            for job in self._jobs.values():
                if job.status in {"queued", "running"}:
                    job.cancel_requested = True
                    job.cancel_event.set()
                    if job.status == "queued":
                        job.status = "cancelled"
                        job.stage = "cancelled"
                        job.stage_label = "服务退出，已取消"
                        job.finished_at = _now_iso()
                        job.finished_mono = time.monotonic()
            worker = self._worker
        if worker is not None and worker.is_alive():
            self._queue.put(None)
            worker.join(timeout=timeout)

    def _append_log(self, job: _ExportJob, message: str) -> None:
        text = str(message or "").strip()
        if not text:
            return
        with self._lock:
            job.logs.append(text)
            if len(job.logs) > MAX_LOG_LINES:
                del job.logs[: len(job.logs) - MAX_LOG_LINES]

    def _update_progress(self, job: _ExportJob, event: dict[str, Any]) -> None:
        with self._lock:
            if job.status != "running":
                return
            job.stage = str(event.get("stage") or job.stage)
            if not job.cancel_requested and event.get("stage_label"):
                job.stage_label = str(event["stage_label"])
            if "progress" in event:
                job.progress = max(job.progress, min(99.5, float(event["progress"])))
            if "clip_index" in event:
                job.clip_index = int(event["clip_index"])
            if "clip_total" in event:
                job.clip_total = int(event["clip_total"])

    def _worker_loop(self) -> None:
        while True:
            job_id = self._queue.get()
            if job_id is None:
                return
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None or job.status != "queued" or job.cancel_event.is_set():
                    continue
                job.status = "running"
                job.stage = "validating"
                job.stage_label = "正在准备导出..."
                job.progress = 1.0
                job.started_at = _now_iso()
                job.started_mono = time.monotonic()

            try:
                out_path, _ = execute_export(
                    job.records,
                    self.config,
                    target=job.target,
                    preserve_order=True,
                    lock_bounds=True,
                    bgm_path=job.bgm_path,
                    align_drop=bool(job.params["align_drop"]),
                    aspect=str(job.params["aspect"]),
                    fps=int(job.params["fps"]),
                    add_captions=bool(job.params["captions"]),
                    flash_on_peak=bool(job.params["flash"]),
                    draft_name=job.draft_name,
                    output_path=job.destination_path if job.target == "mp4" else None,
                    allow_replace=job.allow_replace,
                    progress_cb=lambda m, j=job: self._append_log(j, m),
                    event_cb=lambda ev, j=job: self._update_progress(j, ev),
                    cancel_event=job.cancel_event,
                )
                with self._lock:
                    job.status = "succeeded"
                    job.stage = "done"
                    job.stage_label = "剪映草稿已生成" if job.target == "jy" else "MP4 集锦导出完成"
                    job.progress = 100.0
                    job.clip_index = job.clip_total
                    job.output_path = str(out_path.resolve())
                    job.finished_at = _now_iso()
                    job.finished_mono = time.monotonic()
            except ExportCancelledError:
                with self._lock:
                    job.status = "cancelled"
                    job.stage = "cancelled"
                    job.stage_label = "已取消"
                    job.finished_at = _now_iso()
                    job.finished_mono = time.monotonic()
                    job.logs.append("任务已取消，临时文件已清理。")
            except Exception as exc:
                with self._lock:
                    job.status = "failed"
                    job.stage = "failed"
                    job.stage_label = "导出失败"
                    job.error = str(exc)
                    job.finished_at = _now_iso()
                    job.finished_mono = time.monotonic()
                    job.logs.append(f"错误: {exc}")
