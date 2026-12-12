"""FFmpeg & FFprobe wrappers for proxy generation, audio decoding, and video inspection."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".flv", ".ts", ".webm", ".m4v"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus"}
COARSE_PROXY_VERSION = "coarse_v2"
COARSE_PROXY_CRF = 30


class ExportCancelledError(RuntimeError):
    """Raised when a user or server shutdown cancels an in-flight export job."""


@dataclass
class VideoMetadata:
    path: Path
    duration_sec: float
    width: int
    height: int
    fps: float
    has_audio: bool
    codec: str
    size_bytes: int
    video_duration_sec: Optional[float] = None


@dataclass
class ProxyChunk:
    index: int
    path: Path
    source_start_sec: float
    source_end_sec: float
    duration_sec: float
    rms_db: Optional[float] = None


def ensure_ffmpeg_available() -> None:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("未找到 ffmpeg，请先安装 FFmpeg 并将其加入系统 PATH。")
    if not shutil.which("ffprobe"):
        raise RuntimeError("未找到 ffprobe，请先安装 FFmpeg 套件并将其加入系统 PATH。")


def _run_cmd(cmd: list[str], capture_output: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        capture_output=capture_output,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        tail = "\n".join(err.splitlines()[-12:])
        raise RuntimeError(f"命令执行失败 (code={proc.returncode}): {' '.join(cmd[:6])}...\n{tail}")
    return proc


def compute_fast_file_hash(path: Path, sample_bytes: int = 2 * 1024 * 1024) -> str:
    """Fast deterministic fingerprint based on size + head + tail bytes (instant even for 20GB VODs)."""
    stat = path.stat()
    h = hashlib.sha256()
    h.update(str(stat.st_size).encode("utf-8"))
    with path.open("rb") as f:
        head = f.read(sample_bytes)
        h.update(head)
        if stat.st_size > sample_bytes:
            f.seek(max(0, stat.st_size - sample_bytes))
            h.update(f.read(sample_bytes))
    return h.hexdigest()[:16]


def _parse_hms_duration(raw: Any) -> Optional[float]:
    text = str(raw or "").strip()
    if not text:
        return None
    parts = text.split(":")
    try:
        if len(parts) == 3:
            val = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        elif len(parts) == 2:
            val = int(parts[0]) * 60 + float(parts[1])
        else:
            val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) and val > 0 else None


def _parse_stream_duration(stream: dict[str, Any]) -> Optional[float]:
    raw_dur = stream.get("duration")
    if raw_dur is not None:
        try:
            val = float(raw_dur)
            if math.isfinite(val) and val > 0:
                return val
        except (TypeError, ValueError):
            pass
    tags = stream.get("tags")
    if isinstance(tags, dict):
        for k, v in tags.items():
            if str(k).upper() == "DURATION":
                parsed = _parse_hms_duration(v)
                if parsed is not None:
                    return parsed
    return None


def _probe_video_packet_duration(path: Path) -> Optional[float]:
    """Compute actual video-stream duration from packet timestamps when stream metadata lacks duration."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time,duration_time",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        return None
    min_pts: Optional[float] = None
    max_end: Optional[float] = None
    dur_sum = 0.0
    for line in proc.stdout.splitlines():
        cols = [c.strip() for c in line.split(",")]
        pts: Optional[float] = None
        pkt_dur = 0.0
        if cols and cols[0] not in ("", "N/A"):
            try:
                pts = float(cols[0])
            except ValueError:
                pts = None
        if len(cols) > 1 and cols[1] not in ("", "N/A"):
            try:
                pkt_dur = max(0.0, float(cols[1]))
            except ValueError:
                pkt_dur = 0.0
        dur_sum += pkt_dur
        if pts is not None and math.isfinite(pts):
            if min_pts is None or pts < min_pts:
                min_pts = pts
            end_t = pts + pkt_dur
            if max_end is None or end_t > max_end:
                max_end = end_t
    if min_pts is not None and max_end is not None and max_end > min_pts:
        return round(max_end - min_pts, 4)
    return round(dur_sum, 4) if dur_sum > 0 else None


def probe_video(video_path: str | Path) -> VideoMetadata:
    ensure_ffmpeg_available()
    path = Path(video_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"视频文件不存在: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = _run_cmd(cmd)
    info = json.loads(proc.stdout)

    video_stream = None
    has_audio = False
    for s in info.get("streams", []):
        if s.get("codec_type") == "video" and video_stream is None:
            video_stream = s
        elif s.get("codec_type") == "audio":
            has_audio = True

    if video_stream is None:
        raise RuntimeError(f"文件不包含视频流: {path}")

    fmt = info.get("format", {})
    video_duration = _parse_stream_duration(video_stream)
    duration = float(fmt.get("duration") or video_duration or 0.0)
    width = int(video_stream.get("width") or 1920)
    height = int(video_stream.get("height") or 1080)
    codec = str(video_stream.get("codec_name") or "unknown")

    fps_raw = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "60/1"
    fps = 60.0
    if "/" in fps_raw:
        num, den = fps_raw.split("/", 1)
        if float(den) > 0:
            fps = float(num) / float(den)
    else:
        fps = float(fps_raw)
    if fps <= 0 or fps > 300:
        fps = 60.0

    return VideoMetadata(
        path=path,
        duration_sec=duration,
        width=width,
        height=height,
        fps=round(fps, 3),
        has_audio=has_audio,
        codec=codec,
        size_bytes=path.stat().st_size,
        video_duration_sec=video_duration,
    )


def probe_audio_file(audio_path: str | Path) -> dict[str, Any]:
    """Verify that a file contains a valid audio stream and return basic audio metadata."""
    ensure_ffmpeg_available()
    path = Path(audio_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"音频文件不存在: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = _run_cmd(cmd)
    info = json.loads(proc.stdout)
    audio_stream = next(
        (s for s in info.get("streams", []) if s.get("codec_type") == "audio"),
        None,
    )
    if audio_stream is None:
        raise ValueError(f"文件不包含有效音频流: {path.name}")

    fmt = info.get("format", {})
    dur_raw = fmt.get("duration") or audio_stream.get("duration") or 0.0
    try:
        duration_sec = max(0.0, float(dur_raw))
    except (TypeError, ValueError):
        duration_sec = 0.0
    if not math.isfinite(duration_sec) or duration_sec <= 0.0:
        raise ValueError(f"音频时长无效: {path.name}")

    return {
        "path": path,
        "duration_sec": round(duration_sec, 3),
        "codec": str(audio_stream.get("codec_name") or "unknown"),
        "sample_rate": int(audio_stream.get("sample_rate") or 0),
        "channels": int(audio_stream.get("channels") or 0),
        "size_bytes": path.stat().st_size,
    }


_ENCODER_CACHE: dict[str, str] = {}


def detect_best_encoder(preferred: str = "auto") -> str:
    """Detect a working H.264 encoder, actually probing hardware encoders to avoid runtime failures."""
    ensure_ffmpeg_available()
    if preferred != "auto":
        return preferred
    if "auto" in _ENCODER_CACHE:
        return _ENCODER_CACHE["auto"]

    candidates = ["h264_nvenc", "h264_amf", "h264_qsv", "libx264"]
    for enc in candidates:
        if enc == "libx264":
            _ENCODER_CACHE["auto"] = "libx264"
            return "libx264"
        test_cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=256x256:d=0.1",
            "-c:v",
            enc,
            "-f",
            "null",
            "-",
        ]
        proc = subprocess.run(test_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode == 0:
            _ENCODER_CACHE["auto"] = enc
            return enc

    _ENCODER_CACHE["auto"] = "libx264"
    return "libx264"


def encoder_quality_args(encoder: str, crf: int = 18) -> list[str]:
    if encoder == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(crf + 2), "-pix_fmt", "yuv420p"]
    if encoder == "h264_amf":
        return ["-c:v", "h264_amf", "-quality", "balanced", "-qp_i", str(crf + 2), "-qp_p", str(crf + 2), "-pix_fmt", "yuv420p"]
    if encoder == "h264_qsv":
        return ["-c:v", "h264_qsv", "-global_quality", str(crf + 2), "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p"]


def decode_audio_mono_pcm(media_path: str | Path, sample_rate: int = 22050) -> np.ndarray:
    """Decode any audio/video file to mono float32 numpy array using FFmpeg."""
    ensure_ffmpeg_available()
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(Path(media_path).resolve()),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"FFmpeg 音频解码失败: {err[-400:]}")
    if not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32)


def measure_audio_rms_db(media_path: str | Path) -> float:
    """Compute overall RMS loudness in dBFS; returns -120.0 for silence/no audio."""
    try:
        samples = decode_audio_mono_pcm(media_path, sample_rate=8000)
    except RuntimeError:
        return -120.0
    if samples.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if rms <= 1e-6:
        return -120.0
    return round(20.0 * math.log10(rms), 2)


def _build_proxy_timecode_filter(fontsize: int = 22) -> str:
    """Build a subtle top-center yellow HH:MM:SS.mmm timecode pill for proxy-only videos."""
    font_candidates = [
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/consolab.ttf"),
        Path("C:/Windows/Fonts/msyhbd.ttc"),
    ]
    font_opt = ""
    for fp in font_candidates:
        if fp.exists():
            escaped = str(fp).replace("\\", "/").replace(":", r"\:")
            font_opt = f"fontfile='{escaped}':"
            break
    return (
        f"drawtext={font_opt}text='%{{pts\\:hms}}':"
        f"x=(w-text_w)/2:y=4:fontsize={fontsize}:fontcolor=yellow:"
        f"box=1:boxcolor=black@0.75:boxborderw=4"
    )


def _proxy_key(
    start: float,
    end: float,
    height: int,
    fps: float,
    bitrate: str,
    crf: Optional[int] = None,
) -> str:
    payload: list[object] = [start, end, height, fps, bitrate]
    if crf is not None:
        payload.append(crf)
    settings = json.dumps(payload)
    return hashlib.sha256(settings.encode()).hexdigest()[:20]


def validate_video_clip(
    video_path: str | Path,
    *,
    expected_duration_sec: Optional[float] = None,
    min_duration_ratio: float = 0.75,
) -> tuple[bool, str]:
    """Verify that a video clip exists, probes cleanly, demuxes without corruption, and has a reasonable video-stream duration."""
    path = Path(video_path)
    if not path.is_file():
        return False, "文件不存在"
    try:
        if path.stat().st_size <= 0:
            return False, "文件为空"
    except OSError as exc:
        return False, f"无法读取文件大小: {exc}"

    try:
        meta = probe_video(path)
    except Exception as exc:
        return False, f"FFprobe 读取失败: {exc}"

    # Always validate against actual video-stream duration so a longer audio track cannot mask a truncated video tail.
    video_dur = meta.video_duration_sec
    if video_dur is None or video_dur <= 0:
        video_dur = _probe_video_packet_duration(path)
    if video_dur is None or video_dur <= 0:
        video_dur = meta.duration_sec

    if video_dur <= 0:
        return False, f"无效视频流片长 ({video_dur:.2f}s)"

    # Fast packet-level demux check catches truncated +faststart MP4s whose moov header still reports full duration.
    demux_proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-c", "copy", "-f", "null", "-"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if demux_proc.returncode != 0 or (demux_proc.stderr or "").strip():
        tail = (demux_proc.stderr or "").strip().splitlines()[-1:] or ["容器或码流损坏"]
        return False, f"码流完整性校验失败: {tail[0]}"

    if expected_duration_sec is not None and expected_duration_sec > 0:
        min_dur = max(0.4, min(expected_duration_sec * min_duration_ratio, expected_duration_sec - 0.5))
        max_dur = max(expected_duration_sec * 2.5, expected_duration_sec + 15.0)
        if video_dur < min_dur:
            return (
                False,
                f"视频流片长过短 ({video_dur:.2f}s < 预期最低 {min_dur:.2f}s，容器总时长 {meta.duration_sec:.2f}s)",
            )
        if video_dur > max_dur:
            return False, f"视频流片长异常过长 ({video_dur:.2f}s > 预期上限 {max_dur:.2f}s)"
        if meta.duration_sec > max_dur:
            return False, f"容器总时长异常过长 ({meta.duration_sec:.2f}s > 预期上限 {max_dur:.2f}s)"

    return True, ""


def replace_file_atomic(
    staging: Path,
    destination: Path,
    *,
    retries: int = 3,
    delay_sec: float = 0.15,
) -> None:
    """Atomically replace destination with staging, retrying briefly on transient Windows file locks."""
    last_exc: Optional[PermissionError] = None
    attempts = max(1, int(retries) + 1)
    for attempt in range(attempts):
        try:
            staging.replace(destination)
            return
        except PermissionError as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(delay_sec)
    raise PermissionError(
        f"目标文件正被播放器或其他程序占用，无法替换 ({destination.name})，请关闭占用后重试: {last_exc}"
    ) from last_exc


def unlink_file_retry(
    path: Path,
    *,
    retries: int = 10,
    delay_sec: float = 0.1,
) -> bool:
    """Best-effort unlink with brief retries for transient Windows file locks; never raises OSError."""
    attempts = max(1, int(retries) + 1)
    for attempt in range(attempts):
        try:
            path.unlink(missing_ok=True)
            return True
        except PermissionError:
            if attempt + 1 < attempts:
                time.sleep(delay_sec)
        except OSError:
            return False
    return not path.exists()


def _render_atomic(
    cmd: list[str],
    destination: Path,
    *,
    validate: bool = False,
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
        _run_cmd([*cmd, str(staging)])
        if validate:
            ok, reason = validate_video_clip(
                staging,
                expected_duration_sec=expected_duration_sec,
            )
            if not ok:
                raise RuntimeError(f"生成的视频片段校验失败 ({destination.name}): {reason}")
        replace_file_atomic(staging, destination)
    finally:
        staging.unlink(missing_ok=True)


def _render_proxy(cmd: list[str], destination: Path) -> None:
    _render_atomic(cmd, destination, validate=False)


def make_coarse_chunks(
    video_path: Path,
    meta: VideoMetadata,
    cache_dir: Path,
    video_hash: str,
    chunk_duration_sec: float = 480.0,
    overlap_sec: float = 20.0,
    target_height: int = 480,
    target_fps: float = 1.5,
    audio_bitrate: str = "48k",
) -> list[ProxyChunk]:
    """Split a long VOD into overlapped low-bitrate proxy chunks with burned-in timecode for Stage 1."""
    ensure_ffmpeg_available()
    chunk_dir = cache_dir / video_hash / COARSE_PROXY_VERSION
    chunk_dir.mkdir(parents=True, exist_ok=True)

    duration = meta.duration_sec
    if duration <= 0:
        raise RuntimeError(f"视频时长无效: {video_path}")

    step = max(30.0, chunk_duration_sec - overlap_sec)
    starts: list[float] = []
    t = 0.0
    while t < duration:
        starts.append(t)
        if t + chunk_duration_sec >= duration:
            break
        t += step

    tc_filter = _build_proxy_timecode_filter(fontsize=20)
    chunks: list[ProxyChunk] = []
    for idx, start in enumerate(starts):
        end = min(duration, start + chunk_duration_sec)
        seg_dur = end - start
        if seg_dur < 1.0:
            continue
        key = _proxy_key(start, end, target_height, target_fps, audio_bitrate)
        out_path = chunk_dir / f"chunk_{idx:03d}_{key}.mp4"

        if not out_path.exists() or out_path.stat().st_size < 1024:
            vf = f"setpts=PTS-STARTPTS,scale=-2:{target_height},fps={target_fps},{tc_filter}"
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{start:.3f}",
                "-i",
                str(video_path),
                "-t",
                f"{seg_dur:.3f}",
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                str(COARSE_PROXY_CRF),
                "-pix_fmt",
                "yuv420p",
            ]
            if meta.has_audio:
                cmd.extend(["-c:a", "aac", "-ac", "1", "-ar", "16000", "-b:a", audio_bitrate])
            else:
                cmd.append("-an")
            _render_proxy([*cmd, "-movflags", "+faststart"], out_path)

        rms_db = measure_audio_rms_db(out_path) if meta.has_audio else None
        chunks.append(
            ProxyChunk(
                index=idx,
                path=out_path,
                source_start_sec=start,
                source_end_sec=end,
                duration_sec=seg_dur,
                rms_db=rms_db,
            )
        )

    return chunks


def cut_fine_proxy(
    video_path: Path,
    meta: VideoMetadata,
    start_sec: float,
    end_sec: float,
    output_path: Path,
    target_height: int = 1080,
    target_fps: float = 6.0,
    audio_bitrate: str = "96k",
    crf: int = 26,
    *,
    cache: bool = False,
) -> Path:
    """Cut a crisp high-resolution, higher-FPS proxy clip with burned-in timecode for Stage 2."""
    ensure_ffmpeg_available()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    seg_dur = max(0.5, end_sec - start_sec)

    if cache:
        key = _proxy_key(start_sec, end_sec, target_height, target_fps, audio_bitrate, crf=crf)
        output_path = output_path.with_name(f"{output_path.stem}_{key}.mp4")
        if output_path.is_file():
            return output_path

    tc_filter = _build_proxy_timecode_filter(fontsize=26)
    vf = f"setpts=PTS-STARTPTS,scale=-2:min({target_height}\\,ih),fps={target_fps},{tc_filter}"
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, start_sec):.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{seg_dur:.3f}",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
    ]
    if meta.has_audio:
        cmd.extend(["-c:a", "aac", "-ac", "2", "-ar", "44100", "-b:a", audio_bitrate])
    else:
        cmd.append("-an")
    _render_proxy([*cmd, "-movflags", "+faststart"], output_path)
    return output_path


def cut_clip(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    output_path: Path,
    lossless: bool = True,
    encoder: str = "auto",
    crf: int = 18,
    *,
    expected_duration_sec: Optional[float] = None,
) -> Path:
    """Cut an archive clip from the original HD recording atomically via a same-directory temp file."""
    ensure_ffmpeg_available()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    seg_dur = max(0.5, end_sec - start_sec)

    if lossless:
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            f"{max(0.0, start_sec):.3f}",
            "-i",
            str(video_path),
            "-t",
            f"{seg_dur:.3f}",
            "-c",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            "-movflags",
            "+faststart",
        ]
    else:
        enc = detect_best_encoder(encoder)
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            f"{max(0.0, start_sec):.3f}",
            "-i",
            str(video_path),
            "-t",
            f"{seg_dur:.3f}",
            *encoder_quality_args(enc, crf=crf),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
        ]
    _render_atomic(
        cmd,
        output_path,
        validate=True,
        expected_duration_sec=expected_duration_sec,
    )
    return output_path


def discover_videos(input_path: str | Path, recursive: bool = True) -> list[Path]:
    """Return all supported video files from a file or directory."""
    p = Path(input_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"输入路径不存在: {p}")
    if p.is_file():
        return [p]
    iterator = p.rglob("*") if recursive else p.glob("*")
    files = [f for f in iterator if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS]
    return sorted(files)
