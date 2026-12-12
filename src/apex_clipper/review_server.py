"""Interactive local review desk server backed by SQLite (primary curation UI).

Unlike ``dashboard.py`` (which writes a static, read-only offline HTML snapshot
to ``output/index.html``), this server provides live pagination, attribution
confirmation, bad-case annotations, cut-list authoring, and authenticated local
source-video streaming. Only registered source videos can be streamed.
"""

import json
import mimetypes
import re
import sqlite3
import subprocess
import tempfile
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .beat_sync import analyze_bgm
from .config import AppConfig, load_config
from .export_jobs import (
    MAX_BGM_UPLOAD_BYTES,
    ExportJobManager,
    list_managed_bgm,
    resolve_bgm_path,
    reveal_path_in_os,
    save_uploaded_bgm,
)
from .ffmpeg_utils import compute_fast_file_hash


class _ReviewHTTPServer(ThreadingHTTPServer):
    def __init__(self, server_address, handler_cls, export_manager: ExportJobManager):
        self.export_manager = export_manager
        super().__init__(server_address, handler_cls)

    def server_close(self):
        try:
            self.export_manager.shutdown()
        finally:
            super().server_close()


def _resolve_server_config(library, config, app_config):
    if app_config is not None:
        return app_config
    if config is not None:
        return load_config(config)
    db_path = getattr(getattr(library, "db", None), "db_path", None)
    base_dir = Path(db_path).resolve().parent if db_path else Path.cwd()
    return AppConfig(base_dir=base_dir)


def make_server(library, port=0, config=None, *, app_config=None, export_manager=None):
    resolved_cfg = _resolve_server_config(library, config, app_config)
    manager = export_manager or ExportJobManager(resolved_cfg)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, data, mime="application/json"):
            body = (
                data
                if isinstance(data, bytes)
                else json.dumps(data, ensure_ascii=False).encode()
            )
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def authorized(self, write=False):
            host = f"127.0.0.1:{self.server.server_port}"
            if self.headers.get("Host") != host or (
                write and self.headers.get("Origin") != "http://" + host
            ):
                self.send_error(403)
                return False
            return True

        def do_POST(self):
            if not self.authorized(True):
                return
            url = urlsplit(self.path)
            qs = parse_qs(url.query)
            try:
                if url.path == "/api/bgm-upload":
                    size = int(self.headers.get("Content-Length", 0))
                    if size <= 0:
                        self.reply(400, {"error": "上传的 BGM 文件为空"})
                        return
                    if size > MAX_BGM_UPLOAD_BYTES:
                        self.reply(
                            413,
                            {"error": f"BGM 文件超过大小限制（最大 {MAX_BGM_UPLOAD_BYTES // (1024 * 1024)} MB）"},
                        )
                        return
                    filename = (qs.get("filename") or [""])[0] or self.headers.get("X-Filename", "")
                    raw_bytes = self.rfile.read(size)
                    saved = save_uploaded_bgm(resolved_cfg, filename, raw_bytes)
                    self.reply(
                        200,
                        {"bgm": saved, "managed_bgm": list_managed_bgm(resolved_cfg)},
                    )
                    return

                if match := re.fullmatch(r"/api/exports/([A-Za-z0-9_-]+)/cancel", url.path):
                    size = int(self.headers.get("Content-Length", 0))
                    if size > 65536:
                        raise ValueError("无效请求")
                    if size > 0:
                        self.rfile.read(size)
                    try:
                        job = manager.cancel(match[1])
                    except KeyError:
                        self.reply(404, {"error": "导出任务不存在"})
                        return
                    self.reply(200, {"job": job})
                    return

                if match := re.fullmatch(r"/api/exports/([A-Za-z0-9_-]+)/reveal", url.path):
                    size = int(self.headers.get("Content-Length", 0))
                    if size > 65536:
                        raise ValueError("无效请求")
                    if size > 0:
                        self.rfile.read(size)
                    try:
                        out_path = manager.get_job_output_path(match[1])
                    except KeyError:
                        self.reply(404, {"error": "导出任务不存在"})
                        return
                    reveal_path_in_os(out_path)
                    self.reply(200, {"ok": True, "path": str(out_path)})
                    return

                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 65536 or not url.path.startswith("/api/"):
                    raise ValueError("无效请求")
                data = json.loads(self.rfile.read(size))
                op = url.path[5:]
                if op == "exports":
                    job = manager.submit_cut_list_export(library, data)
                    self.reply(202, {"job": job})
                    return
                if op == "bgm-analyze":
                    if not isinstance(data, dict):
                        raise ValueError("无效请求")
                    bgm_file = resolve_bgm_path(
                        resolved_cfg,
                        bgm_id=str(data.get("bgm_id") or ""),
                        bgm_path=str(data.get("bgm_path") or ""),
                        verify_audio=True,
                    )
                    if bgm_file is None:
                        raise ValueError("请先选择或填写 BGM 文件")
                    grid = analyze_bgm(bgm_file)
                    self.reply(
                        200,
                        {
                            "bgm_name": bgm_file.name,
                            "bpm": grid.bpm,
                            "duration_sec": grid.duration_sec,
                            "drop_time_sec": grid.drop_time_sec,
                            "beat_count": len(grid.beats),
                            "strong_beat_count": len(grid.strong_beats),
                            "engine": grid.engine,
                        },
                    )
                    return
                if op == "annotate":
                    ann = library.annotate(data)
                    self.reply(200, {"value": ann["id"], "annotation": ann})
                    return
                if op == "annotate-revise":
                    ann = library.revise_annotation(int(data["id"]), data)
                    self.reply(200, {"value": ann["id"], "annotation": ann})
                    return
                if op == "annotate-undo":
                    ann = library.set_annotation_active(
                        int(data["id"]),
                        active=False,
                        expected_revision=data.get("expected_revision"),
                    )
                    self.reply(200, {"value": ann["id"], "annotation": ann})
                    return
                if op == "annotate-restore":
                    ann = library.set_annotation_active(
                        int(data["id"]),
                        active=True,
                        expected_revision=data.get("expected_revision"),
                    )
                    self.reply(200, {"value": ann["id"], "annotation": ann})
                    return
                result = library.change_detail(op, data)
                self.reply(200, result)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
            except FileExistsError as exc:
                self.reply(409, {"error": str(exc)})
            except (
                KeyError,
                TypeError,
                ValueError,
                OverflowError,
                FileNotFoundError,
                sqlite3.IntegrityError,
                RuntimeError,
                OSError,
            ) as exc:
                self.reply(400, {"error": str(exc)})
            except sqlite3.OperationalError as exc:
                self.reply(503, {"error": f"数据库正忙，请稍后重试 ({exc})"})

        def do_GET(self):
            if not self.authorized():
                return
            url = urlsplit(self.path)
            qs = parse_qs(url.query)

            def q_first(name, default=""):
                vals = qs.get(name)
                return vals[0] if vals else default

            def q_int(name, default=None):
                raw = q_first(name, "")
                if not raw or raw == "all":
                    return default
                return int(raw)

            if url.path == "/":
                self.reply(
                    200,
                    Path(__file__).with_name("review.html").read_bytes(),
                    "text/html; charset=utf-8",
                )
            elif url.path == "/review.js":
                self.reply(
                    200,
                    Path(__file__).with_name("review.js").read_bytes(),
                    "application/javascript; charset=utf-8",
                )
            elif url.path == "/api/bootstrap":
                try:
                    self.reply(
                        200,
                        dict(
                            library.bootstrap(),
                            config=str(config.resolve()) if config else None,
                            export_defaults=manager.defaults_payload(),
                        ),
                    )
                except sqlite3.OperationalError as exc:
                    self.reply(503, {"error": f"数据库正忙，请稍后重试 ({exc})"})
            elif url.path == "/api/exports":
                self.reply(200, {"jobs": manager.list_jobs()})
            elif match := re.fullmatch(r"/api/exports/([A-Za-z0-9_-]+)/media", url.path):
                try:
                    out_path = manager.get_job_output_path(match[1], require_target="mp4")
                    self.stream(out_path)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
                except KeyError:
                    self.reply(404, {"error": "导出任务不存在"})
                except (ValueError, FileNotFoundError, OSError) as exc:
                    self.reply(400, {"error": str(exc)})
            elif match := re.fullmatch(r"/api/exports/([A-Za-z0-9_-]+)", url.path):
                job = manager.get_job(match[1])
                if job is None:
                    self.reply(404, {"error": "导出任务不存在"})
                else:
                    self.reply(200, {"job": job})
            elif url.path == "/api/assets":
                try:
                    payload = library.query_assets(
                        video_id=q_int("video_id", None),
                        status_filter=q_first("filter", "all"),
                        kind=q_first("kind", ""),
                        weapon=q_first("weapon", ""),
                        sort=q_first("sort", "time"),
                        search=q_first("q", ""),
                        page=q_int("page", 1) or 1,
                        page_size=q_int("page_size", 50) or 50,
                    )
                    self.reply(200, payload)
                except (ValueError, OverflowError) as exc:
                    self.reply(400, {"error": str(exc)})
                except sqlite3.OperationalError as exc:
                    self.reply(503, {"error": f"数据库正忙，请稍后重试 ({exc})"})
            elif url.path == "/api/windows":
                try:
                    self.reply(
                        200,
                        {"windows": library.query_windows(video_id=q_int("video_id", None))},
                    )
                except (ValueError, OverflowError) as exc:
                    self.reply(400, {"error": str(exc)})
                except sqlite3.OperationalError as exc:
                    self.reply(503, {"error": f"数据库正忙，请稍后重试 ({exc})"})
            elif url.path == "/api/annotations":
                try:
                    include_inactive = q_first("include_inactive", "0") in {"1", "true"}
                    anns = library.list_annotations(
                        video_id=q_int("video_id", None),
                        include_inactive=include_inactive,
                    )
                    self.reply(200, {"annotations": anns})
                except (ValueError, OverflowError) as exc:
                    self.reply(400, {"error": str(exc)})
                except sqlite3.OperationalError as exc:
                    self.reply(503, {"error": f"数据库正忙，请稍后重试 ({exc})"})
            elif match := re.fullmatch(r"/api/annotations/(\d+)/history", url.path):
                try:
                    self.reply(
                        200,
                        {"history": library.get_annotation_history(int(match[1]))},
                    )
                except (ValueError, OverflowError) as exc:
                    self.reply(400, {"error": str(exc)})
                except sqlite3.OperationalError as exc:
                    self.reply(503, {"error": f"数据库正忙，请稍后重试 ({exc})"})
            elif match := re.fullmatch(r"/api/lists/(\d+)", url.path):
                try:
                    cut_list = library.get_cut_list(int(match[1]))
                    if cut_list is None:
                        self.reply(404, {"error": "剪辑单不存在"})
                    else:
                        self.reply(200, {"list": cut_list})
                except (ValueError, OverflowError) as exc:
                    self.reply(400, {"error": str(exc)})
                except sqlite3.OperationalError as exc:
                    self.reply(503, {"error": f"数据库正忙，请稍后重试 ({exc})"})
            elif url.path == "/api/state":
                self.reply(
                    200,
                    dict(
                        library.catalog(),
                        config=str(config.resolve()) if config else None,
                    ),
                )
            elif match := re.fullmatch(r"/(media|preview)/(\d+)", url.path):
                try:
                    with library.db._connect() as conn:
                        row = conn.execute(
                            "SELECT * FROM source_videos WHERE id=?", (int(match[2]),)
                        ).fetchone()
                    if not row or not row["file_path"]:
                        raise ValueError("录像不可用")
                    path = Path(row["file_path"])
                    if compute_fast_file_hash(path) != row["file_hash"]:
                        raise ValueError("录像指纹已改变")
                    if match[1] == "preview":
                        start = max(
                            0,
                            min(
                                float(parse_qs(url.query).get("start", [0])[0]),
                                row["duration_sec"],
                            ),
                        )
                        with tempfile.TemporaryDirectory() as tmp:
                            preview = Path(tmp) / "preview.mp4"
                            subprocess.run(
                                [
                                    "ffmpeg",
                                    "-v",
                                    "error",
                                    "-ss",
                                    str(start),
                                    "-i",
                                    str(path),
                                    "-t",
                                    "30",
                                    "-map",
                                    "0:v:0",
                                    "-map",
                                    "0:a:0?",
                                    "-vf",
                                    "scale=-2:min(720\\,ih)",
                                    "-c:v",
                                    "libx264",
                                    "-preset",
                                    "ultrafast",
                                    "-pix_fmt",
                                    "yuv420p",
                                    "-c:a",
                                    "aac",
                                    "-movflags",
                                    "+faststart",
                                    str(preview),
                                ],
                                check=True,
                                timeout=120,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                            )
                            self.reply(200, preview.read_bytes(), "video/mp4")
                    else:
                        self.stream(path)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
                except (ValueError, OSError, subprocess.SubprocessError) as exc:
                    self.reply(400, {"error": str(exc)})
            else:
                self.send_error(404)

        def stream(self, path):
            size = path.stat().st_size
            lo, hi = 0, size - 1
            requested = self.headers.get("Range")
            if requested:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
                if not match or not any(match.groups()):
                    self.send_error(416)
                    return
                if match[1]:
                    lo = int(match[1])
                    hi = min(hi, int(match[2])) if match[2] else hi
                else:
                    lo = max(0, size - int(match[2]))
                if not 0 <= lo <= hi:
                    self.send_error(416)
                    return
            with path.open("rb") as fp:
                self.send_response(206 if requested else 200)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(hi - lo + 1))
                self.send_header(
                    "Content-Type",
                    mimetypes.guess_type(path.name)[0] or "application/octet-stream",
                )
                if requested:
                    self.send_header("Content-Range", f"bytes {lo}-{hi}/{size}")
                self.end_headers()
                fp.seek(lo)
                remaining = hi - lo + 1
                while remaining:
                    chunk = fp.read(min(262144, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

    return _ReviewHTTPServer(("127.0.0.1", port), Handler, manager)


def serve(library, port, open_browser, config=None, *, app_config=None):
    with make_server(library, port, config, app_config=app_config) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
