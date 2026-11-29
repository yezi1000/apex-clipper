"""Local review application. Only registered source videos can be streamed."""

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

from .ffmpeg_utils import compute_fast_file_hash


def make_server(library, port=0, config=None):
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
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 32768 or not self.path.startswith("/api/"):
                    raise ValueError("无效请求")
                data = json.loads(self.rfile.read(size))
                value = library.change(self.path[5:], data)
                self.reply(200, {"value": value})
            except (KeyError, TypeError, ValueError, sqlite3.IntegrityError) as exc:
                self.reply(400, {"error": str(exc)})

        def do_GET(self):
            if not self.authorized():
                return
            url = urlsplit(self.path)
            if url.path == "/":
                self.reply(
                    200,
                    Path(__file__).with_name("review.html").read_bytes(),
                    "text/html; charset=utf-8",
                )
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

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(library, port, open_browser, config=None):
    with make_server(library, port, config) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
