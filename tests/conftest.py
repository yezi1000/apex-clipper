"""Shared pytest fixtures, media generators, and mock API helpers for Apex Clipper tests."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
from types import SimpleNamespace
import wave

import numpy as np
import pytest

from apex_clipper.schemas import (
    CoarseCandidate,
    CoarseScanResult,
    FineHighlight,
    FineKillEvent,
    FineScanResult,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REVIEW_HTML_PATH = REPO_ROOT / "src" / "apex_clipper" / "review.html"
REVIEW_JS_PATH = REPO_ROOT / "src" / "apex_clipper" / "review.js"


def read_review_html() -> str:
    """Read the review desk HTML template."""
    return REVIEW_HTML_PATH.read_text(encoding="utf-8")


def read_review_js() -> str:
    """Read the review desk frontend JavaScript bundle."""
    return REVIEW_JS_PATH.read_text(encoding="utf-8")


def require_node() -> str:
    """Return the Node.js executable path or skip the test cleanly if unavailable."""
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("Node.js not available")
    return node_bin


def extract_js_function(source: str, name: str) -> str:
    """Extract a top-level JS function block from review.js by brace matching."""
    m = re.search(rf"(?:async\s+)?function\s+{re.escape(name)}\s*\([^)]*\)\s*\{{", source)
    assert m is not None, f"JS function {name} not found in review.js"
    start = m.start()
    depth = 0
    for idx in range(m.end() - 1, len(source)):
        ch = source[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[start : idx + 1]
    raise AssertionError(f"Unclosed JS function {name}")


def create_synthetic_bgm_wav(
    path: Path,
    *,
    bpm: float = 120.0,
    duration_sec: float = 16.0,
    sr: int = 22050,
) -> Path:
    """Create a synthetic kick-drum WAV with a clear energy Drop at 4.0 seconds."""
    n = int(round(duration_sec * sr))
    y = np.zeros(n, dtype=np.float32)

    period = 60.0 / bpm
    beat_idx = 0
    bt = 0.0
    while bt < duration_sec - 0.15:
        start_i = int(round(bt * sr))
        kick_len = int(round(0.12 * sr))
        end_i = min(n, start_i + kick_len)
        kt = np.arange(end_i - start_i, dtype=np.float32) / sr

        # Quiet intro before 4.0s, loud drop from 4.0s onward
        amp = 0.20 if bt < 3.9 else (0.95 if beat_idx % 4 == 0 else 0.70)
        freq = 130.0 * np.exp(-kt * 18.0) + 45.0
        kick = amp * np.sin(2.0 * np.pi * freq * kt) * np.exp(-kt * 22.0)
        y[start_i:end_i] += kick
        bt += period
        beat_idx += 1

    y = np.clip(y, -0.98, 0.98)
    pcm16 = (y * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return path


def generate_test_video(path: Path, duration_sec: float = 16.0) -> Path:
    """Synthesize a lightweight H.264/AAC test video using FFmpeg."""
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=640x360:rate=30:duration={duration_sec}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=44100:duration={duration_sec}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(path),
    ]
    subprocess.run(cmd, check=True)
    return path


def make_hybrid_signal_video(path: Path) -> Path:
    """15s synthetic video with a bright top-right HUD flash + visual burst + audio spike at t=7..8.5s."""
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=640x360:r=15:d=15,"
        "drawbox=x=520:y=8:w=110:h=34:color=white:t=fill:enable='between(t,7,8.5)',"
        "drawbox=x=200:y=100:w=240:h=160:color=red:t=fill:enable='between(t,7,8.5)'",
        "-f",
        "lavfi",
        "-i",
        "aevalsrc=exprs='if(between(t,7,8.5),0.8*sin(2*PI*1800*t),0.01*sin(2*PI*200*t))':s=16000:d=15",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(path),
    ]
    subprocess.run(cmd, check=True)
    return path


class FakeFilesAPI:
    def __init__(self) -> None:
        self.uploaded: list[str] = []
        self.deleted: list[str] = []

    def upload(self, *, file: str):
        name = f"files/fake_{len(self.uploaded)}"
        self.uploaded.append(file)
        return SimpleNamespace(
            name=name,
            uri=f"https://generativelanguage.googleapis.com/v1/{name}",
            mime_type="video/mp4",
            state=SimpleNamespace(name="ACTIVE"),
        )

    def get(self, *, name: str):
        return SimpleNamespace(
            name=name,
            uri=f"https://generativelanguage.googleapis.com/v1/{name}",
            mime_type="video/mp4",
            state=SimpleNamespace(name="ACTIVE"),
        )

    def delete(self, *, name: str):
        self.deleted.append(name)


class FakeInteractionsAPI:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            payload = CoarseScanResult(
                is_gameplay=True,
                candidates=[
                    CoarseCandidate(
                        start_time="00:04",
                        end_time="00:11",
                        estimated_knocks=3,
                        priority="high",
                        brief="R-99一梭子灭队",
                    )
                ],
            )
        else:
            payload = FineScanResult(
                highlights=[
                    FineHighlight(
                        is_valid_highlight=True,
                        clip_start="00:01.5",
                        clip_end="00:10.0",
                        peak_moment="00:07.8",
                        score=9.3,
                        category="灭队_残局",
                        knock_count=3,
                        headshot_count=2,
                        is_squad_wipe=True,
                        is_clutch=True,
                        is_shield_swap=True,
                        has_movement_tech=False,
                        legend="地平线",
                        weapons=["R-99", "和平捍卫者"],
                        tags=["1v3", "灭队", "换甲"],
                        hook_caption="地平线丝血换甲灭队",
                        reason="电梯拉高一梭子击倒两人后换甲收尾灭队",
                        kills=[
                            FineKillEvent(
                                time="00:04.2",
                                event_type="knock",
                                is_one_clip=True,
                                weapon="R-99",
                                note="一梭子倒地",
                            ),
                            FineKillEvent(
                                time="00:07.8",
                                event_type="squad_wipe",
                                is_headshot=True,
                                weapon="和平捍卫者",
                                note="贴脸满喷灭队",
                            ),
                        ],
                    )
                ]
            )
        usage = (
            SimpleNamespace(
                total_input_tokens=100_000,
                total_cached_tokens=0,
                total_tool_use_tokens=0,
                total_output_tokens=1_000,
                total_thought_tokens=1_000,
                total_tokens=102_000,
            )
            if len(self.calls) == 1
            else SimpleNamespace(
                total_input_tokens=50_000,
                total_cached_tokens=0,
                total_tool_use_tokens=0,
                total_output_tokens=1_500,
                total_thought_tokens=2_500,
                total_tokens=54_000,
            )
        )
        return SimpleNamespace(
            id=f"int_{len(self.calls)}",
            status="completed",
            output_text=payload.model_dump_json(),
            usage=usage,
        )


# Backward-compatible private-name aliases for existing test imports
_FakeFilesAPI = FakeFilesAPI
_FakeInteractionsAPI = FakeInteractionsAPI
_generate_test_video = generate_test_video
_make_hybrid_signal_video = make_hybrid_signal_video
_extract_js_function = extract_js_function


@pytest.fixture
def fake_files_api() -> FakeFilesAPI:
    return FakeFilesAPI()


@pytest.fixture
def fake_interactions_api() -> FakeInteractionsAPI:
    return FakeInteractionsAPI()


@pytest.fixture
def review_js() -> str:
    return read_review_js()
