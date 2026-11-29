"""Tests for selectable API presets, Flex tier pricing, and the zero-API Antigravity bridge."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from apex_clipper.bridge import import_fine_results, prepare_coarse_batch, prepare_fine_batch
from apex_clipper.config import AppConfig, apply_preset
from apex_clipper.database import HighlightDatabase
from apex_clipper.export_ffmpeg import archive_highlights
from apex_clipper.gemini_client import GeminiVideoAnalyzer
from apex_clipper.pricing import TokenUsage
from apex_clipper.schemas import CoarseScanResult


def _make_video(path: Path, duration_sec: float = 14.0) -> Path:
    subprocess.run(
        [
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
        ],
        check=True,
    )
    return path


def test_presets_and_flex_pricing() -> None:
    cfg = AppConfig()
    apply_preset(cfg, "balanced")
    assert cfg.gemini.service_tier == "flex"
    assert cfg.gemini.fine_thinking_level == "low"
    assert cfg.proxy.fine_fps == 3.0

    apply_preset(cfg, "budget")
    assert cfg.gemini.fine_model == "gemini-3.5-flash-lite"
    assert cfg.gemini.service_tier == "flex"

    raw_usage = SimpleNamespace(
        total_input_tokens=1_000_000,
        total_cached_tokens=0,
        total_tool_use_tokens=0,
        total_output_tokens=100_000,
        total_thought_tokens=100_000,
        total_tokens=1_200_000,
    )
    std = TokenUsage.from_interaction_usage("gemini-4-hydrogen", raw_usage, service_tier="standard")
    flex = TokenUsage.from_interaction_usage("gemini-4-hydrogen", raw_usage, service_tier="flex")
    # Standard: 1.50 + 0.2*7.50 = 3.00; Flex (50% off): 1.50
    assert abs(std.cost_usd - 3.0) < 1e-5
    assert abs(flex.cost_usd - 1.5) < 1e-5


def test_flex_service_tier_passed_to_interactions_api(tmp_path: Path) -> None:
    vod = _make_video(tmp_path / "mini.mp4", duration_sec=4.0)
    cfg = AppConfig(base_dir=tmp_path)
    apply_preset(cfg, "balanced")

    captured: list[dict] = []

    class _Files:
        def upload(self, *, file: str):
            return SimpleNamespace(name="files/f1", uri="https://x/f1", mime_type="video/mp4", state=SimpleNamespace(name="ACTIVE"))

        def delete(self, *, name: str):
            pass

    class _Interactions:
        def create(self, **kwargs):
            captured.append(kwargs)
            return SimpleNamespace(
                id="i1",
                status="completed",
                output_text=CoarseScanResult(is_gameplay=False, candidates=[]).model_dump_json(),
                usage=SimpleNamespace(
                    total_input_tokens=10_000,
                    total_cached_tokens=0,
                    total_tool_use_tokens=0,
                    total_output_tokens=200,
                    total_thought_tokens=0,
                    total_tokens=10_200,
                ),
            )

    analyzer = GeminiVideoAnalyzer(cfg, client=SimpleNamespace(files=_Files(), interactions=_Interactions()))
    _, usage = analyzer.analyze_video_with_usage(
        vod,
        system_prompt="sys",
        user_prompt="usr",
        response_model=CoarseScanResult,
        model=cfg.gemini.coarse_model,
        thinking_level="low",
    )
    assert captured[0]["service_tier"] == "flex"
    assert usage.service_tier == "flex"


def test_zero_api_antigravity_bridge_roundtrip(tmp_path: Path) -> None:
    vod = _make_video(tmp_path / "apex_zero_api.mp4", duration_sec=14.0)
    cfg = AppConfig(base_dir=tmp_path)
    cfg.proxy.chunk_duration_sec = 60.0
    cfg.proxy.fine_pad_before_sec = 1.5
    cfg.proxy.fine_pad_after_sec = 1.5
    db = HighlightDatabase(tmp_path / "highlights.db")

    # 1. Stage 1 local coarse proxy preparation (0 API calls)
    coarse_manifest, coarse_manifest_path = prepare_coarse_batch(vod, cfg, db)
    assert coarse_manifest_path.exists()
    assert "$ref" not in json.dumps(coarse_manifest["schema"])
    assert "$defs" not in json.dumps(coarse_manifest["schema"])
    assert len(coarse_manifest["videos"]) == 1
    chunk_info = coarse_manifest["videos"][0]["chunks"][0]
    assert Path(chunk_info["proxy_path"]).exists()

    # 2. Simulated Stage 1 subagent output -> prepare_fine_batch
    coarse_results_path = tmp_path / "coarse_results.json"
    coarse_results_path.write_text(
        json.dumps(
            {
                "videos": [
                    {
                        "source_video": coarse_manifest["videos"][0]["source_video"],
                        "file_hash": coarse_manifest["videos"][0]["file_hash"],
                        "chunks": [
                            {
                                "chunk_index": 0,
                                "source_start_sec": chunk_info["source_start_sec"],
                                "duration_sec": chunk_info["duration_sec"],
                                "is_gameplay": True,
                                "candidates": [
                                    {
                                        "start_time": "00:03",
                                        "end_time": "00:10",
                                        "estimated_knocks": 2,
                                        "priority": "high",
                                        "brief": "R-99一梭子双杀",
                                    }
                                ],
                            }
                        ],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    fine_manifest, fine_manifest_path = prepare_fine_batch(coarse_results_path, cfg, fine_fps=4.0)
    assert fine_manifest_path.exists()
    assert "$ref" not in json.dumps(fine_manifest["schema"])
    assert "$defs" not in json.dumps(fine_manifest["schema"])
    iv_info = fine_manifest["videos"][0]["intervals"][0]
    assert Path(iv_info["proxy_path"]).exists()

    # 3. Simulated Stage 2 subagent output -> import_fine_results
    fine_results_path = tmp_path / "fine_results.json"
    fine_results_path.write_text(
        json.dumps(
            {
                "videos": [
                    {
                        "source_video": fine_manifest["videos"][0]["source_video"],
                        "file_hash": fine_manifest["videos"][0]["file_hash"],
                        "intervals": [
                            {
                                "interval_index": 0,
                                "start_sec": iv_info["start_sec"],
                                "end_sec": iv_info["end_sec"],
                                "highlights": [
                                    {
                                        "is_valid_highlight": True,
                                        "clip_start": "00:01.0",
                                        "clip_end": "00:08.0",
                                        "peak_moment": "00:06.2",
                                        "score": 8.9,
                                        "category": "一梭子锁死",
                                        "knock_count": 2,
                                        "headshot_count": 1,
                                        "is_squad_wipe": True,
                                        "is_clutch": False,
                                        "is_shield_swap": True,
                                        "has_movement_tech": True,
                                        "legend": "恶灵",
                                        "weapons": ["R-99"],
                                        "tags": ["一梭子", "换甲", "灭队"],
                                        "hook_caption": "恶灵换甲一梭子双杀",
                                        "reason": "贴脸丝滑换甲一梭子锁死两人完成灭队",
                                        "kills": [
                                            {
                                                "time": "00:06.2",
                                                "event_type": "squad_wipe",
                                                "is_headshot": True,
                                                "is_one_clip": True,
                                                "weapon": "R-99",
                                                "note": "一梭子灭队",
                                            }
                                        ],
                                    }
                                ],
                            }
                        ],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    imported = import_fine_results(fine_results_path, cfg, db)
    assert imported["videos_processed"] == 1
    assert imported["highlights_saved"] == 1

    rows = db.query_highlights()
    assert len(rows) == 1
    assert rows[0].legend == "恶灵"
    assert rows[0].score == 8.9

    # Ensure downstream archive works seamlessly on imported zero-API highlights
    archived = archive_highlights(db, rows, cfg, lossless=True)
    assert len(archived) == 1
    assert archived[0].exists()


def test_antigravity_workflow_script_syntax() -> None:
    wf = Path(__file__).resolve().parents[1] / "workflows" / "antigravity_scan.py"
    assert wf.exists()
    source = wf.read_text(encoding="utf-8")
    # Workflow scripts allow top-level `await` (executed inside async runner); verify via wrapping
    wrapped = "async def _wf_check():\n" + "\n".join(f"    {line}" for line in source.splitlines())
    compile(wrapped, str(wf), "exec")


@pytest.mark.parametrize("score, expected", [(8.0, ["37"]), (6.5, [])])
def test_workflow_exports_only_eligible_batch_ids(tmp_path, monkeypatch, score, expected):
    workflow = Path(__file__).resolve().parents[1] / "workflows" / "antigravity_scan.py"
    video = dict(source_video="match.mp4", video_name="match", file_hash="hash",
                 chunks=[], intervals=[])
    exported = []

    def run(cmd, **kwargs):
        if "--output" in cmd:
            Path(cmd[cmd.index("--output") + 1]).write_text(
                json.dumps(dict(videos=[video], schema={}, system_prompt="")), encoding="utf-8")
        if "--result-json" in cmd:
            Path(cmd[cmd.index("--result-json") + 1]).write_text(
                json.dumps([dict(id=37, score=score, knocks=2)]), encoding="utf-8")
        if "export-mp4" in cmd or "export-jy" in cmd:
            exported.append(cmd[cmd.index("--ids") + 1])
        return SimpleNamespace(returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.chdir(tmp_path)
    env = dict(args=dict(input_path="match.mp4", export_jy=True, export_mp4=True),
               phase=lambda message: None, log=lambda message: None)
    source = workflow.read_text(encoding="utf-8")
    exec("async def run_workflow():\n" + "\n".join("    " + line for line in source.splitlines()), env)
    asyncio.run(env["run_workflow"]())
    assert exported == expected * 2
