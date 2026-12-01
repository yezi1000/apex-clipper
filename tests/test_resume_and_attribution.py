"""Acceptance tests for TODO #1 (upload URI reuse, per-chunk resume, transfer stats)
and Step 0 / TODO #2.1 (raw output vs HUD attribution decoupling & conflict preservation)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import _FakeFilesAPI, _generate_test_video
from typer.testing import CliRunner

from apex_clipper.attribution import HUD_RULE_VERSION
from apex_clipper.bridge import import_fine_results
from apex_clipper.cli import app
from apex_clipper.config import AppConfig
from apex_clipper.database import HighlightDatabase
from apex_clipper.gemini_client import GeminiVideoAnalyzer
from apex_clipper.review import ReviewLibrary
from apex_clipper.scanner import ApexMatchScanner
from apex_clipper.schemas import (
    CoarseCandidate,
    CoarseScanResult,
    FineHighlight,
    FineKillEvent,
    FineScanResult,
    HudCheck,
    ObservedKill,
)


def _usage(inp: int, out: int = 500, thought: int = 200) -> SimpleNamespace:
    return SimpleNamespace(
        total_input_tokens=inp,
        total_cached_tokens=0,
        total_tool_use_tokens=0,
        total_output_tokens=out,
        total_thought_tokens=thought,
        total_tokens=inp + out + thought,
    )


def _sample_coarse(start: str, end: str, brief: str) -> str:
    return CoarseScanResult(
        is_gameplay=True,
        candidates=[
            CoarseCandidate(
                start_time=start,
                end_time=end,
                estimated_knocks=1,
                priority="high",
                brief=brief,
            )
        ],
    ).model_dump_json()


def _sample_fine() -> str:
    return FineScanResult(
        hud_check=HudCheck(
            player_name="TestPlayer",
            kills_before=1,
            kills_after=2,
            damage_before=200,
            damage_after=410,
            player_dealt_damage="yes",
            note="击杀和伤害均上涨",
        ),
        events=[
            ObservedKill(
                time="00:04.0",
                event_type="knock",
                attribution="player",
                weapon="R-99",
                is_one_clip=True,
                note="R-99一梭子击倒",
            )
        ],
        highlights=[
            FineHighlight(
                is_valid_highlight=True,
                clip_start="00:01.0",
                clip_end="00:07.0",
                peak_moment="00:04.0",
                score=8.5,
                category="一梭子锁死",
                knock_count=1,
                legend="恶灵",
                weapons=["R-99"],
                tags=["一梭子"],
                hook_caption="R-99 精准锁死",
                reason="一梭子满血锁死对手",
                kills=[FineKillEvent(time="00:04.0", event_type="knock", is_one_clip=True, weapon="R-99")],
            )
        ],
    ).model_dump_json()


@pytest.mark.slow
def test_coarse_resume_skips_completed_chunks_after_last_chunk_failure(tmp_path: Path, monkeypatch) -> None:
    """Acceptance #1: when the last coarse chunk fails and restarts, prior chunks are neither re-uploaded nor re-inferred."""
    # 72s video with 40s chunks and 10s overlap -> 3 chunks: [0,40], [30,70], [60,72]
    vod = _generate_test_video(tmp_path / "three_chunks.mp4", duration_sec=72.0)
    cfg = AppConfig(base_dir=tmp_path)
    cfg.proxy.chunk_duration_sec = 40.0
    cfg.proxy.chunk_overlap_sec = 10.0
    cfg.proxy.coarse_fps = 1.0
    cfg.gemini.max_retries = 1
    monkeypatch.setattr("apex_clipper.gemini_client.time.sleep", lambda _: None)

    db = HighlightDatabase(tmp_path / "resume.db")
    fake_files = _FakeFilesAPI()
    calls: list[dict] = []
    fail_last_chunk = {"active": True}

    def create(**kwargs):
        calls.append(kwargs)
        idx = len(calls)
        if fail_last_chunk["active"]:
            if idx == 1:
                return SimpleNamespace(id="c1", status="completed", output_text=_sample_coarse("00:05", "00:12", "第一段交火"), usage=_usage(10_000))
            if idx == 2:
                return SimpleNamespace(id="c2", status="completed", output_text=CoarseScanResult(is_gameplay=True, candidates=[]).model_dump_json(), usage=_usage(10_000))
            raise RuntimeError("503 Service Unavailable on last chunk")
        # Restart run: only chunk 3 (coarse) should be called!
        return SimpleNamespace(id=f"c{idx}", status="completed", output_text=_sample_coarse("00:02", "00:08", "第三段交火"), usage=_usage(8_000))

    client = SimpleNamespace(files=fake_files, interactions=SimpleNamespace(create=create))
    scanner = ApexMatchScanner(cfg, db, analyzer=GeminiVideoAnalyzer(cfg, client=client))

    # Run 1: chunks 1 & 2 succeed and persist immediately; chunk 3 fails
    with pytest.raises(RuntimeError, match="503 Service Unavailable"):
        scanner.scan_video(vod, stage="coarse")

    assert len(fake_files.uploaded) == 3
    assert len(calls) == 3
    with sqlite3.connect(db.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM coarse_chunks").fetchone()[0] == 2

    # Run 2: restart -> chunks 1 & 2 MUST be reused with 0 uploads and 0 inferences; only chunk 3 runs
    fail_last_chunk["active"] = False
    uploaded_before = len(fake_files.uploaded)
    calls_before = len(calls)

    summary = scanner.scan_video(vod, stage="coarse")
    assert not summary.skipped
    assert summary.coarse_chunks == 3
    assert summary.reused_chunks == 2
    assert summary.upload_count == 1
    assert summary.duplicate_uploads == 1  # chunk 3 was already uploaded in failed Run 1
    assert len(fake_files.uploaded) - uploaded_before == 1
    assert len(calls) - calls_before == 1
    assert summary.candidate_intervals == 2

    # Verify per-video transfer telemetry is separated from model token cost
    stats = db.get_stats()
    assert stats["transfer"]["upload_count"] == 4
    assert stats["transfer"]["duplicate_uploads"] == 1
    assert stats["transfer"]["reused_chunks"] == 2
    assert stats["transfer"]["uploaded_bytes"] > 0
    assert len(stats["transfer"]["by_video"]) == 1
    v_stat = stats["transfer"]["by_video"][0]
    assert v_stat["video_name"] == "three_chunks.mp4"
    assert v_stat["reused_chunks"] == 2
    assert v_stat["duplicate_uploads"] == 1
    assert stats["usage"]["api_calls"] == 3  # 2 successful chunks from Run 1 + 1 from Run 2


@pytest.mark.slow
def test_retry_reuses_valid_upload_uri_on_malformed_response_and_bills_both(tmp_path: Path, monkeypatch) -> None:
    """Acceptance #2: upload succeeds, first response is malformed JSON, retry succeeds -> 1 upload, both usages logged."""
    vod = _generate_test_video(tmp_path / "malformed.mp4", duration_sec=10.0)
    cfg = AppConfig(base_dir=tmp_path)
    cfg.proxy.chunk_duration_sec = 60.0
    cfg.gemini.max_retries = 2
    monkeypatch.setattr("apex_clipper.gemini_client.time.sleep", lambda _: None)

    db = HighlightDatabase(tmp_path / "retry.db")
    fake_files = _FakeFilesAPI()
    calls: list[dict] = []

    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return SimpleNamespace(id="bad_1", status="completed", output_text="{broken json", usage=_usage(11_111, 111, 0))
        return SimpleNamespace(
            id="ok_2",
            status="completed",
            output_text=CoarseScanResult(is_gameplay=False, candidates=[]).model_dump_json(),
            usage=_usage(22_222, 222, 0),
        )

    client = SimpleNamespace(files=fake_files, interactions=SimpleNamespace(create=create))
    scanner = ApexMatchScanner(cfg, db, analyzer=GeminiVideoAnalyzer(cfg, client=client))

    summary = scanner.scan_video(vod, stage="coarse")
    assert not summary.skipped
    # Single upload reused across both inference attempts!
    assert len(fake_files.uploaded) == 1
    assert len(fake_files.deleted) == 1
    assert len(calls) == 2
    assert calls[0]["input"][0]["uri"] == calls[1]["input"][0]["uri"]
    assert summary.upload_count == 1
    assert summary.duplicate_uploads == 0
    assert summary.uploaded_bytes > 0

    # Both known usages recorded: first as invalid_response, second as parsed
    with sqlite3.connect(db.db_path) as conn:
        rows = conn.execute(
            "SELECT input_tokens, output_tokens, response_status FROM scan_usage ORDER BY id"
        ).fetchall()
    assert rows == [
        (11_111, 111, "invalid_response"),
        (22_222, 222, "parsed"),
    ]
    assert summary.input_tokens == 33_333
    assert summary.output_tokens == 333


@pytest.mark.slow
def test_retry_reuploads_only_when_remote_file_expired(tmp_path: Path, monkeypatch) -> None:
    """When inference fails because remote file URI expired (404), analyzer re-uploads and logs duplicate upload."""
    vod = _generate_test_video(tmp_path / "expired.mp4", duration_sec=8.0)
    cfg = AppConfig(base_dir=tmp_path)
    cfg.gemini.max_retries = 2
    monkeypatch.setattr("apex_clipper.gemini_client.time.sleep", lambda _: None)

    db = HighlightDatabase(tmp_path / "expired.db")
    fake_files = _FakeFilesAPI()
    calls: list[dict] = []

    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("404 NOT_FOUND: File files/fake_0 has expired or does not exist")
        return SimpleNamespace(
            id="ok_after_reupload",
            status="completed",
            output_text=CoarseScanResult(is_gameplay=False, candidates=[]).model_dump_json(),
            usage=_usage(15_000, 300, 0),
        )

    client = SimpleNamespace(files=fake_files, interactions=SimpleNamespace(create=create))
    scanner = ApexMatchScanner(cfg, db, analyzer=GeminiVideoAnalyzer(cfg, client=client))

    summary = scanner.scan_video(vod, stage="coarse")
    assert len(fake_files.uploaded) == 2
    assert calls[0]["input"][0]["uri"] != calls[1]["input"][0]["uri"]
    assert summary.upload_count == 2
    assert summary.duplicate_uploads == 1
    with sqlite3.connect(db.db_path) as conn:
        reasons = conn.execute("SELECT is_duplicate, reason FROM scan_uploads ORDER BY id").fetchall()
    assert reasons == [(0, "initial"), (1, "remote_expired_reupload")]


@pytest.mark.slow
def test_coarse_chunk_cache_validates_proxy_model_prompt_and_schema(tmp_path: Path, monkeypatch) -> None:
    """Changing proxy fps, model, prompt, or schema version must invalidate chunk reuse."""
    vod = _generate_test_video(tmp_path / "sig_check.mp4", duration_sec=8.0)
    cfg = AppConfig(base_dir=tmp_path)
    cfg.proxy.chunk_duration_sec = 60.0
    cfg.proxy.coarse_fps = 1.5
    db = HighlightDatabase(tmp_path / "sig.db")
    fake_files = _FakeFilesAPI()
    calls: list[dict] = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            id=f"c{len(calls)}",
            status="completed",
            output_text=CoarseScanResult(is_gameplay=False, candidates=[]).model_dump_json(),
            usage=_usage(5_000),
        )

    client = SimpleNamespace(files=fake_files, interactions=SimpleNamespace(create=create))
    scanner = ApexMatchScanner(cfg, db, analyzer=GeminiVideoAnalyzer(cfg, client=client))

    # 1. Initial coarse scan
    s1 = scanner.scan_video(vod, stage="coarse")
    assert s1.reused_chunks == 0 and len(calls) == 1

    # 2. Identical settings -> reused!
    s2 = scanner.scan_video(vod, stage="coarse")
    assert s2.reused_chunks == 1 and len(calls) == 1

    # 3. Change proxy param (coarse_fps) -> miss!
    cfg.proxy.coarse_fps = 2.0
    s3 = scanner.scan_video(vod, stage="coarse")
    assert s3.reused_chunks == 0 and len(calls) == 2

    # 4. Change model -> miss!
    cfg.gemini.coarse_model = "gemini-3.8-flash"
    s4 = scanner.scan_video(vod, stage="coarse")
    assert s4.reused_chunks == 0 and len(calls) == 3

    # 5. Change prompt -> miss!
    monkeypatch.setattr("apex_clipper.scanner.COARSE_SYSTEM_PROMPT", "modified prompt v99")
    s5 = scanner.scan_video(vod, stage="coarse")
    assert s5.reused_chunks == 0 and len(calls) == 4

    # 6. Tamper stored schema_version -> miss!
    with sqlite3.connect(db.db_path) as conn:
        conn.execute("UPDATE coarse_chunks SET schema_version = 'stale_schema'")
    s6 = scanner.scan_video(vod, stage="coarse")
    assert s6.reused_chunks == 0 and len(calls) == 5


@pytest.mark.slow
def test_event_discovery_vs_hud_attribution_persisted_and_surfaced_in_review(tmp_path: Path) -> None:
    """TODO #2.1 & Step 0: raw output preserved untouched; HUD conflict retains event in uncertain queue with frame pointers."""
    vod = _generate_test_video(tmp_path / "conflict.mp4", duration_sec=20.0)
    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(tmp_path / "conflict.db")

    # Visual says hit ("yes"), but both HUD counters stayed flat -> classic visual vs HUD conflict
    fine_json = tmp_path / "fine_conflict.json"
    fine_json.write_text(
        json.dumps(
            {
                "videos": [
                    {
                        "source_video": str(vod),
                        "intervals": [
                            {
                                "start_sec": 2.0,
                                "end_sec": 18.0,
                                "hud_check": {
                                    "player_name": "HeroOne",
                                    "kills_before": 4,
                                    "kills_after": 4,
                                    "damage_before": 900,
                                    "damage_after": 900,
                                    "player_dealt_damage": "yes",
                                    "note": "准星闪红但右上角数字未变化",
                                },
                                "events": [
                                    {
                                        "time": "00:08.5",
                                        "event_type": "knock",
                                        "attribution": "player",
                                        "weapon": "平行步枪",
                                        "note": "近点拉枪击倒",
                                    }
                                ],
                                "highlights": [
                                    {
                                        "is_valid_highlight": True,
                                        "clip_start": "00:05.0",
                                        "clip_end": "00:12.0",
                                        "peak_moment": "00:08.5",
                                        "score": 8.1,
                                        "category": "常规击杀",
                                        "knock_count": 1,
                                        "legend": "探路者",
                                        "weapons": ["平行步枪"],
                                        "hook_caption": "平行近点击倒",
                                        "reason": "近距离压枪击倒对手",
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

    import_fine_results(fine_json, cfg, db)

    # Verify review_windows persisted both untouched raw_result and rule metadata
    with sqlite3.connect(db.db_path) as conn:
        conn.row_factory = sqlite3.Row
        rw = conn.execute("SELECT * FROM review_windows").fetchone()
        assert rw["raw_result"] is not None
        assert rw["rule_result"] is not None
        assert rw["rule_version"] == HUD_RULE_VERSION
        assert rw["prompt_version"].startswith("fine_prompt_v2:")
        assert rw["schema_version"].startswith("fine_schema_v2:")
        raw_model = FineScanResult.model_validate_json(rw["raw_result"])
        assert raw_model.events[0].attribution == "player"

        we = conn.execute("SELECT * FROM window_events").fetchone()
        assert we["event_time_sec"] == pytest.approx(10.5)
        assert we["raw_attribution"] == "player"
        assert we["attribution"] == "uncertain"
        assert we["conflict"] == 1
        assert we["rule_action"] == "downgraded_to_uncertain"
        assert we["before_frame_sec"] == pytest.approx(7.0)
        assert we["after_frame_sec"] == pytest.approx(12.5)
        assert "冲突" in we["rule_reason"]
        assert json.loads(we["evidence_json"])["damage_before"] == 900

    # Verify ReviewLibrary surfaces the conflicted event in the uncertain review queue
    catalog = ReviewLibrary(db).catalog()
    kill_assets = [a for a in catalog["assets"] if a["kind"] == "kill"]
    assert len(kill_assets) == 1
    k = kill_assets[0]
    assert k["uncertain"] is True
    assert k["conflict"] is True
    assert k["raw_attribution"] == "player"
    assert k["before_frame_sec"] == pytest.approx(7.0)
    assert k["after_frame_sec"] == pytest.approx(12.5)
    assert "冲突" in k["rule_reason"]
    library = ReviewLibrary(db)
    scenes = library.query_assets(kind="scene", status_filter="uncertain")["items"]
    assert len(scenes) == 1 and scenes[0]["conflict"]
    assert db.query_highlights() == []
    assert library.query_assets(status_filter="rec")["filtered"] == 0
    assert library.change_detail("list", {"name": "before", "top": True})["list"]["items"] == []
    confirmed = library.change_detail("edit", {"key": scenes[0]["key"], "confirm": True})["asset"]
    assert confirmed["recommended"] and not confirmed["uncertain"]
    assert library.query_assets(status_filter="rec")["filtered"] == 1
    assert len(library.change_detail("list", {"name": "after", "top": True})["list"]["items"]) == 1
    # Large raw/rule blobs are kept out of lightweight /api/state windows payload
    assert "raw_result" not in catalog["windows"][0]
    assert "rule_result" not in catalog["windows"][0]


@pytest.mark.slow
def test_legacy_review_windows_migration_and_cli_stats_transfer_output(tmp_path: Path) -> None:
    """Upgrading an existing review_windows DB adds new columns cleanly and CLI stats shows transfer separately."""
    db_path = tmp_path / "legacy_review.db"
    vod = _generate_test_video(tmp_path / "old_match.mp4", duration_sec=6.0)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE source_videos (
                id INTEGER PRIMARY KEY AUTOINCREMENT, file_path TEXT UNIQUE,
                file_name TEXT NOT NULL, file_hash TEXT NOT NULL, duration_sec REAL NOT NULL,
                width INTEGER NOT NULL, height INTEGER NOT NULL, fps REAL NOT NULL,
                scanned_at TEXT NOT NULL, highlight_count INTEGER NOT NULL DEFAULT 0,
                scan_complete INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE review_windows(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id INTEGER NOT NULL REFERENCES source_videos(id),
                start REAL NOT NULL, end REAL NOT NULL, hint TEXT NOT NULL,
                manual INTEGER NOT NULL DEFAULT 0, result TEXT, pending INTEGER NOT NULL DEFAULT 0,
                UNIQUE(video_id,start,end)
            );
            """
        )
        conn.execute(
            "INSERT INTO source_videos(id,file_path,file_name,file_hash,duration_sec,width,height,fps,scanned_at) "
            "VALUES (1, ?, 'old_match.mp4', 'oldhash1', 6.0, 640, 360, 30.0, '2026-01-01')",
            (str(vod),),
        )
        conn.execute(
            "INSERT INTO review_windows(id,video_id,start,end,hint,result,pending) VALUES (1,1,0.0,6.0,'legacy',?,0)",
            (_sample_fine(),),
        )

    db = HighlightDatabase(db_path)
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        cols = {r[1] for r in conn.execute("PRAGMA table_info(review_windows)").fetchall()}
        assert {"raw_result", "rule_result", "model", "prompt_version", "schema_version", "rule_version", "analyzed_at"}.issubset(cols)

    # Legacy window without window_events still falls back smoothly in ReviewLibrary
    cat = ReviewLibrary(db).catalog()
    assert len([a for a in cat["assets"] if a["kind"] == "kill"]) == 1

    # Record upload + verify CLI stats renders transfer section separately from cost
    db.record_upload(
        video_id=1,
        video_name="old_match.mp4",
        file_hash="oldhash1",
        stage="stage1_coarse",
        proxy_key="chunk_000.mp4",
        proxy_path="chunk_000.mp4",
        bytes_uploaded=3 * 1024 * 1024,
    )
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(f"library:\n  db_path: {db_path.name}\n", encoding="utf-8")
    res = CliRunner().invoke(app, ["stats", "--config", str(cfg_path)])
    assert res.exit_code == 0, res.output
    assert "累计上传流量" in res.output
    assert "3.00 MB" in res.output
    assert "按录像代理上传流量与块复用统计" in res.output
