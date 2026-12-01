"""Regression tests for T1–T7 fixes (migration isolation, replay clamping, highlights/wrong_timing/manual_review, agentic usage, upload cleanup, 0-candidate highlight preservation)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import _FakeFilesAPI, _generate_test_video

from apex_clipper.attribution import evaluate_fine_result
from apex_clipper.bad_cases import (
    _case_replay_window,
    check_events_against_expected,
    diagnose_case_stage,
    export_bad_cases,
    replay_bad_cases_rules,
)
from apex_clipper.config import AppConfig
from apex_clipper.database import HighlightDatabase
from apex_clipper.ffmpeg_utils import compute_fast_file_hash, probe_video
from apex_clipper.gemini_client import GeminiVideoAnalyzer
from apex_clipper.review import ReviewLibrary
from apex_clipper.scanner import ApexMatchScanner
from apex_clipper.schemas import (
    CoarseScanResult,
    FineHighlight,
    FineScanResult,
    HighlightRecord,
    HudCheck,
    ObservedKill,
)


def _usage(inp: int, out: int = 100, thought: int = 50) -> SimpleNamespace:
    return SimpleNamespace(
        total_input_tokens=inp,
        total_cached_tokens=0,
        total_tool_use_tokens=0,
        total_output_tokens=out,
        total_thought_tokens=thought,
        total_tokens=inp + out + thought,
    )


@pytest.mark.slow
def test_t1_migration_isolates_corrupted_video_and_records_failure_warning(tmp_path: Path) -> None:
    """T1: one corrupted video must NOT block opening HighlightDatabase; healthy videos migrate cleanly."""
    db_path = tmp_path / "corrupt_migration.db"
    vod_ok = _generate_test_video(tmp_path / "ok.mp4", duration_sec=10.0)
    vod_bad = _generate_test_video(tmp_path / "bad.mp4", duration_sec=10.0)

    good_fine = FineScanResult(
        hud_check=HudCheck(kills_before=0, kills_after=1, damage_before=0, damage_after=150, player_dealt_damage="yes"),
        events=[ObservedKill(time="00:05.0", event_type="knock", attribution="player", weapon="R-99")],
        highlights=[],
    ).model_dump_json()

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
            "VALUES (1, ?, 'ok.mp4', 'hash_ok', 10.0, 640, 360, 30.0, '2026-01-01')",
            (str(vod_ok),),
        )
        conn.execute(
            "INSERT INTO source_videos(id,file_path,file_name,file_hash,duration_sec,width,height,fps,scanned_at) "
            "VALUES (2, ?, 'bad.mp4', 'hash_bad', 10.0, 640, 360, 30.0, '2026-01-01')",
            (str(vod_bad),),
        )
        conn.execute(
            "INSERT INTO review_windows(id,video_id,start,end,hint,result,pending) VALUES (1,1,0.0,10.0,'ok',?,0)",
            (good_fine,),
        )
        conn.execute(
            "INSERT INTO review_windows(id,video_id,start,end,hint,result,pending) VALUES (2,2,0.0,10.0,'bad','{broken_json',0)"
        )

    with pytest.warns(RuntimeWarning, match="review_assets 迁移跳过 1 个异常录像"):
        db = HighlightDatabase(db_path)

    assert len(db.migration_failures) == 1
    assert db.migration_failures[0]["video_id"] == 2

    # Healthy video #1 migrated into review_assets cleanly
    assets = ReviewLibrary(db).query_assets(video_id=1)["items"]
    assert len(assets) == 1
    assert assets[0]["kind"] == "kill"

    with sqlite3.connect(db_path) as conn:
        meta = dict(conn.execute("SELECT key, value FROM schema_meta").fetchall())
    assert meta["review_assets_v2"] == "partial"
    failed_list = json.loads(meta["review_assets_v2_failed_videos"])
    assert len(failed_list) == 1 and failed_list[0]["video_id"] == 2


@pytest.mark.slow
def test_t2_export_writes_video_duration_and_rules_replay_clamps_window(tmp_path: Path) -> None:
    """T2: export_bad_cases persists video_duration_sec and _case_replay_window / rules replay clamps to it."""
    db = HighlightDatabase(tmp_path / "clamp.db")
    vod = _generate_test_video(tmp_path / "short_20s.mp4", duration_sec=20.0)
    meta = probe_video(vod)
    vid = db.upsert_video(
        file_path=vod,
        file_hash=compute_fast_file_hash(vod),
        duration_sec=meta.duration_sec,
        width=meta.width,
        height=meta.height,
        fps=meta.fps,
    )
    lib = ReviewLibrary(db)
    # Tail-of-video annotation without an existing coarse window
    lib.annotate(
        {
            "video_id": vid,
            "source_time": 18.5,
            "start": 16.0,
            "peak": 18.5,
            "end": 19.8,
            "case_type": "missed_player_kill",
            "is_missed": True,
            "expected_attribution": "player",
            "expected_event_type": "knock",
        }
    )

    bundle = export_bad_cases(db, tmp_path / "cases.json")
    case = bundle["cases"][0]
    assert case["video_duration_sec"] == pytest.approx(20.0, abs=0.2)

    ws, we = _case_replay_window(case)
    assert we <= case["video_duration_sec"]
    assert ws < we

    # Also verify replay_bad_cases_rules passes clamped window_end to rule_fn
    seen_bounds: list[tuple[float, float]] = []
    case["raw_model_output"] = FineScanResult(
        events=[ObservedKill(time="00:05.0", event_type="knock", attribution="player", weapon="R-99")],
        highlights=[],
    ).model_dump()

    def spy_rule(raw_model, *, window_start: float = 0.0, window_end=None):
        seen_bounds.append((window_start, window_end))
        return evaluate_fine_result(raw_model, window_start=window_start, window_end=window_end)

    replay_bad_cases_rules(bundle, rule_fn=spy_rule)
    assert len(seen_bounds) == 1
    assert seen_bounds[0][1] <= case["video_duration_sec"]


def test_t3_highlights_prevent_false_pass_wrong_timing_and_manual_review() -> None:
    """T3:
    1) false_positive with events=[] but valid FineHighlight(is_valid_highlight=True) must FAIL (not false-pass).
    2) wrong_timing must fail when highlight bounds/peak drift beyond tolerance and pass when aligned.
    3) Unconstrained cases (e.g. case_type='other' with empty attribution) classify as manual_review, not still_passing.
    """
    # 1) False-positive scene with 0 events but an active valid highlight (e.g. hallucinated teammate champion)
    bogus_raw = FineScanResult(
        hud_check=HudCheck(kills_before=1, kills_after=1, damage_before=200, damage_after=200, player_dealt_damage="no"),
        events=[],
        highlights=[
            FineHighlight(
                is_valid_highlight=True,
                clip_start="00:02.0",
                clip_end="00:10.0",
                peak_moment="00:06.0",
                score=8.3,
                category="吃鸡决赛圈",
                knock_count=1,
                hook_caption="队友吃鸡误报",
                reason="误把队友收割当高光",
            )
        ],
    ).model_dump()

    fp_case = {
        "case_id": 1,
        "video_name": "match.mp4",
        "window_range": {"start_sec": 10.0, "end_sec": 25.0},
        "source_range": {"start_sec": 12.0, "peak_sec": 16.0, "end_sec": 20.0},
        "human_expected": {
            "case_type": "false_positive",
            "attribution": "none",
            "event_type": "none",
            "weapon": "",
        },
        "raw_model_output": bogus_raw,
        # Old rule output did NOT block the highlight yet
        "rule_output": {"events": [], "resolved_result": bogus_raw},
    }
    diag_fp = diagnose_case_stage(fp_case)
    assert diag_fp["raw_passed"] is False
    assert diag_fp["rule_passed"] is False
    assert diag_fp["stage"] == "model_recognition"

    # Replaying with current HUD rules blocks the 0-damage highlight -> status MUST be "fixed"!
    rep_fp = replay_bad_cases_rules({"cases": [fp_case]})
    assert rep_fp["summary"]["fixed"] == 1
    assert rep_fp["results"][0]["new_passed"] is True

    # 2) wrong_timing: drifted highlight must fail, aligned highlight must pass
    timing_expected = {
        "case_type": "wrong_timing",
        "attribution": "",
        "event_type": "",
        "weapon": "",
    }
    drifted = check_events_against_expected(
        [],
        timing_expected,
        peak_sec=20.0,
        highlights=[{"start_sec": 10.0, "end_sec": 30.0, "peak_moment_sec": 26.0, "is_valid_highlight": True}],
        source_range={"start_sec": 17.0, "peak_sec": 20.0, "end_sec": 23.0},
    )
    assert drifted["passed"] is False

    aligned = check_events_against_expected(
        [],
        timing_expected,
        peak_sec=20.0,
        highlights=[{"start_sec": 17.5, "end_sec": 22.5, "peak_moment_sec": 20.4, "is_valid_highlight": True}],
        source_range={"start_sec": 17.0, "peak_sec": 20.0, "end_sec": 23.0},
    )
    assert aligned["passed"] is True

    # 3) Unconstrained "other" case must land in manual_review, NEVER still_passing
    manual_case = {
        "case_id": 2,
        "video_name": "match.mp4",
        "window_range": {"start_sec": 0.0, "end_sec": 15.0},
        "source_range": {"start_sec": 3.0, "peak_sec": 6.0, "end_sec": 9.0},
        "human_expected": {
            "case_type": "other",
            "attribution": "",
            "event_type": "",
            "weapon": "",
            "note": "剪辑节奏一般，人工再看",
        },
        "raw_model_output": FineScanResult(events=[], highlights=[]).model_dump(),
        "rule_output": {"events": [], "resolved_result": FineScanResult(events=[], highlights=[]).model_dump()},
    }
    diag_m = diagnose_case_stage(manual_case)
    assert diag_m["stage"] == "manual_review"
    assert diag_m["raw_passed"] is None

    rep_m = replay_bad_cases_rules({"cases": [manual_case]})
    assert rep_m["summary"]["manual_review"] == 1
    assert rep_m["summary"]["still_passing"] == 0
    assert len(rep_m["manual_review_cases"]) == 1


@pytest.mark.slow
def test_t4_agentic_background_failure_still_records_invalid_usage(tmp_path: Path, monkeypatch) -> None:
    """T4: failed background/agentic interaction must still invoke on_invalid_usage with its billed TokenUsage."""
    vod = _generate_test_video(tmp_path / "agentic_fail.mp4", duration_sec=6.0)
    cfg = AppConfig(base_dir=tmp_path)
    cfg.gemini.max_retries = 1
    monkeypatch.setattr("apex_clipper.gemini_client.time.sleep", lambda _: None)

    fake_files = _FakeFilesAPI()

    def create(**kwargs):
        return SimpleNamespace(id="bg_1", status="in_progress", usage=None)

    def get(interaction_id):
        return SimpleNamespace(id=interaction_id, status="failed", error="internal_error", usage=_usage(12_345, 222, 100))

    client = SimpleNamespace(files=fake_files, interactions=SimpleNamespace(create=create, get=get))
    analyzer = GeminiVideoAnalyzer(cfg, client=client)

    recorded_invalid: list[int] = []
    with pytest.raises(RuntimeError, match="后台分析未完成"):
        analyzer.analyze_video_with_usage(
            video_path=vod,
            system_prompt="sys",
            user_prompt="usr",
            response_model=CoarseScanResult,
            model=cfg.gemini.coarse_model,
            processing_mode="agentic",
            on_invalid_usage=lambda u: recorded_invalid.append(u.input_tokens),
        )
    assert recorded_invalid == [12_345]


@pytest.mark.slow
def test_t6_upload_wait_failure_deletes_remote_file(tmp_path: Path, monkeypatch) -> None:
    """T6: if _upload_and_wait fails during processing/polling (FAILED or error), the remote file must be deleted."""
    vod = _generate_test_video(tmp_path / "upload_fail.mp4", duration_sec=6.0)
    cfg = AppConfig(base_dir=tmp_path)
    cfg.gemini.max_retries = 1
    cfg.gemini.delete_uploaded_files = True
    monkeypatch.setattr("apex_clipper.gemini_client.time.sleep", lambda _: None)

    deleted: list[str] = []

    class _FailingFilesAPI:
        def upload(self, file: str):
            return SimpleNamespace(name="files/stuck_1", uri="https://files/stuck_1", state="PROCESSING", mime_type="video/mp4")

        def get(self, name: str):
            return SimpleNamespace(name=name, uri="https://files/stuck_1", state="FAILED", mime_type="video/mp4")

        def delete(self, name: str):
            deleted.append(name)

    client = SimpleNamespace(files=_FailingFilesAPI(), interactions=SimpleNamespace(create=lambda **kw: None))
    analyzer = GeminiVideoAnalyzer(cfg, client=client)

    with pytest.raises(RuntimeError, match="文件处理失败"):
        analyzer.analyze_video_with_usage(
            video_path=vod,
            system_prompt="sys",
            user_prompt="usr",
            response_model=CoarseScanResult,
            model=cfg.gemini.coarse_model,
        )
    assert deleted == ["files/stuck_1"]


@pytest.mark.slow
def test_t7_zero_candidates_without_force_preserves_existing_highlights(tmp_path: Path, monkeypatch) -> None:
    """T7: running --stage fine with 0 windows and force=False must NOT wipe previously saved highlights."""
    vod = _generate_test_video(tmp_path / "keep_hl.mp4", duration_sec=10.0)
    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(tmp_path / "keep.db")
    meta = probe_video(vod)
    vh = compute_fast_file_hash(vod)
    vid = db.upsert_video(
        file_path=vod,
        file_hash=vh,
        duration_sec=meta.duration_sec,
        width=meta.width,
        height=meta.height,
        fps=meta.fps,
    )
    db.add_highlights(
        vid,
        [
            HighlightRecord(
                source_video=str(vod),
                video_name=vod.name,
                start_sec=1.0,
                end_sec=7.0,
                peak_moment_sec=4.0,
                duration_sec=6.0,
                score=8.5,
                category="一梭子锁死",
                knock_count=1,
                hook_caption="已有高光不可清空",
            )
        ],
    )
    assert len(db.query_highlights()) == 1

    # Simulate a non-force coarse run that found 0 candidate windows, followed by full scan completion
    monkeypatch.setattr("apex_clipper.gemini_client.time.sleep", lambda _: None)
    client = SimpleNamespace(
        files=_FakeFilesAPI(),
        interactions=SimpleNamespace(
            create=lambda **kw: SimpleNamespace(
                id="c0",
                status="completed",
                output_text=CoarseScanResult(is_gameplay=True, candidates=[]).model_dump_json(),
                usage=_usage(1_000),
            )
        ),
    )
    logs: list[str] = []
    scanner = ApexMatchScanner(cfg, db, analyzer=GeminiVideoAnalyzer(cfg, client=client), progress_cb=logs.append)
    scanner.scan_video(vod, stage="coarse", force=False)

    # Even if a fine pass runs with 0 windows and force=False, existing highlights remain intact
    with db._connect() as conn:
        # Verify replace=bool(windows) or force does NOT wipe existing highlights when scan_complete=1
        assert conn.execute("SELECT COUNT(*) FROM highlights WHERE video_id=?", (vid,)).fetchone()[0] == 1
    # A previous interrupted scan can leave this flag false while saved highlights still exist.
    with db._connect() as conn:
        conn.execute("UPDATE source_videos SET scan_complete=0 WHERE id=?", (vid,))
    scanner.scan_video(vod, stage="fine", force=False)
    assert len(db.query_highlights()) == 1
    assert db.get_scanned_video(vh)
    assert any("未发现候选区间" in line and "保留既有高光" in line for line in logs)
