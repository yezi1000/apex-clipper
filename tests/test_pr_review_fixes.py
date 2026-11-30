"""Regression tests covering all 7 PR #1 review findings (3 P1 + 4 P2)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
from test_scanner_mock import _FakeFilesAPI, _generate_test_video

from apex_clipper.bad_cases import (
    check_events_against_expected,
    export_bad_cases,
    normalize_weapon_name,
    prepare_replay_manifest,
    replay_bad_cases_windows,
)
from apex_clipper.bridge import import_fine_results
from apex_clipper.config import AppConfig
from apex_clipper.database import HighlightDatabase
from apex_clipper.ffmpeg_utils import compute_fast_file_hash, probe_video
from apex_clipper.gemini_client import GeminiVideoAnalyzer
from apex_clipper.hybrid_coarse import benchmark_local_hybrid_against_db
from apex_clipper.materials import record_coarse_batch, save_analysis, store_windows
from apex_clipper.review import ReviewLibrary
from apex_clipper.scanner import MergedInterval
from apex_clipper.schemas import FineScanResult, HudCheck, ObservedKill


def _make_hybrid_signal_video(path: Path) -> Path:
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


def test_p1_replay_does_not_leak_human_note_to_model(tmp_path: Path, monkeypatch) -> None:
    """Review #1 [P1]: replay prompts must use original coarse hint (or empty), NEVER human_expected.note."""
    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(tmp_path / "leak.db")
    vod = _generate_test_video(tmp_path / "match.mp4", duration_sec=14.0)
    meta = probe_video(vod)
    vid = db.upsert_video(
        file_path=vod,
        file_hash=compute_fast_file_hash(vod),
        duration_sec=meta.duration_sec,
        width=meta.width,
        height=meta.height,
        fps=meta.fps,
    )
    store_windows(db, vid, [MergedInterval(start_sec=0.0, end_sec=10.0, briefs=["桥头高架交火"])])
    raw = FineScanResult(
        hud_check=HudCheck(kills_before=0, kills_after=1, damage_before=0, damage_after=150, player_dealt_damage="yes"),
        events=[ObservedKill(time="00:05.0", event_type="knock", attribution="player", weapon="R-99")],
        highlights=[],
    )
    save_analysis(db, vid, 0.0, 10.0, raw, hint="桥头高架交火")

    lib = ReviewLibrary(db)
    asset = lib.query_assets(video_id=vid)["items"][0]
    secret_note = "12秒其实是队友用CAR击倒，绝不能泄露给模型"
    lib.annotate(
        {
            "video_id": vid,
            "asset_key": asset["key"],
            "source_time": 5.0,
            "start": 2.0,
            "peak": 5.0,
            "end": 7.0,
            "case_type": "teammate_kill",
            "expected_attribution": "teammate",
            "expected_event_type": "knock",
            "note": secret_note,
        }
    )
    # Also add a missed kill outside any window with a human note -> hint must be empty
    lib.annotate(
        {
            "video_id": vid,
            "source_time": 12.5,
            "start": 10.5,
            "peak": 12.5,
            "end": 13.5,
            "case_type": "missed_player_kill",
            "is_missed": True,
            "expected_attribution": "player",
            "expected_event_type": "knock",
            "note": "漏检备注也不能泄露",
        }
    )

    cases_path = tmp_path / "cases.json"
    bundle = export_bad_cases(db, cases_path)
    by_type = {c["human_expected"]["case_type"]: c for c in bundle["cases"]}
    assert by_type["teammate_kill"]["coarse_hint"] == "桥头高架交火"
    assert by_type["missed_player_kill"]["coarse_hint"] == ""

    # 1) Zero-API bridge manifest must NOT contain human notes
    manifest = prepare_replay_manifest(cases_path, cfg, tmp_path / "manifest.json", db=db)
    manifest_text = json.dumps(manifest, ensure_ascii=False)
    assert secret_note not in manifest_text
    assert "漏检备注也不能泄露" not in manifest_text
    assert "桥头高架交火" in manifest_text

    # 2) Online API replay must NOT leak human notes into model input prompts
    prompts_seen: list[str] = []

    def fake_create(**kwargs):
        prompts_seen.append(kwargs["input"][1]["text"])
        return SimpleNamespace(
            id=f"r{len(prompts_seen)}",
            status="completed",
            output_text=FineScanResult(events=[], highlights=[]).model_dump_json(),
            usage=SimpleNamespace(
                total_input_tokens=1_000,
                total_cached_tokens=0,
                total_tool_use_tokens=0,
                total_output_tokens=50,
                total_thought_tokens=0,
                total_tokens=1_050,
            ),
        )

    monkeypatch.setattr("apex_clipper.gemini_client.time.sleep", lambda _: None)
    analyzer = GeminiVideoAnalyzer(
        cfg,
        client=SimpleNamespace(files=_FakeFilesAPI(), interactions=SimpleNamespace(create=fake_create)),
    )
    replay_bad_cases_windows(cases_path, cfg, analyzer=analyzer, db=db)
    assert len(prompts_seen) == 2
    assert all(secret_note not in p and "漏检备注也不能泄露" not in p for p in prompts_seen)
    assert any("桥头高架交火" in p for p in prompts_seen)


def test_p1_export_and_replay_reject_overwritten_source_video_hash(tmp_path: Path, monkeypatch) -> None:
    """Review #2 [P1]: overwritten same-path recording with mismatched hash must NEVER be cut or uploaded."""
    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(tmp_path / "hash.db")
    vod = _generate_test_video(tmp_path / "latest.mp4", duration_sec=10.0)
    meta = probe_video(vod)
    orig_hash = compute_fast_file_hash(vod)
    vid = db.upsert_video(
        file_path=vod,
        file_hash=orig_hash,
        duration_sec=meta.duration_sec,
        width=meta.width,
        height=meta.height,
        fps=meta.fps,
    )
    lib = ReviewLibrary(db)
    lib.annotate(
        {
            "video_id": vid,
            "source_time": 5.0,
            "start": 2.0,
            "peak": 5.0,
            "end": 7.0,
            "case_type": "missed_player_kill",
            "is_missed": True,
            "expected_attribution": "player",
            "expected_event_type": "knock",
        }
    )

    # Overwrite the exact same file path with a different recording (different duration -> different hash)
    _generate_test_video(vod, duration_sec=6.0)
    assert compute_fast_file_hash(vod) != orig_hash

    # 1) export_bad_cases(include_clips=True) must NOT cut the overwritten file
    cases_path = tmp_path / "overwritten_cases.json"
    bundle = export_bad_cases(db, cases_path, include_clips=True, config=cfg)
    c = bundle["cases"][0]
    assert "clip_path" not in c
    assert c.get("source_missing") is True
    assert "指纹不匹配" in (c.get("clip_missing_reason") or "")

    # 2) prepare_replay_manifest must skip the case without cutting
    manifest = prepare_replay_manifest(cases_path, cfg, tmp_path / "m.json", db=db)
    assert manifest["tasks"] == []
    assert len(manifest["skipped_cases"]) == 1
    assert "指纹不匹配" in manifest["skipped_cases"][0]["reason"]

    # 3) replay_bad_cases_windows must NOT upload or infer anything
    fake_files = _FakeFilesAPI()
    analyzer = GeminiVideoAnalyzer(
        cfg,
        client=SimpleNamespace(files=fake_files, interactions=SimpleNamespace(create=lambda **kw: (_ for _ in ()).throw(AssertionError("must not call model")))),
    )
    report = replay_bad_cases_windows(cases_path, cfg, analyzer=analyzer, db=db)
    assert report["rerun_windows"] == 0
    assert fake_files.uploaded == []
    assert report["summary"]["skipped"] == 1
    assert report["results"][0]["missing_source"] is True


def test_p1_kill_asset_preserves_event_type_and_confirm_ui_inherits_it(tmp_path: Path) -> None:
    """Review #3 [P1]: kill assets expose actual event_type (e.g. elimination) and review.html inherits it on confirm."""
    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(tmp_path / "elim.db")
    vod = _generate_test_video(tmp_path / "elim.mp4", duration_sec=10.0)
    fine_path = tmp_path / "fine.json"
    fine_path.write_text(
        json.dumps(
            {
                "videos": [
                    {
                        "source_video": str(vod),
                        "intervals": [
                            {
                                "start_sec": 0.0,
                                "end_sec": 10.0,
                                "hud_check": {
                                    "kills_before": 0,
                                    "kills_after": 1,
                                    "damage_before": 0,
                                    "damage_after": 200,
                                    "player_dealt_damage": "yes",
                                },
                                "events": [
                                    {
                                        "time": "00:05.0",
                                        "event_type": "elimination",
                                        "attribution": "player",
                                        "weapon": "克雷贝尔",
                                        "note": "直接淘汰最后一人",
                                    }
                                ],
                                "highlights": [],
                            }
                        ],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    import_fine_results(fine_path, cfg, db)
    lib = ReviewLibrary(db)
    item = lib.query_assets()["items"][0]
    assert item["kind"] == "kill"
    assert item["event_type"] == "elimination"
    assert item["uncertain"] is False

    # Confirm review.html inherits spec.attr & spec.eventType instead of hardcoding ("confirm_correct", "player", "knock")
    html = (Path(__file__).resolve().parents[1] / "src" / "apex_clipper" / "review.html").read_text(encoding="utf-8")
    assert 'quickSaveAnnotation("confirm_correct", "player", "knock", false)' not in html
    assert "inferCandidateModelSpec" in html
    assert "spec.multi" in html


def test_p2_weapon_matching_rejects_empty_and_supports_aliases() -> None:
    """Review #4 [P2]: empty/unknown weapon must FAIL wrong_weapon cases; canonical aliases must pass."""
    expected = {
        "case_type": "wrong_weapon",
        "attribution": "player",
        "event_type": "knock",
        "weapon": "R-301",
    }
    # Reproduces reported bug: empty string must NOT pass!
    empty_res = check_events_against_expected(
        [{"event_time_sec": 10.0, "event_type": "knock", "attribution": "player", "weapon": ""}],
        expected,
        10.0,
    )
    assert empty_res["passed"] is False

    unknown_res = check_events_against_expected(
        [{"event_time_sec": 10.0, "event_type": "knock", "attribution": "player", "weapon": "未知"}],
        expected,
        10.0,
    )
    assert unknown_res["passed"] is False

    wrong_res = check_events_against_expected(
        [{"event_time_sec": 10.0, "event_type": "knock", "attribution": "player", "weapon": "R-99"}],
        expected,
        10.0,
    )
    assert wrong_res["passed"] is False

    alias_res = check_events_against_expected(
        [{"event_time_sec": 10.0, "event_type": "knock", "attribution": "player", "weapon": "r301 卡宾枪"}],
        expected,
        10.0,
    )
    assert alias_res["passed"] is True
    assert normalize_weapon_name("小帮手") == normalize_weapon_name("辅助手枪")


def test_p2_false_positive_fails_when_uncertain_event_remains() -> None:
    """Review #5 [P2]: false_positive / attribution='none' must FAIL if an uncertain event still exists."""
    fp_expected = {
        "case_type": "false_positive",
        "attribution": "none",
        "event_type": "none",
        "weapon": "",
    }
    # Still emitting an uncertain event pollutes review queue -> MUST fail
    still_uncertain = check_events_against_expected(
        [{"event_time_sec": 20.0, "event_type": "knock", "attribution": "uncertain", "weapon": "CAR"}],
        fp_expected,
        20.0,
    )
    assert still_uncertain["passed"] is False

    # Only when NO event is emitted near peak does false_positive pass
    cleaned = check_events_against_expected([], fp_expected, 20.0)
    assert cleaned["passed"] is True

    # By contrast, teammate_kill ("确有击倒，但属于队友") passes once no longer attributed to player
    teammate_expected = {
        "case_type": "teammate_kill",
        "attribution": "teammate",
        "event_type": "knock",
        "weapon": "",
    }
    assert (
        check_events_against_expected(
            [{"event_time_sec": 20.0, "event_type": "knock", "attribution": "player", "weapon": "CAR"}],
            teammate_expected,
            20.0,
        )["passed"]
        is False
    )
    assert (
        check_events_against_expected(
            [{"event_time_sec": 20.0, "event_type": "knock", "attribution": "uncertain", "weapon": "CAR"}],
            teammate_expected,
            20.0,
        )["passed"]
        is True
    )


def test_p2_hybrid_eval_measures_new_recall_and_scopes_upload_traffic(tmp_path: Path, monkeypatch) -> None:
    """Review #6 & #7 [P2]:
    - Unrelated videos' scan_uploads MUST NOT pollute benchmark cloud upload traffic;
    - Offline eval compares window coverage honestly without recommending a default;
    - End-to-end --run-fine independently analyzes both window sets so hybrid gets credit for newly recovered kills."""
    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(tmp_path / "eval_scope.db")
    vod = _make_hybrid_signal_video(tmp_path / "bench_vod.mp4")
    meta = probe_video(vod)
    bench_hash = compute_fast_file_hash(vod)
    vid = db.upsert_video(
        file_path=vod,
        file_hash=bench_hash,
        duration_sec=meta.duration_sec,
        width=meta.width,
        height=meta.height,
        fps=meta.fps,
    )
    # Cloud baseline genuinely ran and found 0 windows on bench_vod (missed the kill completely)
    record_coarse_batch(
        db,
        run_id="cloud_eval_empty_0",
        video_id=vid,
        file_hash=bench_hash,
        strategy="cloud",
        intervals=[],
    )
    # Meanwhile insert an UNRELATED video with 500 MB in scan_uploads to verify strict scoping!
    other_vid = db.upsert_video(
        file_path=tmp_path / "unrelated_match.mp4",
        file_hash="unrelated_hash_999",
        duration_sec=1200.0,
        width=1920,
        height=1080,
        fps=60.0,
    )
    db.record_upload(
        video_id=other_vid,
        video_name="unrelated_match.mp4",
        file_hash="unrelated_hash_999",
        stage="stage1_coarse",
        proxy_key="chunk_000.mp4",
        proxy_path="chunk_000.mp4",
        bytes_uploaded=500 * 1024 * 1024,
    )

    # Human annotated the missed quiet single kill at t=7.5s on bench_vod
    lib = ReviewLibrary(db)
    lib.annotate(
        {
            "video_id": vid,
            "source_time": 7.5,
            "start": 5.0,
            "peak": 7.5,
            "end": 9.5,
            "case_type": "missed_player_kill",
            "is_missed": True,
            "expected_attribution": "player",
            "expected_event_type": "knock",
        }
    )
    cases_path = tmp_path / "eval_cases.json"
    export_bad_cases(db, cases_path)

    # 1) Offline coverage check: 500 MB from unrelated video MUST be excluded!
    offline = benchmark_local_hybrid_against_db(db, cases_path, run_fine=False)
    assert offline["evaluation_mode"] == "window_coverage_offline"
    assert offline["recommended_default"] == "inconclusive"
    assert offline["cloud"]["upload_source"] == "estimated"
    assert offline["cloud"]["measured_upload_mb"] is None
    assert offline["cloud"]["uploaded_mb"] < 10.0  # definitely NOT 500 MB!
    assert offline["cloud"]["window_coverage_rate"] == 0.0
    assert offline["hybrid"]["window_coverage_rate"] == 1.0
    assert len(offline["delta"]["newly_covered_by_hybrid"]) == 1

    # Legacy untagged upload (scan_run_id="") without a coarse batch must fall back to estimated
    db.record_upload(
        video_id=vid,
        video_name="bench_vod.mp4",
        file_hash=bench_hash,
        stage="stage1_coarse",
        proxy_key="legacy_chunk_000.mp4",
        proxy_path="legacy_chunk_000.mp4",
        bytes_uploaded=7 * 1024 * 1024,
    )
    offline_legacy = benchmark_local_hybrid_against_db(db, cases_path, run_fine=False)
    assert offline_legacy["cloud"]["upload_source"] == "estimated"

    # Register an explicit cloud batch run_id and a 2 MB measured upload for that exact batch
    # -> must show measured 2.0 MB, NOT 502 MB and NOT 9 MB!
    record_coarse_batch(
        db,
        run_id="cloud_eval_run_1",
        video_id=vid,
        file_hash=bench_hash,
        strategy="cloud",
        intervals=[],
    )
    db.record_upload(
        video_id=vid,
        video_name="bench_vod.mp4",
        file_hash=bench_hash,
        stage="stage1_coarse",
        proxy_key="chunk_000.mp4",
        proxy_path="chunk_000.mp4",
        bytes_uploaded=2 * 1024 * 1024,
        scan_run_id="cloud_eval_run_1",
    )
    offline2 = benchmark_local_hybrid_against_db(db, cases_path, run_fine=False)
    assert offline2["cloud"]["upload_source"] == "measured"
    assert offline2["cloud"]["measured_upload_mb"] == pytest.approx(2.0, abs=0.01)

    # 2) Full end-to-end --run-fine: hybrid's newly discovered window gets fine-analyzed and credited!
    def fake_fine_create(**kwargs):
        # Return player knock near relative timestamp matching t=7.5s
        res = FineScanResult(
            hud_check=HudCheck(kills_before=0, kills_after=1, damage_before=0, damage_after=180, player_dealt_damage="yes"),
            events=[ObservedKill(time="00:07.5", event_type="knock", attribution="player", weapon="R-301")],
            highlights=[],
        )
        return SimpleNamespace(
            id="fine_hybrid_1",
            status="completed",
            output_text=res.model_dump_json(),
            usage=SimpleNamespace(
                total_input_tokens=2_000,
                total_cached_tokens=0,
                total_tool_use_tokens=0,
                total_output_tokens=100,
                total_thought_tokens=0,
                total_tokens=2_100,
            ),
        )

    monkeypatch.setattr("apex_clipper.gemini_client.time.sleep", lambda _: None)
    analyzer = GeminiVideoAnalyzer(
        cfg,
        client=SimpleNamespace(files=_FakeFilesAPI(), interactions=SimpleNamespace(create=fake_fine_create)),
    )
    e2e = benchmark_local_hybrid_against_db(db, cases_path, run_fine=True, config=cfg, analyzer=analyzer)
    assert e2e["evaluation_mode"] == "end_to_end_fine"
    assert e2e["cloud"]["single_kill_recall"] == 0.0
    assert e2e["hybrid"]["single_kill_recall"] == 1.0
    assert e2e["delta"]["single_kill_recall_delta"] == 1.0
    assert e2e["cloud"]["upload_source"] == "measured"
    assert e2e["hybrid"]["upload_source"] == "measured"
    assert e2e["cloud"]["measured_upload_mb"] == pytest.approx(2.0, abs=0.01)
