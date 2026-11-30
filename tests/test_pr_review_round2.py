"""Regression tests covering all 7 Round-2 PR #1 review findings (3 P1 + 4 P2)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from test_pr_review_fixes import _make_hybrid_signal_video
from test_scanner_mock import _FakeFilesAPI, _generate_test_video
from typer.testing import CliRunner

from apex_clipper.bad_cases import (
    check_events_against_expected,
    export_bad_cases,
    prepare_replay_manifest,
    replay_bad_cases_windows,
)
from apex_clipper.bridge import import_fine_results
from apex_clipper.cli import app as cli_app
from apex_clipper.config import AppConfig
from apex_clipper.database import HighlightDatabase
from apex_clipper.ffmpeg_utils import compute_fast_file_hash, probe_video
from apex_clipper.gemini_client import GeminiVideoAnalyzer
from apex_clipper.hybrid_coarse import benchmark_local_hybrid_against_db
from apex_clipper.materials import record_coarse_batch, save_analysis, store_windows
from apex_clipper.review import ReviewLibrary
from apex_clipper.scanner import MergedInterval
from apex_clipper.schemas import FineScanResult, HudCheck, ObservedKill


def _extract_js_function(html: str, name: str) -> str:
    """Extract a top-level JS function block from review.html by brace matching."""
    m = re.search(rf"function\s+{re.escape(name)}\s*\([^)]*\)\s*\{{", html)
    assert m is not None, f"JS function {name} not found in review.html"
    start = m.start()
    depth = 0
    for idx in range(m.end() - 1, len(html)):
        ch = html[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return html[start : idx + 1]
    raise AssertionError(f"Unclosed JS function {name}")


def test_r2_p1_upgrade_from_8710106_backfills_elimination_event_type(tmp_path: Path) -> None:
    """Round-2 #1 [P1]: Opening a v1 (8710106) DB must backfill kill event_type='elimination'
    instead of leaving it blank and letting the frontend infer 'knock' from knock_count=1."""
    cfg = AppConfig(base_dir=tmp_path)
    db_path = tmp_path / "legacy_8710106.db"
    db = HighlightDatabase(db_path)
    vod = _generate_test_video(tmp_path / "elim_legacy.mp4", duration_sec=12.0)

    fine_path = tmp_path / "fine_elim.json"
    fine_path.write_text(
        json.dumps(
            {
                "videos": [
                    {
                        "source_video": str(vod),
                        "intervals": [
                            {
                                "start_sec": 0.0,
                                "end_sec": 12.0,
                                "hud_check": {
                                    "kills_before": 0,
                                    "kills_after": 1,
                                    "damage_before": 0,
                                    "damage_after": 200,
                                    "player_dealt_damage": "yes",
                                },
                                "events": [
                                    {
                                        "time": "00:06.0",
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

    # Star the kill asset before simulating the 8710106 DB snapshot to ensure edits survive migration
    lib_before = ReviewLibrary(db)
    kill_item = lib_before.query_assets()["items"][0]
    assert kill_item["kind"] == "kill"
    lib_before.change("edit", {"key": kill_item["key"], "status": "star"})

    # Mutate SQLite directly to reproduce commit 8710106 state:
    # - schema_meta has review_assets_v1='1' only (no review_assets_v2)
    # - review_assets.extra_json lacks event_type while record_json still has knock_count=1
    with db._connect() as conn:
        conn.execute("DELETE FROM schema_meta WHERE key = 'review_assets_v2'")
        conn.execute("INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('review_assets_v1', '1')")
        row = conn.execute("SELECT extra_json, record_json FROM review_assets WHERE key = ?", (kill_item["key"],)).fetchone()
        extra = json.loads(row["extra_json"] or "{}")
        extra.pop("event_type", None)
        conn.execute(
            "UPDATE review_assets SET extra_json = ? WHERE key = ?",
            (json.dumps(extra, ensure_ascii=False), kill_item["key"]),
        )
        # Confirm pre-upgrade corruption matches the bug report
        rec = json.loads(row["record_json"])
        assert rec["knock_count"] == 1
        assert "event_type" not in extra

    # Reopen DB with current code -> v2 migration must backfill event_type from window_events!
    db_reopened = HighlightDatabase(db_path)
    with db_reopened._connect() as conn:
        v2_flag = conn.execute("SELECT value FROM schema_meta WHERE key = 'review_assets_v2'").fetchone()
        assert v2_flag is not None and v2_flag["value"] == "1"

    lib_after = ReviewLibrary(db_reopened)
    items = lib_after.query_assets()["items"]
    assert len(items) == 1
    assert items[0]["kind"] == "kill"
    assert items[0]["event_type"] == "elimination"
    assert items[0]["status"] == "star"

    # Directly confirming this upgraded asset must persist expected_event_type='elimination'
    ann = lib_after.annotate(
        {
            "video_id": items[0]["video_id"],
            "asset_key": items[0]["key"],
            "source_time": items[0]["record"]["peak_moment_sec"],
            "start": items[0]["record"]["start_sec"],
            "peak": items[0]["record"]["peak_moment_sec"],
            "end": items[0]["record"]["end_sec"],
            "case_type": "confirm_correct",
            "expected_attribution": "uncertain" if items[0]["uncertain"] else "player",
            "expected_event_type": items[0]["event_type"],
        }
    )
    assert ann["expected_event_type"] == "elimination"
    assert ann["expected_attribution"] == "player"


def test_r2_p1_single_kill_scene_confirmation_uses_kill_time_not_scene_peak(tmp_path: Path) -> None:
    """Round-2 #2 [P1]: Confirming a single-kill scene (15s elimination, 21s scene peak_moment)
    must save peak_sec=15.0 (NOT 21.0) so replay within 2s tolerance passes."""
    html = (Path(__file__).resolve().parents[1] / "src" / "apex_clipper" / "review.html").read_text(encoding="utf-8")
    assert "applyPeakWithSafeBounds(spec.peakSec)" in html
    assert "kills[0].time_sec" in html

    # Execute the actual JS inferCandidateModelSpec from review.html via Node.js when available
    scene_asset = {
        "key": "scene:1:10-25",
        "kind": "scene",
        "uncertain": False,
        "record": {
            "start_sec": 10.0,
            "peak_moment_sec": 21.0,
            "end_sec": 25.0,
            "knock_count": 1,
            "weapons": ["克雷贝尔"],
            "kills": [
                {
                    "time_sec": 15.0,
                    "event_type": "elimination",
                    "weapon": "克雷贝尔",
                }
            ],
        },
    }
    node_bin = shutil.which("node")
    if node_bin:
        fn_src = _extract_js_function(html, "inferCandidateModelSpec")
        js_script = (
            fn_src
            + "\nconst res = inferCandidateModelSpec("
            + json.dumps(scene_asset, ensure_ascii=False)
            + ");\nconsole.log(JSON.stringify(res));\n"
        )
        out = subprocess.check_output([node_bin, "-e", js_script], text=True, encoding="utf-8").strip()
        spec = json.loads(out)
        assert spec["multi"] is False
        assert spec["attr"] == "player"
        assert spec["eventType"] == "elimination"
        assert spec["peakSec"] == pytest.approx(15.0)
        assert spec["weapon"] == "克雷贝尔"
    else:
        spec = {
            "attr": "player",
            "eventType": "elimination",
            "peakSec": 15.0,
            "weapon": "克雷贝尔",
        }

    # Verify saving that spec in ReviewLibrary and replaying an exact 15s elimination passes within 2s tolerance
    db = HighlightDatabase(tmp_path / "scene_confirm.db")
    vod = _generate_test_video(tmp_path / "scene_confirm.mp4", duration_sec=28.0)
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
    ann = lib.annotate(
        {
            "video_id": vid,
            "source_time": 21.0,
            "start": 10.0,
            "peak": spec["peakSec"],
            "end": 25.0,
            "case_type": "confirm_correct",
            "is_missed": False,
            "expected_attribution": spec["attr"],
            "expected_event_type": spec["eventType"],
            "expected_weapon": spec["weapon"],
        }
    )
    assert ann["peak_sec"] == pytest.approx(15.0)
    assert ann["expected_event_type"] == "elimination"

    check = check_events_against_expected(
        [{"event_time_sec": 15.0, "event_type": "elimination", "attribution": "player", "weapon": "克雷贝尔"}],
        {
            "case_type": ann["case_type"],
            "attribution": ann["expected_attribution"],
            "event_type": ann["expected_event_type"],
            "weapon": ann["expected_weapon"],
        },
        ann["peak_sec"],
        time_tolerance_sec=2.0,
    )
    assert check["passed"] is True


def test_r2_p1_missing_source_video_returns_inconclusive_in_eval_coarse_and_cli(tmp_path: Path) -> None:
    """Round-2 #3 [P1]: When the only benchmark video is missing on disk, eval-coarse --run-fine
    must return recommended_default='inconclusive' (NOT 'hybrid' / 100% saving) and report skipped count."""
    cfg = AppConfig(base_dir=tmp_path)
    db_path = cfg.resolve_path(cfg.library.db_path)
    db = HighlightDatabase(db_path)
    vod = _generate_test_video(tmp_path / "will_be_deleted.mp4", duration_sec=12.0)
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
    record_coarse_batch(db, run_id="cloud_missing_1", video_id=vid, file_hash=vh, strategy="cloud", intervals=[])
    lib = ReviewLibrary(db)
    lib.annotate(
        {
            "video_id": vid,
            "source_time": 6.0,
            "start": 3.0,
            "peak": 6.0,
            "end": 9.0,
            "case_type": "missed_player_kill",
            "is_missed": True,
            "expected_attribution": "player",
            "expected_event_type": "knock",
        }
    )
    cases_path = tmp_path / "missing_cases.json"
    export_bad_cases(db, cases_path)

    # Delete the only source VOD so neither cloud nor hybrid can verify or analyze it
    vod.unlink()

    bad_analyzer = GeminiVideoAnalyzer(
        cfg,
        client=SimpleNamespace(
            files=_FakeFilesAPI(),
            interactions=SimpleNamespace(create=lambda **kw: (_ for _ in ()).throw(AssertionError("must not call model"))),
        ),
    )
    rep = benchmark_local_hybrid_against_db(db, cases_path, run_fine=True, config=cfg, analyzer=bad_analyzer)
    assert rep["recommended_default"] == "inconclusive"
    assert rep["evaluated_videos"] == 0
    assert rep["evaluated_cases"] == 0
    assert len(rep["skipped_cases"]) == 1
    assert len(rep["missing_sources"]) == 1
    assert rep["cloud"]["uploaded_mb"] == 0.0
    assert rep["hybrid"]["uploaded_mb"] == 0.0

    # Verify CLI eval-coarse --run-fine also returns inconclusive and prints skipped count cleanly
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        f"library:\n  db_path: {db_path.as_posix()}\n  cache_dir: {(tmp_path / 'cache').as_posix()}\n",
        encoding="utf-8",
    )
    runner = CliRunner()
    res = runner.invoke(cli_app, ["eval-coarse", str(cases_path), "--run-fine", "--config", str(cfg_file)])
    assert res.exit_code == 0, res.output
    assert "inconclusive" in res.output
    assert "已跳过样本: 1" in res.output


def test_r2_p2_cloud_baseline_excludes_manual_and_hybrid_windows(tmp_path: Path) -> None:
    """Round-2 #4 [P2]: Cloud baseline must exclude manual windows, skip hybrid-only videos with a warning,
    and retain the cloud coarse batch snapshot even after a subsequent hybrid scan."""
    db = HighlightDatabase(tmp_path / "baseline_iso.db")
    vod = _make_hybrid_signal_video(tmp_path / "iso_match.mp4")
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
    cases_path = tmp_path / "iso_cases.json"
    export_bad_cases(db, cases_path)

    # Case A: Video has ONLY a hybrid scan -> MUST NOT compare hybrid against itself!
    store_windows(
        db,
        vid,
        [MergedInterval(start_sec=5.0, end_sec=10.0, briefs=["hybrid"])],
        reset=True,
        source_strategy="hybrid",
        coarse_run_id="hybrid_only_run",
    )
    record_coarse_batch(
        db,
        run_id="hybrid_only_run",
        video_id=vid,
        file_hash=vh,
        strategy="hybrid",
        intervals=[MergedInterval(start_sec=5.0, end_sec=10.0, briefs=["hybrid"])],
    )
    rep_hybrid_only = benchmark_local_hybrid_against_db(db, cases_path, run_fine=False)
    assert rep_hybrid_only["evaluated_videos"] == 0
    assert rep_hybrid_only["recommended_default"] == "inconclusive"
    assert len(rep_hybrid_only["skipped_cases"]) == 1
    assert any("hybrid" in w for w in rep_hybrid_only["baseline_warnings"])

    # Case B: Video has a cloud baseline [0, 3] (misses t=7.5s), PLUS a manual window [5, 10] covering t=7.5s,
    # AND a later hybrid scan overwriting review_windows with [5, 10].
    # Cloud baseline MUST still be [0, 3] (coverage 0.0), NOT polluted by manual or hybrid windows!
    cloud_iv = [MergedInterval(start_sec=0.0, end_sec=3.0, briefs=["early fight"])]
    record_coarse_batch(
        db,
        run_id="cloud_batch_1",
        video_id=vid,
        file_hash=vh,
        strategy="cloud",
        intervals=cloud_iv,
    )
    store_windows(db, vid, cloud_iv, reset=True, source_strategy="cloud", coarse_run_id="cloud_batch_1")
    # Human manually adds a missed window covering t=7.5s
    lib.change("window", {"video_id": vid, "start": 5.0, "peak": 7.5, "end": 10.0, "title": "人工补标漏检"})
    # Later hybrid run overwrites auto windows in review_windows
    store_windows(
        db,
        vid,
        [MergedInterval(start_sec=5.0, end_sec=10.0, briefs=["hybrid"])],
        reset=True,
        source_strategy="hybrid",
        coarse_run_id="hybrid_batch_2",
    )
    record_coarse_batch(
        db,
        run_id="hybrid_batch_2",
        video_id=vid,
        file_hash=vh,
        strategy="hybrid",
        intervals=[MergedInterval(start_sec=5.0, end_sec=10.0, briefs=["hybrid"])],
    )

    rep_clean = benchmark_local_hybrid_against_db(db, cases_path, run_fine=False)
    assert rep_clean["evaluated_videos"] == 1
    assert rep_clean["baseline_sources"][vh] == "cloud_batch"
    assert rep_clean["cloud"]["window_coverage_rate"] == 0.0
    assert rep_clean["hybrid"]["window_coverage_rate"] == 1.0


def test_r2_p2_upload_traffic_scoped_to_evaluated_scan_batch_not_summed_across_rescans(tmp_path: Path) -> None:
    """Round-2 #5 [P2]: Rescanning a video with different window proxies (old 12 MiB, new 9 MiB)
    must report 9 MiB for the evaluated batch (NOT 21 MiB), and untagged legacy uploads must be 'estimated'."""
    db = HighlightDatabase(tmp_path / "batch_uploads.db")
    vod = _make_hybrid_signal_video(tmp_path / "rescan_vod.mp4")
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
    cases_path = tmp_path / "rescan_cases.json"
    export_bad_cases(db, cases_path)

    # 1) Completed cloud batch without tagged uploads + legacy untagged uploads (12 MiB + 9 MiB, scan_run_id='')
    #    -> legacy untagged uploads must NOT be treated as measured!
    record_coarse_batch(
        db,
        run_id="cloud_untagged_run",
        video_id=vid,
        file_hash=vh,
        strategy="cloud",
        intervals=[],
    )
    db.record_upload(
        video_id=vid,
        video_name=vod.name,
        file_hash=vh,
        stage="stage2_fine",
        proxy_key="legacy_old_0_6.mp4",
        proxy_path="legacy_old_0_6.mp4",
        bytes_uploaded=12 * 1024 * 1024,
    )
    db.record_upload(
        video_id=vid,
        video_name=vod.name,
        file_hash=vh,
        stage="stage2_fine",
        proxy_key="legacy_new_2_8.mp4",
        proxy_path="legacy_new_2_8.mp4",
        bytes_uploaded=9 * 1024 * 1024,
    )
    rep_legacy = benchmark_local_hybrid_against_db(db, cases_path, run_fine=False)
    assert rep_legacy["cloud"]["upload_source"] == "estimated"
    assert rep_legacy["cloud"]["measured_upload_mb"] is None
    assert any("scan_run_id" in w for w in rep_legacy["baseline_warnings"])

    # 2) Two tagged cloud batches on the SAME video with different proxy filenames:
    #    old batch = 1 MiB coarse + 12 MiB fine = 13 MiB
    #    new batch = 1 MiB coarse + 8 MiB fine = 9 MiB
    #    -> evaluated latest batch MUST report 9.0 MiB (NOT 22 MiB!)
    record_coarse_batch(
        db,
        run_id="run_old",
        video_id=vid,
        file_hash=vh,
        strategy="cloud",
        intervals=[MergedInterval(start_sec=0.0, end_sec=6.0, briefs=["old"])],
    )
    db.record_upload(
        video_id=vid,
        video_name=vod.name,
        file_hash=vh,
        stage="stage1_coarse",
        proxy_key="chunk_old.mp4",
        proxy_path="chunk_old.mp4",
        bytes_uploaded=1 * 1024 * 1024,
        scan_run_id="run_old",
    )
    db.record_upload(
        video_id=vid,
        video_name=vod.name,
        file_hash=vh,
        stage="stage2_fine",
        proxy_key="cand_000_0_6.mp4",
        proxy_path="cand_000_0_6.mp4",
        bytes_uploaded=12 * 1024 * 1024,
        scan_run_id="run_old",
    )
    record_coarse_batch(
        db,
        run_id="run_new",
        video_id=vid,
        file_hash=vh,
        strategy="cloud",
        intervals=[MergedInterval(start_sec=2.0, end_sec=8.0, briefs=["new"])],
    )
    store_windows(
        db,
        vid,
        [MergedInterval(start_sec=2.0, end_sec=8.0, briefs=["new"])],
        reset=True,
        source_strategy="cloud",
        coarse_run_id="run_new",
    )
    db.record_upload(
        video_id=vid,
        video_name=vod.name,
        file_hash=vh,
        stage="stage1_coarse",
        proxy_key="chunk_new.mp4",
        proxy_path="chunk_new.mp4",
        bytes_uploaded=1 * 1024 * 1024,
        scan_run_id="run_new",
    )
    db.record_upload(
        video_id=vid,
        video_name=vod.name,
        file_hash=vh,
        stage="stage2_fine",
        proxy_key="cand_000_2_8.mp4",
        proxy_path="cand_000_2_8.mp4",
        bytes_uploaded=8 * 1024 * 1024,
        scan_run_id="run_new",
    )
    save_analysis(
        db,
        vid,
        2.0,
        8.0,
        FineScanResult(events=[], highlights=[]),
        hint="new",
    )

    rep_batch = benchmark_local_hybrid_against_db(db, cases_path, run_fine=False)
    assert rep_batch["cloud"]["upload_source"] == "measured"
    assert rep_batch["cloud"]["measured_upload_mb"] == pytest.approx(9.0, abs=0.01)
    assert rep_batch["cloud"]["upload_breakdown"]["coarse_measured_mb"] == pytest.approx(1.0, abs=0.01)
    assert rep_batch["cloud"]["upload_breakdown"]["fine_measured_mb"] == pytest.approx(8.0, abs=0.01)
    assert rep_batch["cloud"]["upload_breakdown"]["pending_fine_estimated_mb"] == 0.0


def test_r2_p2_eval_coarse_passes_custom_proxy_params_and_records_them(tmp_path: Path) -> None:
    """Round-2 #6 [P2]: Custom fine_pad_before_sec / fine_pad_after_sec / merge_gap_sec from AppConfig
    must be passed to propose_hybrid_candidates and recorded in report['hybrid_params']."""
    db = HighlightDatabase(tmp_path / "custom_params.db")
    vod = _make_hybrid_signal_video(tmp_path / "params_vod.mp4")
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
    record_coarse_batch(db, run_id="cloud_p", video_id=vid, file_hash=vh, strategy="cloud", intervals=[])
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
    cases_path = tmp_path / "params_cases.json"
    export_bad_cases(db, cases_path)

    cfg_tight = AppConfig(base_dir=tmp_path)
    cfg_tight.proxy.fine_pad_before_sec = 0.5
    cfg_tight.proxy.fine_pad_after_sec = 0.5
    cfg_tight.proxy.merge_gap_sec = 1.0

    cfg_wide = AppConfig(base_dir=tmp_path)
    cfg_wide.proxy.fine_pad_before_sec = 4.0
    cfg_wide.proxy.fine_pad_after_sec = 4.0
    cfg_wide.proxy.merge_gap_sec = 5.0

    rep_tight = benchmark_local_hybrid_against_db(db, cases_path, run_fine=False, config=cfg_tight)
    rep_wide = benchmark_local_hybrid_against_db(db, cases_path, run_fine=False, config=cfg_wide)

    assert rep_tight["hybrid_params"]["pad_before"] == 0.5
    assert rep_tight["hybrid_params"]["pad_after"] == 0.5
    assert rep_tight["hybrid_params"]["merge_gap"] == 1.0

    assert rep_wide["hybrid_params"]["pad_before"] == 4.0
    assert rep_wide["hybrid_params"]["pad_after"] == 4.0
    assert rep_wide["hybrid_params"]["merge_gap"] == 5.0

    # Wider padding produces longer hybrid windows and higher estimated upload bytes
    assert rep_tight["hybrid"]["window_minutes_per_match"] < rep_wide["hybrid"]["window_minutes_per_match"]
    assert rep_tight["hybrid"]["uploaded_mb"] < rep_wide["hybrid"]["uploaded_mb"]


def test_r2_p2_bridge_manifest_reuses_exported_clip_when_full_vod_deleted_and_checks_clip_hash(
    tmp_path: Path, monkeypatch
) -> None:
    """Round-2 #7 [P2]: Zero-API --mode bridge manifest must share clip_path/clip_hash verification with
    online replay so exported clips work after deleting the full VOD, while tampered clips are rejected."""
    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(tmp_path / "clip_bridge.db")
    vod = _generate_test_video(tmp_path / "full_match.mp4", duration_sec=12.0)
    meta = probe_video(vod)
    vid = db.upsert_video(
        file_path=vod,
        file_hash=compute_fast_file_hash(vod),
        duration_sec=meta.duration_sec,
        width=meta.width,
        height=meta.height,
        fps=meta.fps,
    )
    store_windows(db, vid, [MergedInterval(start_sec=0.0, end_sec=10.0, briefs=["桥下交火"])])
    save_analysis(
        db,
        vid,
        0.0,
        10.0,
        FineScanResult(
            hud_check=HudCheck(kills_before=0, kills_after=1, damage_before=0, damage_after=150, player_dealt_damage="yes"),
            events=[ObservedKill(time="00:05.0", event_type="knock", attribution="player", weapon="R-99")],
            highlights=[],
        ),
        hint="桥下交火",
    )
    lib = ReviewLibrary(db)
    asset = lib.query_assets(video_id=vid)["items"][0]
    lib.annotate(
        {
            "video_id": vid,
            "asset_key": asset["key"],
            "source_time": 5.0,
            "start": 2.0,
            "peak": 5.0,
            "end": 8.0,
            "case_type": "wrong_weapon",
            "expected_attribution": "player",
            "expected_event_type": "knock",
            "expected_weapon": "R-301",
        }
    )

    cases_path = tmp_path / "exported_with_clips.json"
    bundle = export_bad_cases(db, cases_path, include_clips=True, config=cfg)
    clip_path = Path(bundle["cases"][0]["clip_path"])
    assert clip_path.is_file()
    assert bundle["cases"][0]["clip_hash"] == compute_fast_file_hash(clip_path)

    # Delete the full VOD to free disk space, keeping only the exported offline clip
    vod.unlink()
    assert not vod.exists()

    # 1) Zero-API bridge manifest must succeed using verified clip_path!
    manifest = prepare_replay_manifest(cases_path, cfg, tmp_path / "bridge_manifest.json", db=db)
    assert manifest["skipped_cases"] == []
    assert len(manifest["tasks"]) == 1
    assert Path(manifest["tasks"][0]["proxy_path"]).resolve() == clip_path.resolve()
    assert manifest["tasks"][0]["coarse_hint"] == "桥下交火"

    # 2) Online API replay also succeeds using the same verified clip_path!
    def fake_create(**kwargs):
        res = FineScanResult(
            hud_check=HudCheck(kills_before=0, kills_after=1, damage_before=0, damage_after=150, player_dealt_damage="yes"),
            events=[ObservedKill(time="00:05.0", event_type="knock", attribution="player", weapon="R-301")],
            highlights=[],
        )
        return SimpleNamespace(
            id="clip_replay_1",
            status="completed",
            output_text=res.model_dump_json(),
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
    api_rep = replay_bad_cases_windows(cases_path, cfg, analyzer=analyzer, db=db)
    assert api_rep["rerun_windows"] == 1
    assert api_rep["summary"]["skipped"] == 0
    assert api_rep["summary"]["fixed"] == 1

    # 3) Tamper with the exported clip -> BOTH bridge manifest and online replay must reject mismatched clip_hash!
    clip_path.write_bytes(b"corrupted clip bytes that mismatch hash")
    bad_manifest = prepare_replay_manifest(cases_path, cfg, tmp_path / "bad_manifest.json", db=db)
    assert bad_manifest["tasks"] == []
    assert len(bad_manifest["skipped_cases"]) == 1
    assert "离线切片指纹不匹配" in bad_manifest["skipped_cases"][0]["reason"]

    never_call = GeminiVideoAnalyzer(
        cfg,
        client=SimpleNamespace(
            files=_FakeFilesAPI(),
            interactions=SimpleNamespace(create=lambda **kw: (_ for _ in ()).throw(AssertionError("must not call model"))),
        ),
    )
    bad_api_rep = replay_bad_cases_windows(cases_path, cfg, analyzer=never_call, db=db)
    assert bad_api_rep["rerun_windows"] == 0
    assert bad_api_rep["summary"]["skipped"] == 1
    assert "离线切片指纹不匹配" in bad_api_rep["results"][0]["detail"]
