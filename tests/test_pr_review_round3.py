"""Regression tests covering all 5 Round-3 PR #1 review findings (2 P1 + 3 P2)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from test_pr_review_fixes import _make_hybrid_signal_video
from test_pr_review_round2 import _extract_js_function
from test_scanner_mock import _FakeFilesAPI, _generate_test_video
from typer.testing import CliRunner

from apex_clipper.bad_cases import (
    export_bad_cases,
    prepare_replay_manifest,
    replay_bad_cases_windows,
)
from apex_clipper.cli import app as cli_app
from apex_clipper.config import AppConfig
from apex_clipper.database import HighlightDatabase
from apex_clipper.ffmpeg_utils import compute_fast_file_hash, probe_video
from apex_clipper.gemini_client import GeminiVideoAnalyzer
from apex_clipper.hybrid_coarse import benchmark_local_hybrid_against_db
from apex_clipper.materials import record_coarse_batch, store_windows
from apex_clipper.review import ReviewLibrary
from apex_clipper.scanner import MergedInterval
from apex_clipper.schemas import FineScanResult


def test_r3_p1_annotation_draft_bound_to_opened_asset_and_closes_on_candidate_switch() -> None:
    """Round-3 #1 [P1]: Opening annotatePanel on candidate A and switching to candidate B must close
    the panel and NEVER save candidate A's form values under candidate B's asset_key."""
    html = (Path(__file__).resolve().parents[1] / "src" / "apex_clipper" / "review.html").read_text(encoding="utf-8")

    # 1) saveAnnotation must NOT read live current(); it must bind via annDraft + buildAnnotationPayload
    save_fn = _extract_js_function(html, "saveAnnotation")
    assert "current()" not in save_fn
    assert "annDraft" in save_fn
    assert "buildAnnotationPayload" in save_fn

    # 2) select(m) must close annotatePanel when switching away from the draft's video/asset
    select_fn = _extract_js_function(html, "select")
    assert "closeAnnotatePanel()" in select_fn
    assert "annDraft.assetKey !== m.key" in select_fn

    # 3) Execute real buildAnnotationPayload in Node.js to confirm draft A stays bound to asset A
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("Node.js not available")
    build_fn = _extract_js_function(html, "buildAnnotationPayload")
    js = (
        build_fn
        + """
const draftA = { videoId: 7, assetKey: "kill:7:10.000", isMissed: false };
const formA = {
  caseType: "confirm_correct",
  attr: "player",
  eventType: "elimination",
  weapon: "CAR",
  start: 6.5,
  peak: 10.0,
  end: 12.0,
  note: "",
};
// Even if active selection elsewhere changed to B (kill:7:25.000), payload uses draftA!
const payload = buildAnnotationPayload(draftA, formA, 25.0, false);
console.log(JSON.stringify(payload));
"""
    )
    out = subprocess.check_output([node_bin, "-e", js], text=True, encoding="utf-8").strip()
    payload = json.loads(out)
    assert payload["video_id"] == 7
    assert payload["asset_key"] == "kill:7:10.000"
    assert payload["peak"] == pytest.approx(10.0)
    assert payload["expected_event_type"] == "elimination"
    assert payload["expected_weapon"] == "CAR"


def test_r3_p1_unscanned_video_and_legacy_untagged_windows_excluded_from_default_recommendation(
    tmp_path: Path,
) -> None:
    """Round-3 #2 [P1]:
    - A real 30s video that was only registered + annotated (NEVER ran cloud coarse) must be SKIPPED
      and return recommended_default='inconclusive' (NOT 'hybrid' / 100% saving).
    - Legacy untagged windows (source_strategy='') must also be excluded from default recommendation (--run-fine).
    - Only a traceable completed cloud batch (coarse_scan_batches strategy='cloud') can count as 0 cloud windows."""
    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(tmp_path / "unscanned.db")
    vod = _generate_test_video(tmp_path / "registered_only_30s.mp4", duration_sec=30.0)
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
            "source_time": 12.0,
            "start": 9.0,
            "peak": 12.0,
            "end": 14.0,
            "case_type": "missed_player_kill",
            "is_missed": True,
            "expected_attribution": "player",
            "expected_event_type": "knock",
        }
    )
    cases_path = tmp_path / "unscanned_cases.json"
    export_bad_cases(db, cases_path)

    never_call = GeminiVideoAnalyzer(
        cfg,
        client=SimpleNamespace(
            files=_FakeFilesAPI(),
            interactions=SimpleNamespace(
                create=lambda **kw: (_ for _ in ()).throw(AssertionError("must not call model without cloud baseline"))
            ),
        ),
    )

    # 1) Never scanned -> MUST be skipped in both offline and --run-fine!
    rep_offline = benchmark_local_hybrid_against_db(db, cases_path, run_fine=False, config=cfg)
    assert rep_offline["evaluated_videos"] == 0
    assert rep_offline["recommended_default"] == "inconclusive"
    assert len(rep_offline["skipped_cases"]) == 1

    rep_e2e = benchmark_local_hybrid_against_db(db, cases_path, run_fine=True, config=cfg, analyzer=never_call)
    assert rep_e2e["evaluated_videos"] == 0
    assert rep_e2e["recommended_default"] == "inconclusive"
    assert len(rep_e2e["skipped_cases"]) == 1

    # 2) Only a manual window added (still never ran cloud coarse) -> MUST still be skipped!
    lib.change("window", {"video_id": vid, "start": 8.0, "peak": 12.0, "end": 15.0, "title": "手工补窗口"})
    rep_manual_only = benchmark_local_hybrid_against_db(db, cases_path, run_fine=True, config=cfg, analyzer=never_call)
    assert rep_manual_only["evaluated_videos"] == 0
    assert rep_manual_only["recommended_default"] == "inconclusive"

    # 3) Legacy untagged auto window (source_strategy='', no coarse_scan_batches) ->
    #    MUST be excluded from --run-fine default strategy recommendation!
    store_windows(db, vid, [MergedInterval(start_sec=0.0, end_sec=5.0, briefs=["legacy"])], source_strategy="", coarse_run_id="")
    rep_legacy_e2e = benchmark_local_hybrid_against_db(db, cases_path, run_fine=True, config=cfg, analyzer=never_call)
    assert rep_legacy_e2e["evaluated_videos"] == 0
    assert rep_legacy_e2e["recommended_default"] == "inconclusive"
    assert any("历史无策略标记" in w for w in rep_legacy_e2e["baseline_warnings"])

    # 4) Once a real completed cloud batch (even with 0 windows) is recorded -> validly enters eval!
    record_coarse_batch(db, run_id="real_cloud_empty", video_id=vid, file_hash=vh, strategy="cloud", intervals=[])
    rep_valid = benchmark_local_hybrid_against_db(db, cases_path, run_fine=False, config=cfg)
    assert rep_valid["evaluated_videos"] == 1
    assert rep_valid["baseline_sources"][vh] == "cloud_batch"
    assert rep_valid["cloud"]["candidate_windows"] == 0


def test_r3_p2_coarse_only_upload_reports_stage_breakdown_not_full_measured(tmp_path: Path) -> None:
    """Round-3 #3 [P2]: A batch with a 15s pending fine window and only 1 MiB coarse upload must NOT
    label cloud total as '1.0 MiB measured'; it must separate coarse measured, fine measured, and pending fine estimated."""
    cfg = AppConfig(base_dir=tmp_path)
    db_path = cfg.resolve_path(cfg.library.db_path)
    db = HighlightDatabase(db_path)
    vod = _make_hybrid_signal_video(tmp_path / "coarse_only.mp4")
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
    iv = [MergedInterval(start_sec=0.0, end_sec=15.0, briefs=["pending fight"])]
    store_windows(db, vid, iv, reset=True, source_strategy="cloud", coarse_run_id="coarse_only_run")
    record_coarse_batch(db, run_id="coarse_only_run", video_id=vid, file_hash=vh, strategy="cloud", intervals=iv)
    # Only Stage 1 coarse (1.0 MiB) was uploaded; Stage 2 fine has NOT run yet!
    db.record_upload(
        video_id=vid,
        video_name=vod.name,
        file_hash=vh,
        stage="stage1_coarse",
        proxy_key="chunk_000.mp4",
        proxy_path="chunk_000.mp4",
        bytes_uploaded=1 * 1024 * 1024,
        scan_run_id="coarse_only_run",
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
    cases_path = tmp_path / "coarse_only_cases.json"
    export_bad_cases(db, cases_path)

    rep = benchmark_local_hybrid_against_db(db, cases_path, run_fine=False, config=cfg)
    cloud = rep["cloud"]
    bd = cloud["upload_breakdown"]

    assert cloud["upload_source"] == "measured_coarse_plus_estimated_fine"
    assert cloud["measured_upload_mb"] == pytest.approx(1.0, abs=0.01)
    assert bd["coarse_measured_mb"] == pytest.approx(1.0, abs=0.01)
    assert bd["fine_measured_mb"] is None
    assert bd["pending_fine_estimated_mb"] == pytest.approx(15.0 * 0.35, abs=0.05)
    assert cloud["uploaded_mb"] == pytest.approx(1.0 + 15.0 * 0.35, abs=0.05)
    assert rep["hybrid"]["upload_breakdown"]["pending_fine_estimated_mb"] > 0

    # Verify CLI table shows stage-separated upload rows
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        f"library:\n  db_path: {db_path.as_posix()}\n  cache_dir: {(tmp_path / 'cache').as_posix()}\n",
        encoding="utf-8",
    )
    res = CliRunner().invoke(cli_app, ["eval-coarse", str(cases_path), "--config", str(cfg_file)])
    assert res.exit_code == 0, res.output
    assert "粗扫实测上传" in res.output
    assert "精析实测上传" in res.output
    assert "待精析估算上传" in res.output


def test_r3_p2_tail_missed_kill_clip_reuses_actual_cut_bounds_in_bridge_and_api_replay(
    tmp_path: Path, monkeypatch
) -> None:
    """Round-3 #4 [P2]: Missed kill at t=29s of a 30s video exports a 17-30s (13s) clip.
    Both Bridge manifest and online API replay must reuse 17-30s (13s), NOT phantom 17-37s (20s)."""
    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(tmp_path / "tail_clip.db")
    vod = _generate_test_video(tmp_path / "match_30s.mp4", duration_sec=30.0)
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
    lib.annotate(
        {
            "video_id": vid,
            "source_time": 29.0,
            "start": 25.5,
            "peak": 29.0,
            "end": 30.0,
            "case_type": "missed_player_kill",
            "is_missed": True,
            "expected_attribution": "player",
            "expected_event_type": "knock",
        }
    )

    cases_path = tmp_path / "tail_cases.json"
    bundle = export_bad_cases(db, cases_path, include_clips=True, config=cfg)
    c = bundle["cases"][0]
    assert c["clip_range"]["start_sec"] == pytest.approx(17.0, abs=0.05)
    assert c["clip_range"]["end_sec"] == pytest.approx(30.0, abs=0.05)
    assert c["clip_range"]["duration_sec"] == pytest.approx(13.0, abs=0.05)

    # Delete the 30s full VOD so both replay entrypoints rely strictly on the offline clip
    vod.unlink()

    # 1) Zero-API Bridge manifest must report 17-30s and build a 13.0s prompt (NOT 17-37s / 20.0s!)
    manifest = prepare_replay_manifest(cases_path, cfg, tmp_path / "tail_manifest.json", db=db)
    assert len(manifest["tasks"]) == 1
    task = manifest["tasks"][0]
    assert task["start_sec"] == pytest.approx(17.0, abs=0.05)
    assert task["end_sec"] == pytest.approx(30.0, abs=0.05)
    assert "13.0" in task["user_prompt"]
    assert "20.0" not in task["user_prompt"]

    # 2) Online API replay must ALSO pass 13.0s duration in prompt and record 17-30s window_range
    prompts_seen: list[str] = []

    def fake_create(**kwargs):
        prompts_seen.append(kwargs["input"][1]["text"])
        return SimpleNamespace(
            id="tail_1",
            status="completed",
            output_text=FineScanResult(events=[], highlights=[]).model_dump_json(),
            usage=SimpleNamespace(
                total_input_tokens=500,
                total_cached_tokens=0,
                total_tool_use_tokens=0,
                total_output_tokens=20,
                total_thought_tokens=0,
                total_tokens=520,
            ),
        )

    monkeypatch.setattr("apex_clipper.gemini_client.time.sleep", lambda _: None)
    analyzer = GeminiVideoAnalyzer(
        cfg,
        client=SimpleNamespace(files=_FakeFilesAPI(), interactions=SimpleNamespace(create=fake_create)),
    )
    api_rep = replay_bad_cases_windows(cases_path, cfg, analyzer=analyzer, db=db)
    assert len(prompts_seen) == 1
    assert "13.0" in prompts_seen[0]
    assert "20.0" not in prompts_seen[0]
    assert api_rep["results"][0]["window_range"]["start_sec"] == pytest.approx(17.0, abs=0.05)
    assert api_rep["results"][0]["window_range"]["end_sec"] == pytest.approx(30.0, abs=0.05)

    # 3) Even if an older exported bundle has clip_hash without clip_range, probing the clip still clamps end_sec!
    no_range_bundle = json.loads(cases_path.read_text(encoding="utf-8"))
    no_range_bundle["cases"][0].pop("clip_range", None)
    manifest_fallback = prepare_replay_manifest(no_range_bundle, cfg, tmp_path / "tail_manifest_fb.json", db=db)
    assert manifest_fallback["tasks"][0]["end_sec"] <= 30.5


def test_r3_p2_legacy_bundle_without_clip_hash_prefers_verified_source_or_skips_unverifiable(
    tmp_path: Path, monkeypatch
) -> None:
    """Round-3 #5 [P2]: Legacy (8710106) bundle with clip_path but NO clip_hash must NEVER blindly trust
    a replaced clip_path; it must re-cut from verified source_video when present, or skip as unverifiable when absent."""
    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(tmp_path / "legacy_clip.db")
    vod = _generate_test_video(tmp_path / "orig_match.mp4", duration_sec=12.0)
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

    cases_path = tmp_path / "legacy_8710106_cases.json"
    bundle = export_bad_cases(db, cases_path, include_clips=True, config=cfg)
    clip_path = Path(bundle["cases"][0]["clip_path"])

    # Simulate commit 8710106 export: remove clip_hash, then replace clip_path with bogus/different content!
    bundle["cases"][0].pop("clip_hash", None)
    cases_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    clip_path.write_bytes(b"replaced_unverified_clip_payload")

    # Case A: Original VOD matching video_hash is still present -> MUST ignore unverified clip_path and re-cut from VOD!
    manifest_recut = prepare_replay_manifest(cases_path, cfg, tmp_path / "m_recut.json", db=db)
    assert manifest_recut["skipped_cases"] == []
    assert len(manifest_recut["tasks"]) == 1
    assert Path(manifest_recut["tasks"][0]["proxy_path"]).resolve() != clip_path.resolve()
    assert "bad_case_replay" in manifest_recut["tasks"][0]["proxy_path"]

    # Case B: Move/delete the original VOD too -> BOTH Bridge and online replay MUST reject as unverifiable!
    vod.unlink()

    manifest_unverifiable = prepare_replay_manifest(cases_path, cfg, tmp_path / "m_unverifiable.json", db=db)
    assert manifest_unverifiable["tasks"] == []
    assert len(manifest_unverifiable["skipped_cases"]) == 1
    assert "clip_hash" in manifest_unverifiable["skipped_cases"][0]["reason"]
    assert "无法验证" in manifest_unverifiable["skipped_cases"][0]["reason"]

    never_call = GeminiVideoAnalyzer(
        cfg,
        client=SimpleNamespace(
            files=_FakeFilesAPI(),
            interactions=SimpleNamespace(
                create=lambda **kw: (_ for _ in ()).throw(AssertionError("must not infer on unverified clip"))
            ),
        ),
    )
    api_unverifiable = replay_bad_cases_windows(cases_path, cfg, analyzer=never_call, db=db)
    assert api_unverifiable["rerun_windows"] == 0
    assert api_unverifiable["summary"]["skipped"] == 1
    assert api_unverifiable["results"][0]["missing_source"] is True
    assert "clip_hash" in api_unverifiable["results"][0]["detail"]
