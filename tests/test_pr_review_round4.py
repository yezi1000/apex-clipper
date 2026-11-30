"""Regression tests covering all 3 Round-4 PR #1 review findings (1 P1 + 2 P2)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from test_pr_review_round2 import _extract_js_function
from test_scanner_mock import _FakeFilesAPI, _generate_test_video

from apex_clipper.bad_cases import export_bad_cases
from apex_clipper.config import AppConfig
from apex_clipper.database import HighlightDatabase
from apex_clipper.ffmpeg_utils import compute_fast_file_hash, probe_video
from apex_clipper.gemini_client import GeminiVideoAnalyzer
from apex_clipper.hybrid_coarse import benchmark_local_hybrid_against_db
from apex_clipper.materials import record_coarse_batch, save_analysis, store_windows
from apex_clipper.review import ReviewLibrary
from apex_clipper.scanner import MergedInterval
from apex_clipper.schemas import FineScanResult


def test_r4_p1_late_save_a_response_cannot_hijack_b_draft_or_overwrite_a() -> None:
    """Round-4 #1 [P1]: Full async sequence:
    Save A (in flight) -> switch to B & open B panel -> A's save response arrives late -> Save B.
    Must NOT overwrite A's annotation #77 with B's peak=40s; B must be saved as a brand-new annotation!"""
    html = (Path(__file__).resolve().parents[1] / "src" / "apex_clipper" / "review.html").read_text(encoding="utf-8")

    # Verify saveAnnotation uses draft tokens & reconcileAnnotationSaveResponse
    save_fn = _extract_js_function(html, "saveAnnotation")
    assert "reconcileAnnotationSaveResponse" in save_fn
    assert "draftToken" in save_fn

    node_bin = shutil.which("node")
    assert node_bin is not None, "Node.js required to run review.html async draft-token regression test"

    make_fn = _extract_js_function(html, "makeAnnDraft")
    build_fn = _extract_js_function(html, "buildAnnotationPayload")
    reconcile_fn = _extract_js_function(html, "reconcileAnnotationSaveResponse")

    js = (
        "let annDraftSeq = 0;\n"
        + make_fn
        + "\n"
        + build_fn
        + "\n"
        + reconcile_fn
        + """
// Full reproduction of: Save A -> switch & open B -> delayed A response returns -> Save B
const state = {
  activeVideo: 1,
  annotations: [],
  editingAnnId: null,
  annDraft: null,
};

// 1) Open panel on candidate A (10s elimination CAR)
state.annDraft = makeAnnDraft(1, "kill:1:10.000", false);
const submittedA = { draftToken: state.annDraft.token, editingAnnId: state.editingAnnId };
const payloadA = buildAnnotationPayload(
  state.annDraft,
  { caseType: "confirm_correct", attr: "player", eventType: "elimination", weapon: "CAR", start: 7.0, peak: 10.0, end: 12.0, note: "" },
  10.0,
  false,
);
const opA = submittedA.editingAnnId != null ? "annotate-revise" : "annotate";

// 2) While A's POST /api/annotate is still in flight, user switches to candidate B and opens B panel (40s knock R-99)
state.editingAnnId = null;
state.annDraft = makeAnnDraft(1, "kill:1:40.000", false);
const tokenB = state.annDraft.token;

// 3) Delayed response for A arrives with id=77!
const savedAnnA = {
  id: 77,
  video_id: 1,
  asset_key: "kill:1:10.000",
  is_missed: false,
  peak_sec: 10.0,
  expected_event_type: "elimination",
};
const resA = reconcileAnnotationSaveResponse(state, submittedA, savedAnnA);

// 4) User now clicks Save in B's panel!
const submittedB = { draftToken: state.annDraft.token, editingAnnId: state.editingAnnId };
const payloadB = buildAnnotationPayload(
  state.annDraft,
  { caseType: "confirm_correct", attr: "player", eventType: "knock", weapon: "R-99", start: 37.0, peak: 40.0, end: 42.0, note: "" },
  40.0,
  false,
);
const opB = submittedB.editingAnnId != null ? "annotate-revise" : "annotate";

// 5) B's response arrives while user is still on B's draft -> B draft DOES bind to id=78
const savedAnnB = { id: 78, video_id: 1, asset_key: "kill:1:40.000", is_missed: false, peak_sec: 40.0 };
const resB = reconcileAnnotationSaveResponse(state, submittedB, savedAnnB);

console.log(JSON.stringify({
  opA,
  payloadA,
  resA,
  tokenB,
  opB,
  submittedB,
  payloadB,
  resB,
  finalEditingAnnId: state.editingAnnId,
  finalDraftAssetKey: state.annDraft.assetKey,
  annotationIds: state.annotations.map(a => a.id),
}));
"""
    )
    out = subprocess.check_output([node_bin, "-e", js], text=True, encoding="utf-8").strip()
    data = json.loads(out)

    assert data["opA"] == "annotate"
    assert data["payloadA"]["asset_key"] == "kill:1:10.000"
    assert data["payloadA"]["peak"] == pytest.approx(10.0)
    # Late response for A MUST NOT hijack B's open draft!
    assert data["resA"]["sameDraft"] is False
    assert data["resA"]["sameVideo"] is True
    # Saving B MUST issue a new "annotate" (NOT "annotate-revise" for #77!) with B's asset_key & peak=40s
    assert data["opB"] == "annotate"
    assert data["submittedB"]["editingAnnId"] is None
    assert data["payloadB"]["asset_key"] == "kill:1:40.000"
    assert data["payloadB"]["peak"] == pytest.approx(40.0)
    assert data["resB"]["sameDraft"] is True
    assert data["finalEditingAnnId"] == 78
    assert data["finalDraftAssetKey"] == "kill:1:40.000"
    assert data["annotationIds"] == [77, 78]


def test_r4_p2_run_fine_preserves_partial_measured_coarse_uploads(tmp_path: Path) -> None:
    """Round-4 #2 [P2]: With two 30s videos (video1 has 20 MiB measured coarse upload, video2 missing upload,
    both 0 fine windows), BOTH offline and --run-fine must report ~21.35 MiB (20 MiB measured + 1.35 MiB estimated),
    NEVER discarding the 20 MiB down to 2.70 MiB."""
    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(tmp_path / "partial_coarse.db")

    vod1 = _generate_test_video(tmp_path / "match1_30s.mp4", duration_sec=30.0)
    vod2 = _generate_test_video(tmp_path / "match2_30s.mp4", duration_sec=30.0)
    # Make vod2 hash distinct by slightly changing duration? Same 30.0s ffmpeg color video could share hash!
    # Use drawbox on vod2 so both are exactly 30.0s with distinct file hashes.
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x180:r=10:d=30",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono",
            "-t",
            "30",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(vod2),
        ],
        check=True,
    )

    m1, m2 = probe_video(vod1), probe_video(vod2)
    h1, h2 = compute_fast_file_hash(vod1), compute_fast_file_hash(vod2)
    assert h1 != h2

    vid1 = db.upsert_video(file_path=vod1, file_hash=h1, duration_sec=30.0, width=m1.width, height=m1.height, fps=m1.fps)
    vid2 = db.upsert_video(file_path=vod2, file_hash=h2, duration_sec=30.0, width=m2.width, height=m2.height, fps=m2.fps)

    # Both have completed empty cloud batches (0 fine windows); ONLY vod1 has 20 MiB stage1_coarse upload recorded
    record_coarse_batch(db, run_id="cloud_v1", video_id=vid1, file_hash=h1, strategy="cloud", intervals=[])
    record_coarse_batch(db, run_id="cloud_v2", video_id=vid2, file_hash=h2, strategy="cloud", intervals=[])
    db.record_upload(
        video_id=vid1,
        video_name=vod1.name,
        file_hash=h1,
        stage="stage1_coarse",
        proxy_key="chunk_000.mp4",
        proxy_path="chunk_000.mp4",
        bytes_uploaded=20 * 1024 * 1024,
        scan_run_id="cloud_v1",
    )

    lib = ReviewLibrary(db)
    for vid in (vid1, vid2):
        lib.annotate(
            {
                "video_id": vid,
                "source_time": 10.0,
                "start": 7.0,
                "peak": 10.0,
                "end": 13.0,
                "case_type": "missed_player_kill",
                "is_missed": True,
                "expected_attribution": "player",
                "expected_event_type": "knock",
            }
        )
    cases_path = tmp_path / "partial_cases.json"
    export_bad_cases(db, cases_path)

    # Offline mode: 20.0 MiB measured + 1.35 MiB estimated = 21.35 MiB
    rep_off = benchmark_local_hybrid_against_db(db, cases_path, run_fine=False, config=cfg)
    assert rep_off["cloud"]["uploaded_mb"] == pytest.approx(21.35, abs=0.05)
    assert rep_off["cloud"]["measured_upload_mb"] == pytest.approx(20.0, abs=0.01)
    assert rep_off["cloud"]["upload_breakdown"]["coarse_measured_mb"] == pytest.approx(20.0, abs=0.01)

    # --run-fine mode: MUST ALSO preserve the 20.0 MiB measured coarse upload -> 21.35 MiB (NOT 2.70 MiB!)
    analyzer = GeminiVideoAnalyzer(
        cfg,
        client=SimpleNamespace(
            files=_FakeFilesAPI(),
            interactions=SimpleNamespace(
                create=lambda **kw: SimpleNamespace(
                    id="r_dummy",
                    status="completed",
                    output_text=FineScanResult(events=[], highlights=[]).model_dump_json(),
                    usage=SimpleNamespace(
                        total_input_tokens=100,
                        total_cached_tokens=0,
                        total_tool_use_tokens=0,
                        total_output_tokens=10,
                        total_thought_tokens=0,
                        total_tokens=110,
                    ),
                )
            ),
        ),
    )
    rep_e2e = benchmark_local_hybrid_against_db(db, cases_path, run_fine=True, config=cfg, analyzer=analyzer)
    assert rep_e2e["cloud"]["uploaded_mb"] == pytest.approx(21.35, abs=0.05)
    assert rep_e2e["cloud"]["measured_upload_mb"] == pytest.approx(20.0, abs=0.01)
    assert rep_e2e["cloud"]["upload_source"] == "partial_measured_coarse_plus_measured_fine"
    assert rep_e2e["cloud"]["upload_breakdown"]["coarse_measured_mb"] == pytest.approx(20.0, abs=0.01)


def test_r4_p2_retrying_one_window_upload_does_not_mark_second_pending_window_complete_after_hybrid_switch(
    tmp_path: Path,
) -> None:
    """Round-4 #3 [P2]: Cloud batch has 2 windows:
    - Window 1 [0, 10] uploaded TWICE (retry) and completed fine analysis
    - Window 2 [20, 60] (40s) NOT fine-analyzed yet (14 MiB pending estimate)
    Even AFTER switching to hybrid coarse (so cloud windows leave review_windows),
    Window 2's 14 MiB pending estimate MUST be preserved and upload_source MUST NOT become 'measured'."""
    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(tmp_path / "retry_pending.db")
    vod = _generate_test_video(tmp_path / "match_65s.mp4", duration_sec=65.0)
    meta = probe_video(vod)
    vh = compute_fast_file_hash(vod)
    vid = db.upsert_video(
        file_path=vod,
        file_hash=vh,
        duration_sec=65.0,
        width=meta.width,
        height=meta.height,
        fps=meta.fps,
    )

    cloud_wins = [
        MergedInterval(start_sec=0.0, end_sec=10.0, briefs=["win1"]),
        MergedInterval(start_sec=20.0, end_sec=60.0, briefs=["win2"]),
    ]
    store_windows(db, vid, cloud_wins, reset=True, source_strategy="cloud", coarse_run_id="cloud_retry_run")
    record_coarse_batch(db, run_id="cloud_retry_run", video_id=vid, file_hash=vh, strategy="cloud", intervals=cloud_wins)

    # Record Stage 1 coarse (2 MiB) + Window 1 uploaded TWICE (3 MiB + 3 MiB = 6 MiB) and saved
    db.record_upload(
        video_id=vid,
        video_name=vod.name,
        file_hash=vh,
        stage="stage1_coarse",
        proxy_key="chunk_000.mp4",
        proxy_path="chunk_000.mp4",
        bytes_uploaded=2 * 1024 * 1024,
        scan_run_id="cloud_retry_run",
    )
    for attempt in range(2):
        db.record_upload(
            video_id=vid,
            video_name=vod.name,
            file_hash=vh,
            stage="stage2_fine",
            proxy_key="cand_000_0_10.mp4",
            proxy_path="cand_000_0_10.mp4",
            bytes_uploaded=3 * 1024 * 1024,
            is_duplicate=(attempt > 0),
            scan_run_id="cloud_retry_run",
        )
    # Only Window 1 finished save_analysis; Window 2 (40s) remains pending!
    save_analysis(db, vid, 0.0, 10.0, FineScanResult(events=[], highlights=[]), hint="win1")

    lib = ReviewLibrary(db)
    lib.annotate(
        {
            "video_id": vid,
            "source_time": 35.0,
            "start": 32.0,
            "peak": 35.0,
            "end": 38.0,
            "case_type": "missed_player_kill",
            "is_missed": True,
            "expected_attribution": "player",
            "expected_event_type": "knock",
        }
    )
    cases_path = tmp_path / "retry_cases.json"
    export_bad_cases(db, cases_path)

    # 1) Before switching to hybrid: pending Window 2 = 40s * 0.35 = 14.0 MiB
    rep_before = benchmark_local_hybrid_against_db(db, cases_path, run_fine=False, config=cfg)
    assert rep_before["cloud"]["upload_source"] != "measured"
    assert rep_before["cloud"]["upload_breakdown"]["coarse_measured_mb"] == pytest.approx(2.0, abs=0.01)
    assert rep_before["cloud"]["upload_breakdown"]["fine_measured_mb"] == pytest.approx(6.0, abs=0.01)
    assert rep_before["cloud"]["upload_breakdown"]["pending_fine_estimated_mb"] == pytest.approx(14.0, abs=0.05)

    # 2) Switch video to hybrid coarse -> old cloud windows exit review_windows!
    hybrid_wins = [MergedInterval(start_sec=30.0, end_sec=40.0, briefs=["hybrid"])]
    store_windows(db, vid, hybrid_wins, reset=True, source_strategy="hybrid", coarse_run_id="hybrid_after_run")
    record_coarse_batch(db, run_id="hybrid_after_run", video_id=vid, file_hash=vh, strategy="hybrid", intervals=hybrid_wins)

    # 3) After switching to hybrid: Window 2's 14.0 MiB pending estimate MUST STILL be preserved!
    rep_after = benchmark_local_hybrid_against_db(db, cases_path, run_fine=False, config=cfg)
    assert rep_after["cloud"]["upload_source"] != "measured"
    assert rep_after["cloud"]["upload_breakdown"]["coarse_measured_mb"] == pytest.approx(2.0, abs=0.01)
    assert rep_after["cloud"]["upload_breakdown"]["fine_measured_mb"] == pytest.approx(6.0, abs=0.01)
    assert rep_after["cloud"]["upload_breakdown"]["pending_fine_estimated_mb"] == pytest.approx(14.0, abs=0.05)
    assert rep_after["cloud"]["uploaded_mb"] == pytest.approx(2.0 + 6.0 + 14.0, abs=0.05)
