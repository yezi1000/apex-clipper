"""Acceptance & regression tests for Issue #3 (atomic archive slicing & corrupt-file recovery)
and Issue #2 D4/D5/D6 (deterministic pagination tiebreaker, request generations/optimistic lock, server error JSON)."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from conftest import _generate_test_video, extract_js_function, read_review_js, require_node
import pytest

from apex_clipper import export_ffmpeg, ffmpeg_utils
from apex_clipper.beat_sync import plan_timeline
from apex_clipper.config import AppConfig
from apex_clipper.database import HighlightDatabase
from apex_clipper.export_ffmpeg import archive_highlights, export_montage_mp4
from apex_clipper.ffmpeg_utils import (
    compute_fast_file_hash,
    cut_clip,
    probe_video,
    replace_file_atomic,
    validate_video_clip,
)
from apex_clipper.materials import upsert_review_asset_row
from apex_clipper.review import ReviewLibrary
from apex_clipper.review_server import make_server
from apex_clipper.schemas import HighlightRecord


def _seed_highlight(db: HighlightDatabase, vod: Path, *, start: float = 1.0, end: float = 7.0) -> list[HighlightRecord]:
    meta = probe_video(vod)
    vid = db.upsert_video(
        file_path=vod,
        file_hash=compute_fast_file_hash(vod),
        duration_sec=meta.duration_sec,
        width=meta.width,
        height=meta.height,
        fps=meta.fps,
    )
    return db.add_highlights(
        vid,
        [
            HighlightRecord(
                source_video=str(vod),
                video_name=vod.name,
                start_sec=start,
                end_sec=end,
                peak_moment_sec=round((start + end) / 2, 3),
                duration_sec=round(end - start, 3),
                score=8.9,
                category="灭队_残局",
                knock_count=2,
                is_squad_wipe=True,
                hook_caption="残局一穿二",
            )
        ],
    )


@pytest.mark.slow
def test_issue3_interrupted_archive_cut_never_registers_partial_file(tmp_path: Path, monkeypatch) -> None:
    """Issue #3 acceptance #1: interrupted FFmpeg slicing leaves no partial target/temp file
    and never registers a corrupt archive in SQLite or the exported list."""
    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(tmp_path / "issue3_interrupt.db")
    vod = _generate_test_video(tmp_path / "match.mp4", duration_sec=10.0)
    recs = _seed_highlight(db, vod, start=1.0, end=7.0)

    real_run_cmd = ffmpeg_utils._run_cmd

    def interrupted_run_cmd(cmd: list[str], capture_output: bool = True):
        if cmd and cmd[0] == "ffmpeg":
            # Simulate FFmpeg writing half a corrupt MP4 to the staging output path before dying
            Path(cmd[-1]).write_bytes(b"\x00\x00\x00\x18ftypmp42truncated_partial_payload")
            raise RuntimeError("FFmpeg interrupted (simulated SIGINT)")
        return real_run_cmd(cmd, capture_output=capture_output)

    monkeypatch.setattr(ffmpeg_utils, "_run_cmd", interrupted_run_cmd)

    with pytest.raises(RuntimeError, match="FFmpeg interrupted"):
        archive_highlights(db, recs, cfg, lossless=True)

    # No final MP4 and no leftover staging temp files in archive dir
    archive_dir = cfg.resolve_path(cfg.library.archive_dir)
    assert list(archive_dir.rglob("*.mp4")) == []
    # SQLite archive_path remains empty
    rows = db.query_highlights()
    assert len(rows) == 1
    assert rows[0].archive_path == ""


@pytest.mark.slow
def test_issue3_existing_truncated_archive_is_rebuilt_on_default_retry(tmp_path: Path, monkeypatch) -> None:
    """Issue #3 acceptance #2: when a truncated or too-short file already exists at the archive target
    (missing moov, truncated +faststart mdat, or shortened clip), default retry (overwrite=False)
    detects it, re-cuts atomically, and produces a complete valid clip."""
    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(tmp_path / "issue3_retry.db")
    vod = _generate_test_video(tmp_path / "match.mp4", duration_sec=12.0)
    recs = _seed_highlight(db, vod, start=1.0, end=8.0)

    # First produce a real valid clip to get the exact target path and valid bytes
    first = archive_highlights(db, recs, cfg, lossless=True)
    assert len(first) == 1
    target = first[0]
    valid_bytes = target.read_bytes()
    ok_init, reason_init = validate_video_clip(target, expected_duration_sec=7.0)
    assert ok_init, reason_init

    # Also verify a healthy archive IS reused without re-cutting on overwrite=False
    cut_calls: list[Path] = []
    real_cut = cut_clip

    def spy_cut(*args, **kwargs):
        cut_calls.append(Path(kwargs.get("output_path") or args[3]))
        return real_cut(*args, **kwargs)

    monkeypatch.setattr("apex_clipper.export_ffmpeg.cut_clip", spy_cut)
    reused = archive_highlights(db, recs, cfg, lossless=True, overwrite=False)
    assert reused == [target]
    assert cut_calls == []

    # Case A: Truncated +faststart MP4 (first 40% of bytes; moov header intact, mdat truncated!)
    target.write_bytes(valid_bytes[: len(valid_bytes) * 2 // 5])
    db.update_archive_path(recs[0].id, "")
    rebuilt_a = archive_highlights(db, recs, cfg, lossless=True, overwrite=False)
    assert rebuilt_a == [target]
    assert len(cut_calls) == 1
    ok_a, reason_a = validate_video_clip(target, expected_duration_sec=7.0)
    assert ok_a, reason_a
    assert db.query_highlights()[0].archive_path == str(target.resolve())

    # Case B: Corrupt/missing-moov garbage bytes
    target.write_bytes(b"corrupt_half_mp4_without_moov")
    db.update_archive_path(recs[0].id, "")
    rebuilt_b = archive_highlights(db, recs, cfg, lossless=True, overwrite=False)
    assert rebuilt_b == [target]
    assert len(cut_calls) == 2
    ok_b, reason_b = validate_video_clip(target, expected_duration_sec=7.0)
    assert ok_b, reason_b

    # Case C: Valid playable MP4, but drastically shorter than expected (1.2s vs 7.0s expected)
    short_tmp = tmp_path / "short_1s.mp4"
    real_cut(vod, 1.0, 2.2, short_tmp, lossless=False)
    target.write_bytes(short_tmp.read_bytes())
    db.update_archive_path(recs[0].id, "")
    rebuilt_c = archive_highlights(db, recs, cfg, lossless=True, overwrite=False)
    assert rebuilt_c == [target]
    assert len(cut_calls) == 3
    ok_c, reason_c = validate_video_clip(target, expected_duration_sec=7.0)
    assert ok_c, reason_c


@pytest.mark.slow
def test_issue3_forced_overwrite_failure_preserves_existing_valid_archive(tmp_path: Path, monkeypatch) -> None:
    """Issue #3 acceptance #3: when overwrite=True fails mid-slice, the previously valid
    complete archive remains untouched and playable."""
    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(tmp_path / "issue3_overwrite.db")
    vod = _generate_test_video(tmp_path / "match.mp4", duration_sec=10.0)
    recs = _seed_highlight(db, vod, start=1.0, end=7.0)

    first = archive_highlights(db, recs, cfg, lossless=True)
    target = first[0]
    original_bytes = target.read_bytes()
    assert validate_video_clip(target, expected_duration_sec=6.0)[0] is True

    real_run_cmd = ffmpeg_utils._run_cmd

    def failing_run_cmd(cmd: list[str], capture_output: bool = True):
        if cmd and cmd[0] == "ffmpeg":
            # Write broken partial data into the staging path and fail
            Path(cmd[-1]).write_bytes(b"broken_overwrite_attempt")
            raise RuntimeError("FFmpeg overwrite failed")
        return real_run_cmd(cmd, capture_output=capture_output)

    monkeypatch.setattr(ffmpeg_utils, "_run_cmd", failing_run_cmd)

    with pytest.raises(RuntimeError, match="FFmpeg overwrite failed"):
        archive_highlights(db, recs, cfg, lossless=True, overwrite=True)

    # Original complete file is untouched byte-for-byte and still valid
    assert target.exists()
    assert target.read_bytes() == original_bytes
    assert validate_video_clip(target, expected_duration_sec=6.0)[0] is True
    # Staging temp file was cleaned up
    assert list(target.parent.glob(".*.tmp_*.mp4")) == []


def test_d4_pagination_order_uses_unique_key_tiebreaker(tmp_path: Path) -> None:
    """D4: multiple assets sharing identical video_id, score, and peak_moment_sec paginate
    deterministically with zero duplicates or skipped rows across all sort modes."""
    db = HighlightDatabase(tmp_path / "tiebreak.db")
    vod = tmp_path / "vod.mp4"
    vod.write_bytes(b"vod")
    vid = db.upsert_video(
        file_path=vod,
        file_hash=compute_fast_file_hash(vod),
        duration_sec=60.0,
        width=1920,
        height=1080,
        fps=60.0,
    )
    keys = [f"{vid}:kill:10.000", f"{vid}:manual:10.000", f"{vid}:scene:10.000:8.000:14.000"]
    with db._connect() as conn:
        for idx, k in enumerate(keys):
            kind = k.split(":")[1]
            upsert_review_asset_row(
                conn,
                {
                    "key": k,
                    "video_id": vid,
                    "kind": kind,
                    "source_kind": "window",
                    "window_id": None,
                    "is_valid_scene": kind == "scene",
                    "recommended": kind == "scene",
                    "uncertain": False,
                    "confirmed": False,
                    "needs_match": False,
                    "trimmed": False,
                    "status": "new",
                    "conflict": False,
                    "anchor": [kind, 10.0],
                    "record": {
                        "source_video": str(vod),
                        "video_name": vod.name,
                        "start_sec": 8.0,
                        "end_sec": 14.0,
                        "peak_moment_sec": 10.0,
                        "duration_sec": 6.0,
                        "score": 8.0,
                        "category": "一梭子锁死",
                        "knock_count": 1,
                        "headshot_count": 0,
                        "is_squad_wipe": False,
                        "is_clutch": False,
                        "is_shield_swap": False,
                        "has_movement_tech": False,
                        "legend": "未知",
                        "weapons": ["R-99"],
                        "tags": [],
                        "hook_caption": f"asset-{idx}",
                        "reason": "",
                        "kills": [],
                    },
                },
            )
    lib = ReviewLibrary(db)
    for sort_mode in ("time", "score", "aim", "clutch"):
        seen: list[str] = []
        for page in range(1, 4):
            res = lib.query_assets(sort=sort_mode, page=page, page_size=1)
            assert len(res["items"]) == 1
            seen.append(res["items"][0]["key"])
        assert seen == sorted(keys), f"Non-deterministic order for sort={sort_mode}: {seen}"


def test_d5_revise_annotation_optimistic_lock_and_js_request_generations(tmp_path: Path) -> None:
    """D5: revise_annotation rejects stale expected_revision while remaining backward-compatible,
    and review.js discards out-of-order loadAssets / loadVideoContext responses."""
    db = HighlightDatabase(tmp_path / "optlock.db")
    vod = tmp_path / "vod.mp4"
    vod.write_bytes(b"vod")
    vid = db.upsert_video(
        file_path=vod,
        file_hash=compute_fast_file_hash(vod),
        duration_sec=30.0,
        width=640,
        height=360,
        fps=30.0,
    )
    lib = ReviewLibrary(db)
    ann = lib.annotate(
        {
            "video_id": vid,
            "source_time": 10.0,
            "start": 8.0,
            "peak": 10.0,
            "end": 12.0,
            "case_type": "missed_player_kill",
            "expected_attribution": "player",
            "expected_event_type": "knock",
            "note": "v1",
        }
    )
    assert ann["revision"] == 1

    # Matching expected_revision succeeds
    v2 = lib.revise_annotation(ann["id"], {"note": "v2", "expected_revision": 1})
    assert v2["revision"] == 2
    assert v2["note"] == "v2"

    # Stale expected_revision fails cleanly without overwriting v2
    with pytest.raises(ValueError, match="已被其他会话更新"):
        lib.revise_annotation(ann["id"], {"note": "stale_overwrite", "expected_revision": 1})
    assert lib.list_annotations(video_id=vid)[0]["note"] == "v2"

    # Omitting expected_revision stays backward-compatible
    v3 = lib.revise_annotation(ann["id"], {"note": "v3"})
    assert v3["revision"] == 3

    # Verify review.js loadAssets and loadVideoContext ignore stale out-of-order responses
    node_bin = require_node()
    js_src = read_review_js()
    load_assets_fn = extract_js_function(js_src, "loadAssets")
    load_ctx_fn = extract_js_function(js_src, "loadVideoContext")
    script = (
        """
let PAGE_SIZE = 50, assetsReqSeq = 0, videoCtxReqSeq = 0;
let pageData = null, visible = [], windows = [], annotations = [], selected = null, editing = null, annDraft = null;
const el = () => ({ value: "all" });
const renderQueue = () => {}, renderButtons = () => {}, renderWindows = () => {}, renderAnnotations = () => {}, renderVodTimeline = () => {};
const closeAnnotatePanel = () => {};
const resolvers = {};
function apiGet(path) {
  return new Promise((resolve) => { resolvers[path] = resolve; });
}
"""
        + load_assets_fn
        + "\n"
        + load_ctx_fn
        + """
(async () => {
  const p1 = loadAssets(1);
  const p2 = loadAssets(2);
  // Resolve page 2 FIRST, then stale page 1 arrives LATE
  const keys = Object.keys(resolvers);
  resolvers[keys[1]]({ items: [{ key: "fresh_p2" }], page: 2 });
  await p2;
  resolvers[keys[0]]({ items: [{ key: "stale_p1" }], page: 1 });
  await p1;

  const c1 = loadVideoContext(1);
  const c2 = loadVideoContext(2);
  resolvers["/api/windows?video_id=2"]({ windows: [{ id: 20 }] });
  resolvers["/api/annotations?video_id=2"]({ annotations: [{ id: 200 }] });
  await c2;
  resolvers["/api/windows?video_id=1"]({ windows: [{ id: 10 }] });
  resolvers["/api/annotations?video_id=1"]({ annotations: [{ id: 100 }] });
  await c1;

  console.log(JSON.stringify({ visible, windows, annotations }));
})();
"""
    )
    out = subprocess.check_output([node_bin, "-e", script], text=True, encoding="utf-8")
    res = json.loads(out)
    assert res["visible"] == [{"key": "fresh_p2"}]
    assert res["windows"] == [{"id": 20}]
    assert res["annotations"] == [{"id": 200}]


def test_d6_review_server_handles_overflow_and_db_busy_cleanly(tmp_path: Path, monkeypatch) -> None:
    """D6: review_server returns JSON 400 on OverflowError and JSON 503 on sqlite3.OperationalError."""
    db = HighlightDatabase(tmp_path / "errors.db")
    lib = ReviewLibrary(db)
    srv = make_server(lib, port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        # 1) Huge integer causing SQLite OverflowError -> HTTP 400 JSON
        with pytest.raises(HTTPError) as err_overflow:
            urlopen(Request(base + "/api/assets?video_id=999999999999999999999999999"))
        assert err_overflow.value.code == 400
        payload_400 = json.loads(err_overflow.value.read().decode("utf-8"))
        assert "error" in payload_400

        # 2) Simulated SQLite lock contention on GET & POST -> HTTP 503 JSON
        monkeypatch.setattr(lib, "query_assets", lambda **kw: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")))
        with pytest.raises(HTTPError) as err_get_busy:
            urlopen(Request(base + "/api/assets"))
        assert err_get_busy.value.code == 503
        assert "正忙" in json.loads(err_get_busy.value.read().decode("utf-8"))["error"]

        monkeypatch.setattr(lib, "annotate", lambda data: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")))
        req = Request(
            base + "/api/annotate",
            data=b'{"video_id":1}',
            headers={"Origin": base, "Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as err_post_busy:
            urlopen(req)
        assert err_post_busy.value.code == 503
        assert "正忙" in json.loads(err_post_busy.value.read().decode("utf-8"))["error"]
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.slow
def test_astra_p1_montage_too_short_despite_zero_exit_preserves_existing_file(
    tmp_path: Path, monkeypatch
) -> None:
    """Astra P1: if final montage FFmpeg exits 0 with a noticeably shortened clip,
    validation rejects the staging file and preserves the previously finished montage."""
    cfg = AppConfig(base_dir=tmp_path)
    cfg.export.video_encoder = "libx264"
    vod = _generate_test_video(tmp_path / "src.mp4", duration_sec=12.0)

    out_path = tmp_path / "final_montage.mp4"
    _generate_test_video(out_path, duration_sec=8.0)
    original_bytes = out_path.read_bytes()
    assert validate_video_clip(out_path, expected_duration_sec=8.0)[0] is True

    short_valid_mp4 = _generate_test_video(tmp_path / "short_valid.mp4", duration_sec=1.5)
    recs = [
        HighlightRecord(
            id=1,
            source_video=str(vod),
            video_name=vod.name,
            start_sec=1.0,
            end_sec=5.0,
            peak_moment_sec=3.0,
            duration_sec=4.0,
            score=8.5,
            category="一梭子锁死",
            knock_count=1,
            hook_caption="片段1",
        ),
        HighlightRecord(
            id=2,
            source_video=str(vod),
            video_name=vod.name,
            start_sec=6.0,
            end_sec=10.0,
            peak_moment_sec=8.0,
            duration_sec=4.0,
            score=8.8,
            category="灭队_残局",
            knock_count=2,
            hook_caption="片段2",
        ),
    ]
    planned, _ = plan_timeline(recs, beat_grid=None, preserve_order=True)

    real_run_ffmpeg = export_ffmpeg._run_ffmpeg

    def silent_short_final_ffmpeg(cmd: list[str]) -> None:
        target = Path(cmd[-1])
        if target.parent == out_path.parent and ".tmp_" in target.name:
            # Simulate FFmpeg returning exit code 0 but writing only 1.5s instead of 8.0s
            target.write_bytes(short_valid_mp4.read_bytes())
            return
        real_run_ffmpeg(cmd)

    monkeypatch.setattr(export_ffmpeg, "_run_ffmpeg", silent_short_final_ffmpeg)

    with pytest.raises(RuntimeError, match="合集导出校验失败"):
        export_montage_mp4(
            planned,
            out_path,
            cfg,
            bgm_path=None,
            fps=30,
            add_captions=False,
        )

    assert out_path.read_bytes() == original_bytes
    assert validate_video_clip(out_path, expected_duration_sec=8.0)[0] is True
    assert list(out_path.parent.glob(".*.tmp_*.mp4")) == []


def test_astra_p2_cut_list_video_switch_clears_stale_context_and_loads_target() -> None:
    """Astra P2: clicking a cross-match cut-list item for video B immediately clears video A's
    windows/annotations while loading and populates video B's context once fetched."""
    node_bin = require_node()
    js_src = read_review_js()
    load_ctx_fn = extract_js_function(js_src, "loadVideoContext")
    sync_ctx_fn = extract_js_function(js_src, "syncVideoContext")
    render_cut_fn = extract_js_function(js_src, "renderCutList")

    script = (
        """
let activeVideo = 1, videoCtxReqSeq = 0, selected = "1:kill:5.000", editing = null, annDraft = null;
let windows = [{ id: 101, video_id: 1 }], annotations = [{ id: 201, video_id: 1 }];
const boot = { config: null };
const clicks = [];
const rendered = [];
const el = () => ({
  checked: false,
  replaceChildren: (...kids) => { rendered.push(kids); },
  append: (...kids) => { rendered.push(kids); },
});
const node = (tag, text) => ({ tag, text, append: (...c) => {} });
const btn = (text, run) => { clicks.push({ text, run }); return { text, run }; };
const proj = () => ({
  id: 9,
  revision: 3,
  items: [{
    video_id: 2,
    key: "2:scene:12.000:8.000:16.000",
    record: { start_sec: 8, peak_moment_sec: 12, end_sec: 16, duration_sec: 8, score: 8.5, category: "灭队", hook_caption: "B局灭队" },
  }],
});
const scoreTier = () => "A";
const videoName = (id) => "vod_" + id + ".mp4";
const sec = (v) => Number(v).toFixed(2);
const closeAnnotatePanel = () => { annDraft = null; };
const renderQueue = () => {};
const renderButtons = () => {};
const renderWindows = () => {};
const renderAnnotations = () => {};
const renderVodTimeline = () => {};
const renderExport = () => {};
const focusRecord = (_rec, id) => { activeVideo = id; };
const resolvers = {};
function apiGet(path) {
  return new Promise((resolve) => { resolvers[path] = resolve; });
}
"""
        + load_ctx_fn
        + "\n"
        + sync_ctx_fn
        + "\n"
        + render_cut_fn
        + """
(async () => {
  renderCutList();
  const itemClick = clicks[0].run();
  // Immediately after switching to video 2 (while HTTP fetch is still pending), video 1 context MUST be cleared!
  const midFlight = { activeVideo, windows: [...windows], annotations: [...annotations] };
  resolvers["/api/windows?video_id=2"]({ windows: [{ id: 102, video_id: 2 }] });
  resolvers["/api/annotations?video_id=2"]({ annotations: [{ id: 202, video_id: 2 }] });
  await itemClick;
  const afterLoad = { activeVideo, windows: [...windows], annotations: [...annotations] };
  console.log(JSON.stringify({ midFlight, afterLoad }));
})();
"""
    )
    out = subprocess.check_output([node_bin, "-e", script], text=True, encoding="utf-8")
    res = json.loads(out)
    assert res["midFlight"] == {"activeVideo": 2, "windows": [], "annotations": []}
    assert res["afterLoad"] == {
        "activeVideo": 2,
        "windows": [{"id": 102, "video_id": 2}],
        "annotations": [{"id": 202, "video_id": 2}],
    }


def test_astra_p2_undo_and_restore_enforce_expected_revision(tmp_path: Path) -> None:
    """Astra P2: annotate-undo and annotate-restore enforce expected_revision inside the same
    SQLite write transaction, and review.js annUndo sends expected_revision."""
    js_src = read_review_js()
    undo_snippet = js_src[js_src.index('click("annUndo"') : js_src.index("document.onkeydown")]
    assert "expected_revision" in undo_snippet
    assert "editingAnnRev" in undo_snippet

    db = HighlightDatabase(tmp_path / "undo_lock.db")
    vod = tmp_path / "vod.mp4"
    vod.write_bytes(b"vod")
    vid = db.upsert_video(
        file_path=vod,
        file_hash=compute_fast_file_hash(vod),
        duration_sec=30.0,
        width=640,
        height=360,
        fps=30.0,
    )
    lib = ReviewLibrary(db)
    ann = lib.annotate(
        {
            "video_id": vid,
            "source_time": 10.0,
            "start": 8.0,
            "peak": 10.0,
            "end": 12.0,
            "case_type": "missed_player_kill",
            "expected_attribution": "player",
            "expected_event_type": "knock",
            "note": "rev1",
        }
    )
    ann_id = ann["id"]

    srv = make_server(lib, port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{srv.server_port}"

    def post_json(path: str, body: dict) -> dict:
        req = Request(
            base + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Origin": base, "Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        # Tab A revises rev 1 -> rev 2
        rev2 = post_json("/api/annotate-revise", {"id": ann_id, "note": "rev2_from_tab_A", "expected_revision": 1})
        assert rev2["annotation"]["revision"] == 2

        # Tab B attempts stale undo from rev 1 -> MUST fail 400 and keep Tab A's active rev 2 intact!
        with pytest.raises(HTTPError) as err_undo:
            post_json("/api/annotate-undo", {"id": ann_id, "expected_revision": 1})
        assert err_undo.value.code == 400
        assert "已被其他会话更新" in json.loads(err_undo.value.read().decode("utf-8"))["error"]
        current_rows = lib.list_annotations(video_id=vid, include_inactive=True)
        assert current_rows[0]["active"] is True
        assert current_rows[0]["revision"] == 2
        assert current_rows[0]["note"] == "rev2_from_tab_A"

        # Matching expected_revision=2 succeeds -> active=False, revision=3
        undone = post_json("/api/annotate-undo", {"id": ann_id, "expected_revision": 2})
        assert undone["annotation"]["active"] is False
        assert undone["annotation"]["revision"] == 3

        # Stale restore with expected_revision=2 fails 400
        with pytest.raises(HTTPError) as err_restore:
            post_json("/api/annotate-restore", {"id": ann_id, "expected_revision": 2})
        assert err_restore.value.code == 400

        # Matching expected_revision=3 restores cleanly -> active=True, revision=4
        restored = post_json("/api/annotate-restore", {"id": ann_id, "expected_revision": 3})
        assert restored["annotation"]["active"] is True
        assert restored["annotation"]["revision"] == 4
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.slow
def test_audio_cannot_mask_truncated_video_in_archive_and_montage(
    tmp_path: Path, monkeypatch
) -> None:
    """P1: an MP4 with 1s video + 8s audio reports container duration ~8s and passes demux,
    but MUST fail video-stream duration validation in validate_video_clip, archive reuse, and montage export."""
    cfg = AppConfig(base_dir=tmp_path)
    cfg.export.video_encoder = "libx264"
    db = HighlightDatabase(tmp_path / "av_mismatch.db")
    vod = _generate_test_video(tmp_path / "full_12s.mp4", duration_sec=12.0)

    # Synthesize a real 1s-video + 8s-audio MP4 (container duration=8s, video stream=1s)
    short_vid_long_aud = tmp_path / "video1s_audio8s.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=30:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=8",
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
            str(short_vid_long_aud),
        ],
        check=True,
    )
    meta = probe_video(short_vid_long_aud)
    assert meta.duration_sec >= 7.5
    assert meta.video_duration_sec is not None
    assert meta.video_duration_sec == pytest.approx(1.0, abs=0.25)

    ok, reason = validate_video_clip(short_vid_long_aud, expected_duration_sec=8.0)
    assert ok is False
    assert "视频流片长过短" in reason

    # 1) Archive reuse must reject the 1s-video/8s-audio file and re-cut a complete ~8s clip
    recs = _seed_highlight(db, vod, start=1.0, end=9.0)
    first = archive_highlights(db, recs, cfg, lossless=True)
    target = first[0]
    target.write_bytes(short_vid_long_aud.read_bytes())
    db.update_archive_path(recs[0].id, "")

    rebuilt = archive_highlights(db, recs, cfg, lossless=True, overwrite=False)
    assert rebuilt == [target]
    rebuilt_meta = probe_video(target)
    assert rebuilt_meta.video_duration_sec is not None and rebuilt_meta.video_duration_sec >= 7.0
    assert validate_video_clip(target, expected_duration_sec=8.0)[0] is True

    # 2) Montage export must reject 1s-video/8s-audio staging output and preserve existing finished file
    out_montage = tmp_path / "finished_montage.mp4"
    _generate_test_video(out_montage, duration_sec=8.0)
    original_montage_bytes = out_montage.read_bytes()

    planned, _ = plan_timeline(recs, beat_grid=None, preserve_order=True)
    real_run_ffmpeg = export_ffmpeg._run_ffmpeg

    def fake_av_mismatch_final(cmd: list[str]) -> None:
        dest = Path(cmd[-1])
        if dest.parent == out_montage.parent and ".tmp_" in dest.name:
            dest.write_bytes(short_vid_long_aud.read_bytes())
            return
        real_run_ffmpeg(cmd)

    monkeypatch.setattr(export_ffmpeg, "_run_ffmpeg", fake_av_mismatch_final)
    with pytest.raises(RuntimeError, match="合集导出校验失败"):
        export_montage_mp4(planned, out_montage, cfg, bgm_path=None, fps=30, add_captions=False)

    assert out_montage.read_bytes() == original_montage_bytes
    assert validate_video_clip(out_montage, expected_duration_sec=8.0)[0] is True
    assert list(out_montage.parent.glob(".*.tmp_*.mp4")) == []


@pytest.mark.slow
def test_locked_target_overwrite_preserves_file_and_recovers_on_retry(
    tmp_path: Path, monkeypatch
) -> None:
    """Windows player lock / PermissionError on overwrite: preserves original valid archive,
    cleans up staging temp file, succeeds on transient unlock, and succeeds on retry after unlock."""
    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(tmp_path / "win_lock.db")
    vod = _generate_test_video(tmp_path / "match.mp4", duration_sec=10.0)
    recs = _seed_highlight(db, vod, start=1.0, end=7.0)

    target = archive_highlights(db, recs, cfg, lossless=True)[0]
    original_bytes = target.read_bytes()
    assert validate_video_clip(target, expected_duration_sec=6.0)[0] is True

    # 1) Persistent lock while overwriting -> clear PermissionError, original file untouched, no leftover tmp
    if sys.platform == "win32":
        # Real Windows OS-level file handle lock (just like VLC/PotPlayer/Explorer preview holding the MP4)
        with target.open("rb"):
            with pytest.raises(PermissionError, match="正被播放器或其他程序占用"):
                archive_highlights(db, recs, cfg, lossless=True, overwrite=True)
    else:
        with monkeypatch.context() as mp:
            mp.setattr(
                ffmpeg_utils,
                "replace_file_atomic",
                lambda s, d, **kw: (_ for _ in ()).throw(
                    PermissionError(f"目标文件正被播放器或其他程序占用，无法替换 ({d.name})")
                ),
            )
            with pytest.raises(PermissionError, match="正被播放器或其他程序占用"):
                archive_highlights(db, recs, cfg, lossless=True, overwrite=True)

    assert target.read_bytes() == original_bytes
    assert validate_video_clip(target, expected_duration_sec=6.0)[0] is True
    assert list(target.parent.glob(".*.tmp_*.mp4")) == []

    # 2) Once the player releases the lock, retry succeeds cleanly
    retried = archive_highlights(db, recs, cfg, lossless=True, overwrite=True)
    assert retried == [target]
    assert validate_video_clip(target, expected_duration_sec=6.0)[0] is True

    # 3) Transient lock released mid-retry succeeds without surfacing an error
    staging = tmp_path / ".transient.tmp_1.mp4"
    dest = tmp_path / "transient_target.mp4"
    dest.write_bytes(b"old")
    staging.write_bytes(b"new_ok")
    if sys.platform == "win32":
        fh = dest.open("rb")

        def release_soon() -> None:
            time.sleep(0.1)
            fh.close()

        releaser = threading.Thread(target=release_soon, daemon=True)
        releaser.start()
        try:
            replace_file_atomic(staging, dest, retries=5, delay_sec=0.08)
        finally:
            releaser.join(timeout=2.0)
            if not fh.closed:
                fh.close()
    else:
        calls = {"n": 0}
        real_replace = Path.replace

        def flaky_replace(self: Path, other: Path):
            calls["n"] += 1
            if calls["n"] == 1:
                raise PermissionError("transient lock")
            return real_replace(self, other)

        with monkeypatch.context() as mp:
            mp.setattr(Path, "replace", flaky_replace)
            replace_file_atomic(staging, dest, retries=3, delay_sec=0.01)

    assert dest.read_bytes() == b"new_ok"
    assert not staging.exists()
