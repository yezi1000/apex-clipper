import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from apex_clipper.bad_cases import check_events_against_expected, export_bad_cases, prepare_replay_manifest
from apex_clipper.config import AppConfig
from apex_clipper.database import HighlightDatabase
from apex_clipper.ffmpeg_utils import compute_fast_file_hash
from apex_clipper.gemini_client import GeminiVideoAnalyzer
from apex_clipper.materials import save_analysis, windows_for
from apex_clipper.pricing import TokenUsage
from apex_clipper.review import ReviewLibrary
from apex_clipper.scanner import ApexMatchScanner
from apex_clipper.schemas import FineScanResult
from test_scanner_mock import _FakeFilesAPI, _generate_test_video


def register(db, video, duration):
    return db.upsert_video(file_path=video, file_hash=compute_fast_file_hash(video),
                           duration_sec=duration, width=320, height=180, fps=10)


def detection(weapon="CAR"):
    return FineScanResult.model_validate({
        "events": [{"time": "00:04.0", "event_type": "knock", "attribution": "player", "weapon": weapon}],
        "highlights": [],
    })


def test_revised_annotation_exports_the_new_window_and_preserves_the_original(tmp_path):
    db = HighlightDatabase(tmp_path / "review.db")
    video = tmp_path / "vod.mp4"
    video.write_bytes(b"vod")
    vid = register(db, video, 30)
    save_analysis(db, vid, 0, 8, detection(), hint="first", model="model-A")
    save_analysis(db, vid, 12, 20, detection("R-99"), hint="second", model="model-B")
    lib = ReviewLibrary(db)
    key = lib.query_assets()["items"][0]["key"]
    ann = lib.annotate({"video_id": vid, "asset_key": key, "peak": 4, "case_type": "wrong_weapon"})
    lib.revise_annotation(ann["id"], {"case_type": "missed_player_kill", "start": 14, "peak": 16, "end": 18})
    case = export_bad_cases(db, tmp_path / "cases.json")["cases"][0]
    assert case["human_expected"]["is_missed"] and not case["asset_key"]
    assert case["original_judgment"] is None
    assert case["window_range"] == {"start_sec": 12, "end_sec": 20, "hint": "second"}
    assert case["raw_model_output"]["events"][0]["weapon"] == "R-99"
    original = lib.get_annotation_history(ann["id"])[0]["snapshot"]
    assert original["raw_model_output"]["events"][0]["weapon"] == "CAR"
    assert original["model_judgment"]["asset_key"] == key
    lib.revise_annotation(ann["id"], {"start": 22, "peak": 24, "end": 26})
    saved = lib.list_annotations(include_raw=True)[0]
    assert saved["window_id"] is None and saved["raw_model_output"] is None
    assert saved["source_time_sec"] == 24


def test_bridge_groups_shared_window_and_evaluation_matches_expected_event(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"offline proxy")
    base = {"clip_path": str(video), "clip_hash": compute_fast_file_hash(video), "video_name": "match",
            "clip_range": {"start_sec": 8, "end_sec": 14}}
    bundle = {"cases": [dict(base, case_id=i) for i in (3, 5)]}
    manifest = prepare_replay_manifest(bundle, AppConfig(base_dir=tmp_path), tmp_path / "replay.json")
    assert len(manifest["tasks"]) == 1
    assert manifest["tasks"][0]["case_ids"] == [3, 5]
    events = [{"attribution": "player", "event_time_sec": 10, "event_type": "knock"},
              {"attribution": "player", "event_time_sec": 10.5, "event_type": "elimination"}]
    result = check_events_against_expected(events, {"attribution": "player", "event_type": "elimination"}, 10.1)
    assert result["passed"] and result["matched_event"] == events[1]


def test_opening_an_existing_library_repairs_stale_missed_annotation_once(tmp_path):
    path = tmp_path / "legacy.db"
    db = HighlightDatabase(path)
    video = tmp_path / "match.mp4"
    video.write_bytes(b"recording")
    vid = register(db, video, 30)
    save_analysis(db, vid, 0, 8, detection(), hint="first")
    save_analysis(db, vid, 12, 20, detection("R-99"), hint="second")
    lib = ReviewLibrary(db)
    key = lib.query_assets()["items"][0]["key"]
    ann = lib.annotate({"video_id": vid, "asset_key": key, "peak": 4, "case_type": "wrong_weapon"})
    lib.revise_annotation(ann["id"], {"note": "revised"})
    with db._connect() as conn:
        conn.execute("DELETE FROM schema_meta WHERE key='missed_annotation_evidence_v1'")
        conn.execute("""UPDATE review_annotations SET case_type='missed_player_kill',
                     start_sec=14, peak_sec=16, end_sec=18 WHERE id=?""", (ann["id"],))
    for _ in range(2):
        reopened = ReviewLibrary(HighlightDatabase(path))
        saved = reopened.list_annotations(include_raw=True)[0]
        assert saved["is_missed"] and not saved["asset_key"]
        assert saved["window_hint"] == "second" and saved["revision"] == 3
        assert saved["raw_model_output"]["events"][0]["weapon"] == "R-99"
        assert reopened.get_annotation_history(saved["id"])[-1]["action"] == "repair"


def test_no_kill_scene_cannot_pass_with_a_player_knock():
    scene = {"start_sec": 8, "end_sec": 12, "peak_moment_sec": 10, "knock_count": 1}
    expected = {"case_type": "confirm_correct", "attribution": "player", "event_type": "none"}
    knock = {"attribution": "player", "event_time_sec": 10, "event_type": "knock"}
    assert check_events_against_expected([knock], expected, 10, highlights=[scene])["passed"] is False
    assert check_events_against_expected([], expected, 10, highlights=[scene])["passed"] is False
    assert check_events_against_expected([], expected, 10, highlights=[dict(scene, knock_count=0)])["passed"]


@pytest.mark.parametrize("first_poll, count", [(TimeoutError(), 1), ("FAILED", 2)])
def test_processing_upload_is_counted_and_reused_until_invalid(tmp_path, monkeypatch, first_poll, count):
    files = _FakeFilesAPI()
    upload = files.upload

    def processing(**kwargs):
        obj = upload(**kwargs)
        obj.state.name = "PROCESSING"
        return obj

    polls = [first_poll, "ACTIVE"]

    def get(*, name):
        state = polls.pop(0)
        if isinstance(state, Exception):
            raise state
        return SimpleNamespace(state=state)

    files.upload = processing
    files.get = get
    analyzer = GeminiVideoAnalyzer(AppConfig(base_dir=tmp_path), client=SimpleNamespace(files=files))
    monkeypatch.setattr("apex_clipper.gemini_client.time.sleep", lambda _: None)
    monkeypatch.setattr(analyzer, "run_inference", Mock(return_value=(
        SimpleNamespace(output_text=detection().model_dump_json()), TokenUsage(model="mock"))))
    proxy = tmp_path / "proxy.mp4"
    proxy.write_bytes(b"four")
    transfers = []
    analyzer.analyze_video_with_usage(proxy, "", "", FineScanResult, model="mock",
                                      on_upload=lambda obj, dup, reason: transfers.append((obj.file_size_bytes, dup)))
    assert transfers == [(4, i > 0) for i in range(count)]
    assert len(files.uploaded) == count
    assert files.deleted == [f"files/fake_{i}" for i in range(count)]


def test_forced_fine_retry_only_marks_target_pending(tmp_path):
    db = HighlightDatabase(tmp_path / "scan.db")
    video = _generate_test_video(tmp_path / "match.mp4", duration_sec=16)
    vid = register(db, video, 16)
    for start in (0, 8):
        save_analysis(db, vid, start, start + 8, detection())
    db.add_highlights(vid, [], replace=True)
    selected = windows_for(db, vid)[0]["id"]
    analyzer = Mock()
    analyzer.analyze_video_with_usage.side_effect = [RuntimeError("offline"), (detection(), TokenUsage(model="mock"))]
    scanner = ApexMatchScanner(AppConfig(base_dir=tmp_path), db, analyzer=analyzer)
    with pytest.raises(ValueError):
        scanner.scan_video(video, force=True, stage="fine", window_ids={selected, -1})
    assert db.get_scanned_video(compute_fast_file_hash(video))
    with pytest.raises(RuntimeError, match="offline"):
        scanner.scan_video(video, force=True, stage="fine", window_ids={selected})
    assert [w["pending"] for w in windows_for(db, vid)] == [1, 0]
    scanner.scan_video(video, stage="fine")
    assert [w["pending"] for w in windows_for(db, vid)] == [0, 0]
    assert analyzer.analyze_video_with_usage.call_count == 2


def test_fresh_independent_windows_only_write_their_own_assets(tmp_path, monkeypatch):
    db = HighlightDatabase(tmp_path / "index.db")
    video = tmp_path / "vod.mp4"
    video.write_bytes(b"vod")
    vid = register(db, video, 800)
    statements = []
    connect = db._connect

    @contextmanager
    def traced():
        with connect() as conn:
            conn.set_trace_callback(lambda sql: statements.append(sql) if
                                    sql.startswith("INSERT OR REPLACE INTO review_assets(") else None)
            yield conn

    monkeypatch.setattr(db, "_connect", traced)
    for start in range(0, 800, 10):
        save_analysis(db, vid, start, start + 8, detection())
    assert len(statements) == 80
    assert ReviewLibrary(db).query_assets()["total"] == 80


def test_rejecting_a_page_advances_to_the_first_asset_on_the_next_page():
    html = (Path(__file__).parents[1] / "src/apex_clipper/review.html").read_text(encoding="utf-8")
    handlers = html[html.index("function assetMatchesCurrentFilter"):html.index('click("star"')]
    script = handlers + """
    let rows = Array.from({length: 51}, (_, i) => ({key: i+1, status: "new"}));
    let pageData, visible, selected=1, last;
    const el = () => ({value: "all"});
    const current = () => visible.find(x => x.key === selected);
    const renderButtons = () => {};
    const select = async x => {selected=x.key};
    const apiPost = async (_, body) => {
      rows = rows.filter(x => x.key !== body.key);
      return {asset: body};
    };
    async function loadAssets(page) {
      visible = rows.slice((page-1)*50, page*50);
      pageData = {page, page_size: 50, filtered: rows.length, has_more: page*50 < rows.length};
    }
    (async () => {
      await loadAssets(1);
      for (let i=0; i<50; i++) await setStatus("rejected", true);
      console.log(JSON.stringify([selected, pageData.filtered, visible.length]));
    })();
    """
    assert json.loads(subprocess.check_output(["node", "-e", script], text=True)) == [51, 1, 1]
