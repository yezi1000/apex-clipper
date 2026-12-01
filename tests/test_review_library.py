import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from conftest import _FakeFilesAPI, _FakeInteractionsAPI, _generate_test_video
from typer.testing import CliRunner

from apex_clipper.bridge import import_fine_results
from apex_clipper.cli import app
from apex_clipper.config import AppConfig
from apex_clipper.database import HighlightDatabase
from apex_clipper.ffmpeg_utils import probe_video
from apex_clipper.review import ReviewLibrary
from apex_clipper.review_server import make_server


def import_video(tmp, db, cfg, video, peak=2):
    result = {
        "videos": [
            {
                "source_video": str(video),
                "intervals": [
                    {
                        "start_sec": 0,
                        "end_sec": 4,
                        "highlights": [],
                        "events": [
                            {
                                "time": str(peak),
                                "event_type": "knock",
                                "attribution": "player",
                                "weapon": "R-99",
                            },
                            {
                                "time": "3.9",
                                "event_type": "elimination",
                                "attribution": "uncertain",
                            },
                        ],
                    }
                ],
            }
        ]
    }
    path = tmp / "analysis.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    assert import_fine_results(path, cfg, db, min_score=10)["highlights_saved"] == 0


@pytest.mark.slow
def test_review_export_across_sources_and_rescan(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "export:\n  video_encoder: libx264\n  default_fps: 24\n", encoding="utf-8"
    )
    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(cfg.resolve_path(cfg.library.db_path))
    lib = ReviewLibrary(db)
    a = _generate_test_video(tmp_path / "a.mp4", 4)
    b = _generate_test_video(tmp_path / "b.mp4", 5)
    import_video(tmp_path, db, cfg, a)
    import_video(tmp_path, db, cfg, b)
    catalog = lib.catalog()
    assert len(catalog["assets"]) == 4
    assert sum(m["uncertain"] for m in catalog["assets"]) == 2
    event = next(
        m
        for m in catalog["assets"]
        if m["record"]["video_name"] == "a.mp4" and not m["uncertain"]
    )
    vid_b = next(v["id"] for v in catalog["videos"] if v["file_name"] == "b.mp4")
    manual = lib.change(
        "manual",
        {"video_id": vid_b, "start": 0.5, "peak": 1.2, "end": 2, "title": "补录"},
    )
    lib.change(
        "edit",
        {"key": event["key"], "start": 1, "peak": 2, "end": 2.8, "status": "star"},
    )
    project = lib.change("list", {"name": "两局"})

    def update(op, **kwargs):
        p = lib.catalog()["lists"][0]
        lib.change(op, dict(list_id=project, revision=p["revision"], **kwargs))

    update("append", key=event["key"])
    update("append", key=manual)
    update("move", index=1, to=0)
    update("trim", index=0, start=0.5, peak=1, end=1.5)
    assert (
        next(m for m in lib.catalog()["assets"] if m["key"] == manual)["record"][
            "end_sec"
        ]
        == 2
    )
    import_video(tmp_path, db, cfg, a, peak=2.25)
    rows = lib.catalog()["assets"]
    (star,) = [m for m in rows if m["status"] == "star"]
    assert not star.get("needs_match") and star["record"]["end_sec"] == 2.8
    assert len(rows) == 5
    # Ordered snapshots still point at the original times after analysis is replaced.
    records = ReviewLibrary(HighlightDatabase(db.db_path)).export_records(project)
    assert [r.video_name for r in records] == ["b.mp4", "a.mp4"]
    assert [r.duration_sec for r in records] == pytest.approx([1, 1.8])
    options = ["--config", str(config_path), "--cut-list", str(project)]
    runner = CliRunner()
    mp4 = tmp_path / "mix.mp4"
    res = runner.invoke(
        app, ["export-mp4", *options, "--output", str(mp4), "--no-captions"]
    )
    assert res.exit_code == 0, res.exception
    assert probe_video(mp4).duration_sec == pytest.approx(2.8, abs=0.15)
    res = runner.invoke(
        app,
        ["export-jy", *options, "--draft-root", str(tmp_path), "--name", "review-test"],
    )
    assert res.exit_code == 0, res.exception
    draft = json.loads(
        (tmp_path / "review-test" / "draft_content.json").read_text(encoding="utf-8")
    )
    segments = next(t["segments"] for t in draft["tracks"] if t["type"] == "video")
    assert [s["source_timerange"]["start"] for s in segments] == [500000, 1000000]
    assert [s["source_timerange"]["duration"] for s in segments] == [1000000, 1800000]
    a.write_bytes(b"changed recording")
    with pytest.raises(ValueError, match="原录像"):
        lib.export_records(project)


@pytest.mark.slow
def test_local_review_http(tmp_path):
    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(tmp_path / "test.db")
    source = _generate_test_video(tmp_path / "match.mp4", 4)
    import_video(tmp_path, db, cfg, source)
    with make_server(ReviewLibrary(db)) as server:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            assert "审片台" in urlopen(base).read().decode()
            state = json.load(urlopen(base + "/api/state"))
            assert len(state["assets"]) == 2
            media = base + "/media/" + str(state["videos"][0]["id"])
            with urlopen(Request(media, headers={"Range": "bytes=1-31"})) as response:
                assert (
                    response.status == 206
                    and response.read() == source.read_bytes()[1:32]
                )
            with pytest.raises(HTTPError) as error:
                urlopen(Request(base + "/api/list", data=b'{"name":"bad"}'))
            assert error.value.code == 403
        finally:
            server.shutdown()
            t.join()


@pytest.mark.slow
def test_separate_scanning_stages(tmp_path):
    from types import SimpleNamespace

    from apex_clipper.gemini_client import GeminiVideoAnalyzer
    from apex_clipper.scanner import ApexMatchScanner

    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(tmp_path / "stages.db")
    interactions = _FakeInteractionsAPI()
    cli = SimpleNamespace(files=_FakeFilesAPI(), interactions=interactions)
    scanner = ApexMatchScanner(cfg, db, GeminiVideoAnalyzer(cfg, client=cli))
    source = _generate_test_video(tmp_path / "match.mp4", 16)
    scanner.scan_video(source, stage="coarse")
    lib = ReviewLibrary(db)
    (first,) = lib.catalog()["windows"]
    assert first["pending"] and len(interactions.calls) == 1
    lib.change(
        "window", {"video_id": first["video_id"], "start": 1, "peak": 3, "end": 5}
    )
    scanner.scan_video(source, stage="fine", window_ids={first["id"]})
    assert len(interactions.calls) == 2
    assert sum(w["pending"] for w in lib.catalog()["windows"]) == 1
    scanner.scan_video(source, stage="fine")
    assert len(interactions.calls) == 3
    assert scanner.scan_video(source).skipped


@pytest.mark.slow
def test_ambiguous_rescan_keeps_original_edit_and_snapshot(tmp_path):
    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(tmp_path / "review.db")
    source = _generate_test_video(tmp_path / "round.mp4", 4)
    import_video(tmp_path, db, cfg, source)
    library = ReviewLibrary(db)
    original = next(m for m in library.catalog()["assets"] if not m["uncertain"])
    library.change(
        "edit",
        {
            "key": original["key"],
            "start": 0.2,
            "end": 3.2,
            "peak": 1.9,
            "status": "star",
        },
    )
    project = library.change("list", {"name": "keepers"})
    library.change(
        "append", {"list_id": project, "revision": 0, "key": original["key"]}
    )
    changed = {
        "videos": [
            {
                "source_video": str(source),
                "intervals": [
                    {
                        "start_sec": 0,
                        "end_sec": 4,
                        "events": [
                            {
                                "time": "1.8",
                                "event_type": "knock",
                                "attribution": "player",
                            },
                            {
                                "time": "2.3",
                                "event_type": "knock",
                                "attribution": "player",
                            },
                        ],
                    }
                ],
            }
        ]
    }
    path = tmp_path / "repeat.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    import_fine_results(path, cfg, db)
    assets = library.catalog()["assets"]
    assert len(assets) == 3
    old = next(m for m in assets if m.get("needs_match"))
    target = next(m for m in assets if m["record"]["peak_moment_sec"] == 1.8)
    library.change("relink", {"key": old["key"], "target": target["key"]})
    assert len(library.catalog()["assets"]) == 2
    assert library.export_records(project)[0].peak_moment_sec == 1.9
