"""Engineering checks for packaging metadata, module decoupling, review JS, and A-zone polish."""

from __future__ import annotations

import json
import re
import subprocess
import threading
from urllib.request import Request, urlopen

from conftest import REPO_ROOT, REVIEW_JS_PATH, read_review_html, require_node
from typer.testing import CliRunner

import apex_clipper
from apex_clipper import cli, database, hybrid_coarse, intervals, materials, scanner, schema
from apex_clipper.bad_cases import check_events_against_expected, replay_bad_cases_rules
from apex_clipper.database import HighlightDatabase
from apex_clipper.review import ReviewLibrary
from apex_clipper.review_server import make_server
from apex_clipper.schemas import FineScanResult, HudCheck, ObservedKill


def test_package_version_matches_pyproject() -> None:
    raw = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', raw, re.MULTILINE)
    assert m is not None
    assert apex_clipper.__version__ == m.group(1)


def test_core_modules_are_decoupled_and_reexports_preserved() -> None:
    assert hasattr(schema, "SCHEMA_SQL")
    assert hasattr(schema, "REVIEW_SCHEMA")
    assert materials.REVIEW_SCHEMA is schema.REVIEW_SCHEMA
    assert database.REVIEW_SCHEMA is schema.REVIEW_SCHEMA
    assert scanner.MergedInterval is intervals.MergedInterval
    assert scanner.merge_candidate_intervals is intervals.merge_candidate_intervals
    assert hybrid_coarse.MergedInterval is intervals.MergedInterval


def test_review_js_syntax_valid_and_served_by_http(tmp_path) -> None:
    html = read_review_html()
    assert '<script src="/review.js"></script>' in html
    assert "<script>" not in html

    node_bin = require_node()
    proc = subprocess.run([node_bin, "--check", str(REVIEW_JS_PATH)], capture_output=True, text=True)
    assert proc.returncode == 0, f"review.js syntax error: {proc.stderr}"

    db = HighlightDatabase(tmp_path / "ui.db")
    srv = make_server(ReviewLibrary(db), port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{srv.server_port}"
        with urlopen(Request(base + "/")) as r:
            assert r.status == 200
            body = r.read().decode("utf-8")
            assert '<script src="/review.js"></script>' in body
        with urlopen(Request(base + "/review.js")) as r:
            assert r.status == 200
            assert "javascript" in r.headers.get("Content-Type", "")
            js_body = r.read().decode("utf-8")
            assert "inferCandidateModelSpec" in js_body
    finally:
        srv.shutdown()
        srv.server_close()


def test_false_positive_uncertain_remaining_flags_and_cli_note(tmp_path) -> None:
    ev = {"event_time_sec": 12.0, "event_type": "knock", "attribution": "uncertain", "weapon": "R-99"}
    res = check_events_against_expected(
        [ev],
        {"case_type": "false_positive", "attribution": "none", "event_type": "none", "weapon": ""},
        12.0,
    )
    assert res["passed"] is False
    assert res["uncertain_remaining"] is True
    assert res["awaiting_manual"] is True

    raw = FineScanResult(
        hud_check=HudCheck(kills_before=0, kills_after=0, damage_before=0, damage_after=0, player_dealt_damage="no"),
        events=[ObservedKill(time="00:05.0", event_type="knock", attribution="player", weapon="R-99")],
        highlights=[],
    ).model_dump()
    bundle = {
        "cases": [
            {
                "case_id": 1,
                "video_name": "match.mp4",
                "window_range": {"start_sec": 7.0, "end_sec": 17.0},
                "source_range": {"start_sec": 10.0, "peak_sec": 12.0, "end_sec": 14.0},
                "human_expected": {
                    "case_type": "false_positive",
                    "attribution": "none",
                    "event_type": "none",
                    "weapon": "",
                },
                "raw_model_output": raw,
                "rule_output": {"events": [ev], "resolved_result": raw},
            }
        ]
    }
    report = replay_bad_cases_rules(bundle)
    assert report["results"][0]["uncertain_remaining"] is True
    assert report["results"][0]["awaiting_manual"] is True

    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    runner = CliRunner()
    result = runner.invoke(cli.app, ["replay-cases", str(cases_path), "--mode", "rules"])
    assert result.exit_code == 0
    assert "uncertain" in result.stdout
