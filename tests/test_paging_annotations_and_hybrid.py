"""Acceptance tests for TODO #3 (100 videos / 2,000 assets paging & incremental updates),
TODO #4 (in-player annotations, 0-candidate missed kill, export & rule/window replay),
and TODO #2.2 (hybrid coarse proposer & cloud-vs-hybrid A/B evaluation harness)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request, urlopen

import pytest
from test_scanner_mock import _FakeFilesAPI, _generate_test_video
from typer.testing import CliRunner

from apex_clipper.attribution import AttributionEvaluation, evaluate_fine_result
from apex_clipper.bad_cases import (
    diagnose_case_stage,
    export_bad_cases,
    prepare_replay_manifest,
    replay_bad_cases_rules,
    replay_bad_cases_windows,
)
from apex_clipper.bridge import import_fine_results
from apex_clipper.cli import app
from apex_clipper.config import AppConfig
from apex_clipper.database import HighlightDatabase
from apex_clipper.gemini_client import GeminiVideoAnalyzer
from apex_clipper.hybrid_coarse import (
    compare_coarse_strategies,
    evaluate_strategy_metrics,
    propose_hybrid_candidates,
)
from apex_clipper.materials import upsert_review_asset_row
from apex_clipper.review import ReviewLibrary
from apex_clipper.review_server import make_server
from apex_clipper.scanner import ApexMatchScanner
from apex_clipper.schemas import FineHighlight, FineKillEvent, FineScanResult, HudCheck, ObservedKill


def _http_get_json(url: str) -> tuple[dict, int]:
    with urlopen(url) as resp:
        raw = resp.read()
        return json.loads(raw.decode("utf-8")), len(raw)


def _http_post_json(base: str, path: str, payload: dict) -> tuple[dict, int]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = Request(
        base + path,
        data=body,
        headers={"Content-Type": "application/json", "Origin": base},
        method="POST",
    )
    with urlopen(req) as resp:
        raw = resp.read()
        return json.loads(raw.decode("utf-8")), len(raw)


def test_review_desk_100_videos_2000_assets_paging_and_incremental_updates(tmp_path: Path) -> None:
    """TODO #3 acceptance: 100 matches, 2,000 assets; fast SQLite paging/sort/star/cut-list without full transfer."""
    db = HighlightDatabase(tmp_path / "bench_2000.db")
    weapons_cycle = ["R-99", "CAR", "克雷贝尔", "平行步枪", "和平捍卫者"]

    # Seed 100 videos x 20 assets = 2,000 materialized assets directly in SQLite
    with db._connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        for v_idx in range(1, 101):
            fp = str((tmp_path / f"match_{v_idx:03d}.mp4").resolve())
            conn.execute(
                """
                INSERT INTO source_videos(
                    id, file_path, file_name, file_hash, duration_sec, width, height, fps,
                    scanned_at, highlight_count, scan_complete
                ) VALUES (?, ?, ?, ?, 1200.0, 1920, 1080, 60.0, '2026-11-29 12:00:00', 10, 1)
                """,
                (v_idx, fp, f"match_{v_idx:03d}.mp4", f"hash_{v_idx:03d}",),
            )
            for a_idx in range(20):
                kind = "scene" if a_idx % 2 == 0 else "kill"
                peak = 30.0 + a_idx * 45.0
                start = peak - 4.0
                end = peak + 3.0
                wep = weapons_cycle[(v_idx + a_idx) % len(weapons_cycle)]
                score = round(5.5 + ((v_idx * 7 + a_idx * 3) % 45) / 10.0, 1) if kind == "scene" else 0.0
                uncertain = kind == "kill" and (a_idx % 5 == 0)
                rec = {
                    "id": None,
                    "video_id": v_idx,
                    "source_video": fp,
                    "video_name": f"match_{v_idx:03d}.mp4",
                    "start_sec": start,
                    "end_sec": end,
                    "peak_moment_sec": peak,
                    "duration_sec": end - start,
                    "score": score,
                    "category": "灭队_残局" if score >= 8.5 else "常规击杀",
                    "knock_count": 3 if score >= 8.5 else 1,
                    "headshot_count": 1 if a_idx % 4 == 0 else 0,
                    "is_squad_wipe": score >= 8.5,
                    "is_clutch": score >= 9.0,
                    "is_shield_swap": a_idx % 6 == 0,
                    "has_movement_tech": False,
                    "legend": "地平线",
                    "weapons": [wep],
                    "tags": ["一梭子"] if a_idx % 3 == 0 else [],
                    "hook_caption": f"局{v_idx} {wep} 高光 #{a_idx}",
                    "reason": "测试素材",
                    "kills": [],
                    "archive_path": "",
                    "created_at": "",
                }
                key = (
                    f"{v_idx}:scene:{peak:.3f}:{start:.3f}:{end:.3f}"
                    if kind == "scene"
                    else f"{v_idx}:kill:{peak:.3f}"
                )
                upsert_review_asset_row(
                    conn,
                    {
                        "key": key,
                        "video_id": v_idx,
                        "kind": kind,
                        "source_kind": "window",
                        "window_id": None,
                        "is_valid_scene": kind == "scene",
                        "record": rec,
                        "uncertain": uncertain,
                        "recommended": kind == "scene" and score >= 5.5,
                        "status": "new",
                    },
                )
        conn.execute("INSERT OR REPLACE INTO schema_meta VALUES ('review_assets_v1', '1')")

    lib = ReviewLibrary(db)
    with make_server(lib) as server:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            # Measure full legacy /api/state baseline size vs on-demand bootstrap + page 1
            _, full_state_bytes = _http_get_json(base + "/api/state")
            boot_data, boot_bytes = _http_get_json(base + "/api/bootstrap")
            t0 = time.perf_counter()
            page1, page1_bytes = _http_get_json(base + "/api/assets?page=1&page_size=50&sort=score")
            sort_ms = (time.perf_counter() - t0) * 1000.0

            assert len(boot_data["videos"]) == 100
            assert "克雷贝尔" in boot_data["weapons"]
            assert len(page1["items"]) == 50
            assert page1["total"] == 2000
            assert page1["filtered"] == 2000
            assert page1["has_more"] is True
            # First-screen payload must be a small fraction of full 2,000-asset transfer
            assert (boot_bytes + page1_bytes) < full_state_bytes * 0.15
            assert sort_ms < 500.0
            # Verify SQLite descending score ordering
            scores = [a["record"]["score"] for a in page1["items"]]
            assert scores == sorted(scores, reverse=True)

            # Page flip fetches only page 2 (no full-library transfer)
            page2, page2_bytes = _http_get_json(base + "/api/assets?page=2&page_size=50&sort=score")
            assert len(page2["items"]) == 50
            assert page2["items"][0]["key"] != page1["items"][0]["key"]
            assert page2_bytes < full_state_bytes * 0.08

            # Weapon + video SQLite filtering
            kraber_v1, _ = _http_get_json(base + "/api/assets?video_id=1&weapon=%E5%85%8B%E9%9B%B7%E8%B4%9D%E5%B0%94")
            assert kraber_v1["filtered"] > 0
            assert all(a["video_id"] == 1 and "克雷贝尔" in a["record"]["weapons"] for a in kraber_v1["items"])

            # Starring updates ONLY that single asset (tiny response, fast latency)
            target = page1["items"][0]
            t1 = time.perf_counter()
            star_res, star_bytes = _http_post_json(
                base,
                "/api/edit",
                {
                    "key": target["key"],
                    "status": "star",
                    "start": target["record"]["start_sec"] + 0.5,
                    "peak": target["record"]["peak_moment_sec"],
                    "end": target["record"]["end_sec"] - 0.5,
                },
            )
            star_ms = (time.perf_counter() - t1) * 1000.0
            assert star_res["asset"]["status"] == "star"
            assert star_bytes < 4096
            assert star_ms < 250.0

            # Cut list create, append, move -> refreshes ONLY that single cut list
            created, _ = _http_post_json(base, "/api/list", {"name": "百局精选"})
            lid = created["value"]
            a1, a2 = page1["items"][0], page1["items"][1]
            r1, _ = _http_post_json(base, "/api/append", {"list_id": lid, "revision": 0, "key": a1["key"]})
            r2, _ = _http_post_json(base, "/api/append", {"list_id": lid, "revision": r1["list"]["revision"], "key": a2["key"]})
            moved, move_bytes = _http_post_json(
                base,
                "/api/move",
                {"list_id": lid, "revision": r2["list"]["revision"], "index": 1, "to": 0},
            )
            assert move_bytes < 8192
            assert [it["key"] for it in moved["list"]["items"]] == [a2["key"], a1["key"]]
        finally:
            server.shutdown()
            t.join()

    # Re-open from scratch and verify star, trim, and cut-list order persisted identically
    reopened = ReviewLibrary(HighlightDatabase(db.db_path))
    reloaded_asset = reopened.get_asset(target["key"])
    assert reloaded_asset["status"] == "star"
    assert reloaded_asset["record"]["start_sec"] == pytest.approx(target["record"]["start_sec"] + 0.5)
    reloaded_list = reopened.get_cut_list(lid)
    assert [it["key"] for it in reloaded_list["items"]] == [a2["key"], a1["key"]]


def test_in_player_annotations_zero_candidate_missed_and_replay(tmp_path: Path, monkeypatch) -> None:
    """TODO #4 acceptance:
    1) Change a misattributed player kill -> teammate_kill in review HTTP API;
    2) Mark a missed player kill on a 0-candidate video;
    3) Refresh & verify timeline markers + human expectation + revision history survive rescan;
    4) Export cases (raw judgment preserved; empty allowed for missed kills);
    5) Diagnose 'model right, rule deleted' and verify rule-only & targeted window replay report fixed AND regressed."""
    cfg = AppConfig(base_dir=tmp_path)
    db = HighlightDatabase(tmp_path / "ann.db")
    vod_a = _generate_test_video(tmp_path / "match_a.mp4", duration_sec=16.0)
    vod_b = _generate_test_video(tmp_path / "match_b_zero.mp4", duration_sec=12.0)

    # Register vod_b as a 0-candidate video (no windows, no assets)
    from apex_clipper.ffmpeg_utils import compute_fast_file_hash, probe_video

    meta_b = probe_video(vod_b)
    vid_b = db.upsert_video(
        file_path=vod_b,
        file_hash=compute_fast_file_hash(vod_b),
        duration_sec=meta_b.duration_sec,
        width=meta_b.width,
        height=meta_b.height,
        fps=meta_b.fps,
    )

    # Import vod_a with 2 windows:
    # Window 1 [0..8]: model wrongly attributed teammate kill to "player" at 00:04.0
    # Window 2 [8..16]: model got a real player kill right at 00:04.0 (abs 12.0), but HUD misread flat -> rule downgraded it
    fine_in = tmp_path / "vod_a_fine.json"
    fine_in.write_text(
        json.dumps(
            {
                "videos": [
                    {
                        "source_video": str(vod_a),
                        "intervals": [
                            {
                                "start_sec": 0.0,
                                "end_sec": 8.0,
                                "hud_check": {
                                    "player_name": "P1",
                                    "kills_before": 1,
                                    "kills_after": 2,
                                    "damage_before": 100,
                                    "damage_after": 250,
                                    "player_dealt_damage": "yes",
                                },
                                "events": [
                                    {"time": "00:04.0", "event_type": "knock", "attribution": "player", "weapon": "R-99", "note": "误判给玩家"}
                                ],
                                "highlights": [],
                            },
                            {
                                "start_sec": 8.0,
                                "end_sec": 16.0,
                                "hud_check": {
                                    "player_name": "P1",
                                    "kills_before": 2,
                                    "kills_after": 2,
                                    "damage_before": 250,
                                    "damage_after": 250,
                                    "player_dealt_damage": "no",
                                    "note": "HUD被烟雾遮挡误判未涨",
                                },
                                "events": [
                                    {"time": "00:04.0", "event_type": "knock", "attribution": "player", "weapon": "CAR", "note": "实际是玩家击倒"}
                                ],
                                "highlights": [],
                            },
                        ],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    import_fine_results(fine_in, cfg, db)

    lib = ReviewLibrary(db)
    vid_a = next(v["id"] for v in lib.bootstrap()["videos"] if v["file_name"] == "match_a.mp4")
    assets_a = lib.query_assets(video_id=vid_a)["items"]
    kill_wrong = next(a for a in assets_a if a["record"]["peak_moment_sec"] == pytest.approx(4.0))
    kill_rule_err = next(a for a in assets_a if a["record"]["peak_moment_sec"] == pytest.approx(12.0))
    assert kill_wrong["uncertain"] is False
    assert kill_rule_err["uncertain"] is True  # downgraded by HUD rule

    with make_server(lib) as server:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            # 1) Annotate misattributed player kill as teammate_kill
            ann1_res, _ = _http_post_json(
                base,
                "/api/annotate",
                {
                    "video_id": vid_a,
                    "asset_key": kill_wrong["key"],
                    "source_time": 4.0,
                    "start": 1.0,
                    "peak": 4.0,
                    "end": 6.0,
                    "case_type": "teammate_kill",
                    "expected_attribution": "teammate",
                    "expected_event_type": "knock",
                    "note": "回放确认是队友收掉",
                },
            )
            ann1_id = ann1_res["value"]

            # Revise, undo, and restore ann1 -> full revision history preserved
            _http_post_json(base, "/api/annotate-revise", {"id": ann1_id, "note": "二审确认队友击倒"})
            _http_post_json(base, "/api/annotate-undo", {"id": ann1_id})
            anns_after_undo, _ = _http_get_json(base + f"/api/annotations?video_id={vid_a}")
            assert anns_after_undo["annotations"] == []
            _http_post_json(base, "/api/annotate-restore", {"id": ann1_id})
            hist, _ = _http_get_json(base + f"/api/annotations/{ann1_id}/history")
            assert [h["action"] for h in hist["history"]] == ["create", "update", "undo", "restore"]

            # Annotate the rule-over-rejected kill as expected player knock
            _http_post_json(
                base,
                "/api/annotate",
                {
                    "video_id": vid_a,
                    "asset_key": kill_rule_err["key"],
                    "source_time": 12.0,
                    "start": 9.0,
                    "peak": 12.0,
                    "end": 14.0,
                    "case_type": "rule_over_rejected",
                    "expected_attribution": "player",
                    "expected_event_type": "knock",
                    "note": "模型看对了，规则误降级",
                },
            )

            # 2) On 0-candidate video B, annotate a missed player knock
            assert _http_get_json(base + f"/api/assets?video_id={vid_b}")[0]["items"] == []
            ann_miss_res, _ = _http_post_json(
                base,
                "/api/annotate",
                {
                    "video_id": vid_b,
                    "source_time": 6.5,
                    "start": 3.0,
                    "peak": 6.5,
                    "end": 8.5,
                    "case_type": "missed_player_kill",
                    "is_missed": True,
                    "expected_attribution": "player",
                    "expected_event_type": "knock",
                    "expected_weapon": "辅助手枪",
                    "note": "零候选录像漏掉的一次单杀",
                },
            )
            ann_miss_id = ann_miss_res["value"]

            # 3) Refresh & verify timeline markers return exact positions & human expectation
            anns_a, _ = _http_get_json(base + f"/api/annotations?video_id={vid_a}")
            anns_b, _ = _http_get_json(base + f"/api/annotations?video_id={vid_b}")
            assert len(anns_a["annotations"]) == 2
            assert len(anns_b["annotations"]) == 1
            assert anns_b["annotations"][0]["id"] == ann_miss_id
            assert anns_b["annotations"][0]["peak_sec"] == pytest.approx(6.5)
            assert anns_b["annotations"][0]["expected_attribution"] == "player"
            # Curation status was never mutated by annotations
            assert lib.get_asset(kill_wrong["key"])["status"] == "new"
        finally:
            server.shutdown()
            t.join()

    # Rescan vod_a with empty results -> annotations MUST still preserve original raw output & judgment!
    empty_rescan = tmp_path / "rescan_empty.json"
    empty_rescan.write_text(
        json.dumps({"videos": [{"source_video": str(vod_a), "intervals": [{"start_sec": 0.0, "end_sec": 8.0, "events": [], "highlights": []}]}]}),
        encoding="utf-8",
    )
    import_fine_results(empty_rescan, cfg, db)

    # 4) Export bad cases and verify diagnosis + null raw allowed for missed event
    cases_file = tmp_path / "exported_cases.json"
    bundle = export_bad_cases(db, cases_file)
    assert bundle["case_count"] == 3
    by_type = {c["human_expected"]["case_type"]: c for c in bundle["cases"]}
    assert by_type["teammate_kill"]["raw_model_output"] is not None
    assert by_type["teammate_kill"]["original_judgment"]["asset_key"] == kill_wrong["key"]
    assert by_type["teammate_kill"]["diagnosis"]["stage"] == "model_recognition"
    assert len(by_type["teammate_kill"]["revisions"]) == 4

    assert by_type["missed_player_kill"]["raw_model_output"] is None
    assert by_type["missed_player_kill"]["original_judgment"] is None
    assert by_type["missed_player_kill"]["diagnosis"]["stage"] == "coarse_or_missing_window"

    # Key acceptance check: "模型识别正确、后处理删错" is diagnosed directly to rule_postprocess!
    assert by_type["rule_over_rejected"]["diagnosis"]["stage"] == "rule_postprocess"
    assert by_type["rule_over_rejected"]["diagnosis"]["raw_passed"] is True
    assert by_type["rule_over_rejected"]["diagnosis"]["rule_passed"] is False

    # 5a) Rule-only replay verifying a fixed rule fixes the rule_postprocess case
    def relaxed_rule(raw_res: FineScanResult, *, window_start: float = 0.0, window_end=None) -> AttributionEvaluation:
        # Simulate fixed rule: trust model's player event when note says HUD was obscured
        if raw_res.hud_check and "烟雾遮挡" in raw_res.hud_check.note:
            patched = raw_res.model_copy(deep=True)
            patched.hud_check.player_dealt_damage = "yes"
            patched.hud_check.damage_after = patched.hud_check.damage_before + 100
            return evaluate_fine_result(patched, window_start=window_start, window_end=window_end)
        return evaluate_fine_result(raw_res, window_start=window_start, window_end=window_end)

    rule_report = replay_bad_cases_rules(cases_file, rule_fn=relaxed_rule)
    assert rule_report["summary"]["fixed"] == 1
    assert rule_report["fixed_cases"][0]["case_type"] == "rule_over_rejected"
    assert rule_report["summary"]["skipped"] == 1  # missed_player_kill has no raw output

    # 5b) Targeted window replay: reports BOTH fixed AND regressed cases, only rerunning affected intervals!
    # Add a passing golden case so we can verify regression detection too
    golden_case = dict(by_type["teammate_kill"])
    golden_case["case_id"] = 999
    golden_case["human_expected"] = {
        "case_type": "confirm_correct",
        "is_missed": False,
        "attribution": "player",
        "event_type": "knock",
        "weapon": "R-99",
        "note": "原结果已正确通过的回归守卫样本",
    }
    replay_bundle = {"schema_version": "bad_cases_v1", "cases": [by_type["missed_player_kill"], golden_case]}

    fake_files = _FakeFilesAPI()
    api_calls: list[dict] = []

    def fake_create(**kwargs):
        api_calls.append(kwargs)
        if len(api_calls) == 1:
            # First window = vod_b missed kill -> NEW prompt now finds it! (FIXED)
            res = FineScanResult(
                hud_check=HudCheck(kills_before=0, kills_after=1, damage_before=0, damage_after=150, player_dealt_damage="yes"),
                events=[ObservedKill(time="00:06.5", event_type="knock", attribution="player", weapon="辅助手枪")],
                highlights=[],
            )
        else:
            # Second window = golden case -> NEW prompt misses it! (REGRESSED)
            res = FineScanResult(
                hud_check=HudCheck(kills_before=1, kills_after=1, damage_before=100, damage_after=100, player_dealt_damage="no"),
                events=[],
                highlights=[],
            )
        return SimpleNamespace(
            id=f"rep_{len(api_calls)}",
            status="completed",
            output_text=res.model_dump_json(),
            usage=SimpleNamespace(
                total_input_tokens=5_000,
                total_cached_tokens=0,
                total_tool_use_tokens=0,
                total_output_tokens=300,
                total_thought_tokens=100,
                total_tokens=5_400,
            ),
        )

    monkeypatch.setattr("apex_clipper.gemini_client.time.sleep", lambda _: None)
    analyzer = GeminiVideoAnalyzer(cfg, client=SimpleNamespace(files=fake_files, interactions=SimpleNamespace(create=fake_create)))
    win_report = replay_bad_cases_windows(replay_bundle, cfg, analyzer=analyzer)
    assert win_report["rerun_windows"] == 2
    assert win_report["summary"]["fixed"] == 1
    assert win_report["summary"]["regressed"] == 1
    assert win_report["fixed_cases"][0]["case_type"] == "missed_player_kill"
    assert win_report["regressed_cases"][0]["case_id"] == 999

    # Also verify bridge replay manifest generation and CLI export-cases / replay-cases
    manifest = prepare_replay_manifest(cases_file, cfg, tmp_path / "replay_manifest.json")
    assert len(manifest["tasks"]) == 3
    cfg_yaml = tmp_path / "config.yaml"
    cfg_yaml.write_text(f"library:\n  db_path: {db.db_path.name}\n", encoding="utf-8")
    cli_res = CliRunner().invoke(app, ["replay-cases", str(cases_file), "--mode", "rules", "--config", str(cfg_yaml)])
    assert cli_res.exit_code == 0, cli_res.output


def test_hybrid_coarse_proposer_and_ab_eval_harness(tmp_path: Path) -> None:
    """TODO #2.2: verify hybrid local proposer (low-res visual + high-res HUD ROI + audio union)
    and A/B comparison across quiet_single_kill, finish, teammate_steal, and no_kill_movement."""
    # Create a 15s test clip with a bright HUD flash & audio spike around t=7s..8s
    vod = tmp_path / "hybrid_signal.mp4"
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
        str(vod),
    ]
    subprocess.run(cmd, check=True)

    proposal = propose_hybrid_candidates(vod, pad_before=2.0, pad_after=2.0, merge_gap=5.0)
    assert len(proposal.audio_candidates) >= 1
    assert len(proposal.hud_candidates) >= 1
    assert len(proposal.visual_candidates) >= 1
    assert len(proposal.merged_intervals) >= 1
    assert any(iv.start_sec <= 7.5 <= iv.end_sec for iv in proposal.merged_intervals)

    # Verify scanner with coarse_strategy='hybrid' runs 0 Stage 1 cloud uploads
    cfg = AppConfig(base_dir=tmp_path)
    cfg.proxy.coarse_strategy = "hybrid"
    db = HighlightDatabase(tmp_path / "hybrid.db")
    fake_files = _FakeFilesAPI()
    calls: list[dict] = []
    client = SimpleNamespace(
        files=fake_files,
        interactions=SimpleNamespace(
            create=lambda **kw: (
                calls.append(kw)
                or SimpleNamespace(
                    id="f1",
                    status="completed",
                    output_text=FineScanResult(events=[], highlights=[]).model_dump_json(),
                    usage=SimpleNamespace(
                        total_input_tokens=1_000,
                        total_cached_tokens=0,
                        total_tool_use_tokens=0,
                        total_output_tokens=100,
                        total_thought_tokens=0,
                        total_tokens=1_100,
                    ),
                )
            )
        ),
    )
    scanner = ApexMatchScanner(cfg, db, analyzer=GeminiVideoAnalyzer(cfg, client=client))
    summary = scanner.scan_video(vod, stage="coarse")
    assert summary.upload_count == 0
    assert len(fake_files.uploaded) == 0
    assert summary.candidate_intervals >= 1

    # Verify A/B comparison across all 4 required scenarios
    gt = [
        {"video_hash": "v1", "peak_sec": 100.0, "scenario": "quiet_single_kill", "expected_attribution": "player"},
        {"video_hash": "v1", "peak_sec": 250.0, "scenario": "finish", "expected_attribution": "player"},
        {"video_hash": "v1", "peak_sec": 400.0, "scenario": "teammate_steal", "expected_attribution": "teammate"},
        {"video_hash": "v1", "peak_sec": 600.0, "scenario": "no_kill_movement", "expected_attribution": "player"},
    ]
    durations = {"v1": 1200.0}
    cloud_m = evaluate_strategy_metrics(
        strategy_name="cloud",
        ground_truth_cases=gt,
        candidate_windows_by_video={"v1": [(92, 112), (242, 262), (392, 412), (592, 612)]},
        predicted_events_by_video={
            "v1": [
                {"event_time_sec": 100.0, "attribution": "player"},
                {"event_time_sec": 250.0, "attribution": "player"},
                {"event_time_sec": 400.0, "attribution": "player"},  # 1 teammate misattribution
            ]
        },
        video_durations_sec=durations,
        uploaded_bytes_total=120 * 1024 * 1024,
    )
    hybrid_m = evaluate_strategy_metrics(
        strategy_name="hybrid",
        ground_truth_cases=gt,
        candidate_windows_by_video={"v1": [(95, 110), (245, 260), (395, 410), (595, 610)]},
        predicted_events_by_video={
            "v1": [
                {"event_time_sec": 100.0, "attribution": "player"},
                {"event_time_sec": 250.0, "attribution": "player"},
                {"event_time_sec": 400.0, "attribution": "uncertain"},  # caught as uncertain instead of misattributed
            ]
        },
        video_durations_sec=durations,
        uploaded_bytes_total=55 * 1024 * 1024,
    )
    comp = compare_coarse_strategies(cloud_m, hybrid_m)
    assert set(cloud_m["by_scenario"].keys()) == {"quiet_single_kill", "finish", "teammate_steal", "no_kill_movement"}
    assert cloud_m["teammate_misattribution_rate"] == 1.0
    assert hybrid_m["teammate_misattribution_rate"] == 0.0
    assert comp["delta"]["upload_saving_pct"] > 50.0
    assert comp["recommended_default"] == "hybrid"
