"""Tests for Roadmap #2: direct Web UI export (JianYing + FFmpeg MP4), progress queue, BGM upload, and cancellation."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from apex_clipper import export_jobs, review_server
from apex_clipper.config import AppConfig
from apex_clipper.dashboard import generate_dashboard
from apex_clipper.database import HighlightDatabase
from apex_clipper.ffmpeg_utils import (
    ExportCancelledError,
    compute_fast_file_hash,
    probe_video,
    validate_video_clip,
)
from apex_clipper.review import ReviewLibrary
from apex_clipper.review_server import make_server
from apex_clipper.schemas import HighlightRecord
from conftest import (
    create_synthetic_bgm_wav,
    extract_js_function,
    generate_test_video,
    read_review_js,
    require_node,
)


def _http_json(
    port: int,
    path: str,
    *,
    method: str = "GET",
    payload: Any = None,
    raw_body: bytes | None = None,
    origin: str | None = None,
    omit_origin: bool = False,
    content_type: str = "application/json",
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    url = f"http://127.0.0.1:{port}{path}"
    headers: dict[str, str] = {"Host": f"127.0.0.1:{port}"}
    body: bytes | None = None
    if method == "POST":
        if not omit_origin:
            headers["Origin"] = origin if origin is not None else f"http://127.0.0.1:{port}"
        if raw_body is not None:
            body = raw_body
            headers["Content-Type"] = content_type
        else:
            body = json.dumps(payload if payload is not None else {}).encode("utf-8")
            headers["Content-Type"] = "application/json"
    if extra_headers:
        headers.update(extra_headers)
    req = Request(url, data=body, headers=headers, method=method)
    try:
        with urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        return err.code, parsed


def _seed_cut_list(
    tmp_path: Path,
    vod: Path,
    *,
    duration_sec: float = 12.0,
    clips: list[tuple[float, float, str]] | None = None,
) -> tuple[AppConfig, HighlightDatabase, ReviewLibrary, dict[str, Any]]:
    cfg = AppConfig(base_dir=tmp_path)
    cfg.export.video_encoder = "libx264"
    cfg.export.default_fps = 30
    cfg.export.jianying_draft_root = str(tmp_path / "jy_drafts")
    db = HighlightDatabase(tmp_path / "highlights.db")
    vid = db.upsert_video(
        file_path=vod,
        file_hash=compute_fast_file_hash(vod),
        duration_sec=duration_sec,
        width=640,
        height=360,
        fps=30.0,
    )
    clip_specs = clips or [(1.0, 5.0, "一梭子锁死"), (6.0, 10.0, "丝血反杀灭队")]
    recs = [
        HighlightRecord(
            source_video=str(vod),
            video_name=vod.name,
            start_sec=s,
            end_sec=e,
            peak_moment_sec=round((s + e) / 2.0, 3),
            duration_sec=round(e - s, 3),
            score=8.8,
            category="灭队_残局",
            knock_count=2,
            is_squad_wipe=True,
            hook_caption=cap,
        )
        for s, e, cap in clip_specs
    ]
    db.add_highlights(vid, recs)
    lib = ReviewLibrary(db, cfg.library.min_score_to_keep)
    created = lib.change_detail("list", {"name": "测试集锦", "top": True})
    return cfg, db, lib, created["list"]


def _wait_for_job(port: int, job_id: str, target_statuses: set[str], timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        status, body = _http_json(port, f"/api/exports/{job_id}")
        assert status == 200, body
        last = body["job"]
        if last["status"] in target_statuses:
            return last
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not reach {target_statuses} within {timeout}s; last={last}")


def test_bootstrap_exposes_export_defaults_and_managed_bgm(tmp_path: Path) -> None:
    vod = tmp_path / "vod.mp4"
    vod.write_bytes(b"fake_vod_bytes_for_hash")
    cfg, _db, lib, _cut_list = _seed_cut_list(tmp_path, vod)
    bgm_wav = create_synthetic_bgm_wav(tmp_path / "src_bgm.wav", duration_sec=4.0)
    saved = export_jobs.save_uploaded_bgm(cfg, "Victory Drop.wav", bgm_wav.read_bytes())

    with make_server(lib, app_config=cfg) as server:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            code, body = _http_json(server.server_port, "/api/bootstrap")
            assert code == 200
            defaults = body["export_defaults"]
            assert defaults["aspect"] == "16:9"
            assert defaults["fps"] == 30
            assert defaults["video_encoder"] == "libx264"
            assert Path(defaults["mp4_output_dir"]) == cfg.resolve_path(cfg.export.ffmpeg_output_dir)
            assert Path(defaults["jianying_draft_root"]) == cfg.resolve_jianying_draft_root()
            assert any(item["id"] == saved["id"] for item in defaults["managed_bgm"])
        finally:
            server.shutdown()
            t.join(timeout=3)


def test_export_security_origin_and_validation_guards(tmp_path: Path) -> None:
    vod = tmp_path / "vod.mp4"
    vod.write_bytes(b"fake_vod_bytes_for_hash")
    cfg, _db, lib, cut_list = _seed_cut_list(tmp_path, vod)

    with make_server(lib, app_config=cfg) as server:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        port = server.server_port
        try:
            # Missing or cross-origin POST must be rejected with 403
            code, _ = _http_json(
                port,
                "/api/exports",
                method="POST",
                payload={"target": "mp4", "cut_list_id": cut_list["id"]},
                origin="http://evil.example",
            )
            assert code == 403
            code, _ = _http_json(
                port,
                "/api/bgm-upload?filename=a.wav",
                method="POST",
                raw_body=b"1234",
                omit_origin=True,
            )
            assert code == 403

            # Path traversal / invalid filenames / invalid parameters -> 400
            bad_payloads = [
                {"target": "mp4", "cut_list_id": cut_list["id"], "output_name": "../escape.mp4"},
                {"target": "mp4", "cut_list_id": cut_list["id"], "output_name": "sub/clip.mp4"},
                {"target": "mp4", "cut_list_id": cut_list["id"], "output_name": r"C:\Windows\evil.mp4"},
                {"target": "jy", "cut_list_id": cut_list["id"], "draft_name": "../escape"},
                {"target": "jy", "cut_list_id": cut_list["id"], "draft_name": "bad:name"},
                {"target": "mp4", "cut_list_id": cut_list["id"], "aspect": "4:3"},
                {"target": "mp4", "cut_list_id": cut_list["id"], "fps": True},
                {"target": "mp4", "cut_list_id": cut_list["id"], "fps": 500},
                {"target": "mp4", "cut_list_id": 99999},
                {"target": "mp4", "cut_list_id": cut_list["id"], "revision": 999},
            ]
            for payload in bad_payloads:
                code, body = _http_json(port, "/api/exports", method="POST", payload=payload)
                assert code == 400, f"Expected 400 for {payload}, got {code}: {body}"
                assert body.get("error")

            # Mutated source video hash is rejected synchronously before queuing
            vod.write_bytes(b"replaced_with_different_recording")
            code, body = _http_json(
                port,
                "/api/exports",
                method="POST",
                payload={"target": "mp4", "cut_list_id": cut_list["id"]},
            )
            assert code == 400
            assert "原录像已更换" in body["error"]
        finally:
            server.shutdown()
            t.join(timeout=3)


def test_export_job_manager_fifo_progress_and_cancellation(tmp_path: Path, monkeypatch) -> None:
    vod = tmp_path / "vod.mp4"
    vod.write_bytes(b"fake_vod_bytes")
    cfg, _db, lib, cut_list = _seed_cut_list(tmp_path, vod)

    job1_started = threading.Event()
    job1_release = threading.Event()
    executed_names: list[str] = []

    def fake_execute_export(
        records,
        config,
        *,
        target,
        output_path=None,
        draft_name=None,
        progress_cb=None,
        event_cb=None,
        cancel_event=None,
        **_kwargs,
    ):
        label = output_path.name if output_path else str(draft_name)
        executed_names.append(label)
        if progress_cb:
            progress_cb(f"开始导出 {label}")
        if event_cb:
            event_cb(
                {
                    "stage": "rendering_clips",
                    "stage_label": f"正在渲染 {label}",
                    "progress": 45.0,
                    "clip_index": 1,
                    "clip_total": len(records),
                }
            )
        if label == "job1.mp4":
            job1_started.set()
            while not job1_release.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    raise ExportCancelledError("导出已取消")
                time.sleep(0.02)
        if cancel_event is not None and cancel_event.is_set():
            raise ExportCancelledError("导出已取消")
        dest = output_path if output_path else (config.resolve_jianying_draft_root() / str(draft_name))
        if target == "mp4":
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"fake_mp4_payload")
        else:
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "draft_content.json").write_text("{}", encoding="utf-8")
        return dest, None

    monkeypatch.setattr(export_jobs, "execute_export", fake_execute_export)

    with make_server(lib, app_config=cfg) as server:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        port = server.server_port
        try:
            # Submit job 1 (blocks mid-render) and job 2 (queued behind job 1)
            c1, b1 = _http_json(
                port,
                "/api/exports",
                method="POST",
                payload={"target": "mp4", "cut_list_id": cut_list["id"], "output_name": "job1.mp4"},
            )
            assert c1 == 202
            j1_id = b1["job"]["id"]
            assert job1_started.wait(timeout=3.0)

            c2, b2 = _http_json(
                port,
                "/api/exports",
                method="POST",
                payload={"target": "mp4", "cut_list_id": cut_list["id"], "output_name": "job2.mp4"},
            )
            assert c2 == 202
            j2_id = b2["job"]["id"]
            assert b2["job"]["status"] == "queued"

            # Verify live progress while job 1 is running
            c_get, b_get = _http_json(port, f"/api/exports/{j1_id}")
            assert c_get == 200
            assert b_get["job"]["status"] == "running"
            assert b_get["job"]["progress"] >= 45.0

            # Cancel queued job 2 -> immediately cancelled and never executed
            c_can2, b_can2 = _http_json(port, f"/api/exports/{j2_id}/cancel", method="POST", payload={})
            assert c_can2 == 200
            assert b_can2["job"]["status"] == "cancelled"

            # Cancel running job 1 -> stops cooperatively and transitions to cancelled
            c_can1, b_can1 = _http_json(port, f"/api/exports/{j1_id}/cancel", method="POST", payload={})
            assert c_can1 == 200
            j1_done = _wait_for_job(port, j1_id, {"cancelled"})
            assert j1_done["status"] == "cancelled"

            # Submit job 3 -> succeeds end-to-end
            c3, b3 = _http_json(
                port,
                "/api/exports",
                method="POST",
                payload={"target": "jy", "cut_list_id": cut_list["id"], "draft_name": "job3_draft"},
            )
            assert c3 == 202
            j3_done = _wait_for_job(port, b3["job"]["id"], {"succeeded"})
            assert j3_done["progress"] == 100.0
            assert Path(j3_done["output_path"]).name == "job3_draft"
            assert any("job3_draft" in line for line in j3_done["logs"])

            # Verify job 2 was never executed and list is newest-first
            assert "job2.mp4" not in executed_names
            c_list, b_list = _http_json(port, "/api/exports")
            assert c_list == 200
            assert [j["id"] for j in b_list["jobs"][:3]] == [b3["job"]["id"], j2_id, j1_id]

            # Unknown job IDs return 404
            assert _http_json(port, "/api/exports/does_not_exist")[0] == 404
            assert _http_json(port, "/api/exports/does_not_exist/cancel", method="POST")[0] == 404
        finally:
            job1_release.set()
            server.shutdown()
            t.join(timeout=3)


def test_export_collision_returns_409_and_guards_non_draft_dirs(tmp_path: Path, monkeypatch) -> None:
    vod = tmp_path / "vod.mp4"
    vod.write_bytes(b"fake_vod_bytes")
    cfg, _db, lib, cut_list = _seed_cut_list(tmp_path, vod)

    mp4_dir = cfg.resolve_path(cfg.export.ffmpeg_output_dir)
    mp4_dir.mkdir(parents=True, exist_ok=True)
    (mp4_dir / "taken.mp4").write_bytes(b"existing_mp4")

    jy_root = cfg.resolve_jianying_draft_root()
    jy_root.mkdir(parents=True, exist_ok=True)
    valid_draft = jy_root / "ExistingDraft"
    valid_draft.mkdir()
    (valid_draft / "draft_content.json").write_text("{}", encoding="utf-8")

    non_draft_dir = jy_root / "RandomFolder"
    non_draft_dir.mkdir()

    def quick_fake_export(records, config, *, target, output_path=None, draft_name=None, **_kwargs):
        dest = output_path if target == "mp4" else (config.resolve_jianying_draft_root() / str(draft_name))
        if target == "mp4":
            dest.write_bytes(b"replaced_mp4")
        else:
            (dest / "draft_content.json").write_text('{"replaced":true}', encoding="utf-8")
        return dest, None

    monkeypatch.setattr(export_jobs, "execute_export", quick_fake_export)

    with make_server(lib, app_config=cfg) as server:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        port = server.server_port
        try:
            # Existing MP4 without overwrite -> 409
            c, b = _http_json(
                port,
                "/api/exports",
                method="POST",
                payload={"target": "mp4", "cut_list_id": cut_list["id"], "output_name": "taken.mp4", "overwrite": False},
            )
            assert c == 409
            assert "已存在" in b["error"]

            # Existing JianYing draft without overwrite -> 409
            c, b = _http_json(
                port,
                "/api/exports",
                method="POST",
                payload={"target": "jy", "cut_list_id": cut_list["id"], "draft_name": "ExistingDraft", "overwrite": False},
            )
            assert c == 409
            assert "已存在" in b["error"]

            # Non-draft directory even with overwrite=True -> 400
            c, b = _http_json(
                port,
                "/api/exports",
                method="POST",
                payload={"target": "jy", "cut_list_id": cut_list["id"], "draft_name": "RandomFolder", "overwrite": True},
            )
            assert c == 400
            assert "draft_content.json" in b["error"]

            # Existing valid draft with overwrite=True -> 202 and succeeds
            c, b = _http_json(
                port,
                "/api/exports",
                method="POST",
                payload={"target": "jy", "cut_list_id": cut_list["id"], "draft_name": "ExistingDraft", "overwrite": True},
            )
            assert c == 202
            done = _wait_for_job(port, b["job"]["id"], {"succeeded"})
            assert done["status"] == "succeeded"
        finally:
            server.shutdown()
            t.join(timeout=3)


def test_bgm_upload_validation_dedup_and_beat_analysis(tmp_path: Path) -> None:
    vod = tmp_path / "vod.mp4"
    vod.write_bytes(b"fake_vod_bytes")
    cfg, _db, lib, _cut_list = _seed_cut_list(tmp_path, vod)
    bgm_wav = create_synthetic_bgm_wav(tmp_path / "phonk.wav", bpm=124.0, duration_sec=6.0)
    raw_wav = bgm_wav.read_bytes()

    with make_server(lib, app_config=cfg) as server:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        port = server.server_port
        try:
            # Disallowed extension -> 400
            c, b = _http_json(
                port,
                "/api/bgm-upload?filename=notes.txt",
                method="POST",
                raw_body=b"hello",
            )
            assert c == 400
            assert "不支持的音频格式" in b["error"]

            # Fake audio disguised as .mp3 -> fails ffprobe validation -> 400, no leftover files
            c, b = _http_json(
                port,
                "/api/bgm-upload?filename=fake.mp3",
                method="POST",
                raw_body=b"definitely not an mp3 stream",
            )
            assert c == 400
            bgm_dir = cfg.resolve_path("data/bgm")
            assert not bgm_dir.exists() or list(bgm_dir.iterdir()) == []

            # Oversized Content-Length -> 413
            c, b = _http_json(
                port,
                "/api/bgm-upload?filename=huge.mp3",
                method="POST",
                raw_body=b"x",
                extra_headers={"Content-Length": str(export_jobs.MAX_BGM_UPLOAD_BYTES + 1)},
            )
            assert c == 413

            # Valid WAV upload -> stored in persistent data/bgm/ and deduplicated on repeat
            c1, b1 = _http_json(
                port,
                "/api/bgm-upload?filename=Apex%20Phonk.wav",
                method="POST",
                raw_body=raw_wav,
                content_type="audio/wav",
            )
            assert c1 == 200, b1
            saved_path = Path(b1["bgm"]["path"])
            assert saved_path.is_file()
            assert saved_path.parent == bgm_dir.resolve()
            assert b1["bgm"]["duration_sec"] >= 5.5

            c2, b2 = _http_json(
                port,
                "/api/bgm-upload?filename=Apex%20Phonk.wav",
                method="POST",
                raw_body=raw_wav,
                content_type="audio/wav",
            )
            assert c2 == 200
            assert b2["bgm"]["id"] == b1["bgm"]["id"]
            assert len(b2["managed_bgm"]) == 1

            # Analyze uploaded BGM by bgm_id
            ca, ba = _http_json(
                port,
                "/api/bgm-analyze",
                method="POST",
                payload={"bgm_id": b1["bgm"]["id"]},
            )
            assert ca == 200, ba
            assert ba["bpm"] > 60
            assert ba["beat_count"] >= 4

            # Analyze explicit local path pasted with surrounding quotes (Windows "Copy as path")
            ca2, ba2 = _http_json(
                port,
                "/api/bgm-analyze",
                method="POST",
                payload={"bgm_path": f'"{bgm_wav}"'},
            )
            assert ca2 == 200, ba2
            assert ba2["bpm"] == ba["bpm"]
        finally:
            server.shutdown()
            t.join(timeout=3)


def test_reveal_and_media_endpoint_guards(tmp_path: Path, monkeypatch) -> None:
    vod = tmp_path / "vod.mp4"
    vod.write_bytes(b"fake_vod_bytes")
    cfg, _db, lib, cut_list = _seed_cut_list(tmp_path, vod)

    revealed: list[Path] = []
    monkeypatch.setattr(review_server, "reveal_path_in_os", lambda p: revealed.append(Path(p)))

    def fake_exec(records, config, *, target, draft_name=None, **_kwargs):
        dest = config.resolve_jianying_draft_root() / str(draft_name)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "draft_content.json").write_text("{}", encoding="utf-8")
        return dest, None

    monkeypatch.setattr(export_jobs, "execute_export", fake_exec)

    with make_server(lib, app_config=cfg) as server:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        port = server.server_port
        try:
            c, b = _http_json(
                port,
                "/api/exports",
                method="POST",
                payload={"target": "jy", "cut_list_id": cut_list["id"], "draft_name": "RevealDraft"},
            )
            assert c == 202
            job_id = b["job"]["id"]
            done = _wait_for_job(port, job_id, {"succeeded"})

            # Reveal works for succeeded JianYing job
            cr, br = _http_json(port, f"/api/exports/{job_id}/reveal", method="POST", payload={})
            assert cr == 200
            assert br["ok"] is True
            assert revealed == [Path(done["output_path"])]

            # Media stream endpoint rejects non-MP4 jobs and unknown jobs
            assert _http_json(port, f"/api/exports/{job_id}/media")[0] == 400
            assert _http_json(port, "/api/exports/unknown_id/media")[0] == 404
            assert _http_json(port, "/api/exports/unknown_id/reveal", method="POST")[0] == 404
        finally:
            server.shutdown()
            t.join(timeout=3)


def test_review_js_export_helpers_via_node() -> None:
    node_bin = require_node()
    js_src = read_review_js()
    fns = "\n".join(
        extract_js_function(js_src, name)
        for name in (
            "hasActiveExportJobs",
            "upsertExportJob",
            "buildExportRequestPayload",
            "buildExportCliCommand",
        )
    )
    script = (
        fns
        + """
const cutList = { id: 3, revision: 5, name: "残局集锦" };
const managed = [{ id: "abc1234567_phonk.mp3", name: "phonk.mp3", path: "D:\\\\Apex\\\\data\\\\bgm\\\\abc1234567_phonk.mp3" }];
const form = {
  aspect: "9:16",
  fps: "60",
  captions: false,
  flash: true,
  alignDrop: false,
  overwrite: true,
  bgmId: "abc1234567_phonk.mp3",
  bgmPath: "D:\\\\ignored.mp3",
  name: "my_clip",
};
const mp4Payload = buildExportRequestPayload("mp4", cutList, form);
const jyPayload = buildExportRequestPayload("jy", cutList, form);
const mp4Cli = buildExportCliCommand("mp4", cutList, form, "D:\\\\Apex\\\\config.yaml", managed, "D:\\\\Apex\\\\output\\\\montages");
const jyCli = buildExportCliCommand("jy", cutList, form, null, managed, "");

let jobs = [];
jobs = upsertExportJob(jobs, { id: "j1", status: "queued" });
const active1 = hasActiveExportJobs(jobs);
jobs = upsertExportJob(jobs, { id: "j1", status: "succeeded" });
const active2 = hasActiveExportJobs(jobs);
jobs = upsertExportJob(jobs, { id: "j2", status: "running" });
const active3 = hasActiveExportJobs(jobs);

console.log(JSON.stringify({ mp4Payload, jyPayload, mp4Cli, jyCli, jobs, active1, active2, active3 }));
"""
    )
    out = subprocess.check_output([node_bin, "-e", script], text=True, encoding="utf-8")
    res = json.loads(out)

    assert res["mp4Payload"]["target"] == "mp4"
    assert res["mp4Payload"]["flash"] is True
    assert res["mp4Payload"]["bgm_id"] == "abc1234567_phonk.mp3"
    assert res["mp4Payload"]["bgm_path"] == ""
    assert res["mp4Payload"]["output_name"] == "my_clip"
    assert res["mp4Payload"]["draft_name"] == ""

    assert res["jyPayload"]["target"] == "jy"
    assert res["jyPayload"]["flash"] is False
    assert res["jyPayload"]["draft_name"] == "my_clip"
    assert res["jyPayload"]["output_name"] == ""

    assert "--cut-list 3" in res["mp4Cli"]
    assert "--aspect '9:16'" in res["mp4Cli"]
    assert "--fps 60" in res["mp4Cli"]
    assert "--no-captions" in res["mp4Cli"]
    assert "--flash" in res["mp4Cli"]
    assert "--no-align-drop" in res["mp4Cli"]
    assert "-o 'D:\\Apex\\output\\montages\\my_clip.mp4'" in res["mp4Cli"]

    assert "export-jy --cut-list 3" in res["jyCli"]
    assert "--name 'my_clip'" in res["jyCli"]
    assert "--overwrite" in res["jyCli"]

    assert res["active1"] is True
    assert res["active2"] is False
    assert res["active3"] is True
    assert [j["id"] for j in res["jobs"]] == ["j2", "j1"]


def test_dashboard_static_html_includes_review_export_hint(tmp_path: Path) -> None:
    db = HighlightDatabase(tmp_path / "dash.db")
    out = generate_dashboard(db, tmp_path / "index.html")
    html = out.read_text(encoding="utf-8")
    assert "apex-clipper review" in html


@pytest.mark.slow
def test_web_export_end_to_end_mp4_and_jianying_with_bgm_and_range_preview(tmp_path: Path) -> None:
    vod = generate_test_video(tmp_path / "match.mp4", duration_sec=12.0)
    bgm_src = create_synthetic_bgm_wav(tmp_path / "drop_bgm.wav", bpm=124.0, duration_sec=10.0)
    cfg, _db, lib, cut_list = _seed_cut_list(
        tmp_path,
        vod,
        duration_sec=probe_video(vod).duration_sec,
        clips=[(1.0, 4.5, "开场瞬秒"), (6.0, 9.5, "丝血一穿二")],
    )

    with make_server(lib, app_config=cfg) as server:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        port = server.server_port
        try:
            # 1. Upload BGM to persistent data/bgm/
            cu, bu = _http_json(
                port,
                "/api/bgm-upload?filename=drop_bgm.wav",
                method="POST",
                raw_body=bgm_src.read_bytes(),
                content_type="audio/wav",
            )
            assert cu == 200, bu
            bgm_id = bu["bgm"]["id"]

            # Even if data/cache is wiped, uploaded BGM under data/bgm remains intact
            cache_dir = cfg.resolve_path(cfg.library.cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            assert Path(bu["bgm"]["path"]).parent == cfg.resolve_path("data/bgm")

            # 2. Export JianYing draft directly from Web UI endpoint
            cj, bj = _http_json(
                port,
                "/api/exports",
                method="POST",
                payload={
                    "target": "jy",
                    "cut_list_id": cut_list["id"],
                    "revision": cut_list["revision"],
                    "aspect": "16:9",
                    "fps": 30,
                    "captions": True,
                    "align_drop": True,
                    "bgm_id": bgm_id,
                    "draft_name": "WebUI_E2E_Draft",
                },
            )
            assert cj == 202, bj
            jy_done = _wait_for_job(port, bj["job"]["id"], {"succeeded", "failed"}, timeout=45.0)
            assert jy_done["status"] == "succeeded", jy_done
            draft_dir = Path(jy_done["output_path"])
            content = json.loads((draft_dir / "draft_content.json").read_text(encoding="utf-8"))
            track_types = {tr["type"] for tr in content["tracks"]}
            assert {"video", "text", "audio"}.issubset(track_types)

            # 3. Export MP4 montage directly from Web UI endpoint
            cm, bm = _http_json(
                port,
                "/api/exports",
                method="POST",
                payload={
                    "target": "mp4",
                    "cut_list_id": cut_list["id"],
                    "revision": cut_list["revision"],
                    "aspect": "16:9",
                    "fps": 30,
                    "captions": True,
                    "flash": True,
                    "align_drop": True,
                    "bgm_id": bgm_id,
                    "output_name": "web_e2e_montage",
                },
            )
            assert cm == 202, bm
            mp4_done = _wait_for_job(port, bm["job"]["id"], {"succeeded", "failed"}, timeout=90.0)
            assert mp4_done["status"] == "succeeded", mp4_done
            mp4_path = Path(mp4_done["output_path"])
            assert mp4_path.name == "web_e2e_montage.mp4"
            ok, reason = validate_video_clip(mp4_path, expected_duration_sec=7.0, min_duration_ratio=0.85)
            assert ok, reason

            # 4. Verify Range-capable in-page preview streaming for the exported MP4
            req = Request(
                f"http://127.0.0.1:{port}/api/exports/{bm['job']['id']}/media",
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Range": "bytes=0-1023",
                },
            )
            with urlopen(req, timeout=10) as resp:
                assert resp.status == 206
                chunk = resp.read()
                assert len(chunk) == 1024
                assert chunk == mp4_path.read_bytes()[:1024]
        finally:
            server.shutdown()
            t.join(timeout=5)


@pytest.mark.slow
def test_web_export_mp4_cancel_mid_render_leaves_no_partial_file(tmp_path: Path, monkeypatch) -> None:
    vod = generate_test_video(tmp_path / "cancel_match.mp4", duration_sec=10.0)
    cfg, _db, lib, cut_list = _seed_cut_list(
        tmp_path,
        vod,
        duration_sec=probe_video(vod).duration_sec,
        clips=[(0.5, 4.5, "片段1"), (5.0, 9.0, "片段2")],
    )

    from apex_clipper import export_ffmpeg

    real_step = export_ffmpeg._run_ffmpeg_step
    entered_step = threading.Event()

    def slow_observable_step(cmd, *, expected_duration_sec=None, on_fraction=None, cancel_event=None):
        entered_step.set()
        # Hold briefly while checking cancel_event so the test deterministically cancels during real rendering
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                raise ExportCancelledError("导出已取消")
            time.sleep(0.05)
        return real_step(
            cmd,
            expected_duration_sec=expected_duration_sec,
            on_fraction=on_fraction,
            cancel_event=cancel_event,
        )

    monkeypatch.setattr(export_ffmpeg, "_run_ffmpeg_step", slow_observable_step)

    with make_server(lib, app_config=cfg) as server:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        port = server.server_port
        try:
            c, b = _http_json(
                port,
                "/api/exports",
                method="POST",
                payload={
                    "target": "mp4",
                    "cut_list_id": cut_list["id"],
                    "output_name": "cancelled_output.mp4",
                },
            )
            assert c == 202
            job_id = b["job"]["id"]
            assert entered_step.wait(timeout=10.0)

            cc, _ = _http_json(port, f"/api/exports/{job_id}/cancel", method="POST", payload={})
            assert cc == 200
            done = _wait_for_job(port, job_id, {"cancelled", "succeeded", "failed"}, timeout=15.0)
            assert done["status"] == "cancelled", done

            out_dir = cfg.resolve_path(cfg.export.ffmpeg_output_dir)
            assert not (out_dir / "cancelled_output.mp4").exists()
            assert list(out_dir.glob(".*.tmp_*")) == []
        finally:
            server.shutdown()
            t.join(timeout=5)


@pytest.mark.slow
def test_run_ffmpeg_step_terminates_real_ffmpeg_on_cancel(tmp_path: Path) -> None:
    from apex_clipper import export_ffmpeg

    dest = tmp_path / "aborted.mp4"
    cancel_event = threading.Event()
    fractions: list[float] = []

    def _on_frac(f: float) -> None:
        fractions.append(f)
        if f > 0.0:
            cancel_event.set()

    # Fallback timer in case FFmpeg finishes/stalls before progress fires
    timer = threading.Timer(1.5, cancel_event.set)
    timer.start()
    t0 = time.monotonic()
    try:
        with pytest.raises(ExportCancelledError):
            export_ffmpeg._run_ffmpeg_atomic(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=1280x720:rate=30:duration=60",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "slow",
                    "-pix_fmt",
                    "yuv420p",
                ],
                dest,
                expected_duration_sec=60.0,
                on_fraction=_on_frac,
                cancel_event=cancel_event,
            )
    finally:
        timer.cancel()

    elapsed = time.monotonic() - t0
    assert elapsed < 10.0, f"FFmpeg cancellation took too long ({elapsed:.1f}s)"
    assert not dest.exists()
    assert list(tmp_path.glob(".*.tmp_*")) == []
    assert any(f > 0.0 for f in fractions), f"Expected real -progress fractions, got {fractions}"


def test_terminate_process_kills_shim_child_tree_and_releases_file_lock(tmp_path: Path) -> None:
    """Simulate a Windows choco/scoop shim: parent spawns child holding an open write handle on a file.
    _terminate_process must kill the entire process tree so the child is not orphaned and the file can be deleted."""
    from apex_clipper import export_ffmpeg
    from apex_clipper.ffmpeg_utils import unlink_file_retry

    locked_file = tmp_path / "held_by_child.mp4"
    child_code = (
        "import sys, time\n"
        "f = open(sys.argv[1], 'wb')\n"
        "f.write(b'locked')\n"
        "f.flush()\n"
        "print('CHILD_READY', flush=True)\n"
        "time.sleep(30)\n"
    )
    parent_code = (
        "import subprocess, sys\n"
        "p = subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]])\n"
        "p.wait()\n"
    )
    popen_kwargs: dict[str, Any] = {}
    if not sys.platform.startswith("win"):
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(
        [sys.executable, "-c", parent_code, child_code, str(locked_file)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        **popen_kwargs,
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline().strip()
        assert line == "CHILD_READY", f"Expected CHILD_READY, got {line!r}"
        assert locked_file.exists()

        t0 = time.monotonic()
        export_ffmpeg._terminate_process(proc)
        elapsed = time.monotonic() - t0
        assert elapsed < 5.0
        assert proc.poll() is not None
        # Child process holding the file handle must also be dead, allowing clean unlink on Windows
        assert unlink_file_retry(locked_file) is True
        assert not locked_file.exists()
    finally:
        export_ffmpeg._terminate_process(proc)
        if proc.stdout is not None:
            proc.stdout.close()


def test_run_ffmpeg_atomic_cleanup_permission_error_never_masks_cancel(tmp_path: Path, monkeypatch) -> None:
    """Even if a transient OS lock blocks staging cleanup, ExportCancelledError must not be masked."""
    from apex_clipper import export_ffmpeg

    dest = tmp_path / "cancelled.mp4"
    cancel_event = threading.Event()

    def raising_cancel(*_args, **_kwargs):
        cancel_event.set()
        raise ExportCancelledError("导出已取消")

    real_unlink = Path.unlink

    def blocked_staging_unlink(self: Path, missing_ok: bool = False):
        if ".tmp_" in self.name:
            raise PermissionError("WinError 32 simulated lock")
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(export_ffmpeg, "_run_ffmpeg_step", raising_cancel)
    monkeypatch.setattr(Path, "unlink", blocked_staging_unlink)

    # Speed up retry delay so the test runs instantaneously
    orig_unlink_retry = export_ffmpeg.unlink_file_retry
    monkeypatch.setattr(
        export_ffmpeg,
        "unlink_file_retry",
        lambda p: orig_unlink_retry(p, retries=2, delay_sec=0.01),
    )

    with pytest.raises(ExportCancelledError, match="导出已取消"):
        export_ffmpeg._run_ffmpeg_atomic(
            ["ffmpeg", "-y"],
            dest,
            expected_duration_sec=5.0,
            cancel_event=cancel_event,
        )
    assert not dest.exists()
