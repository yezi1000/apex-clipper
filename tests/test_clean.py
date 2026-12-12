"""Tests for intermediate artifact cleanup command and cleaner utilities."""

from __future__ import annotations

from pathlib import Path
import sqlite3

import pytest
from typer.testing import CliRunner

from apex_clipper import cli
from apex_clipper.cleaner import clean_intermediate_artifacts, load_pending_video_hashes
from apex_clipper.config import AppConfig
from apex_clipper.database import HighlightDatabase


def _write_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _write_config_yaml(base_dir: Path) -> Path:
    cfg_path = base_dir / "config.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "library:",
                f'  db_path: "{(base_dir / "data" / "highlights.db").as_posix()}"',
                f'  cache_dir: "{(base_dir / "data" / "cache").as_posix()}"',
                f'  archive_dir: "{(base_dir / "output" / "library").as_posix()}"',
                f'  dashboard_path: "{(base_dir / "output" / "index.html").as_posix()}"',
                "export:",
                f'  ffmpeg_output_dir: "{(base_dir / "output" / "montages").as_posix()}"',
            ]
        ),
        encoding="utf-8",
    )
    return cfg_path


def test_clean_dry_run_and_full_cleanup_preserves_deliverables(tmp_path: Path) -> None:
    cfg_path = _write_config_yaml(tmp_path)
    cfg = AppConfig(base_dir=tmp_path)

    # Intermediate artifacts across all 5 categories
    coarse_chunk = _write_bytes(tmp_path / "data/cache/hash_done/coarse_v2/chunk_000.mp4", b"c" * 100)
    coarse_legacy = _write_bytes(tmp_path / "data/cache/hash_done/coarse/old.mp4", b"l" * 40)
    coarse_json = _write_bytes(tmp_path / "data/cache/hash_done/stage1_candidates_v2.json", b"{}" * 10)
    fine_clip = _write_bytes(tmp_path / "data/cache/hash_done/fine_v2/cand_000.mp4", b"f" * 250)
    fine_legacy = _write_bytes(tmp_path / "data/cache/hash_done/fine/old_fine.mp4", b"o" * 30)

    run_json = _write_bytes(tmp_path / "data/cache/antigravity_runs/run1/coarse_manifest.json", b"r" * 50)
    root_manifest = _write_bytes(tmp_path / "data/cache/coarse_manifest.json", b"m" * 25)
    replay_clip = _write_bytes(tmp_path / "data/cache/bad_case_replay/hash_done/replay_1_2.mp4", b"p" * 60)
    eval_clip = _write_bytes(tmp_path / "data/cache/eval_coarse_fine/hash_done/eval_1_2.mp4", b"e" * 70)

    temp_cache = _write_bytes(tmp_path / "data/cache/.part.tmp_111.mp4", b"t" * 15)
    temp_archive = _write_bytes(tmp_path / "output/library/01_灭队与极限残局/.clip.tmp_222.mp4", b"a" * 20)
    temp_montage = _write_bytes(tmp_path / "output/montages/.montage.tmp_333.mp4", b"x" * 35)

    # Precious deliverables & DB that must NEVER be touched
    db = HighlightDatabase(tmp_path / "data/highlights.db")
    db.upsert_video(
        file_path=tmp_path / "vod.mp4",
        file_hash="hash_done",
        duration_sec=10.0,
        width=1920,
        height=1080,
        fps=60.0,
    )
    archived_clip = _write_bytes(tmp_path / "output/library/01_灭队与极限残局/S_9.5_clip.mp4", b"keep1")
    montage_mp4 = _write_bytes(tmp_path / "output/montages/apex_montage.mp4", b"keep2")
    dashboard_html = _write_bytes(tmp_path / "output/index.html", b"<html>ok</html>")

    runner = CliRunner()
    dry = runner.invoke(cli.app, ["clean", "--config", str(cfg_path), "--dry-run"])
    assert dry.exit_code == 0
    assert "Dry Run" in dry.stdout
    expected_total = 100 + 40 + 20 + 250 + 30 + 50 + 25 + 60 + 70 + 15 + 20 + 35

    # Dry run must leave every file intact
    for p in (
        coarse_chunk,
        coarse_legacy,
        coarse_json,
        fine_clip,
        fine_legacy,
        run_json,
        root_manifest,
        replay_clip,
        eval_clip,
        temp_cache,
        temp_archive,
        temp_montage,
    ):
        assert p.exists()

    preview = clean_intermediate_artifacts(cfg, dry_run=True)
    assert preview.total_files == 12
    assert preview.total_bytes == expected_total
    assert (tmp_path / "data/cache/hash_done") in preview.pruned_empty_dirs

    real = runner.invoke(cli.app, ["clean", "--config", str(cfg_path)])
    assert real.exit_code == 0
    assert "清理完成" in real.stdout

    # Intermediate artifacts removed and empty video hash dir pruned
    for p in (
        coarse_chunk,
        coarse_legacy,
        coarse_json,
        fine_clip,
        fine_legacy,
        run_json,
        root_manifest,
        replay_clip,
        eval_clip,
        temp_cache,
        temp_archive,
        temp_montage,
    ):
        assert not p.exists()
    assert not (tmp_path / "data/cache/hash_done").exists()
    assert not (tmp_path / "data/cache/antigravity_runs").exists()
    assert not (tmp_path / "data/cache/bad_case_replay").exists()
    assert not (tmp_path / "data/cache/eval_coarse_fine").exists()

    # Final outputs & DB preserved
    assert (tmp_path / "data/highlights.db").is_file()
    assert archived_clip.read_bytes() == b"keep1"
    assert montage_mp4.read_bytes() == b"keep2"
    assert dashboard_html.read_bytes() == b"<html>ok</html>"


def test_clean_scoped_flags_only_remove_selected_categories(tmp_path: Path) -> None:
    cfg_path = _write_config_yaml(tmp_path)

    coarse_chunk = _write_bytes(tmp_path / "data/cache/h1/coarse_v2/c.mp4", b"1" * 10)
    fine_clip = _write_bytes(tmp_path / "data/cache/h1/fine_v2/f.mp4", b"2" * 20)
    run_file = _write_bytes(tmp_path / "data/cache/antigravity_runs/r1/fine_manifest.json", b"3" * 30)
    root_manifest = _write_bytes(tmp_path / "data/cache/fine_results.json", b"4" * 40)
    replay_file = _write_bytes(tmp_path / "data/cache/bad_case_replay/h1/replay.mp4", b"5" * 50)
    eval_file = _write_bytes(tmp_path / "data/cache/eval_coarse_fine/h1/eval.mp4", b"6" * 60)
    temp_file = _write_bytes(tmp_path / "output/montages/.montage.tmp_abc.mp4", b"7" * 70)

    runner = CliRunner()
    res1 = runner.invoke(cli.app, ["clean", "--config", str(cfg_path), "--coarse", "--runs"])
    assert res1.exit_code == 0
    assert not coarse_chunk.exists()
    assert not run_file.exists()
    assert not root_manifest.exists()
    # Unselected categories must remain untouched
    assert fine_clip.exists()
    assert (tmp_path / "data/cache/h1").exists()
    assert replay_file.exists()
    assert eval_file.exists()
    assert temp_file.exists()

    # --replay acts as alias for --eval
    res2 = runner.invoke(cli.app, ["clean", "--config", str(cfg_path), "--replay"])
    assert res2.exit_code == 0
    assert not replay_file.exists()
    assert not eval_file.exists()
    assert fine_clip.exists()
    assert temp_file.exists()


def test_clean_runs_only_ignores_video_hash_dirs_and_empty_dirs(tmp_path: Path) -> None:
    cfg = AppConfig(base_dir=tmp_path)
    empty_hash_dir = tmp_path / "data/cache/empty_hash"
    empty_hash_dir.mkdir(parents=True, exist_ok=True)
    run_file = _write_bytes(tmp_path / "data/cache/antigravity_runs/r1/m.json", b"abc")

    res = clean_intermediate_artifacts(cfg, scopes=["runs"], keep_pending=True)
    assert not run_file.exists()
    assert empty_hash_dir.exists()
    assert res.pruned_empty_dirs == []
    assert res.skipped_pending_hashes == []


def test_load_pending_video_hashes_handles_legacy_db_without_scan_complete(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE source_videos (id INTEGER PRIMARY KEY, file_hash TEXT, highlight_count INTEGER)"
    )
    conn.execute("INSERT INTO source_videos VALUES (1, 'done_hash', 3)")
    conn.execute("INSERT INTO source_videos VALUES (2, 'zero_hash', 0)")
    conn.commit()
    conn.close()

    assert load_pending_video_hashes(db_path) == {"zero_hash"}


def test_clean_keep_pending_protects_incomplete_scans_and_avoids_creating_db(tmp_path: Path) -> None:
    cfg_path = _write_config_yaml(tmp_path)
    db_path = tmp_path / "data/highlights.db"

    # Without an existing DB, --keep-pending must not create highlights.db as a side effect
    assert load_pending_video_hashes(db_path) == set()
    runner = CliRunner()
    empty_res = runner.invoke(cli.app, ["clean", "--config", str(cfg_path), "--keep-pending"])
    assert empty_res.exit_code == 0
    assert not db_path.exists()

    db = HighlightDatabase(db_path)
    vid_done = db.upsert_video(
        file_path=tmp_path / "done.mp4",
        file_hash="hash_done",
        duration_sec=10.0,
        width=1920,
        height=1080,
        fps=60.0,
    )
    db.add_highlights(vid_done, [])  # marks scan_complete=1

    db.upsert_video(
        file_path=tmp_path / "incomplete.mp4",
        file_hash="hash_incomplete",
        duration_sec=10.0,
        width=1920,
        height=1080,
        fps=60.0,
    )  # scan_complete=0

    vid_pending_win = db.upsert_video(
        file_path=tmp_path / "pending_win.mp4",
        file_hash="hash_pending_win",
        duration_sec=10.0,
        width=1920,
        height=1080,
        fps=60.0,
    )
    db.add_highlights(vid_pending_win, [])  # scan_complete=1, then add a pending window
    with db._connect() as conn:
        conn.execute(
            "INSERT INTO review_windows(video_id, start, end, hint, pending) VALUES (?, 1.0, 5.0, 'h', 1)",
            (vid_pending_win,),
        )

    done_chunk = _write_bytes(tmp_path / "data/cache/hash_done/coarse_v2/c.mp4", b"d" * 16)
    incomplete_chunk = _write_bytes(tmp_path / "data/cache/hash_incomplete/coarse_v2/c.mp4", b"i" * 16)
    incomplete_tmp = _write_bytes(tmp_path / "data/cache/hash_incomplete/.c.tmp_1.mp4", b"t" * 8)
    pending_win_fine = _write_bytes(tmp_path / "data/cache/hash_pending_win/fine_v2/f.mp4", b"p" * 16)

    res = runner.invoke(cli.app, ["clean", "--config", str(cfg_path), "--keep-pending"])
    assert res.exit_code == 0
    assert not done_chunk.exists()
    assert not (tmp_path / "data/cache/hash_done").exists()
    assert incomplete_chunk.exists()
    assert incomplete_tmp.exists()
    assert pending_win_fine.exists()
    assert "保留 2 个未完成扫描录像的代理缓存" in res.stdout


def test_clean_reports_locked_file_errors_without_aborting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _write_config_yaml(tmp_path)
    locked = _write_bytes(tmp_path / "data/cache/h1/coarse_v2/locked.mp4", b"x" * 100)
    removable = _write_bytes(tmp_path / "data/cache/h1/coarse_v2/ok.mp4", b"y" * 50)

    orig_unlink = Path.unlink

    def fake_unlink(self: Path, missing_ok: bool = False) -> None:
        if self == locked:
            raise PermissionError("file in use")
        orig_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", fake_unlink)

    runner = CliRunner()
    res = runner.invoke(cli.app, ["clean", "--config", str(cfg_path)])
    assert res.exit_code == 1
    assert not removable.exists()
    assert locked.exists()
    assert "未能删除" in res.stdout
    assert "50 B" in res.stdout
