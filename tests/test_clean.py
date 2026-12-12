"""Tests for intermediate artifact cleanup command and cleaner utilities."""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import stat
import subprocess
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from apex_clipper import cli
from apex_clipper.cleaner import (
    PendingStateReadError,
    _is_link_or_junction,
    clean_intermediate_artifacts,
    load_pending_video_hashes,
)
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


def test_clean_skips_windows_junctions_cross_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulated Windows NTFS junctions must never be traversed or deleted even when is_symlink() is False."""
    cfg = AppConfig(base_dir=tmp_path)

    junc_hash_file = _write_bytes(tmp_path / "data/cache/junc_hash/coarse_v2/keep1.mp4", b"1" * 100)
    junc_coarse_file = _write_bytes(tmp_path / "data/cache/real_hash/coarse_v2/keep2.mp4", b"2" * 100)
    nested_junc_file = _write_bytes(tmp_path / "data/cache/real_hash/fine_v2/nested_junc/keep3.mp4", b"3" * 100)
    regular_fine_file = _write_bytes(tmp_path / "data/cache/real_hash/fine_v2/deletable.mp4", b"4" * 40)
    junc_archive_tmp = _write_bytes(tmp_path / "output/library/junc_sub/.keep.tmp_99.mp4", b"5" * 80)

    junction_path_objs = [
        tmp_path / "data/cache/junc_hash",
        tmp_path / "data/cache/real_hash/coarse_v2",
        tmp_path / "data/cache/real_hash/fine_v2/nested_junc",
        tmp_path / "output/library/junc_sub",
    ]
    junction_keys = {os.path.normcase(os.path.abspath(str(p))) for p in junction_path_objs}

    orig_lstat = os.lstat

    def fake_lstat(path: os.PathLike[str] | str) -> object:
        st = orig_lstat(path)
        if os.path.normcase(os.path.abspath(os.fspath(path))) in junction_keys:
            return SimpleNamespace(
                st_mode=st.st_mode,
                st_size=st.st_size,
                st_file_attributes=getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400),
                st_reparse_tag=getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003),
            )
        return st

    monkeypatch.setattr(os, "lstat", fake_lstat)

    for jp in junction_path_objs:
        assert not jp.is_symlink()
        assert _is_link_or_junction(jp) is True

    dry = clean_intermediate_artifacts(cfg, dry_run=True)
    # Only the single regular file inside fine_v2 should be counted (40 bytes)
    assert dry.total_files == 1
    assert dry.total_bytes == 40

    real = clean_intermediate_artifacts(cfg, dry_run=False)
    assert not regular_fine_file.exists()
    # Every file behind a junction must remain completely untouched
    assert junc_hash_file.exists()
    assert junc_coarse_file.exists()
    assert nested_junc_file.exists()
    assert junc_archive_tmp.exists()
    # fine_v2 could not be rmdir()'d because nested_junc was safely left intact
    assert any(p == tmp_path / "data/cache/real_hash/fine_v2" for p, _ in real.errors)


def test_clean_skips_cache_root_when_configured_path_is_junction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relative config.library.cache_dir pointing at a junction must not be resolved-through and wiped."""
    cfg = AppConfig(base_dir=tmp_path)
    victim = _write_bytes(tmp_path / "data/cache/h1/coarse_v2/keep.mp4", b"k" * 50)
    cache_root_key = os.path.normcase(os.path.abspath(str(tmp_path / "data/cache")))

    orig_lstat = os.lstat

    def fake_lstat(path: os.PathLike[str] | str) -> object:
        st = orig_lstat(path)
        if os.path.normcase(os.path.abspath(os.fspath(path))) == cache_root_key:
            return SimpleNamespace(
                st_mode=st.st_mode,
                st_size=st.st_size,
                st_file_attributes=getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400),
                st_reparse_tag=getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003),
            )
        return st

    monkeypatch.setattr(os, "lstat", fake_lstat)
    res = clean_intermediate_artifacts(cfg)
    assert res.total_files == 0
    assert victim.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows-only real NTFS junction test")
def test_clean_skips_real_windows_ntfs_junction(tmp_path: Path) -> None:
    cfg = AppConfig(base_dir=tmp_path)
    external = tmp_path / "external_data"
    precious = _write_bytes(external / "precious.mp4", b"precious")
    precious_tmp = _write_bytes(external / ".precious.tmp_1.mp4", b"precious_tmp")

    nested_parent = tmp_path / "data/cache/h_real/coarse_v2"
    nested_parent.mkdir(parents=True, exist_ok=True)
    junc = nested_parent / "linked_external"

    proc = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(junc), str(external)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        pytest.skip(f"Environment does not permit creating NTFS junctions: {proc.stderr.strip()}")

    assert not junc.is_symlink()
    assert _is_link_or_junction(junc) is True

    res = clean_intermediate_artifacts(cfg)
    assert precious.exists()
    assert precious_tmp.exists()
    assert res.errors  # coarse_v2 rmdir fails because junction was preserved


def test_clean_reports_scandir_permission_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _write_config_yaml(tmp_path)
    unreadable_coarse_sub = tmp_path / "data/cache/h1/coarse_v2/blocked"
    _write_bytes(unreadable_coarse_sub / "chunk.mp4", b"x" * 20)
    ok_chunk = _write_bytes(tmp_path / "data/cache/h1/coarse_v2/ok.mp4", b"y" * 30)
    unreadable_montage_sub = tmp_path / "output/montages/blocked_dir"
    unreadable_montage_sub.mkdir(parents=True, exist_ok=True)

    blocked_keys = {
        os.path.normcase(os.path.abspath(str(unreadable_coarse_sub))),
        os.path.normcase(os.path.abspath(str(unreadable_montage_sub))),
    }
    orig_scandir = os.scandir

    def fake_scandir(path: os.PathLike[str] | str = "."):
        if os.path.normcase(os.path.abspath(os.fspath(path))) in blocked_keys:
            raise PermissionError("access denied")
        return orig_scandir(path)

    monkeypatch.setattr(os, "scandir", fake_scandir)

    runner = CliRunner()
    dry = runner.invoke(cli.app, ["clean", "--config", str(cfg_path), "--dry-run"])
    assert dry.exit_code == 1
    assert "未能扫描" in dry.stdout
    assert ok_chunk.exists()

    real = runner.invoke(cli.app, ["clean", "--config", str(cfg_path)])
    assert real.exit_code == 1
    assert "未能删除" in real.stdout
    assert not ok_chunk.exists()


def test_keep_pending_fails_closed_and_uses_readonly_sqlite_uri(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _write_config_yaml(tmp_path)
    db_path = tmp_path / "data/highlights.db"
    cached_chunk = _write_bytes(tmp_path / "data/cache/h1/coarse_v2/c.mp4", b"c" * 32)

    # 1. Corrupt DB must abort --keep-pending without deleting anything
    _write_bytes(db_path, b"not a valid sqlite database")
    runner = CliRunner()
    corrupt_res = runner.invoke(cli.app, ["clean", "--config", str(cfg_path), "--keep-pending"])
    assert corrupt_res.exit_code == 1
    assert "清理已中止" in corrupt_res.stdout
    assert cached_chunk.exists()

    # 2. Real exclusive DB lock (rollback journal) must raise PendingStateReadError
    db_path.unlink()
    writer = sqlite3.connect(str(db_path), isolation_level=None)
    writer.execute("PRAGMA journal_mode=DELETE;")
    writer.execute("CREATE TABLE source_videos (id INTEGER PRIMARY KEY, file_hash TEXT, scan_complete INTEGER)")
    writer.execute("INSERT INTO source_videos VALUES (1, 'h1', 0)")
    writer.execute("BEGIN EXCLUSIVE")
    try:
        with pytest.raises(PendingStateReadError):
            load_pending_video_hashes(db_path, timeout_sec=0.05, busy_timeout_ms=50)
    finally:
        writer.execute("ROLLBACK")
        writer.close()

    # 3. Verify read-only URI + timeout=15.0 and fail-closed if review_windows query locks
    seen_connect: list[tuple[str, bool, float]] = []
    orig_connect = sqlite3.connect

    def recording_connect(database: str, *args, **kwargs):
        seen_connect.append((str(database), bool(kwargs.get("uri")), float(kwargs.get("timeout", -1))))
        return orig_connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", recording_connect)
    assert load_pending_video_hashes(db_path) == {"h1"}
    assert len(seen_connect) == 1
    uri_used, is_uri, timeout_used = seen_connect[0]
    assert is_uri is True
    assert uri_used.endswith("?mode=ro")
    assert timeout_used == 15.0

    # 4. Lock raised during review_windows query must fail closed (never swallowed)
    db_rw_path = tmp_path / "data/rw_locked.db"
    HighlightDatabase(db_rw_path)

    class _LockingConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def execute(self, sql: str, *args, **kwargs):
            if "FROM review_windows" in sql:
                raise sqlite3.OperationalError("database is locked")
            return self._inner.execute(sql, *args, **kwargs)

        def close(self) -> None:
            self._inner.close()

    monkeypatch.setattr(
        sqlite3,
        "connect",
        lambda database, *args, **kwargs: _LockingConn(orig_connect(database, *args, **kwargs)),
    )
    with pytest.raises(PendingStateReadError, match="database is locked"):
        load_pending_video_hashes(db_rw_path)

    # 5. Non-file DB path (directory) must fail closed
    dir_db = tmp_path / "dir_as_db"
    dir_db.mkdir()
    with pytest.raises(PendingStateReadError):
        load_pending_video_hashes(dir_db)

