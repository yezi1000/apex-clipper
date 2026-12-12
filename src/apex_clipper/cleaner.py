"""Cleanup utilities for intermediate proxy, workflow, replay, and staging artifacts."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from .config import AppConfig

CLEAN_SCOPES: tuple[str, ...] = ("coarse", "fine", "runs", "eval", "temp")

SCOPE_LABELS: dict[str, str] = {
    "coarse": "Stage 1 粗扫代理",
    "fine": "Stage 2 精析代理",
    "runs": "工作流与桥接清单",
    "eval": "回放与评测缓存",
    "temp": "残留临时文件",
}

RESERVED_CACHE_ROOT_DIRS: frozenset[str] = frozenset(
    {"antigravity_runs", "bad_case_replay", "eval_coarse_fine"}
)

COARSE_SUBDIR_NAMES: tuple[str, ...] = ("coarse_v2", "coarse")
COARSE_FILE_NAMES: tuple[str, ...] = ("stage1_candidates.json", "stage1_candidates_v2.json")
FINE_SUBDIR_NAMES: tuple[str, ...] = ("fine_v2", "fine")
ROOT_RUN_MANIFEST_NAMES: tuple[str, ...] = (
    "antigravity_coarse_manifest.json",
    "antigravity_fine_manifest.json",
    "coarse_manifest.json",
    "coarse_results.json",
    "fine_manifest.json",
    "fine_results.json",
    "replay_fine_manifest.json",
)
EVAL_SUBDIR_NAMES: tuple[str, ...] = ("bad_case_replay", "eval_coarse_fine")


@dataclass
class ScopeCleanupStat:
    """Cleanup counters and affected paths for one artifact category."""

    scope: str
    label: str
    files_count: int = 0
    dirs_count: int = 0
    bytes_freed: int = 0
    paths: list[Path] = field(default_factory=list)


@dataclass
class CleanupResult:
    """Summary returned after previewing or deleting intermediate artifacts."""

    dry_run: bool
    scopes: tuple[str, ...]
    by_scope: dict[str, ScopeCleanupStat]
    pruned_empty_dirs: list[Path] = field(default_factory=list)
    skipped_pending_hashes: list[str] = field(default_factory=list)
    errors: list[tuple[Path, str]] = field(default_factory=list)

    @property
    def total_files(self) -> int:
        return sum(stat.files_count for stat in self.by_scope.values())

    @property
    def total_dirs(self) -> int:
        return sum(stat.dirs_count for stat in self.by_scope.values()) + len(self.pruned_empty_dirs)

    @property
    def total_bytes(self) -> int:
        return sum(stat.bytes_freed for stat in self.by_scope.values())


def resolve_scopes(scopes: Optional[Iterable[str]] = None) -> tuple[str, ...]:
    """Validate and normalize requested cleanup scopes, defaulting to all scopes."""
    if not scopes:
        return CLEAN_SCOPES
    selected = {s.strip().lower() for s in scopes if s and s.strip()}
    if not selected:
        return CLEAN_SCOPES
    unknown = sorted(selected - set(CLEAN_SCOPES))
    if unknown:
        raise ValueError(f"不支持的清理类别: {', '.join(unknown)}")
    return tuple(scope for scope in CLEAN_SCOPES if scope in selected)


def load_pending_video_hashes(db_path: Path) -> set[str]:
    """Return file hashes for videos whose scans are incomplete without creating a DB."""
    if not db_path.is_file():
        return set()
    try:
        conn = sqlite3.connect(str(db_path))
    except sqlite3.Error:
        return set()
    try:
        pending_video_ids: set[int] = set()
        try:
            w_rows = conn.execute(
                "SELECT DISTINCT video_id FROM review_windows WHERE pending = 1"
            ).fetchall()
            pending_video_ids = {int(r[0]) for r in w_rows}
        except sqlite3.DatabaseError:
            pass

        cols = {
            str(r[1])
            for r in conn.execute("PRAGMA table_info(source_videos)").fetchall()
        }
        if not cols:
            return set()
        if "scan_complete" in cols:
            rows = conn.execute(
                "SELECT id, file_hash, scan_complete FROM source_videos"
            ).fetchall()
            use_scan_complete = True
        elif "highlight_count" in cols:
            rows = conn.execute(
                "SELECT id, file_hash, highlight_count FROM source_videos"
            ).fetchall()
            use_scan_complete = False
        else:
            rows = conn.execute(
                "SELECT id, file_hash, 0 FROM source_videos"
            ).fetchall()
            use_scan_complete = False

        pending_hashes: set[str] = set()
        for vid, file_hash, status_val in rows:
            if not file_hash:
                continue
            val = int(status_val or 0)
            is_complete = (val != 0) if use_scan_complete else (val > 0)
            if not is_complete or int(vid) in pending_video_ids:
                pending_hashes.add(str(file_hash))
        return pending_hashes
    except sqlite3.DatabaseError:
        return set()
    finally:
        conn.close()


def _is_temp_staging_file(path: Path) -> bool:
    name = path.name
    return ".tmp_" in name and name.startswith(".")


def _is_within_any(path: Path, roots: list[Path]) -> bool:
    for root in roots:
        if path == root or root in path.parents:
            return True
    return False


def _measure_tree(root: Path) -> tuple[int, int, int]:
    """Count regular files, directories (including root), and bytes without following symlinks."""
    if root.is_symlink() or not root.is_dir():
        return 0, 0, 0
    files_count = 0
    dirs_count = 1
    total_bytes = 0
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        current = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in dirnames:
            sub = current / dname
            if not sub.is_symlink():
                dirs_count += 1
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in filenames:
            fpath = current / fname
            if fpath.is_symlink():
                continue
            try:
                total_bytes += int(fpath.stat().st_size)
                files_count += 1
            except OSError:
                continue
    return files_count, dirs_count, total_bytes


def _remove_tree(root: Path) -> tuple[int, int, int, list[tuple[Path, str]]]:
    """Delete a directory tree safely, reporting locked/unremovable paths instead of aborting."""
    if root.is_symlink() or not root.is_dir():
        return 0, 0, 0, []
    files_count = 0
    dirs_count = 0
    total_bytes = 0
    errors: list[tuple[Path, str]] = []

    for dirpath, dirnames, filenames in os.walk(root, topdown=False, followlinks=False):
        current = Path(dirpath)
        for fname in filenames:
            fpath = current / fname
            if fpath.is_symlink():
                continue
            try:
                size = int(fpath.stat().st_size)
                fpath.unlink()
                files_count += 1
                total_bytes += size
            except OSError as exc:
                errors.append((fpath, str(exc)))
        for dname in dirnames:
            sub = current / dname
            if sub.is_symlink():
                continue
            try:
                sub.rmdir()
                dirs_count += 1
            except OSError as exc:
                errors.append((sub, str(exc)))

    try:
        root.rmdir()
        dirs_count += 1
    except OSError as exc:
        errors.append((root, str(exc)))
    return files_count, dirs_count, total_bytes, errors


def _process_file_target(
    path: Path,
    stat: ScopeCleanupStat,
    *,
    dry_run: bool,
    errors: list[tuple[Path, str]],
) -> None:
    if path.is_symlink() or not path.is_file():
        return
    try:
        size = int(path.stat().st_size)
    except OSError as exc:
        errors.append((path, str(exc)))
        return
    if dry_run:
        stat.files_count += 1
        stat.bytes_freed += size
        stat.paths.append(path)
        return
    try:
        path.unlink()
        stat.files_count += 1
        stat.bytes_freed += size
        stat.paths.append(path)
    except OSError as exc:
        errors.append((path, str(exc)))


def _process_dir_target(
    path: Path,
    stat: ScopeCleanupStat,
    *,
    dry_run: bool,
    errors: list[tuple[Path, str]],
) -> None:
    if path.is_symlink() or not path.is_dir():
        return
    if dry_run:
        files_c, dirs_c, bytes_c = _measure_tree(path)
        stat.files_count += files_c
        stat.dirs_count += dirs_c
        stat.bytes_freed += bytes_c
        stat.paths.append(path)
        return
    files_c, dirs_c, bytes_c, sub_errors = _remove_tree(path)
    stat.files_count += files_c
    stat.dirs_count += dirs_c
    stat.bytes_freed += bytes_c
    if files_c or dirs_c:
        stat.paths.append(path)
    errors.extend(sub_errors)


def _iter_temp_files(root: Path, *, excluded_dirs: list[Path]) -> list[Path]:
    """Find leftover atomic staging files under root without following symlinks."""
    if root.is_symlink() or not root.is_dir():
        return []
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = [
            dname
            for dname in dirnames
            if not (current / dname).is_symlink() and not _is_within_any(current / dname, excluded_dirs)
        ]
        for fname in filenames:
            fpath = current / fname
            if fpath.is_symlink():
                continue
            if _is_temp_staging_file(fpath) and not _is_within_any(fpath, excluded_dirs):
                found.append(fpath)
    return found


def clean_intermediate_artifacts(
    config: AppConfig,
    *,
    scopes: Optional[Iterable[str]] = None,
    dry_run: bool = False,
    keep_pending: bool = False,
) -> CleanupResult:
    """Clean intermediate cache, workflow runs, replay proxies, and staging temp files."""
    active_scopes = resolve_scopes(scopes)
    by_scope = {
        scope: ScopeCleanupStat(scope=scope, label=SCOPE_LABELS[scope])
        for scope in active_scopes
    }

    cache_dir = config.resolve_path(config.library.cache_dir)
    archive_dir = config.resolve_path(config.library.archive_dir)
    montage_dir = config.resolve_path(config.export.ffmpeg_output_dir)
    db_path = config.resolve_path(config.library.db_path)

    touch_video_dirs = any(s in by_scope for s in ("coarse", "fine", "temp"))
    pending_hashes = (
        load_pending_video_hashes(db_path) if (keep_pending and touch_video_dirs) else set()
    )
    skipped_pending: list[str] = []
    errors: list[tuple[Path, str]] = []
    pruned_empty_dirs: list[Path] = []

    planned_dir_removals: list[Path] = []
    planned_file_removals: list[Path] = []
    video_hash_dirs: list[Path] = []

    if cache_dir.is_dir() and not cache_dir.is_symlink():
        if touch_video_dirs:
            for entry in sorted(cache_dir.iterdir(), key=lambda p: p.name):
                if entry.is_symlink() or not entry.is_dir():
                    continue
                if entry.name in RESERVED_CACHE_ROOT_DIRS:
                    continue
                video_hash_dirs.append(entry)

            for vdir in video_hash_dirs:
                if vdir.name in pending_hashes:
                    skipped_pending.append(vdir.name)
                    continue

                if "coarse" in by_scope:
                    stat = by_scope["coarse"]
                    for sub_name in COARSE_SUBDIR_NAMES:
                        sub = vdir / sub_name
                        if sub.is_dir() and not sub.is_symlink():
                            planned_dir_removals.append(sub)
                            _process_dir_target(sub, stat, dry_run=dry_run, errors=errors)
                    for fname in COARSE_FILE_NAMES:
                        fpath = vdir / fname
                        if fpath.is_file() and not fpath.is_symlink():
                            planned_file_removals.append(fpath)
                            _process_file_target(fpath, stat, dry_run=dry_run, errors=errors)

                if "fine" in by_scope:
                    stat = by_scope["fine"]
                    for sub_name in FINE_SUBDIR_NAMES:
                        sub = vdir / sub_name
                        if sub.is_dir() and not sub.is_symlink():
                            planned_dir_removals.append(sub)
                            _process_dir_target(sub, stat, dry_run=dry_run, errors=errors)

        if "runs" in by_scope:
            stat = by_scope["runs"]
            runs_dir = cache_dir / "antigravity_runs"
            if runs_dir.is_dir() and not runs_dir.is_symlink():
                planned_dir_removals.append(runs_dir)
                _process_dir_target(runs_dir, stat, dry_run=dry_run, errors=errors)
            for fname in ROOT_RUN_MANIFEST_NAMES:
                fpath = cache_dir / fname
                if fpath.is_file() and not fpath.is_symlink():
                    planned_file_removals.append(fpath)
                    _process_file_target(fpath, stat, dry_run=dry_run, errors=errors)

        if "eval" in by_scope:
            stat = by_scope["eval"]
            for sub_name in EVAL_SUBDIR_NAMES:
                sub = cache_dir / sub_name
                if sub.is_dir() and not sub.is_symlink():
                    planned_dir_removals.append(sub)
                    _process_dir_target(sub, stat, dry_run=dry_run, errors=errors)

    if "temp" in by_scope:
        stat = by_scope["temp"]
        excluded = list(planned_dir_removals)
        if keep_pending:
            excluded.extend(vdir for vdir in video_hash_dirs if vdir.name in pending_hashes)

        seen_roots: list[Path] = []
        for root in (cache_dir, archive_dir, montage_dir):
            resolved = root.resolve() if root.exists() else root
            if resolved in seen_roots:
                continue
            seen_roots.append(resolved)
            for fpath in _iter_temp_files(root, excluded_dirs=excluded):
                if fpath in planned_file_removals:
                    continue
                planned_file_removals.append(fpath)
                _process_file_target(fpath, stat, dry_run=dry_run, errors=errors)

    if touch_video_dirs and cache_dir.is_dir() and not cache_dir.is_symlink():
        for vdir in video_hash_dirs:
            if not vdir.exists() or vdir.name in pending_hashes:
                continue
            if dry_run:
                remaining = [
                    child
                    for child in vdir.iterdir()
                    if child not in planned_dir_removals and child not in planned_file_removals
                ]
                if not remaining:
                    pruned_empty_dirs.append(vdir)
            else:
                try:
                    if not any(vdir.iterdir()):
                        vdir.rmdir()
                        pruned_empty_dirs.append(vdir)
                except OSError as exc:
                    errors.append((vdir, str(exc)))

    return CleanupResult(
        dry_run=dry_run,
        scopes=active_scopes,
        by_scope=by_scope,
        pruned_empty_dirs=pruned_empty_dirs,
        skipped_pending_hashes=sorted(skipped_pending),
        errors=errors,
    )
