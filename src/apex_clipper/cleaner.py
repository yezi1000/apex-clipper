"""Cleanup utilities for intermediate proxy, workflow, replay, and staging artifacts."""

from __future__ import annotations

import os
import sqlite3
import stat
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


class PendingStateReadError(RuntimeError):
    """Raised when pending scan state cannot be safely read from SQLite under --keep-pending."""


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
        return sum(stat_item.files_count for stat_item in self.by_scope.values())

    @property
    def total_dirs(self) -> int:
        return sum(stat_item.dirs_count for stat_item in self.by_scope.values()) + len(
            self.pruned_empty_dirs
        )

    @property
    def total_bytes(self) -> int:
        return sum(stat_item.bytes_freed for stat_item in self.by_scope.values())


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


_FILE_ATTRIBUTE_REPARSE_POINT: int = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
_IO_REPARSE_TAG_MOUNT_POINT: int = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)
_IO_REPARSE_TAG_SYMLINK: int = getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C)


def _is_link_or_junction(path: Path) -> bool:
    """Return True if path is a symlink or a Windows NTFS junction / mount point."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    reparse_tag = getattr(st, "st_reparse_tag", 0)
    return bool(
        (attrs & _FILE_ATTRIBUTE_REPARSE_POINT)
        and reparse_tag in (_IO_REPARSE_TAG_MOUNT_POINT, _IO_REPARSE_TAG_SYMLINK)
    )


def _resolve_dir_checking_links(config: AppConfig, rel_or_abs: str | Path) -> tuple[Path, bool]:
    """Resolve a configured directory without following links/junctions in the configured target."""
    p = Path(rel_or_abs)
    if p.is_absolute():
        target = Path(os.path.normpath(str(p)))
        return target, _is_link_or_junction(target)

    base = Path(os.path.normpath(str(config.base_dir)))
    target = Path(os.path.normpath(str(base / p)))
    if ".." not in p.parts:
        cur = base
        for part in p.parts:
            cur = cur / part
            if _is_link_or_junction(cur):
                return target, True
    return target, _is_link_or_junction(target)


def load_pending_video_hashes(
    db_path: Path,
    *,
    timeout_sec: float = 15.0,
    busy_timeout_ms: int = 5000,
) -> set[str]:
    """Read pending video hashes from SQLite in strict read-only mode (fail-closed on errors)."""
    if not db_path.exists() and not _is_link_or_junction(db_path):
        return set()
    if not db_path.is_file():
        raise PendingStateReadError(
            f"无法读取数据库以检查未完成扫描状态（目标不是普通文件）: {db_path}"
        )

    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=timeout_sec)
    except (sqlite3.Error, OSError) as exc:
        raise PendingStateReadError(
            f"无法以只读方式打开数据库 {db_path}，为防止误删未完成扫描缓存已中止清理: {exc}"
        ) from exc

    try:
        conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)};")
        tables = {
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }

        pending_video_ids: set[int] = set()
        if "review_windows" in tables:
            rw_cols = {
                str(r[1])
                for r in conn.execute("PRAGMA table_info(review_windows)").fetchall()
            }
            if "pending" in rw_cols:
                w_rows = conn.execute(
                    "SELECT DISTINCT video_id FROM review_windows WHERE pending = 1"
                ).fetchall()
                pending_video_ids = {int(r[0]) for r in w_rows}

        if "source_videos" not in tables:
            return set()

        cols = {
            str(r[1])
            for r in conn.execute("PRAGMA table_info(source_videos)").fetchall()
        }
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
    except (sqlite3.Error, OSError) as exc:
        raise PendingStateReadError(
            f"查询数据库未完成扫描状态失败 ({db_path})，为防止误删在跑缓存已中止清理: {exc}"
        ) from exc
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


def _measure_tree(
    root: Path,
    *,
    errors: list[tuple[Path, str]],
) -> tuple[int, int, int]:
    """Count regular files, directories (including root), and bytes without following links/junctions."""
    if _is_link_or_junction(root) or not root.is_dir():
        return 0, 0, 0
    try:
        with os.scandir(root) as it:
            entries = list(it)
    except OSError as exc:
        errors.append((root, str(exc)))
        return 0, 0, 0

    files_count = 0
    dirs_count = 1
    total_bytes = 0
    for entry in entries:
        epath = Path(entry.path)
        if _is_link_or_junction(epath):
            continue
        try:
            is_dir = entry.is_dir(follow_symlinks=False)
        except OSError as exc:
            errors.append((epath, str(exc)))
            continue
        if is_dir:
            sub_f, sub_d, sub_b = _measure_tree(epath, errors=errors)
            files_count += sub_f
            dirs_count += sub_d
            total_bytes += sub_b
        else:
            try:
                if entry.is_file(follow_symlinks=False):
                    total_bytes += int(entry.stat(follow_symlinks=False).st_size)
                    files_count += 1
            except OSError as exc:
                errors.append((epath, str(exc)))
    return files_count, dirs_count, total_bytes


def _remove_tree(root: Path) -> tuple[int, int, int, list[tuple[Path, str]]]:
    """Delete a directory tree safely without following symlinks or Windows NTFS junctions."""
    if _is_link_or_junction(root) or not root.is_dir():
        return 0, 0, 0, []
    files_count = 0
    dirs_count = 0
    total_bytes = 0
    errors: list[tuple[Path, str]] = []

    try:
        with os.scandir(root) as it:
            entries = list(it)
    except OSError as exc:
        errors.append((root, str(exc)))
        return 0, 0, 0, errors

    for entry in entries:
        epath = Path(entry.path)
        if _is_link_or_junction(epath):
            continue
        try:
            is_dir = entry.is_dir(follow_symlinks=False)
        except OSError as exc:
            errors.append((epath, str(exc)))
            continue
        if is_dir:
            sub_f, sub_d, sub_b, sub_errors = _remove_tree(epath)
            files_count += sub_f
            dirs_count += sub_d
            total_bytes += sub_b
            errors.extend(sub_errors)
        else:
            try:
                if not entry.is_file(follow_symlinks=False):
                    continue
                size = int(entry.stat(follow_symlinks=False).st_size)
                epath.unlink()
                files_count += 1
                total_bytes += size
            except OSError as exc:
                errors.append((epath, str(exc)))

    try:
        root.rmdir()
        dirs_count += 1
    except OSError as exc:
        errors.append((root, str(exc)))
    return files_count, dirs_count, total_bytes, errors


def _process_file_target(
    path: Path,
    stat_item: ScopeCleanupStat,
    *,
    dry_run: bool,
    errors: list[tuple[Path, str]],
) -> None:
    if _is_link_or_junction(path) or not path.is_file():
        return
    try:
        size = int(path.stat().st_size)
    except OSError as exc:
        errors.append((path, str(exc)))
        return
    if dry_run:
        stat_item.files_count += 1
        stat_item.bytes_freed += size
        stat_item.paths.append(path)
        return
    try:
        path.unlink()
        stat_item.files_count += 1
        stat_item.bytes_freed += size
        stat_item.paths.append(path)
    except OSError as exc:
        errors.append((path, str(exc)))


def _process_dir_target(
    path: Path,
    stat_item: ScopeCleanupStat,
    *,
    dry_run: bool,
    errors: list[tuple[Path, str]],
) -> None:
    if _is_link_or_junction(path) or not path.is_dir():
        return
    if dry_run:
        files_c, dirs_c, bytes_c = _measure_tree(path, errors=errors)
        stat_item.files_count += files_c
        stat_item.dirs_count += dirs_c
        stat_item.bytes_freed += bytes_c
        if files_c or dirs_c:
            stat_item.paths.append(path)
        return
    files_c, dirs_c, bytes_c, sub_errors = _remove_tree(path)
    stat_item.files_count += files_c
    stat_item.dirs_count += dirs_c
    stat_item.bytes_freed += bytes_c
    if files_c or dirs_c:
        stat_item.paths.append(path)
    errors.extend(sub_errors)


def _iter_temp_files(
    root: Path,
    *,
    excluded_dirs: list[Path],
    errors: list[tuple[Path, str]],
) -> list[Path]:
    """Find leftover atomic staging files under root without following links or NTFS junctions."""
    if _is_link_or_junction(root) or not root.is_dir():
        return []
    if _is_within_any(root, excluded_dirs):
        return []
    found: list[Path] = []
    try:
        with os.scandir(root) as it:
            entries = list(it)
    except OSError as exc:
        errors.append((root, str(exc)))
        return found

    for entry in entries:
        epath = Path(entry.path)
        if _is_link_or_junction(epath):
            continue
        try:
            is_dir = entry.is_dir(follow_symlinks=False)
        except OSError as exc:
            errors.append((epath, str(exc)))
            continue
        if is_dir:
            if _is_within_any(epath, excluded_dirs):
                continue
            found.extend(_iter_temp_files(epath, excluded_dirs=excluded_dirs, errors=errors))
        else:
            if _is_temp_staging_file(epath) and not _is_within_any(epath, excluded_dirs):
                found.append(epath)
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

    cache_dir, cache_is_link = _resolve_dir_checking_links(config, config.library.cache_dir)
    archive_dir, archive_is_link = _resolve_dir_checking_links(config, config.library.archive_dir)
    montage_dir, montage_is_link = _resolve_dir_checking_links(config, config.export.ffmpeg_output_dir)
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

    if cache_dir.is_dir() and not cache_is_link:
        if touch_video_dirs:
            try:
                cache_entries = sorted(cache_dir.iterdir(), key=lambda p: p.name)
            except OSError as exc:
                errors.append((cache_dir, str(exc)))
                cache_entries = []

            for entry in cache_entries:
                if _is_link_or_junction(entry) or not entry.is_dir():
                    continue
                if entry.name in RESERVED_CACHE_ROOT_DIRS:
                    continue
                video_hash_dirs.append(entry)

            for vdir in video_hash_dirs:
                if vdir.name in pending_hashes:
                    skipped_pending.append(vdir.name)
                    continue

                if "coarse" in by_scope:
                    stat_item = by_scope["coarse"]
                    for sub_name in COARSE_SUBDIR_NAMES:
                        sub = vdir / sub_name
                        if sub.is_dir() and not _is_link_or_junction(sub):
                            planned_dir_removals.append(sub)
                            _process_dir_target(sub, stat_item, dry_run=dry_run, errors=errors)
                    for fname in COARSE_FILE_NAMES:
                        fpath = vdir / fname
                        if fpath.is_file() and not _is_link_or_junction(fpath):
                            planned_file_removals.append(fpath)
                            _process_file_target(fpath, stat_item, dry_run=dry_run, errors=errors)

                if "fine" in by_scope:
                    stat_item = by_scope["fine"]
                    for sub_name in FINE_SUBDIR_NAMES:
                        sub = vdir / sub_name
                        if sub.is_dir() and not _is_link_or_junction(sub):
                            planned_dir_removals.append(sub)
                            _process_dir_target(sub, stat_item, dry_run=dry_run, errors=errors)

        if "runs" in by_scope:
            stat_item = by_scope["runs"]
            runs_dir = cache_dir / "antigravity_runs"
            if runs_dir.is_dir() and not _is_link_or_junction(runs_dir):
                planned_dir_removals.append(runs_dir)
                _process_dir_target(runs_dir, stat_item, dry_run=dry_run, errors=errors)
            for fname in ROOT_RUN_MANIFEST_NAMES:
                fpath = cache_dir / fname
                if fpath.is_file() and not _is_link_or_junction(fpath):
                    planned_file_removals.append(fpath)
                    _process_file_target(fpath, stat_item, dry_run=dry_run, errors=errors)

        if "eval" in by_scope:
            stat_item = by_scope["eval"]
            for sub_name in EVAL_SUBDIR_NAMES:
                sub = cache_dir / sub_name
                if sub.is_dir() and not _is_link_or_junction(sub):
                    planned_dir_removals.append(sub)
                    _process_dir_target(sub, stat_item, dry_run=dry_run, errors=errors)

    if "temp" in by_scope:
        stat_item = by_scope["temp"]
        excluded = list(planned_dir_removals)
        if keep_pending:
            excluded.extend(vdir for vdir in video_hash_dirs if vdir.name in pending_hashes)

        seen_roots: list[Path] = []
        for root, is_link in (
            (cache_dir, cache_is_link),
            (archive_dir, archive_is_link),
            (montage_dir, montage_is_link),
        ):
            if is_link or not root.is_dir():
                continue
            resolved = root.resolve()
            if resolved in seen_roots:
                continue
            seen_roots.append(resolved)
            for fpath in _iter_temp_files(root, excluded_dirs=excluded, errors=errors):
                if fpath in planned_file_removals:
                    continue
                planned_file_removals.append(fpath)
                _process_file_target(fpath, stat_item, dry_run=dry_run, errors=errors)

    if touch_video_dirs and cache_dir.is_dir() and not cache_is_link:
        for vdir in video_hash_dirs:
            if not vdir.exists() or vdir.name in pending_hashes:
                continue
            if dry_run:
                try:
                    remaining = [
                        child
                        for child in vdir.iterdir()
                        if child not in planned_dir_removals and child not in planned_file_removals
                    ]
                    if not remaining:
                        pruned_empty_dirs.append(vdir)
                except OSError as exc:
                    errors.append((vdir, str(exc)))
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
