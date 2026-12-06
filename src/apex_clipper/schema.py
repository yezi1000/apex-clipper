"""Centralized SQLite DDL definitions and idempotent schema/asset migration helpers."""

from __future__ import annotations

import json
import sqlite3
from typing import Callable, Optional
import warnings


SOURCE_TABLE = """
CREATE TABLE IF NOT EXISTS source_videos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path TEXT UNIQUE,
    file_name TEXT NOT NULL,
    file_hash TEXT NOT NULL,
    duration_sec REAL NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    fps REAL NOT NULL,
    scanned_at TEXT NOT NULL,
    highlight_count INTEGER NOT NULL DEFAULT 0,
    scan_complete INTEGER NOT NULL DEFAULT 0
);
"""

SCHEMA_SQL = SOURCE_TABLE + """

CREATE TABLE IF NOT EXISTS highlights (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL,
    source_video TEXT NOT NULL,
    video_name TEXT NOT NULL,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    peak_moment_sec REAL NOT NULL,
    duration_sec REAL NOT NULL,
    score REAL NOT NULL,
    category TEXT NOT NULL,
    knock_count INTEGER NOT NULL DEFAULT 0,
    headshot_count INTEGER NOT NULL DEFAULT 0,
    is_squad_wipe INTEGER NOT NULL DEFAULT 0,
    is_clutch INTEGER NOT NULL DEFAULT 0,
    is_shield_swap INTEGER NOT NULL DEFAULT 0,
    has_movement_tech INTEGER NOT NULL DEFAULT 0,
    legend TEXT NOT NULL DEFAULT '未知',
    weapons_json TEXT NOT NULL DEFAULT '[]',
    tags_json TEXT NOT NULL DEFAULT '[]',
    hook_caption TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT '',
    kills_json TEXT NOT NULL DEFAULT '[]',
    archive_path TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY(video_id) REFERENCES source_videos(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_highlights_score ON highlights(score DESC);
CREATE INDEX IF NOT EXISTS idx_highlights_category ON highlights(category);
CREATE INDEX IF NOT EXISTS idx_highlights_video ON highlights(video_id);

CREATE TABLE IF NOT EXISTS scan_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER,
    video_name TEXT NOT NULL,
    stage TEXT NOT NULL,
    model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    tool_use_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    thought_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    cost_cny REAL NOT NULL DEFAULT 0.0,
    response_status TEXT NOT NULL DEFAULT 'unknown',
    recorded_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_scan_usage_video ON scan_usage(video_id);
"""

REVIEW_SCHEMA = """
CREATE TABLE IF NOT EXISTS coarse_runs(video_id INTEGER PRIMARY KEY REFERENCES source_videos(id));
CREATE TABLE IF NOT EXISTS review_windows(
 id INTEGER PRIMARY KEY AUTOINCREMENT, video_id INTEGER NOT NULL REFERENCES source_videos(id),
 start REAL NOT NULL, end REAL NOT NULL, hint TEXT NOT NULL, manual INTEGER NOT NULL DEFAULT 0,
 source_strategy TEXT NOT NULL DEFAULT '', coarse_run_id TEXT NOT NULL DEFAULT '',
 result TEXT, pending INTEGER NOT NULL DEFAULT 1,
 raw_result TEXT, rule_result TEXT,
 model TEXT NOT NULL DEFAULT '', prompt_version TEXT NOT NULL DEFAULT '',
 schema_version TEXT NOT NULL DEFAULT '', rule_version TEXT NOT NULL DEFAULT '',
 analyzed_at TEXT NOT NULL DEFAULT '',
 UNIQUE(video_id,start,end)
);
CREATE TABLE IF NOT EXISTS coarse_scan_batches(
 run_id TEXT PRIMARY KEY,
 video_id INTEGER NOT NULL REFERENCES source_videos(id) ON DELETE CASCADE,
 file_hash TEXT NOT NULL,
 strategy TEXT NOT NULL,
 params_json TEXT NOT NULL DEFAULT '{}',
 windows_json TEXT NOT NULL DEFAULT '[]',
 created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_coarse_batches_lookup
 ON coarse_scan_batches(file_hash, strategy, created_at);
CREATE TABLE IF NOT EXISTS window_events(
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 window_id INTEGER NOT NULL REFERENCES review_windows(id) ON DELETE CASCADE,
 video_id INTEGER NOT NULL REFERENCES source_videos(id) ON DELETE CASCADE,
 event_time_sec REAL NOT NULL,
 rel_time_sec REAL NOT NULL,
 event_type TEXT NOT NULL,
 weapon TEXT NOT NULL DEFAULT '未知',
 is_headshot INTEGER NOT NULL DEFAULT 0,
 is_one_clip INTEGER NOT NULL DEFAULT 0,
 note TEXT NOT NULL DEFAULT '',
 raw_attribution TEXT NOT NULL,
 attribution TEXT NOT NULL,
 conflict INTEGER NOT NULL DEFAULT 0,
 rule_action TEXT NOT NULL DEFAULT 'kept',
 rule_reason TEXT NOT NULL DEFAULT '',
 before_frame_sec REAL,
 after_frame_sec REAL,
 evidence_json TEXT NOT NULL DEFAULT '{}',
 rule_version TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_window_events_window ON window_events(window_id);
CREATE INDEX IF NOT EXISTS idx_window_events_video_time ON window_events(video_id, event_time_sec);
CREATE TABLE IF NOT EXISTS coarse_chunks(
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 video_id INTEGER NOT NULL REFERENCES source_videos(id) ON DELETE CASCADE,
 file_hash TEXT NOT NULL,
 chunk_index INTEGER NOT NULL,
 start_sec REAL NOT NULL,
 end_sec REAL NOT NULL,
 duration_sec REAL NOT NULL,
 proxy_signature TEXT NOT NULL,
 model TEXT NOT NULL,
 prompt_version TEXT NOT NULL,
 schema_version TEXT NOT NULL,
 coarse_signature TEXT NOT NULL,
 skipped_silence INTEGER NOT NULL DEFAULT 0,
 result_json TEXT NOT NULL,
 reuse_count INTEGER NOT NULL DEFAULT 0,
 created_at TEXT NOT NULL,
 last_reused_at TEXT NOT NULL DEFAULT '',
 UNIQUE(file_hash, start_sec, end_sec, coarse_signature)
);
CREATE INDEX IF NOT EXISTS idx_coarse_chunks_lookup ON coarse_chunks(file_hash, coarse_signature);
CREATE TABLE IF NOT EXISTS scan_uploads(
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 video_id INTEGER REFERENCES source_videos(id) ON DELETE CASCADE,
 video_name TEXT NOT NULL,
 file_hash TEXT NOT NULL DEFAULT '',
 stage TEXT NOT NULL,
 proxy_key TEXT NOT NULL DEFAULT '',
 proxy_path TEXT NOT NULL DEFAULT '',
 bytes_uploaded INTEGER NOT NULL DEFAULT 0,
 is_duplicate INTEGER NOT NULL DEFAULT 0,
 remote_name TEXT NOT NULL DEFAULT '',
 reason TEXT NOT NULL DEFAULT 'initial',
 scan_run_id TEXT NOT NULL DEFAULT '',
 recorded_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_scan_uploads_video ON scan_uploads(video_id);
CREATE INDEX IF NOT EXISTS idx_scan_uploads_dedup ON scan_uploads(file_hash, stage, proxy_key);
CREATE TABLE IF NOT EXISTS review_edits(key TEXT PRIMARY KEY, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cut_lists(
 id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, items TEXT NOT NULL DEFAULT '[]',
 revision INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS schema_meta(
 key TEXT PRIMARY KEY,
 value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS review_assets(
 key TEXT PRIMARY KEY,
 video_id INTEGER NOT NULL REFERENCES source_videos(id) ON DELETE CASCADE,
 kind TEXT NOT NULL,
 source_kind TEXT NOT NULL DEFAULT 'window',
 window_id INTEGER REFERENCES review_windows(id) ON DELETE CASCADE,
 start_sec REAL NOT NULL,
 end_sec REAL NOT NULL,
 peak_moment_sec REAL NOT NULL,
 duration_sec REAL NOT NULL,
 score REAL NOT NULL DEFAULT 0.0,
 is_valid_scene INTEGER NOT NULL DEFAULT 0,
 category TEXT NOT NULL DEFAULT '',
 knock_count INTEGER NOT NULL DEFAULT 0,
 headshot_count INTEGER NOT NULL DEFAULT 0,
 is_squad_wipe INTEGER NOT NULL DEFAULT 0,
 is_clutch INTEGER NOT NULL DEFAULT 0,
 is_shield_swap INTEGER NOT NULL DEFAULT 0,
 has_movement_tech INTEGER NOT NULL DEFAULT 0,
 is_one_clip INTEGER NOT NULL DEFAULT 0,
 legend TEXT NOT NULL DEFAULT '未知',
 hook_caption TEXT NOT NULL DEFAULT '',
 search_text TEXT NOT NULL DEFAULT '',
 recommended INTEGER NOT NULL DEFAULT 0,
 uncertain INTEGER NOT NULL DEFAULT 0,
 confirmed INTEGER NOT NULL DEFAULT 0,
 needs_match INTEGER NOT NULL DEFAULT 0,
 trimmed INTEGER NOT NULL DEFAULT 0,
 status TEXT NOT NULL DEFAULT 'new',
 conflict INTEGER NOT NULL DEFAULT 0,
 raw_attribution TEXT NOT NULL DEFAULT '',
 rule_action TEXT NOT NULL DEFAULT '',
 rule_reason TEXT NOT NULL DEFAULT '',
 before_frame_sec REAL,
 after_frame_sec REAL,
 anchor_json TEXT NOT NULL DEFAULT '[]',
 record_json TEXT NOT NULL,
 extra_json TEXT NOT NULL DEFAULT '{}',
 updated_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_review_assets_filter
 ON review_assets(status, video_id, kind, recommended, uncertain);
CREATE INDEX IF NOT EXISTS idx_review_assets_time
 ON review_assets(video_id, peak_moment_sec);
CREATE INDEX IF NOT EXISTS idx_review_assets_score
 ON review_assets(score DESC, video_id, peak_moment_sec);
CREATE INDEX IF NOT EXISTS idx_review_assets_window
 ON review_assets(window_id);
CREATE INDEX IF NOT EXISTS idx_review_assets_unmatched
 ON review_assets(video_id) WHERE needs_match=1;
CREATE TABLE IF NOT EXISTS asset_weapons(
 asset_key TEXT NOT NULL REFERENCES review_assets(key) ON DELETE CASCADE,
 weapon TEXT NOT NULL,
 PRIMARY KEY(asset_key, weapon)
);
CREATE INDEX IF NOT EXISTS idx_asset_weapons_weapon ON asset_weapons(weapon);
CREATE TABLE IF NOT EXISTS review_annotations(
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 video_id INTEGER REFERENCES source_videos(id) ON DELETE SET NULL,
 video_hash TEXT NOT NULL,
 video_name TEXT NOT NULL DEFAULT '',
 source_video TEXT NOT NULL DEFAULT '',
 asset_key TEXT NOT NULL DEFAULT '',
 window_id INTEGER REFERENCES review_windows(id) ON DELETE SET NULL,
 window_start_sec REAL,
 window_end_sec REAL,
 window_hint TEXT NOT NULL DEFAULT '',
 source_time_sec REAL NOT NULL,
 start_sec REAL NOT NULL,
 peak_sec REAL NOT NULL,
 end_sec REAL NOT NULL,
 case_type TEXT NOT NULL,
 is_missed INTEGER NOT NULL DEFAULT 0,
 expected_attribution TEXT NOT NULL DEFAULT '',
 expected_event_type TEXT NOT NULL DEFAULT '',
 expected_weapon TEXT NOT NULL DEFAULT '',
 note TEXT NOT NULL DEFAULT '',
 active INTEGER NOT NULL DEFAULT 1,
 raw_model_output_json TEXT,
 rule_output_json TEXT,
 model_judgment_json TEXT NOT NULL DEFAULT '{}',
 model TEXT NOT NULL DEFAULT '',
 prompt_version TEXT NOT NULL DEFAULT '',
 schema_version TEXT NOT NULL DEFAULT '',
 rule_version TEXT NOT NULL DEFAULT '',
 revision INTEGER NOT NULL DEFAULT 1,
 created_at TEXT NOT NULL,
 updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_annotations_video ON review_annotations(video_hash, active, peak_sec);
CREATE INDEX IF NOT EXISTS idx_annotations_vid_id ON review_annotations(video_id, active, peak_sec);
CREATE TABLE IF NOT EXISTS annotation_revisions(
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 annotation_id INTEGER NOT NULL REFERENCES review_annotations(id) ON DELETE CASCADE,
 revision INTEGER NOT NULL,
 action TEXT NOT NULL,
 snapshot_json TEXT NOT NULL,
 created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_annotation_revisions_ann ON annotation_revisions(annotation_id, revision);
"""

FULL_SCHEMA_SQL = SCHEMA_SQL + REVIEW_SCHEMA


def apply_schema_and_column_migrations(conn: sqlite3.Connection) -> None:
    """Create all tables/indexes and run idempotent column-level migrations inside an immediate transaction."""
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.executescript(FULL_SCHEMA_SQL)
    # SQLite requires a table rebuild to make the legacy unique path nullable.
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("BEGIN IMMEDIATE")
    columns = [row["name"] for row in conn.execute("PRAGMA table_info(source_videos)")]
    if "scan_complete" not in columns:
        conn.execute(SOURCE_TABLE.replace("source_videos", "new_source_videos"))
        fields = ", ".join(columns)
        conn.execute(
            f"INSERT INTO new_source_videos ({fields}, scan_complete) "
            f"SELECT {fields}, highlight_count > 0 FROM source_videos"
        )
        conn.execute("DROP TABLE source_videos")
        conn.execute("ALTER TABLE new_source_videos RENAME TO source_videos")
    if "response_status" not in {r["name"] for r in conn.execute("PRAGMA table_info(scan_usage)")}:
        conn.execute("ALTER TABLE scan_usage ADD COLUMN response_status TEXT NOT NULL DEFAULT 'unknown'")
    rw_cols = {r["name"] for r in conn.execute("PRAGMA table_info(review_windows)")}
    for col_name, col_ddl in (
        ("source_strategy", "TEXT NOT NULL DEFAULT ''"),
        ("coarse_run_id", "TEXT NOT NULL DEFAULT ''"),
        ("raw_result", "TEXT"),
        ("rule_result", "TEXT"),
        ("model", "TEXT NOT NULL DEFAULT ''"),
        ("prompt_version", "TEXT NOT NULL DEFAULT ''"),
        ("schema_version", "TEXT NOT NULL DEFAULT ''"),
        ("rule_version", "TEXT NOT NULL DEFAULT ''"),
        ("analyzed_at", "TEXT NOT NULL DEFAULT ''"),
    ):
        if col_name not in rw_cols:
            conn.execute(f"ALTER TABLE review_windows ADD COLUMN {col_name} {col_ddl}")
    up_cols = {r["name"] for r in conn.execute("PRAGMA table_info(scan_uploads)")}
    if "scan_run_id" not in up_cols:
        conn.execute("ALTER TABLE scan_uploads ADD COLUMN scan_run_id TEXT NOT NULL DEFAULT ''")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_scan_uploads_run ON scan_uploads(file_hash, scan_run_id, stage)"
    )
    ann_cols = {r["name"] for r in conn.execute("PRAGMA table_info(review_annotations)")}
    if "window_hint" not in ann_cols:
        conn.execute("ALTER TABLE review_annotations ADD COLUMN window_hint TEXT NOT NULL DEFAULT ''")


def migrate_review_assets_with_sync(
    conn: sqlite3.Connection,
    *,
    sync_video_fn: Callable[..., int],
    threshold: float = 5.5,
    failures_out: Optional[list[dict]] = None,
) -> bool:
    """One-time lossless migration populating/backfilling review_assets (v2 backfills kill event_type).

    Isolates per-video failures with SQLite SAVEPOINTs so one corrupted video never blocks opening the DB.
    """
    v2_row = conn.execute(
        "SELECT value FROM schema_meta WHERE key = 'review_assets_v2'"
    ).fetchone()
    v2_done = v2_row is not None and v2_row["value"] == "1"
    if v2_done and conn.execute("SELECT 1 FROM schema_meta WHERE key='scene_conflict_v1'").fetchone():
        return False

    v1_row = conn.execute(
        "SELECT value FROM schema_meta WHERE key = 'review_assets_v1'"
    ).fetchone()
    already_v1 = v1_row is not None and v1_row["value"] == "1"

    if v2_row is not None and v2_row["value"] == "partial":
        prev_row = conn.execute(
            "SELECT value FROM schema_meta WHERE key = 'review_assets_v2_failed_videos'"
        ).fetchone()
        prev_failed = json.loads(prev_row["value"]) if prev_row and prev_row["value"] else []
        prev_ids = [int(item["video_id"]) for item in prev_failed if "video_id" in item]
        if prev_ids:
            placeholders = ",".join("?" for _ in prev_ids)
            video_ids = [
                int(r["id"])
                for r in conn.execute(
                    f"SELECT id FROM source_videos WHERE file_path IS NOT NULL AND id IN ({placeholders}) ORDER BY id",
                    prev_ids,
                ).fetchall()
            ]
        else:
            video_ids = []
    elif v2_done:
        video_ids = [
            int(r["video_id"])
            for r in conn.execute(
                "SELECT DISTINCT video_id FROM review_windows WHERE rule_result LIKE '%flagged_conflict%'"
            )
        ]
    elif already_v1:
        # Backfill only videos backed by persisted windows or highlights so synthetic direct-seeded
        # review_assets without source windows are untouched.
        video_ids = [
            int(r["id"])
            for r in conn.execute(
                """
                SELECT DISTINCT sv.id
                FROM source_videos sv
                WHERE sv.file_path IS NOT NULL
                  AND (
                      EXISTS (SELECT 1 FROM review_windows rw WHERE rw.video_id = sv.id)
                      OR EXISTS (SELECT 1 FROM highlights h WHERE h.video_id = sv.id)
                  )
                ORDER BY sv.id
                """
            ).fetchall()
        ]
    else:
        video_ids = [
            int(r["id"])
            for r in conn.execute(
                "SELECT id FROM source_videos WHERE file_path IS NOT NULL ORDER BY id"
            ).fetchall()
        ]

    failed: list[dict] = []
    for vid in video_ids:
        sp = f"migrate_review_assets_vid_{int(vid)}"
        conn.execute(f"SAVEPOINT {sp}")
        try:
            sync_video_fn(conn, vid, threshold=threshold)
        except Exception as exc:
            conn.execute(f"ROLLBACK TO SAVEPOINT {sp}")
            conn.execute(f"RELEASE SAVEPOINT {sp}")
            failed.append({"video_id": int(vid), "error": f"{type(exc).__name__}: {exc}"})
        else:
            conn.execute(f"RELEASE SAVEPOINT {sp}")

    conn.execute(
        "INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('review_assets_v1', '1')"
    )
    if failed:
        conn.execute(
            "INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('review_assets_v2', 'partial')"
        )
        conn.execute(
            "INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('review_assets_v2_failed_videos', ?)",
            (json.dumps(failed, ensure_ascii=False),),
        )
        if failures_out is not None:
            failures_out.extend(failed)
        warnings.warn(
            f"review_assets 迁移跳过 {len(failed)} 个异常录像 "
            f"(video_ids={[f['video_id'] for f in failed]})，其余录像已正常迁移",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        conn.execute(
            "INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('review_assets_v2', '1')"
        )
        conn.execute(
            "DELETE FROM schema_meta WHERE key = 'review_assets_v2_failed_videos'"
        )
        conn.execute("INSERT OR REPLACE INTO schema_meta VALUES ('scene_conflict_v1', '1')")
    return True
