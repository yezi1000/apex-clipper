"""SQLite persistence layer for scanned Apex VODs and highlight records."""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from .materials import REVIEW_SCHEMA, migrate_review_assets_if_needed, sync_video_assets_conn
from .pricing import TokenUsage
from .review import migrate_missed_annotations
from .schemas import HighlightRecord, KillEvent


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


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")


class HighlightDatabase:
    """Manages the local SQLite Apex highlight library."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.migration_failures: list[dict[str, Any]] = []
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.executescript(SCHEMA_SQL + REVIEW_SCHEMA)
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
            migrate_review_assets_if_needed(conn, failures_out=self.migration_failures)
            migrate_missed_annotations(conn)

    def get_scanned_video(self, file_hash: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM source_videos WHERE file_hash = ? AND scan_complete = 1 AND file_path IS NOT NULL LIMIT 1",
                (file_hash,),
            ).fetchone()
            return dict(row) if row else None

    def upsert_video(
        self,
        *,
        file_path: Path,
        file_hash: str,
        duration_sec: float,
        width: int,
        height: int,
        fps: float,
        rescan: bool = False,
    ) -> int:
        now = _utc_now_iso()
        path_str = str(file_path.resolve())
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("UPDATE source_videos SET file_path = NULL WHERE file_path = ? AND file_hash != ?",
                         (path_str, file_hash))
            row = conn.execute(
                "SELECT id, file_path FROM source_videos WHERE file_hash = ? LIMIT 1",
                (file_hash,),
            ).fetchone()
            if row:
                video_id = int(row["id"])
                conn.execute(
                    """
                    UPDATE source_videos
                    SET file_path = ?, file_name = ?, file_hash = ?,
                        duration_sec = ?, width = ?, height = ?, fps = ?
                    WHERE id = ?
                    """,
                    (path_str, file_path.name, file_hash, duration_sec, width, height, fps, video_id),
                )
                if row["file_path"] != path_str:
                    conn.execute("UPDATE highlights SET source_video = ?, video_name = ? WHERE video_id = ?",
                                 (path_str, file_path.name, video_id))
                    sync_video_assets_conn(conn, video_id)
                if rescan:
                    conn.execute("UPDATE review_windows SET pending=1 WHERE video_id=?", (video_id,))
                    conn.execute("UPDATE source_videos SET scan_complete = 0 WHERE id = ?", (video_id,))
                return video_id

            cur = conn.execute(
                """
                INSERT INTO source_videos
                (file_path, file_name, file_hash, duration_sec, width, height, fps, scanned_at, highlight_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (path_str, file_path.name, file_hash, duration_sec, width, height, fps, now),
            )
            return int(cur.lastrowid)

    def add_highlights(
        self, video_id: int, records: list[HighlightRecord], *, replace: bool = False,
        preserve_on_empty_scan: bool = False,
    ) -> list[HighlightRecord]:
        now = _utc_now_iso()
        saved: list[HighlightRecord] = []
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            source = conn.execute("SELECT file_path, scan_complete FROM source_videos WHERE id = ?",
                                  (video_id,)).fetchone()
            if source is None or source["file_path"] is None:
                raise ValueError("录像来源已更改，请重新扫描")
            if replace or (not source["scan_complete"] and (records or not preserve_on_empty_scan)):
                conn.execute("DELETE FROM highlights WHERE video_id = ?", (video_id,))
            for rec in records:
                # Deduplicate overlapping segments from the same video
                dup = conn.execute(
                    """
                    SELECT id, score FROM highlights
                    WHERE video_id = ?
                      AND NOT (end_sec <= ? OR start_sec >= ?)
                    LIMIT 1
                    """,
                    (video_id, rec.start_sec + 1.5, rec.end_sec - 1.5),
                ).fetchone()
                if dup:
                    if rec.score <= float(dup["score"]):
                        continue
                    conn.execute("DELETE FROM highlights WHERE id = ?", (int(dup["id"]),))

                cur = conn.execute(
                    """
                    INSERT INTO highlights (
                        video_id, source_video, video_name,
                        start_sec, end_sec, peak_moment_sec, duration_sec,
                        score, category, knock_count, headshot_count,
                        is_squad_wipe, is_clutch, is_shield_swap, has_movement_tech,
                        legend, weapons_json, tags_json, hook_caption, reason,
                        kills_json, archive_path, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        video_id,
                        rec.source_video,
                        rec.video_name,
                        round(rec.start_sec, 2),
                        round(rec.end_sec, 2),
                        round(rec.peak_moment_sec, 2),
                        round(rec.duration_sec, 2),
                        round(rec.score, 2),
                        rec.category,
                        rec.knock_count,
                        rec.headshot_count,
                        int(rec.is_squad_wipe),
                        int(rec.is_clutch),
                        int(rec.is_shield_swap),
                        int(rec.has_movement_tech),
                        rec.legend,
                        json.dumps(rec.weapons, ensure_ascii=False),
                        json.dumps(rec.tags, ensure_ascii=False),
                        rec.hook_caption,
                        rec.reason,
                        json.dumps([k.model_dump() for k in rec.kills], ensure_ascii=False),
                        rec.archive_path,
                        now,
                    ),
                )
                saved_rec = rec.model_copy(
                    update={"id": int(cur.lastrowid), "video_id": video_id, "created_at": now}
                )
                saved.append(saved_rec)

            cnt = conn.execute(
                "SELECT COUNT(*) AS c FROM highlights WHERE video_id = ?",
                (video_id,),
            ).fetchone()["c"]
            conn.execute("UPDATE source_videos SET highlight_count = ?, scanned_at = ?, scan_complete = 1 WHERE id = ?", (int(cnt), now, video_id))
            sync_video_assets_conn(conn, video_id)
        return saved

    def update_archive_path(self, highlight_id: int, archive_path: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE highlights SET archive_path = ? WHERE id = ?",
                (archive_path, highlight_id),
            )

    def record_usage(
        self,
        *,
        video_id: Optional[int],
        video_name: str,
        stage: str,
        usage: TokenUsage,
        response_status: str = "parsed",
    ) -> None:
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO scan_usage (
                    video_id, video_name, stage, model,
                    input_tokens, cached_tokens, tool_use_tokens,
                    output_tokens, thought_tokens, total_tokens,
                    cost_usd, cost_cny, response_status, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video_id,
                    video_name,
                    stage,
                    usage.model,
                    usage.input_tokens,
                    usage.cached_tokens,
                    usage.tool_use_tokens,
                    usage.output_tokens,
                    usage.thought_tokens,
                    usage.total_tokens,
                    usage.cost_usd,
                    usage.cost_cny,
                    response_status,
                    now,
                ),
            )

    def get_coarse_chunk(
        self,
        *,
        file_hash: str,
        start_sec: float,
        end_sec: float,
        proxy_signature: str,
        model: str,
        prompt_version: str,
        schema_version: str,
        coarse_signature: str,
    ) -> Optional[dict[str, Any]]:
        start_r = round(float(start_sec), 3)
        end_r = round(float(end_sec), 3)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM coarse_chunks
                WHERE file_hash = ?
                  AND start_sec = ?
                  AND end_sec = ?
                  AND proxy_signature = ?
                  AND model = ?
                  AND prompt_version = ?
                  AND schema_version = ?
                  AND coarse_signature = ?
                LIMIT 1
                """,
                (
                    file_hash,
                    start_r,
                    end_r,
                    proxy_signature,
                    model,
                    prompt_version,
                    schema_version,
                    coarse_signature,
                ),
            ).fetchone()
            return dict(row) if row else None

    def mark_coarse_chunk_reused(self, chunk_id: int) -> None:
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                "UPDATE coarse_chunks SET reuse_count = reuse_count + 1, last_reused_at = ? WHERE id = ?",
                (now, int(chunk_id)),
            )

    def save_coarse_chunk(
        self,
        *,
        video_id: int,
        file_hash: str,
        chunk_index: int,
        start_sec: float,
        end_sec: float,
        duration_sec: float,
        proxy_signature: str,
        model: str,
        prompt_version: str,
        schema_version: str,
        coarse_signature: str,
        result_json: str,
        skipped_silence: bool = False,
    ) -> int:
        now = _utc_now_iso()
        start_r = round(float(start_sec), 3)
        end_r = round(float(end_sec), 3)
        dur_r = round(float(duration_sec), 3)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT INTO coarse_chunks (
                    video_id, file_hash, chunk_index, start_sec, end_sec, duration_sec,
                    proxy_signature, model, prompt_version, schema_version, coarse_signature,
                    skipped_silence, result_json, reuse_count, created_at, last_reused_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, '')
                ON CONFLICT(file_hash, start_sec, end_sec, coarse_signature) DO UPDATE SET
                    video_id = excluded.video_id,
                    chunk_index = excluded.chunk_index,
                    duration_sec = excluded.duration_sec,
                    proxy_signature = excluded.proxy_signature,
                    model = excluded.model,
                    prompt_version = excluded.prompt_version,
                    schema_version = excluded.schema_version,
                    skipped_silence = excluded.skipped_silence,
                    result_json = excluded.result_json,
                    created_at = excluded.created_at
                """,
                (
                    video_id,
                    file_hash,
                    int(chunk_index),
                    start_r,
                    end_r,
                    dur_r,
                    proxy_signature,
                    model,
                    prompt_version,
                    schema_version,
                    coarse_signature,
                    int(skipped_silence),
                    result_json,
                    now,
                ),
            )
            row = conn.execute(
                """
                SELECT id FROM coarse_chunks
                WHERE file_hash = ? AND start_sec = ? AND end_sec = ? AND coarse_signature = ?
                """,
                (file_hash, start_r, end_r, coarse_signature),
            ).fetchone()
            return int(row["id"])

    def clear_coarse_chunks(self, file_hash: str, *, coarse_signature: Optional[str] = None) -> int:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if coarse_signature is not None:
                cur = conn.execute(
                    "DELETE FROM coarse_chunks WHERE file_hash = ? AND coarse_signature = ?",
                    (file_hash, coarse_signature),
                )
            else:
                cur = conn.execute("DELETE FROM coarse_chunks WHERE file_hash = ?", (file_hash,))
            return int(cur.rowcount)

    def record_upload(
        self,
        *,
        video_id: Optional[int],
        video_name: str,
        file_hash: str,
        stage: str,
        proxy_key: str,
        proxy_path: str,
        bytes_uploaded: int,
        is_duplicate: bool = False,
        remote_name: str = "",
        reason: str = "initial",
        scan_run_id: str = "",
    ) -> bool:
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            effective_dup = bool(is_duplicate)
            effective_reason = reason
            if not effective_dup and file_hash and proxy_key:
                prior = conn.execute(
                    """
                    SELECT 1 FROM scan_uploads
                    WHERE file_hash = ? AND stage = ? AND proxy_key = ?
                    LIMIT 1
                    """,
                    (file_hash, stage, proxy_key),
                ).fetchone()
                if prior is not None:
                    effective_dup = True
                    if effective_reason == "initial":
                        effective_reason = "rescan_reupload"
            conn.execute(
                """
                INSERT INTO scan_uploads (
                    video_id, video_name, file_hash, stage, proxy_key, proxy_path,
                    bytes_uploaded, is_duplicate, remote_name, reason, scan_run_id, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video_id,
                    video_name,
                    file_hash,
                    stage,
                    proxy_key,
                    proxy_path,
                    int(max(0, bytes_uploaded)),
                    int(effective_dup),
                    remote_name,
                    effective_reason,
                    scan_run_id,
                    now,
                ),
            )
            return effective_dup

    def get_transfer_stats(self, video_id: Optional[int] = None) -> dict[str, Any]:
        with self._connect() as conn:
            if video_id is not None:
                up_tot = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS upload_count,
                        COALESCE(SUM(bytes_uploaded), 0) AS uploaded_bytes,
                        COALESCE(SUM(is_duplicate), 0) AS duplicate_uploads
                    FROM scan_uploads
                    WHERE video_id = ?
                    """,
                    (video_id,),
                ).fetchone()
                reuse_tot = conn.execute(
                    "SELECT COALESCE(SUM(reuse_count), 0) AS reused_chunks FROM coarse_chunks WHERE video_id = ?",
                    (video_id,),
                ).fetchone()
                stage_rows = conn.execute(
                    """
                    SELECT
                        stage,
                        COUNT(*) AS upload_count,
                        COALESCE(SUM(bytes_uploaded), 0) AS uploaded_bytes,
                        COALESCE(SUM(is_duplicate), 0) AS duplicate_uploads
                    FROM scan_uploads
                    WHERE video_id = ?
                    GROUP BY stage
                    ORDER BY uploaded_bytes DESC
                    """,
                    (video_id,),
                ).fetchall()
                video_rows = conn.execute(
                    """
                    SELECT
                        sv.id AS video_id,
                        sv.file_name AS video_name,
                        COALESCE(u.upload_count, 0) AS upload_count,
                        COALESCE(u.uploaded_bytes, 0) AS uploaded_bytes,
                        COALESCE(u.duplicate_uploads, 0) AS duplicate_uploads,
                        COALESCE(c.reused_chunks, 0) AS reused_chunks
                    FROM source_videos sv
                    LEFT JOIN (
                        SELECT video_id, COUNT(*) AS upload_count,
                               SUM(bytes_uploaded) AS uploaded_bytes,
                               SUM(is_duplicate) AS duplicate_uploads
                        FROM scan_uploads
                        GROUP BY video_id
                    ) u ON u.video_id = sv.id
                    LEFT JOIN (
                        SELECT video_id, SUM(reuse_count) AS reused_chunks
                        FROM coarse_chunks
                        GROUP BY video_id
                    ) c ON c.video_id = sv.id
                    WHERE sv.id = ?
                    """,
                    (video_id,),
                ).fetchall()
            else:
                up_tot = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS upload_count,
                        COALESCE(SUM(bytes_uploaded), 0) AS uploaded_bytes,
                        COALESCE(SUM(is_duplicate), 0) AS duplicate_uploads
                    FROM scan_uploads
                    """
                ).fetchone()
                reuse_tot = conn.execute(
                    "SELECT COALESCE(SUM(reuse_count), 0) AS reused_chunks FROM coarse_chunks"
                ).fetchone()
                stage_rows = conn.execute(
                    """
                    SELECT
                        stage,
                        COUNT(*) AS upload_count,
                        COALESCE(SUM(bytes_uploaded), 0) AS uploaded_bytes,
                        COALESCE(SUM(is_duplicate), 0) AS duplicate_uploads
                    FROM scan_uploads
                    GROUP BY stage
                    ORDER BY uploaded_bytes DESC
                    """
                ).fetchall()
                video_rows = conn.execute(
                    """
                    SELECT
                        sv.id AS video_id,
                        sv.file_name AS video_name,
                        COALESCE(u.upload_count, 0) AS upload_count,
                        COALESCE(u.uploaded_bytes, 0) AS uploaded_bytes,
                        COALESCE(u.duplicate_uploads, 0) AS duplicate_uploads,
                        COALESCE(c.reused_chunks, 0) AS reused_chunks
                    FROM source_videos sv
                    LEFT JOIN (
                        SELECT video_id, COUNT(*) AS upload_count,
                               SUM(bytes_uploaded) AS uploaded_bytes,
                               SUM(is_duplicate) AS duplicate_uploads
                        FROM scan_uploads
                        GROUP BY video_id
                    ) u ON u.video_id = sv.id
                    LEFT JOIN (
                        SELECT video_id, SUM(reuse_count) AS reused_chunks
                        FROM coarse_chunks
                        GROUP BY video_id
                    ) c ON c.video_id = sv.id
                    WHERE COALESCE(u.upload_count, 0) > 0 OR COALESCE(c.reused_chunks, 0) > 0
                    ORDER BY uploaded_bytes DESC, sv.id ASC
                    """
                ).fetchall()

        return {
            "upload_count": int(up_tot["upload_count"]),
            "uploaded_bytes": int(up_tot["uploaded_bytes"]),
            "duplicate_uploads": int(up_tot["duplicate_uploads"]),
            "reused_chunks": int(reuse_tot["reused_chunks"]),
            "by_stage": [dict(r) for r in stage_rows],
            "by_video": [dict(r) for r in video_rows],
        }

    def _row_to_record(self, row: sqlite3.Row) -> HighlightRecord:
        kills_raw = json.loads(row["kills_json"] or "[]")
        return HighlightRecord(
            id=int(row["id"]),
            video_id=int(row["video_id"]),
            source_video=str(row["source_video"]),
            video_name=str(row["video_name"]),
            start_sec=float(row["start_sec"]),
            end_sec=float(row["end_sec"]),
            peak_moment_sec=float(row["peak_moment_sec"]),
            duration_sec=float(row["duration_sec"]),
            score=float(row["score"]),
            category=str(row["category"]),
            knock_count=int(row["knock_count"]),
            headshot_count=int(row["headshot_count"]),
            is_squad_wipe=bool(row["is_squad_wipe"]),
            is_clutch=bool(row["is_clutch"]),
            is_shield_swap=bool(row["is_shield_swap"]),
            has_movement_tech=bool(row["has_movement_tech"]),
            legend=str(row["legend"]),
            weapons=json.loads(row["weapons_json"] or "[]"),
            tags=json.loads(row["tags_json"] or "[]"),
            hook_caption=str(row["hook_caption"]),
            reason=str(row["reason"]),
            kills=[KillEvent.model_validate(k) for k in kills_raw],
            archive_path=str(row["archive_path"] or ""),
            created_at=str(row["created_at"] or ""),
        )

    def query_highlights(
        self,
        *,
        ids: Optional[list[int]] = None,
        min_score: Optional[float] = None,
        min_knocks: Optional[int] = None,
        category: Optional[str] = None,
        squad_wipe_only: bool = False,
        clutch_only: bool = False,
        movement_only: bool = False,
        tag: Optional[str] = None,
        weapon: Optional[str] = None,
        legend: Optional[str] = None,
        sort_by: str = "score",
        limit: Optional[int] = None,
    ) -> list[HighlightRecord]:
        clauses = ["video_id IN (SELECT id FROM source_videos WHERE file_path IS NOT NULL)"]
        params: list[Any] = []

        if ids == []:
            return []
        if ids:
            placeholders = ",".join("?" for _ in ids)
            clauses.append(f"id IN ({placeholders})")
            params.extend(ids)
        if min_score is not None:
            clauses.append("score >= ?")
            params.append(min_score)
        if min_knocks is not None:
            clauses.append("knock_count >= ?")
            params.append(min_knocks)
        if category:
            clauses.append("category = ?")
            params.append(category)
        if squad_wipe_only:
            clauses.append("is_squad_wipe = 1")
        if clutch_only:
            clauses.append("is_clutch = 1")
        if movement_only:
            clauses.append("has_movement_tech = 1")
        if tag:
            clauses.append("tags_json LIKE ?")
            params.append(f"%{tag}%")
        if weapon:
            clauses.append("weapons_json LIKE ?")
            params.append(f"%{weapon}%")
        if legend:
            clauses.append("legend LIKE ?")
            params.append(f"%{legend}%")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order_map = {
            "score": "score DESC, knock_count DESC, id ASC",
            "knocks": "knock_count DESC, score DESC, id ASC",
            "time": "video_name ASC, start_sec ASC",
            "recent": "created_at DESC, id DESC",
        }
        order_sql = order_map.get(sort_by, order_map["score"])
        limit_sql = f"LIMIT {int(limit)}" if limit and limit > 0 else ""

        sql = f"SELECT * FROM highlights {where_sql} ORDER BY {order_sql} {limit_sql}"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            records = [self._row_to_record(r) for r in rows]

        # Preserve explicit ID ordering if user supplied --ids
        if ids:
            order_idx = {hid: i for i, hid in enumerate(ids)}
            records.sort(key=lambda r: order_idx.get(r.id or -1, 10**9))
        return records

    def get_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            video_count = int(conn.execute("SELECT COUNT(*) FROM source_videos").fetchone()[0])
            total_vod_sec = float(conn.execute("SELECT COALESCE(SUM(duration_sec), 0) FROM source_videos").fetchone()[0])
            hl_count = int(conn.execute("SELECT COUNT(*) FROM highlights").fetchone()[0])
            total_hl_sec = float(conn.execute("SELECT COALESCE(SUM(duration_sec), 0) FROM highlights").fetchone()[0])
            total_knocks = int(conn.execute("SELECT COALESCE(SUM(knock_count), 0) FROM highlights").fetchone()[0])
            wipes = int(conn.execute("SELECT COUNT(*) FROM highlights WHERE is_squad_wipe = 1").fetchone()[0])
            s_tier = int(conn.execute("SELECT COUNT(*) FROM highlights WHERE score >= 9.0").fetchone()[0])
            a_tier = int(conn.execute("SELECT COUNT(*) FROM highlights WHERE score >= 8.0 AND score < 9.0").fetchone()[0])

            cat_rows = conn.execute(
                "SELECT category, COUNT(*) AS cnt, ROUND(AVG(score), 2) AS avg_score "
                "FROM highlights GROUP BY category ORDER BY cnt DESC"
            ).fetchall()

            usage_tot = conn.execute(
                """
                SELECT
                    COUNT(*) AS api_calls,
                    COUNT(CASE WHEN response_status = 'invalid_response' THEN 1 END) AS invalid_responses,
                    COALESCE(SUM(input_tokens + tool_use_tokens), 0) AS input_tokens,
                    COALESCE(SUM(output_tokens + thought_tokens), 0) AS output_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(cost_usd), 0.0) AS cost_usd,
                    COALESCE(SUM(cost_cny), 0.0) AS cost_cny
                FROM scan_usage
                """
            ).fetchone()

            usage_by_model = conn.execute(
                """
                SELECT
                    model,
                    COUNT(*) AS api_calls,
                    COALESCE(SUM(input_tokens + tool_use_tokens), 0) AS input_tokens,
                    COALESCE(SUM(output_tokens + thought_tokens), 0) AS output_tokens,
                    ROUND(COALESCE(SUM(cost_usd), 0.0), 4) AS cost_usd,
                    ROUND(COALESCE(SUM(cost_cny), 0.0), 2) AS cost_cny
                FROM scan_usage
                GROUP BY model
                ORDER BY cost_usd DESC
                """
            ).fetchall()

        return {
            "video_count": video_count,
            "total_vod_sec": total_vod_sec,
            "highlight_count": hl_count,
            "total_highlight_sec": total_hl_sec,
            "total_knocks": total_knocks,
            "squad_wipes": wipes,
            "s_tier_count": s_tier,
            "a_tier_count": a_tier,
            "by_category": [dict(r) for r in cat_rows],
            "usage": {
                "api_calls": int(usage_tot["api_calls"]),
                "invalid_responses": int(usage_tot["invalid_responses"]),
                "input_tokens": int(usage_tot["input_tokens"]),
                "output_tokens": int(usage_tot["output_tokens"]),
                "total_tokens": int(usage_tot["total_tokens"]),
                "cost_usd": round(float(usage_tot["cost_usd"]), 4),
                "cost_cny": round(float(usage_tot["cost_cny"]), 2),
                "by_model": [dict(r) for r in usage_by_model],
            },
            "transfer": self.get_transfer_stats(),
        }

    def export_json(self, output_path: str | Path) -> Path:
        out = Path(output_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        records = self.query_highlights(sort_by="score")
        payload = {
            "stats": self.get_stats(),
            "highlights": [r.model_dump() for r in records],
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return out
