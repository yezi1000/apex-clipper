"""Persistent analysis windows and shared conversion to source-video time."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import warnings

from .attribution import AttributionEvaluation, evaluate_fine_result
from .schemas import FineScanResult, HighlightRecord, KillEvent, parse_timestamp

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


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def store_windows(
    db,
    video_id,
    intervals,
    *,
    reset=False,
    source_strategy: str = "",
    coarse_run_id: str = "",
):
    with db._connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT OR IGNORE INTO coarse_runs VALUES (?)", (video_id,))
        bounds = set()
        for iv in intervals:
            start, end = round(iv.start_sec, 3), round(iv.end_sec, 3)
            bounds.add((start, end))
            conn.execute(
                """INSERT INTO review_windows(video_id,start,end,hint,source_strategy,coarse_run_id)
                VALUES (?,?,?,?,?,?)
                ON CONFLICT(video_id,start,end) DO UPDATE SET
                    hint=excluded.hint,
                    source_strategy=CASE WHEN excluded.source_strategy != '' THEN excluded.source_strategy ELSE review_windows.source_strategy END,
                    coarse_run_id=CASE WHEN excluded.coarse_run_id != '' THEN excluded.coarse_run_id ELSE review_windows.coarse_run_id END,
                    pending=CASE WHEN ? THEN 1 ELSE pending END""",
                (video_id, start, end, iv.hint, source_strategy, coarse_run_id, reset),
            )
        deleted_any = False
        for row in conn.execute(
            "SELECT id,start,end FROM review_windows WHERE video_id=? AND manual=0",
            (video_id,),
        ).fetchall():
            if (row["start"], row["end"]) not in bounds:
                conn.execute("DELETE FROM review_windows WHERE id=?", (row["id"],))
                deleted_any = True
        conn.execute(
            """UPDATE source_videos SET scan_complete=0 WHERE id=? AND EXISTS
            (SELECT 1 FROM review_windows WHERE video_id=? AND pending=1)""",
            (video_id, video_id),
        )
        if deleted_any:
            sync_video_assets_conn(conn, int(video_id))


def record_coarse_batch(
    db,
    *,
    run_id: str,
    video_id: int,
    file_hash: str,
    strategy: str,
    intervals,
    params: Optional[dict] = None,
) -> None:
    """Persist a snapshot of one coarse scan batch (strategy + per-window completion state + params)."""
    win_list = [
        {
            "start": round(float(iv.start_sec), 3),
            "end": round(float(iv.end_sec), 3),
            "hint": iv.hint,
            "fine_done": False,
        }
        for iv in intervals
    ]
    with db._connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """INSERT OR REPLACE INTO coarse_scan_batches(
                run_id, video_id, file_hash, strategy, params_json, windows_json, created_at
            ) VALUES (?,?,?,?,?,?,?)""",
            (
                run_id,
                int(video_id),
                file_hash,
                strategy,
                json.dumps(params or {}, ensure_ascii=False, sort_keys=True),
                json.dumps(win_list, ensure_ascii=False),
                _now_iso(),
            ),
        )


def _mark_coarse_batch_window_done_conn(
    conn,
    *,
    video_id: int,
    run_id: str,
    start_r: float,
    end_r: float,
) -> None:
    """Mark the matching window inside coarse_scan_batches.windows_json as fine_done=True."""
    row = None
    if run_id:
        row = conn.execute(
            "SELECT run_id, windows_json FROM coarse_scan_batches WHERE run_id = ?",
            (run_id,),
        ).fetchone()
    else:
        rows = conn.execute(
            """
            SELECT run_id, windows_json FROM coarse_scan_batches
            WHERE video_id = ?
            ORDER BY created_at DESC, rowid DESC
            """,
            (int(video_id),),
        ).fetchall()
        for cand in rows:
            wins = json.loads(cand["windows_json"] or "[]")
            if any(
                round(float(w.get("start", -1.0)), 3) == start_r
                and round(float(w.get("end", -1.0)), 3) == end_r
                for w in wins
            ):
                row = cand
                break
    if row is None:
        return
    wins = json.loads(row["windows_json"] or "[]")
    changed = False
    for w in wins:
        if (
            round(float(w.get("start", -1.0)), 3) == start_r
            and round(float(w.get("end", -1.0)), 3) == end_r
            and not w.get("fine_done")
        ):
            w["fine_done"] = True
            changed = True
    if changed:
        conn.execute(
            "UPDATE coarse_scan_batches SET windows_json = ? WHERE run_id = ?",
            (json.dumps(wins, ensure_ascii=False), str(row["run_id"])),
        )


def windows_for(db, video_id):
    with db._connect() as conn:
        if not conn.execute(
            "SELECT 1 FROM coarse_runs WHERE video_id=?", (video_id,)
        ).fetchone():
            raise ValueError("请先粗扫录像，或在审片台添加待精析区间")
        return [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM review_windows WHERE video_id=? ORDER BY start,end",
                (video_id,),
            )
        ]


def save_analysis(
    db,
    video_id,
    start,
    end,
    result: FineScanResult,
    hint="",
    *,
    window_id=None,
    raw_result: Optional[FineScanResult] = None,
    evaluation: Optional[AttributionEvaluation] = None,
    model: str = "",
    prompt_version: str = "",
    schema_version: str = "",
    rule_version: str = "",
) -> AttributionEvaluation:
    start_r = round(float(start), 3)
    end_r = round(float(end), 3)
    raw = raw_result if raw_result is not None else result
    ev = evaluation if evaluation is not None else evaluate_fine_result(raw, window_start=start_r, window_end=end_r)
    resolved = ev.resolved_result
    effective_rule_version = rule_version or ev.rule_version
    now = _now_iso()

    resolved_json = resolved.model_dump_json()
    raw_json = raw.model_dump_json()
    rule_json = ev.model_dump_json()

    with db._connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        previous = conn.execute(
            "SELECT result IS NOT NULL FROM review_windows WHERE video_id=? AND start=? AND end=?",
            (video_id, start_r, end_r),
        ).fetchone()
        if window_id is not None:
            changed = conn.execute(
                """UPDATE review_windows
                SET result=?, raw_result=?, rule_result=?, model=?, prompt_version=?,
                    schema_version=?, rule_version=?, analyzed_at=?, pending=0
                WHERE id=? AND video_id=? AND start=? AND end=?""",
                (
                    resolved_json,
                    raw_json,
                    rule_json,
                    model,
                    prompt_version,
                    schema_version,
                    effective_rule_version,
                    now,
                    window_id,
                    video_id,
                    start_r,
                    end_r,
                ),
            )
            if changed.rowcount != 1:
                raise ValueError("精析期间区间发生变化，请重新选择区间")
            target_window_id = int(window_id)
        else:
            conn.execute("INSERT OR IGNORE INTO coarse_runs VALUES (?)", (video_id,))
            conn.execute(
                """INSERT INTO review_windows(
                    video_id, start, end, hint, result, raw_result, rule_result,
                    model, prompt_version, schema_version, rule_version, analyzed_at, pending
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,0)
                ON CONFLICT(video_id,start,end) DO UPDATE SET
                    result=excluded.result,
                    raw_result=excluded.raw_result,
                    rule_result=excluded.rule_result,
                    model=CASE WHEN excluded.model != '' THEN excluded.model ELSE review_windows.model END,
                    prompt_version=CASE WHEN excluded.prompt_version != '' THEN excluded.prompt_version ELSE review_windows.prompt_version END,
                    schema_version=CASE WHEN excluded.schema_version != '' THEN excluded.schema_version ELSE review_windows.schema_version END,
                    rule_version=excluded.rule_version,
                    analyzed_at=excluded.analyzed_at,
                    pending=0""",
                (
                    video_id,
                    start_r,
                    end_r,
                    hint,
                    resolved_json,
                    raw_json,
                    rule_json,
                    model,
                    prompt_version,
                    schema_version,
                    effective_rule_version,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT id FROM review_windows WHERE video_id=? AND start=? AND end=?",
                (video_id, start_r, end_r),
            ).fetchone()
            target_window_id = int(row["id"])

        rw_run = conn.execute(
            "SELECT coarse_run_id FROM review_windows WHERE id=?",
            (target_window_id,),
        ).fetchone()
        _mark_coarse_batch_window_done_conn(
            conn,
            video_id=int(video_id),
            run_id=str((rw_run["coarse_run_id"] if rw_run is not None else "") or ""),
            start_r=start_r,
            end_r=end_r,
        )

        conn.execute("DELETE FROM window_events WHERE window_id=?", (target_window_id,))
        for item in ev.events:
            conn.execute(
                """INSERT INTO window_events(
                    window_id, video_id, event_time_sec, rel_time_sec, event_type,
                    weapon, is_headshot, is_one_clip, note,
                    raw_attribution, attribution, conflict, rule_action, rule_reason,
                    before_frame_sec, after_frame_sec, evidence_json, rule_version
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    target_window_id,
                    video_id,
                    item.event_time_sec,
                    item.rel_time_sec,
                    item.event_type,
                    item.weapon,
                    int(item.is_headshot),
                    int(item.is_one_clip),
                    item.note,
                    item.raw_attribution,
                    item.attribution,
                    int(item.conflict),
                    item.rule_action,
                    item.rule_reason,
                    item.before_frame_sec,
                    item.after_frame_sec,
                    json.dumps(item.hud_evidence, ensure_ascii=False),
                    effective_rule_version,
                ),
            )
        sync_video_assets_conn(
            conn, int(video_id),
            new_window_id=target_window_id if previous is None or not previous[0] else None,
        )
    return ev


def _build_asset_dict(
    video: dict,
    kind: str,
    record: HighlightRecord,
    *,
    uncertain: bool = False,
    recommended: bool = False,
    is_valid_scene: bool = False,
    window_id: Optional[int] = None,
    source_kind: str = "window",
    attribution_info: Optional[dict] = None,
) -> dict:
    rec = record.model_dump()
    key = f"{video['id']}:{kind}:{rec['peak_moment_sec']:.3f}"
    if kind == "scene":
        key += f":{rec['start_sec']:.3f}:{rec['end_sec']:.3f}"
    item = {
        "key": key,
        "video_id": int(video["id"]),
        "kind": kind,
        "source_kind": source_kind,
        "window_id": int(window_id) if window_id is not None else None,
        "is_valid_scene": bool(is_valid_scene),
        "record": rec,
        "uncertain": bool(uncertain),
        "recommended": bool(recommended),
        "status": "new",
    }
    if attribution_info:
        item.update(attribution_info)
    return item


def build_kill_asset(
    video: dict,
    time: float,
    weapon: str,
    note: str,
    headshot: bool,
    one_clip: bool,
    uncertain: bool,
    *,
    event_type: str = "knock",
    window_id: Optional[int] = None,
    source_kind: str = "window",
    attribution_info: Optional[dict] = None,
) -> dict:
    duration = float(video["duration_sec"])
    t = min(duration, max(0.0, float(time)))
    a, b = max(0.0, t - 3.5), min(duration, t + 2.0)
    rec = HighlightRecord(
        source_video=video["file_path"],
        video_name=video["file_name"],
        start_sec=a,
        end_sec=b,
        peak_moment_sec=t,
        duration_sec=b - a,
        category="常规击杀",
        score=0,
        knock_count=int(not uncertain),
        weapons=[weapon] if weapon else [],
        headshot_count=int(headshot),
        tags=["一梭子"] if one_clip else [],
        hook_caption=note or f"{weapon} · {'待确认' if uncertain else '击倒'}",
    )
    info = dict(attribution_info or {})
    info.setdefault("event_type", event_type)
    return _build_asset_dict(
        video,
        "kill",
        rec,
        uncertain=uncertain,
        recommended=False,
        is_valid_scene=False,
        window_id=window_id,
        source_kind=source_kind,
        attribution_info=info,
    )


def upsert_review_asset_row(conn, item: dict) -> None:
    """Persist a single materialized asset row and its normalized weapons into SQLite."""
    rec = item["record"]
    weapons = [str(w).strip() for w in (rec.get("weapons") or []) if str(w).strip()]
    tags = [str(t).strip() for t in (rec.get("tags") or []) if str(t).strip()]
    search_parts = [
        str(rec.get("hook_caption") or ""),
        str(rec.get("category") or ""),
        str(rec.get("legend") or ""),
        str(rec.get("reason") or ""),
        str(item.get("rule_reason") or ""),
        *weapons,
        *tags,
    ]
    search_text = " ".join(p for p in search_parts if p).lower()
    extra = {}
    if item.get("event_type"):
        extra["event_type"] = item["event_type"]
    if item.get("hud_evidence"):
        extra["hud_evidence"] = item["hud_evidence"]
    if item.get("rule_version"):
        extra["rule_version"] = item["rule_version"]
    now = _now_iso()

    conn.execute(
        """INSERT OR REPLACE INTO review_assets(
            key, video_id, kind, source_kind, window_id,
            start_sec, end_sec, peak_moment_sec, duration_sec,
            score, is_valid_scene, category, knock_count, headshot_count,
            is_squad_wipe, is_clutch, is_shield_swap, has_movement_tech, is_one_clip,
            legend, hook_caption, search_text,
            recommended, uncertain, confirmed, needs_match, trimmed, status,
            conflict, raw_attribution, rule_action, rule_reason,
            before_frame_sec, after_frame_sec,
            anchor_json, record_json, extra_json, updated_at
        ) VALUES (
            ?,?,?,?,?,?,?,?,?,?,
            ?,?,?,?,?,?,?,?,?,?,
            ?,?,?,?,?,?,?,?,?,?,
            ?,?,?,?,?,?,?,?
        )""",
        (
            item["key"],
            int(item["video_id"]),
            item["kind"],
            str(item.get("source_kind") or ("manual" if item["kind"] == "manual" else "window")),
            int(item["window_id"]) if item.get("window_id") is not None else None,
            float(rec["start_sec"]),
            float(rec["end_sec"]),
            float(rec["peak_moment_sec"]),
            float(rec["duration_sec"]),
            float(rec.get("score") or 0.0),
            int(bool(item.get("is_valid_scene", item.get("recommended", False)))),
            str(rec.get("category") or ""),
            int(rec.get("knock_count") or 0),
            int(rec.get("headshot_count") or 0),
            int(bool(rec.get("is_squad_wipe"))),
            int(bool(rec.get("is_clutch"))),
            int(bool(rec.get("is_shield_swap"))),
            int(bool(rec.get("has_movement_tech"))),
            int("一梭子" in tags),
            str(rec.get("legend") or "未知"),
            str(rec.get("hook_caption") or ""),
            search_text,
            int(bool(item.get("recommended"))),
            int(bool(item.get("uncertain"))),
            int(bool(item.get("confirmed"))),
            int(bool(item.get("needs_match"))),
            int(bool(item.get("trimmed"))),
            str(item.get("status") or "new"),
            int(bool(item.get("conflict"))),
            str(item.get("raw_attribution") or ""),
            str(item.get("rule_action") or ""),
            str(item.get("rule_reason") or ""),
            item.get("before_frame_sec"),
            item.get("after_frame_sec"),
            json.dumps(item.get("anchor") or [], ensure_ascii=False),
            json.dumps(rec, ensure_ascii=False),
            json.dumps(extra, ensure_ascii=False),
            now,
        ),
    )
    conn.execute("DELETE FROM asset_weapons WHERE asset_key=?", (item["key"],))
    for w in dict.fromkeys(weapons):
        conn.execute(
            "INSERT OR IGNORE INTO asset_weapons(asset_key, weapon) VALUES (?, ?)",
            (item["key"], w),
        )


def row_to_review_asset(row, *, threshold: float = 5.5) -> dict:
    """Convert a SQLite review_assets row back into the review asset dict format."""
    rec = json.loads(row["record_json"])
    extra = json.loads(row["extra_json"] or "{}")
    anchor = json.loads(row["anchor_json"] or "[]")
    is_valid_scene = bool(row["is_valid_scene"])
    recommended = bool(
        is_valid_scene and float(row["score"]) >= threshold and (not row["conflict"] or row["confirmed"])
    )
    item: dict = {
        "key": row["key"],
        "video_id": int(row["video_id"]),
        "kind": row["kind"],
        "source_kind": row["source_kind"],
        "window_id": row["window_id"],
        "is_valid_scene": is_valid_scene,
        "record": rec,
        "uncertain": bool(row["uncertain"]),
        "recommended": recommended,
        "status": row["status"],
    }
    if anchor:
        item["anchor"] = anchor
    if row["trimmed"]:
        item["trimmed"] = True
    if row["confirmed"]:
        item["confirmed"] = True
    if row["needs_match"]:
        item["needs_match"] = True
    if row["conflict"]:
        item["conflict"] = True
    if row["raw_attribution"]:
        item["raw_attribution"] = row["raw_attribution"]
    if row["rule_action"]:
        item["rule_action"] = row["rule_action"]
    if row["rule_reason"]:
        item["rule_reason"] = row["rule_reason"]
    if row["before_frame_sec"] is not None:
        item["before_frame_sec"] = float(row["before_frame_sec"])
    if row["after_frame_sec"] is not None:
        item["after_frame_sec"] = float(row["after_frame_sec"])
    if extra.get("event_type"):
        item["event_type"] = extra["event_type"]
    if extra.get("hud_evidence"):
        item["hud_evidence"] = extra["hud_evidence"]
    if extra.get("rule_version"):
        item["rule_version"] = extra["rule_version"]
    return item


def sync_video_assets_conn(conn, video_id: int, *, threshold: float = 5.5, new_window_id=None) -> int:
    """Materialize indexed kill/scene/manual review_assets for a single video inside an open transaction."""
    v_row = conn.execute("SELECT * FROM source_videos WHERE id = ?", (int(video_id),)).fetchone()
    if v_row is None or not v_row["file_path"]:
        return 0
    v = dict(v_row)

    if new_window_id is not None:
        window = conn.execute(
            "SELECT * FROM review_windows WHERE video_id=? AND id=?", (video_id, new_window_id)
        ).fetchone()
        # A new window can supersede legacy scenes or resolve an orphaned human edit.
        reconcile = conn.execute(
            """SELECT EXISTS(SELECT 1 FROM highlights WHERE video_id=? AND peak_moment_sec BETWEEN ? AND ?)
                   OR EXISTS(SELECT 1 FROM review_assets WHERE video_id=? AND needs_match=1)
                   OR EXISTS(SELECT 1 FROM review_edits WHERE key GLOB ?
                             AND json_extract(payload,'$.anchor[1]') BETWEEN ? AND ?)""",
            (video_id, window["start"], window["end"], video_id, f"{video_id}:*",
             window["start"] - 1, window["end"] + 1),
        ).fetchone()[0]
        if reconcile:
            new_window_id = None

    if new_window_id is None:
        windows = conn.execute("SELECT * FROM review_windows WHERE video_id=? ORDER BY start", (video_id,))
        events = conn.execute(
            "SELECT * FROM window_events WHERE video_id=? ORDER BY window_id, event_time_sec, id", (video_id,)
        )
        legacy_rows = conn.execute("SELECT * FROM highlights WHERE video_id=? ORDER BY start_sec, id", (video_id,))
        edits = []
        for (payload,) in conn.execute("SELECT payload FROM review_edits"):
            edit = json.loads(payload)
            if int(edit.get("video_id", -1)) == int(video_id):
                edits.append(edit)
    else:
        windows = [window]
        events = conn.execute(
            "SELECT * FROM window_events WHERE window_id=? ORDER BY event_time_sec, id", (new_window_id,)
        )
        legacy_rows = []
        edits = []

    events_by_window: dict[int, list[dict]] = {}
    for event in events:
        events_by_window.setdefault(event["window_id"], []).append(dict(event))

    assets: dict[str, dict] = {}
    analyzed: list[tuple[float, float]] = []

    def add_event(item: dict) -> None:
        previous = assets.get(item["key"])
        if previous is None or previous["uncertain"]:
            assets[item["key"]] = item

    def add_scene(
        valid: bool,
        rec: HighlightRecord,
        legacy_events: bool,
        *,
        window_id: Optional[int],
        source_kind: str,
        decision=None,
    ) -> None:
        conflict = decision is not None and decision["action"] == "flagged_conflict"
        item = _build_asset_dict(
            v,
            "scene",
            rec,
            recommended=bool(valid and rec.score >= threshold and not conflict),
            uncertain=conflict,
            attribution_info=({"conflict": True, "rule_action": decision["action"],
                               "rule_reason": decision["reason"]} if conflict else None),
            is_valid_scene=bool(valid),
            window_id=window_id,
            source_kind=source_kind,
        )
        assets[item["key"]] = item
        if legacy_events:
            for k in rec.kills:
                if k.event_type in {"knock", "elimination"}:
                    add_event(
                        build_kill_asset(
                            v,
                            k.time_sec,
                            k.weapon,
                            k.note,
                            k.is_headshot,
                            k.is_one_clip,
                            k.event_type == "elimination",
                            event_type=k.event_type,
                            window_id=window_id,
                            source_kind=source_kind,
                        )
                    )

    for w in windows:
        raw = w["result"]
        if not raw:
            continue
        result = FineScanResult.model_validate_json(raw)
        analyzed.append((float(w["start"]), float(w["end"])))
        wid = int(w["id"])
        decisions = {
            d["index"]: d for d in json.loads(w["rule_result"] or "{}").get("highlight_decisions", [])
        }
        for index, valid, rec in _indexed_scene_records(Path(v["file_path"]), w["start"], w["end"], result):
            add_scene(valid, rec, result.events is None, window_id=wid, source_kind="window",
                      decision=decisions.get(index))
        persisted_events = events_by_window.get(wid)
        if persisted_events or (w["rule_version"] and result.events is not None):
            for ev in persisted_events or []:
                add_event(
                    build_kill_asset(
                        v,
                        float(ev["event_time_sec"]),
                        ev["weapon"],
                        ev["note"],
                        bool(ev["is_headshot"]),
                        bool(ev["is_one_clip"]),
                        ev["attribution"] == "uncertain",
                        event_type=str(ev["event_type"] or "knock"),
                        window_id=wid,
                        source_kind="window",
                        attribution_info={
                            "event_type": str(ev["event_type"] or "knock"),
                            "raw_attribution": ev["raw_attribution"],
                            "attribution": ev["attribution"],
                            "conflict": bool(ev["conflict"]),
                            "rule_action": ev["rule_action"],
                            "rule_reason": ev["rule_reason"],
                            "before_frame_sec": ev["before_frame_sec"],
                            "after_frame_sec": ev["after_frame_sec"],
                            "hud_evidence": json.loads(ev["evidence_json"] or "{}"),
                            "rule_version": ev["rule_version"],
                        },
                    )
                )
        else:
            for e in result.events or []:
                t = float(w["start"]) + parse_timestamp(e.time)
                if t <= float(w["end"]):
                    add_event(
                        build_kill_asset(
                            v,
                            t,
                            e.weapon,
                            e.note,
                            e.is_headshot,
                            e.is_one_clip,
                            e.attribution == "uncertain",
                            event_type=e.event_type,
                            window_id=wid,
                            source_kind="window",
                        )
                    )

    for r in legacy_rows:
        peak = float(r["peak_moment_sec"])
        if any(a <= peak <= b for a, b in analyzed):
            continue
        kills_raw = json.loads(r["kills_json"] or "[]")
        rec = HighlightRecord(
            id=int(r["id"]),
            video_id=int(r["video_id"]),
            source_video=str(v["file_path"]),
            video_name=str(v["file_name"]),
            start_sec=float(r["start_sec"]),
            end_sec=float(r["end_sec"]),
            peak_moment_sec=peak,
            duration_sec=float(r["duration_sec"]),
            score=float(r["score"]),
            category=str(r["category"]),
            knock_count=int(r["knock_count"]),
            headshot_count=int(r["headshot_count"]),
            is_squad_wipe=bool(r["is_squad_wipe"]),
            is_clutch=bool(r["is_clutch"]),
            is_shield_swap=bool(r["is_shield_swap"]),
            has_movement_tech=bool(r["has_movement_tech"]),
            legend=str(r["legend"]),
            weapons=json.loads(r["weapons_json"] or "[]"),
            tags=json.loads(r["tags_json"] or "[]"),
            hook_caption=str(r["hook_caption"]),
            reason=str(r["reason"]),
            kills=[KillEvent.model_validate(k) for k in kills_raw],
            archive_path=str(r["archive_path"] or ""),
            created_at=str(r["created_at"] or ""),
        )
        add_scene(True, rec, True, window_id=None, source_kind="legacy")

    # Reconcile human review edits using original source anchors (only unambiguous 1-to-1 moves).
    unmatched = [e for e in edits if e["key"] not in assets and e.get("kind") != "manual"]
    matches: dict[str, list[str]] = {}
    for e in unmatched:
        a, p, b = e["anchor"]
        matches[e["key"]] = [
            k
            for k, m in assets.items()
            if m["video_id"] == e["video_id"]
            and m["kind"] == e["kind"]
            and abs(m["record"]["peak_moment_sec"] - p) <= 1.0
            and min(b, m["record"]["end_sec"]) > max(a, m["record"]["start_sec"])
        ]
    exact = {e["key"] for e in edits if e["key"] in assets}
    used = [k for keys in matches.values() for k in keys]
    for e in edits:
        keys = matches.get(e["key"], [])
        found = assets.get(e["key"])
        if len(keys) == 1 and used.count(keys[0]) == 1 and keys[0] not in exact:
            found = assets.pop(keys[0], None)
        if found:
            merged = {
                **found,
                "key": e["key"],
                "status": e["status"],
                "anchor": e["anchor"],
            }
            if e.get("trimmed"):
                merged["record"] = {
                    **found["record"],
                    **{
                        field: e["record"][field]
                        for field in ("start_sec", "peak_moment_sec", "end_sec", "duration_sec")
                    },
                }
                merged["trimmed"] = True
            if e.get("confirmed"):
                merged.update(confirmed=True, uncertain=False)
            e = merged
        elif e["key"] in matches:
            e = {**e, "uncertain": True, "needs_match": True}
        elif e.get("kind") == "manual":
            e = {
                **e,
                "source_kind": "manual",
                "record": {
                    **e["record"],
                    "source_video": v["file_path"],
                    "video_name": v["file_name"],
                },
            }
        assets[e["key"]] = e

    if new_window_id is None:
        conn.execute("DELETE FROM review_assets WHERE video_id = ?", (video_id,))
    elif any(conn.execute("SELECT 1 FROM review_assets WHERE key=?", (key,)).fetchone() for key in assets):
        # Overlapping detections must keep the same winner and edits as a full rebuild.
        return sync_video_assets_conn(conn, video_id, threshold=threshold)
    for item in assets.values():
        upsert_review_asset_row(conn, item)
    return len(assets)


def migrate_review_assets_if_needed(
    conn,
    *,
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
        video_ids = [r["video_id"] for r in conn.execute(
            "SELECT DISTINCT video_id FROM review_windows WHERE rule_result LIKE '%flagged_conflict%'"
        )]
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
            sync_video_assets_conn(conn, vid, threshold=threshold)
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


def archive_scene_records(path: Path, window: dict, threshold: float):
    result = FineScanResult.model_validate_json(window["result"])
    decisions = json.loads(window["rule_result"] or "{}").get("highlight_decisions", [])
    conflicts = {d["index"] for d in decisions if d["action"] == "flagged_conflict"}
    for index, valid, record in _indexed_scene_records(path, window["start"], window["end"], result):
        if valid and record.score >= threshold and index not in conflicts:
            yield record


def scene_records(path: Path, start: float, end: float, result: FineScanResult):
    for _, valid, record in _indexed_scene_records(path, start, end, result):
        yield valid, record


def _indexed_scene_records(path: Path, start: float, end: float, result: FineScanResult):
    def absolute(timestamp):
        return round(min(end, start + parse_timestamp(timestamp)), 3)

    for index, scene in enumerate(result.highlights):
        a, b = sorted((absolute(scene.clip_start), absolute(scene.clip_end)))
        if b - a < 0.5:
            continue
        fields = scene.model_dump(
            exclude={
                "clip_start",
                "clip_end",
                "peak_moment",
                "is_valid_highlight",
                "kills",
            }
        )
        kills = [
            KillEvent(time_sec=absolute(e.time), **e.model_dump(exclude={"time"}))
            for e in scene.kills
        ]
        yield (
            index,
            scene.is_valid_highlight,
            HighlightRecord(
                source_video=str(path),
                video_name=path.name,
                start_sec=a,
                end_sec=b,
                duration_sec=b - a,
                peak_moment_sec=max(a, min(b, absolute(scene.peak_moment))),
                kills=kills,
                **fields,
            ),
        )
