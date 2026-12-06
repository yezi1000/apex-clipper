"""Source-based indexed material catalog, ordered cut lists, and bad-case annotations."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from .ffmpeg_utils import compute_fast_file_hash
from .materials import (
    build_kill_asset,
    row_to_review_asset,
    upsert_review_asset_row,
)
from .schemas import HighlightRecord


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def trim(record, start, peak, end, duration):
    start, peak, end = map(float, (start, peak, end))
    if not all(map(math.isfinite, (start, peak, end))) or not (
        0 <= start <= peak <= end <= duration and end - start >= 0.5
    ):
        raise ValueError("请保证入点 ≤ 爆点 ≤ 出点，片长至少 0.5 秒且在原片范围内")
    return dict(
        record,
        start_sec=start,
        end_sec=end,
        peak_moment_sec=peak,
        duration_sec=end - start,
    )


def material(video, kind, record, *, uncertain=False, recommended=False):
    rec = record.model_dump()
    key = f"{video['id']}:{kind}:{rec['peak_moment_sec']:.3f}"
    if kind == "scene":
        key += f":{rec['start_sec']:.3f}:{rec['end_sec']:.3f}"
    return {
        "key": key,
        "video_id": video["id"],
        "kind": kind,
        "record": rec,
        "uncertain": uncertain,
        "recommended": recommended,
        "status": "new",
    }


def kill_material(
    video,
    time,
    weapon,
    note,
    headshot,
    one_clip,
    uncertain,
    *,
    attribution_info=None,
):
    return build_kill_asset(
        video,
        time,
        weapon,
        note,
        headshot,
        one_clip,
        uncertain,
        attribution_info=attribution_info,
    )


def _row_to_annotation(row, *, include_raw: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": int(row["id"]),
        "video_id": int(row["video_id"]) if row["video_id"] is not None else None,
        "video_hash": row["video_hash"],
        "video_name": row["video_name"],
        "source_video": row["source_video"],
        "asset_key": row["asset_key"],
        "window_id": int(row["window_id"]) if row["window_id"] is not None else None,
        "window_start_sec": row["window_start_sec"],
        "window_end_sec": row["window_end_sec"],
        "window_hint": str(row["window_hint"] or "") if "window_hint" in row.keys() else "",
        "source_time_sec": float(row["source_time_sec"]),
        "start_sec": float(row["start_sec"]),
        "peak_sec": float(row["peak_sec"]),
        "end_sec": float(row["end_sec"]),
        "case_type": row["case_type"],
        "is_missed": bool(row["is_missed"]),
        "expected_attribution": row["expected_attribution"],
        "expected_event_type": row["expected_event_type"],
        "expected_weapon": row["expected_weapon"],
        "note": row["note"],
        "active": bool(row["active"]),
        "model_judgment": json.loads(row["model_judgment_json"] or "{}"),
        "model": row["model"],
        "prompt_version": row["prompt_version"],
        "schema_version": row["schema_version"],
        "rule_version": row["rule_version"],
        "revision": int(row["revision"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }
    if include_raw:
        out["raw_model_output"] = (
            json.loads(row["raw_model_output_json"]) if row["raw_model_output_json"] else None
        )
        out["rule_output"] = (
            json.loads(row["rule_output_json"]) if row["rule_output_json"] else None
        )
    return out


def _annotation_evidence(conn, video_id, asset_key, peak, threshold):
    window_row = None
    model_judgment: dict[str, Any] = {}
    if asset_key:
        a_row = conn.execute(
            "SELECT * FROM review_assets WHERE key=? AND video_id=?", (asset_key, video_id)
        ).fetchone()
        if a_row is None:
            raise ValueError("素材与录像不匹配")
        asset = row_to_review_asset(a_row, threshold=threshold)
        rec = asset["record"]
        model_judgment = {
            "asset_key": asset["key"],
            "kind": asset["kind"],
            "event_type": asset.get("event_type", ""),
            "start_sec": rec["start_sec"],
            "peak_moment_sec": rec["peak_moment_sec"],
            "end_sec": rec["end_sec"],
            "score": rec.get("score", 0.0),
            "category": rec.get("category", ""),
            "weapons": rec.get("weapons", []),
            "hook_caption": rec.get("hook_caption", ""),
            "uncertain": bool(asset.get("uncertain")),
            "raw_attribution": asset.get("raw_attribution", ""),
            "attribution": "uncertain" if asset.get("uncertain") else "player",
            "conflict": bool(asset.get("conflict")),
            "rule_action": asset.get("rule_action", ""),
            "rule_reason": asset.get("rule_reason", ""),
            "before_frame_sec": asset.get("before_frame_sec"),
            "after_frame_sec": asset.get("after_frame_sec"),
        }
        if asset.get("window_id") is not None:
            window_row = conn.execute(
                "SELECT * FROM review_windows WHERE id=? AND start<=? AND end>=?",
                (int(asset["window_id"]), peak, peak),
            ).fetchone()

    if window_row is None:
        window_row = conn.execute(
            """
            SELECT * FROM review_windows
            WHERE video_id = ? AND start <= ? AND end >= ?
            ORDER BY (end - start) ASC, id ASC
            LIMIT 1
            """,
            (video_id, peak, peak),
        ).fetchone()

    window = dict(window_row) if window_row is not None else {}
    return {
        "window_id": window.get("id"),
        "window_start_sec": window.get("start"),
        "window_end_sec": window.get("end"),
        "window_hint": window.get("hint") or "",
        "raw_model_output_json": window.get("raw_result") or window.get("result"),
        "rule_output_json": window.get("rule_result"),
        "model_judgment_json": json.dumps(model_judgment, ensure_ascii=False),
        "model": window.get("model") or "",
        "prompt_version": window.get("prompt_version") or "",
        "schema_version": window.get("schema_version") or "",
        "rule_version": window.get("rule_version") or "",
    }


def _rebind_annotation(conn, row, key, missed, peak, threshold):
    # Retain the original model evidence in the revision it belonged to.
    conn.execute(
        "UPDATE annotation_revisions SET snapshot_json=? WHERE annotation_id=? AND revision=?",
        (json.dumps(_row_to_annotation(row, include_raw=True), ensure_ascii=False),
         row["id"], row["revision"]),
    )
    evidence = _annotation_evidence(conn, row["video_id"], key, peak, threshold)
    fields = ", ".join(f"{name}=?" for name in evidence)
    conn.execute(
        f"UPDATE review_annotations SET {fields}, asset_key=?, is_missed=?, source_time_sec=? WHERE id=?",
        (*evidence.values(), key, int(missed), peak, row["id"]),
    )


def migrate_missed_annotations(conn):
    if conn.execute("SELECT 1 FROM schema_meta WHERE key='missed_annotation_evidence_v1'").fetchone():
        return
    rows = conn.execute(
        """SELECT * FROM review_annotations
           WHERE revision > 1 AND substr(case_type,1,7)='missed_'
             AND (is_missed=0 OR asset_key!='' OR peak_sec NOT BETWEEN window_start_sec AND window_end_sec)"""
    ).fetchall()
    for row in rows:
        _rebind_annotation(conn, row, "", True, row["peak_sec"], 5.5)
        now = _now_iso()
        conn.execute("UPDATE review_annotations SET revision=revision+1, updated_at=? WHERE id=?", (now, row["id"]))
        saved = conn.execute("SELECT * FROM review_annotations WHERE id=?", (row["id"],)).fetchone()
        conn.execute(
            "INSERT INTO annotation_revisions(annotation_id, revision, action, snapshot_json, created_at) "
            "VALUES (?,?,?,?,?)",
            (row["id"], saved["revision"], "repair", json.dumps(_row_to_annotation(saved), ensure_ascii=False), now),
        )
    conn.execute("INSERT INTO schema_meta(key,value) VALUES ('missed_annotation_evidence_v1','1')")


class ReviewLibrary:
    def __init__(self, db, threshold=5.5):
        self.db = db
        self.threshold = float(threshold)

    def _build_asset_where(
        self,
        *,
        video_id: Optional[int] = None,
        status_filter: str = "all",
        kind: str = "",
        weapon: str = "",
        search: str = "",
    ) -> tuple[str, list[Any]]:
        clauses = ["a.video_id IN (SELECT id FROM source_videos WHERE file_path IS NOT NULL)"]
        params: list[Any] = []
        if video_id is not None:
            clauses.append("a.video_id = ?")
            params.append(int(video_id))
        if kind:
            clauses.append("a.kind = ?")
            params.append(kind)
        if status_filter == "rejected":
            clauses.append("a.status = 'rejected'")
        else:
            clauses.append("a.status != 'rejected'")
            if status_filter == "rec":
                clauses.append("a.is_valid_scene = 1 AND (a.conflict = 0 OR a.confirmed = 1) AND a.score >= ?")
                params.append(self.threshold)
            elif status_filter == "uncertain":
                clauses.append("a.uncertain = 1")
            elif status_filter == "star":
                clauses.append("a.status = 'star'")
        if weapon:
            clauses.append(
                "EXISTS (SELECT 1 FROM asset_weapons aw WHERE aw.asset_key = a.key AND aw.weapon = ?)"
            )
            params.append(weapon)
        q = search.strip().lower()
        if q:
            clauses.append("a.search_text LIKE ?")
            params.append(f"%{q}%")
        return " AND ".join(clauses), params

    def _order_sql(self, sort: str) -> str:
        if sort == "aim":
            return (
                "(-(a.is_one_clip + CASE WHEN a.headshot_count > 0 THEN 1 ELSE 0 END) * 1000 "
                "- a.knock_count) ASC, a.video_id ASC, a.peak_moment_sec ASC, a.key ASC"
            )
        if sort == "clutch":
            return (
                "-(a.is_clutch * 100 + a.is_squad_wipe * 10 + a.is_shield_swap) ASC, "
                "a.video_id ASC, a.peak_moment_sec ASC, a.key ASC"
            )
        if sort == "score":
            return "a.score DESC, a.video_id ASC, a.peak_moment_sec ASC, a.key ASC"
        return "a.video_id ASC, a.peak_moment_sec ASC, a.key ASC"

    def bootstrap(self) -> dict[str, Any]:
        """Lightweight initial payload for the review desk (no full-asset transfer)."""
        with self.db._connect() as conn:
            videos = [
                dict(v)
                for v in conn.execute(
                    "SELECT * FROM source_videos WHERE file_path IS NOT NULL ORDER BY id"
                )
            ]
            lists = [
                dict(p, items=json.loads(p["items"]))
                for p in conn.execute("SELECT * FROM cut_lists ORDER BY id")
            ]
            weapons = [
                r["weapon"]
                for r in conn.execute(
                    """
                    SELECT DISTINCT aw.weapon
                    FROM asset_weapons aw
                    JOIN review_assets a ON a.key = aw.asset_key
                    WHERE a.video_id IN (SELECT id FROM source_videos WHERE file_path IS NOT NULL)
                    ORDER BY aw.weapon
                    """
                )
            ]
        return {
            "videos": videos,
            "lists": lists,
            "weapons": weapons,
            "threshold": self.threshold,
        }

    def query_assets(
        self,
        *,
        video_id: Optional[int] = None,
        status_filter: str = "all",
        kind: str = "",
        weapon: str = "",
        sort: str = "time",
        search: str = "",
        page: int = 1,
        page_size: int = 50,
    ) -> dict[str, Any]:
        """Execute filtering, sorting, and pagination directly in SQLite."""
        page = max(1, int(page))
        page_size = max(1, min(200, int(page_size)))
        offset = (page - 1) * page_size
        where_sql, params = self._build_asset_where(
            video_id=video_id,
            status_filter=status_filter,
            kind=kind,
            weapon=weapon,
            search=search,
        )
        order_sql = self._order_sql(sort)

        pool_clauses = ["video_id IN (SELECT id FROM source_videos WHERE file_path IS NOT NULL)"]
        pool_params: list[Any] = []
        if video_id is not None:
            pool_clauses.append("video_id = ?")
            pool_params.append(int(video_id))
        pool_where = " AND ".join(pool_clauses)

        with self.db._connect() as conn:
            pool_stats = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN uncertain = 1 AND status != 'rejected' THEN 1 ELSE 0 END) AS uncertain
                FROM review_assets
                WHERE {pool_where}
                """,
                pool_params,
            ).fetchone()
            filtered_total = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM review_assets a WHERE {where_sql}",
                    params,
                ).fetchone()[0]
            )
            rows = conn.execute(
                f"SELECT a.* FROM review_assets a WHERE {where_sql} ORDER BY {order_sql} LIMIT ? OFFSET ?",
                [*params, page_size, offset],
            ).fetchall()

        items = [row_to_review_asset(r, threshold=self.threshold) for r in rows]
        return {
            "items": items,
            "page": page,
            "page_size": page_size,
            "total": int(pool_stats["total"] or 0),
            "filtered": filtered_total,
            "uncertain": int(pool_stats["uncertain"] or 0),
            "has_more": (offset + len(items)) < filtered_total,
        }

    def query_windows(self, *, video_id: Optional[int] = None) -> list[dict[str, Any]]:
        """Fetch lightweight analysis windows without large raw/rule JSON blobs."""
        sql = (
            "SELECT id, video_id, start, end, hint, manual, pending, "
            "model, prompt_version, schema_version, rule_version, analyzed_at "
            "FROM review_windows "
            "WHERE video_id IN (SELECT id FROM source_videos WHERE file_path IS NOT NULL)"
        )
        params: list[Any] = []
        if video_id is not None:
            sql += " AND video_id = ?"
            params.append(int(video_id))
        sql += " ORDER BY video_id, start"
        with self.db._connect() as conn:
            return [dict(w) for w in conn.execute(sql, params)]

    def get_asset(self, key: str) -> Optional[dict[str, Any]]:
        with self.db._connect() as conn:
            row = conn.execute("SELECT * FROM review_assets WHERE key = ?", (key,)).fetchone()
            return row_to_review_asset(row, threshold=self.threshold) if row else None

    def get_cut_list(self, list_id: int) -> Optional[dict[str, Any]]:
        with self.db._connect() as conn:
            row = conn.execute("SELECT * FROM cut_lists WHERE id = ?", (int(list_id),)).fetchone()
            return dict(row, items=json.loads(row["items"])) if row else None

    def catalog(self) -> dict[str, Any]:
        """Full catalog snapshot backed directly by materialized review_assets (backward compatible)."""
        with self.db._connect() as conn:
            videos = [
                dict(v)
                for v in conn.execute(
                    "SELECT * FROM source_videos WHERE file_path IS NOT NULL ORDER BY id"
                )
            ]
            windows = [
                dict(w)
                for w in conn.execute(
                    "SELECT id, video_id, start, end, hint, manual, pending, "
                    "model, prompt_version, schema_version, rule_version, analyzed_at "
                    "FROM review_windows "
                    "WHERE video_id IN (SELECT id FROM source_videos WHERE file_path IS NOT NULL) "
                    "ORDER BY video_id, start"
                )
            ]
            asset_rows = conn.execute(
                "SELECT * FROM review_assets "
                "WHERE video_id IN (SELECT id FROM source_videos WHERE file_path IS NOT NULL) "
                "ORDER BY video_id, peak_moment_sec, key"
            ).fetchall()
            lists = [
                dict(p, items=json.loads(p["items"]))
                for p in conn.execute("SELECT * FROM cut_lists ORDER BY id")
            ]
        return {
            "videos": videos,
            "windows": windows,
            "assets": [row_to_review_asset(r, threshold=self.threshold) for r in asset_rows],
            "lists": lists,
        }

    def change_detail(self, op: str, data: dict[str, Any]) -> dict[str, Any]:
        """Execute a targeted O(1) mutation and return only the affected entity (no full-catalog load)."""
        with self.db._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if op == "list":
                name = str(data["name"]).strip()
                if not name or len(name) > 100:
                    raise ValueError("剪辑单名称应为 1–100 个字符")
                if data.get("top"):
                    rows = conn.execute(
                        """
                        SELECT * FROM review_assets
                        WHERE video_id IN (SELECT id FROM source_videos WHERE file_path IS NOT NULL)
                          AND is_valid_scene = 1 AND (conflict = 0 OR confirmed = 1)
                          AND score >= ?
                          AND status != 'rejected'
                        ORDER BY score DESC, video_id ASC, peak_moment_sec ASC, key ASC
                        LIMIT 12
                        """,
                        (self.threshold,),
                    ).fetchall()
                    items = [
                        self.snapshot(row_to_review_asset(r, threshold=self.threshold))
                        for r in rows
                    ]
                else:
                    items = []
                list_id = int(
                    conn.execute(
                        "INSERT INTO cut_lists(name,items) VALUES (?,?)",
                        (name, json.dumps(items, ensure_ascii=False)),
                    ).lastrowid
                )
                row = conn.execute("SELECT * FROM cut_lists WHERE id=?", (list_id,)).fetchone()
                return {"value": list_id, "list": dict(row, items=json.loads(row["items"]))}

            if op in {"manual", "window"}:
                v_row = conn.execute(
                    "SELECT * FROM source_videos WHERE id=? AND file_path IS NOT NULL",
                    (int(data["video_id"]),),
                ).fetchone()
                if v_row is None:
                    raise KeyError(data["video_id"])
                video = dict(v_row)
                rec = trim({}, data["start"], data["peak"], data["end"], video["duration_sec"])
                title = str(data.get("title", "")).strip() or "手动片段"
                if op == "window":
                    conn.execute("INSERT OR IGNORE INTO coarse_runs VALUES (?)", (video["id"],))
                    conn.execute(
                        "UPDATE source_videos SET scan_complete=0 WHERE id=?",
                        (video["id"],),
                    )
                    conn.execute(
                        """INSERT INTO review_windows(video_id,start,end,hint,manual,source_strategy) VALUES (?,?,?,?,1,'manual')
                        ON CONFLICT(video_id,start,end) DO UPDATE SET manual=1,source_strategy='manual',hint=excluded.hint,pending=1""",
                        (video["id"], rec["start_sec"], rec["end_sec"], title),
                    )
                    w_row = conn.execute(
                        "SELECT id, video_id, start, end, hint, manual, pending, "
                        "model, prompt_version, schema_version, rule_version, analyzed_at "
                        "FROM review_windows WHERE video_id=? AND start=? AND end=?",
                        (video["id"], rec["start_sec"], rec["end_sec"]),
                    ).fetchone()
                    return {"value": None, "window": dict(w_row)}
                record = HighlightRecord(
                    **rec,
                    source_video=video["file_path"],
                    video_name=video["file_name"],
                    category="手动",
                    score=0,
                    hook_caption=title,
                )
                item = material(video, "manual", record)
                item["key"] = f"manual:{uuid4().hex}"
                item["source_kind"] = "manual"
                conn.execute(
                    "INSERT OR REPLACE INTO review_edits VALUES (?,?)",
                    (item["key"], json.dumps(item, ensure_ascii=False)),
                )
                upsert_review_asset_row(conn, item)
                return {"value": item["key"], "asset": item}

            if op == "relink":
                old_row = conn.execute(
                    "SELECT * FROM review_assets WHERE key=?", (data["key"],)
                ).fetchone()
                new_row = conn.execute(
                    "SELECT * FROM review_assets WHERE key=?", (data["target"],)
                ).fetchone()
                if old_row is None:
                    raise KeyError(data["key"])
                if new_row is None:
                    raise KeyError(data["target"])
                old = row_to_review_asset(old_row, threshold=self.threshold)
                new = row_to_review_asset(new_row, threshold=self.threshold)
                if (
                    not old.get("needs_match")
                    or old["video_id"] != new["video_id"]
                    or old["kind"] != new["kind"]
                    or old["key"] == new["key"]
                ):
                    raise ValueError("请选择同录像、同类型的识别结果")
                if conn.execute(
                    "SELECT 1 FROM review_edits WHERE key=?", (new["key"],)
                ).fetchone():
                    raise ValueError("目标已有人工编辑")
                r = new["record"]
                new["anchor"] = [r["start_sec"], r["peak_moment_sec"], r["end_sec"]]
                for field in ("start_sec", "end_sec", "peak_moment_sec", "duration_sec"):
                    r[field] = old["record"][field]
                new["trimmed"] = True
                new["status"] = old["status"]
                conn.execute("DELETE FROM review_edits WHERE key=?", (old["key"],))
                conn.execute("DELETE FROM review_assets WHERE key=?", (old["key"],))
                conn.execute(
                    "INSERT OR REPLACE INTO review_edits VALUES (?,?)",
                    (new["key"], json.dumps(new, ensure_ascii=False)),
                )
                upsert_review_asset_row(conn, new)
                return {"value": new["key"], "asset": new, "removed_key": old["key"]}

            if op == "edit":
                row = conn.execute(
                    "SELECT * FROM review_assets WHERE key=?", (data["key"],)
                ).fetchone()
                if row is None:
                    raise KeyError(data["key"])
                item = row_to_review_asset(row, threshold=self.threshold)
                record = item["record"]
                item.setdefault(
                    "anchor",
                    [record["start_sec"], record["peak_moment_sec"], record["end_sec"]],
                )
                if "start" in data:
                    v_row = conn.execute(
                        "SELECT duration_sec FROM source_videos WHERE id=?",
                        (item["video_id"],),
                    ).fetchone()
                    if v_row is None:
                        raise ValueError("录像不可用")
                    item["trimmed"] = True
                    item["record"] = trim(
                        record,
                        data["start"],
                        data["peak"],
                        data["end"],
                        float(v_row["duration_sec"]),
                    )
                if "status" in data:
                    if data["status"] not in {"new", "star", "seen", "rejected"}:
                        raise ValueError("审核状态无效")
                    item["status"] = data["status"]
                if data.get("confirm"):
                    item.update(confirmed=True, uncertain=False)
                    item["recommended"] = item["is_valid_scene"] and record["score"] >= self.threshold
                conn.execute(
                    "INSERT OR REPLACE INTO review_edits VALUES (?,?)",
                    (item["key"], json.dumps(item, ensure_ascii=False)),
                )
                upsert_review_asset_row(conn, item)
                return {"value": item["key"], "asset": item}

            # Cut-list operations (refresh only the modified cut list)
            row = conn.execute(
                "SELECT * FROM cut_lists WHERE id=?", (int(data["list_id"]),)
            ).fetchone()
            if not row or row["revision"] != int(data["revision"]):
                raise ValueError("剪辑单已更改，请刷新")
            items = json.loads(row["items"])
            if op == "append":
                a_row = conn.execute(
                    "SELECT * FROM review_assets WHERE key=?", (data["key"],)
                ).fetchone()
                if a_row is None:
                    raise KeyError(data["key"])
                items.append(self.snapshot(row_to_review_asset(a_row, threshold=self.threshold)))
            else:
                i = int(data["index"])
                if not 0 <= i < len(items):
                    raise ValueError("片段序号无效")
                if op == "remove":
                    items.pop(i)
                elif op == "move":
                    dest = int(data["to"])
                    if not 0 <= dest < len(items):
                        raise ValueError("目标序号无效")
                    items.insert(dest, items.pop(i))
                elif op == "trim":
                    v_row = conn.execute(
                        "SELECT duration_sec FROM source_videos WHERE id=?",
                        (int(items[i]["video_id"]),),
                    ).fetchone()
                    if v_row is None:
                        raise ValueError("原录像不可用")
                    items[i]["record"] = trim(
                        items[i]["record"],
                        data["start"],
                        data["peak"],
                        data["end"],
                        float(v_row["duration_sec"]),
                    )
                else:
                    raise ValueError("未知操作")
            new_rev = int(row["revision"]) + 1
            conn.execute(
                "UPDATE cut_lists SET items=?, revision=? WHERE id=?",
                (json.dumps(items, ensure_ascii=False), new_rev, row["id"]),
            )
            return {
                "value": None,
                "list": {
                    "id": int(row["id"]),
                    "name": row["name"],
                    "items": items,
                    "revision": new_rev,
                },
            }

    def change(self, op: str, data: dict[str, Any]):
        return self.change_detail(op, data)["value"]

    # ---------- TODO #4: In-player Bad-case Annotations & Revision History ----------

    def list_annotations(
        self,
        *,
        video_id: Optional[int] = None,
        video_hash: Optional[str] = None,
        include_inactive: bool = False,
        include_raw: bool = False,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if video_id is not None:
            clauses.append("video_id = ?")
            params.append(int(video_id))
        if video_hash is not None:
            clauses.append("video_hash = ?")
            params.append(video_hash)
        if not include_inactive:
            clauses.append("active = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.db._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM review_annotations {where} ORDER BY video_hash, peak_sec, id",
                params,
            ).fetchall()
        return [_row_to_annotation(r, include_raw=include_raw) for r in rows]

    def get_annotation_history(self, annotation_id: int) -> list[dict[str, Any]]:
        with self.db._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM annotation_revisions WHERE annotation_id = ? ORDER BY revision ASC, id ASC",
                (int(annotation_id),),
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "annotation_id": int(r["annotation_id"]),
                "revision": int(r["revision"]),
                "action": r["action"],
                "snapshot": json.loads(r["snapshot_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def annotate(self, data: dict[str, Any]) -> dict[str, Any]:
        """Create a new bad-case / correction / missed-event annotation with immutable model snapshots."""
        now = _now_iso()
        case_type = str(data.get("case_type") or "other").strip()
        if not case_type:
            raise ValueError("请选择标注类型")

        with self.db._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            v_row = conn.execute(
                "SELECT * FROM source_videos WHERE id=? AND file_path IS NOT NULL",
                (int(data["video_id"]),),
            ).fetchone()
            if v_row is None:
                raise ValueError("录像不可用")
            duration = float(v_row["duration_sec"])

            peak = float(data.get("peak", data.get("source_time", 0.0)))
            source_time = float(data.get("source_time", peak))
            if not math.isfinite(peak) or not (0.0 <= peak <= duration):
                raise ValueError("标注时间超出原片范围")
            start = float(data.get("start", max(0.0, peak - 3.5)))
            end = float(data.get("end", min(duration, peak + 2.0)))
            bounds = trim({}, start, peak, end, duration)

            asset_key = str(data.get("asset_key") or "").strip()
            is_missed = case_type.startswith("missed_") or bool(data.get("is_missed", not asset_key))
            expected_attr = str(data.get("expected_attribution") or "").strip()
            expected_ev = str(data.get("expected_event_type") or "").strip()
            expected_weapon = str(data.get("expected_weapon") or "").strip()
            note = str(data.get("note") or "").strip()

            if is_missed:
                asset_key = ""
            evidence = _annotation_evidence(conn, v_row["id"], asset_key, peak, self.threshold)

            cur = conn.execute(
                """
                INSERT INTO review_annotations(
                    video_id, video_hash, video_name, source_video, asset_key,
                    window_id, window_start_sec, window_end_sec, window_hint,
                    source_time_sec, start_sec, peak_sec, end_sec,
                    case_type, is_missed, expected_attribution, expected_event_type,
                    expected_weapon, note, active,
                    raw_model_output_json, rule_output_json, model_judgment_json,
                    model, prompt_version, schema_version, rule_version,
                    revision, created_at, updated_at
                ) VALUES (
                    ?,?,?,?,?,
                    ?,?,?,?,
                    ?,?,?,?,
                    ?,?,?,?,
                    ?,?,1,
                    ?,?,?,
                    ?,?,?,?,
                    1,?,?
                )
                """,
                (
                    int(v_row["id"]),
                    v_row["file_hash"],
                    v_row["file_name"],
                    v_row["file_path"],
                    asset_key,
                    evidence["window_id"],
                    evidence["window_start_sec"],
                    evidence["window_end_sec"],
                    evidence["window_hint"],
                    round(source_time, 3),
                    round(bounds["start_sec"], 3),
                    round(bounds["peak_moment_sec"], 3),
                    round(bounds["end_sec"], 3),
                    case_type,
                    int(is_missed),
                    expected_attr,
                    expected_ev,
                    expected_weapon,
                    note,
                    evidence["raw_model_output_json"],
                    evidence["rule_output_json"],
                    evidence["model_judgment_json"],
                    evidence["model"],
                    evidence["prompt_version"],
                    evidence["schema_version"],
                    evidence["rule_version"],
                    now,
                    now,
                ),
            )
            ann_id = int(cur.lastrowid)
            created_row = conn.execute(
                "SELECT * FROM review_annotations WHERE id=?", (ann_id,)
            ).fetchone()
            ann_dict = _row_to_annotation(created_row, include_raw=False)
            conn.execute(
                """
                INSERT INTO annotation_revisions(annotation_id, revision, action, snapshot_json, created_at)
                VALUES (?, 1, 'create', ?, ?)
                """,
                (ann_id, json.dumps(ann_dict, ensure_ascii=False), now),
            )
        return ann_dict

    def revise_annotation(self, annotation_id: int, data: dict[str, Any]) -> dict[str, Any]:
        """Update an existing annotation while appending an immutable history revision."""
        now = _now_iso()
        with self.db._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM review_annotations WHERE id=?", (int(annotation_id),)
            ).fetchone()
            if row is None:
                raise ValueError("标注不存在")
            if "expected_revision" in data and data["expected_revision"] is not None:
                exp_rev = int(data["expected_revision"])
                if exp_rev != int(row["revision"]):
                    raise ValueError(
                        f"标注已被其他会话更新（当前第 {row['revision']} 版，提交基准第 {exp_rev} 版），请刷新后重试"
                    )
            duration = float(row["end_sec"]) + 10000.0
            if row["video_id"] is not None:
                v_row = conn.execute(
                    "SELECT duration_sec FROM source_videos WHERE id=?", (int(row["video_id"]),)
                ).fetchone()
                if v_row is not None:
                    duration = float(v_row["duration_sec"])

            start = float(data.get("start", row["start_sec"]))
            peak = float(data.get("peak", row["peak_sec"]))
            end = float(data.get("end", row["end_sec"]))
            bounds = trim({}, start, peak, end, duration)

            case_type = str(data.get("case_type", row["case_type"])).strip() or row["case_type"]
            expected_attr = str(data.get("expected_attribution", row["expected_attribution"])).strip()
            expected_ev = str(data.get("expected_event_type", row["expected_event_type"])).strip()
            expected_weapon = str(data.get("expected_weapon", row["expected_weapon"])).strip()
            note = str(data.get("note", row["note"])).strip()
            new_rev = int(row["revision"]) + 1

            missed = case_type.startswith("missed_") or bool(data.get("is_missed", row["is_missed"]))
            key = "" if missed else str(data.get("asset_key", row["asset_key"]) or "")
            same_window = (
                row["window_start_sec"] is not None
                and row["window_start_sec"] <= peak <= row["window_end_sec"]
            )
            if (key != row["asset_key"] or missed != bool(row["is_missed"])
                    or (peak != row["peak_sec"] and not same_window)):
                _rebind_annotation(conn, row, key, missed, peak, self.threshold)

            conn.execute(
                """
                UPDATE review_annotations
                SET start_sec=?, peak_sec=?, end_sec=?, case_type=?,
                    expected_attribution=?, expected_event_type=?, expected_weapon=?,
                    note=?, active=1, revision=?, updated_at=?
                WHERE id=?
                """,
                (
                    round(bounds["start_sec"], 3),
                    round(bounds["peak_moment_sec"], 3),
                    round(bounds["end_sec"], 3),
                    case_type,
                    expected_attr,
                    expected_ev,
                    expected_weapon,
                    note,
                    new_rev,
                    now,
                    int(annotation_id),
                ),
            )
            updated_row = conn.execute(
                "SELECT * FROM review_annotations WHERE id=?", (int(annotation_id),)
            ).fetchone()
            ann_dict = _row_to_annotation(updated_row, include_raw=False)
            conn.execute(
                """
                INSERT INTO annotation_revisions(annotation_id, revision, action, snapshot_json, created_at)
                VALUES (?, ?, 'update', ?, ?)
                """,
                (int(annotation_id), new_rev, json.dumps(ann_dict, ensure_ascii=False), now),
            )
        return ann_dict

    def set_annotation_active(
        self,
        annotation_id: int,
        *,
        active: bool,
        expected_revision: Optional[int] = None,
    ) -> dict[str, Any]:
        """Soft undo/restore an annotation while preserving complete revision history."""
        now = _now_iso()
        action = "restore" if active else "undo"
        with self.db._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM review_annotations WHERE id=?", (int(annotation_id),)
            ).fetchone()
            if row is None:
                raise ValueError("标注不存在")
            if expected_revision is not None:
                exp_rev = int(expected_revision)
                if exp_rev != int(row["revision"]):
                    raise ValueError(
                        f"标注已被其他会话更新（当前第 {row['revision']} 版，提交基准第 {exp_rev} 版），请刷新后重试"
                    )
            new_rev = int(row["revision"]) + 1
            conn.execute(
                "UPDATE review_annotations SET active=?, revision=?, updated_at=? WHERE id=?",
                (int(active), new_rev, now, int(annotation_id)),
            )
            updated_row = conn.execute(
                "SELECT * FROM review_annotations WHERE id=?", (int(annotation_id),)
            ).fetchone()
            ann_dict = _row_to_annotation(updated_row, include_raw=False)
            conn.execute(
                """
                INSERT INTO annotation_revisions(annotation_id, revision, action, snapshot_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (int(annotation_id), new_rev, action, json.dumps(ann_dict, ensure_ascii=False), now),
            )
        return ann_dict

    @staticmethod
    def snapshot(item):
        return {k: item[k] for k in ("video_id", "key", "record")}

    def export_records(self, list_id):
        with self.db._connect() as conn:
            row = conn.execute("SELECT * FROM cut_lists WHERE id=?", (int(list_id),)).fetchone()
            if row is None:
                raise ValueError("剪辑单不存在或为空")
            items = json.loads(row["items"])
            if not items:
                raise ValueError("剪辑单不存在或为空")
            vids = list({int(it["video_id"]) for it in items})
            placeholders = ",".join("?" for _ in vids)
            videos = {
                int(v["id"]): dict(v)
                for v in conn.execute(
                    f"SELECT * FROM source_videos WHERE id IN ({placeholders}) AND file_path IS NOT NULL",
                    vids,
                )
            }
        checked = set()
        records = []
        for item in items:
            v = videos.get(int(item["video_id"]))
            if not v:
                raise ValueError("剪辑单中有不可用的原录像")
            if v["id"] not in checked:
                if compute_fast_file_hash(Path(v["file_path"])) != v["file_hash"]:
                    raise ValueError(f"原录像已更换: {v['file_name']}")
                checked.add(v["id"])
            records.append(
                HighlightRecord.model_validate(
                    dict(
                        item["record"],
                        source_video=v["file_path"],
                        video_name=v["file_name"],
                    )
                )
            )
        return records
