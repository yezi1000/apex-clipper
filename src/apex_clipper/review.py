"""Source-based material catalog and independent, ordered edit lists."""

from __future__ import annotations

import json
import math
from pathlib import Path
from uuid import uuid4

from .ffmpeg_utils import compute_fast_file_hash
from .materials import scene_records
from .schemas import FineScanResult, HighlightRecord, parse_timestamp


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


def kill_material(video, time, weapon, note, headshot, one_clip, uncertain):
    duration = video["duration_sec"]
    time = min(duration, max(0, time))
    a, b = max(0, time - 3.5), min(duration, time + 2)
    rec = HighlightRecord(
        source_video=video["file_path"],
        video_name=video["file_name"],
        start_sec=a,
        end_sec=b,
        peak_moment_sec=time,
        duration_sec=b - a,
        category="常规击杀",
        score=0,
        knock_count=int(not uncertain),
        weapons=[weapon],
        headshot_count=int(headshot),
        tags=["一梭子"] if one_clip else [],
        hook_caption=note or f"{weapon} · {'待确认' if uncertain else '击倒'}",
    )
    return material(video, "kill", rec, uncertain=uncertain)


class ReviewLibrary:
    def __init__(self, db, threshold=5.5):
        self.db = db
        self.threshold = threshold

    def catalog(self):
        with self.db._connect() as conn:
            conn.execute("BEGIN")
            videos = {
                v["id"]: dict(v)
                for v in conn.execute(
                    "SELECT * FROM source_videos WHERE file_path IS NOT NULL"
                )
            }
            windows = [
                dict(w)
                for w in conn.execute(
                    "SELECT * FROM review_windows ORDER BY video_id,start"
                )
            ]
            edits = [
                json.loads(e[0])
                for e in conn.execute("SELECT payload FROM review_edits")
            ]
            lists = [
                dict(p, items=json.loads(p["items"]))
                for p in conn.execute("SELECT * FROM cut_lists ORDER BY id")
            ]
            legacy = [
                self.db._row_to_record(r)
                for r in conn.execute("SELECT * FROM highlights")
            ]
        assets = {}
        analyzed = {}

        def add_scene(v, valid, rec, legacy_events):
            item = material(
                v, "scene", rec, recommended=valid and rec.score >= self.threshold
            )
            assets[item["key"]] = item
            if legacy_events:
                for k in rec.kills:
                    if k.event_type in {"knock", "elimination"}:
                        add_event(
                            kill_material(
                                v,
                                k.time_sec,
                                k.weapon,
                                k.note,
                                k.is_headshot,
                                k.is_one_clip,
                                k.event_type == "elimination",
                            )
                        )

        def add_event(item):
            # Exact source times collapse repetitions across overlapping analysis windows.
            previous = assets.get(item["key"])
            if previous is None or previous["uncertain"]:
                assets[item["key"]] = item

        for w in windows:
            v = videos.get(w["video_id"])
            raw = w.pop("result")
            if not v or not raw:
                continue
            result = FineScanResult.model_validate_json(raw)
            analyzed.setdefault(v["id"], []).append((w["start"], w["end"]))
            for valid, rec in scene_records(
                Path(v["file_path"]), w["start"], w["end"], result
            ):
                add_scene(v, valid, rec, result.events is None)
            for e in result.events or []:
                t = w["start"] + parse_timestamp(e.time)
                if t <= w["end"]:
                    add_event(
                        kill_material(
                            v,
                            t,
                            e.weapon,
                            e.note,
                            e.is_headshot,
                            e.is_one_clip,
                            e.attribution == "uncertain",
                        )
                    )
        for rec in legacy:
            v = videos.get(rec.video_id)
            if v and not any(
                a <= rec.peak_moment_sec <= b for a, b in analyzed.get(v["id"], [])
            ):
                add_scene(v, True, rec, True)

        # Edits keep their original source anchors. Only unambiguous one-to-one matches move.
        unmatched = [
            e for e in edits if e["key"] not in assets and e["kind"] != "manual"
        ]
        matches = {}
        for e in unmatched:
            a, p, b = e["anchor"]
            matches[e["key"]] = [
                k
                for k, m in assets.items()
                if m["video_id"] == e["video_id"]
                and m["kind"] == e["kind"]
                and abs(m["record"]["peak_moment_sec"] - p) <= 1
                and min(b, m["record"]["end_sec"]) > max(a, m["record"]["start_sec"])
            ]
        exact = {e["key"] for e in edits if e["key"] in assets}
        used = [k for keys in matches.values() for k in keys]
        for e in edits:
            if e["video_id"] not in videos:
                continue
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
                            for field in (
                                "start_sec",
                                "peak_moment_sec",
                                "end_sec",
                                "duration_sec",
                            )
                        },
                    }
                    merged["trimmed"] = True
                if e.get("confirmed"):
                    merged.update(confirmed=True, uncertain=False)
                e = merged
            elif e["key"] in matches:
                e.update(uncertain=True, needs_match=True)
            assets[e["key"]] = e
        return {
            "videos": list(videos.values()),
            "windows": [w for w in windows if w["video_id"] in videos],
            "assets": list(assets.values()),
            "lists": lists,
        }

    def change(self, op, data):
        state = self.catalog()
        videos = {v["id"]: v for v in state["videos"]}
        assets = {m["key"]: m for m in state["assets"]}
        with self.db._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if op == "list":
                name = str(data["name"]).strip()
                if not name or len(name) > 100:
                    raise ValueError("剪辑单名称应为 1–100 个字符")
                if data.get("top"):
                    eligible = sorted(
                        (
                            m
                            for m in assets.values()
                            if m["recommended"] and m["status"] != "rejected"
                        ),
                        key=lambda m: -m["record"]["score"],
                    )[:12]
                    items = [self.snapshot(m) for m in eligible]
                else:
                    items = []
                return conn.execute(
                    "INSERT INTO cut_lists(name,items) VALUES (?,?)",
                    (name, json.dumps(items)),
                ).lastrowid
            if op in {"manual", "window"}:
                video = videos[int(data["video_id"])]
                rec = trim(
                    {}, data["start"], data["peak"], data["end"], video["duration_sec"]
                )
                title = str(data.get("title", "")).strip() or "手动片段"
                if op == "window":
                    conn.execute(
                        "INSERT OR IGNORE INTO coarse_runs VALUES (?)", (video["id"],)
                    )
                    conn.execute(
                        "UPDATE source_videos SET scan_complete=0 WHERE id=?",
                        (video["id"],),
                    )
                    conn.execute(
                        """INSERT INTO review_windows(video_id,start,end,hint,manual) VALUES (?,?,?,?,1)
                        ON CONFLICT(video_id,start,end) DO UPDATE SET manual=1,hint=excluded.hint,pending=1""",
                        (video["id"], rec["start_sec"], rec["end_sec"], title),
                    )
                    return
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
            elif op == "relink":
                old = assets[data["key"]]
                new = assets[data["target"]]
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
                for field in (
                    "start_sec",
                    "end_sec",
                    "peak_moment_sec",
                    "duration_sec",
                ):
                    r[field] = old["record"][field]
                new["trimmed"] = True
                new["status"] = old["status"]
                conn.execute("DELETE FROM review_edits WHERE key=?", (old["key"],))
                item = new
            elif op == "edit":
                item = assets[data["key"]]
                record = item["record"]
                item.setdefault(
                    "anchor",
                    [record["start_sec"], record["peak_moment_sec"], record["end_sec"]],
                )
                if "start" in data:
                    item["trimmed"] = True
                    item["record"] = trim(
                        record,
                        data["start"],
                        data["peak"],
                        data["end"],
                        videos[item["video_id"]]["duration_sec"],
                    )
                if "status" in data:
                    if data["status"] not in {"new", "star", "seen", "rejected"}:
                        raise ValueError("审核状态无效")
                    item["status"] = data["status"]
                if data.get("confirm"):
                    item.update(confirmed=True, uncertain=False)
            else:
                row = conn.execute(
                    "SELECT * FROM cut_lists WHERE id=?", (int(data["list_id"]),)
                ).fetchone()
                if not row or row["revision"] != int(data["revision"]):
                    raise ValueError("剪辑单已更改，请刷新")
                items = json.loads(row["items"])
                if op == "append":
                    items.append(self.snapshot(assets[data["key"]]))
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
                        items[i]["record"] = trim(
                            items[i]["record"],
                            data["start"],
                            data["peak"],
                            data["end"],
                            videos[items[i]["video_id"]]["duration_sec"],
                        )
                    else:
                        raise ValueError("未知操作")
                conn.execute(
                    "UPDATE cut_lists SET items=?,revision=revision+1 WHERE id=?",
                    (json.dumps(items), row["id"]),
                )
                return
            conn.execute(
                "INSERT OR REPLACE INTO review_edits VALUES (?,?)",
                (item["key"], json.dumps(item)),
            )
            return item["key"]

    @staticmethod
    def snapshot(item):
        return {k: item[k] for k in ("video_id", "key", "record")}

    def export_records(self, list_id):
        state = self.catalog()
        project = next((p for p in state["lists"] if p["id"] == list_id), None)
        if not project or not project["items"]:
            raise ValueError("剪辑单不存在或为空")
        videos = {v["id"]: v for v in state["videos"]}
        checked = set()
        records = []
        for item in project["items"]:
            v = videos.get(item["video_id"])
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
