"""Persistent analysis windows and shared conversion to source-video time."""

from __future__ import annotations

from pathlib import Path

from .schemas import FineScanResult, HighlightRecord, KillEvent, parse_timestamp

REVIEW_SCHEMA = """
CREATE TABLE IF NOT EXISTS coarse_runs(video_id INTEGER PRIMARY KEY REFERENCES source_videos(id));
CREATE TABLE IF NOT EXISTS review_windows(
 id INTEGER PRIMARY KEY AUTOINCREMENT, video_id INTEGER NOT NULL REFERENCES source_videos(id),
 start REAL NOT NULL, end REAL NOT NULL, hint TEXT NOT NULL, manual INTEGER NOT NULL DEFAULT 0,
 result TEXT, pending INTEGER NOT NULL DEFAULT 1, UNIQUE(video_id,start,end)
);
CREATE TABLE IF NOT EXISTS review_edits(key TEXT PRIMARY KEY, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cut_lists(
 id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, items TEXT NOT NULL DEFAULT '[]',
 revision INTEGER NOT NULL DEFAULT 0
);
"""


def store_windows(db, video_id, intervals, *, reset=False):
    with db._connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT OR IGNORE INTO coarse_runs VALUES (?)", (video_id,))
        bounds = set()
        for iv in intervals:
            start, end = round(iv.start_sec, 3), round(iv.end_sec, 3)
            bounds.add((start, end))
            conn.execute(
                """INSERT INTO review_windows(video_id,start,end,hint) VALUES (?,?,?,?)
                ON CONFLICT(video_id,start,end) DO UPDATE SET hint=excluded.hint,
                pending=CASE WHEN ? THEN 1 ELSE pending END""",
                (video_id, start, end, iv.hint, reset),
            )
        for row in conn.execute(
            "SELECT id,start,end FROM review_windows WHERE video_id=? AND manual=0",
            (video_id,),
        ).fetchall():
            if (row["start"], row["end"]) not in bounds:
                conn.execute("DELETE FROM review_windows WHERE id=?", (row["id"],))
        conn.execute(
            """UPDATE source_videos SET scan_complete=0 WHERE id=? AND EXISTS
            (SELECT 1 FROM review_windows WHERE video_id=? AND pending=1)""",
            (video_id, video_id),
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


def save_analysis(db, video_id, start, end, result, hint="", *, window_id=None):
    with db._connect() as conn:
        if window_id is not None:
            changed = conn.execute(
                """UPDATE review_windows SET result=?,pending=0
                WHERE id=? AND video_id=? AND start=? AND end=?""",
                (
                    result.model_dump_json(),
                    window_id,
                    video_id,
                    round(start, 3),
                    round(end, 3),
                ),
            )
            if changed.rowcount != 1:
                raise ValueError("精析期间区间发生变化，请重新选择区间")
            return
        conn.execute("INSERT OR IGNORE INTO coarse_runs VALUES (?)", (video_id,))
        conn.execute(
            """INSERT INTO review_windows(video_id,start,end,hint,result,pending) VALUES (?,?,?,?,?,0)
            ON CONFLICT(video_id,start,end) DO UPDATE SET result=excluded.result,pending=0""",
            (video_id, round(start, 3), round(end, 3), hint, result.model_dump_json()),
        )


def scene_records(path: Path, start: float, end: float, result: FineScanResult):
    def absolute(timestamp):
        return round(min(end, start + parse_timestamp(timestamp)), 3)

    for scene in result.highlights:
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
