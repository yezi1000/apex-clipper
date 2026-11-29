"""Tests for SQLite highlight database and HTML dashboard generation."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from apex_clipper.dashboard import generate_dashboard
from apex_clipper.database import HighlightDatabase
from apex_clipper.schemas import HighlightRecord, KillEvent


def _make_record(
    *,
    source_video: str = "D:/vods/match1.mp4",
    start: float = 10.0,
    end: float = 20.0,
    peak: float = 17.5,
    score: float = 9.1,
    category: str = "灭队_残局",
    knocks: int = 3,
    wipe: bool = True,
    weapons: list[str] | None = None,
    legend: str = "恶灵",
    caption: str = "丝血换甲 1v3 灭队",
) -> HighlightRecord:
    return HighlightRecord(
        source_video=source_video,
        video_name=Path(source_video).name,
        start_sec=start,
        end_sec=end,
        peak_moment_sec=peak,
        duration_sec=end - start,
        score=score,
        category=category,
        knock_count=knocks,
        headshot_count=2,
        is_squad_wipe=wipe,
        is_clutch=wipe,
        is_shield_swap=True,
        has_movement_tech=True,
        legend=legend,
        weapons=weapons or ["R-99", "和平捍卫者"],
        tags=["1v3", "一梭子", "换甲"],
        hook_caption=caption,
        reason="残血丝滑换甲完成三杀灭队",
        kills=[KillEvent(time_sec=peak, event_type="squad_wipe", is_headshot=True, weapon="R-99")],
    )


def test_database_crud_dedupe_and_filters(tmp_path: Path) -> None:
    db = HighlightDatabase(tmp_path / "highlights.db")
    vid = db.upsert_video(
        file_path=tmp_path / "match1.mp4",
        file_hash="abc1234567890def",
        duration_sec=1200.0,
        width=1920,
        height=1080,
        fps=60.0,
    )

    r1 = _make_record(start=100.0, end=112.0, peak=109.5, score=8.4, knocks=2, wipe=False, category="一梭子锁死")
    # Overlapping stronger version should replace r1
    r1_better = _make_record(start=101.0, end=113.0, peak=110.2, score=9.4, knocks=3, wipe=True, category="灭队_残局")
    r2 = _make_record(
        start=450.0,
        end=459.0,
        peak=456.0,
        score=7.6,
        knocks=1,
        wipe=False,
        category="狙击_高爆",
        weapons=["克雷贝尔"],
        legend="探路者",
        caption="克雷贝尔远距离瞬狙",
    )

    saved = db.add_highlights(vid, [r1, r1_better, r2])
    assert len(saved) == 3  # r1 inserted, then replaced by r1_better, plus r2

    all_rows = db.query_highlights(sort_by="score")
    assert len(all_rows) == 2
    assert all_rows[0].score == 9.4
    assert all_rows[0].tier == "S"
    assert all_rows[1].weapons == ["克雷贝尔"]

    # Filter tests
    assert len(db.query_highlights(squad_wipe_only=True)) == 1
    assert len(db.query_highlights(weapon="克雷贝尔")) == 1
    assert len(db.query_highlights(min_score=9.0)) == 1
    assert len(db.query_highlights(min_knocks=3)) == 1

    # Explicit ID order preserved
    explicit = db.query_highlights(ids=[all_rows[1].id, all_rows[0].id])
    assert [r.id for r in explicit] == [all_rows[1].id, all_rows[0].id]

    stats = db.get_stats()
    assert stats["video_count"] == 1
    assert stats["highlight_count"] == 2
    assert stats["squad_wipes"] == 1
    assert stats["s_tier_count"] == 1

    dash = generate_dashboard(db, tmp_path / "index.html")
    assert dash.exists()
    html = dash.read_text(encoding="utf-8")
    assert "克雷贝尔远距离瞬狙" in html
    assert "APEX" in html


def test_reused_source_path_and_restored_recording(tmp_path):
    db = HighlightDatabase(tmp_path / "db")
    path = tmp_path / "latest.mp4"
    params = dict(file_path=path, duration_sec=30, width=640, height=360, fps=30)
    old_id = db.upsert_video(file_hash="old", **params)
    rec, = db.add_highlights(old_id, [_make_record(source_video=str(path))])
    new_id = db.upsert_video(file_hash="new", **params)
    assert new_id != old_id
    assert db.query_highlights() == []
    db.add_highlights(new_id, [])
    assert db.get_scanned_video("new") is not None
    restored = tmp_path / "original.mp4"
    params["file_path"] = restored
    assert db.upsert_video(file_hash="old", **params) == old_id
    row, = db.query_highlights()
    assert (row.id, row.source_video) == (rec.id, str(restored))


def test_migrate_existing_library(tmp_path):
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as conn:
        conn.execute("""CREATE TABLE source_videos (
            id INTEGER PRIMARY KEY AUTOINCREMENT, file_path TEXT NOT NULL UNIQUE,
            file_name TEXT NOT NULL, file_hash TEXT NOT NULL, duration_sec REAL NOT NULL,
            width INTEGER NOT NULL, height INTEGER NOT NULL, fps REAL NOT NULL,
            scanned_at TEXT NOT NULL, highlight_count INTEGER NOT NULL DEFAULT 0)""")
        conn.executemany("INSERT INTO source_videos VALUES (?, ?, 'video', ?, 10, 640, 360, 30, '', ?)",
                         [(1, "a.mp4", "a", 1), (2, "b.mp4", "b", 0)])
    db = HighlightDatabase(path)
    assert db.get_scanned_video("a")["id"] == 1
    assert db.get_scanned_video("b") is None
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
