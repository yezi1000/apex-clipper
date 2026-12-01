"""End-to-end test of Two-Pass ApexMatchScanner with real FFmpeg proxies and mocked Gemini Interactions API."""

from __future__ import annotations

import sqlite3

from conftest import _FakeFilesAPI, _FakeInteractionsAPI, _generate_test_video
import pytest
from pathlib import Path
from types import SimpleNamespace

from apex_clipper.config import AppConfig
from apex_clipper.database import HighlightDatabase
from apex_clipper.ffmpeg_utils import cut_fine_proxy, probe_video
from apex_clipper.gemini_client import GeminiVideoAnalyzer
from apex_clipper.scanner import ApexMatchScanner, merge_candidate_intervals
from apex_clipper.schemas import parse_timestamp


def test_parse_timestamp() -> None:
    assert parse_timestamp("03:17") == 197.0
    assert parse_timestamp("00:03:17.5") == 197.5
    assert parse_timestamp("01:05.2") == 65.2
    assert parse_timestamp("12.4s") == 12.4
    assert parse_timestamp(42.5) == 42.5


def test_merge_and_split_candidate_intervals() -> None:
    merged = merge_candidate_intervals(
        [
            (10.0, 20.0, "击倒1", "medium"),
            (24.0, 32.0, "灭队", "high"),
            (120.0, 270.0, "超长连续团战", "high"),
        ],
        video_duration_sec=300.0,
        pad_before=5.0,
        pad_after=4.0,
        merge_gap=10.0,
        max_interval_sec=75.0,
    )
    # First two merge into [5, 36]; third (159s span) splits into 3 overlapped sub-windows <= 75s
    assert merged[0].start_sec == 5.0
    assert merged[0].end_sec == 36.0
    assert all((m.end_sec - m.start_sec) <= 75.1 for m in merged)
    assert len(merged) >= 3


@pytest.mark.slow
def test_two_pass_scanner_end_to_end(tmp_path: Path) -> None:
    vod = _generate_test_video(tmp_path / "apex_match.mp4", duration_sec=16.0)
    cfg = AppConfig(base_dir=tmp_path)
    cfg.proxy.chunk_duration_sec = 60.0
    cfg.proxy.fine_pad_before_sec = 2.0
    cfg.proxy.fine_pad_after_sec = 2.0

    fake_files = _FakeFilesAPI()
    fake_interactions = _FakeInteractionsAPI()
    fake_client = SimpleNamespace(files=fake_files, interactions=fake_interactions)

    db = HighlightDatabase(tmp_path / "highlights.db")
    analyzer = GeminiVideoAnalyzer(cfg, client=fake_client)
    scanner = ApexMatchScanner(cfg, db, analyzer=analyzer)

    summary = scanner.scan_video(vod)
    assert not summary.skipped
    assert summary.coarse_chunks == 1
    assert summary.candidate_intervals == 1
    assert summary.saved_highlights == 1
    assert summary.input_tokens == 150_000
    assert summary.output_tokens == 6_000
    # Stage1: 100K*0.30/1M + 2K*2.50/1M = 0.035; Stage2: 50K*1.50/1M + 4K*7.50/1M = 0.105 -> total 0.140
    assert abs(summary.cost_usd - 0.14) < 1e-5
    stats = db.get_stats()
    assert stats["usage"]["api_calls"] == 2
    assert abs(stats["usage"]["cost_usd"] - 0.14) < 1e-4

    # Verify Interactions API contract (models, fps processing, response_format, file cleanup)
    assert len(fake_interactions.calls) == 2
    assert fake_interactions.calls[0]["model"] == "gemini-3.5-flash-lite"
    assert fake_interactions.calls[1]["model"] == "gemini-4-hydrogen"
    assert fake_interactions.calls[1]["input"][0]["processing"] == {"type": "static", "fps": 6.0}
    assert fake_interactions.calls[1]["response_format"]["mime_type"] == "application/json"
    assert len(fake_files.uploaded) == 2
    assert len(fake_files.deleted) == 2

    # Second run without --force should skip cleanly
    summary2 = scanner.scan_video(vod, force=False)
    assert summary2.skipped

    rows = db.query_highlights()
    assert len(rows) == 1
    assert rows[0].legend == "地平线"
    assert rows[0].is_squad_wipe is True
    assert rows[0].score == 9.3
    assert rows[0].kills[1].time_sec == 9.8  # interval start 2.0 + 7.8


@pytest.mark.slow
def test_failed_rescan_retries_and_bills_invalid_responses(tmp_path, monkeypatch):
    vod = _generate_test_video(tmp_path / "match.mp4")
    cfg = AppConfig(base_dir=tmp_path)
    cfg.gemini.max_retries = 2
    db = HighlightDatabase(tmp_path / "scan.db")
    interactions = _FakeInteractionsAPI()
    client = SimpleNamespace(files=_FakeFilesAPI(), interactions=interactions)
    scanner = ApexMatchScanner(cfg, db, analyzer=GeminiVideoAnalyzer(cfg, client=client))
    scanner.scan_video(vod)
    previous_id = db.query_highlights()[0].id
    invalid = SimpleNamespace(output_text="invalid", usage=SimpleNamespace(total_input_tokens=42))
    monkeypatch.setattr(interactions, "create", lambda **kw: invalid)
    monkeypatch.setattr("apex_clipper.gemini_client.time.sleep", lambda seconds: None)
    with pytest.raises(RuntimeError):
        scanner.scan_video(vod, force=True)
    assert db.query_highlights()[0].id == previous_id
    with sqlite3.connect(db.db_path) as conn:
        assert conn.execute("SELECT input_tokens FROM scan_usage WHERE response_status='invalid_response'").fetchall() == [(42,), (42,)]
    client.interactions = _FakeInteractionsAPI()
    assert scanner.scan_video(vod).saved_highlights == 1
    assert scanner.scan_video(vod).skipped


@pytest.mark.slow
def test_fine_proxy_cache_uses_requested_fps(tmp_path):
    source = _generate_test_video(tmp_path / "match.mp4", duration_sec=3)
    options = dict(video_path=source, meta=probe_video(source), start_sec=0, end_sec=3,
                   output_path=tmp_path / "fine.mp4", cache=True)
    low = cut_fine_proxy(**options, target_fps=3)
    high = cut_fine_proxy(**options, target_fps=6)
    assert (probe_video(low).fps, probe_video(high).fps) == (3, 6)
    assert cut_fine_proxy(**options, target_fps=3) == low


@pytest.mark.slow
def test_first_scan_failure_then_completed_empty_scan(tmp_path):
    vod = _generate_test_video(tmp_path / "match.mp4", duration_sec=2)
    cfg = AppConfig(base_dir=tmp_path)
    cfg.gemini.max_retries = 1
    db = HighlightDatabase(tmp_path / "scan.db")
    responses = iter(["", '{"is_gameplay":false,"candidates":[]}'])
    def create(**kwargs):
        return SimpleNamespace(output_text=next(responses), usage=SimpleNamespace(total_input_tokens=10))

    client = SimpleNamespace(files=_FakeFilesAPI(), interactions=SimpleNamespace(create=create))
    scanner = ApexMatchScanner(cfg, db, analyzer=GeminiVideoAnalyzer(cfg, client=client))
    with pytest.raises(RuntimeError):
        scanner.scan_video(vod)
    retried = scanner.scan_video(vod)
    assert not retried.skipped and retried.saved_highlights == 0
    assert scanner.scan_video(vod).skipped
    assert db.get_stats()["usage"]["invalid_responses"] == 1
