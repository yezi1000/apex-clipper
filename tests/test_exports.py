"""Real end-to-end tests for FFmpeg archive, FFmpeg montage MP4, and pyJianYingDraft export."""

from __future__ import annotations

import json
import subprocess

import pytest
from pathlib import Path

from apex_clipper.beat_sync import analyze_bgm, plan_timeline
from apex_clipper.config import AppConfig
from apex_clipper.database import HighlightDatabase
from apex_clipper.export_ffmpeg import archive_highlights, export_montage_mp4
from apex_clipper.export_jianying import export_jianying_draft
from apex_clipper.ffmpeg_utils import probe_video
from apex_clipper.schemas import HighlightRecord
from conftest import create_synthetic_bgm_wav


def _make_hd_test_video(path: Path, duration_sec: float = 14.0) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=1280x720:rate=30:duration={duration_sec}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=520:sample_rate=48000:duration={duration_sec}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(path),
    ]
    subprocess.run(cmd, check=True)
    return path


@pytest.mark.slow
def test_archive_ffmpeg_montage_and_jianying_draft(tmp_path: Path) -> None:
    vod = _make_hd_test_video(tmp_path / "apex_hd.mp4", duration_sec=14.0)
    bgm = create_synthetic_bgm_wav(tmp_path / "bgm.wav", bpm=124.0, duration_sec=12.0)

    cfg = AppConfig(base_dir=tmp_path)
    cfg.export.video_encoder = "libx264"
    cfg.export.default_fps = 30

    db = HighlightDatabase(tmp_path / "highlights.db")
    vid = db.upsert_video(
        file_path=vod,
        file_hash="hdtest1234567890",
        duration_sec=14.0,
        width=1280,
        height=720,
        fps=30.0,
    )
    recs = db.add_highlights(
        vid,
        [
            HighlightRecord(
                source_video=str(vod),
                video_name=vod.name,
                start_sec=1.0,
                end_sec=5.5,
                peak_moment_sec=3.8,
                duration_sec=4.5,
                score=9.4,
                category="灭队_残局",
                knock_count=3,
                is_squad_wipe=True,
                legend="恶灵",
                weapons=["R-99"],
                hook_caption="丝血1v3灭队",
            ),
            HighlightRecord(
                source_video=str(vod),
                video_name=vod.name,
                start_sec=7.0,
                end_sec=12.0,
                peak_moment_sec=10.2,
                duration_sec=5.0,
                score=8.6,
                category="狙击_高爆",
                knock_count=1,
                legend="探路者",
                weapons=["克雷贝尔"],
                hook_caption="克雷贝尔瞬狙秒头",
            ),
        ],
    )

    # 1. Categorized lossless archive export
    archived = archive_highlights(db, recs, cfg, lossless=True)
    assert len(archived) == 2
    assert all(p.exists() and p.stat().st_size > 1000 for p in archived)
    assert "01_灭队与极限残局" in str(archived[0])

    # 2. Beat-synced timeline plan
    beat_grid = analyze_bgm(bgm)
    planned, bgm_start = plan_timeline(recs, beat_grid=beat_grid, align_drop=True)
    assert len(planned) == 2

    # 3. FFmpeg montage MP4 (16:9 with BGM + flash + captions)
    mp4_16x9 = export_montage_mp4(
        planned,
        tmp_path / "out_16x9.mp4",
        cfg,
        bgm_path=bgm,
        bgm_start_sec=bgm_start,
        aspect="16:9",
        fps=30,
        add_captions=True,
        flash_on_peak=True,
    )
    meta_16x9 = probe_video(mp4_16x9)
    assert meta_16x9.width == 1920
    assert meta_16x9.height == 1080
    assert meta_16x9.has_audio is True
    assert meta_16x9.duration_sec >= 6.0

    # 4. FFmpeg montage MP4 (9:16 vertical Shorts/Douyin)
    mp4_9x16 = export_montage_mp4(
        planned,
        tmp_path / "out_9x16.mp4",
        cfg,
        bgm_path=bgm,
        bgm_start_sec=bgm_start,
        aspect="9:16",
        fps=30,
        add_captions=True,
    )
    meta_9x16 = probe_video(mp4_9x16)
    assert meta_9x16.width == 1080
    assert meta_9x16.height == 1920

    # 5. Native JianYing draft via pyJianYingDraft
    jy_root = tmp_path / "jianying_drafts"
    draft_dir = export_jianying_draft(
        planned,
        cfg,
        draft_name="Apex_Test_Draft",
        draft_root=jy_root,
        bgm_path=bgm,
        bgm_start_sec=bgm_start,
        aspect="16:9",
        fps=30,
        add_captions=True,
    )
    content_file = draft_dir / "draft_content.json"
    meta_file = draft_dir / "draft_meta_info.json"
    assert content_file.exists()
    assert meta_file.exists()

    draft_json = json.loads(content_file.read_text(encoding="utf-8"))
    track_types = [t["type"] for t in draft_json["tracks"]]
    assert "video" in track_types
    assert "text" in track_types
    assert "audio" in track_types
    video_tracks = [t for t in draft_json["tracks"] if t["type"] == "video"]
    assert len(video_tracks[0]["segments"]) == 2
    audio_tracks = [t for t in draft_json["tracks"] if t["type"] == "audio"]
    assert len(audio_tracks[0]["segments"]) >= 1
    # Verify volume ducking keyframes were written onto BGM track
    assert len(audio_tracks[0]["segments"][0]["common_keyframes"]) >= 1

    # Manual edits survive both a name collision and a failed explicit replacement.
    content_file.write_text("manually edited", encoding="utf-8")
    options = dict(draft_name=draft_dir.name, draft_root=jy_root)
    with pytest.raises(FileExistsError):
        export_jianying_draft(planned, cfg, **options)
    with pytest.raises(Exception):
        export_jianying_draft(planned, cfg, bgm_path=tmp_path / "missing.wav", allow_replace=True, **options)
    assert content_file.read_text(encoding="utf-8") == "manually edited"
    export_jianying_draft(planned, cfg, allow_replace=True, **options)
    assert json.loads(content_file.read_text(encoding="utf-8"))["tracks"]
