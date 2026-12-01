"""Configuration management, inference presets, and mode selection for Apex Clipper."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


SCAN_PRESETS: dict[str, dict[str, Any]] = {
    "quality": {
        "label": "高精画质档（最强精准度）",
        "description": "Stage 1 Flash-Lite 1.5fps + Stage 2 Hydrogen 6fps medium思考（Standard）",
        "est_cost_per_20m": "$0.53 - $0.68 (~¥4-5)",
        "gemini": {
            "coarse_model": "gemini-3.5-flash-lite",
            "fine_model": "gemini-4-hydrogen",
            "coarse_thinking_level": "low",
            "fine_thinking_level": "medium",
            "service_tier": "standard",
        },
        "proxy": {"coarse_fps": 1.5, "fine_fps": 6.0},
    },
    "balanced": {
        "label": "均衡甜点档（推荐·性价比最高）",
        "description": "Stage 1 Flash-Lite 1.5fps + Stage 2 Hydrogen 3fps low思考（Flex 半价）",
        "est_cost_per_20m": "$0.11 - $0.18 (~¥0.8-1.3)",
        "gemini": {
            "coarse_model": "gemini-3.5-flash-lite",
            "fine_model": "gemini-4-hydrogen",
            "coarse_thinking_level": "low",
            "fine_thinking_level": "low",
            "service_tier": "flex",
        },
        "proxy": {"coarse_fps": 1.5, "fine_fps": 3.0},
    },
    "budget": {
        "label": "极致省钱档（大批量扫库）",
        "description": "全程 Flash-Lite + 3fps + low思考（Flex 半价）",
        "est_cost_per_20m": "$0.03 - $0.06 (~¥0.2-0.4)",
        "gemini": {
            "coarse_model": "gemini-3.5-flash-lite",
            "fine_model": "gemini-3.5-flash-lite",
            "coarse_thinking_level": "low",
            "fine_thinking_level": "low",
            "service_tier": "flex",
        },
        "proxy": {"coarse_fps": 1.5, "fine_fps": 3.0},
    },
}


class GeminiConfig(BaseModel):
    coarse_model: str = "gemini-3.5-flash-lite"
    fine_model: str = "gemini-4-hydrogen"
    coarse_thinking_level: str = "low"
    fine_thinking_level: str = "medium"
    coarse_processing: str = "static"  # "static" or "agentic"
    service_tier: str = "standard"  # "standard", "flex" (50% off), or "priority"
    max_output_tokens: int = 32768
    api_key_env: str = "GEMINI_API_KEY"
    delete_uploaded_files: bool = True
    max_retries: int = 3
    usd_to_cny: float = 7.25


class AntigravityConfig(BaseModel):
    """Default model tiers when running zero-API scans via Antigravity subagent workflows."""

    coarse_model_tier: str = "flash_lite"  # "flash_lite", "flash", "inherit", "pro"
    fine_model_tier: str = "flash"  # "flash_lite", "flash", "inherit", "pro"
    fine_fps: float = 6.0


class ProxyConfig(BaseModel):
    chunk_duration_sec: float = 480.0
    chunk_overlap_sec: float = 20.0
    coarse_height: int = 480
    coarse_fps: float = 1.5
    coarse_audio_bitrate: str = "48k"

    fine_height: int = 1080
    fine_fps: float = 6.0
    fine_crf: int = 26
    fine_audio_bitrate: str = "96k"
    fine_pad_before_sec: float = 5.0
    fine_pad_after_sec: float = 4.0
    merge_gap_sec: float = 10.0

    min_audio_rms_db: Optional[float] = None
    coarse_strategy: str = "cloud"  # "cloud" (baseline) or "hybrid" (local visual+HUD+audio union)


class LibraryConfig(BaseModel):
    db_path: str = "data/highlights.db"
    cache_dir: str = "data/cache"
    archive_dir: str = "output/library"
    dashboard_path: str = "output/index.html"
    min_score_to_keep: float = 5.5


class ExportConfig(BaseModel):
    ffmpeg_output_dir: str = "output/montages"
    video_encoder: str = "auto"
    default_fps: int = 60
    crf: int = 18
    bgm_volume: float = 0.45
    game_audio_volume: float = 1.0
    duck_bgm_on_peak: bool = True
    duck_bgm_factor: float = 0.45
    duck_window_sec: float = 0.45
    jianying_draft_root: str = ""


class AppConfig(BaseModel):
    mode: str = "api"  # "api" (standalone Gemini API) or "antigravity" (zero-API subagent workflow)
    gemini: GeminiConfig = Field(default_factory=GeminiConfig)
    antigravity: AntigravityConfig = Field(default_factory=AntigravityConfig)
    proxy: ProxyConfig = Field(default_factory=ProxyConfig)
    library: LibraryConfig = Field(default_factory=LibraryConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    base_dir: Path = Field(default_factory=lambda: Path.cwd(), exclude=True)

    def resolve_path(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p
        return (self.base_dir / p).resolve()

    def get_api_key(self) -> str:
        key = os.getenv(self.gemini.api_key_env, "").strip()
        if not key:
            raise RuntimeError(
                f"未检测到环境变量 {self.gemini.api_key_env}。"
                f"请在 .env 中配置 {self.gemini.api_key_env}=你的Key，或改用 Antigravity 零 API 模式。"
            )
        return key

    def resolve_jianying_draft_root(self) -> Path:
        if self.export.jianying_draft_root.strip():
            return Path(self.export.jianying_draft_root).expanduser().resolve()

        local_app_data = os.getenv("LOCALAPPDATA", "")
        candidates = []
        if local_app_data:
            candidates.extend(
                [
                    Path(local_app_data) / "JianyingPro" / "User Data" / "Projects" / "com.lveditor.draft",
                    Path(local_app_data) / "CapCut" / "User Data" / "Projects" / "com.lveditor.draft",
                ]
            )
        for cand in candidates:
            if cand.exists() and cand.is_dir():
                return cand
        fallback = self.resolve_path("output/jianying_drafts")
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def apply_preset(cfg: AppConfig, preset_name: str) -> AppConfig:
    """Apply a named API inference preset ('quality', 'balanced', 'budget') in-place."""
    key = preset_name.strip().lower()
    if key not in SCAN_PRESETS:
        valid = ", ".join(SCAN_PRESETS.keys())
        raise ValueError(f"未知预设 '{preset_name}'，可选值：{valid}")
    spec = SCAN_PRESETS[key]
    for field_name, val in spec["gemini"].items():
        setattr(cfg.gemini, field_name, val)
    for field_name, val in spec["proxy"].items():
        setattr(cfg.proxy, field_name, val)
    return cfg


def load_config(config_path: Optional[str | Path] = None) -> AppConfig:
    """Load config.yaml (if present) and .env file."""
    base_dir = Path.cwd()
    if config_path is not None:
        cfg_file = Path(config_path).expanduser().resolve()
        base_dir = cfg_file.parent
    else:
        cfg_file = base_dir / "config.yaml"

    load_dotenv(base_dir / ".env", override=False)
    load_dotenv(Path.cwd() / ".env", override=False)

    data: dict = {}
    if cfg_file.exists():
        with cfg_file.open("r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
            if isinstance(loaded, dict):
                data = loaded

    cfg = AppConfig.model_validate(data)
    cfg.base_dir = base_dir
    return cfg
