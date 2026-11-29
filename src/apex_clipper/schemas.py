"""Pydantic schemas for Gemini structured outputs and highlight records."""

from __future__ import annotations

import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


def inlined_json_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """
    Generate a self-contained JSON Schema with all `$defs`/`$ref` inlined.
    Required by tool-schema validators (such as Antigravity `run_workflow`) that do not resolve `$ref`.
    """
    raw = model_cls.model_json_schema()
    defs = raw.pop("$defs", {}) or {}

    def _resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                ref = str(node["$ref"])
                name = ref.rsplit("/", 1)[-1]
                target = defs.get(name, {})
                merged = dict(target)
                for k, v in node.items():
                    if k != "$ref":
                        merged[k] = v
                return _resolve(merged)
            return {k: _resolve(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [_resolve(item) for item in node]
        return node

    return _resolve(raw)


def parse_timestamp(value: str | int | float) -> float:
    """
    Parse flexible timestamp strings into seconds.
    Supports 'HH:MM:SS.mmm', 'MM:SS.s', 'MM:SS', 'SS.s', or numeric values.
    """
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    s = str(value).strip()
    if not s:
        return 0.0
    # Strip trailing unit like 's'
    s_clean = re.sub(r"\s*s$", "", s, flags=re.IGNORECASE).strip()
    if ":" in s_clean:
        parts = s_clean.split(":")
        try:
            nums = [float(p.strip()) for p in parts]
        except ValueError:
            return 0.0
        if len(nums) == 2:
            return max(0.0, nums[0] * 60.0 + nums[1])
        if len(nums) == 3:
            return max(0.0, nums[0] * 3600.0 + nums[1] * 60.0 + nums[2])
    try:
        return max(0.0, float(s_clean))
    except ValueError:
        m = re.search(r"(\d+):(\d{2}(?:\.\d+)?)", s)
        if m:
            return max(0.0, float(m.group(1)) * 60.0 + float(m.group(2)))
        return 0.0


# ---------- Stage 1: Coarse Scan Schemas ----------


class CoarseCandidate(BaseModel):
    start_time: str = Field(
        description="Start timestamp read from the top-center yellow timecode overlay, formatted as 'MM:SS' or 'HH:MM:SS' (e.g. '03:12')."
    )
    end_time: str = Field(
        description="End timestamp read from the top-center yellow timecode overlay, formatted as 'MM:SS' or 'HH:MM:SS' (e.g. '03:38'). Keep each interval focused (typically 10-55 seconds)."
    )
    estimated_knocks: int = Field(
        default=0,
        ge=0,
        description="Estimated number of enemy knocks/eliminations by the player in this interval.",
    )
    priority: Literal["high", "medium", "low"] = Field(
        default="medium",
        description="high for multi-knocks/squad wipe/Kraber/clutch/champion win/insane movement; medium for clean 1-2 kills or funny fails; low for brief poke.",
    )
    brief: str = Field(
        description="Concise Chinese summary (<= 25 chars), e.g. 'R-99一梭子连倒两人换甲灭队'."
    )


class CoarseScanResult(BaseModel):
    is_gameplay: bool = Field(
        description="True if this chunk contains actual Apex Legends gameplay; False if only lobby, loading screen, menu, or desktop."
    )
    candidates: list[CoarseCandidate] = Field(
        default_factory=list,
        description="List of candidate combat/highlight intervals sorted chronologically. Empty if no notable combat occurred.",
    )


# ---------- Stage 2: Fine Analysis Schemas ----------


HighlightCategory = Literal[
    "灭队_残局",
    "一梭子锁死",
    "狙击_高爆",
    "身法拉枪",
    "连倒多杀",
    "吃鸡决赛圈",
    "搞笑下饭",
    "常规击杀",
]


class FineKillEvent(BaseModel):
    time: str = Field(
        description="Exact timestamp read from the top-center yellow timecode overlay, formatted as 'MM:SS.s' (e.g. '00:07.8')."
    )
    event_type: Literal["knock", "elimination", "squad_wipe", "crack_only", "funny_fail"] = Field(
        description="Type of key moment."
    )
    is_headshot: bool = Field(default=False, description="True if clear headshot damage/sound occurred.")
    is_one_clip: bool = Field(default=False, description="True if enemy was downed in a single magazine beam.")
    weapon: str = Field(default="未知", description="Weapon used for this kill/knock, e.g. 'R-99', '和平捍卫者', '克雷贝尔', '辅助手枪'.")
    note: str = Field(default="", description="Short Chinese note of the shot/action.")


class FineHighlight(BaseModel):
    is_valid_highlight: bool = Field(
        description="True if worth saving to highlight library (clean kill, multi-knock, clutch, slick movement, sniper shot, champion win, or funny fail). False if dull poke/failed push without comedic value."
    )
    clip_start: str = Field(
        description="Optimal trim start read from the top-center yellow timecode overlay, formatted as 'MM:SS.s' (e.g. '00:02.5'), keeping 2-3.5s tactical lead-in."
    )
    clip_end: str = Field(
        description="Optimal trim end read from the top-center yellow timecode overlay, formatted as 'MM:SS.s' (e.g. '00:14.2'), keeping 1.5-2.5s breathing room after final knock/wipe."
    )
    peak_moment: str = Field(
        description="Exact timestamp read from the top-center yellow timecode overlay, formatted as 'MM:SS.s' (e.g. '00:11.6'), of the single most impactful moment (final knock / Kraber headshot / squad wipe / champion win) for BGM beat-sync."
    )
    score: float = Field(
        ge=1.0,
        le=10.0,
        description="Overall highlight quality score from 1.0 to 10.0 (9+: S-tier squad wipe/1v3/Kraber/insane movement; 8-8.9: strong multi-knock/one-clip/shield swap/champion clutch; 6.5-7.9: clean kill/funny; <5.5: mediocre).",
    )
    category: HighlightCategory = Field(
        description="Primary Apex highlight category."
    )
    knock_count: int = Field(default=0, ge=0, description="Total enemies knocked/eliminated by the player in this highlight.")
    headshot_count: int = Field(default=0, ge=0, description="Number of notable headshot finishes/bursts.")
    is_squad_wipe: bool = Field(default=False, description="True if player finished a squad wipe (灭队).")
    is_clutch: bool = Field(default=False, description="True if 1v2/1v3 or low-HP clutch reversal (丝血反杀/残局).")
    is_shield_swap: bool = Field(default=False, description="True if player performed a mid-fight armor swap (战斗换甲).")
    has_movement_tech: bool = Field(
        default=False,
        description="True if notable Apex movement tech occurred (Superglide/Wallbounce/Tap-strafe/Grapple/Jump Pad/Horizon Q play).",
    )
    legend: str = Field(default="未知", description="Player's Apex Legend in Chinese or English, e.g. '恶灵', '动力小子', '地平线', '探路者', '未知'.")
    weapons: list[str] = Field(default_factory=list, description="Main weapons used by the player in this clip.")
    tags: list[str] = Field(default_factory=list, description="3-6 concise Chinese tags, e.g. ['一梭子', '1v3', '换甲反杀', 'R-99'].")
    hook_caption: str = Field(
        description="Punchy short Chinese caption (6-16 chars) suitable as montage title/subtitle, e.g. '丝血换甲 1v3 霸气灭队'."
    )
    reason: str = Field(
        description="1-2 concise Chinese sentences explaining why this moment stands out."
    )
    kills: list[FineKillEvent] = Field(default_factory=list, description="Ordered list of key kill/knock/fail timestamps within this clip.")


class ObservedKill(FineKillEvent):
    event_type: Literal["knock", "elimination"]
    attribution: Literal["player", "uncertain"] = "uncertain"


class FineScanResult(BaseModel):
    events: Optional[list[ObservedKill]] = Field(default=None, description=(
        "All player or uncertain knocks/standalone eliminations, even without a highlight. "
        "Include each downed opponent once. Exclude confirmed teammates' kills and subsequent thirsts."
    ))
    highlights: list[FineHighlight] = Field(
        default_factory=list,
        description="Usually 0 or 1 highlight per candidate fight, or 2-3 if multiple distinct highlights occurred in the window.",
    )


# ---------- Stored Library Record ----------


class KillEvent(BaseModel):
    time_sec: float
    event_type: Literal["knock", "elimination", "squad_wipe", "crack_only", "funny_fail"]
    is_headshot: bool = False
    is_one_clip: bool = False
    weapon: str = "未知"
    note: str = ""


class HighlightRecord(BaseModel):
    id: Optional[int] = None
    video_id: Optional[int] = None
    source_video: str
    video_name: str
    start_sec: float
    end_sec: float
    peak_moment_sec: float
    duration_sec: float
    score: float
    category: str
    knock_count: int = 0
    headshot_count: int = 0
    is_squad_wipe: bool = False
    is_clutch: bool = False
    is_shield_swap: bool = False
    has_movement_tech: bool = False
    legend: str = "未知"
    weapons: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    hook_caption: str = ""
    reason: str = ""
    kills: list[KillEvent] = Field(default_factory=list)
    archive_path: str = ""
    created_at: str = ""

    @property
    def tier(self) -> str:
        if self.score >= 9.0:
            return "S"
        if self.score >= 8.0:
            return "A"
        if self.score >= 6.8:
            return "B"
        return "C"


# ---------- Category Directory Mapping ----------

CATEGORY_FOLDER_MAP: dict[str, str] = {
    "灭队_残局": "01_灭队与极限残局",
    "一梭子锁死": "02_一梭子锁死",
    "狙击_高爆": "03_狙击与高爆发",
    "身法拉枪": "04_身法拉枪",
    "连倒多杀": "05_连倒多杀",
    "吃鸡决赛圈": "06_吃鸡决赛圈",
    "搞笑下饭": "07_搞笑下饭",
    "常规击杀": "08_常规击杀",
}
