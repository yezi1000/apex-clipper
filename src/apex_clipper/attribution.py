"""Deterministic HUD attribution evaluation separated from raw LLM outputs."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from .schemas import (
    FineHighlight,
    FineScanResult,
    HudCheck,
    ObservedKill,
    parse_timestamp,
)

HUD_RULE_VERSION = "hud_rule_v2"
HUD_GUARDRAIL_NOTE = "（HUD核验：玩家无个人伤害与击杀增长，已自动拦截队友操作误判）"
HUD_CONFLICT_NOTE = "（HUD核验：画面反馈与右上角HUD计数存在冲突，相关事件已转入人工待确认）"


class EventAttribution(BaseModel):
    """Event discovery time separated from attribution judgment and HUD evidence."""

    event_time_sec: float
    rel_time_sec: float
    event_type: Literal["knock", "elimination"]
    weapon: str = "未知"
    is_headshot: bool = False
    is_one_clip: bool = False
    note: str = ""
    raw_attribution: Literal["player", "uncertain"]
    attribution: Literal["player", "uncertain"]
    conflict: bool = False
    rule_action: Literal["kept", "downgraded_to_uncertain"] = "kept"
    rule_reason: str = ""
    before_frame_sec: float
    after_frame_sec: float
    hud_evidence: dict[str, Any] = Field(default_factory=dict)


class HighlightRuleDecision(BaseModel):
    """Trace of how deterministic HUD rules affected a candidate highlight."""

    index: int
    action: Literal["kept", "blocked_zero_damage", "flagged_conflict"] = "kept"
    reason: str = ""
    raw_is_valid: bool
    resolved_is_valid: bool
    raw_score: float
    resolved_score: float


class AttributionEvaluation(BaseModel):
    """Complete deterministic rule output derived from a raw FineScanResult."""

    rule_version: str = HUD_RULE_VERSION
    has_conflict: bool = False
    hud_summary: str = ""
    events: list[EventAttribution] = Field(default_factory=list)
    highlight_decisions: list[HighlightRuleDecision] = Field(default_factory=list)
    resolved_result: FineScanResult


def _hud_evidence_dict(hc: Optional[HudCheck]) -> dict[str, Any]:
    if hc is None:
        return {}
    return hc.model_dump()


def _format_hud_counters(hc: HudCheck) -> str:
    parts: list[str] = []
    if hc.kills_before >= 0 or hc.kills_after >= 0:
        parts.append(f"击杀 {hc.kills_before}→{hc.kills_after}")
    if hc.damage_before >= 0 or hc.damage_after >= 0:
        parts.append(f"伤害 {hc.damage_before}→{hc.damage_after}")
    parts.append(f"命中反馈={hc.player_dealt_damage}")
    return "，".join(parts)


def _frame_bounds(
    event_time_sec: float,
    window_start: float,
    window_end: Optional[float],
) -> tuple[float, float]:
    before = max(window_start, event_time_sec - 3.5)
    after = event_time_sec + 2.0
    if window_end is not None:
        after = min(window_end, after)
        before = min(before, window_end)
    return round(before, 3), round(max(before, after), 3)


def evaluate_fine_result(
    raw_result: FineScanResult,
    *,
    window_start: float = 0.0,
    window_end: Optional[float] = None,
) -> AttributionEvaluation:
    """
    Evaluate HUD attribution rules on a raw FineScanResult without mutating the input.

    Key guarantees:
    - Raw model outputs remain untouched for bad-case replay and rule audits.
    - When visual feedback / model event claims conflict with HUD counters, events are
      preserved (never silently deleted) and downgraded to `attribution="uncertain"`
      with before/after frame pointers and rule reasons for human review.
    - Hallucinated highlights with confirmed zero player hit are still blocked from
      automatic recommendation (except `搞笑下饭`).
    """
    resolved = raw_result.model_copy(deep=True)
    hc = resolved.hud_check

    kills_increased = False
    damage_increased = False
    kills_flat = False
    damage_flat = False
    confirmed_no_player_hit = False
    visual_vs_hud_conflict = False
    hud_says_hit_visual_no = False
    hud_summary = ""

    if hc is not None:
        kills_increased = hc.kills_before >= 0 and hc.kills_after > hc.kills_before
        damage_increased = hc.damage_before >= 0 and hc.damage_after > hc.damage_before
        kills_flat = hc.kills_before >= 0 and hc.kills_after >= 0 and hc.kills_after <= hc.kills_before
        damage_flat = hc.damage_before >= 0 and hc.damage_after >= 0 and hc.damage_after <= hc.damage_before

        confirmed_no_player_hit = (
            (hc.player_dealt_damage == "no" and not damage_increased and not kills_increased)
            or (damage_flat and kills_flat and hc.player_dealt_damage != "yes")
        )
        visual_vs_hud_conflict = hc.player_dealt_damage == "yes" and damage_flat and kills_flat
        hud_says_hit_visual_no = hc.player_dealt_damage == "no" and (damage_increased or kills_increased)
        hud_summary = _format_hud_counters(hc)

    highlight_decisions: list[HighlightRuleDecision] = []
    has_conflict = visual_vs_hud_conflict or hud_says_hit_visual_no

    for idx, h in enumerate(resolved.highlights):
        raw_valid = h.is_valid_highlight
        raw_score = h.score
        action: Literal["kept", "blocked_zero_damage", "flagged_conflict"] = "kept"
        reason = ""

        if confirmed_no_player_hit:
            if h.knock_count > 0 or h.is_squad_wipe or any(k.event_type != "funny_fail" for k in h.kills):
                has_conflict = True
            h.knock_count = 0
            h.headshot_count = 0
            h.is_squad_wipe = False
            h.is_clutch = False
            h.kills = [k for k in h.kills if k.event_type == "funny_fail"]
            if h.category != "搞笑下饭":
                h.is_valid_highlight = False
                h.score = min(h.score, 4.5)
                if HUD_GUARDRAIL_NOTE not in h.reason:
                    h.reason = f"{h.reason.rstrip()} {HUD_GUARDRAIL_NOTE}".strip()
                action = "blocked_zero_damage"
                reason = f"HUD 核验确认玩家无个人伤害与击杀增长（{hud_summary}），已拦截高光推荐"
        elif visual_vs_hud_conflict:
            if HUD_CONFLICT_NOTE not in h.reason:
                h.reason = f"{h.reason.rstrip()} {HUD_CONFLICT_NOTE}".strip()
            action = "flagged_conflict"
            reason = f"画面命中反馈与 HUD 计数冲突（{hud_summary}），已标记待人工复核"

        highlight_decisions.append(
            HighlightRuleDecision(
                index=idx,
                action=action,
                reason=reason,
                raw_is_valid=raw_valid,
                resolved_is_valid=h.is_valid_highlight,
                raw_score=raw_score,
                resolved_score=h.score,
            )
        )

    evidence = _hud_evidence_dict(hc)
    evaluated_events: list[EventAttribution] = []
    resolved_events: Optional[list[ObservedKill]] = None

    if resolved.events is not None:
        resolved_events = []
        for ev in resolved.events:
            rel_t = parse_timestamp(ev.time)
            abs_t = round(window_start + rel_t, 3)
            if window_end is not None and abs_t > window_end:
                continue
            before_sec, after_sec = _frame_bounds(abs_t, window_start, window_end)
            raw_attr = ev.attribution
            eff_attr: Literal["player", "uncertain"] = raw_attr
            ev_conflict = False
            ev_action: Literal["kept", "downgraded_to_uncertain"] = "kept"
            ev_reason = ""

            if confirmed_no_player_hit:
                ev_conflict = True
                has_conflict = True
                eff_attr = "uncertain"
                if raw_attr == "player":
                    ev_action = "downgraded_to_uncertain"
                    ev_reason = (
                        f"画面识别为玩家{ev.event_type}，但 HUD 核验显示无个人伤害与击杀增长"
                        f"（{hud_summary}），已保留事件并转入人工待确认"
                    )
                else:
                    ev_reason = (
                        f"事件归属本就不确定，且 HUD 核验显示无个人伤害与击杀增长"
                        f"（{hud_summary}），保留供人工复核"
                    )
            elif visual_vs_hud_conflict:
                ev_conflict = True
                has_conflict = True
                eff_attr = "uncertain"
                if raw_attr == "player":
                    ev_action = "downgraded_to_uncertain"
                ev_reason = (
                    f"画面反馈显示命中，但右上角 HUD 伤害与击杀计数均未增长"
                    f"（{hud_summary}），存在冲突，已保留事件并转入人工待确认"
                )
            elif hud_says_hit_visual_no:
                ev_conflict = True
                has_conflict = True
                eff_attr = "uncertain"
                if raw_attr == "player":
                    ev_action = "downgraded_to_uncertain"
                ev_reason = (
                    f"HUD 计数出现增长但画面命中反馈为否（{hud_summary}），"
                    f"存在冲突，已保留事件并转入人工待确认"
                )
            elif raw_attr == "uncertain":
                ev_reason = ev.note or "模型判定归属不确定，进入人工待确认"

            updated_ev = ev.model_copy(update={"attribution": eff_attr})
            resolved_events.append(updated_ev)
            evaluated_events.append(
                EventAttribution(
                    event_time_sec=abs_t,
                    rel_time_sec=round(rel_t, 3),
                    event_type=ev.event_type,
                    weapon=ev.weapon,
                    is_headshot=ev.is_headshot,
                    is_one_clip=ev.is_one_clip,
                    note=ev.note,
                    raw_attribution=raw_attr,
                    attribution=eff_attr,
                    conflict=ev_conflict,
                    rule_action=ev_action,
                    rule_reason=ev_reason,
                    before_frame_sec=before_sec,
                    after_frame_sec=after_sec,
                    hud_evidence=evidence,
                )
            )
        resolved.events = resolved_events

    return AttributionEvaluation(
        rule_version=HUD_RULE_VERSION,
        has_conflict=has_conflict,
        hud_summary=hud_summary,
        events=evaluated_events,
        highlight_decisions=highlight_decisions,
        resolved_result=resolved,
    )
