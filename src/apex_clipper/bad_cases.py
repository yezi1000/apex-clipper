"""Bad-case export, stage diagnosis, and targeted replay (rule-only & window-only)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Callable, Optional

from .attribution import AttributionEvaluation, HUD_RULE_VERSION, evaluate_fine_result
from .config import AppConfig
from .database import HighlightDatabase
from .ffmpeg_utils import compute_fast_file_hash, cut_fine_proxy, probe_video
from .gemini_client import GeminiVideoAnalyzer
from .prompts import (
    FINE_SYSTEM_PROMPT,
    build_fine_user_prompt,
    compute_fine_prompt_version,
)
from .review import ReviewLibrary
from .schemas import (
    FINE_SCHEMA_VERSION,
    FineScanResult,
    inlined_json_schema,
    parse_timestamp,
)


_EMPTY_WEAPON_PLACEHOLDERS = {"", "未知", "unknown", "none", "n/a", "na", "无", "-"}

# Canonical Apex Legends weapon alias table (normalized key -> canonical token)
_WEAPON_ALIASES: dict[str, str] = {
    "r301": "r301",
    "r301卡宾枪": "r301",
    "301": "r301",
    "r99": "r99",
    "r99冲锋枪": "r99",
    "car": "car",
    "car冲锋枪": "car",
    "carsmg": "car",
    "平行": "flatline",
    "平行步枪": "flatline",
    "vk47": "flatline",
    "vk47平行": "flatline",
    "vk47平行步枪": "flatline",
    "flatline": "flatline",
    "小帮手": "wingman",
    "辅助手枪": "wingman",
    "wingman": "wingman",
    "和平": "peacekeeper",
    "和平捍卫者": "peacekeeper",
    "pk": "peacekeeper",
    "peacekeeper": "peacekeeper",
    "敖犬": "mastiff",
    "敖犬霰弹枪": "mastiff",
    "mastiff": "mastiff",
    "eva8": "eva8",
    "eva8自动": "eva8",
    "莫桑比克": "mozambique",
    "mozambique": "mozambique",
    "克雷贝尔": "kraber",
    "克莱伯": "kraber",
    "kraber": "kraber",
    "哨兵": "sentinel",
    "充能哨兵": "sentinel",
    "sentinel": "sentinel",
    "电能": "volt",
    "电能冲锋枪": "volt",
    "volt": "volt",
    "哈沃克": "havoc",
    "哈沃克步枪": "havoc",
    "havoc": "havoc",
    "复仇女神": "nemesis",
    "nemesis": "nemesis",
    "赫姆洛克": "hemlok",
    "hemlok": "hemlok",
    "转换者": "alternator",
    "转换者冲锋枪": "alternator",
    "alternator": "alternator",
    "猎兽": "prowler",
    "猎兽冲锋枪": "prowler",
    "prowler": "prowler",
    "暴走": "rampage",
    "rampage": "rampage",
    "专注": "devotion",
    "专注轻机枪": "devotion",
    "devotion": "devotion",
    "喷火": "spitfire",
    "喷火轻机枪": "spitfire",
    "spitfire": "spitfire",
    "lstar": "lstar",
    "l之星": "lstar",
    "3030": "3030",
    "3030连发枪": "3030",
    "g7": "g7",
    "g7侦察枪": "g7",
    "长弓": "longbow",
    "长弓精准步枪": "longbow",
    "longbow": "longbow",
    "三重": "tripletake",
    "三重式狙击枪": "tripletake",
    "tripletake": "tripletake",
    "充能步枪": "chargerifle",
    "滋崩": "chargerifle",
    "chargerifle": "chargerifle",
    "博切克": "bocek",
    "复合弓": "bocek",
    "bocek": "bocek",
    "p2020": "p2020",
    "re45": "re45",
}


def normalize_weapon_name(name: str) -> str:
    """Normalize an Apex weapon name to a canonical identifier, or '' if empty/unknown."""
    raw = str(name or "").strip().lower()
    if raw in _EMPTY_WEAPON_PLACEHOLDERS:
        return ""
    compact = re.sub(r"[\s\-_·./()（）]+", "", raw)
    if compact in _EMPTY_WEAPON_PLACEHOLDERS:
        return ""
    return _WEAPON_ALIASES.get(compact, compact)


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _case_replay_window(case: dict[str, Any], duration_sec: Optional[float] = None) -> tuple[float, float]:
    if duration_sec is None:
        raw_dur = case.get("video_duration_sec")
        if raw_dur is not None:
            try:
                dur_val = float(raw_dur)
                if dur_val > 0:
                    duration_sec = dur_val
            except (TypeError, ValueError):
                pass
    wr = case.get("window_range")
    if wr and wr.get("start_sec") is not None and wr.get("end_sec") is not None:
        start, end = float(wr["start_sec"]), float(wr["end_sec"])
        if duration_sec is not None:
            end = min(float(duration_sec), end)
            start = max(0.0, min(start, max(0.0, end - 0.5)))
        return round(start, 3), round(end, 3)
    sr = case["source_range"]
    peak = float(sr["peak_sec"])
    start = max(0.0, min(float(sr["start_sec"]) - 5.0, peak - 12.0))
    end = max(float(sr["end_sec"]) + 4.0, peak + 8.0)
    if duration_sec is not None:
        end = min(float(duration_sec), end)
        start = min(start, max(0.0, end - 1.0))
    return round(start, 3), round(end, 3)


def _case_coarse_hint(case: dict[str, Any]) -> str:
    """Return ONLY the original coarse scan hint (never human_expected.note) to prevent replay data leakage."""
    hint = case.get("coarse_hint")
    if isinstance(hint, str) and hint.strip():
        return hint.strip()
    wr = case.get("window_range")
    if isinstance(wr, dict):
        wr_hint = wr.get("hint")
        if isinstance(wr_hint, str) and wr_hint.strip():
            return wr_hint.strip()
    return ""


def _resolve_verified_source_video(
    case: dict[str, Any],
    *,
    db: Optional[HighlightDatabase] = None,
) -> tuple[Optional[Path], str, Optional[str]]:
    """
    Resolve and verify the source recording file hash against case['video_hash'].
    Prevents cutting or uploading a different match if the recording software overwrote the path.
    Returns (verified_path, verified_hash, error_reason).
    """
    expected_hash = str(case.get("video_hash") or "").strip()
    candidates: list[Path] = []
    raw_src = str(case.get("source_video") or "").strip()
    if raw_src:
        candidates.append(Path(raw_src))

    if db is not None and expected_hash:
        with db._connect() as conn:
            row = conn.execute(
                "SELECT file_path FROM source_videos WHERE file_hash = ? AND file_path IS NOT NULL LIMIT 1",
                (expected_hash,),
            ).fetchone()
            if row and row["file_path"]:
                p = Path(row["file_path"])
                if all(str(p) != str(c) for c in candidates):
                    candidates.append(p)

    mismatch_msg: Optional[str] = None
    for cand in candidates:
        if not cand.is_file():
            continue
        actual_hash = compute_fast_file_hash(cand)
        if not expected_hash or actual_hash == expected_hash:
            return cand.resolve(), actual_hash, None
        mismatch_msg = (
            f"原录像指纹不匹配（文件已被覆盖或替换：{cand.name}，期望 {expected_hash}，实际 {actual_hash}）"
        )

    if mismatch_msg:
        return None, expected_hash, mismatch_msg
    return None, expected_hash, f"找不到匹配指纹的原录像: {raw_src or expected_hash}"


def export_bad_cases(
    db: HighlightDatabase,
    output_path: str | Path,
    *,
    include_inactive: bool = False,
    include_clips: bool = False,
    clips_dir: Optional[str | Path] = None,
    config: Optional[AppConfig] = None,
) -> dict[str, Any]:
    """Export annotated bad cases with immutable raw outputs, rule outputs, and revision history."""
    lib = ReviewLibrary(db)
    anns = lib.list_annotations(include_inactive=include_inactive, include_raw=True)
    out_file = Path(output_path).expanduser().resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cfg = config or AppConfig()

    clip_root: Optional[Path] = None
    if include_clips:
        clip_root = Path(clips_dir).expanduser().resolve() if clips_dir else (out_file.parent / f"{out_file.stem}_clips")
        clip_root.mkdir(parents=True, exist_ok=True)

    dur_by_id: dict[int, float] = {}
    dur_by_hash: dict[str, float] = {}
    with db._connect() as conn:
        for vrow in conn.execute("SELECT id, file_hash, duration_sec FROM source_videos"):
            d = float(vrow["duration_sec"] or 0.0)
            if d > 0:
                dur_by_id[int(vrow["id"])] = d
                if vrow["file_hash"]:
                    dur_by_hash[str(vrow["file_hash"])] = d

    cases: list[dict[str, Any]] = []
    for ann in anns:
        history = lib.get_annotation_history(ann["id"])
        window_hint = str(ann.get("window_hint") or "")
        v_dur = (
            dur_by_id.get(int(ann["video_id"]))
            if ann["video_id"] is not None
            else None
        )
        if v_dur is None and ann.get("video_hash"):
            v_dur = dur_by_hash.get(str(ann["video_hash"]))
        window_range = (
            {
                "start_sec": float(ann["window_start_sec"]),
                "end_sec": float(ann["window_end_sec"]),
                "hint": window_hint,
            }
            if ann["window_start_sec"] is not None and ann["window_end_sec"] is not None
            else None
        )
        orig_judgment = ann["model_judgment"] or None
        if ann["is_missed"] and not orig_judgment:
            orig_judgment = None

        case: dict[str, Any] = {
            "case_id": ann["id"],
            "video_id": ann["video_id"],
            "video_hash": ann["video_hash"],
            "video_name": ann["video_name"],
            "video_duration_sec": round(v_dur, 3) if v_dur is not None else None,
            "source_video": ann["source_video"],
            "asset_key": ann["asset_key"],
            "coarse_hint": window_hint,
            "window_range": window_range,
            "source_range": {
                "source_time_sec": ann["source_time_sec"],
                "start_sec": ann["start_sec"],
                "peak_sec": ann["peak_sec"],
                "end_sec": ann["end_sec"],
            },
            "human_expected": {
                "case_type": ann["case_type"],
                "is_missed": ann["is_missed"],
                "attribution": ann["expected_attribution"],
                "event_type": ann["expected_event_type"],
                "weapon": ann["expected_weapon"],
                "note": ann["note"],
            },
            "original_judgment": orig_judgment,
            "raw_model_output": ann["raw_model_output"],
            "rule_output": ann["rule_output"],
            "provenance": {
                "model": ann["model"],
                "prompt_version": ann["prompt_version"],
                "schema_version": ann["schema_version"],
                "rule_version": ann["rule_version"],
            },
            "active": ann["active"],
            "revision": ann["revision"],
            "revisions": history,
            "created_at": ann["created_at"],
            "updated_at": ann["updated_at"],
        }

        if include_clips and clip_root is not None:
            verified_src, verified_hash, err = _resolve_verified_source_video(case, db=db)
            if verified_src is not None:
                meta = probe_video(verified_src)
                ws, we = _case_replay_window(case, meta.duration_sec)
                clip_out = clip_root / f"case_{ann['id']:04d}_{verified_hash}_{int(ws)}_{int(we)}.mp4"
                rendered = cut_fine_proxy(
                    video_path=verified_src,
                    meta=meta,
                    start_sec=ws,
                    end_sec=we,
                    output_path=clip_out,
                    cache=True,
                    target_height=cfg.proxy.fine_height,
                    target_fps=cfg.proxy.fine_fps,
                    audio_bitrate=cfg.proxy.fine_audio_bitrate,
                    crf=cfg.proxy.fine_crf,
                )
                case["clip_path"] = str(rendered)
                case["clip_hash"] = compute_fast_file_hash(rendered)
                case["clip_range"] = {
                    "start_sec": round(float(ws), 3),
                    "end_sec": round(float(we), 3),
                    "duration_sec": round(max(0.0, float(we) - float(ws)), 3),
                }
            else:
                case["source_missing"] = True
                case["clip_missing_reason"] = err

        case["diagnosis"] = diagnose_case_stage(case)
        cases.append(case)

    bundle = {
        "schema_version": "bad_cases_v1",
        "exported_at": _now_iso(),
        "case_count": len(cases),
        "cases": cases,
    }
    out_file.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    return bundle


def _events_from_raw(raw_dict: Optional[dict[str, Any]], window_start: float) -> list[dict[str, Any]]:
    if not raw_dict:
        return []
    raw = FineScanResult.model_validate(raw_dict)
    out: list[dict[str, Any]] = []
    if raw.events is not None:
        for ev in raw.events:
            out.append(
                {
                    "event_time_sec": round(window_start + parse_timestamp(ev.time), 3),
                    "event_type": ev.event_type,
                    "weapon": ev.weapon,
                    "attribution": ev.attribution,
                }
            )
        return out
    for h in raw.highlights or []:
        for k in h.kills or []:
            if k.event_type in {"knock", "elimination"}:
                out.append(
                    {
                        "event_time_sec": round(window_start + parse_timestamp(k.time), 3),
                        "event_type": k.event_type,
                        "weapon": k.weapon,
                        "attribution": "uncertain" if k.event_type == "elimination" else "player",
                    }
                )
    return out


def _highlights_from_raw(
    raw_dict: Optional[dict[str, Any]],
    window_start: float,
    window_end: Optional[float] = None,
) -> list[dict[str, Any]]:
    if not raw_dict:
        return []
    raw = FineScanResult.model_validate(raw_dict)
    out: list[dict[str, Any]] = []
    for h in raw.highlights or []:
        a = window_start + parse_timestamp(h.clip_start)
        b = window_start + parse_timestamp(h.clip_end)
        p = window_start + parse_timestamp(h.peak_moment)
        if window_end is not None:
            a = min(window_end, a)
            b = min(window_end, b)
            p = min(window_end, p)
        s, e = sorted((round(a, 3), round(b, 3)))
        out.append(
            {
                "start_sec": s,
                "end_sec": e,
                "peak_moment_sec": round(max(s, min(e, p)), 3),
                "is_valid_highlight": bool(h.is_valid_highlight),
                "score": float(h.score),
                "category": str(h.category),
                "knock_count": int(h.knock_count),
                "weapons": list(h.weapons or []),
            }
        )
    return out


def _highlights_from_rule_output(
    rule_dict: Optional[dict[str, Any]],
    window_start: float,
    window_end: Optional[float] = None,
) -> Optional[list[dict[str, Any]]]:
    if not rule_dict:
        return None
    resolved = rule_dict.get("resolved_result")
    if isinstance(resolved, dict):
        return _highlights_from_raw(resolved, window_start, window_end)
    return None


def _events_from_rule_output(
    rule_dict: Optional[dict[str, Any]],
    window_start: float,
) -> Optional[list[dict[str, Any]]]:
    if not rule_dict:
        return None
    if isinstance(rule_dict.get("events"), list):
        out: list[dict[str, Any]] = []
        for ev in rule_dict["events"]:
            if "event_time_sec" in ev:
                t = float(ev["event_time_sec"])
            else:
                t = round(window_start + parse_timestamp(ev.get("time", 0.0)), 3)
            out.append(
                {
                    "event_time_sec": t,
                    "event_type": ev.get("event_type", ""),
                    "weapon": ev.get("weapon", ""),
                    "attribution": ev.get("attribution", "uncertain"),
                    "conflict": bool(ev.get("conflict", False)),
                    "rule_action": ev.get("rule_action", ""),
                    "rule_reason": ev.get("rule_reason", ""),
                }
            )
        return out
    resolved = rule_dict.get("resolved_result")
    if isinstance(resolved, dict):
        return _events_from_raw(resolved, window_start)
    return None


def check_events_against_expected(
    events: list[dict[str, Any]],
    expected: dict[str, Any],
    peak_sec: float,
    *,
    time_tolerance_sec: float = 2.0,
    highlights: Optional[list[dict[str, Any]]] = None,
    source_range: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Compare observed events (and valid highlights) against human expectation near peak_sec."""
    exp_attr = str(expected.get("attribution") or "").strip().lower()
    exp_ev = str(expected.get("event_type") or "").strip().lower()
    exp_weapon_raw = str(expected.get("weapon") or "").strip()
    exp_weapon_norm = normalize_weapon_name(exp_weapon_raw)
    case_type = str(expected.get("case_type") or "").strip().lower()

    nearby = [
        ev
        for ev in events
        if abs(float(ev["event_time_sec"]) - peak_sec) <= time_tolerance_sec
    ]
    nearby.sort(key=lambda ev: abs(float(ev["event_time_sec"]) - peak_sec))
    closest = nearby[0] if nearby else None

    valid_highlights = [
        h for h in (highlights or []) if h.get("is_valid_highlight", True)
    ]
    covering_highlights = [
        h
        for h in valid_highlights
        if (
            float(h["start_sec"]) - time_tolerance_sec <= peak_sec <= float(h["end_sec"]) + time_tolerance_sec
            or abs(float(h["peak_moment_sec"]) - peak_sec) <= time_tolerance_sec
        )
    ]
    covering_highlights.sort(key=lambda h: abs(float(h["peak_moment_sec"]) - peak_sec))
    closest_hl = covering_highlights[0] if covering_highlights else None

    # Timing deviation cases require peak (and highlight clip bounds when present) to fall within tolerance.
    if case_type == "wrong_timing" and exp_attr != "none":
        exp_start = (
            float(source_range["start_sec"])
            if isinstance(source_range, dict) and source_range.get("start_sec") is not None
            else None
        )
        exp_end = (
            float(source_range["end_sec"])
            if isinstance(source_range, dict) and source_range.get("end_sec") is not None
            else None
        )
        if covering_highlights:
            for h in covering_highlights:
                peak_ok = abs(float(h["peak_moment_sec"]) - peak_sec) <= time_tolerance_sec
                start_ok = exp_start is None or abs(float(h["start_sec"]) - exp_start) <= time_tolerance_sec
                end_ok = exp_end is None or abs(float(h["end_sec"]) - exp_end) <= time_tolerance_sec
                if peak_ok and start_ok and end_ok:
                    return {
                        "passed": True,
                        "matched_event": closest,
                        "matched_highlight": h,
                        "detail": "爆点与高光起止区间均在时间容差内",
                    }
            return {
                "passed": False,
                "matched_event": closest,
                "matched_highlight": closest_hl,
                "detail": "高光爆点或起止区间仍超出时间容差",
            }
        timed_events = (
            [ev for ev in nearby if ev.get("attribution") == exp_attr]
            if exp_attr in {"player", "uncertain"}
            else nearby
        )
        if timed_events:
            return {
                "passed": True,
                "matched_event": timed_events[0],
                "detail": "事件爆点已落入时间容差内",
            }
        return {
            "passed": False,
            "matched_event": closest,
            "matched_highlight": closest_hl,
            "detail": "爆点或高光区间超出时间容差",
        }

    # Strictly distinguish "no kill occurred at all" (false_positive / attribution=none)
    # from "a kill occurred, but belonged to a teammate" and from valid no-kill scenes.
    is_no_kill_confirm = case_type == "confirm_correct" and exp_attr == "player" and exp_ev == "none"
    if exp_attr == "none" or case_type == "false_positive" or (exp_ev == "none" and not is_no_kill_confirm):
        if nearby:
            uncertain_remaining = any(ev.get("attribution") == "uncertain" for ev in nearby)
            return {
                "passed": False,
                "matched_event": closest,
                "uncertain_remaining": uncertain_remaining,
                "awaiting_manual": uncertain_remaining,
                "detail": (
                    f"误报事件仍存在（归属={closest.get('attribution')}，"
                    f"事件={closest.get('event_type')}），审片队列仍会展示该假候选"
                ),
            }
        if closest_hl is not None:
            return {
                "passed": False,
                "matched_event": None,
                "matched_highlight": closest_hl,
                "detail": (
                    f"误报高光仍存在（{closest_hl.get('category', '')}，"
                    f"score={closest_hl.get('score', 0)}），审片队列仍会推荐该假高光"
                ),
            }
        return {
            "passed": True,
            "matched_event": None,
            "detail": "误报已消除，未产出假事件",
        }

    if is_no_kill_confirm:
        player_kill = next((ev for ev in nearby if ev.get("attribution") == "player"
                            and ev.get("event_type") in {"knock", "elimination"}), None)
        if player_kill:
            return {"passed": False, "matched_event": player_kill, "detail": "无击杀高光仍包含玩家击杀事件"}
        no_kill_highlight = next((h for h in covering_highlights if not h.get("knock_count")), None)
        if no_kill_highlight is not None:
            return {
                "passed": True,
                "matched_event": closest,
                "matched_highlight": no_kill_highlight,
                "detail": "命中有效无击杀高光片段",
            }
        if highlights is None:
            return {
                "passed": None,
                "manual_review": True,
                "awaiting_manual": True,
                "matched_event": closest,
                "detail": "缺少高光片段信息，需人工复核",
            }
        return {
            "passed": False,
            "matched_event": closest,
            "matched_highlight": None,
            "detail": "未在容差窗口内产出有效高光片段",
        }

    if exp_attr == "player":
        if case_type == "wrong_weapon" and not exp_weapon_norm:
            return {
                "passed": None,
                "manual_review": True,
                "awaiting_manual": True,
                "matched_event": closest,
                "detail": "未填写期望武器，需人工复核",
            }
        player_matches = [ev for ev in nearby if ev.get("attribution") == "player"]
        if not player_matches:
            return {
                "passed": False,
                "matched_event": closest,
                "detail": "未在容差窗口内产出归属玩家的事件",
            }
        typed_matches = [ev for ev in player_matches if ev.get("event_type") == exp_ev]
        chosen = (typed_matches or player_matches)[0]
        if exp_ev in {"knock", "elimination"} and not typed_matches:
            return {
                "passed": False,
                "matched_event": chosen,
                "detail": f"事件类型不符（期望 {exp_ev}，实际 {chosen.get('event_type')}）",
            }
        if case_type == "wrong_weapon" and exp_weapon_norm:
            actual_raw = str(chosen.get("weapon") or "")
            actual_norm = normalize_weapon_name(actual_raw)
            if not actual_norm:
                return {
                    "passed": False,
                    "matched_event": chosen,
                    "detail": f"武器识别为空或未知（期望 {exp_weapon_raw}）",
                }
            if actual_norm != exp_weapon_norm:
                return {
                    "passed": False,
                    "matched_event": chosen,
                    "detail": f"武器不符（期望 {exp_weapon_raw}，实际 {actual_raw}）",
                }
        return {"passed": True, "matched_event": chosen, "detail": "命中玩家事件且归属一致"}

    if exp_attr == "teammate":
        player_fp = [ev for ev in nearby if ev.get("attribution") == "player"]
        if player_fp:
            return {
                "passed": False,
                "matched_event": player_fp[0],
                "detail": "仍错误归属为玩家",
            }
        combat_hl = [h for h in covering_highlights if h.get("category") != "搞笑下饭"]
        if combat_hl:
            return {
                "passed": False,
                "matched_event": closest,
                "matched_highlight": combat_hl[0],
                "detail": "仍产出有效战斗高光（队友操作未被拦截）",
            }
        return {
            "passed": True,
            "matched_event": closest,
            "detail": "未误归为玩家",
        }

    if exp_attr == "uncertain":
        unc_matches = [ev for ev in nearby if ev.get("attribution") == "uncertain"]
        if unc_matches:
            return {"passed": True, "matched_event": unc_matches[0], "detail": "已正确标为待确认"}
        return {"passed": False, "matched_event": closest, "detail": "未标为待确认"}

    return {
        "passed": None,
        "manual_review": True,
        "awaiting_manual": True,
        "matched_event": closest,
        "detail": "无明确自动判定约束，需人工复核",
    }


def diagnose_case_stage(case: dict[str, Any], *, time_tolerance_sec: float = 2.0) -> dict[str, Any]:
    """Identify whether an error happened at coarse/missing, model recognition, or rule post-processing."""
    raw_dict = case.get("raw_model_output")
    rule_dict = case.get("rule_output")
    expected = case["human_expected"]
    source_range = case.get("source_range") or {}
    peak_sec = float(source_range["peak_sec"])
    wr = case.get("window_range") or {}
    win_start = float(wr.get("start_sec") or 0.0)
    win_end = float(wr["end_sec"]) if wr.get("end_sec") is not None else None

    if not raw_dict:
        probe_check = check_events_against_expected(
            [],
            expected,
            peak_sec,
            time_tolerance_sec=time_tolerance_sec,
            highlights=[],
            source_range=source_range,
        )
        if probe_check.get("manual_review"):
            return {
                "stage": "manual_review",
                "raw_passed": None,
                "rule_passed": None,
                "summary": probe_check["detail"],
            }
        return {
            "stage": "coarse_or_missing_window",
            "raw_passed": False,
            "rule_passed": False,
            "summary": "无精析模型原始输出（粗扫漏检或尚未分析该区间）",
        }

    raw_events = _events_from_raw(raw_dict, win_start)
    raw_highlights = _highlights_from_raw(raw_dict, win_start, win_end)
    raw_check = check_events_against_expected(
        raw_events,
        expected,
        peak_sec,
        time_tolerance_sec=time_tolerance_sec,
        highlights=raw_highlights,
        source_range=source_range,
    )

    rule_events = _events_from_rule_output(rule_dict, win_start)
    rule_highlights = _highlights_from_rule_output(rule_dict, win_start, win_end)
    if rule_events is None:
        oj = case.get("original_judgment")
        if oj and oj.get("peak_moment_sec") is not None:
            rule_events = [
                {
                    "event_time_sec": float(oj["peak_moment_sec"]),
                    "event_type": oj.get("event_type") or "knock",
                    "weapon": (oj.get("weapons") or [""])[0],
                    "attribution": oj.get("attribution") or ("uncertain" if oj.get("uncertain") else "player"),
                }
            ]
        else:
            rule_events = []
    if rule_highlights is None:
        rule_highlights = raw_highlights
    rule_check = check_events_against_expected(
        rule_events,
        expected,
        peak_sec,
        time_tolerance_sec=time_tolerance_sec,
        highlights=rule_highlights,
        source_range=source_range,
    )

    if raw_check.get("manual_review") or rule_check.get("manual_review"):
        return {
            "stage": "manual_review",
            "raw_passed": None,
            "rule_passed": None,
            "summary": raw_check.get("detail") or rule_check.get("detail") or "无明确自动判定约束，需人工复核",
        }

    if raw_check["passed"] and not rule_check["passed"]:
        return {
            "stage": "rule_postprocess",
            "raw_passed": True,
            "rule_passed": False,
            "summary": "模型原始识别正确，后处理 HUD 规则误删或误降级",
        }
    if not raw_check["passed"] and rule_check["passed"]:
        return {
            "stage": "rule_rescued",
            "raw_passed": False,
            "rule_passed": True,
            "summary": "模型原始输出有误，但已被后处理规则拦截/修正",
        }
    if not raw_check["passed"] and not rule_check["passed"]:
        return {
            "stage": "model_recognition",
            "raw_passed": False,
            "rule_passed": False,
            "summary": "模型原始识别阶段未达到人工期望",
        }
    return {
        "stage": "correct",
        "raw_passed": True,
        "rule_passed": True,
        "summary": "模型原始输出与规则结果均符合人工期望",
    }


def _classify_delta(old_passed: bool, new_passed: bool) -> str:
    if not old_passed and new_passed:
        return "fixed"
    if old_passed and not new_passed:
        return "regressed"
    if old_passed and new_passed:
        return "still_passing"
    return "still_failing"


def replay_bad_cases_rules(
    cases_bundle_or_path: dict[str, Any] | str | Path,
    *,
    rule_fn: Callable[..., AttributionEvaluation] = evaluate_fine_result,
    time_tolerance_sec: float = 2.0,
) -> dict[str, Any]:
    """Fast 0-cost replay re-running deterministic HUD rules over stored raw model outputs."""
    bundle = (
        json.loads(Path(cases_bundle_or_path).read_text(encoding="utf-8"))
        if isinstance(cases_bundle_or_path, (str, Path))
        else cases_bundle_or_path
    )
    results: list[dict[str, Any]] = []
    counts = {
        "fixed": 0,
        "regressed": 0,
        "still_passing": 0,
        "still_failing": 0,
        "manual_review": 0,
        "skipped": 0,
    }

    for case in bundle.get("cases", []):
        diag = diagnose_case_stage(case, time_tolerance_sec=time_tolerance_sec)
        raw_dict = case.get("raw_model_output")
        if not raw_dict:
            counts["skipped"] += 1
            results.append(
                {
                    "case_id": case["case_id"],
                    "video_name": case["video_name"],
                    "case_type": case["human_expected"]["case_type"],
                    "status": "skipped",
                    "diagnosis": diag,
                    "detail": "无模型原始输出（需运行模型/窗口回放）",
                }
            )
            continue

        ws, we = _case_replay_window(case)
        raw_model = FineScanResult.model_validate(raw_dict)
        new_eval = rule_fn(raw_model, window_start=ws, window_end=we)
        new_events = [ev.model_dump() for ev in new_eval.events]
        new_highlights = _highlights_from_raw(new_eval.resolved_result.model_dump(), ws, we)
        peak_sec = float(case["source_range"]["peak_sec"])
        new_check = check_events_against_expected(
            new_events,
            case["human_expected"],
            peak_sec,
            time_tolerance_sec=time_tolerance_sec,
            highlights=new_highlights,
            source_range=case.get("source_range"),
        )
        if new_check.get("manual_review") or diag.get("stage") == "manual_review":
            counts["manual_review"] += 1
            results.append(
                {
                    "case_id": case["case_id"],
                    "video_name": case["video_name"],
                    "case_type": case["human_expected"]["case_type"],
                    "peak_sec": peak_sec,
                    "status": "manual_review",
                    "diagnosis": diag,
                    "old_passed": diag.get("rule_passed"),
                    "new_passed": None,
                    "new_rule_version": new_eval.rule_version,
                    "new_detail": new_check["detail"],
                    "new_matched_event": new_check.get("matched_event"),
                    "uncertain_remaining": bool(new_check.get("uncertain_remaining")),
                    "awaiting_manual": True,
                }
            )
            continue
        old_passed = bool(diag["rule_passed"])
        status = _classify_delta(old_passed, bool(new_check["passed"]))
        counts[status] += 1
        results.append(
            {
                "case_id": case["case_id"],
                "video_name": case["video_name"],
                "case_type": case["human_expected"]["case_type"],
                "peak_sec": peak_sec,
                "status": status,
                "diagnosis": diag,
                "old_passed": old_passed,
                "new_passed": bool(new_check["passed"]),
                "new_rule_version": new_eval.rule_version,
                "new_detail": new_check["detail"],
                "new_matched_event": new_check.get("matched_event"),
                "uncertain_remaining": bool(new_check.get("uncertain_remaining")),
                "awaiting_manual": bool(new_check.get("awaiting_manual")),
            }
        )

    return {
        "mode": "rules",
        "replayed_at": _now_iso(),
        "rule_version": HUD_RULE_VERSION,
        "summary": counts,
        "fixed_cases": [r for r in results if r["status"] == "fixed"],
        "regressed_cases": [r for r in results if r["status"] == "regressed"],
        "manual_review_cases": [r for r in results if r["status"] == "manual_review"],
        "results": results,
    }


def _resolve_clip_window(case: dict[str, Any], clip_path: Path) -> tuple[float, float]:
    """Return actual (start_sec, end_sec) for an exported offline clip, clamping to real clip duration."""
    cr = case.get("clip_range")
    if isinstance(cr, dict) and cr.get("start_sec") is not None and cr.get("end_sec") is not None:
        cs, ce = float(cr["start_sec"]), float(cr["end_sec"])
        if ce > cs:
            return round(cs, 3), round(ce, 3)
    ws, we = _case_replay_window(case)
    try:
        clip_dur = probe_video(clip_path).duration_sec
        if clip_dur > 0:
            we = min(we, round(ws + clip_dur, 3))
    except Exception:
        pass
    return round(ws, 3), round(max(ws + 0.1, we), 3)


def _resolve_verified_replay_proxy(
    case: dict[str, Any],
    config: AppConfig,
    *,
    cache_dir: Path,
    db: Optional[HighlightDatabase] = None,
) -> tuple[Optional[Path], str, float, float, Optional[str]]:
    """
    Shared replay media resolver for BOTH online API replay and zero-API bridge manifest:
    1) If exported offline clip_path exists WITH a non-empty clip_hash, verify clip_hash and reuse it directly
       (using persisted clip_range or actual probed clip duration, even if full VOD was deleted).
    2) If offline clip_path exists WITHOUT clip_hash (legacy bundle), do NOT trust it blindly; prefer re-cutting
       from the verified source_video matching video_hash, or fail as unverifiable if source is unavailable.
    3) Otherwise verify full source_video against video_hash and cut/reuse fine proxy.
    Returns (proxy_path, cache_identity_key, window_start, window_end, error_reason).
    """
    clip_raw = str(case.get("clip_path") or "").strip()
    clip_path = Path(clip_raw) if clip_raw else None
    unverified_clip_note: Optional[str] = None

    if clip_path is not None and clip_path.is_file():
        expected_clip_hash = str(case.get("clip_hash") or "").strip()
        if expected_clip_hash:
            actual_clip_hash = compute_fast_file_hash(clip_path)
            if actual_clip_hash != expected_clip_hash:
                return (
                    None,
                    "",
                    0.0,
                    0.0,
                    f"离线切片指纹不匹配（期望 {expected_clip_hash}，实际 {actual_clip_hash}）",
                )
            ws, we = _resolve_clip_window(case, clip_path)
            return clip_path.resolve(), f"clip:{actual_clip_hash}", ws, we, None
        unverified_clip_note = f"旧样本包缺少 clip_hash，无法验证离线切片（{clip_path.name}）"

    verified_src, verified_hash, err = _resolve_verified_source_video(case, db=db)
    if verified_src is None:
        if unverified_clip_note:
            return None, "", 0.0, 0.0, f"{unverified_clip_note}，且{err or '找不到匹配原片'}，样本无法验证"
        return None, "", 0.0, 0.0, err or "找不到匹配原片"

    meta = probe_video(verified_src)
    ws, we = _case_replay_window(case, meta.duration_sec)
    proxy_path = cut_fine_proxy(
        video_path=verified_src,
        meta=meta,
        start_sec=ws,
        end_sec=we,
        output_path=cache_dir / verified_hash / f"replay_{int(ws)}_{int(we)}.mp4",
        cache=True,
        target_height=config.proxy.fine_height,
        target_fps=config.proxy.fine_fps,
        audio_bitrate=config.proxy.fine_audio_bitrate,
        crf=config.proxy.fine_crf,
    )
    return proxy_path.resolve(), verified_hash, ws, we, None


def replay_bad_cases_windows(
    cases_bundle_or_path: dict[str, Any] | str | Path,
    config: AppConfig,
    *,
    analyzer: Optional[GeminiVideoAnalyzer] = None,
    db: Optional[HighlightDatabase] = None,
    rule_fn: Callable[..., AttributionEvaluation] = evaluate_fine_result,
    time_tolerance_sec: float = 2.0,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """Targeted window replay: rerun ONLY the affected video intervals after verifying clip/source hashes."""
    log = progress_cb or (lambda m: None)
    bundle = (
        json.loads(Path(cases_bundle_or_path).read_text(encoding="utf-8"))
        if isinstance(cases_bundle_or_path, (str, Path))
        else cases_bundle_or_path
    )
    client = analyzer or GeminiVideoAnalyzer(config)
    cache_dir = config.resolve_path(config.library.cache_dir) / "bad_case_replay"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Deduplicate windows by (identity_key, start, end) so multiple cases in one fight run once
    window_eval_cache: dict[tuple[str, float, float], AttributionEvaluation] = {}
    rerun_windows = 0
    total_in_tok = 0
    total_out_tok = 0
    total_usd = 0.0

    results: list[dict[str, Any]] = []
    counts = {
        "fixed": 0,
        "regressed": 0,
        "still_passing": 0,
        "still_failing": 0,
        "manual_review": 0,
        "skipped": 0,
    }

    for case in bundle.get("cases", []):
        diag = diagnose_case_stage(case, time_tolerance_sec=time_tolerance_sec)

        proxy_path, media_key, ws, we, err = _resolve_verified_replay_proxy(
            case,
            config,
            cache_dir=cache_dir,
            db=db,
        )
        if proxy_path is None:
            counts["skipped"] += 1
            results.append(
                {
                    "case_id": case["case_id"],
                    "video_name": case["video_name"],
                    "case_type": case["human_expected"]["case_type"],
                    "status": "skipped",
                    "missing_source": True,
                    "diagnosis": diag,
                    "detail": err or "找不到匹配原片",
                }
            )
            continue

        clip_dur = max(0.5, we - ws)
        cache_key = (media_key, ws, we)

        if cache_key not in window_eval_cache:
            coarse_hint = _case_coarse_hint(case)
            log(f"  · 定向回放 Case #{case['case_id']} ({case['video_name']} [{ws:.1f}s-{we:.1f}s])...")
            raw_res, usage = client.analyze_video_with_usage(
                video_path=proxy_path,
                system_prompt=FINE_SYSTEM_PROMPT,
                user_prompt=build_fine_user_prompt(clip_dur, coarse_hint),
                response_model=FineScanResult,
                model=config.gemini.fine_model,
                thinking_level=config.gemini.fine_thinking_level,
                processing_mode="static",
                sample_fps=config.proxy.fine_fps,
            )
            rerun_windows += 1
            total_in_tok += usage.input_tokens + usage.tool_use_tokens
            total_out_tok += usage.output_tokens + usage.thought_tokens
            total_usd += usage.cost_usd
            window_eval_cache[cache_key] = rule_fn(raw_res, window_start=ws, window_end=we)

        new_eval = window_eval_cache[cache_key]
        new_events = [ev.model_dump() for ev in new_eval.events]
        new_highlights = _highlights_from_raw(new_eval.resolved_result.model_dump(), ws, we)
        peak_sec = float(case["source_range"]["peak_sec"])
        new_check = check_events_against_expected(
            new_events,
            case["human_expected"],
            peak_sec,
            time_tolerance_sec=time_tolerance_sec,
            highlights=new_highlights,
            source_range=case.get("source_range"),
        )
        if new_check.get("manual_review") or diag.get("stage") == "manual_review":
            counts["manual_review"] += 1
            results.append(
                {
                    "case_id": case["case_id"],
                    "video_name": case["video_name"],
                    "case_type": case["human_expected"]["case_type"],
                    "peak_sec": peak_sec,
                    "window_range": {"start_sec": ws, "end_sec": we},
                    "status": "manual_review",
                    "diagnosis": diag,
                    "old_passed": diag.get("rule_passed"),
                    "new_passed": None,
                    "new_model": config.gemini.fine_model,
                    "new_prompt_version": compute_fine_prompt_version(FINE_SYSTEM_PROMPT, build_fine_user_prompt(1.0, "")),
                    "new_rule_version": new_eval.rule_version,
                    "new_detail": new_check["detail"],
                    "new_matched_event": new_check.get("matched_event"),
                    "uncertain_remaining": bool(new_check.get("uncertain_remaining")),
                    "awaiting_manual": True,
                }
            )
            continue
        old_passed = bool(diag["rule_passed"])
        status = _classify_delta(old_passed, bool(new_check["passed"]))
        counts[status] += 1
        results.append(
            {
                "case_id": case["case_id"],
                "video_name": case["video_name"],
                "case_type": case["human_expected"]["case_type"],
                "peak_sec": peak_sec,
                "window_range": {"start_sec": ws, "end_sec": we},
                "status": status,
                "diagnosis": diag,
                "old_passed": old_passed,
                "new_passed": bool(new_check["passed"]),
                "new_model": config.gemini.fine_model,
                "new_prompt_version": compute_fine_prompt_version(FINE_SYSTEM_PROMPT, build_fine_user_prompt(1.0, "")),
                "new_rule_version": new_eval.rule_version,
                "new_detail": new_check["detail"],
                "new_matched_event": new_check.get("matched_event"),
                "uncertain_remaining": bool(new_check.get("uncertain_remaining")),
                "awaiting_manual": bool(new_check.get("awaiting_manual")),
            }
        )

    return {
        "mode": "api",
        "replayed_at": _now_iso(),
        "rerun_windows": rerun_windows,
        "input_tokens": total_in_tok,
        "output_tokens": total_out_tok,
        "cost_usd": round(total_usd, 6),
        "summary": counts,
        "fixed_cases": [r for r in results if r["status"] == "fixed"],
        "regressed_cases": [r for r in results if r["status"] == "regressed"],
        "manual_review_cases": [r for r in results if r["status"] == "manual_review"],
        "results": results,
    }


def prepare_replay_manifest(
    cases_bundle_or_path: dict[str, Any] | str | Path,
    config: AppConfig,
    output_manifest: str | Path,
    *,
    db: Optional[HighlightDatabase] = None,
) -> dict[str, Any]:
    """Prepare a targeted zero-API replay manifest reusing verified offline clips or verified source VODs."""
    bundle = (
        json.loads(Path(cases_bundle_or_path).read_text(encoding="utf-8"))
        if isinstance(cases_bundle_or_path, (str, Path))
        else cases_bundle_or_path
    )
    cache_dir = config.resolve_path(config.library.cache_dir) / "bad_case_replay"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tasks_by_window: dict[tuple[str, float, float], dict[str, Any]] = {}
    skipped_cases: list[dict[str, Any]] = []

    for case in bundle.get("cases", []):
        proxy_path, media_key, ws, we, err = _resolve_verified_replay_proxy(
            case,
            config,
            cache_dir=cache_dir,
            db=db,
        )
        if proxy_path is None:
            skipped_cases.append(
                {
                    "case_id": case["case_id"],
                    "video_name": case["video_name"],
                    "reason": err or "找不到匹配原片",
                }
            )
            continue
        key = (media_key, ws, we)
        if key in tasks_by_window:
            tasks_by_window[key]["case_ids"].append(case["case_id"])
            continue
        coarse_hint = _case_coarse_hint(case)
        tasks_by_window[key] = {
            "case_id": case["case_id"],
            "case_ids": [case["case_id"]],
            "video_hash": str(case.get("video_hash") or media_key),
            "video_name": case["video_name"],
            "start_sec": ws,
            "end_sec": we,
            "coarse_hint": coarse_hint,
            "proxy_path": str(proxy_path),
            "user_prompt": build_fine_user_prompt(max(0.5, we - ws), coarse_hint),
        }

    manifest = {
        "stage": "replay_fine",
        "system_prompt": FINE_SYSTEM_PROMPT,
        "schema": inlined_json_schema(FineScanResult),
        "schema_version": FINE_SCHEMA_VERSION,
        "tasks": list(tasks_by_window.values()),
        "skipped_cases": skipped_cases,
    }
    out = Path(output_manifest).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
