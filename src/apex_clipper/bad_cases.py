"""Bad-case export, stage diagnosis, and targeted replay (rule-only & window-only)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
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


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _case_replay_window(case: dict[str, Any], duration_sec: Optional[float] = None) -> tuple[float, float]:
    wr = case.get("window_range")
    if wr and wr.get("start_sec") is not None and wr.get("end_sec") is not None:
        return float(wr["start_sec"]), float(wr["end_sec"])
    sr = case["source_range"]
    peak = float(sr["peak_sec"])
    start = max(0.0, min(float(sr["start_sec"]) - 5.0, peak - 12.0))
    end = max(float(sr["end_sec"]) + 4.0, peak + 8.0)
    if duration_sec is not None:
        end = min(float(duration_sec), end)
        start = min(start, max(0.0, end - 1.0))
    return round(start, 3), round(end, 3)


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

    cases: list[dict[str, Any]] = []
    for ann in anns:
        history = lib.get_annotation_history(ann["id"])
        window_range = (
            {"start_sec": float(ann["window_start_sec"]), "end_sec": float(ann["window_end_sec"])}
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
            "source_video": ann["source_video"],
            "asset_key": ann["asset_key"],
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

        if include_clips and clip_root is not None and ann["source_video"]:
            src = Path(ann["source_video"])
            if src.exists():
                meta = probe_video(src)
                ws, we = _case_replay_window(case, meta.duration_sec)
                clip_out = clip_root / f"case_{ann['id']:04d}_{ann['video_hash']}_{int(ws)}_{int(we)}.mp4"
                rendered = cut_fine_proxy(
                    video_path=src,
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
    for ev in raw.events or []:
        out.append(
            {
                "event_time_sec": round(window_start + parse_timestamp(ev.time), 3),
                "event_type": ev.event_type,
                "weapon": ev.weapon,
                "attribution": ev.attribution,
            }
        )
    return out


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
) -> dict[str, Any]:
    """Compare observed events against human expectation near peak_sec."""
    exp_attr = str(expected.get("attribution") or "").strip().lower()
    exp_ev = str(expected.get("event_type") or "").strip().lower()
    exp_weapon = str(expected.get("weapon") or "").strip().lower()
    case_type = str(expected.get("case_type") or "").strip().lower()

    nearby = [
        ev
        for ev in events
        if abs(float(ev["event_time_sec"]) - peak_sec) <= time_tolerance_sec
    ]
    nearby.sort(key=lambda ev: abs(float(ev["event_time_sec"]) - peak_sec))
    closest = nearby[0] if nearby else None

    if exp_attr == "player":
        player_matches = [ev for ev in nearby if ev.get("attribution") == "player"]
        if not player_matches:
            return {
                "passed": False,
                "matched_event": closest,
                "detail": "未在容差窗口内产出归属玩家的事件",
            }
        chosen = player_matches[0]
        if exp_ev in {"knock", "elimination"} and chosen.get("event_type") != exp_ev:
            return {
                "passed": False,
                "matched_event": chosen,
                "detail": f"事件类型不符（期望 {exp_ev}，实际 {chosen.get('event_type')}）",
            }
        if case_type == "wrong_weapon" and exp_weapon:
            actual_w = str(chosen.get("weapon") or "").lower()
            if exp_weapon not in actual_w and actual_w not in exp_weapon:
                return {
                    "passed": False,
                    "matched_event": chosen,
                    "detail": f"武器不符（期望 {exp_weapon}，实际 {chosen.get('weapon')}）",
                }
        return {"passed": True, "matched_event": chosen, "detail": "命中玩家事件且归属一致"}

    if exp_attr in {"teammate", "none"}:
        player_fp = [ev for ev in nearby if ev.get("attribution") == "player"]
        if player_fp:
            return {
                "passed": False,
                "matched_event": player_fp[0],
                "detail": "仍错误归属为玩家",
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

    return {"passed": True, "matched_event": closest, "detail": "无硬归属约束"}


def diagnose_case_stage(case: dict[str, Any], *, time_tolerance_sec: float = 2.0) -> dict[str, Any]:
    """Identify whether an error happened at coarse/missing, model recognition, or rule post-processing."""
    raw_dict = case.get("raw_model_output")
    rule_dict = case.get("rule_output")
    expected = case["human_expected"]
    peak_sec = float(case["source_range"]["peak_sec"])
    win_start = float((case.get("window_range") or {}).get("start_sec") or 0.0)

    if not raw_dict:
        return {
            "stage": "coarse_or_missing_window",
            "raw_passed": False,
            "rule_passed": False,
            "summary": "无精析模型原始输出（粗扫漏检或尚未分析该区间）",
        }

    raw_events = _events_from_raw(raw_dict, win_start)
    raw_check = check_events_against_expected(raw_events, expected, peak_sec, time_tolerance_sec=time_tolerance_sec)

    rule_events = _events_from_rule_output(rule_dict, win_start)
    if rule_events is None:
        # Fallback to original_judgment if legacy case had no saved rule_output
        oj = case.get("original_judgment")
        if oj and oj.get("peak_moment_sec") is not None:
            rule_events = [
                {
                    "event_time_sec": float(oj["peak_moment_sec"]),
                    "event_type": "knock",
                    "weapon": (oj.get("weapons") or [""])[0],
                    "attribution": oj.get("attribution") or ("uncertain" if oj.get("uncertain") else "player"),
                }
            ]
        else:
            rule_events = []
    rule_check = check_events_against_expected(rule_events, expected, peak_sec, time_tolerance_sec=time_tolerance_sec)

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
    counts = {"fixed": 0, "regressed": 0, "still_passing": 0, "still_failing": 0, "skipped": 0}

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
        peak_sec = float(case["source_range"]["peak_sec"])
        new_check = check_events_against_expected(
            new_events,
            case["human_expected"],
            peak_sec,
            time_tolerance_sec=time_tolerance_sec,
        )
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
                "new_matched_event": new_check["matched_event"],
            }
        )

    return {
        "mode": "rules",
        "replayed_at": _now_iso(),
        "rule_version": HUD_RULE_VERSION,
        "summary": counts,
        "fixed_cases": [r for r in results if r["status"] == "fixed"],
        "regressed_cases": [r for r in results if r["status"] == "regressed"],
        "results": results,
    }


def replay_bad_cases_windows(
    cases_bundle_or_path: dict[str, Any] | str | Path,
    config: AppConfig,
    *,
    analyzer: Optional[GeminiVideoAnalyzer] = None,
    rule_fn: Callable[..., AttributionEvaluation] = evaluate_fine_result,
    time_tolerance_sec: float = 2.0,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """Targeted window replay: rerun ONLY the affected video intervals, then compare old vs new vs human expected."""
    log = progress_cb or (lambda m: None)
    bundle = (
        json.loads(Path(cases_bundle_or_path).read_text(encoding="utf-8"))
        if isinstance(cases_bundle_or_path, (str, Path))
        else cases_bundle_or_path
    )
    client = analyzer or GeminiVideoAnalyzer(config)
    cache_dir = config.resolve_path(config.library.cache_dir) / "bad_case_replay"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Deduplicate windows by (source_video, start, end) so multiple cases in one fight run once
    window_eval_cache: dict[tuple[str, float, float], AttributionEvaluation] = {}
    rerun_windows = 0
    total_in_tok = 0
    total_out_tok = 0
    total_usd = 0.0

    results: list[dict[str, Any]] = []
    counts = {"fixed": 0, "regressed": 0, "still_passing": 0, "still_failing": 0, "skipped": 0}

    for case in bundle.get("cases", []):
        diag = diagnose_case_stage(case, time_tolerance_sec=time_tolerance_sec)
        src_path = Path(case.get("clip_path") or case.get("source_video") or "")
        if not src_path.exists():
            counts["skipped"] += 1
            results.append(
                {
                    "case_id": case["case_id"],
                    "video_name": case["video_name"],
                    "case_type": case["human_expected"]["case_type"],
                    "status": "skipped",
                    "diagnosis": diag,
                    "detail": f"视频文件不可访问: {src_path}",
                }
            )
            continue

        using_exported_clip = bool(case.get("clip_path") and Path(case["clip_path"]).exists())
        if using_exported_clip:
            ws, we = _case_replay_window(case)
            clip_dur = max(0.5, we - ws)
            proxy_path = src_path
            cache_key = (str(src_path.resolve()), ws, we)
        else:
            meta = probe_video(src_path)
            ws, we = _case_replay_window(case, meta.duration_sec)
            clip_dur = max(0.5, we - ws)
            cache_key = (str(src_path.resolve()), ws, we)
            v_hash = case.get("video_hash") or compute_fast_file_hash(src_path)
            proxy_path = cut_fine_proxy(
                video_path=src_path,
                meta=meta,
                start_sec=ws,
                end_sec=we,
                output_path=cache_dir / v_hash / f"replay_{int(ws)}_{int(we)}.mp4",
                cache=True,
                target_height=config.proxy.fine_height,
                target_fps=config.proxy.fine_fps,
                audio_bitrate=config.proxy.fine_audio_bitrate,
                crf=config.proxy.fine_crf,
            )

        if cache_key not in window_eval_cache:
            log(f"  · 定向回放 Case #{case['case_id']} ({case['video_name']} [{ws:.1f}s-{we:.1f}s])...")
            raw_res, usage = client.analyze_video_with_usage(
                video_path=proxy_path,
                system_prompt=FINE_SYSTEM_PROMPT,
                user_prompt=build_fine_user_prompt(clip_dur, case["human_expected"].get("note", "")),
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
        peak_sec = float(case["source_range"]["peak_sec"])
        new_check = check_events_against_expected(
            new_events,
            case["human_expected"],
            peak_sec,
            time_tolerance_sec=time_tolerance_sec,
        )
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
                "new_matched_event": new_check["matched_event"],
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
        "results": results,
    }


def prepare_replay_manifest(
    cases_bundle_or_path: dict[str, Any] | str | Path,
    config: AppConfig,
    output_manifest: str | Path,
) -> dict[str, Any]:
    """Prepare a targeted zero-API replay manifest containing ONLY the affected bad-case windows."""
    bundle = (
        json.loads(Path(cases_bundle_or_path).read_text(encoding="utf-8"))
        if isinstance(cases_bundle_or_path, (str, Path))
        else cases_bundle_or_path
    )
    cache_dir = config.resolve_path(config.library.cache_dir) / "bad_case_replay"
    cache_dir.mkdir(parents=True, exist_ok=True)
    seen: set[tuple[str, float, float]] = set()
    tasks: list[dict[str, Any]] = []

    for case in bundle.get("cases", []):
        src = Path(case.get("source_video") or "")
        if not src.exists():
            continue
        meta = probe_video(src)
        ws, we = _case_replay_window(case, meta.duration_sec)
        key = (str(src.resolve()), ws, we)
        if key in seen:
            continue
        seen.add(key)
        v_hash = case.get("video_hash") or compute_fast_file_hash(src)
        proxy_path = cut_fine_proxy(
            video_path=src,
            meta=meta,
            start_sec=ws,
            end_sec=we,
            output_path=cache_dir / v_hash / f"replay_{int(ws)}_{int(we)}.mp4",
            cache=True,
            target_height=config.proxy.fine_height,
            target_fps=config.proxy.fine_fps,
            audio_bitrate=config.proxy.fine_audio_bitrate,
            crf=config.proxy.fine_crf,
        )
        tasks.append(
            {
                "case_id": case["case_id"],
                "video_hash": v_hash,
                "video_name": case["video_name"],
                "start_sec": ws,
                "end_sec": we,
                "proxy_path": str(proxy_path.resolve()),
                "user_prompt": build_fine_user_prompt(max(0.5, we - ws), case["human_expected"].get("note", "")),
            }
        )

    manifest = {
        "stage": "replay_fine",
        "system_prompt": FINE_SYSTEM_PROMPT,
        "schema": inlined_json_schema(FineScanResult),
        "schema_version": FINE_SCHEMA_VERSION,
        "tasks": tasks,
    }
    out = Path(output_manifest).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
