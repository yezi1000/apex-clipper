"""Shared candidate interval data structure and padding/merging logic."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MergedInterval:
    start_sec: float
    end_sec: float
    briefs: list[str]
    max_priority: str = "medium"

    @property
    def hint(self) -> str:
        seen: list[str] = []
        for b in self.briefs:
            b = b.strip()
            if b and b not in seen:
                seen.append(b)
        return "；".join(seen[:3])


_PRIORITY_RANK = {"low": 1, "medium": 2, "high": 3}


def merge_candidate_intervals(
    raw_intervals: list[tuple[float, float, str, str]],
    *,
    video_duration_sec: float,
    pad_before: float = 5.0,
    pad_after: float = 4.0,
    merge_gap: float = 10.0,
    max_interval_sec: float = 75.0,
) -> list[MergedInterval]:
    """Pad, clamp, merge nearby Stage 1 intervals, and split any oversized interval cleanly."""
    if not raw_intervals:
        return []

    padded: list[MergedInterval] = []
    for start, end, brief, priority in raw_intervals:
        if end < start:
            start, end = end, start
        s = max(0.0, min(video_duration_sec - 1.0, start - pad_before))
        e = max(s + 1.0, min(video_duration_sec, end + pad_after))
        padded.append(MergedInterval(start_sec=s, end_sec=e, briefs=[brief], max_priority=priority))

    padded.sort(key=lambda x: x.start_sec)
    merged: list[MergedInterval] = [padded[0]]
    for item in padded[1:]:
        prev = merged[-1]
        can_merge = item.start_sec <= prev.end_sec + merge_gap
        within_limit = (max(prev.end_sec, item.end_sec) - prev.start_sec) <= max_interval_sec
        if can_merge and within_limit:
            prev.end_sec = max(prev.end_sec, item.end_sec)
            prev.briefs.extend(item.briefs)
            if _PRIORITY_RANK.get(item.max_priority, 2) > _PRIORITY_RANK.get(prev.max_priority, 2):
                prev.max_priority = item.max_priority
        else:
            merged.append(item)

    # Split any single oversized interval into overlapped sub-windows so Stage 2 stays sharp
    final_list: list[MergedInterval] = []
    for seg in merged:
        span = seg.end_sec - seg.start_sec
        if span <= max_interval_sec:
            final_list.append(seg)
            continue
        step = max(25.0, max_interval_sec - 10.0)
        t = seg.start_sec
        while t < seg.end_sec:
            sub_end = min(seg.end_sec, t + max_interval_sec)
            final_list.append(
                MergedInterval(
                    start_sec=t,
                    end_sec=sub_end,
                    briefs=list(seg.briefs),
                    max_priority=seg.max_priority,
                )
            )
            if sub_end >= seg.end_sec:
                break
            t += step

    return final_list
