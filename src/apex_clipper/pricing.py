"""Gemini API token usage extraction and USD/CNY cost calculation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# Standard Paid Tier pricing (USD per 1,000,000 tokens)
# Output pricing also applies to thinking/thought tokens.
MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gemini-3.5-flash-lite": {"input": 0.30, "cached": 0.03, "output": 2.50},
    "gemini-3.1-flash-lite": {"input": 0.25, "cached": 0.025, "output": 1.50},
    "gemini-4-hydrogen": {"input": 1.50, "cached": 0.075, "output": 7.50},
    "gemini-4-argon": {"input": 2.00, "cached": 0.20, "output": 12.00},
    "gemini-4-neon": {"input": 2.50, "cached": 0.25, "output": 15.00},
    "gemini-4-carbon": {"input": 3.00, "cached": 0.30, "output": 18.00},
    "gemini-3.8-flash": {"input": 1.00, "cached": 0.10, "output": 5.00},
    "gemini-3.6-flash": {"input": 0.75, "cached": 0.075, "output": 4.00},
}

SERVICE_TIER_MULTIPLIER: dict[str, float] = {
    "standard": 1.0,
    "flex": 0.5,       # Official Flex tier: 50% off Standard
    "priority": 1.8,   # Official Priority tier: 1.8x Standard
    "deferred": 0.5,
}


def get_model_pricing(model: str, service_tier: str = "standard") -> dict[str, float]:
    key = model.strip().lower()
    base = MODEL_PRICING_PER_1M.get(key)
    if base is None:
        for name, rates in MODEL_PRICING_PER_1M.items():
            if key.startswith(name):
                base = rates
                break
    if base is None:
        base = MODEL_PRICING_PER_1M["gemini-4-hydrogen"]

    mult = SERVICE_TIER_MULTIPLIER.get(service_tier.strip().lower(), 1.0)
    return {k: v * mult for k, v in base.items()}


@dataclass
class TokenUsage:
    model: str
    service_tier: str = "standard"
    input_tokens: int = 0
    cached_tokens: int = 0
    tool_use_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    cost_cny: float = 0.0

    @classmethod
    def from_interaction_usage(
        cls,
        model: str,
        usage_obj: Any,
        *,
        service_tier: str = "standard",
        usd_to_cny: float = 7.25,
    ) -> "TokenUsage":
        if usage_obj is None:
            return cls(model=model, service_tier=service_tier)

        def _get(attr: str) -> int:
            val = getattr(usage_obj, attr, None)
            if val is None and isinstance(usage_obj, dict):
                val = usage_obj.get(attr)
            return int(val or 0)

        inp = _get("total_input_tokens")
        cached = _get("total_cached_tokens")
        tool_use = _get("total_tool_use_tokens")
        out = _get("total_output_tokens")
        thought = _get("total_thought_tokens")
        total = _get("total_tokens") or (inp + tool_use + out + thought)

        rates = get_model_pricing(model, service_tier=service_tier)
        uncached_in = max(0, inp - cached) + tool_use
        billed_out = out + thought

        cost_usd = (
            (uncached_in / 1_000_000.0) * rates["input"]
            + (cached / 1_000_000.0) * rates["cached"]
            + (billed_out / 1_000_000.0) * rates["output"]
        )
        return cls(
            model=model,
            service_tier=service_tier,
            input_tokens=inp,
            cached_tokens=cached,
            tool_use_tokens=tool_use,
            output_tokens=out,
            thought_tokens=thought,
            total_tokens=total,
            cost_usd=round(cost_usd, 6),
            cost_cny=round(cost_usd * usd_to_cny, 4),
        )

    def short_str(self) -> str:
        in_k = (self.input_tokens + self.tool_use_tokens) / 1000.0
        out_k = (self.output_tokens + self.thought_tokens) / 1000.0
        tier_note = f"/{self.service_tier}" if self.service_tier != "standard" else ""
        return f"in={in_k:.1f}K, out+think={out_k:.1f}K{tier_note}, ${self.cost_usd:.4f} (¥{self.cost_cny:.2f})"


@dataclass
class UsageAccumulator:
    usd_to_cny: float = 7.25
    calls: list[tuple[str, TokenUsage]] = field(default_factory=list)

    def add(self, stage: str, usage: TokenUsage) -> None:
        self.calls.append((stage, usage))

    @property
    def total_input_tokens(self) -> int:
        return sum(u.input_tokens + u.tool_use_tokens for _, u in self.calls)

    @property
    def total_output_tokens(self) -> int:
        return sum(u.output_tokens + u.thought_tokens for _, u in self.calls)

    @property
    def total_tokens(self) -> int:
        return sum(u.total_tokens for _, u in self.calls)

    @property
    def total_cost_usd(self) -> float:
        return round(sum(u.cost_usd for _, u in self.calls), 6)

    @property
    def total_cost_cny(self) -> float:
        return round(self.total_cost_usd * self.usd_to_cny, 4)

    def by_stage(self) -> dict[str, dict[str, Any]]:
        grouped: dict[str, dict[str, Any]] = {}
        for stage, u in self.calls:
            g = grouped.setdefault(
                stage,
                {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "cost_cny": 0.0},
            )
            g["calls"] += 1
            g["input_tokens"] += u.input_tokens + u.tool_use_tokens
            g["output_tokens"] += u.output_tokens + u.thought_tokens
            g["cost_usd"] = round(g["cost_usd"] + u.cost_usd, 6)
            g["cost_cny"] = round(g["cost_usd"] * self.usd_to_cny, 4)
        return grouped
