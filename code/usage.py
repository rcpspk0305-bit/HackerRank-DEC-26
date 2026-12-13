"""Token usage and USD cost tracker with Sarvam INR-to-USD conversion."""

from __future__ import annotations

import threading
from collections import defaultdict
from pathlib import Path

from schemas import ModelCallUsage

# Fixed documented conversion rate for Sarvam INR pricing -> USD reporting.
INR_PER_USD = 85.0

# Rates in USD per 1,000,000 tokens.
# gemini-4-hydrogen: $1.50/1M input, $7.50/1M output (incl. thinking)
# gemini-4-neon: $3.00/1M input, $15.00/1M output (incl. thinking)
# gemini-decision-1: $0.10/1M input, $0.00/1M output (0 output tokens generated)
# sarvam-prism: INR 4.00/1M input (~$0.0470588/1M at 85 INR/USD), $0.00/1M output
MODEL_RATES_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-decision-1": (0.10, 0.00),
    "sarvam-prism": (4.00 / INR_PER_USD, 0.00),
    # AI Studio Free Tier & OpenRouter :free fallback models ($0.00 billed cost)
    "gemini-3.5-flash": (0.00, 0.00),
    "gemini-3.6-flash": (0.00, 0.00),
    "gemini-3.7-flash": (0.00, 0.00),
    "gemini-3.1-flash-lite": (0.00, 0.00),
    "gemini-3.1-flash-lite-preview": (0.00, 0.00),
    "gemini-3-flash-preview": (0.00, 0.00),
    "gemma-4-26b-a4b-it": (0.00, 0.00),
    "gemma-4-31b-it": (0.00, 0.00),
    "openrouter/free": (0.00, 0.00),
}

MODEL_PROVIDERS: dict[str, str] = {
    "gemini-3.8-flash": "Google GenAI",
    "gemini-3.5-flash-lite": "Google GenAI",
    "gemini-4-hydrogen": "Google GenAI",
    "gemini-4-neon": "Google GenAI",
    "gemini-decision-1": "Google GenAI (Decisions)",
    "sarvam-prism": "Sarvam AI (Decisions)",
    "openrouter/free": "OpenRouter (Free)",
}


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    thinking_tokens: int = 0,
    provider: str | None = None,
) -> float:
    if provider == "Google GenAI (Free Tier)" or model.endswith(":free") or model == "openrouter/free":
        return 0.0
    in_rate, out_rate = MODEL_RATES_USD_PER_1M.get(model, (0.0, 0.0))
    billable_out = output_tokens + thinking_tokens
    return (input_tokens * in_rate + billable_out * out_rate) / 1_000_000.0


class UsageTracker:
    """Thread-safe aggregator for model calls, tokens, and estimated USD cost."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._calls: list[ModelCallUsage] = []

    def record(self, call: ModelCallUsage) -> ModelCallUsage:
        if call.cost_usd == 0.0 and (call.input_tokens or call.output_tokens or call.thinking_tokens):
            call = call.model_copy(
                update={
                    "cost_usd": estimate_cost_usd(
                        call.model,
                        call.input_tokens,
                        call.output_tokens,
                        call.thinking_tokens,
                        provider=call.provider,
                    )
                }
            )
        with self._lock:
            self._calls.append(call)
        return call

    def snapshot(self) -> list[ModelCallUsage]:
        with self._lock:
            return list(self._calls)

    def totals(self) -> dict[str, float | int]:
        calls = self.snapshot()
        in_tok = sum(c.input_tokens for c in calls)
        out_tok = sum(c.output_tokens + c.thinking_tokens for c in calls)
        cost = sum(c.cost_usd for c in calls)
        return {
            "calls": len(calls),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "cost_usd": cost,
        }

    def by_model_summary(self) -> dict[tuple[str, str], dict[str, float | int]]:
        by_model: dict[tuple[str, str], dict[str, float | int]] = defaultdict(
            lambda: {"calls": 0, "in": 0, "cached": 0, "out": 0, "think": 0, "latency_ms": 0.0, "cost": 0.0}
        )
        for c in self.snapshot():
            row = by_model[(c.provider or MODEL_PROVIDERS.get(c.model, "unknown"), c.model)]
            row["calls"] += 1
            row["in"] += c.input_tokens
            row["cached"] += c.cached_input_tokens
            row["out"] += c.output_tokens
            row["think"] += c.thinking_tokens
            row["latency_ms"] += c.latency_ms
            row["cost"] += c.cost_usd
        return dict(by_model)

    def write_report(self, path: Path, num_requests: int, run_label: str = "Full Run") -> None:
        by_model = self.by_model_summary()

        t = self.totals()
        denom = max(num_requests, 1)
        avg_tokens = t["total_tokens"] / denom
        avg_cost = t["cost_usd"] / denom

        lines = [
            f"# Token Usage and Cost Analysis ({run_label})",
            "",
            f"- **Requests processed:** {num_requests}",
            f"- **Total model calls:** {t['calls']}",
            f"- **Total input tokens:** {t['input_tokens']:,}",
            f"- **Total output tokens (incl. thinking):** {t['output_tokens']:,}",
            f"- **Total tokens:** {t['total_tokens']:,}",
            f"- **Average tokens per request:** {avg_tokens:,.1f}",
            f"- **Estimated total cost (USD):** ${t['cost_usd']:.6f}",
            f"- **Estimated cost per request (USD):** ${avg_cost:.6f}",
            "",
            "## Pricing Assumptions",
            "",
            f"- `sarvam-prism`: INR 4.00 / 1M input tokens, INR 0 / 1M output tokens (converted at fixed 1 USD = {INR_PER_USD:.2f} INR -> ${4.0 / INR_PER_USD:.6f} / 1M input tokens).",
            "- `gemini-3.8-flash` (Paid): $0.75 / 1M input tokens, $3.75 / 1M output tokens (incl. thinking).",
            "- `gemini-3.5-flash-lite` (Paid): $0.30 / 1M input tokens, $2.50 / 1M output tokens (incl. thinking).",
            "- `OpenRouter (:free)` (`meta/muse-ember-1.1:free`, `nvidia/nemotron-3.5-super-vl:free`, `nvidia/nemotron-3-ultra-550b-a55b:free`, `google/gemma-4-31b-it:free`, `openrouter/free`): $0.00 / 1M input and output tokens.",
            "- `Google GenAI (Free Tier)` (prior cached/free-tier calls): $0.00 / 1M input and output tokens.",
            "",
            "## Per-Model Breakdown",
            "",
            "| Provider | Model | Calls | Input Tokens | Cached Input Tokens | Output Tokens | Thinking Tokens | Total Tokens | Avg Latency (ms) | Total Latency (s) | Cost (USD) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for (provider, model), stats in sorted(by_model.items()):
            tot = int(stats["in"]) + int(stats["out"]) + int(stats["think"])
            avg_lat = float(stats["latency_ms"]) / max(int(stats["calls"]), 1)
            tot_lat_s = float(stats["latency_ms"]) / 1000.0
            lines.append(
                f"| {provider} | `{model}` | {stats['calls']} | {stats['in']:,} | {stats['cached']:,} | {stats['out']:,} | {stats['think']:,} | {tot:,} | {avg_lat:,.1f} | {tot_lat_s:,.2f} | ${stats['cost']:.6f} |"
            )

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
