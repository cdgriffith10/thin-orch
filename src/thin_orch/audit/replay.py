"""3-Engine counterfactual replay, continuation hazard curve, and k-bucket analysis."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from thin_orch.core.models import (
    HAIKU_5_5,
    MAIN_AVG_CONTEXT_TOKENS,
    MAIN_MEDIAN_OUTPUT_PER_TURN,
    SONNET_5_5,
    ModelPricing,
    compute_token_lifetime_cost,
    resolve_pricing,
)

READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "read_file",
        "view_file",
        "read",
        "grep_search",
        "grep",
        "glob",
        "find_by_name",
        "list_dir",
        "ls",
    }
)


def is_read_only_tool_set(tool_names: list[str]) -> bool:
    """Return True if all tools in a run are non-mutating read/search/lookup operations."""
    if not tool_names:
        return True
    for name in tool_names:
        low = (name or "").strip().lower()
        if low in READ_ONLY_TOOLS:
            continue
        return False
    return True


@dataclass
class InlineRun:
    """One contiguous sequence of Main inline tool calls between resets."""

    session_id: str
    runtime: str
    model: str
    k: int
    tokens: int
    is_read_only: bool = True
    context_tokens: int = MAIN_AVG_CONTEXT_TOKENS
    output_tokens_per_turn: int = MAIN_MEDIAN_OUTPUT_PER_TURN
    ttl_gaps: int = 0


@dataclass
class SessionTrace:
    """Normalized trace of one session across any supported runtime."""

    session_id: str
    runtime: str
    model: str
    runs: list[InlineRun] = field(default_factory=list)
    subagent_count: int = 0


@dataclass
class EngineCost:
    """3-engine breakdown for an inline run."""

    engine1_upfront_write_usd: float
    engine2_prefix_reread_usd: float
    engine3_future_reads_ttl_usd: float
    total_usd: float


def compute_run_inline_cost(run: InlineRun) -> EngineCost:
    """Compute exact 3-engine lifetime cost for an inline run."""
    spec = resolve_pricing(run.model)
    lifetime = compute_token_lifetime_cost(run.tokens, spec.name, cache_ttl="1h", calibrated=True)
    extra_turns = max(0, int(run.k) - 1)
    ctx_m = max(0, int(run.context_tokens)) / 1_000_000.0
    out_m = max(0, int(run.output_tokens_per_turn)) / 1_000_000.0
    per_extra_turn = ctx_m * spec.cache_read_per_m + out_m * spec.output_per_m
    engine2 = extra_turns * per_extra_turn
    total = lifetime.upfront_write_usd + engine2 + lifetime.future_reads_and_rewrites_usd
    return EngineCost(
        engine1_upfront_write_usd=lifetime.upfront_write_usd,
        engine2_prefix_reread_usd=engine2,
        engine3_future_reads_ttl_usd=lifetime.future_reads_and_rewrites_usd,
        total_usd=total,
    )


def compute_subagent_delegated_cost(
    run: InlineRun,
    subagent_spec: ModelPricing,
    *,
    main_summary_tokens: int = 180,
) -> float:
    """Counterfactual cost when delegating `run` to `subagent_spec` instead of Main."""
    main_spec = resolve_pricing(run.model)
    cold_start = subagent_spec.subagent_cold_start_usd
    # Subagent pays its own small (~8.3K) prefix reads + writes on tool output
    extra_turns = max(0, int(run.k) - 1)
    sub_ctx_m = subagent_spec.subagent_median_context_tokens / 1_000_000.0
    sub_out_m = 320 / 1_000_000.0
    sub_turn_cost = extra_turns * (
        sub_ctx_m * subagent_spec.cache_read_per_m + sub_out_m * subagent_spec.output_per_m
    )
    sub_tool_tokens_cost = (max(0, run.tokens) / 1_000_000.0) * (
        subagent_spec.write_5m_per_m + subagent_spec.cache_read_per_m * min(run.k, 3)
    )
    # Main only absorbs a short ~180-token synthesized summary from the subagent.
    summary_cost = compute_token_lifetime_cost(
        main_summary_tokens, main_spec.name, cache_ttl="1h", calibrated=True
    ).total_usd
    return cold_start + sub_turn_cost + sub_tool_tokens_cost + summary_cost


def compute_hazard_curve(runs: list[InlineRun], max_k: int = 8) -> list[dict[str, Any]]:
    """Compute P(k+1 | k) continuation probability curve."""
    curve: list[dict[str, Any]] = []
    for k in range(1, max_k + 1):
        at_least_k = sum(1 for r in runs if r.k >= k)
        at_least_next = sum(1 for r in runs if r.k >= k + 1)
        prob = (at_least_next / at_least_k) if at_least_k > 0 else 0.0
        curve.append(
            {
                "k": k,
                "runs_at_least_k": at_least_k,
                "runs_continuing": at_least_next,
                "p_continue": round(prob, 4),
            }
        )
    return curve


def _bucket_label(k: int) -> str:
    if k <= 1:
        return "1"
    if k <= 3:
        return "2-3"
    if k <= 5:
        return "4-5"
    return "6+"


def compute_k_buckets(runs: list[InlineRun]) -> list[dict[str, Any]]:
    """Compute run count, token share, and dollar share across k buckets (1, 2-3, 4-5, 6+)."""
    order = ("1", "2-3", "4-5", "6+")
    buckets: dict[str, dict[str, Any]] = {
        b: {"bucket": b, "runs": 0, "tokens": 0, "cost_usd": 0.0} for b in order
    }
    total_runs = len(runs)
    total_tokens = 0
    total_cost = 0.0

    for r in runs:
        b = _bucket_label(r.k)
        c = compute_run_inline_cost(r).total_usd
        buckets[b]["runs"] += 1
        buckets[b]["tokens"] += max(0, r.tokens)
        buckets[b]["cost_usd"] += c
        total_tokens += max(0, r.tokens)
        total_cost += c

    out: list[dict[str, Any]] = []
    for b in order:
        row = buckets[b]
        out.append(
            {
                "bucket": b,
                "runs": row["runs"],
                "pct_runs": round((row["runs"] / total_runs * 100.0) if total_runs else 0.0, 2),
                "tokens": row["tokens"],
                "pct_tokens": round((row["tokens"] / total_tokens * 100.0) if total_tokens else 0.0, 2),
                "cost_usd": round(row["cost_usd"], 4),
                "pct_cost": round((row["cost_usd"] / total_cost * 100.0) if total_cost else 0.0, 2),
            }
        )
    return out


def run_audit(
    sessions: list[SessionTrace],
    *,
    max_inline_calls: int = 2,
    max_inline_tokens: int = 2000,
) -> dict[str, Any]:
    """Run full 3-engine counterfactual replay over parsed SessionTraces."""
    runs: list[InlineRun] = [r for s in sessions for r in s.runs if r.k > 0]
    n_sessions = len(sessions)
    n_runs = len(runs)
    total_calls = sum(r.k for r in runs)
    total_tokens = sum(max(0, r.tokens) for r in runs)
    total_subagents = sum(s.subagent_count for s in sessions)

    e1_total = 0.0
    e2_total = 0.0
    e3_total = 0.0
    baseline_total = 0.0
    bounded_sonnet_total = 0.0
    bounded_tiered_total = 0.0
    strict_sonnet_total = 0.0
    strict_tiered_total = 0.0
    kept_inline = 0
    delegated_runs = 0

    for r in runs:
        inline_cost = compute_run_inline_cost(r)
        e1_total += inline_cost.engine1_upfront_write_usd
        e2_total += inline_cost.engine2_prefix_reread_usd
        e3_total += inline_cost.engine3_future_reads_ttl_usd
        baseline_total += inline_cost.total_usd

        sonnet_cost = compute_subagent_delegated_cost(r, SONNET_5_5)
        tiered_spec = HAIKU_5_5 if r.is_read_only else SONNET_5_5
        tiered_cost = compute_subagent_delegated_cost(r, tiered_spec)

        strict_sonnet_total += sonnet_cost
        strict_tiered_total += tiered_cost

        if r.k <= max_inline_calls and r.tokens <= max_inline_tokens:
            kept_inline += 1
            bounded_sonnet_total += inline_cost.total_usd
            bounded_tiered_total += inline_cost.total_usd
        else:
            delegated_runs += 1
            bounded_sonnet_total += sonnet_cost
            bounded_tiered_total += tiered_cost

    def _policy_row(name: str, spend: float) -> dict[str, Any]:
        saved = baseline_total - spend
        pct = (saved / baseline_total * 100.0) if baseline_total > 0 else 0.0
        per_sess = (saved / n_sessions) if n_sessions > 0 else 0.0
        return {
            "policy": name,
            "total_spend_usd": round(spend, 4),
            "saved_usd": round(saved, 4),
            "saved_pct": round(pct, 2),
            "savings_per_session_usd": round(per_sess, 4),
        }

    return {
        "sessions": n_sessions,
        "inline_runs": n_runs,
        "inline_calls": total_calls,
        "inline_tokens": total_tokens,
        "subagents_observed": total_subagents,
        "thresholds": {
            "max_inline_calls": max_inline_calls,
            "max_inline_tokens": max_inline_tokens,
        },
        "bounded_split": {
            "kept_inline_runs": kept_inline,
            "delegated_runs": delegated_runs,
        },
        "engines": {
            "engine1_upfront_write_usd": round(e1_total, 4),
            "engine2_prefix_reread_usd": round(e2_total, 4),
            "engine3_future_reads_ttl_usd": round(e3_total, 4),
            "baseline_total_usd": round(baseline_total, 4),
        },
        "hazard_curve": compute_hazard_curve(runs),
        "k_buckets": compute_k_buckets(runs),
        "counterfactuals": [
            _policy_row("baseline", baseline_total),
            _policy_row("bounded_sonnet", bounded_sonnet_total),
            _policy_row("bounded_tiered", bounded_tiered_total),
            _policy_row("strict_thin_sonnet", strict_sonnet_total),
            _policy_row("strict_thin_tiered", strict_tiered_total),
        ],
    }
