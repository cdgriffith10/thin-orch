"""JSON and Markdown report formatters for `thin-orch audit`."""
from __future__ import annotations

import json
from typing import Any


def format_json(summary: dict[str, Any]) -> str:
    return json.dumps(summary, indent=2) + "\n"


def format_markdown(summary: dict[str, Any]) -> str:
    eng = summary.get("engines", {})
    thresh = summary.get("thresholds", {})
    split = summary.get("bounded_split", {})
    lines = [
        "# thin-orch Audit & 3-Engine Counterfactual Replay",
        "",
        (
            f"- **Dataset:** {summary.get('sessions', 0)} sessions | "
            f"{summary.get('inline_runs', 0)} inline runs | "
            f"{summary.get('inline_calls', 0)} inline calls | "
            f"{summary.get('inline_tokens', 0):,} inline tokens | "
            f"{summary.get('subagents_observed', 0)} subagents"
        ),
        (
            f"- **Bounded Gate (`k <= {thresh.get('max_inline_calls', 2)}`, "
            f"`S <= {thresh.get('max_inline_tokens', 2000):,}` tok):** "
            f"{split.get('kept_inline_runs', 0)} kept inline, "
            f"{split.get('delegated_runs', 0)} delegated"
        ),
        "",
        "## 3-Engine Baseline Cost Breakdown",
        "",
        "| Engine | Cost (USD) |",
        "| --- | ---: |",
        f"| Engine 1: Upfront 1h Cache Write | ${eng.get('engine1_upfront_write_usd', 0.0):,.4f} |",
        f"| Engine 2: (k - 1) Prefix Re-Read + Output Tax | ${eng.get('engine2_prefix_reread_usd', 0.0):,.4f} |",
        f"| Engine 3: Future Reads + >60m TTL Rewrites | ${eng.get('engine3_future_reads_ttl_usd', 0.0):,.4f} |",
        f"| **Total Baseline Inline Spend** | **${eng.get('baseline_total_usd', 0.0):,.4f}** |",
        "",
        "## Counterfactual Policy Replay",
        "",
        "| Policy | Total Spend | Saved | Saved % | Savings / Session |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summary.get("counterfactuals", []):
        lines.append(
            f"| {row['policy']} | ${row['total_spend_usd']:,.4f} | "
            f"${row['saved_usd']:,.4f} | {row['saved_pct']:.2f}% | "
            f"${row['savings_per_session_usd']:,.4f} |"
        )

    lines += [
        "",
        "## Run-Length Buckets (`k`-Share)",
        "",
        "| Run Length | Runs | % Runs | Tokens | % Tokens | Cost | % Dollars |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b in summary.get("k_buckets", []):
        lines.append(
            f"| k = {b['bucket']} | {b['runs']} | {b['pct_runs']:.1f}% | "
            f"{b['tokens']:,} | {b['pct_tokens']:.1f}% | "
            f"${b['cost_usd']:,.4f} | {b['pct_cost']:.1f}% |"
        )

    lines += [
        "",
        "## Continuation Hazard Curve `P(k+1 | k)`",
        "",
        "| Depth k | Runs >= k | Continuing >= k+1 | P(k+1 | k) |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for h in summary.get("hazard_curve", []):
        if h["runs_at_least_k"] == 0:
            continue
        lines.append(
            f"| {h['k']} | {h['runs_at_least_k']} | {h['runs_continuing']} | "
            f"{h['p_continue'] * 100:.1f}% |"
        )

    return "\n".join(lines) + "\n"
