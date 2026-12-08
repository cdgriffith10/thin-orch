"""Verified pricing tables, tier mappings, and 3-engine token lifetime cost math."""
from __future__ import annotations

from dataclasses import dataclass

# Empirical Main-session constants from 131-session / 40,053-call telemetry audit.
MAIN_AVG_CONTEXT_TOKENS = 66_208
MAIN_MEDIAN_CONTEXT_TOKENS = 65_998
MAIN_MEDIAN_OUTPUT_PER_TURN = 659
MEAN_FUTURE_READS = 16.66
MEDIAN_FUTURE_READS = 14
EXPECTED_TTL_REWRITES = 0.264


@dataclass(frozen=True)
class ModelPricing:
    """Per-million-token ($/M) pricing and empirical Main lifetime cost rate."""

    name: str
    tier: str  # "fast" | "mid" | "high"
    input_per_m: float
    output_per_m: float
    cache_read_per_m: float
    write_5m_per_m: float
    write_1h_per_m: float
    empirical_lifetime_per_m: float | None = None
    subagent_cold_start_usd: float = 0.0169
    subagent_median_context_tokens: int = 8400
    subagent_median_wait_sec: float = 20.0

    def lifetime_rate_per_m(self, *, cache_ttl: str = "1h", calibrated: bool = True) -> float:
        """Total realized $/M cost of inserting tokens into Main's prompt prefix."""
        upfront = self.write_1h_per_m if cache_ttl == "1h" else self.write_5m_per_m
        if calibrated and cache_ttl == "1h" and self.empirical_lifetime_per_m is not None:
            return self.empirical_lifetime_per_m
        return (
            upfront
            + MEAN_FUTURE_READS * self.cache_read_per_m
            + EXPECTED_TTL_REWRITES * upfront
        )


FABLE_5_2 = ModelPricing(
    name="Fable-5.2",
    tier="high",
    input_per_m=8.00,
    output_per_m=40.00,
    cache_read_per_m=0.20,
    write_5m_per_m=10.00,
    write_1h_per_m=16.00,
    empirical_lifetime_per_m=26.59,
    subagent_cold_start_usd=0.0550,
    subagent_median_context_tokens=8619,
    subagent_median_wait_sec=24.0,
)

OPUS_5_5 = ModelPricing(
    name="Opus-5.5",
    tier="high",
    input_per_m=4.00,
    output_per_m=20.00,
    cache_read_per_m=0.20,
    write_5m_per_m=5.00,
    write_1h_per_m=8.00,
    empirical_lifetime_per_m=13.78,
    subagent_cold_start_usd=0.0344,
    subagent_median_context_tokens=8619,
    subagent_median_wait_sec=24.0,
)

SONNET_5_5 = ModelPricing(
    name="Sonnet-5.5",
    tier="mid",
    input_per_m=2.00,
    output_per_m=10.00,
    cache_read_per_m=0.10,
    write_5m_per_m=2.50,
    write_1h_per_m=4.00,
    empirical_lifetime_per_m=None,
    subagent_cold_start_usd=0.0169,
    subagent_median_context_tokens=8400,
    subagent_median_wait_sec=21.9,
)

HAIKU_5_5 = ModelPricing(
    name="Haiku-5-5",
    tier="fast",
    input_per_m=0.10,
    output_per_m=0.50,
    cache_read_per_m=0.01,
    write_5m_per_m=0.125,
    write_1h_per_m=0.20,
    empirical_lifetime_per_m=None,
    subagent_cold_start_usd=0.00087,
    subagent_median_context_tokens=8265,
    subagent_median_wait_sec=17.6,
)

PRICING_CATALOG: dict[str, ModelPricing] = {
    "fable": FABLE_5_2,
    "fable-5.2": FABLE_5_2,
    "opus": OPUS_5_5,
    "opus-5.5": OPUS_5_5,
    "claude-opus": OPUS_5_5,
    "inherit": OPUS_5_5,
    "pro": OPUS_5_5,
    "gpt-5.6-terra": OPUS_5_5,
    "sonnet": SONNET_5_5,
    "sonnet-5.5": SONNET_5_5,
    "claude-sonnet": SONNET_5_5,
    "flash": SONNET_5_5,
    "gpt-5.6-sol": SONNET_5_5,
    "haiku": HAIKU_5_5,
    "haiku-5-5": HAIKU_5_5,
    "haiku-5.5": HAIKU_5_5,
    "claude-haiku": HAIKU_5_5,
    "flash_lite": HAIKU_5_5,
    "flash-lite": HAIKU_5_5,
    "gpt-5.4-mini": HAIKU_5_5,
}

TIER_RANK: dict[str, int] = {"fast": 1, "mid": 2, "high": 3}

MODEL_TIER_ALIASES: dict[str, str] = {
    "haiku": "fast",
    "haiku-5-5": "fast",
    "haiku-5.5": "fast",
    "flash_lite": "fast",
    "flash-lite": "fast",
    "gpt-5.4-mini": "fast",
    "mini": "fast",
    "sonnet": "mid",
    "sonnet-5.5": "mid",
    "flash": "mid",
    "gpt-5.6-sol": "mid",
    "opus": "high",
    "opus-5.5": "high",
    "fable": "high",
    "fable-5.2": "high",
    "inherit": "high",
    "pro": "high",
    "gpt-5.6-terra": "high",
}


def resolve_pricing(model_name: str | None) -> ModelPricing:
    """Map a raw model identifier from any runtime to its ModelPricing spec."""
    raw = (model_name or "").strip().lower()
    if not raw:
        return OPUS_5_5
    if raw in PRICING_CATALOG:
        return PRICING_CATALOG[raw]
    for needle, spec in (
        ("fable", FABLE_5_2),
        ("haiku", HAIKU_5_5),
        ("flash_lite", HAIKU_5_5),
        ("flash-lite", HAIKU_5_5),
        ("5.4-mini", HAIKU_5_5),
        ("sonnet", SONNET_5_5),
        ("flash", SONNET_5_5),
        ("5.6-sol", SONNET_5_5),
        ("opus", OPUS_5_5),
        ("5.6-terra", OPUS_5_5),
        ("inherit", OPUS_5_5),
    ):
        if needle in raw:
            return spec
    return OPUS_5_5


def infer_model_tier(model_name: str | None) -> str | None:
    """Return 'fast', 'mid', or 'high' for known model identifiers, or None."""
    raw = (model_name or "").strip().lower()
    if not raw:
        return None
    if raw in MODEL_TIER_ALIASES:
        return MODEL_TIER_ALIASES[raw]
    for needle, tier in (
        ("haiku", "fast"),
        ("flash_lite", "fast"),
        ("flash-lite", "fast"),
        ("mini", "fast"),
        ("sonnet", "mid"),
        ("flash", "mid"),
        ("sol", "mid"),
        ("opus", "high"),
        ("fable", "high"),
        ("terra", "high"),
        ("inherit", "high"),
        ("pro", "high"),
    ):
        if needle in raw:
            return tier
    return None


@dataclass(frozen=True)
class TokenLifetimeBreakdown:
    """Breakdown of Engine 1 upfront cache write + Engine 3 future reads & TTL rewrites."""

    tokens: int
    model: str
    upfront_write_usd: float
    future_reads_and_rewrites_usd: float
    total_usd: float


def compute_token_lifetime_cost(
    tokens: int,
    model_name: str | None = "opus",
    *,
    cache_ttl: str = "1h",
    calibrated: bool = True,
) -> TokenLifetimeBreakdown:
    """Compute Engine 1 + Engine 3 lifetime cost of adding `tokens` to Main's prefix.

    Example: 5,000 tokens on Opus-5.5 = $0.0400 upfront + $0.0289 future = $0.0689.
             5,000 tokens on Fable-5.2 = $0.0800 upfront + $0.05295 future = $0.13295.
    """
    spec = resolve_pricing(model_name)
    m_tokens = max(0, int(tokens)) / 1_000_000.0
    upfront_rate = spec.write_1h_per_m if cache_ttl == "1h" else spec.write_5m_per_m
    total_rate = spec.lifetime_rate_per_m(cache_ttl=cache_ttl, calibrated=calibrated)
    upfront = m_tokens * upfront_rate
    total = m_tokens * total_rate
    future = max(0.0, total - upfront)
    return TokenLifetimeBreakdown(
        tokens=max(0, int(tokens)),
        model=spec.name,
        upfront_write_usd=upfront,
        future_reads_and_rewrites_usd=future,
        total_usd=total,
    )
