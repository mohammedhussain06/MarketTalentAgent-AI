"""Graph node that runs pure-Python deterministic market statistics."""

from __future__ import annotations

from typing import Any

from src.analysis.stats import analyze_market_stats
from src.config import MAX_BROADEN_RETRIES, MIN_POSTINGS_THRESHOLD
from src.state import ScoutState


def compute_stats(state: ScoutState) -> dict[str, Any]:
    """Compute demand, pay, skills, confidence tags, and outlook deterministically."""
    raw_postings = state.get("raw_postings") or []
    batch_results = state.get("batch_results") or []
    country_code = state.get("country_code") or "us"
    currency = state.get("currency")
    broaden_count = state.get("broaden_count", 0)

    stats = analyze_market_stats(
        raw_postings=raw_postings,
        batch_results=batch_results,
        country_code=country_code,
        requested_currency=currency,
        broaden_count=broaden_count,
    )

    assumptions: list[str] = []
    if broaden_count >= MAX_BROADEN_RETRIES and stats["relevant_count"] < MIN_POSTINGS_THRESHOLD:
        assumptions.append(
            f"Reached maximum of {MAX_BROADEN_RETRIES} search-broadening retries; "
            f"proceeding with {stats['relevant_count']} relevant posting(s)."
        )

    return {
        "computed_stats": stats,
        "assumptions": assumptions,
    }
