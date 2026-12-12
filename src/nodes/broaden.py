"""Search-broadening state transition node (capped at MAX_BROADEN_RETRIES in graph edges)."""

from __future__ import annotations

from typing import Any

from src.config import MAX_BROADEN_RETRIES, MIN_POSTINGS_THRESHOLD
from src.state import ScoutState


def broaden_search(state: ScoutState) -> dict[str, Any]:
    """Increment broaden_count and log why the search is being widened."""
    next_count = state.get("broaden_count", 0) + 1
    relevant = (state.get("computed_stats") or {}).get("relevant_count", 0)

    return {
        "broaden_count": next_count,
        "assumptions": [
            f"Broadening search (retry {next_count}/{MAX_BROADEN_RETRIES}): found {relevant} "
            f"relevant posting(s), below target threshold of {MIN_POSTINGS_THRESHOLD}."
        ],
    }
