"""Human-in-the-loop clarification pause node.

Design rule: this node ONLY calls interrupt() once and records the returned answer.
Questions are generated earlier in intake_and_assess because LangGraph re-runs a
resumed node from the top.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from src.state import ScoutState


def clarify_human(state: ScoutState) -> dict[str, Any]:
    """Pause execution to collect user answers to 1-3 clarifying questions."""
    questions = state.get("clarify_questions") or []
    current_round = state.get("clarify_count", 0) + 1

    answer = interrupt(
        {
            "type": "clarify",
            "round": current_round,
            "questions": questions,
            "prompt": "Please answer the clarifying question(s) above (or type 'skip' to use defaults):",
        }
    )

    clean_answer = str(answer).strip() if answer is not None else ""
    return {
        "clarifications_qa": [
            {
                "round": current_round,
                "questions": questions,
                "answer": clean_answer or "(no answer provided)",
            }
        ],
        "clarify_count": current_round,
    }
