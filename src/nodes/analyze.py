"""Batch relevance filtering and skill extraction worker (dispatched via Send API)."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import get_llm
from src.schemas import BatchAnalysisResult
from src.state import BatchInputState

_BATCH_SYSTEM_PROMPT = """You are evaluating a batch of job postings for market research.
For EACH posting in the input list:
1. Return its exact `posting_id`.
2. Set `is_relevant = True` if the posting genuinely fits the target role discipline and location (or remote for that region). Set `is_relevant = False` if it is an unrelated role (e.g., Sales Manager when searching for Data Analyst, or Delivery Driver when searching for Software Engineer).
3. Extract `extracted_skills`: explicit technical tools, programming languages, frameworks, platforms, or core domain skills explicitly mentioned in the `title` or `description` snippet ONLY. Do NOT guess skills that are not written in the snippet.
"""


def _invoke_batch_llm(messages: list[Any]) -> BatchAnalysisResult:
    llm = get_llm().with_structured_output(BatchAnalysisResult)
    last_exc: Exception | None = None
    for _ in range(2):
        try:
            result = llm.invoke(messages)
            if isinstance(result, BatchAnalysisResult):
                return result
            return BatchAnalysisResult.model_validate(result)
        except Exception as exc:  # pragma: no cover - defensive retry
            last_exc = exc
    raise RuntimeError(f"Batch analysis structured output failed: {last_exc}")


def analyze_batch(state: BatchInputState) -> dict[str, Any]:
    """Evaluate one slice of postings for relevance and skills."""
    postings = state.get("postings") or []
    if not postings:
        return {"batch_results": [], "analyzed_ids": []}

    compact_items = [
        {
            "posting_id": str(p.get("id") or ""),
            "title": p.get("title", ""),
            "location": p.get("location", ""),
            "snippet": p.get("description", ""),
        }
        for p in postings
    ]

    prompt_payload = {
        "target_role": state.get("role", ""),
        "target_location": state.get("location", ""),
        "seniority": state.get("seniority"),
        "postings": compact_items,
    }

    messages = [
        SystemMessage(content=_BATCH_SYSTEM_PROMPT),
        HumanMessage(content=json.dumps(prompt_payload, indent=2)),
    ]

    errors: list[str] = []
    eval_map: dict[str, dict[str, Any]] = {}
    try:
        parsed = _invoke_batch_llm(messages)
        for ev in parsed.evaluations:
            eval_map[str(ev.posting_id)] = ev.model_dump()
    except Exception as exc:
        errors.append(
            f"Batch {state.get('batch_id', 0)} LLM analysis failed ({type(exc).__name__}); "
            "kept postings as relevant without extracted skills."
        )

    final_results: list[dict[str, Any]] = []
    analyzed_ids: list[str] = []
    for item in compact_items:
        pid = item["posting_id"]
        if pid:
            analyzed_ids.append(pid)
        if pid in eval_map:
            final_results.append(eval_map[pid])
        else:
            final_results.append(
                {
                    "posting_id": pid,
                    "is_relevant": True,
                    "relevance_reason": "Defaulted relevant after batch fallback.",
                    "extracted_skills": [],
                }
            )

    return {
        "batch_results": final_results,
        "analyzed_ids": analyzed_ids,
        "errors": errors,
    }
