"""Search planning node that drafts title variants, location, and date range."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import get_llm, infer_country_code
from src.schemas import SearchPlan
from src.state import ScoutState

_PLAN_SYSTEM_PROMPT = """You are planning a job-market search on the Adzuna Jobs API.
Return a clean SearchPlan:
- `title_variants`: 1 to 3 realistic job title queries (for example, ["Data Analyst", "Business Data Analyst"]). Keep titles concise so Adzuna keyword matching works well.
- `location`: city, state, or region string for Adzuna's `where` parameter.
- `country_code`: 2-letter Adzuna country code ('in', 'us', 'gb', 'ca', 'au', 'de', 'sg').
- `max_days_old`: 30 by default; use 60 or 90 if `broaden_count` > 0.
- `target_count`: target postings (typically 50 to 150).
If `broaden_count` > 0, widen the search using broader title variants, wider geography, or a longer `max_days_old`.
"""


def _invoke_structured_plan(messages: list[Any]) -> SearchPlan:
    llm = get_llm(temperature=0.0).with_structured_output(SearchPlan)
    last_exc: Exception | None = None
    for _ in range(2):
        try:
            result = llm.invoke(messages)
            if isinstance(result, SearchPlan):
                return result
            return SearchPlan.model_validate(result)
        except Exception as exc:  # pragma: no cover - defensive retry
            last_exc = exc
    raise RuntimeError(f"SearchPlan structured output failed: {last_exc}")


def build_fetch_messages(plan_dict: dict[str, Any]) -> list[Any]:
    """Build fresh system/human messages for fetch_agent from a SearchPlan dictionary."""
    fetch_instruction = (
        "Use the `search_adzuna_jobs` tool to fetch real postings for this search plan.\n"
        f"Search plan: {json.dumps(plan_dict)}\n"
        "Call `search_adzuna_jobs` with the planned title variant(s), location, country_code, and max_days_old "
        "(start with page=1; fetch additional pages or variants only if needed up to target_count). "
        "Once you have fetched enough results or hit empty/error responses, stop calling tools and summarize."
    )
    return [
        SystemMessage(
            content=(
                "You execute job searches using `search_adzuna_jobs`. "
                "Choose clean `what`, `where`, `country_code`, `max_days_old`, and `page` arguments."
            )
        ),
        HumanMessage(content=fetch_instruction),
    ]


def plan_search(state: ScoutState) -> dict[str, Any]:
    """Draft (or broaden) the Adzuna search plan and initialize fetch messages."""
    role = state.get("role", "").strip()
    location = state.get("location", "").strip()
    country_code = state.get("country_code") or infer_country_code(location)[0]
    broaden_count = state.get("broaden_count", 0)

    context = {
        "role": role,
        "location": location,
        "country_code": country_code,
        "seniority": state.get("seniority"),
        "work_mode": state.get("work_mode"),
        "broaden_count": broaden_count,
    }

    messages = [
        SystemMessage(content=_PLAN_SYSTEM_PROMPT),
        HumanMessage(content=f"Draft a SearchPlan for:\n{json.dumps(context, indent=2)}"),
    ]

    errors: list[str] = []
    try:
        plan = _invoke_structured_plan(messages)
        plan_dict = plan.model_dump()
    except Exception as exc:
        errors.append(f"Plan fallback used: {type(exc).__name__}")
        plan_dict = {
            "title_variants": [role] if role else ["Data Analyst"],
            "location": location,
            "country_code": country_code,
            "max_days_old": 30 if broaden_count == 0 else 60,
            "target_count": 50,
        }

    # Ensure country_code stays consistent with our deterministic map if invalid
    inferred_cc, _ = infer_country_code(plan_dict.get("location") or location)
    if len(str(plan_dict.get("country_code", ""))) != 2:
        plan_dict["country_code"] = inferred_cc

    return {
        "search_plan": plan_dict,
        "tool_loop_count": 0,
        "fetch_messages": build_fetch_messages(plan_dict),
        "errors": errors,
    }
