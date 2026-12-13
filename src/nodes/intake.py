"""Intake and ambiguity assessment node (runs before the interrupt node)."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_store

from src.config import MAX_CLARIFY_ROUNDS, get_llm, infer_country_code
from src.memory import get_user_preferences, save_user_preferences
from src.schemas import IntakeAssessment
from src.state import ScoutState

_INTAKE_SYSTEM_PROMPT = """You are a recruiting market research analyst checking whether a hiring request is clear enough to search job postings.

Rules for deciding ambiguity (`is_ambiguous`):
1. Set `is_ambiguous = False` when BOTH a specific job role/discipline (e.g., "Data Analyst", "Backend Python Engineer", "Product Manager") AND a specific city/metro (e.g., "Bangalore", "Austin, TX", "London") are known. Missing optional fields like seniority, remote/on-site, or currency do NOT make a request ambiguous.
2. Set `is_ambiguous = True` ONLY when:
   - The role is too generic or spans multiple unrelated fields (e.g., "Engineer", "Developer", "Analyst", "Consultant"), OR
   - The location is too broad to give actionable local market pay/demand (e.g., an entire large country or large state like "Texas" or "India" without saying statewide vs. a target city), OR
   - Both role and location are unclear.
3. If `is_ambiguous = True`, write 1 to 3 short, specific clarifying questions in `clarify_questions`.
4. If the user has ALREADY answered previous clarifying questions (`clarifications_qa` is non-empty):
   - Incorporate their answers into `normalized_role`, `normalized_location`, `inferred_seniority`, and `inferred_work_mode`.
   - If they answered vaguely (e.g., "anything", "not sure", "skip", or blank), do NOT keep asking forever: set `is_ambiguous = False`, pick sensible defaults (e.g., Software Engineer / major metro or statewide), and list those defaults clearly in `assumed_defaults`.
   - Only ask a second round if critical role/location info is still completely missing and `can_ask_more` is True.
"""


def _invoke_structured_intake(messages: list[Any]) -> IntakeAssessment:
    """Invoke Gemini structured output with one retry for malformed responses."""
    llm = get_llm(temperature=0.0).with_structured_output(IntakeAssessment)
    last_exc: Exception | None = None
    for _ in range(2):
        try:
            result = llm.invoke(messages)
            if isinstance(result, IntakeAssessment):
                return result
            return IntakeAssessment.model_validate(result)
        except Exception as exc:  # pragma: no cover - defensive retry
            last_exc = exc
    raise RuntimeError(f"Intake structured output failed: {last_exc}")


def intake_and_assess(state: ScoutState, config: RunnableConfig) -> dict[str, Any]:
    """Normalize the hiring request, assess ambiguity, and draft clarifying questions if needed."""
    clarify_count = state.get("clarify_count", 0)
    can_ask_more = clarify_count < MAX_CLARIFY_ROUNDS
    qa_history = state.get("clarifications_qa") or []
    user_id = state.get("user_id") or (config.get("configurable") or {}).get("user_id") or "default"

    try:
        store = get_store()
    except RuntimeError:
        store = None

    payload = {
        "raw_request": state.get("raw_request", ""),
        "role": state.get("role", ""),
        "location": state.get("location", ""),
        "seniority": state.get("seniority"),
        "work_mode": state.get("work_mode"),
        "currency": state.get("currency"),
        "clarifications_qa": qa_history,
        "can_ask_more": can_ask_more,
    }

    messages = [
        SystemMessage(content=_INTAKE_SYSTEM_PROMPT),
        HumanMessage(content=f"Evaluate this hiring request:\n{json.dumps(payload, indent=2)}"),
    ]

    assumptions: list[str] = []
    try:
        assessment = _invoke_structured_intake(messages)
    except Exception as exc:
        # Fail-safe fallback so malformed LLM output never crashes intake
        role = (state.get("role") or state.get("raw_request") or "Software Engineer").strip()
        location = (state.get("location") or "United States").strip()
        country_code, country_note = infer_country_code(location)
        if country_note:
            assumptions.append(country_note)
        assumptions.append(f"Intake fallback used due to LLM error: {type(exc).__name__}.")
        return {
            "role": role,
            "location": location,
            "country_code": country_code,
            "needs_clarification": False,
            "clarify_questions": [],
            "assumptions": assumptions,
            "errors": [f"Intake LLM error: {type(exc).__name__}"],
        }

    normalized_role = assessment.normalized_role.strip() or state.get("role", "").strip()
    normalized_location = assessment.normalized_location.strip() or state.get("location", "").strip()
    country_code, country_note = infer_country_code(normalized_location)
    if country_note:
        assumptions.append(country_note)

    for default_note in assessment.assumed_defaults:
        if default_note.strip():
            assumptions.append(default_note.strip())

    # Code-enforced cap: never exceed MAX_CLARIFY_ROUNDS
    needs_clarification = bool(assessment.is_ambiguous and can_ask_more)
    questions = [q.strip() for q in assessment.clarify_questions if q.strip()][:3]

    if needs_clarification and not questions:
        questions = [
            f"What specific specialization or job title do you mean by '{normalized_role}'?",
            f"Are you targeting a specific city within '{normalized_location}' or the entire region?",
        ]

    if not can_ask_more and assessment.is_ambiguous:
        needs_clarification = False
        questions = []
        assumptions.append(
            f"Reached clarification cap ({MAX_CLARIFY_ROUNDS} rounds); proceeding with "
            f"role='{normalized_role}' and location='{normalized_location}'."
        )

    resolved_seniority = assessment.inferred_seniority or state.get("seniority")
    resolved_work_mode = assessment.inferred_work_mode or state.get("work_mode")
    resolved_currency = state.get("currency")

    # Apply or persist cross-run user preferences via LangGraph Store
    saved_prefs = get_user_preferences(store, user_id)
    if not resolved_currency:
        saved_curr = (saved_prefs.get("currency_by_country") or {}).get(country_code.lower())
        if saved_curr:
            resolved_currency = saved_curr
            assumptions.append(
                f"Applied saved currency preference '{saved_curr}' for '{country_code}' from LangGraph Store."
            )
    if not resolved_work_mode and saved_prefs.get("work_mode"):
        resolved_work_mode = saved_prefs["work_mode"]
        assumptions.append(
            f"Applied saved work-mode preference '{resolved_work_mode}' from LangGraph Store."
        )

    save_user_preferences(
        store=store,
        user_id=user_id,
        country_code=country_code,
        currency=state.get("currency"),
        work_mode=state.get("work_mode"),
        persist_disk=bool((config.get("configurable") or {}).get("persist_store", True)),
    )

    return {
        "role": normalized_role,
        "location": normalized_location,
        "country_code": country_code,
        "seniority": resolved_seniority,
        "work_mode": resolved_work_mode,
        "currency": resolved_currency,
        "needs_clarification": needs_clarification,
        "clarify_questions": questions if needs_clarification else [],
        "assumptions": assumptions,
    }
