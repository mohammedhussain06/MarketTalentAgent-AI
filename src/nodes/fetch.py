"""Adzuna tool-calling nodes and posting deduplication."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from src.config import MAX_PAGES_PER_FETCH, get_llm
from src.state import ScoutState
from src.tools.adzuna import get_cached_postings, search_adzuna_jobs


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip().lower())


def fetch_agent(state: ScoutState) -> dict[str, Any]:
    """Let Gemini decide which search_adzuna_jobs calls to make next."""
    llm_with_tools = get_llm(temperature=0.0).bind_tools([search_adzuna_jobs])
    messages = list(state.get("fetch_messages") or [])
    loop_count = state.get("tool_loop_count", 0)

    try:
        ai_msg = llm_with_tools.invoke(messages)
    except Exception as exc:
        fallback_msg = AIMessage(content=f"Stopping fetch due to LLM error: {type(exc).__name__}")
        return {
            "fetch_messages": messages + [fallback_msg],
            "tool_loop_count": loop_count + 1,
            "errors": [f"Fetch agent LLM error: {type(exc).__name__}"],
        }

    return {
        "fetch_messages": messages + [ai_msg],
        "tool_loop_count": loop_count + 1,
    }


def fetch_tools(state: ScoutState) -> dict[str, Any]:
    """Execute tool calls emitted by fetch_agent and store fetched postings in state."""
    messages = list(state.get("fetch_messages") or [])
    if not messages:
        return {}

    last_msg = messages[-1]
    tool_calls = getattr(last_msg, "tool_calls", None) or []

    collected_postings = list(state.get("raw_postings") or [])
    new_tool_messages: list[ToolMessage] = []
    errors: list[str] = []

    for tc in tool_calls[:MAX_PAGES_PER_FETCH]:
        tool_name = tc.get("name")
        args = dict(tc.get("args") or {})
        tool_call_id = tc.get("id") or "call_adzuna"

        if tool_name != search_adzuna_jobs.name:
            err_payload = json.dumps({"error": f"Unknown tool: {tool_name}"})
            new_tool_messages.append(ToolMessage(content=err_payload, tool_call_id=tool_call_id))
            errors.append(f"Model requested unknown tool '{tool_name}'.")
            continue

        # Clamp page cap in code so the model cannot request arbitrary deep pages
        if int(args.get("page", 1)) > MAX_PAGES_PER_FETCH:
            args["page"] = MAX_PAGES_PER_FETCH

        raw_result = search_adzuna_jobs.invoke(args)
        try:
            summary = json.loads(raw_result) if isinstance(raw_result, str) else dict(raw_result)
        except (TypeError, ValueError):
            summary = {"error": "Malformed tool output", "fetched_count": 0}

        cache_key = summary.get("cache_key")
        if cache_key:
            collected_postings.extend(get_cached_postings(cache_key))

        if summary.get("error"):
            errors.append(str(summary["error"]))

        new_tool_messages.append(
            ToolMessage(
                content=raw_result if isinstance(raw_result, str) else json.dumps(summary),
                tool_call_id=tool_call_id,
            )
        )

    return {
        "fetch_messages": messages + new_tool_messages,
        "raw_postings": collected_postings,
        "errors": errors,
    }


def dedupe_postings(state: ScoutState) -> dict[str, Any]:
    """Deduplicate postings by Adzuna ID, then by normalized (title, company, location)."""
    seen_ids: set[str] = set()
    seen_fingerprints: set[tuple[str, str, str]] = set()
    unique_postings: list[dict[str, Any]] = []

    for posting in state.get("raw_postings") or []:
        posting_id = str(posting.get("id") or "").strip()
        if posting_id and posting_id in seen_ids:
            continue

        fingerprint = (
            _normalize_text(posting.get("title", "")),
            _normalize_text(posting.get("company", "")),
            _normalize_text(posting.get("location", "")),
        )
        if fingerprint in seen_fingerprints:
            continue

        if posting_id:
            seen_ids.add(posting_id)
        seen_fingerprints.add(fingerprint)
        unique_postings.append(posting)

    return {"raw_postings": unique_postings}
