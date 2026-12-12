"""Command-line interface for running the Talent Market Scout Agent."""

from __future__ import annotations

import argparse
import uuid
from pathlib import Path
from typing import Any, Optional

from langgraph.types import Command

from src.config import MAX_CONCURRENCY
from src.graph import build_graph
from src.render import render_markdown
from src.schemas import MarketBrief
from src.state import ScoutState


def build_initial_state(
    role: str,
    location: str,
    seniority: Optional[str] = None,
    work_mode: Optional[str] = None,
    currency: Optional[str] = None,
) -> ScoutState:
    """Create a complete initial ScoutState dictionary."""
    raw_parts = [role.strip(), location.strip()]
    if seniority:
        raw_parts.append(f"seniority={seniority}")
    if work_mode:
        raw_parts.append(f"work_mode={work_mode}")
    if currency:
        raw_parts.append(f"currency={currency}")

    return {
        "raw_request": ", ".join(p for p in raw_parts if p),
        "role": role.strip(),
        "location": location.strip(),
        "country_code": "us",
        "seniority": seniority,
        "work_mode": work_mode,
        "currency": currency,
        "needs_clarification": False,
        "clarify_questions": [],
        "clarify_count": 0,
        "clarifications_qa": [],
        "assumptions": [],
        "search_plan": None,
        "broaden_count": 0,
        "tool_loop_count": 0,
        "fetch_messages": [],
        "raw_postings": [],
        "batch_results": [],
        "analyzed_ids": [],
        "computed_stats": None,
        "brief": None,
        "output_paths": None,
        "errors": [],
    }


def _extract_interrupt_payload(graph: Any, config: dict[str, Any], result: dict[str, Any]) -> Any:
    """Read pending interrupt payload from invocation result or checkpoint state."""
    interrupts = result.get("__interrupt__")
    if interrupts:
        first = interrupts[0]
        return getattr(first, "value", first)

    snapshot = graph.get_state(config)
    if getattr(snapshot, "interrupts", None):
        first = snapshot.interrupts[0]
        return getattr(first, "value", first)
    return None


def run_cli() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("--role", required=True, help="Target job role (e.g. 'Data Analyst')")
    parser.add_argument("--location", required=True, help="Target location (e.g. 'Bangalore')")
    parser.add_argument("--seniority", default=None, help="Optional seniority (e.g. 'Senior')")
    parser.add_argument("--work-mode", default=None, help="Optional mode ('remote', 'hybrid', 'on-site')")
    parser.add_argument("--currency", default=None, help="Optional currency code (e.g. 'INR', 'USD')")
    parser.add_argument("--thread-id", default=None, help="Optional thread ID for checkpointing")
    args = parser.parse_args()

    thread_id = args.thread_id or f"scout-{uuid.uuid4().hex[:8]}"
    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "max_concurrency": MAX_CONCURRENCY,
    }

    graph = build_graph()
    initial_state = build_initial_state(
        role=args.role,
        location=args.location,
        seniority=args.seniority,
        work_mode=args.work_mode,
        currency=args.currency,
    )

    print(f"\n[Talent Market Scout] Thread: {thread_id}")
    print(f"Request: role='{args.role}', location='{args.location}'")

    result = graph.invoke(initial_state, config=config)

    # Human-in-the-loop pause/resume loop on the same thread_id
    while True:
        payload = _extract_interrupt_payload(graph, config, result)
        if payload is None:
            break

        print(f"\n--- Clarification Needed (Round {payload.get('round', 1)}) ---")
        for idx, question in enumerate(payload.get("questions", []), start=1):
            print(f"  {idx}. {question}")
        user_answer = input("\nYour answer (or press Enter / type 'skip' to use defaults): ").strip()
        result = graph.invoke(Command(resume=user_answer or "skip"), config=config)

    brief_dict = result.get("brief")
    paths = result.get("output_paths") or {}

    if brief_dict:
        brief = MarketBrief.model_validate(brief_dict)
        print("\n" + render_markdown(brief))
        print(f"Saved JSON    : {Path(paths.get('json', ''))}")
        print(f"Saved Markdown: {Path(paths.get('markdown', ''))}\n")
    else:
        print("\n[!] Run finished without generating a brief. Errors:", result.get("errors"))


if __name__ == "__main__":
    run_cli()
