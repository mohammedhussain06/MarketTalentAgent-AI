"""LangGraph StateGraph assembly for Talent Market Scout (complete pipeline)."""

from __future__ import annotations

from typing import Any, Literal, Optional, Union

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from src.config import (
    BATCH_SIZE,
    MAX_BROADEN_RETRIES,
    MAX_CLARIFY_ROUNDS,
    MAX_TOOL_LOOPS,
    MIN_POSTINGS_THRESHOLD,
)
from src.memory import create_preference_store
from src.nodes.analyze import analyze_batch
from src.nodes.brief import write_brief
from src.nodes.broaden import broaden_search
from src.nodes.clarify import clarify_human
from src.nodes.fetch import dedupe_postings, fetch_agent, fetch_tools
from src.nodes.intake import intake_and_assess
from src.nodes.plan import plan_search
from src.nodes.plan_review import review_search_plan
from src.nodes.stats import compute_stats
from src.state import ScoutState


def route_after_intake(state: ScoutState) -> Literal["clarify_human", "plan_search"]:
    """Route to human clarification pause if ambiguous and under retry cap; else plan search."""
    if state.get("needs_clarification") and state.get("clarify_count", 0) < MAX_CLARIFY_ROUNDS:
        return "clarify_human"
    return "plan_search"


def route_after_plan(state: ScoutState) -> Literal["review_search_plan", "fetch_agent"]:
    """Pause for optional human approval/editing of the initial SearchPlan if enabled."""
    if state.get("review_plan") and state.get("broaden_count", 0) == 0:
        return "review_search_plan"
    return "fetch_agent"


def route_fetch_tools(state: ScoutState) -> Literal["fetch_tools", "dedupe_postings"]:
    """Continue bounded tool-calling loop if model requested tools and loop cap not reached."""
    messages = state.get("fetch_messages") or []
    loop_count = state.get("tool_loop_count", 0)
    if messages and loop_count < MAX_TOOL_LOOPS:
        last_msg = messages[-1]
        if getattr(last_msg, "tool_calls", None):
            return "fetch_tools"
    return "dedupe_postings"


def dispatch_batches(state: ScoutState) -> Union[list[Send], str]:
    """Fan out unanalyzed postings to parallel analyze_batch workers via Send API."""
    analyzed = set(state.get("analyzed_ids") or [])
    unanalyzed = [
        p for p in (state.get("raw_postings") or []) if str(p.get("id") or "") not in analyzed
    ]
    if not unanalyzed:
        return "compute_stats"

    sends: list[Send] = []
    for batch_idx, start in enumerate(range(0, len(unanalyzed), BATCH_SIZE)):
        chunk = unanalyzed[start : start + BATCH_SIZE]
        sends.append(
            Send(
                "analyze_batch",
                {
                    "batch_id": batch_idx,
                    "role": state.get("role", ""),
                    "location": state.get("location", ""),
                    "seniority": state.get("seniority"),
                    "postings": chunk,
                },
            )
        )
    return sends


def route_after_stats(state: ScoutState) -> Literal["broaden_search", "write_brief"]:
    """Broaden search up to MAX_BROADEN_RETRIES when relevant postings are too few."""
    relevant_count = (state.get("computed_stats") or {}).get("relevant_count", 0)
    broaden_count = state.get("broaden_count", 0)
    if relevant_count < MIN_POSTINGS_THRESHOLD and broaden_count < MAX_BROADEN_RETRIES:
        return "broaden_search"
    return "write_brief"


def build_initial_state(
    role: str,
    location: str,
    seniority: Optional[str] = None,
    work_mode: Optional[str] = None,
    currency: Optional[str] = None,
    user_id: str = "default",
    review_plan: bool = False,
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
        "user_id": (user_id or "default").strip() or "default",
        "review_plan": bool(review_plan),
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


def extract_interrupt_payload(graph: Any, config: dict[str, Any], result: dict[str, Any]) -> Any:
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


def build_graph(checkpointer: Optional[Any] = None, store: Optional[Any] = None):
    """Build and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(ScoutState)

    builder.add_node("intake_and_assess", intake_and_assess)
    builder.add_node("clarify_human", clarify_human)
    builder.add_node("plan_search", plan_search)
    builder.add_node("review_search_plan", review_search_plan)
    builder.add_node("fetch_agent", fetch_agent)
    builder.add_node("fetch_tools", fetch_tools)
    builder.add_node("dedupe_postings", dedupe_postings)
    builder.add_node("analyze_batch", analyze_batch)
    builder.add_node("compute_stats", compute_stats)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("write_brief", write_brief)

    builder.add_edge(START, "intake_and_assess")
    builder.add_conditional_edges(
        "intake_and_assess",
        route_after_intake,
        {"clarify_human": "clarify_human", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify_human", "intake_and_assess")
    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {"review_search_plan": "review_search_plan", "fetch_agent": "fetch_agent"},
    )
    builder.add_edge("review_search_plan", "fetch_agent")
    builder.add_conditional_edges(
        "fetch_agent",
        route_fetch_tools,
        {"fetch_tools": "fetch_tools", "dedupe_postings": "dedupe_postings"},
    )
    builder.add_edge("fetch_tools", "fetch_agent")
    builder.add_conditional_edges("dedupe_postings", dispatch_batches, ["analyze_batch", "compute_stats"])
    builder.add_edge("analyze_batch", "compute_stats")
    builder.add_conditional_edges(
        "compute_stats",
        route_after_stats,
        {"broaden_search": "broaden_search", "write_brief": "write_brief"},
    )
    builder.add_edge("broaden_search", "plan_search")
    builder.add_edge("write_brief", END)

    return builder.compile(
        checkpointer=checkpointer or InMemorySaver(),
        store=store or create_preference_store(),
    )
