"""Command-line interface for running the Talent Market Scout Agent."""

from __future__ import annotations

import argparse
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command

from src.config import MAX_CONCURRENCY
from src.graph import build_graph, build_initial_state, extract_interrupt_payload
from src.render import render_markdown
from src.schemas import MarketBrief


def run_cli() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("--role", required=True, help="Target job role (e.g. 'Data Analyst')")
    parser.add_argument("--location", required=True, help="Target location (e.g. 'Bangalore')")
    parser.add_argument("--seniority", default=None, help="Optional seniority (e.g. 'Senior')")
    parser.add_argument("--work-mode", default=None, help="Optional mode ('remote', 'hybrid', 'on-site')")
    parser.add_argument("--currency", default=None, help="Optional currency code (e.g. 'INR', 'USD')")
    parser.add_argument("--user-id", default="default", help="User ID for LangGraph Store preference memory")
    parser.add_argument(
        "--review-plan",
        action="store_true",
        help="Pause after planning to review/edit the search plan before fetching",
    )
    parser.add_argument("--thread-id", default=None, help="Optional thread ID for checkpointing")
    parser.add_argument("--output-dir", default=None, help="Optional directory to save brief JSON/MD")
    parser.add_argument("--file-stem", default=None, help="Optional output filename stem (without extension)")
    args = parser.parse_args()

    thread_id = args.thread_id or f"scout-{uuid.uuid4().hex[:8]}"
    configurable: dict[str, Any] = {"thread_id": thread_id, "user_id": args.user_id}
    if args.output_dir:
        configurable["output_dir"] = args.output_dir
    if args.file_stem:
        configurable["file_stem"] = args.file_stem

    config: dict[str, Any] = {
        "configurable": configurable,
        "max_concurrency": MAX_CONCURRENCY,
    }

    graph = build_graph()
    initial_state = build_initial_state(
        role=args.role,
        location=args.location,
        seniority=args.seniority,
        work_mode=args.work_mode,
        currency=args.currency,
        user_id=args.user_id,
        review_plan=args.review_plan,
    )

    print(f"\n[Talent Market Scout] Thread: {thread_id} (user={args.user_id})")
    print(f"Request: role='{args.role}', location='{args.location}'")

    result = graph.invoke(initial_state, config=config)

    # Human-in-the-loop pause/resume loop on the same thread_id
    while True:
        payload = extract_interrupt_payload(graph, config, result)
        if payload is None:
            break

        if payload.get("type") == "plan_review":
            plan = payload.get("search_plan") or {}
            print("\n--- Search Plan Approval ---")
            print(f"  Title variants : {', '.join(plan.get('title_variants', []))}")
            print(f"  Location       : {plan.get('location')} (country={plan.get('country_code')})")
            print(f"  Max days old   : {plan.get('max_days_old')} | Target count: {plan.get('target_count')}")
            edit = input("\nPress Enter to approve, or enter comma-separated title variants: ").strip()
            result = graph.invoke(Command(resume=edit or "approve"), config=config)
        else:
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
