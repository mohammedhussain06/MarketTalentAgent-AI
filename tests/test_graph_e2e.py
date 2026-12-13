"""Offline end-to-end StateGraph tests (no network, FakeLLM + FakeAdzunaClient)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from src.config import MAX_CONCURRENCY, set_llm_override
from src.graph import build_graph, build_initial_state
from src.schemas import (
    BatchAnalysisResult,
    BriefProse,
    InsightProseItem,
    IntakeAssessment,
    MarketBrief,
    PostingEvaluation,
)
from src.tools.adzuna import set_adzuna_client
from tests.conftest import FakeAdzunaClient, FakeLLM, make_posting


def test_e2e_250_postings_batched_send(tmp_path: Path):
    # 5 pages * 50 unique postings + 2 duplicate IDs per page -> 250 unique postings.
    pages: dict[int, list[dict[str, Any]]] = {}
    for page in range(1, 6):
        items = []
        for idx in range(50):
            global_num = (page - 1) * 50 + idx + 1
            # Every 25th posting is irrelevant; first 10 postings carry real annual salaries.
            is_irrelevant = global_num % 25 == 0
            title = "Delivery Driver" if is_irrelevant else "Data Analyst"
            snippet = "Postgres and Python required" if global_num % 2 == 0 else "PostgreSQL and SQL"
            sal = 1_000_000 + (global_num * 50_000) if global_num <= 10 else None
            items.append(
                make_posting(
                    pid=f"job-{global_num}",
                    title=title,
                    company=f"Company {global_num}",
                    location="Bangalore",
                    days_ago=(global_num % 20),
                    description=snippet,
                    salary_min=sal,
                    salary_max=sal,
                    salary_is_predicted=False,
                    currency="INR",
                    country_code="in",
                )
            )
        # Inject 2 duplicates on each page
        items.append(dict(items[0]))
        items.append(dict(items[1]))
        pages[page] = items

    set_adzuna_client(
        FakeAdzunaClient(
            lambda what, where, cc, days, page: {
                "total_available": 250,
                "postings": pages.get(page, []),
            }
        )
    )

    def multi_page_tools(messages: list[Any]) -> list[dict[str, Any]]:
        return [
            {
                "id": f"call_{p}",
                "name": "search_adzuna_jobs",
                "args": {
                    "what": "Data Analyst",
                    "where": "Bangalore",
                    "country_code": "in",
                    "max_days_old": 30,
                    "page": p,
                },
            }
            for p in range(1, 6)
        ]

    batch_sizes: list[int] = []

    def batch_handler(payload: dict[str, Any]) -> BatchAnalysisResult:
        batch_sizes.append(len(payload["postings"]))
        evals = []
        for p in payload["postings"]:
            relevant = "driver" not in p["title"].lower()
            evals.append(
                PostingEvaluation(
                    posting_id=str(p["posting_id"]),
                    is_relevant=relevant,
                    relevance_reason="Role match" if relevant else "Unrelated role",
                    extracted_skills=["Postgres", "Python"] if "postgres" in p["snippet"].lower() else ["SQL"],
                )
            )
        return BatchAnalysisResult(evaluations=evals)

    set_llm_override(FakeLLM(tool_planner=multi_page_tools, batch_fn=batch_handler))

    graph = build_graph()
    config = {"configurable": {"thread_id": "t-250"}, "max_concurrency": MAX_CONCURRENCY}
    result = graph.invoke(build_initial_state("Data Analyst", "Bangalore"), config=config)

    assert not result.get("__interrupt__")
    # 250 unique postings split into 10 Send batches of 25
    assert sorted(batch_sizes) == [25] * 10

    brief = MarketBrief.model_validate(result["brief"])
    assert brief.run_notes.postings_fetched_unique == 250
    assert brief.run_notes.postings_relevant == 240  # 10 Delivery Driver postings filtered out
    assert brief.pay_summary.disclosed_count == 10
    assert brief.pay_summary.status == "ok"
    assert brief.top_skills[0].skill in {"PostgreSQL", "Python", "SQL"}
    assert "seen in" in brief.top_skills[0].display_text

    paths = result["output_paths"]
    assert Path(paths["json"]).exists()
    assert Path(paths["markdown"]).exists()
    assert json.loads(Path(paths["json"]).read_text(encoding="utf-8"))["role"] == "Data Analyst"


def test_e2e_zero_postings_stops_after_2_broaden_retries():
    fake_client = FakeAdzunaClient(
        lambda what, where, cc, days, page: {"total_available": 0, "postings": []}
    )
    set_adzuna_client(fake_client)
    set_llm_override(FakeLLM())

    graph = build_graph()
    config = {"configurable": {"thread_id": "t-zero"}, "max_concurrency": MAX_CONCURRENCY}
    result = graph.invoke(build_initial_state("Quantum Underwater Basket Weaver", "Nowhere"), config=config)

    brief = MarketBrief.model_validate(result["brief"])
    assert brief.run_notes.postings_fetched_unique == 0
    assert brief.run_notes.postings_relevant == 0
    assert brief.run_notes.broaden_retries_used == 2
    assert brief.pay_summary.status == "insufficient_pay_data"
    assert brief.recommendations.salary_band == "Insufficient pay data"
    assert brief.hiring_outlook.rating == "Hard to fill"
    assert any("2 search-broadening retries" in note for note in brief.run_notes.assumptions)


def test_e2e_clarify_pause_vague_answer_and_cap_2_rounds():
    set_adzuna_client(
        FakeAdzunaClient(
            lambda what, where, cc, days, page: {
                "total_available": 20,
                "postings": [
                    make_posting(
                        f"p-{i}",
                        title="Software Engineer",
                        company=f"TechCo {i}",
                        location="Austin, TX",
                        currency="USD",
                        country_code="us",
                    )
                    for i in range(20)
                ],
            }
        )
    )

    # Simulate an LLM that always asks questions unless cap is reached
    def always_ambiguous_intake(payload: dict[str, Any]) -> IntakeAssessment:
        return IntakeAssessment(
            is_ambiguous=True,
            clarify_questions=["Which engineering discipline?", "Which Texas city?"],
            normalized_role="Software Engineer",
            normalized_location="Austin, TX",
            assumed_defaults=["Defaulted to Software Engineer in Austin, TX"] if payload.get("clarifications_qa") else [],
        )

    set_llm_override(FakeLLM(intake_fn=always_ambiguous_intake))

    graph = build_graph()
    config = {"configurable": {"thread_id": "t-clarify"}, "max_concurrency": MAX_CONCURRENCY}

    # Initial invoke -> pauses for round 1
    step1 = graph.invoke(build_initial_state("Engineer", "Texas"), config=config)
    assert "__interrupt__" in step1
    assert step1["__interrupt__"][0].value["round"] == 1

    # Resume with vague answer -> pauses for round 2
    step2 = graph.invoke(Command(resume="not sure"), config=config)
    assert "__interrupt__" in step2
    assert step2["__interrupt__"][0].value["round"] == 2

    # Resume round 2 -> cap reached (2), proceeds to brief without pausing a 3rd time
    step3 = graph.invoke(Command(resume="anything"), config=config)
    assert "__interrupt__" not in step3

    brief = MarketBrief.model_validate(step3["brief"])
    assert len(brief.run_notes.clarifications_qa) == 2
    assert any("Reached clarification cap" in note for note in brief.run_notes.assumptions)
    assert brief.run_notes.postings_relevant == 20


def test_e2e_broaden_recovers_without_reanalyzing_old_ids():
    def responder(what: str, where: str, cc: str, days: int, page: int) -> dict[str, Any]:
        # First pass (max_days_old <= 30) returns 5 postings (< 15)
        if days <= 30:
            return {
                "total_available": 5,
                "postings": [
                    make_posting(f"old-{i}", company=f"OldCo {i}", location="Bangalore")
                    for i in range(5)
                ],
            }
        # Broadened pass (max_days_old > 30) adds 15 new postings (total 20 >= 15)
        return {
            "total_available": 20,
            "postings": [
                make_posting(f"new-{i}", company=f"NewCo {i}", location="Bangalore")
                for i in range(15)
            ],
        }

    set_adzuna_client(FakeAdzunaClient(responder))

    seen_ids_per_call: list[list[str]] = []

    def tracking_batch(payload: dict[str, Any]) -> BatchAnalysisResult:
        ids = [str(p["posting_id"]) for p in payload["postings"]]
        seen_ids_per_call.append(ids)
        return BatchAnalysisResult(
            evaluations=[
                PostingEvaluation(
                    posting_id=pid,
                    is_relevant=True,
                    relevance_reason="Relevant",
                    extracted_skills=["SQL"],
                )
                for pid in ids
            ]
        )

    set_llm_override(FakeLLM(batch_fn=tracking_batch))

    graph = build_graph()
    config = {"configurable": {"thread_id": "t-broaden"}, "max_concurrency": MAX_CONCURRENCY}
    result = graph.invoke(build_initial_state("Data Analyst", "Bangalore"), config=config)

    brief = MarketBrief.model_validate(result["brief"])
    assert brief.run_notes.broaden_retries_used == 1
    assert brief.run_notes.postings_relevant == 20
    # Batch 1 saw old-0..old-4; batch 2 saw ONLY new-0..new-14
    all_analyzed = [pid for batch in seen_ids_per_call for pid in batch]
    assert len(all_analyzed) == 20
    assert len(set(all_analyzed)) == 20


def test_e2e_ungrounded_number_triggers_retry_and_succeeds():
    set_adzuna_client(
        FakeAdzunaClient(
            lambda what, where, cc, days, page: {
                "total_available": 16,
                "postings": [
                    make_posting(f"g-{i}", company=f"Firm {i}", location="Bangalore")
                    for i in range(16)
                ],
            }
        )
    )

    brief_calls = 0

    def flaky_brief(messages: list[Any]) -> BriefProse:
        nonlocal brief_calls
        brief_calls += 1
        if brief_calls == 1:
            # Inject hallucinated number 987654 on first attempt
            return BriefProse(
                summary="There are 987654 postings available right now.",
                insight_findings=[InsightProseItem(key="demand", finding="16 postings.")],
                recommended_job_title="Data Analyst",
                outlook_reason="16 postings observed.",
            )
        return BriefProse(
            summary="Adzuna shows 16 relevant postings for Data Analyst in Bangalore.",
            insight_findings=[InsightProseItem(key="demand", finding="16 relevant postings found.")],
            recommended_job_title="Data Analyst",
            outlook_reason="16 postings indicate manageable competition.",
        )

    set_llm_override(FakeLLM(brief_fn=flaky_brief))

    graph = build_graph()
    config = {"configurable": {"thread_id": "t-ground"}, "max_concurrency": MAX_CONCURRENCY}
    result = graph.invoke(build_initial_state("Data Analyst", "Bangalore"), config=config)

    assert brief_calls == 2
    brief = MarketBrief.model_validate(result["brief"])
    assert "987654" not in brief.summary
    assert "16" in brief.summary


def test_e2e_langgraph_store_remembers_preferences_across_runs():
    set_adzuna_client(
        FakeAdzunaClient(
            lambda what, where, cc, days, page: {
                "total_available": 16,
                "postings": [
                    make_posting(f"s-{i}", company=f"StoreCo {i}", location="Mumbai", currency="INR", country_code="in")
                    for i in range(16)
                ],
            }
        )
    )
    set_llm_override(FakeLLM())

    store = InMemoryStore()
    graph = build_graph(store=store)

    # Run 1: user sets explicit INR currency & remote mode
    cfg1 = {
        "configurable": {"thread_id": "t-store-1", "user_id": "csm-alice", "persist_store": False},
        "max_concurrency": MAX_CONCURRENCY,
    }
    graph.invoke(
        build_initial_state(
            "Data Analyst",
            "Bangalore",
            work_mode="remote",
            currency="INR",
            user_id="csm-alice",
        ),
        config=cfg1,
    )

    # Run 2: brand new thread_id, omits currency and work_mode -> loaded from Store
    cfg2 = {
        "configurable": {"thread_id": "t-store-2", "user_id": "csm-alice", "persist_store": False},
        "max_concurrency": MAX_CONCURRENCY,
    }
    res2 = graph.invoke(
        build_initial_state("Data Analyst", "Mumbai", user_id="csm-alice"),
        config=cfg2,
    )

    brief2 = MarketBrief.model_validate(res2["brief"])
    assert res2["currency"] == "INR"
    assert res2["work_mode"] == "remote"
    assert any("LangGraph Store" in note for note in brief2.run_notes.assumptions)


def test_e2e_optional_plan_review_pause_and_edit():
    seen_queries: list[str] = []

    def responder(what: str, where: str, cc: str, days: int, page: int) -> dict[str, Any]:
        seen_queries.append(what)
        return {
            "total_available": 16,
            "postings": [
                make_posting(f"pr-{i}", company=f"PlanCo {i}", location="Bangalore")
                for i in range(16)
            ],
        }

    set_adzuna_client(FakeAdzunaClient(responder))
    set_llm_override(FakeLLM())

    graph = build_graph(store=InMemoryStore())
    config = {
        "configurable": {"thread_id": "t-plan-review", "persist_store": False},
        "max_concurrency": MAX_CONCURRENCY,
    }

    paused = graph.invoke(
        build_initial_state("Data Analyst", "Bangalore", review_plan=True),
        config=config,
    )
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["type"] == "plan_review"

    resumed = graph.invoke(
        Command(resume={"title_variants": ["Analytics Engineer"], "max_days_old": 45}),
        config=config,
    )
    assert "__interrupt__" not in resumed
    assert seen_queries == ["Analytics Engineer"]
    brief = MarketBrief.model_validate(resumed["brief"])
    assert any("edited search plan" in note.lower() for note in brief.run_notes.assumptions)
