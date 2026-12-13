"""Offline test fixtures, fake Adzuna client, and fake LLM (zero network calls)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import pytest
from langchain_core.messages import AIMessage, ToolMessage

import src.memory as memory_mod
import src.render as render_mod
from src.config import set_llm_override
from src.schemas import (
    BatchAnalysisResult,
    BriefProse,
    InsightProseItem,
    IntakeAssessment,
    PostingEvaluation,
    SearchPlan,
)
from src.tools.adzuna import AdzunaClient, _POSTING_BUFFER, _build_cache_key, set_adzuna_client


@pytest.fixture(autouse=True)
def isolate_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate output directories, caches, and overrides for every test."""
    monkeypatch.setattr(render_mod, "OUTPUT_DIR", tmp_path / "outputs")
    monkeypatch.setattr(memory_mod, "PREFS_CACHE_PATH", tmp_path / "user_preferences.json")
    _POSTING_BUFFER.clear()
    set_llm_override(None)
    set_adzuna_client(None)
    yield
    _POSTING_BUFFER.clear()
    set_llm_override(None)
    set_adzuna_client(None)


def make_posting(
    pid: str,
    title: str = "Data Analyst",
    company: str = "Acme Corp",
    location: str = "Bangalore",
    days_ago: int = 3,
    description: str = "Looking for SQL, Postgres, and Python skills.",
    salary_min: Optional[float] = None,
    salary_max: Optional[float] = None,
    salary_is_predicted: bool = False,
    currency: str = "INR",
    country_code: str = "in",
) -> dict[str, Any]:
    """Create a normalized posting dict for offline tests."""
    created_dt = datetime.now(timezone.utc) - timedelta(days=days_ago)
    return {
        "id": pid,
        "title": title,
        "company": company,
        "location": location,
        "created": created_dt.isoformat(),
        "description": description,
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_is_predicted": salary_is_predicted,
        "currency": currency,
        "redirect_url": f"https://example.com/jobs/{pid}",
        "country_code": country_code,
    }


class FakeAdzunaClient(AdzunaClient):
    """In-memory fake AdzunaClient that returns scripted responses with no HTTP calls."""

    def __init__(
        self,
        responder: Callable[[str, str, str, int, int], dict[str, Any]],
        tmp_cache_dir: Optional[Path] = None,
    ) -> None:
        super().__init__(
            app_id="fake-id",
            app_key="fake-key",
            cache_dir=tmp_cache_dir,
            use_cache=False,
        )
        self.responder = responder
        self.calls: list[dict[str, Any]] = []

    def search(
        self,
        what: str,
        where: str = "",
        country_code: str = "us",
        max_days_old: int = 30,
        page: int = 1,
        results_per_page: int = 50,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "what": what,
                "where": where,
                "country_code": country_code,
                "max_days_old": max_days_old,
                "page": page,
            }
        )
        cache_key = _build_cache_key(
            {
                "country": country_code.lower(),
                "page": page,
                "what": what.strip(),
                "where": where.strip(),
                "max_days_old": max_days_old,
                "results_per_page": results_per_page,
            }
        )
        resp = self.responder(what, where, country_code, max_days_old, page)
        postings = list(resp.get("postings") or [])
        _POSTING_BUFFER[cache_key] = postings
        return {
            "cache_key": cache_key,
            "from_cache": False,
            "total_available": int(resp.get("total_available", len(postings))),
            "fetched_count": len(postings),
            "postings": postings,
            "error": resp.get("error"),
        }


class _FakeStructuredRunnable:
    def __init__(self, schema: Any, handlers: dict[Any, Callable[[list[Any]], Any]]) -> None:
        self.schema = schema
        self.handlers = handlers

    def invoke(self, messages: list[Any]) -> Any:
        handler = self.handlers.get(self.schema)
        if handler is not None:
            return handler(messages)
        raise ValueError(f"No FakeLLM structured handler registered for {self.schema}")


class _FakeToolBoundRunnable:
    def __init__(self, tool_planner: Callable[[list[Any]], list[dict[str, Any]]]) -> None:
        self.tool_planner = tool_planner

    def invoke(self, messages: list[Any]) -> AIMessage:
        # First turn has no ToolMessage yet -> emit planned tool calls.
        has_tool_results = any(isinstance(m, ToolMessage) for m in messages)
        if not has_tool_results:
            calls = self.tool_planner(messages)
            return AIMessage(content="", tool_calls=calls)
        return AIMessage(content="Finished fetching postings.", tool_calls=[])


class FakeLLM:
    """Deterministic fake Gemini chat model supporting structured output and tool binding."""

    def __init__(
        self,
        intake_fn: Optional[Callable[[dict[str, Any]], IntakeAssessment]] = None,
        plan_fn: Optional[Callable[[dict[str, Any]], SearchPlan]] = None,
        batch_fn: Optional[Callable[[dict[str, Any]], BatchAnalysisResult]] = None,
        brief_fn: Optional[Callable[[list[Any]], BriefProse]] = None,
        tool_planner: Optional[Callable[[list[Any]], list[dict[str, Any]]]] = None,
    ) -> None:
        self.intake_fn = intake_fn
        self.plan_fn = plan_fn
        self.batch_fn = batch_fn
        self.brief_fn = brief_fn
        self.tool_planner = tool_planner or self._default_tool_planner

    @staticmethod
    def _extract_json_payload(messages: list[Any]) -> dict[str, Any]:
        raw = str(messages[-1].content)
        start = raw.find("{")
        if start == -1:
            return {}
        return json.loads(raw[start:])

    @staticmethod
    def _default_tool_planner(messages: list[Any]) -> list[dict[str, Any]]:
        human_text = str(messages[1].content) if len(messages) > 1 else ""
        start = human_text.find("{")
        end = human_text.find("\n", start)
        plan = json.loads(human_text[start:end]) if start != -1 and end != -1 else {}
        titles = plan.get("title_variants") or ["Data Analyst"]
        return [
            {
                "id": "call_1",
                "name": "search_adzuna_jobs",
                "args": {
                    "what": titles[0],
                    "where": plan.get("location", "Bangalore"),
                    "country_code": plan.get("country_code", "in"),
                    "max_days_old": plan.get("max_days_old", 30),
                    "page": 1,
                },
            }
        ]

    def _handle_intake(self, messages: list[Any]) -> IntakeAssessment:
        payload = self._extract_json_payload(messages)
        if self.intake_fn:
            return self.intake_fn(payload)
        return IntakeAssessment(
            is_ambiguous=False,
            clarify_questions=[],
            normalized_role=payload.get("role") or "Data Analyst",
            normalized_location=payload.get("location") or "Bangalore",
            inferred_seniority=payload.get("seniority"),
            inferred_work_mode=payload.get("work_mode"),
            assumed_defaults=[],
        )

    def _handle_plan(self, messages: list[Any]) -> SearchPlan:
        payload = self._extract_json_payload(messages)
        if self.plan_fn:
            return self.plan_fn(payload)
        return SearchPlan(
            title_variants=[payload.get("role") or "Data Analyst"],
            location=payload.get("location") or "Bangalore",
            country_code=payload.get("country_code") or "in",
            max_days_old=30 if payload.get("broaden_count", 0) == 0 else 60,
            target_count=50,
        )

    def _handle_batch(self, messages: list[Any]) -> BatchAnalysisResult:
        payload = self._extract_json_payload(messages)
        if self.batch_fn:
            return self.batch_fn(payload)
        evals = []
        for p in payload.get("postings", []):
            snippet = (p.get("snippet") or "").lower()
            skills = []
            for kw, label in [("postgres", "Postgres"), ("python", "Python"), ("sql", "SQL"), ("aws", "AWS")]:
                if kw in snippet:
                    skills.append(label)
            evals.append(
                PostingEvaluation(
                    posting_id=str(p["posting_id"]),
                    is_relevant=True,
                    relevance_reason="Matches target role.",
                    extracted_skills=skills,
                )
            )
        return BatchAnalysisResult(evaluations=evals)

    def _handle_brief(self, messages: list[Any]) -> BriefProse:
        if self.brief_fn:
            return self.brief_fn(messages)
        payload = self._extract_json_payload([messages[1]])
        stats = payload.get("computed_stats") or {}
        demand = stats.get("demand_summary") or {}
        n = demand.get("relevant_postings", 0)
        d7 = demand.get("posted_last_7d", 0)
        outlook = stats.get("hiring_outlook") or {}
        return BriefProse(
            summary=(
                f"Adzuna Jobs API shows {n} relevant postings for {payload.get('role')} in "
                f"{payload.get('location')}, with {d7} posted in the last 7 days."
            ),
            insight_findings=[
                InsightProseItem(key="demand", finding=f"{n} relevant postings observed, {d7} within 7 days."),
                InsightProseItem(
                    key="employers",
                    finding=f"{demand.get('unique_employers', 0)} unique employers hiring.",
                ),
                InsightProseItem(
                    key="compensation",
                    finding=f"Disclosed non-predicted count is {(stats.get('pay_summary') or {}).get('disclosed_count', 0)}.",
                ),
                InsightProseItem(key="skills", finding="Top skills extracted from Adzuna title and snippet text."),
            ],
            recommended_job_title=payload.get("role") or "Target Role",
            outlook_reason=outlook.get("default_reason") or "Demand-side posting activity assessed.",
        )

    def with_structured_output(self, schema: Any) -> _FakeStructuredRunnable:
        return _FakeStructuredRunnable(
            schema,
            {
                IntakeAssessment: self._handle_intake,
                SearchPlan: self._handle_plan,
                BatchAnalysisResult: self._handle_batch,
                BriefProse: self._handle_brief,
            },
        )

    def bind_tools(self, tools: list[Any]) -> _FakeToolBoundRunnable:
        return _FakeToolBoundRunnable(self.tool_planner)
