"""Structured brief generation node with numeric grounding verification."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from src.config import get_llm
from src.render import save_brief_outputs
from src.schemas import (
    BriefProse,
    EmployerStat,
    HiringOutlook,
    MarketBrief,
    MarketInsight,
    PaySummary,
    Recommendations,
    RunNotes,
    SkillStat,
)
from src.state import ScoutState

_SNIPPET_CAVEAT = (
    "Adzuna returns truncated description snippets, so skill frequencies reflect title + snippet "
    "occurrences and undercount skills mentioned later in full job descriptions."
)

_BRIEF_SYSTEM_PROMPT = """You are writing an executive hiring-market brief for a Customer Success Manager to share with a client.

STRICT GROUNDING RULES:
1. Every number you write in `summary`, `insight_findings`, `recommended_job_title`, and `outlook_reason` MUST match an exact number present in the provided `computed_stats` JSON (for example, write `131000` or `131,000`, NOT `131k`, and do NOT round percentages or counts).
2. Do NOT invent salary bands, posting counts, percentages, or candidate-supply claims.
3. Keep `summary` to 2-3 clear sentences.
4. Return one entry in `insight_findings` for each insight key provided (`demand`, `employers`, `compensation`, `skills`).
5. Write natural client-facing English — do NOT copy raw JSON field names like `disclosure_share_pct`, `top2_share_pct`, or `disclosed_count` verbatim; instead say "pay disclosure rate", "top 2 employers hold ...", or "disclosed salaries".
6. Mention Adzuna as the data source and reflect any pay-data limitations honestly.
"""

_NUMBER_RE = re.compile(r"(?<![A-Za-z])\d[\d,]*(?:\.\d+)?(?![A-Za-z])")
_STRUCTURAL_ALLOWLIST = {"1", "2", "3", "5", "7", "14", "15", "25", "30", "40", "50", "60", "75", "90", "100"}


def _normalize_num_token(token: str) -> str:
    cleaned = token.replace(",", "").strip()
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".")
    return cleaned or "0"


def _collect_allowed_numbers(obj: Any, out: set[str]) -> None:
    """Recursively collect every numeric value from computed stats as normalized strings."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.add(_normalize_num_token(str(obj)))
        out.add(str(int(round(float(obj)))))
        return
    if isinstance(obj, str):
        for match in _NUMBER_RE.findall(obj):
            out.add(_normalize_num_token(match))
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "posting_ids":
                continue
            _collect_allowed_numbers(v, out)
        return
    if isinstance(obj, list):
        for item in obj:
            _collect_allowed_numbers(item, out)


def find_ungrounded_numbers(prose: BriefProse, allowed_numbers: set[str]) -> list[str]:
    """Return any numeric tokens in LLM prose not present in computed stats."""
    texts = [prose.summary, prose.recommended_job_title, prose.outlook_reason]
    texts.extend(item.finding for item in prose.insight_findings)

    ungrounded: list[str] = []
    for text in texts:
        for match in _NUMBER_RE.findall(text or ""):
            norm = _normalize_num_token(match)
            if norm not in allowed_numbers and norm not in _STRUCTURAL_ALLOWLIST:
                ungrounded.append(match)
    return sorted(set(ungrounded))


def _build_fallback_prose(
    role: str,
    location: str,
    stats: dict[str, Any],
) -> BriefProse:
    """Deterministic fallback narrative built strictly from computed stats."""
    demand = stats["demand_summary"]
    pay = stats["pay_summary"]
    top_skills = stats["top_skills"]
    top_employers = stats["top_employers"]
    outlook = stats["hiring_outlook"]
    relevant_n = demand["relevant_postings"]

    if relevant_n == 0:
        summary = (
            f"Adzuna returned 0 relevant postings for {role} in {location} after searching and "
            "broadening criteria. Compensation benchmarks and skill trends cannot be established "
            "from zero listings; consider widening the target geography or adjacent job titles."
        )
        findings = {
            "demand": "0 relevant postings matched the search criteria across Adzuna results.",
            "employers": "No active hiring employers were identified in the filtered results (0 postings).",
            "compensation": "Insufficient pay data: 0 disclosed salaries were available.",
            "skills": "No skill frequencies could be measured because 0 relevant postings were found.",
        }
    else:
        pay_clause = (
            f"Disclosed non-predicted {pay['period']} pay spans {pay['currency']} {pay['p25']:,.2f} to "
            f"{pay['p75']:,.2f} (median {pay['median']:,.2f}) across {pay['disclosed_count']} postings."
            if pay["status"] == "ok" and pay["period"] == "hourly"
            else (
                f"Disclosed non-predicted {pay['period']} pay spans {pay['currency']} {pay['p25']:,.0f} to "
                f"{pay['p75']:,.0f} (median {pay['median']:,.0f}) across {pay['disclosed_count']} postings."
                if pay["status"] == "ok"
                else f"Disclosed non-predicted pay data was insufficient ({pay['disclosed_count']} of {relevant_n} postings)."
            )
        )
        summary = (
            f"Based on {relevant_n} relevant Adzuna postings for {role} in {location}, "
            f"{demand['posted_last_7d']} ({demand['recent_7d_share_pct']}%) were posted in the last 7 days "
            f"across {demand['unique_employers']} employers. {pay_clause}"
        )
        emp_text = (
            ", ".join(f"{e['company']} ({e['count']})" for e in top_employers[:3])
            if top_employers
            else "none identified"
        )
        skill_text = (
            ", ".join(s["display_text"] for s in top_skills[:3])
            if top_skills
            else "no recurring technical skills extracted from snippets"
        )
        findings = {
            "demand": (
                f"{relevant_n} relevant postings found, with {demand['posted_last_7d']} posted in the "
                f"last 7 days and {demand['posted_last_30d']} in the last 30 days."
            ),
            "employers": (
                f"{demand['unique_employers']} unique employers are hiring; top employers include {emp_text}."
            ),
            "compensation": pay_clause,
            "skills": f"Top skills in title + snippet text: {skill_text}.",
        }

    from src.schemas import InsightProseItem

    return BriefProse(
        summary=summary,
        insight_findings=[InsightProseItem(key=k, finding=v) for k, v in findings.items()],
        recommended_job_title=role,
        outlook_reason=outlook["default_reason"],
    )


def _invoke_brief_prose(messages: list[Any]) -> BriefProse:
    llm = get_llm().with_structured_output(BriefProse)
    result = llm.invoke(messages)
    if isinstance(result, BriefProse):
        return result
    return BriefProse.model_validate(result)


def write_brief(state: ScoutState, config: RunnableConfig) -> dict[str, Any]:
    """Generate validated MarketBrief prose, check numeric grounding, and save JSON/Markdown."""
    role = state.get("role") or "Target Role"
    location = state.get("location") or "Target Location"
    country_code = state.get("country_code") or "us"
    stats = state.get("computed_stats") or {}
    errors: list[str] = []

    allowed_numbers: set[str] = set()
    _collect_allowed_numbers(stats, allowed_numbers)
    allowed_numbers.add(str(state.get("broaden_count", 0)))
    allowed_numbers.add(str(state.get("clarify_count", 0)))

    prose: BriefProse | None = None
    if stats.get("relevant_count", 0) == 0:
        prose = _build_fallback_prose(role, location, stats)
    else:
        prompt_payload = {
            "role": role,
            "location": location,
            "country_code": country_code,
            "data_source": "Adzuna Jobs API",
            "computed_stats": {
                "demand_summary": stats.get("demand_summary"),
                "top_employers": [
                    {k: v for k, v in emp.items() if k != "posting_ids"}
                    for emp in stats.get("top_employers", [])
                ],
                "pay_summary": {
                    k: v for k, v in (stats.get("pay_summary") or {}).items() if k != "posting_ids"
                },
                "top_skills": [
                    {k: v for k, v in sk.items() if k != "posting_ids"}
                    for sk in stats.get("top_skills", [])[:8]
                ],
                "insights_keys_and_facts": [
                    {
                        "key": ins["key"],
                        "title": ins["title"],
                        "confidence": ins["confidence"],
                        "supporting_postings_count": ins["supporting_postings_count"],
                        "facts": ins["facts"],
                    }
                    for ins in stats.get("insights_data", [])
                ],
                "hiring_outlook": stats.get("hiring_outlook"),
            },
        }
        messages: list[Any] = [
            SystemMessage(content=_BRIEF_SYSTEM_PROMPT),
            HumanMessage(content=f"Write BriefProse from:\n{json.dumps(prompt_payload, indent=2)}"),
        ]

        for attempt in range(2):
            try:
                candidate = _invoke_brief_prose(messages)
                bad_nums = find_ungrounded_numbers(candidate, allowed_numbers)
                if not bad_nums:
                    prose = candidate
                    break
                if attempt == 0:
                    messages.append(
                        HumanMessage(
                            content=(
                                f"Your previous draft used ungrounded number(s): {bad_nums}. "
                                "Rewrite using ONLY exact numbers from computed_stats."
                            )
                        )
                    )
                else:
                    errors.append(
                        f"LLM prose contained ungrounded numbers {bad_nums}; used deterministic fallback prose."
                    )
            except Exception as exc:
                if attempt == 1:
                    errors.append(f"Brief LLM generation failed ({type(exc).__name__}); used fallback prose.")

        if prose is None:
            prose = _build_fallback_prose(role, location, stats)

    finding_by_key = {item.key: item.finding for item in prose.insight_findings}
    fallback_prose = _build_fallback_prose(role, location, stats)
    fallback_by_key = {item.key: item.finding for item in fallback_prose.insight_findings}

    insights = [
        MarketInsight(
            key=ins["key"],
            title=ins["title"],
            finding=finding_by_key.get(ins["key"]) or fallback_by_key.get(ins["key"], ""),
            confidence=ins["confidence"],
            supporting_postings_count=ins["supporting_postings_count"],
            posting_ids=ins["posting_ids"],
        )
        for ins in stats.get("insights_data", [])
    ]

    pay_raw = stats["pay_summary"]
    pay_summary = PaySummary(**pay_raw)

    top_skills = [SkillStat(**s) for s in stats.get("top_skills", [])]
    top_employers = [EmployerStat(**e) for e in stats.get("top_employers", [])]

    outlook_raw = stats["hiring_outlook"]
    hiring_outlook = HiringOutlook(
        rating=outlook_raw["rating"],
        reason=prose.outlook_reason or outlook_raw["default_reason"],
        demand_only_note=outlook_raw["demand_only_note"],
    )

    recommendations = Recommendations(
        job_title=prose.recommended_job_title or role,
        salary_band=pay_summary.recommended_band_text,
        top_skills=[s.display_text for s in top_skills[:5]] or ["Insufficient snippet skill data"],
        snippet_undercount_note=_SNIPPET_CAVEAT,
    )

    run_notes = RunNotes(
        clarifications_qa=state.get("clarifications_qa") or [],
        postings_fetched_unique=stats.get("total_fetched_unique", 0),
        postings_relevant=stats.get("relevant_count", 0),
        broaden_retries_used=state.get("broaden_count", 0),
        assumptions=state.get("assumptions") or [],
        skipped_salary_notes=stats.get("skipped_salary_notes") or [],
        errors=(state.get("errors") or []) + errors,
    )

    brief = MarketBrief(
        role=role,
        location=location,
        country_code=country_code,
        data_source="Adzuna Jobs API",
        summary=prose.summary,
        insights=insights,
        recommendations=recommendations,
        hiring_outlook=hiring_outlook,
        demand_summary=stats["demand_summary"],
        pay_summary=pay_summary,
        top_skills=top_skills,
        top_employers=top_employers,
        run_notes=run_notes,
    )

    cfg = config.get("configurable") or {}
    thread_id = cfg.get("thread_id", "run")
    raw_out_dir = cfg.get("output_dir")
    out_dir = Path(raw_out_dir) if raw_out_dir else None
    file_stem = cfg.get("file_stem")
    output_paths = save_brief_outputs(
        brief,
        thread_id=thread_id,
        output_dir=out_dir,
        file_stem=file_stem,
    )

    return {
        "brief": brief.model_dump(),
        "output_paths": output_paths,
        "errors": errors,
    }
