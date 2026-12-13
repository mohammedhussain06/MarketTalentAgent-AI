"""Render MarketBrief objects into clean JSON and Markdown files."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from src.config import OUTPUT_DIR
from src.schemas import MarketBrief


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (value or "").lower()).strip("-")
    return slug or "brief"


def render_markdown(brief: MarketBrief) -> str:
    """Format a validated MarketBrief into a client-ready Markdown document."""
    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        f"**Data Source:** {brief.data_source} (`country={brief.country_code}`)",
        "",
        "## Executive Summary",
        brief.summary,
        "",
        "## Hiring Outlook",
        f"- **Outlook:** **{brief.hiring_outlook.rating}** — {brief.hiring_outlook.reason}",
        f"- *Scope note:* {brief.hiring_outlook.demand_only_note}",
        "",
        "## Key Insights",
    ]

    for ins in brief.insights:
        id_preview = ", ".join(ins.posting_ids[:5])
        if len(ins.posting_ids) > 5:
            id_preview += f" (+{len(ins.posting_ids) - 5} more)"
        lines.append(
            f"- **{ins.title}** (`Confidence: {ins.confidence}` | "
            f"Based on `{ins.supporting_postings_count}` postings): {ins.finding}"
        )
        if id_preview:
            lines.append(f"  - *Evidence posting IDs:* `{id_preview}`")

    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Recommended Job Title:** {brief.recommendations.job_title}",
            f"- **Recommended Salary Band:** {brief.recommendations.salary_band}",
            "- **Top Skills to Lead With:**",
        ]
    )
    for skill_text in brief.recommendations.top_skills:
        lines.append(f"  - {skill_text}")
    lines.append(f"- *Data caveat:* {brief.recommendations.snippet_undercount_note}")

    demand = brief.demand_summary
    pay = brief.pay_summary
    lines.extend(
        [
            "",
            "## Market Metrics Snapshot",
            "### Demand & Recency",
            f"- Relevant postings analysed: **{demand.get('relevant_postings', 0)}**",
            (
                f"- Posted in last 7 / 14 / 30 days: **{demand.get('posted_last_7d', 0)}** / "
                f"**{demand.get('posted_last_14d', 0)}** / **{demand.get('posted_last_30d', 0)}** "
                f"({demand.get('recent_7d_share_pct', 0)}% within 7 days)"
            ),
            f"- Unique hiring employers: **{demand.get('unique_employers', 0)}**",
            "",
            "### Compensation",
            f"- Currency & period: **{pay.currency} ({pay.period})**",
            (
                f"- Disclosed non-predicted salaries: **{pay.disclosed_count}** "
                f"({pay.disclosure_share_pct}% of relevant postings; "
                f"excluded {pay.predicted_excluded_count} Adzuna-predicted salaries)"
            ),
        ]
    )

    if pay.status == "ok" and pay.median is not None and pay.p25 is not None and pay.p75 is not None:
        fmt = ",.2f" if pay.period == "hourly" else ",.0f"
        lines.append(
            f"- Median ({pay.period}): **{pay.currency} {format(pay.median, fmt)}** | "
            f"Middle 50% (25th–75th): **{pay.currency} {format(pay.p25, fmt)} – {format(pay.p75, fmt)}**"
        )
    else:
        lines.append("- Salary range: **Insufficient pay data** (< 5 disclosed non-predicted postings)")

    if brief.top_employers:
        lines.extend(["", "### Top Hiring Employers", "| Employer | Postings | Share |", "| --- | ---: | ---: |"])
        for emp in brief.top_employers:
            lines.append(f"| {emp.company} | {emp.count} | {emp.share_pct}% |")

    if brief.top_skills:
        lines.extend(["", "### Top Skills (Title + Snippet)", "| Skill | Frequency | Share |", "| --- | --- | ---: |"])
        for sk in brief.top_skills:
            lines.append(f"| {sk.skill} | seen in {sk.count} of {sk.total_postings} snippets | {sk.share_pct}% |")

    rn = brief.run_notes
    lines.extend(
        [
            "",
            "## Run Notes",
            f"- Unique postings fetched: **{rn.postings_fetched_unique}** | Relevant postings analysed: **{rn.postings_relevant}**",
            f"- Search broadening retries used: **{rn.broaden_retries_used}**",
        ]
    )

    if rn.clarifications_qa:
        lines.append("- Clarifying Q&A:")
        for qa in rn.clarifications_qa:
            lines.append(f"  - Round {qa.get('round', '?')}: {qa.get('questions')} → **{qa.get('answer')}**")
    else:
        lines.append("- Clarifying Q&A: None required (clear request)")

    if rn.assumptions:
        lines.append("- Assumptions:")
        for note in rn.assumptions:
            lines.append(f"  - {note}")

    if rn.skipped_salary_notes:
        lines.append("- Salary filtering log:")
        for note in rn.skipped_salary_notes:
            lines.append(f"  - {note}")

    if rn.errors:
        lines.append("- Warnings / Errors:")
        for err in rn.errors:
            lines.append(f"  - {err}")

    return "\n".join(lines) + "\n"


def save_brief_outputs(
    brief: MarketBrief,
    thread_id: str,
    output_dir: Optional[Path] = None,
    file_stem: Optional[str] = None,
) -> dict[str, str]:
    """Save a MarketBrief as both JSON and Markdown, returning their file paths."""
    target_dir = output_dir or OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    stem = file_stem or f"{_slugify(brief.role)}_{_slugify(brief.location)}_{_slugify(thread_id)}"
    json_path = target_dir / f"{stem}.json"
    md_path = target_dir / f"{stem}.md"

    json_path.write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(brief), encoding="utf-8")

    return {"json": str(json_path), "markdown": str(md_path)}
