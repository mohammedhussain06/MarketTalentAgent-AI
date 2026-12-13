"""Minimal, professional Streamlit UI for the Talent Market Scout Agent."""

from __future__ import annotations

import uuid
from typing import Any

import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from src.config import (
    CONFIDENCE_HIGH_MIN,
    CONFIDENCE_MEDIUM_MIN,
    MAX_CONCURRENCY,
    MIN_DISCLOSED_SALARIES,
)
from src.graph import build_graph, build_initial_state, extract_interrupt_payload
from src.memory import create_preference_store
from src.render import render_markdown
from src.schemas import MarketBrief

st.set_page_config(
    page_title="Talent Market Scout",
    page_icon="🧭",
    layout="wide",
)


@st.cache_resource
def get_scout_graph():
    """Keep compiled StateGraph, InMemorySaver, and InMemoryStore across Streamlit reruns."""
    return build_graph(checkpointer=InMemorySaver(), store=create_preference_store())


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "thread_id": None,
        "pending_interrupt": None,
        "brief_result": None,
        "run_error": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _confidence_badge(level: str) -> str:
    colors = {
        "High": "🟢 **High**",
        "Medium": "🟡 **Medium**",
        "Low": "🔴 **Low**",
    }
    return colors.get(level, level)


def _outlook_badge(rating: str) -> str:
    colors = {
        "Favourable": "🟢 Favourable",
        "Competitive": "🟡 Competitive",
        "Hard to fill": "🔴 Hard to fill",
    }
    return colors.get(rating, rating)


def _run_graph_start(
    role: str,
    location: str,
    seniority: str,
    work_mode: str,
    currency: str,
    user_id: str,
    review_plan: bool,
) -> None:
    graph = get_scout_graph()
    thread_id = f"ui-{uuid.uuid4().hex[:8]}"
    clean_user = user_id.strip() or "default"
    st.session_state.thread_id = thread_id
    st.session_state.user_id = clean_user
    st.session_state.pending_interrupt = None
    st.session_state.brief_result = None
    st.session_state.run_error = None

    config = {
        "configurable": {"thread_id": thread_id, "user_id": clean_user},
        "max_concurrency": MAX_CONCURRENCY,
    }
    initial_state = build_initial_state(
        role=role,
        location=location,
        seniority=seniority.strip() or None,
        work_mode=None if work_mode == "Any" else work_mode.lower(),
        currency=currency.strip().upper() or None,
        user_id=clean_user,
        review_plan=review_plan,
    )

    try:
        result = graph.invoke(initial_state, config=config)
        payload = extract_interrupt_payload(graph, config, result)
        if payload is not None:
            st.session_state.pending_interrupt = payload
        else:
            st.session_state.brief_result = result
    except Exception as exc:
        st.session_state.run_error = f"Run failed: {exc}"


def _resume_graph(answer: Any) -> None:
    graph = get_scout_graph()
    thread_id = st.session_state.thread_id
    if not thread_id:
        st.session_state.run_error = "Missing thread ID for resume. Please start a new search."
        return

    config = {
        "configurable": {"thread_id": thread_id, "user_id": st.session_state.get("user_id", "default")},
        "max_concurrency": MAX_CONCURRENCY,
    }
    resume_val = answer if isinstance(answer, dict) else (str(answer).strip() or "skip")
    try:
        result = graph.invoke(Command(resume=resume_val), config=config)
        payload = extract_interrupt_payload(graph, config, result)
        if payload is not None:
            st.session_state.pending_interrupt = payload
        else:
            st.session_state.pending_interrupt = None
            st.session_state.brief_result = result
    except Exception as exc:
        st.session_state.run_error = f"Resume failed: {exc}"


def _render_brief_view(result: dict[str, Any]) -> None:
    brief_dict = result.get("brief")
    if not brief_dict:
        st.error("No brief was generated.")
        return

    brief = MarketBrief.model_validate(brief_dict)
    demand = brief.demand_summary
    pay = brief.pay_summary

    st.subheader(f"{brief.role} — {brief.location}")
    st.caption(
        f"Data Source: {brief.data_source} (`country={brief.country_code}`) | "
        f"Thread: `{st.session_state.thread_id}`"
    )

    # Top KPI Row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Relevant Postings", demand.get("relevant_postings", 0))
    col2.metric("Hiring Outlook", _outlook_badge(brief.hiring_outlook.rating))
    median_str = (
        f"{pay.currency} {pay.median:,.0f}"
        if pay.status == "ok" and pay.median is not None
        else "Insufficient pay data"
    )
    col3.metric("Median Annual Pay", median_str)
    col4.metric("Unique Employers", demand.get("unique_employers", 0))

    # Executive Summary & Outlook
    st.markdown("### Executive Summary")
    st.write(brief.summary)

    st.info(
        f"**Hiring Outlook — {brief.hiring_outlook.rating}:** {brief.hiring_outlook.reason}\n\n"
        f"*{brief.hiring_outlook.demand_only_note}*"
    )

    # Insights with Confidence Badges & Traceable Posting IDs
    st.markdown("### Key Insights")
    for ins in brief.insights:
        with st.container(border=True):
            header_cols = st.columns([3, 1, 1])
            header_cols[0].markdown(f"**{ins.title}**")
            header_cols[1].markdown(_confidence_badge(ins.confidence))
            header_cols[2].markdown(f"`{ins.supporting_postings_count}` postings")
            st.write(ins.finding)
            if ins.posting_ids:
                with st.expander(f"Evidence posting IDs ({len(ins.posting_ids)})"):
                    st.code(", ".join(ins.posting_ids), language="text")

    # Recommendations & Compensation Details
    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown("### Recommendations")
        st.markdown(f"- **Suggested Job Title:** {brief.recommendations.job_title}")
        st.markdown(f"- **Recommended Salary Band:** {brief.recommendations.salary_band}")
        st.markdown("- **Top Skills to Lead With:**")
        for s in brief.recommendations.top_skills:
            st.markdown(f"  - {s}")
        st.caption(brief.recommendations.snippet_undercount_note)

    with right_col:
        st.markdown("### Compensation Snapshot")
        st.markdown(f"- **Currency / Period:** {pay.currency} ({pay.period})")
        st.markdown(
            f"- **Disclosed Non-Predicted:** {pay.disclosed_count} ({pay.disclosure_share_pct}%)"
        )
        st.markdown(f"- **Adzuna-Predicted Excluded:** {pay.predicted_excluded_count}")
        if pay.status == "ok" and pay.p25 is not None and pay.p75 is not None and pay.median is not None:
            st.markdown(f"- **25th Percentile:** {pay.currency} {pay.p25:,.0f}")
            st.markdown(f"- **Median (50th):** {pay.currency} {pay.median:,.0f}")
            st.markdown(f"- **75th Percentile:** {pay.currency} {pay.p75:,.0f}")
        else:
            st.warning(
                f"Insufficient pay data (fewer than {MIN_DISCLOSED_SALARIES} non-predicted disclosed salaries)."
            )

    # Tables: Skills & Employers
    tbl_left, tbl_right = st.columns(2)
    with tbl_left:
        st.markdown("### Top Skills (Title + Snippet)")
        if brief.top_skills:
            st.dataframe(
                [
                    {
                        "Skill": s.skill,
                        "Snippets": f"{s.count} / {s.total_postings}",
                        "Share %": s.share_pct,
                    }
                    for s in brief.top_skills
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("No recurring skills extracted.")

    with tbl_right:
        st.markdown("### Top Hiring Employers")
        if brief.top_employers:
            st.dataframe(
                [
                    {
                        "Employer": e.company,
                        "Postings": e.count,
                        "Share %": e.share_pct,
                    }
                    for e in brief.top_employers
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("No employer data available.")

    # Export Buttons
    st.markdown("### Export Market Brief")
    dl_col1, dl_col2 = st.columns(2)
    md_content = render_markdown(brief)
    json_content = brief.model_dump_json(indent=2)
    slug = f"{brief.role}_{brief.location}".lower().replace(" ", "-")
    dl_col1.download_button(
        "Download Markdown (.md)",
        data=md_content,
        file_name=f"{slug}.md",
        mime="text/markdown",
        use_container_width=True,
    )
    dl_col2.download_button(
        "Download JSON (.json)",
        data=json_content,
        file_name=f"{slug}.json",
        mime="application/json",
        use_container_width=True,
    )

    # Run Notes
    rn = brief.run_notes
    with st.expander("Run Notes & Audit Trail"):
        st.markdown(
            f"- **Unique Postings Fetched:** {rn.postings_fetched_unique}  \n"
            f"- **Relevant Postings Analysed:** {rn.postings_relevant}  \n"
            f"- **Search Broadening Retries:** {rn.broaden_retries_used}"
        )
        if rn.clarifications_qa:
            st.markdown("**Clarifying Q&A:**")
            for qa in rn.clarifications_qa:
                st.markdown(f"- Round {qa.get('round')}: {qa.get('questions')} → **{qa.get('answer')}**")
        if rn.assumptions:
            st.markdown("**Assumptions:**")
            for note in rn.assumptions:
                st.markdown(f"- {note}")
        if rn.skipped_salary_notes:
            st.markdown("**Salary Filtering Log:**")
            for note in rn.skipped_salary_notes:
                st.markdown(f"- {note}")
        if rn.errors:
            st.markdown("**Warnings / Errors:**")
            for err in rn.errors:
                st.markdown(f"- {err}")


def main() -> None:
    _init_session_state()

    st.title("🧭 Talent Market Scout")
    st.markdown(
        "Turn a hiring request into an evidence-backed market brief powered by **LangGraph** and **Adzuna Jobs API**."
    )

    with st.sidebar:
        st.header("Hiring Request")
        with st.form("request_form"):
            role = st.text_input("Role *", placeholder="e.g. Data Analyst or Engineer")
            location = st.text_input("Location *", placeholder="e.g. Bangalore or Texas")
            seniority = st.text_input("Seniority (optional)", placeholder="e.g. Senior")
            work_mode = st.selectbox("Work Mode (optional)", ["Any", "Remote", "Hybrid", "On-site"])
            currency = st.text_input("Currency (optional)", placeholder="e.g. INR, USD")
            user_id = st.text_input("Profile ID (memory)", value="default", help="Remembers currency & work mode across runs.")
            review_plan = st.checkbox(
                "Review search plan before fetching",
                value=False,
                help="Pause once after planning so you can approve or edit query titles.",
            )
            submitted = st.form_submit_button("Run Market Scout", type="primary", use_container_width=True)

        if st.button("Reset Session", use_container_width=True):
            st.session_state.thread_id = None
            st.session_state.pending_interrupt = None
            st.session_state.brief_result = None
            st.session_state.run_error = None
            st.rerun()

        with st.expander("Confidence Thresholds"):
            st.markdown(
                f"- **High:** >= {CONFIDENCE_HIGH_MIN} postings  \n"
                f"- **Medium:** {CONFIDENCE_MEDIUM_MIN}–{CONFIDENCE_HIGH_MIN - 1} postings  \n"
                f"- **Low:** < {CONFIDENCE_MEDIUM_MIN} postings  \n"
                "- Downgraded 1 tier when evidence is mixed or truncated."
            )

    if submitted:
        if not role.strip() or not location.strip():
            st.error("Please enter both a **Role** and a **Location**.")
        else:
            with st.spinner("Assessing request and scouting Adzuna postings..."):
                _run_graph_start(role, location, seniority, work_mode, currency, user_id, review_plan)

    if st.session_state.run_error:
        st.error(st.session_state.run_error)

    if st.session_state.pending_interrupt is not None:
        payload = st.session_state.pending_interrupt
        if payload.get("type") == "plan_review":
            plan = payload.get("search_plan") or {}
            st.info("Search Plan Review — Approve or adjust queries before calling Adzuna")
            with st.form("plan_review_form"):
                titles_csv = st.text_input(
                    "Title Variants (comma-separated, up to 3)",
                    value=", ".join(plan.get("title_variants", [])),
                )
                edited_loc = st.text_input("Location", value=plan.get("location", ""))
                edited_days = st.number_input(
                    "Max Days Old",
                    min_value=7,
                    max_value=90,
                    value=int(plan.get("max_days_old", 30)),
                )
                approve_clicked = st.form_submit_button(
                    "Approve & Fetch Postings", type="primary", use_container_width=True
                )

            if approve_clicked:
                with st.spinner("Fetching and analysing postings..."):
                    _resume_graph(
                        {
                            "title_variants": [t.strip() for t in titles_csv.split(",") if t.strip()],
                            "location": edited_loc.strip(),
                            "max_days_old": int(edited_days),
                        }
                    )
                    st.rerun()
        else:
            st.warning(f"Clarification Needed — Round {payload.get('round', 1)} of 2")
            for idx, question in enumerate(payload.get("questions", []), start=1):
                st.markdown(f"**{idx}.** {question}")

            with st.form("clarify_form"):
                answer = st.text_input(
                    "Your answer",
                    placeholder="Type your clarification (e.g. 'Backend Python Engineer in Austin')...",
                )
                col_a, col_b = st.columns([1, 1])
                resume_clicked = col_a.form_submit_button("Submit & Resume", type="primary", use_container_width=True)
                skip_clicked = col_b.form_submit_button("Skip / Use Defaults", use_container_width=True)

            if resume_clicked:
                with st.spinner("Resuming scout pipeline..."):
                    _resume_graph(answer)
                    st.rerun()
            elif skip_clicked:
                with st.spinner("Applying sensible defaults and resuming..."):
                    _resume_graph("skip")
                    st.rerun()

    elif st.session_state.brief_result is not None:
        _render_brief_view(st.session_state.brief_result)

    else:
        st.markdown(
            """
            #### How it works
            1. **Clear requests** (e.g., `Data Analyst`, `Bangalore`) go straight to Adzuna search and batch analysis.
            2. **Ambiguous requests** (e.g., `Engineer`, `Texas`) pause here to ask 1–3 targeted questions, then resume on the same checkpointed thread.
            3. **Deterministic math** computes every count, percentile, confidence tag, and hiring outlook directly from real Adzuna postings.
            """
        )


if __name__ == "__main__":
    main()
