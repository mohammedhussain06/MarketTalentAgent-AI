"""Calm B2B Streamlit UI for the Talent Market Scout Agent."""

from __future__ import annotations

import html
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from src.config import MAX_CONCURRENCY
from src.graph import build_graph, build_initial_state
from src.memory import create_preference_store
from src.render import render_markdown
from src.schemas import MarketBrief

st.set_page_config(
    page_title="Talent Market Scout",
    layout="wide",
)

_CSS_PATH = Path(".streamlit/styles.css")


def _inject_css() -> None:
    if _CSS_PATH.exists():
        st.markdown(f"<style>{_CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_resource
def get_scout_graph():
    """Keep compiled StateGraph, InMemorySaver, and InMemoryStore across Streamlit reruns."""
    return build_graph(checkpointer=InMemorySaver(), store=create_preference_store())


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "thread_id": f"ui-{uuid.uuid4().hex[:8]}",
        "pending_interrupt": None,
        "brief_state": None,
        "brief_date": None,
        "progress_steps": [],
        "last_request": None,
        "last_resume_answer": None,
        "run_error": None,
        "form_role": "",
        "form_location": "",
        "form_seniority": "",
        "form_work_mode": "",
        "form_currency": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _reset_session() -> None:
    st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
    st.session_state.pending_interrupt = None
    st.session_state.brief_state = None
    st.session_state.brief_date = None
    st.session_state.progress_steps = []
    st.session_state.last_request = None
    st.session_state.last_resume_answer = None
    st.session_state.run_error = None
    st.session_state.form_role = ""
    st.session_state.form_location = ""
    st.session_state.form_seniority = ""
    st.session_state.form_work_mode = ""
    st.session_state.form_currency = ""


def _badge_html(label: str, kind: str) -> str:
    css_class = {
        "High": "status-green",
        "Favourable": "status-green",
        "Medium": "status-amber",
        "Competitive": "status-amber",
        "Low": "status-grey",
        "Hard to fill": "status-red",
    }.get(kind, "status-grey")
    return f'<span class="status-badge {css_class}">{html.escape(label)}</span>'


def _friendly_error_message(exc: Exception) -> str:
    msg = str(exc)
    lowered = msg.lower()
    if "gemini_api_key" in lowered or "google_api_key" in lowered or "api key" in lowered:
        return (
            "The Gemini API key is missing or invalid. Check your .env configuration and try again."
        )
    if "429" in lowered or "rate limit" in lowered or "quota" in lowered:
        return "The AI or jobs service is temporarily rate-limited. Wait a moment and try again."
    if "timeout" in lowered or "timed out" in lowered:
        return "The request timed out while waiting on an external service. Please try again."
    return "Something went wrong while generating the market brief. Please try again."


def _format_step_update(node_name: str, update: dict[str, Any]) -> str | None:
    if node_name == "intake_and_assess":
        if update.get("needs_clarification"):
            return "Assessed request — clarification needed before searching"
        return f"Assessed request — {update.get('role', 'role')} in {update.get('location', 'location')}"
    if node_name == "clarify_human":
        return "Recorded clarification answers"
    if node_name == "plan_search":
        plan = update.get("search_plan") or {}
        titles = ", ".join(plan.get("title_variants") or [])
        days = plan.get("max_days_old", 30)
        return f"Planned search — titles: {titles} (last {days} days)"
    if node_name == "review_search_plan":
        return "Confirmed search plan"
    if node_name == "fetch_agent":
        return "Evaluating Adzuna search queries"
    if node_name == "fetch_tools":
        count = len(update.get("raw_postings") or [])
        return f"Fetched postings from Adzuna — {count} collected so far"
    if node_name == "dedupe_postings":
        count = len(update.get("raw_postings") or [])
        return f"Deduplicated postings — {count} unique postings"
    if node_name == "analyze_batch":
        count = len(update.get("batch_results") or [])
        return f"Analysed posting batch — {count} postings evaluated"
    if node_name == "compute_stats":
        rel = (update.get("computed_stats") or {}).get("relevant_count", 0)
        return f"Computed market statistics — {rel} relevant postings"
    if node_name == "broaden_search":
        attempt = update.get("broaden_count", 1)
        return f"Broadening search — retry {attempt} of 2"
    if node_name == "write_brief":
        return "Wrote structured market brief"
    return None


def _execute_stream(input_or_cmd: Any, config: dict[str, Any]) -> None:
    graph = get_scout_graph()
    steps: list[str] = list(st.session_state.progress_steps)

    with st.container(border=True):
        st.markdown("**Run progress**")
        log_placeholder = st.empty()

        def _render_steps() -> None:
            if not steps:
                log_placeholder.markdown('<div class="muted-text">Starting workflow...</div>', unsafe_allow_html=True)
            else:
                items_html = "".join(
                    f'<div class="step-log-line">{idx}. {html.escape(text)}</div>'
                    for idx, text in enumerate(steps, start=1)
                )
                log_placeholder.markdown(items_html, unsafe_allow_html=True)

        _render_steps()

        interrupt_payload = None
        for chunk in graph.stream(input_or_cmd, config=config, stream_mode="updates"):
            if not isinstance(chunk, dict):
                continue
            if "__interrupt__" in chunk:
                intr = chunk["__interrupt__"]
                if intr:
                    first = intr[0]
                    interrupt_payload = getattr(first, "value", first)
                continue

            for node_name, update in chunk.items():
                if isinstance(update, dict):
                    line = _format_step_update(node_name, update)
                    if line:
                        steps.append(line)
                        st.session_state.progress_steps = list(steps)
                        _render_steps()

    snapshot = graph.get_state(config)
    if interrupt_payload is None and getattr(snapshot, "interrupts", None):
        first = snapshot.interrupts[0]
        interrupt_payload = getattr(first, "value", first)

    if interrupt_payload is not None:
        st.session_state.pending_interrupt = interrupt_payload
        st.session_state.brief_state = None
    else:
        st.session_state.pending_interrupt = None
        st.session_state.brief_state = dict(snapshot.values)
        st.session_state.brief_date = datetime.now().strftime("%d %b %Y")


def _start_run(role: str, location: str, seniority: str, work_mode: str, currency: str) -> None:
    thread_id = f"ui-{uuid.uuid4().hex[:8]}"
    st.session_state.thread_id = thread_id
    st.session_state.pending_interrupt = None
    st.session_state.brief_state = None
    st.session_state.brief_date = None
    st.session_state.progress_steps = []
    st.session_state.run_error = None
    st.session_state.last_request = {
        "role": role.strip(),
        "location": location.strip(),
        "seniority": seniority.strip(),
        "work_mode": work_mode,
        "currency": currency.strip().upper(),
    }

    config = {
        "configurable": {"thread_id": thread_id, "user_id": "default"},
        "max_concurrency": MAX_CONCURRENCY,
    }
    initial_state = build_initial_state(
        role=role.strip(),
        location=location.strip(),
        seniority=seniority.strip() or None,
        work_mode=work_mode.lower() if work_mode else None,
        currency=currency.strip().upper() or None,
    )

    try:
        _execute_stream(initial_state, config)
    except Exception as exc:
        st.session_state.run_error = _friendly_error_message(exc)


def _resume_run(answer: Any) -> None:
    thread_id = st.session_state.thread_id
    if not thread_id:
        st.session_state.run_error = "Session expired. Please start a new search."
        return

    st.session_state.run_error = None
    st.session_state.last_resume_answer = answer
    config = {
        "configurable": {"thread_id": thread_id, "user_id": "default"},
        "max_concurrency": MAX_CONCURRENCY,
    }
    try:
        _execute_stream(Command(resume=answer), config)
    except Exception as exc:
        st.session_state.run_error = _friendly_error_message(exc)


def _render_request_screen() -> None:
    st.markdown("#### Quick examples")
    ex_col1, ex_col2, _ = st.columns([1.4, 1.4, 3.2])
    run_example: tuple[str, str] | None = None
    if ex_col1.button("Data Analyst, Bangalore", use_container_width=True):
        st.session_state.form_role = "Data Analyst"
        st.session_state.form_location = "Bangalore"
        run_example = ("Data Analyst", "Bangalore")
    if ex_col2.button("Engineer, Texas", use_container_width=True):
        st.session_state.form_role = "Engineer"
        st.session_state.form_location = "Texas"
        run_example = ("Engineer", "Texas")

    with st.container(border=True):
        st.markdown("#### Hiring request")
        with st.form("request_form"):
            col_role, col_loc = st.columns(2)
            role = col_role.text_input(
                "Role (required)",
                value=st.session_state.form_role,
                placeholder="e.g. Data Analyst",
            )
            location = col_loc.text_input(
                "Location (required)",
                value=st.session_state.form_location,
                placeholder="e.g. Bangalore",
            )

            with st.expander("More options", expanded=False):
                opt1, opt2, opt3 = st.columns(3)
                seniority = opt1.text_input(
                    "Seniority",
                    value=st.session_state.form_seniority,
                    placeholder="e.g. Senior",
                )
                work_mode_options = ["", "Remote", "Hybrid", "On-site"]
                current_mode = (
                    st.session_state.form_work_mode
                    if st.session_state.form_work_mode in work_mode_options
                    else ""
                )
                work_mode = opt2.selectbox(
                    "Work mode",
                    options=work_mode_options,
                    index=work_mode_options.index(current_mode),
                    format_func=lambda v: "Any" if v == "" else v,
                )
                currency = opt3.text_input(
                    "Currency",
                    value=st.session_state.form_currency,
                    placeholder="e.g. INR, USD",
                )

            submitted = st.form_submit_button("Generate brief", type="primary")

    if run_example is not None:
        _start_run(run_example[0], run_example[1], "", "", "")
        st.rerun()

    if submitted:
        st.session_state.form_role = role
        st.session_state.form_location = location
        st.session_state.form_seniority = seniority
        st.session_state.form_work_mode = work_mode
        st.session_state.form_currency = currency

        if not role.strip() or not location.strip():
            st.error("Please enter both a job role and a location before generating a brief.")
        else:
            _start_run(role, location, seniority, work_mode, currency)
            st.rerun()


def _render_clarify_screen() -> None:
    payload = st.session_state.pending_interrupt or {}
    last_req = st.session_state.last_request or {}

    req_parts = [f"**Role:** {last_req.get('role', '')}", f"**Location:** {last_req.get('location', '')}"]
    if last_req.get("seniority"):
        req_parts.append(f"**Seniority:** {last_req['seniority']}")
    if last_req.get("work_mode"):
        req_parts.append(f"**Work mode:** {last_req['work_mode']}")
    if last_req.get("currency"):
        req_parts.append(f"**Currency:** {last_req['currency']}")

    with st.container(border=True):
        st.caption("Original request")
        st.markdown(" &nbsp;|&nbsp; ".join(req_parts))

    if payload.get("type") == "plan_review":
        plan = payload.get("search_plan") or {}
        with st.container(border=True):
            st.markdown("#### Review search plan")
            with st.form("plan_review_form"):
                titles = st.text_input(
                    "Job title variants (comma-separated)",
                    value=", ".join(plan.get("title_variants", [])),
                )
                loc = st.text_input("Search location", value=plan.get("location", ""))
                days = st.number_input(
                    "Maximum posting age (days)",
                    min_value=7,
                    max_value=90,
                    value=int(plan.get("max_days_old", 30)),
                )
                cont = st.form_submit_button("Continue", type="primary")
        if cont:
            _resume_run(
                {
                    "title_variants": [t.strip() for t in titles.split(",") if t.strip()],
                    "location": loc.strip(),
                    "max_days_old": int(days),
                }
            )
            st.rerun()
        return

    questions: list[str] = list(payload.get("questions") or [])[:3]
    round_num = payload.get("round", 1)

    with st.container(border=True):
        st.markdown(f"#### Clarify your request (Round {round_num} of 2)")
        st.caption("Answer the questions below so the market brief targets the right postings.")

        with st.form("clarify_form"):
            answers: list[str] = []
            for idx, q in enumerate(questions):
                ans = st.text_input(
                    q,
                    key=f"clarify_q_{round_num}_{idx}",
                    placeholder="Leave blank to apply a sensible default",
                )
                answers.append(ans)
            submitted = st.form_submit_button("Continue", type="primary")

    if submitted:
        paired = [
            f"{q} -> {ans.strip()}"
            for q, ans in zip(questions, answers)
            if ans.strip()
        ]
        resume_text = "; ".join(paired) if paired else "skip"
        _resume_run(resume_text)
        st.rerun()


def _render_brief_screen() -> None:
    state_vals = st.session_state.brief_state or {}
    brief_dict = state_vals.get("brief")
    if not brief_dict:
        st.error("No brief was generated for this run. Please try again.")
        return

    brief = MarketBrief.model_validate(brief_dict)
    demand = brief.demand_summary
    pay = brief.pay_summary
    rn = brief.run_notes
    raw_postings = state_vals.get("raw_postings") or []
    postings_by_id = {str(p.get("id")): p for p in raw_postings if p.get("id")}

    # Edge-case banners (zero postings, retries used up, non-fatal API warnings)
    if rn.postings_relevant == 0:
        st.warning(
            "No matching postings were found on Adzuna for this search, even after broadening criteria. "
            "Consider widening the location or using a more common job title."
        )
    elif rn.broaden_retries_used >= 2 and rn.postings_relevant < 15:
        st.info(
            f"All {rn.broaden_retries_used} search-broadening retries were used, returning "
            f"{rn.postings_relevant} relevant posting(s). Treat low-count insights as directional."
        )

    if rn.errors:
        st.warning(
            "Some external requests returned warnings during this run. "
            "See Run notes below for details."
        )

    # 1. Header: role, location, date, hiring outlook badge + one-line reason
    run_date = st.session_state.brief_date or datetime.now().strftime("%d %b %Y")
    outlook_badge = _badge_html(brief.hiring_outlook.rating, brief.hiring_outlook.rating)
    with st.container(border=True):
        st.markdown(f"### {html.escape(brief.role)} — {html.escape(brief.location)}")
        st.markdown(
            f'<div class="brief-header-meta">Generated {html.escape(run_date)} &nbsp;|&nbsp; '
            f'Country: {html.escape(brief.country_code.upper())} &nbsp;|&nbsp; '
            f'Hiring outlook: {outlook_badge}</div>',
            unsafe_allow_html=True,
        )
        st.write(brief.hiring_outlook.reason)
        st.caption(brief.hiring_outlook.demand_only_note)

    # 2. Summary
    st.markdown("#### Summary")
    with st.container(border=True):
        st.write(brief.summary)

    # 3. Four metrics: relevant postings, median pay, middle 50% range, share disclosing pay
    st.markdown("#### Key metrics")
    has_pay = (
        pay.status == "ok"
        and pay.median is not None
        and pay.p25 is not None
        and pay.p75 is not None
    )
    fmt = ",.2f" if pay.period == "hourly" else ",.0f"
    unit_suffix = f" ({pay.period})" if has_pay and pay.period != "annual" else ""
    median_display = f"{pay.currency} {format(pay.median, fmt)}{unit_suffix}" if has_pay else "Insufficient pay data"
    range_display = (
        f"{pay.currency} {format(pay.p25, fmt)} – {format(pay.p75, fmt)}{unit_suffix}"
        if has_pay
        else "Insufficient pay data"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Relevant postings", f"{demand.get('relevant_postings', 0)}")
    m2.metric("Median pay", median_display)
    m3.metric("Middle 50% range", range_display)
    m4.metric("Share disclosing pay", f"{pay.disclosure_share_pct:.1f}%")

    # 4. Insights as cards with confidence badge, supporting count, expandable source links
    st.markdown("#### Insights")
    for ins in brief.insights:
        badge = _badge_html(f"Confidence: {ins.confidence}", ins.confidence)
        with st.container(border=True):
            top_left, top_right = st.columns([3, 1.4])
            top_left.markdown(f"**{ins.title}**")
            top_right.markdown(
                f'<div style="text-align:right;">{badge} &nbsp; '
                f'<span class="muted-text">{ins.supporting_postings_count} postings</span></div>',
                unsafe_allow_html=True,
            )
            st.write(ins.finding)

            if ins.posting_ids:
                with st.expander(f"Source posting links ({len(ins.posting_ids)})", expanded=False):
                    shown_ids = ins.posting_ids[:25]
                    for pid in shown_ids:
                        p = postings_by_id.get(str(pid))
                        if p:
                            title = p.get("title") or "Untitled posting"
                            company = p.get("company") or "Unknown employer"
                            url = (p.get("redirect_url") or "").strip()
                            if url:
                                st.markdown(f"- [{title} — {company}]({url})")
                            else:
                                st.markdown(f"- {title} — {company} (`ID: {pid}`)")
                        else:
                            st.markdown(f"- Posting ID `{pid}`")
                    if len(ins.posting_ids) > 25:
                        st.caption(f"Showing first 25 of {len(ins.posting_ids)} supporting postings.")

    # 5. Top skills (horizontal bar chart) and Top employers (table)
    st.markdown("#### Skills & employers")
    left_col, right_col = st.columns(2)

    with left_col:
        with st.container(border=True):
            st.markdown("**Top skills (title + snippet)**")
            if brief.top_skills:
                chart_rows = [
                    {"Skill": s.skill, "Postings": s.count}
                    for s in brief.top_skills
                ]
                st.bar_chart(
                    chart_rows,
                    x="Skill",
                    y="Postings",
                    horizontal=True,
                    sort=False,
                    color="#4F46E5",
                )
                st.caption(brief.recommendations.snippet_undercount_note)
            else:
                st.caption("No recurring skills were extracted from the available postings.")

    with right_col:
        with st.container(border=True):
            st.markdown("**Top employers**")
            if brief.top_employers:
                employer_rows = [
                    {
                        "Employer": e.company,
                        "Postings": e.count,
                        "Share": f"{e.share_pct:.1f}%",
                    }
                    for e in brief.top_employers
                ]
                st.dataframe(employer_rows, use_container_width=True, hide_index=True)
            else:
                st.caption("No employer concentration data available.")

    # 6. Recommendations: job title, salary band, lead skills
    st.markdown("#### Recommendations")
    with st.container(border=True):
        rec_c1, rec_c2 = st.columns(2)
        rec_c1.markdown("**Recommended job title**")
        rec_c1.write(brief.recommendations.job_title)
        rec_c2.markdown("**Recommended salary band**")
        rec_c2.write(brief.recommendations.salary_band)

        st.markdown("**Lead skills for the job description**")
        for skill_line in brief.recommendations.top_skills:
            st.markdown(f"- {skill_line}")

    # 7. Run notes, collapsed
    with st.expander("Run notes", expanded=False):
        st.markdown(
            f"- **Unique postings fetched:** {rn.postings_fetched_unique}\n"
            f"- **Relevant postings analysed:** {rn.postings_relevant}\n"
            f"- **Broadening retries used:** {rn.broaden_retries_used}"
        )
        if rn.clarifications_qa:
            st.markdown("**Clarifying questions & answers**")
            for qa in rn.clarifications_qa:
                st.markdown(
                    f"- Round {qa.get('round', '?')}: {qa.get('questions')} — **{qa.get('answer')}**"
                )
        if rn.assumptions:
            st.markdown("**Assumptions**")
            for note in rn.assumptions:
                st.markdown(f"- {note}")
        if rn.skipped_salary_notes:
            st.markdown("**Compensation filtering log**")
            for note in rn.skipped_salary_notes:
                st.markdown(f"- {note}")
        if rn.errors:
            st.markdown("**Warnings**")
            for err in rn.errors:
                st.markdown(f"- {err}")

    # 8. Download buttons for JSON and Markdown
    st.markdown("#### Export")
    dl1, dl2, _ = st.columns([1.2, 1.2, 3.6])
    slug = f"{brief.role}_{brief.location}".lower().replace(" ", "-")
    dl1.download_button(
        "Download JSON",
        data=brief.model_dump_json(indent=2),
        file_name=f"{slug}.json",
        mime="application/json",
        use_container_width=True,
    )
    dl2.download_button(
        "Download Markdown",
        data=render_markdown(brief),
        file_name=f"{slug}.md",
        mime="text/markdown",
        use_container_width=True,
    )

    # 9. Footer crediting Adzuna with a link
    st.markdown(
        '<div class="footer-credit">Data source: '
        '<a href="https://www.adzuna.com/" target="_blank" rel="noopener noreferrer">Adzuna Jobs API</a>. '
        'Metrics reflect active job-posting demand only.</div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    _init_session_state()
    _inject_css()

    # Header bar with "New search" button
    head_left, head_right = st.columns([4, 1], vertical_alignment="center")
    with head_left:
        st.title("Talent Market Scout")
        st.markdown(
            '<div class="muted-text">Evidence-backed hiring market briefs from live job postings.</div>',
            unsafe_allow_html=True,
        )
    with head_right:
        if st.button("New search", use_container_width=True):
            _reset_session()
            st.rerun()

    st.write("")

    # Error state with plain-English message and "Try again"
    if st.session_state.run_error:
        with st.container(border=True):
            st.error(st.session_state.run_error)
            if (st.session_state.last_request or st.session_state.last_resume_answer) and st.button(
                "Try again", type="primary"
            ):
                if st.session_state.pending_interrupt is not None and st.session_state.last_resume_answer is not None:
                    _resume_run(st.session_state.last_resume_answer)
                elif st.session_state.last_request:
                    req = st.session_state.last_request
                    _start_run(
                        req["role"],
                        req["location"],
                        req["seniority"],
                        req["work_mode"],
                        req["currency"],
                    )
                st.rerun()

    if st.session_state.pending_interrupt is not None:
        _render_clarify_screen()
    elif st.session_state.brief_state is not None:
        _render_brief_screen()
    else:
        _render_request_screen()


if __name__ == "__main__":
    main()
