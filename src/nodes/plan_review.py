"""Optional human-in-the-loop pause node to approve or edit the drafted SearchPlan."""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from src.config import infer_country_code
from src.nodes.plan import build_fetch_messages
from src.state import ScoutState


def review_search_plan(state: ScoutState) -> dict[str, Any]:
    """Pause once so the user can approve or edit title variants, location, or date window."""
    plan = dict(state.get("search_plan") or {})

    decision = interrupt(
        {
            "type": "plan_review",
            "search_plan": plan,
            "prompt": (
                "Approve this search plan (press Enter / 'approve'), or provide updated "
                "comma-separated job title variants:"
            ),
        }
    )

    if isinstance(decision, dict):
        titles = decision.get("title_variants")
        if isinstance(titles, list) and [str(t).strip() for t in titles if str(t).strip()]:
            plan["title_variants"] = [str(t).strip() for t in titles if str(t).strip()][:3]
        if decision.get("location"):
            plan["location"] = str(decision["location"]).strip()
            plan["country_code"] = infer_country_code(plan["location"])[0]
        if decision.get("max_days_old"):
            plan["max_days_old"] = max(7, min(90, int(decision["max_days_old"])))
        if decision.get("target_count"):
            plan["target_count"] = max(20, min(250, int(decision["target_count"])))
        note = f"User edited search plan before fetch: {plan['title_variants']} in {plan['location']} ({plan['max_days_old']}d)."
        return {
            "search_plan": plan,
            "fetch_messages": build_fetch_messages(plan),
            "assumptions": [note],
        }

    text = str(decision or "").strip()
    if not text or text.lower() in {"approve", "approved", "yes", "y", "ok", "skip"}:
        return {"assumptions": ["User approved drafted search plan."]}

    edited_titles = [part.strip() for part in text.split(",") if part.strip()][:3]
    if edited_titles:
        plan["title_variants"] = edited_titles
    return {
        "search_plan": plan,
        "fetch_messages": build_fetch_messages(plan),
        "assumptions": [f"User customized search plan titles to: {plan['title_variants']}."],
    }
