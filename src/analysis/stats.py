"""Pure-Python deterministic market statistics, confidence tags, and hiring outlook."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from src.analysis.skills import aggregate_skills
from src.config import (
    CONFIDENCE_HIGH_MIN,
    CONFIDENCE_MEDIUM_MIN,
    DEFAULT_CURRENCY_BY_COUNTRY,
    MIN_DISCLOSED_SALARIES,
)

# Explicit period detection patterns in title + snippet text
_HOURLY_PATTERN = re.compile(r"\b(per\s*hour|hourly|/hr|/hour|an\s*hour)\b", re.IGNORECASE)
_MONTHLY_PATTERN = re.compile(r"\b(per\s*month|monthly|/month|/mo|p\.m\.)\b", re.IGNORECASE)
_DAILY_PATTERN = re.compile(r"\b(per\s*day|daily|/day)\b", re.IGNORECASE)
_ANNUAL_PATTERN = re.compile(
    r"\b(per\s*annum|annual|annually|/year|/yr|p\.a\.|lpa|lakhs?\s*per\s*annum)\b",
    re.IGNORECASE,
)


def compute_percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0-100) from a pre-sorted non-empty list."""
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (pct / 100.0) * (len(sorted_values) - 1)
    low_idx = int(pos)
    high_idx = min(low_idx + 1, len(sorted_values) - 1)
    frac = pos - low_idx
    return float(sorted_values[low_idx] + frac * (sorted_values[high_idx] - sorted_values[low_idx]))


def compute_confidence(supporting_count: int, mixed: bool = False) -> Literal["High", "Medium", "Low"]:
    """Assign High/Medium/Low confidence from config thresholds, downgrading once if mixed."""
    if supporting_count >= CONFIDENCE_HIGH_MIN:
        level: Literal["High", "Medium", "Low"] = "High"
    elif supporting_count >= CONFIDENCE_MEDIUM_MIN:
        level = "Medium"
    else:
        level = "Low"

    if mixed:
        if level == "High":
            return "Medium"
        if level == "Medium":
            return "Low"
    return level


def _parse_created_days_ago(created_str: str, now: datetime) -> Optional[int]:
    """Parse Adzuna ISO-8601 timestamp into integer days ago."""
    if not created_str:
        return None
    try:
        normalized = created_str.replace("Z", "+00:00")
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = now - dt.astimezone(timezone.utc)
        return max(0, delta.days)
    except ValueError:
        return None


def classify_salary_period(
    sal_min: Optional[float],
    sal_max: Optional[float],
    currency: str,
    text: str,
) -> Literal["annual", "hourly", "monthly", "daily", "unclear"]:
    """Determine pay period conservatively; return 'unclear' whenever ambiguous."""
    values = [float(v) for v in (sal_min, sal_max) if v is not None and float(v) > 0]
    if not values:
        return "unclear"
    midpoint = sum(values) / len(values)

    has_hourly = bool(_HOURLY_PATTERN.search(text))
    has_monthly = bool(_MONTHLY_PATTERN.search(text))
    has_daily = bool(_DAILY_PATTERN.search(text))
    has_annual = bool(_ANNUAL_PATTERN.search(text))

    # Conflicting explicit period cues in the same snippet -> unclear
    cue_count = sum([has_hourly, has_monthly, has_daily, has_annual])
    if cue_count > 1:
        return "unclear"

    if has_hourly:
        return "hourly" if midpoint < 1000 else "unclear"
    if has_daily:
        return "daily"
    if has_monthly:
        return "monthly"

    # Numeric sanity checks when text omits an explicit unit
    curr = currency.upper()
    if curr == "INR":
        if midpoint >= 100_000:
            return "annual"
        if midpoint < 1_000:
            return "hourly"
        return "unclear"

    # USD, GBP, CAD, AUD, EUR, SGD
    if midpoint >= 12_000:
        return "annual"
    if midpoint < 200:
        return "hourly"
    return "unclear"


def _format_currency_band(p25: float, p75: float, currency: str, period: str = "annual") -> str:
    """Format a readable salary band in one currency and one period without conversion."""
    unit_map = {
        "annual": "per year",
        "monthly": "per month",
        "daily": "per day",
        "hourly": "per hour",
    }
    unit = unit_map.get(period, f"per {period}")
    if period == "hourly":
        return f"{currency} {p25:,.2f} - {p75:,.2f} {unit}"
    return f"{currency} {round(p25):,.0f} - {round(p75):,.0f} {unit}"


def compute_hiring_outlook(
    relevant_count: int,
    recent_7d_share: float,
    top2_employer_share: float,
    disclosure_share_pct: float,
    disclosed_count: int,
) -> tuple[Literal["Favourable", "Competitive", "Hard to fill"], str]:
    """Transparent rule-based outlook from demand volume, recency, concentration, and pay disclosure."""
    if relevant_count < 10:
        return (
            "Hard to fill",
            (
                f"Low posting volume ({relevant_count} relevant listings) suggests sparse or "
                "narrowly advertised demand; sourcing active candidates may take longer."
            ),
        )

    if relevant_count >= 100 and (disclosure_share_pct < 20.0 or recent_7d_share >= 0.45):
        return (
            "Hard to fill",
            (
                f"High active demand ({relevant_count} postings) paired with "
                f"{disclosure_share_pct:.1f}% pay disclosure signals intense employer competition."
            ),
        )

    if relevant_count >= 50 and top2_employer_share < 0.35 and recent_7d_share >= 0.20:
        return (
            "Competitive",
            (
                f"Broad demand across employers ({relevant_count} postings, top 2 hold "
                f"{top2_employer_share * 100:.1f}% share) means pay and ad clarity matter."
            ),
        )

    if disclosure_share_pct >= 30.0 and disclosed_count >= MIN_DISCLOSED_SALARIES:
        return (
            "Favourable",
            (
                f"Manageable posting volume ({relevant_count} postings) with "
                f"{disclosure_share_pct:.1f}% pay transparency gives clear benchmarking."
            ),
        )

    if relevant_count < 50:
        if recent_7d_share >= 0.35 and disclosed_count < MIN_DISCLOSED_SALARIES:
            return (
                "Competitive",
                (
                    f"Moderate demand ({relevant_count} postings) with {recent_7d_share * 100:.1f}% "
                    f"posted in the last 7 days and limited pay disclosure ({disclosure_share_pct:.1f}%) "
                    "means ad clarity and speed matter."
                ),
            )
        return (
            "Favourable",
            (
                f"Measured posting volume ({relevant_count} postings) indicates manageable competition, "
                f"though {disclosure_share_pct:.1f}% pay disclosure requires salary validation."
            ),
        )

    return (
        "Competitive",
        (
            f"Steady hiring demand ({relevant_count} postings, {recent_7d_share * 100:.1f}% posted "
            "in the last 7 days) indicates active competition among employers."
        ),
    )


def analyze_market_stats(
    raw_postings: list[dict[str, Any]],
    batch_results: list[dict[str, Any]],
    country_code: str,
    requested_currency: Optional[str],
    broaden_count: int,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """Compute every quantitative metric, confidence tag, outlook, and evidence ID list."""
    current_time = now or datetime.now(timezone.utc)

    eval_by_id: dict[str, dict[str, Any]] = {}
    for item in batch_results:
        pid = str(item.get("posting_id") or "")
        if pid:
            eval_by_id[pid] = item

    relevant_postings: list[dict[str, Any]] = []
    irrelevant_count = 0
    skills_by_id: dict[str, list[str]] = {}

    for posting in raw_postings:
        pid = str(posting.get("id") or "")
        ev = eval_by_id.get(pid)
        if ev is not None and not ev.get("is_relevant", True):
            irrelevant_count += 1
            continue
        relevant_postings.append(posting)
        if ev is not None:
            skills_by_id[pid] = list(ev.get("extracted_skills") or [])

    relevant_count = len(relevant_postings)
    relevant_ids = [str(p.get("id") or "") for p in relevant_postings if p.get("id")]

    # --- 1. Demand & Recency ---
    last_7_ids: list[str] = []
    last_14_ids: list[str] = []
    last_30_ids: list[str] = []
    for p in relevant_postings:
        pid = str(p.get("id") or "")
        days_ago = _parse_created_days_ago(p.get("created", ""), current_time)
        if days_ago is None:
            continue
        if days_ago <= 7:
            last_7_ids.append(pid)
        if days_ago <= 14:
            last_14_ids.append(pid)
        if days_ago <= 30:
            last_30_ids.append(pid)

    recent_7d_share = (len(last_7_ids) / relevant_count) if relevant_count else 0.0

    # --- 2. Top Employers ---
    employer_ids: dict[str, list[str]] = defaultdict(list)
    for p in relevant_postings:
        company = (p.get("company") or "Unknown").strip() or "Unknown"
        pid = str(p.get("id") or "")
        if pid:
            employer_ids[company].append(pid)

    ranked_employers = sorted(
        employer_ids.items(),
        key=lambda item: (-len(item[1]), item[0] == "Unknown", item[0].lower()),
    )
    top_employers: list[dict[str, Any]] = []
    for company, ids in ranked_employers[:5]:
        share = round(100.0 * len(ids) / relevant_count, 1) if relevant_count else 0.0
        top_employers.append(
            {
                "company": company,
                "count": len(ids),
                "share_pct": share,
                "posting_ids": ids,
            }
        )

    top2_count = sum(emp["count"] for emp in top_employers[:2])
    top2_employer_share = (top2_count / relevant_count) if relevant_count else 0.0

    # --- 3. Compensation (exclude salary_is_predicted, single currency & single dominant period) ---
    target_currency = (
        requested_currency.strip().upper()
        if requested_currency
        else DEFAULT_CURRENCY_BY_COUNTRY.get(country_code.lower(), "USD")
    )

    predicted_excluded_count = 0
    skipped_salary_notes: list[str] = []
    skipped_reasons: Counter[str] = Counter()
    candidates_by_period: dict[str, list[tuple[float, str]]] = defaultdict(list)

    for p in relevant_postings:
        sal_min = p.get("salary_min")
        sal_max = p.get("salary_max")
        if sal_min is None and sal_max is None:
            continue

        if p.get("salary_is_predicted"):
            predicted_excluded_count += 1
            continue

        posting_currency = (p.get("currency") or target_currency).upper()
        if posting_currency != target_currency:
            skipped_reasons[f"different_currency:{posting_currency}"] += 1
            continue

        text = f"{p.get('title', '')} {p.get('description', '')}"
        period = classify_salary_period(sal_min, sal_max, posting_currency, text)
        if period == "unclear":
            skipped_reasons["period_unclear"] += 1
            continue

        bounds = [float(v) for v in (sal_min, sal_max) if v is not None and float(v) > 0]
        if not bounds:
            continue
        midpoint = sum(bounds) / len(bounds)
        candidates_by_period[period].append((midpoint, str(p.get("id") or "")))

    # Pick the single dominant clear period (tie-break: annual > monthly > hourly > daily)
    period_priority = {"annual": 4, "monthly": 3, "hourly": 2, "daily": 1}
    if candidates_by_period:
        target_period = max(
            candidates_by_period.keys(),
            key=lambda per: (len(candidates_by_period[per]), period_priority.get(per, 0)),
        )
    else:
        target_period = "annual"

    period_midpoints: list[float] = []
    pay_posting_ids: list[str] = []
    for per, entries in candidates_by_period.items():
        if per == target_period:
            for midpoint, pid in entries:
                period_midpoints.append(midpoint)
                if pid:
                    pay_posting_ids.append(pid)
        else:
            skipped_reasons[f"period_{per}"] += len(entries)

    if predicted_excluded_count:
        skipped_salary_notes.append(
            f"Excluded {predicted_excluded_count} posting(s) with Adzuna estimated salaries (salary_is_predicted=True)."
        )
    for reason, cnt in sorted(skipped_reasons.items()):
        skipped_salary_notes.append(
            f"Skipped {cnt} disclosed salary value(s) due to '{reason}' to keep {target_currency} {target_period} data clean."
        )

    disclosed_count = len(period_midpoints)
    disclosure_share_pct = round(100.0 * disclosed_count / relevant_count, 1) if relevant_count else 0.0

    if disclosed_count >= MIN_DISCLOSED_SALARIES:
        sorted_pay = sorted(period_midpoints)
        p25 = round(compute_percentile(sorted_pay, 25), 2)
        median = round(compute_percentile(sorted_pay, 50), 2)
        p75 = round(compute_percentile(sorted_pay, 75), 2)
        pay_status: Literal["ok", "insufficient_pay_data"] = "ok"
        recommended_band_text = _format_currency_band(p25, p75, target_currency, target_period)
    else:
        p25 = None
        median = None
        p75 = None
        pay_status = "insufficient_pay_data"
        recommended_band_text = "Insufficient pay data"

    pay_summary = {
        "status": pay_status,
        "currency": target_currency,
        "period": target_period,
        "disclosed_count": disclosed_count,
        "predicted_excluded_count": predicted_excluded_count,
        "disclosure_share_pct": disclosure_share_pct,
        "p25": p25,
        "median": median,
        "p75": p75,
        "recommended_band_text": recommended_band_text,
        "posting_ids": pay_posting_ids,
    }

    # --- 4. Skills ---
    top_skills = aggregate_skills(relevant_postings, skills_by_id, top_n=10)

    # --- 5. Confidence Tags (per insight, with mixed-evidence downgrade) ---
    demand_mixed = broaden_count >= 2 and relevant_count < 15
    employer_mixed = top2_employer_share > 0.50 and relevant_count > 0
    pay_mixed = disclosure_share_pct < 25.0 or (
        p25 is not None and p75 is not None and p25 > 0 and (p75 / p25) > 2.2
    )
    skills_mixed = True  # Snippets truncate descriptions, so skill counts are directional undercounts

    insights_data = [
        {
            "key": "demand",
            "title": "Hiring Demand & Recency",
            "confidence": compute_confidence(relevant_count, mixed=demand_mixed),
            "supporting_postings_count": relevant_count,
            "posting_ids": relevant_ids,
            "facts": {
                "relevant_postings": relevant_count,
                "posted_last_7d": len(last_7_ids),
                "posted_last_14d": len(last_14_ids),
                "posted_last_30d": len(last_30_ids),
                "recent_7d_share_pct": round(recent_7d_share * 100.0, 1),
            },
        },
        {
            "key": "employers",
            "title": "Employer Concentration",
            "confidence": compute_confidence(relevant_count, mixed=employer_mixed),
            "supporting_postings_count": relevant_count,
            "posting_ids": [pid for emp in top_employers for pid in emp["posting_ids"]],
            "facts": {
                "unique_employers": len(employer_ids),
                "top2_share_pct": round(top2_employer_share * 100.0, 1),
                "top_employers": [
                    {"company": e["company"], "count": e["count"], "share_pct": e["share_pct"]}
                    for e in top_employers[:3]
                ],
            },
        },
        {
            "key": "compensation",
            "title": "Compensation & Disclosure",
            "confidence": compute_confidence(disclosed_count, mixed=pay_mixed)
            if disclosed_count >= MIN_DISCLOSED_SALARIES
            else "Low",
            "supporting_postings_count": disclosed_count,
            "posting_ids": pay_posting_ids,
            "facts": {
                "pay_status": pay_status,
                "currency": target_currency,
                "period": target_period,
                "disclosed_count": disclosed_count,
                "predicted_excluded_count": predicted_excluded_count,
                "disclosure_share_pct": disclosure_share_pct,
                "p25": p25,
                "median": median,
                "p75": p75,
            },
        },
        {
            "key": "skills",
            "title": "In-Demand Skills (Snippet Coverage)",
            "confidence": compute_confidence(relevant_count, mixed=skills_mixed),
            "supporting_postings_count": relevant_count,
            "posting_ids": sorted(
                {pid for s in top_skills[:5] for pid in s["posting_ids"]}
            ),
            "facts": {
                "top_skills": [s["display_text"] for s in top_skills[:5]],
            },
        },
    ]

    # --- 6. Hiring Outlook ---
    outlook_rating, outlook_reason = compute_hiring_outlook(
        relevant_count=relevant_count,
        recent_7d_share=recent_7d_share,
        top2_employer_share=top2_employer_share,
        disclosure_share_pct=disclosure_share_pct,
        disclosed_count=disclosed_count,
    )

    return {
        "total_fetched_unique": len(raw_postings),
        "irrelevant_filtered_count": irrelevant_count,
        "relevant_count": relevant_count,
        "demand_summary": {
            "relevant_postings": relevant_count,
            "posted_last_7d": len(last_7_ids),
            "posted_last_14d": len(last_14_ids),
            "posted_last_30d": len(last_30_ids),
            "recent_7d_share_pct": round(recent_7d_share * 100.0, 1),
            "unique_employers": len(employer_ids),
            "top2_share_pct": round(top2_employer_share * 100.0, 1),
        },
        "top_employers": top_employers,
        "pay_summary": pay_summary,
        "top_skills": top_skills,
        "insights_data": insights_data,
        "hiring_outlook": {
            "rating": outlook_rating,
            "default_reason": outlook_reason,
            "demand_only_note": "Outlook reflects employer job-posting demand only; candidate supply is not measured.",
        },
        "skipped_salary_notes": skipped_salary_notes,
    }
