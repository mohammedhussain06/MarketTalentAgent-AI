"""Unit tests for deterministic skill merging, deduplication, pay math, confidence, and grounding."""

from __future__ import annotations

from src.analysis.skills import aggregate_skills, normalize_skill
from src.analysis.stats import analyze_market_stats, classify_salary_period, compute_confidence
from src.nodes.brief import _collect_allowed_numbers, find_ungrounded_numbers
from src.nodes.fetch import dedupe_postings
from src.schemas import BriefProse, InsightProseItem
from tests.conftest import make_posting


def test_skill_variants_merged_and_counted_once_per_posting():
    assert normalize_skill("Postgres") == "PostgreSQL"
    assert normalize_skill("postgresql") == "PostgreSQL"
    assert normalize_skill("k8s") == "Kubernetes"

    postings = [
        make_posting("1"),
        make_posting("2"),
        make_posting("3"),
    ]
    skills_by_id = {
        "1": ["Postgres", "PostgreSQL", "psql", "Python"],  # 3 variants of Postgres in 1 posting
        "2": ["postgresql", "SQL"],
        "3": ["AWS"],
    }

    ranked = aggregate_skills(postings, skills_by_id, top_n=5)
    by_name = {item["skill"]: item for item in ranked}

    assert by_name["PostgreSQL"]["count"] == 2
    assert by_name["PostgreSQL"]["display_text"] == "PostgreSQL (seen in 2 of 3 snippets)"
    assert by_name["PostgreSQL"]["posting_ids"] == ["1", "2"]


def test_dedupe_by_id_then_normalized_fingerprint():
    raw = [
        make_posting("101", title="Data Analyst", company="Acme", location="Bangalore"),
        make_posting("101", title="Data Analyst", company="Acme", location="Bangalore"),  # duplicate ID
        make_posting("102", title=" data   analyst ", company="ACME", location="bangalore "),  # duplicate fingerprint
        make_posting("103", title="Senior Data Analyst", company="Acme", location="Bangalore"),
    ]
    out = dedupe_postings({"raw_postings": raw})  # type: ignore[arg-type]
    assert [p["id"] for p in out["raw_postings"]] == ["101", "103"]


def test_compensation_excludes_predicted_and_mixed_periods_and_checks_min_5():
    postings = [
        # 5 real annual INR salaries
        make_posting("1", salary_min=1_000_000, salary_max=1_000_000, salary_is_predicted=False),
        make_posting("2", salary_min=1_200_000, salary_max=1_200_000, salary_is_predicted=False),
        make_posting("3", salary_min=1_400_000, salary_max=1_400_000, salary_is_predicted=False),
        make_posting("4", salary_min=1_600_000, salary_max=1_600_000, salary_is_predicted=False),
        make_posting("5", salary_min=1_800_000, salary_max=1_800_000, salary_is_predicted=False),
        # Predicted salary -> MUST be excluded from both stats and disclosure share
        make_posting("6", salary_min=9_900_000, salary_max=9_900_000, salary_is_predicted=True),
        # Hourly salary -> MUST be skipped and logged
        make_posting("7", description="Pay is 500 per hour", salary_min=500, salary_max=500, salary_is_predicted=False),
        # Different currency -> MUST be skipped without unstated FX conversion
        make_posting("8", salary_min=90_000, salary_max=90_000, currency="USD", salary_is_predicted=False),
        # Irrelevant posting with salary -> MUST be filtered out before counting
        make_posting("9", title="Delivery Driver", salary_min=5_000_000, salary_max=5_000_000),
    ]
    batch_results = [
        {"posting_id": str(i), "is_relevant": (i != 9), "extracted_skills": ["SQL"]}
        for i in range(1, 10)
    ]

    stats = analyze_market_stats(
        raw_postings=postings,
        batch_results=batch_results,
        country_code="in",
        requested_currency="INR",
        broaden_count=0,
    )

    assert stats["relevant_count"] == 8
    assert stats["irrelevant_filtered_count"] == 1
    pay = stats["pay_summary"]
    assert pay["status"] == "ok"
    assert pay["disclosed_count"] == 5
    assert pay["predicted_excluded_count"] == 1
    assert pay["disclosure_share_pct"] == 62.5  # 5 / 8
    assert pay["p25"] == 1_200_000.0
    assert pay["median"] == 1_400_000.0
    assert pay["p75"] == 1_600_000.0
    assert any("salary_is_predicted" in note for note in stats["skipped_salary_notes"])
    assert any("period_hourly" in note for note in stats["skipped_salary_notes"])
    assert any("different_currency:USD" in note for note in stats["skipped_salary_notes"])


def test_insufficient_pay_data_under_5_disclosed():
    postings = [
        make_posting("1", salary_min=100_000, salary_max=100_000, currency="USD", country_code="us"),
        make_posting("2", salary_min=120_000, salary_max=120_000, currency="USD", country_code="us"),
        make_posting("3", salary_min=130_000, salary_max=130_000, currency="USD", country_code="us", salary_is_predicted=True),
        make_posting("4", salary_min=140_000, salary_max=140_000, currency="USD", country_code="us", salary_is_predicted=True),
        make_posting("5", currency="USD", country_code="us"),
    ]
    batch_results = [{"posting_id": str(i), "is_relevant": True, "extracted_skills": []} for i in range(1, 6)]

    stats = analyze_market_stats(postings, batch_results, "us", "USD", broaden_count=0)
    pay = stats["pay_summary"]
    assert pay["status"] == "insufficient_pay_data"
    assert pay["disclosed_count"] == 2
    assert pay["median"] is None
    assert pay["recommended_band_text"] == "Insufficient pay data"


def test_classify_salary_period_unclear_vs_clear():
    assert classify_salary_period(25, 35, "USD", "Paid $25-$35 per hour") == "hourly"
    assert classify_salary_period(120_000, 140_000, "USD", "Competitive base") == "annual"
    assert classify_salary_period(45_000, 50_000, "INR", "Salary 45000") == "unclear"
    assert classify_salary_period(50_000, 60_000, "USD", "50k per hour or annual") == "unclear"


def test_confidence_thresholds_and_downgrade():
    assert compute_confidence(40, mixed=False) == "High"
    assert compute_confidence(40, mixed=True) == "Medium"
    assert compute_confidence(15, mixed=False) == "Medium"
    assert compute_confidence(15, mixed=True) == "Low"
    assert compute_confidence(14, mixed=False) == "Low"
    assert compute_confidence(14, mixed=True) == "Low"


def test_number_grounding_guardrail_catches_invented_numbers():
    stats = {
        "demand_summary": {"relevant_postings": 42, "posted_last_7d": 10},
        "pay_summary": {"median": 125000.0},
    }
    allowed: set[str] = set()
    _collect_allowed_numbers(stats, allowed)

    good_prose = BriefProse(
        summary="There are 42 relevant postings, with 10 in the last 7 days.",
        insight_findings=[InsightProseItem(key="compensation", finding="Median salary is 125,000.")],
        recommended_job_title="Data Analyst",
        outlook_reason="42 postings indicate steady demand.",
    )
    assert find_ungrounded_numbers(good_prose, allowed) == []

    bad_prose = BriefProse(
        summary="There are 999 relevant postings with 88% growth.",
        insight_findings=[InsightProseItem(key="compensation", finding="Median is 250,000.")],
        recommended_job_title="Data Analyst",
        outlook_reason="Steady market.",
    )
    bad = find_ungrounded_numbers(bad_prose, allowed)
    assert "999" in bad
    assert "88" in bad
    assert "250,000" in bad


def test_hourly_dominant_profession_computes_hourly_median_and_skips_annual():
    postings = [
        make_posting("1", title="Registered Nurse", description="Pay $30/hr", salary_min=30, salary_max=30, currency="USD", country_code="us"),
        make_posting("2", title="Registered Nurse", description="Pay $34/hr", salary_min=34, salary_max=34, currency="USD", country_code="us"),
        make_posting("3", title="Registered Nurse", description="Pay $38/hr", salary_min=38, salary_max=38, currency="USD", country_code="us"),
        make_posting("4", title="Registered Nurse", description="Pay $40/hr", salary_min=40, salary_max=40, currency="USD", country_code="us"),
        make_posting("5", title="Registered Nurse", description="Pay $44/hr", salary_min=44, salary_max=44, currency="USD", country_code="us"),
        make_posting("6", title="Registered Nurse", description="Annual role", salary_min=85_000, salary_max=85_000, currency="USD", country_code="us"),
    ]
    batch_results = [{"posting_id": str(i), "is_relevant": True, "extracted_skills": []} for i in range(1, 7)]

    stats = analyze_market_stats(postings, batch_results, "us", "USD", broaden_count=0)
    pay = stats["pay_summary"]
    assert pay["status"] == "ok"
    assert pay["period"] == "hourly"
    assert pay["disclosed_count"] == 5
    assert pay["median"] == 38.0
    assert pay["p25"] == 34.0
    assert pay["p75"] == 40.0
    assert "per hour" in pay["recommended_band_text"]
    assert any("period_annual" in note for note in stats["skipped_salary_notes"])
