"""Pydantic schemas for structured LLM outputs and final briefs."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class IntakeAssessment(BaseModel):
    """Structured ambiguity check and normalization produced by intake_and_assess."""

    is_ambiguous: bool = Field(
        description="True only if role or location is too broad/vague to run a useful market search."
    )
    clarify_questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 short, specific questions if is_ambiguous is True; empty list otherwise.",
    )
    normalized_role: str = Field(
        description="Clean target job title incorporating any clarified details."
    )
    normalized_location: str = Field(
        description="Clean target location incorporating any clarified details."
    )
    inferred_seniority: Optional[str] = Field(
        default=None,
        description="Seniority level if stated or clarified (e.g. Junior, Mid, Senior, Lead).",
    )
    inferred_work_mode: Optional[str] = Field(
        default=None,
        description="Work mode if stated or clarified (remote, hybrid, or on-site).",
    )
    assumed_defaults: list[str] = Field(
        default_factory=list,
        description="Any sensible defaults applied when the user gave a vague answer or skipped.",
    )


class SearchPlan(BaseModel):
    """Structured search strategy drafted before Adzuna tool calling."""

    title_variants: list[str] = Field(
        min_length=1,
        max_length=3,
        description="1 to 3 realistic job title variants to query in Adzuna.",
    )
    location: str = Field(
        description="Geographic location string for Adzuna's 'where' parameter."
    )
    country_code: str = Field(
        description="Two-letter Adzuna country code (e.g. 'in', 'us', 'gb')."
    )
    max_days_old: int = Field(
        ge=7,
        le=90,
        description="Maximum posting age in days (typically 30 initially, up to 60-90 when broadened).",
    )
    target_count: int = Field(
        ge=20,
        le=250,
        description="Target number of postings to collect (e.g. 50 to 150).",
    )


class PostingEvaluation(BaseModel):
    """LLM relevance decision and raw skill extraction for one posting."""

    posting_id: str = Field(description="Exact Adzuna posting ID from the input.")
    is_relevant: bool = Field(
        description="True if the posting matches the requested role discipline and location."
    )
    relevance_reason: str = Field(
        description="Short 5-12 word reason for the relevance decision."
    )
    extracted_skills: list[str] = Field(
        default_factory=list,
        description="Skills, tools, languages, or frameworks explicitly mentioned in title + snippet.",
    )


class BatchAnalysisResult(BaseModel):
    """Structured output returned by each Send batch worker."""

    evaluations: list[PostingEvaluation] = Field(
        default_factory=list,
        description="One evaluation entry per posting in the input batch.",
    )


class InsightProseItem(BaseModel):
    """Single narrative insight mapped by key."""

    key: str = Field(description="Exact insight key from the provided stats.")
    finding: str = Field(
        description="1 to 2 sentence finding grounded strictly in the computed numbers."
    )


class BriefProse(BaseModel):
    """LLM-authored narrative fields constrained strictly to computed stats."""

    summary: str = Field(
        description="2 to 3 sentence executive summary grounded strictly in the provided stats."
    )
    insight_findings: list[InsightProseItem] = Field(
        default_factory=list,
        description="One entry per provided insight key using only computed numbers.",
    )
    recommended_job_title: str = Field(
        description="Recommended job title to advertise based on the role and market postings."
    )
    outlook_reason: str = Field(
        description="One concise sentence explaining the computed hiring outlook using only computed metrics."
    )


class MarketInsight(BaseModel):
    """Single evidence-backed market insight with confidence and posting IDs."""

    key: str
    title: str
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    supporting_postings_count: int
    posting_ids: list[str] = Field(default_factory=list)


class SkillStat(BaseModel):
    """Normalized skill count observed across relevant title + snippet text."""

    skill: str
    count: int
    total_postings: int
    share_pct: float
    display_text: str
    posting_ids: list[str] = Field(default_factory=list)


class EmployerStat(BaseModel):
    """Top hiring employer volume."""

    company: str
    count: int
    share_pct: float
    posting_ids: list[str] = Field(default_factory=list)


class PaySummary(BaseModel):
    """Deterministic compensation statistics (excluding predicted salaries)."""

    status: Literal["ok", "insufficient_pay_data"]
    currency: str
    period: str
    disclosed_count: int
    predicted_excluded_count: int
    disclosure_share_pct: float
    p25: Optional[float] = None
    median: Optional[float] = None
    p75: Optional[float] = None
    recommended_band_text: str
    posting_ids: list[str] = Field(default_factory=list)


class Recommendations(BaseModel):
    """Actionable client recommendations."""

    job_title: str
    salary_band: str
    top_skills: list[str]
    snippet_undercount_note: str


class HiringOutlook(BaseModel):
    """Single hiring difficulty rating with transparent rationale."""

    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str
    demand_only_note: str


class RunNotes(BaseModel):
    """Audit trail of clarifications, counts, assumptions, and warnings."""

    clarifications_qa: list[dict] = Field(default_factory=list)
    postings_fetched_unique: int
    postings_relevant: int
    broaden_retries_used: int
    assumptions: list[str] = Field(default_factory=list)
    skipped_salary_notes: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured Talent Market Brief saved as JSON and Markdown."""

    role: str
    location: str
    country_code: str
    data_source: str = "Adzuna Jobs API"
    summary: str
    insights: list[MarketInsight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    demand_summary: dict
    pay_summary: PaySummary
    top_skills: list[SkillStat]
    top_employers: list[EmployerStat]
    run_notes: RunNotes
