"""Typed LangGraph state definitions for the Talent Market Scout Agent."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Optional
from typing_extensions import TypedDict


class ScoutState(TypedDict):
    raw_request: str                                                    # Original hiring request string from the user
    user_id: str                                                        # User profile ID scoping cross-run preferences in LangGraph Store
    review_plan: bool                                                   # Opt-in flag to pause for human approval of the search plan
    role: str                                                           # Normalized target job title or role focus
    location: str                                                       # Normalized target city, state, or country
    country_code: str                                                   # Two-letter Adzuna country code inferred from location
    seniority: Optional[str]                                            # Optional seniority level (e.g. 'Junior', 'Senior')
    work_mode: Optional[str]                                            # Optional work mode ('remote', 'hybrid', 'on-site')
    currency: Optional[str]                                             # Optional preferred currency code (e.g. 'INR', 'USD')
    needs_clarification: bool                                           # Whether intake found the request ambiguous enough to pause
    clarify_questions: list[str]                                        # 1-3 targeted questions drafted prior to the interrupt node
    clarify_count: int                                                  # Number of clarification rounds completed (capped at 2)
    clarifications_qa: Annotated[list[dict[str, Any]], operator.add]      # History of clarifying questions and user answers
    assumptions: Annotated[list[str], operator.add]                     # Explicit defaults and caveats recorded for brief run notes
    search_plan: Optional[dict[str, Any]]                               # Current SearchPlan dict (titles, location, date range, target)
    broaden_count: int                                                  # Number of search-broadening retries used (capped at 2)
    tool_loop_count: int                                                # Tool-calling turns executed in the current fetch cycle
    fetch_messages: list[Any]                                           # Bounded message history for the Adzuna tool-calling loop
    raw_postings: list[dict[str, Any]]                                  # Deduplicated Adzuna job posting dicts gathered so far
    batch_results: Annotated[list[dict[str, Any]], operator.add]        # Per-posting relevance and skill results merged from Send workers
    analyzed_ids: Annotated[list[str], operator.add]                    # Posting IDs already evaluated so broaden retries skip duplicates
    computed_stats: Optional[dict[str, Any]]                            # Deterministic metrics, confidence tags, outlook, and evidence IDs
    brief: Optional[dict[str, Any]]                                     # Final validated MarketBrief Pydantic model serialized as dict
    output_paths: Optional[dict[str, str]]                              # File paths where brief.json and brief.md were written
    errors: Annotated[list[str], operator.add]                          # Non-fatal API, tool, or parsing warnings logged during run


class BatchInputState(TypedDict):
    batch_id: int                                                       # Zero-based batch identifier for traceability
    role: str                                                           # Target role used to judge posting relevance
    location: str                                                       # Target location used to judge posting relevance
    seniority: Optional[str]                                            # Optional seniority context for relevance filtering
    postings: list[dict[str, Any]]                                      # Slice of postings (id, title, description) sent to one worker
