# Talent Market Scout Agent — Design Write-Up

## 1. Architecture
The agent is structured as an explicit **LangGraph `StateGraph`** backed by a strongly typed `ScoutState` (`TypedDict`) and Pydantic structured output schemas (`IntakeAssessment`, `SearchPlan`, `BatchAnalysisResult`, `MarketBrief`).

A core design principle separates **probabilistic reasoning** from **deterministic computation**:
- **LLM responsibilities:** Ambiguity detection, drafting search tool queries, judging posting relevance, extracting explicit skill strings from snippets, and authoring constrained client prose.
- **Pure-Python responsibilities:** Deduplication (by ID, then normalized `title + company + location`), excluding Adzuna `salary_is_predicted` estimates, selecting the single dominant clear pay period without mixing currencies or periods, computing percentiles (`p25`, `median`, `p75`), merging skill synonyms (`Postgres` $\rightarrow$ `PostgreSQL`, counted once per posting), assigning confidence tags, computing hiring outlook, enforcing loop/retry caps, and verifying that LLM prose introduces zero uncomputed numbers.

To handle 200+ postings without overflowing context windows or free-tier Gemini rate limits (15 RPM), `dispatch_batches` fans out unanalyzed postings in slices of 25 via LangGraph's **`Send` API** with `max_concurrency=3` and an `InMemoryRateLimiter`. During Adzuna tool calling, `@tool search_adzuna_jobs` caches full payloads and returns only compact summaries to the model so raw descriptions never bloat the tool-calling loop.

## 2. Human-in-the-Loop (HITL)
Clarification happens only when needed (`intake_and_assess` sets `needs_clarification=True` for generic roles like *"Engineer"* or broad geographies like *"Texas"*, while passing clear requests like *"Data Analyst, Bangalore"* straight through). An optional second pause (`review_search_plan`, enabled via `--review-plan` in CLI) also lets a CSM approve or edit `title_variants` and date range before calling Adzuna. For cross-run continuity, a LangGraph `InMemoryStore` (`src/memory.py`, mirrored locally) remembers user preferences like currency per country and default work mode across separate threads.

Because LangGraph re-executes a paused node from its first line upon resume, **question generation lives in `intake_and_assess`**, while **`clarify_human` is isolated to a single `interrupt()` call** that returns the user's response. Both CLI (`cli.py`) and Streamlit (`app.py`, keeping the compiled graph and `InMemorySaver` inside `@st.cache_resource`) resume execution on the exact same `thread_id` via `Command(resume=...)`. Clarification is capped in code at **2 rounds**; vague or skipped answers trigger explicit sensible defaults recorded in `run_notes.assumptions`.

## 3. Failure Modes (Honest Assessment)
- **Snippet truncation undercounts skills:** Adzuna returns shortened description snippets rather than full job descriptions. Reported skill shares (`"seen in x of n snippets"`) systematically undercount requirements listed further down in full ads.
- **Low real pay disclosure:** In markets where employers omit salary or Adzuna marks `salary_is_predicted=1`, excluding estimated pay frequently leaves fewer than 5 verified salaries (`"Insufficient pay data"`). Even when `>= 5` remain, sample bias can skew percentiles.
- **Demand-only hiring outlook:** Job posting volume and recency capture employer demand, not active candidate supply, making `"Favourable"` / `"Competitive"` / `"Hard to fill"` directional rather than a true supply/demand ratio.
- **Keyword-search noise & geography defaults:** Adzuna keyword matching can pull adjacent roles (requiring LLM batch relevance filtering), and falling back to a single metro (e.g., `Austin, TX` when a user cannot specify a Texas city) narrows statewide context—though every assumption is surfaced in `run_notes`.

## 4. What's Next
With more time, I would prioritize three upgrades:
1. **Database-Backed Persistence (`SqliteSaver` / `PostgresStore`):** Replace in-memory checkpointing and JSON-mirrored `InMemoryStore` with Postgres-backed persistence so paused threads and user preferences scale across multiple server instances.
2. **Licensed Full-JD Enrichment:** Where publisher terms allow, fetch fuller job text to remove snippet-truncation bias in skill extraction.
3. **Live Supply Proxy:** Pair Adzuna demand data with historical campaign application-rate benchmarks to estimate true candidate supply alongside posting demand.
