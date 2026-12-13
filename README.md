# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph**, **LangChain**, **Google Gemini**, and the **Adzuna Jobs API** that turns a hiring request (`role`, `location`, and optional `seniority`, `work_mode`, `currency`) into an evidence-backed **Market Brief** (JSON + Markdown) for a Customer Success Manager to share with a client.

---

## What It Does
1. **Assesses Clarity & Clarifies via HITL Pause:** Checks if the request is specific enough (`"Data Analyst, Bangalore"` proceeds directly; `"Engineer, Texas"` pauses via LangGraph `interrupt()`, asks 1–3 targeted questions, and resumes on the same `thread_id` using `Command(resume=...)` and `InMemorySaver`). Clarification is capped at 2 rounds before sensible defaults are recorded.
2. **Remembers User Preferences (`Store`):** Uses LangGraph's `InMemoryStore` (mirrored to `.cache/user_preferences.json`) keyed by `user_id` to remember currency per country and default work mode across separate runs.
3. **Optional Search Plan Review Pause (`--review-plan`):** Can pause once after `plan_search` so the user can approve or edit `title_variants`, `location`, or `max_days_old` before hitting Adzuna (off by default).
4. **Plans & Fetches Real Postings:** Drafts a `SearchPlan` (title variants, location, `country_code`, `max_days_old`, `target_count`) and calls the Adzuna Jobs API via a LangChain `@tool` (`search_adzuna_jobs`) bound to Gemini inside a code-capped tool loop (`MAX_TOOL_LOOPS = 3`, `results_per_page = 50`, disk cache, exponential backoff on `429`/`5xx`).
5. **Deduplicates & Analyses in Batches (`Send` API):** Deduplicates by Adzuna ID and normalized `(title, company, location)`, then fans out unanalyzed postings in slices of 25 via LangGraph's `Send` API (`max_concurrency = 3`) to filter irrelevant postings and extract skills from `title + snippet`.
6. **Broadens Automatically on Thin Results:** If fewer than `15` *relevant* postings remain, the graph widens the search up to `2` times (`broaden_count`), skipping re-analysis of already evaluated IDs.
7. **Computes Stats Deterministically & Grounds Prose:** Pure Python computes every number, percentile, skill frequency, confidence tag, and hiring outlook. Gemini authors brief narrative via Pydantic structured output (`BriefProse` $\rightarrow$ `MarketBrief`), and a numeric grounding check ensures zero uncomputed numbers appear in prose.

---

## Graph Architecture

```mermaid
flowchart TD
    START([START]) --> intake[intake_and_assess]
    intake -->|ambiguous & clarify_count < 2| clarify[clarify_human<br/>interrupt once]
    clarify -->|Command resume| intake
    intake -->|clear or cap reached| plan[plan_search]
    plan --> review{review_plan?}
    review -->|yes| plan_review[review_search_plan<br/>optional interrupt]
    plan_review --> fetch_agent[fetch_agent]
    review -->|no| fetch_agent
    fetch_agent -->|tool_calls & loops < 3| fetch_tools[fetch_tools]
    fetch_tools --> fetch_agent
    fetch_agent -->|done| dedupe[dedupe_postings]
    dedupe -->|Send batches of 25| analyze[analyze_batch]
    dedupe -->|0 unanalyzed| stats[compute_stats]
    analyze --> stats
    stats -->|relevant < 15 & broaden < 2| broaden[broaden_search]
    broaden --> plan
    stats -->|enough or broaden >= 2| brief[write_brief]
    brief --> END([END])
```

---

## Confidence Thresholds & Outlook Rules

Configured centrally in [`src/config.py`](src/config.py) and computed in [`src/analysis/stats.py`](src/analysis/stats.py):

| Confidence | Supporting Postings | Notes |
| :--- | :--- | :--- |
| **High** | `>= 40` | Strong sample across many postings |
| **Medium** | `15 – 39` | Moderate sample; share with context |
| **Low** | `< 15` | Thin evidence; directional only |

- **Mixed-evidence downgrade:** Insights are downgraded by one tier (e.g., `High` $\rightarrow$ `Medium`) if evidence is mixed or limited—for example: low salary disclosure (`< 25%`), wide pay spread (`p75 / p25 > 2.2`), heavy employer concentration (`top 2 > 50%`), or Adzuna snippet truncation on skills.
- **Hiring Outlook (`Favourable` / `Competitive` / `Hard to fill`):** Derived deterministically from relevant posting volume, 7-day posting share, top-2 employer concentration, and pay disclosure rate. Every brief explicitly states that **outlook reflects employer demand only; candidate supply is not measured**.

---

## Compensation & Data Quality Rules
- **Excludes `salary_is_predicted`:** Adzuna-estimated salaries are excluded from both pay statistics and disclosure share.
- **Minimum 5 disclosed postings:** If `< 5` verified salaries remain, the brief reports `"Insufficient pay data"` and never invents a band.
- **Single currency & single period:** Mixed currencies are never converted without a rate; the engine selects the single dominant clear pay period (`annual`, `hourly`, `monthly`, or `daily`) for that role and skips/logs any other or unclear periods in `run_notes.skipped_salary_notes`.
- **Snippet caveat:** Adzuna returns truncated description snippets, so skill counts (`"seen in x of n snippets"`) undercount full job descriptions.

---

## Setup & Usage

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows cmd:
.venv\Scripts\activate.bat
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Free-Tier API Keys
Copy `.env.example` to `.env` and add your keys (never commit `.env`):
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_FALLBACK_MODEL=gemini-2.5-flash-lite
ADZUNA_APP_ID=your_adzuna_app_id_here
ADZUNA_APP_KEY=your_adzuna_app_key_here
```

### 3. Run via CLI
```bash
# Clear request (no pause)
python cli.py --role "Data Analyst" --location "Bangalore"

# Ambiguous request (triggers HITL pause/resume)
python cli.py --role "Engineer" --location "Texas"

# Optional: enable search-plan review pause & cross-run Store profile memory
python cli.py --role "Data Analyst" --location "Bangalore" --currency INR --user-id csm-1 --review-plan

# Save outputs directly to samples/
python cli.py --role "Data Analyst" --location "Bangalore" --output-dir samples --file-stem data-analyst-bangalore
python cli.py --role "Engineer" --location "Texas" --output-dir samples --file-stem engineer-texas
```

### 4. Run the Streamlit Web UI
```bash
python -m streamlit run app.py
```

### 5. Run the Offline Test Suite (0 API calls)
```bash
pytest -v
```

---

## Repository Structure
- `app.py` — Calm B2B Streamlit web UI (`st.cache_resource` preserves checkpointed pause/resume, streams real graph progress, renders expandable source links & horizontal skills chart)
- `.streamlit/` — Light theme (`config.toml`) and minimal stylesheet (`styles.css`)
- `cli.py` — CLI entry point (supports `--user-id`, `--review-plan`, `--output-dir`, `--file-stem`)
- `src/config.py` — Thresholds, loop caps, country-code map, rate-limited Gemini factory
- `src/state.py` — Typed `ScoutState` and `BatchInputState`
- `src/schemas.py` — Pydantic models (`IntakeAssessment`, `SearchPlan`, `BatchAnalysisResult`, `MarketBrief`)
- `src/memory.py` — LangGraph `InMemoryStore` cross-run preference memory (mirrored to `.cache/user_preferences.json`)
- `src/graph.py` — `StateGraph` wiring, conditional edges, `Send` fan-out, `InMemorySaver`, and `InMemoryStore`
- `src/tools/adzuna.py` — Resilient Adzuna HTTP client (cache, timeout, backoff) + `@tool`
- `src/analysis/` — Pure-Python skill synonym merging (`skills.py`) and stats/confidence/outlook (`stats.py`)
- `src/nodes/` — Graph nodes (`intake.py`, `clarify.py`, `plan.py`, `plan_review.py`, `fetch.py`, `analyze.py`, `stats.py`, `broaden.py`, `brief.py`)
- `src/render.py` — JSON and Markdown brief exporters
- `tests/` — 18 offline unit, `httpx.MockTransport`, and end-to-end graph tests
- `samples/` — Saved real runs (`data-analyst-bangalore` and `engineer-texas`)

---

## Known Limitations
- **Demand-only signal:** Adzuna measures open job ads, not applicant supply or time-to-fill.
- **Truncated snippets:** Adzuna descriptions are snippets, so skill frequencies undercount tools listed later in full job descriptions.
- **Low salary disclosure in some markets:** Many postings (especially in India/US tech) omit pay or rely on Adzuna predictions, often triggering `"Insufficient pay data"`.
- **In-memory checkpointing:** `InMemorySaver` keeps paused runs in RAM for a single process; restarting the server clears paused threads (swappable with `SqliteSaver`/`PostgresSaver`).
