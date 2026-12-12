# Talent Market Scout Agent

A human-in-the-loop hiring-market research agent built with **LangGraph**, **LangChain**, **Google Gemini (Flash-Lite)**, and the **Adzuna Jobs API**. Given a hiring request (role, location, and optional seniority, work mode, or currency), the agent pauses for clarification only when needed, gathers real job postings via tool calling, computes deterministic statistics in Python, and generates an evidence-backed Market Brief in **JSON** and **Markdown**.

---

## What It Does

1. **Intake & Ambiguity Check (`intake_and_assess`)** — Normalizes role/location, infers the 2-letter Adzuna country code (`in`, `us`, `gb`, etc.), and drafts 1–3 targeted clarifying questions *only* if the request is too broad (e.g., `"Engineer, Texas"`).
2. **Human-in-the-Loop Pause (`clarify_human`)** — Uses LangGraph `interrupt()` and an `InMemorySaver` checkpointer to pause cleanly and resume on the same `thread_id` via `Command(resume=...)` (capped at 2 rounds, then falls back to documented defaults).
3. **Search Planning & Bounded Tool Calling (`plan_search`, `fetch_agent`, `fetch_tools`)** — Gemini plans title variants, location, and date range (`max_days_old`), then invokes the `@tool` `search_adzuna_jobs` inside a code-capped loop (`MAX_TOOL_LOOPS = 3`). Full postings are stored via `cache_key` while the model receives only compact summaries.
4. **Deduplication & Parallel Batch Analysis (`dedupe_postings`, `analyze_batch`)** — Deduplicates by posting `id` and normalized `(title, company, location)`, then fans out unanalyzed batches of 25 postings via LangGraph's `Send` API (`max_concurrency = 3`) to filter irrelevant listings and extract skills from `title + snippet`.
5. **Broaden Retry Loop (`broaden_search`)** — If fewer than `15` relevant postings are found, widens the search and refetches up to **2 times** before continuing with available data.
6. **Deterministic Stats & Structured Brief (`compute_stats`, `write_brief`)** — Pure Python calculates all counts, recency, top employers, pay percentiles, confidence tags, and hiring outlook. Gemini writes constrained narrative prose via Pydantic structured output (`BriefProse` $\rightarrow$ `MarketBrief`), verified by a numeric grounding check before saving `.json` and `.md`.

---

## Graph Architecture

```mermaid
flowchart TD
    START([START]) --> intake[intake_and_assess]
    intake -->|ambiguous & clarify_count < 2| clarify[clarify_human<br/>interrupt & resume]
    clarify --> intake
    intake -->|clear or clarify_count >= 2| plan[plan_search]
    plan --> fetch_llm[fetch_agent<br/>Gemini + search_adzuna_jobs]
    fetch_llm -->|tool_calls & loop < 3| fetch_tools[fetch_tools]
    fetch_tools --> fetch_llm
    fetch_llm -->|done or loop cap| dedupe[dedupe_postings]
    dedupe -->|Send batches of 25| analyze[analyze_batch]
    dedupe -->|0 unanalyzed| stats[compute_stats]
    analyze --> stats
    stats -->|relevant < 15 & broaden < 2| broaden[broaden_search]
    broaden --> plan
    stats -->|relevant >= 15 or broaden == 2| brief[write_brief<br/>JSON + Markdown]
    brief --> END([END])
```

---

## Setup & Installation

### 1. Prerequisites
- Python 3.10+
- Free **Google Gemini API key** from [Google AI Studio](https://aistudio.google.com/)
- Free **Adzuna App ID & App Key** from [Adzuna Developer Portal](https://developer.adzuna.com/)

### 2. Install Dependencies
```bash
git clone https://github.com/<YOUR_USERNAME>/<YOUR_REPO_NAME>.git
cd talent-market-scout
python -m venv .venv

# Windows (cmd)
.venv\Scripts\activate.bat
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment Variables
```bash
cp .env.example .env   # Windows cmd: copy .env.example .env
```
Edit `.env` and add your keys:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_FALLBACK_MODEL=gemini-2.5-flash-lite

ADZUNA_APP_ID=your_adzuna_app_id_here
ADZUNA_APP_KEY=your_adzuna_app_key_here
```

---

## How to Run (CLI)

**Clear request (runs straight through without pausing):**
```bash
python cli.py --role "Data Analyst" --location "Bangalore"
```

**Ambiguous request (pauses with 1–3 clarifying questions and resumes on the same `thread_id`):**
```bash
python cli.py --role "Engineer" --location "Texas"
```

**Optional flags:**
```bash
python cli.py --role "Backend Engineer" --location "London" --seniority "Senior" --work-mode "hybrid" --currency "GBP"
```

Generated briefs are saved in `outputs/` as both `.json` and `.md`.

---

## Confidence Thresholds & Scoring Rules

All quantitative metrics are computed deterministically in `src/analysis/stats.py` using thresholds defined in `src/config.py`:

| Confidence Level | Supporting Postings | Rule & Rationale |
| :--- | :--- | :--- |
| **High** | `>= 40` | Strong, consistent evidence across a healthy sample; safe to share directly. |
| **Medium** | `15 – 39` | Moderate sample size; share with directional caveats. |
| **Low** | `< 15` | Thin evidence; directional signal only (also used when disclosed pay count `< 5`). |

**Mixed-evidence downgrade:** Any insight is automatically downgraded by one tier (e.g., `High` $\rightarrow$ `Medium`, `Medium` $\rightarrow$ `Low`) if underlying evidence is mixed or skewed:
- **Demand:** Exhausted all 2 broaden retries and still `< 15` postings.
- **Employers:** Top 2 employers account for `> 50%` of postings.
- **Compensation:** Pay disclosure is `< 25%` of relevant postings or interquartile spread is wide (`p75 / p25 > 2.2`).
- **Skills:** Always marked mixed/directional because Adzuna snippets truncate full job descriptions.

### Hiring Outlook Rules
Each brief outputs exactly one rating based on **employer demand signals only** (candidate supply is not measured):
- **Hard to fill:** `< 10` relevant postings (sparse/narrowly advertised demand), or `>= 100` postings paired with `< 20%` pay disclosure or `>= 45%` posted in the last 7 days.
- **Competitive:** `>= 50` postings spread across many employers (`top 2 < 35%` share) with `>= 20%` posted in the last 7 days, or steady active competition.
- **Favourable:** Moderate volume (`10–49` postings) or `>= 30%` clear pay disclosure enabling straightforward benchmarking.

---

## Project Structure

```text
talent-market-scout/
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── cli.py                     # CLI entry point with interrupt/resume loop
└── src/
    ├── config.py              # Thresholds, rate limits, country map, LLM factory
    ├── state.py               # TypedDict state schemas (ScoutState, BatchInputState)
    ├── schemas.py             # Pydantic models for structured outputs & MarketBrief
    ├── graph.py               # StateGraph wiring, Send fan-out, InMemorySaver
    ├── render.py              # JSON and Markdown brief exporters
    ├── tools/
    │   └── adzuna.py          # Adzuna client (cache, timeout, backoff) + @tool
    ├── analysis/
    │   ├── skills.py          # Variant merging & per-posting skill counting
    │   └── stats.py           # Pure-Python stats, salary cleaning, confidence, outlook
    └── nodes/
        ├── intake.py          # Ambiguity assessment & question drafting
        ├── clarify.py         # Dedicated single-call interrupt() node
        ├── plan.py            # SearchPlan generation
        ├── fetch.py           # Bounded tool-calling loop & deduplication
        ├── analyze.py         # Send-dispatched batch relevance & skill extractor
        ├── broaden.py         # Search-broadening counter & assumption logger
        ├── stats.py           # Graph wrapper for deterministic analysis
        └── brief.py           # Constrained prose + numeric grounding check
```

---

## Known Limitations
- **Adzuna snippet truncation:** Adzuna's search API returns truncated job description snippets, so skill counts (`seen in x of n snippets`) undercount skills listed later in full job ads.
- **Estimated salaries excluded:** Postings flagged with `salary_is_predicted=True`, unclear pay periods, or mismatched currencies are excluded from pay percentiles and disclosure share rather than guessed or converted without an explicit FX rate.
- **Demand-side only:** Hiring outlook measures open posting volume, recency, concentration, and pay transparency—not active candidate supply.
- **In-memory checkpoints:** `InMemorySaver` keeps paused runs in RAM for the active process (restart loses pending threads).
- **Upcoming work:** Offline `pytest` edge-case suite (Phase 3), Streamlit web UI (`app.py`), one-page `WRITEUP.md`, and saved `samples/` runs (Phase 4).
