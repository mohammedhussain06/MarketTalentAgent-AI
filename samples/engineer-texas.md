# Talent Market Brief: Python Software Engineer — Texas

**Data Source:** Adzuna Jobs API (`country=us`)

## Executive Summary
According to data sourced from Adzuna Jobs API, the hiring market for Python Software Engineer features 74 relevant postings distributed across 63 unique employers. With 37 of these postings appearing in the last 7 days, hiring activity remains fast-paced.

## Hiring Outlook
- **Outlook:** **Competitive** — Broad demand across employers (74 postings, top 2 hold 8.1 percent share) means pay and ad clarity matter.
- *Scope note:* Outlook reflects employer job-posting demand only; candidate supply is not measured.

## Key Insights
- **Hiring Demand & Recency** (`Confidence: High` | Based on `74` postings): Out of 74 relevant postings, 37 were posted in the last 7 days, 58 in the last 14 days, and all 74 within the last 30 days, representing a recent 7-day share of 50.0 percent.
  - *Evidence posting IDs:* `5994110889, 5970711974, 5993680160, 5998420932, 5994066599 (+69 more)`
- **Employer Concentration** (`Confidence: High` | Based on `74` postings): There are 63 unique employers competing for talent, with the top 2 employers holding a combined 8.1 percent share of postings.
  - *Evidence posting IDs:* `5989975422, 5995030742, 5998411424, 5994066599, 6000584463 (+7 more)`
- **Compensation & Disclosure** (`Confidence: Low` | Based on `10` postings): Compensation data is based on 10 disclosed salaries representing a pay disclosure rate of 13.5 percent, showing a 25th percentile of 115611.5, a median of 121035.0, and a 75th percentile of 150279.88.
  - *Evidence posting IDs:* `5994066599, 5981840140, 5977870009, 5966729525, 5998944872 (+5 more)`
- **In-Demand Skills (Snippet Coverage)** (`Confidence: Medium` | Based on `74` postings): Top technical requirements include Python in 58 of 74 snippets, SQL in 14 of 74 snippets, AWS in 9 of 74 snippets, Generative AI in 9 of 74 snippets, and C/C++ in 6 of 74 snippets.
  - *Evidence posting IDs:* `5964887967, 5966729525, 5968298408, 5969148398, 5969231083 (+62 more)`

## Recommendations
- **Recommended Job Title:** Python Software Engineer
- **Recommended Salary Band:** USD 115,612 - 150,280 per year
- **Top Skills to Lead With:**
  - Python (seen in 58 of 74 snippets)
  - SQL (seen in 14 of 74 snippets)
  - AWS (seen in 9 of 74 snippets)
  - Generative AI (seen in 9 of 74 snippets)
  - C/C++ (seen in 6 of 74 snippets)
- *Data caveat:* Adzuna returns truncated description snippets, so skill frequencies reflect title + snippet occurrences and undercount skills mentioned later in full job descriptions.

## Market Metrics Snapshot
### Demand & Recency
- Relevant postings analysed: **74**
- Posted in last 7 / 14 / 30 days: **37** / **58** / **74** (50.0% within 7 days)
- Unique hiring employers: **63**

### Compensation
- Currency & period: **USD (annual)**
- Disclosed non-predicted salaries: **10** (13.5% of relevant postings; excluded 63 Adzuna-predicted salaries)
- Median (annual): **USD 121,035** | Middle 50% (25th–75th): **USD 115,612 – 150,280**

### Top Hiring Employers
| Employer | Postings | Share |
| --- | ---: | ---: |
| Photon | 3 | 4.1% |
| Tek Ninjas | 3 | 4.1% |
| Digipulse Technologies, Inc | 2 | 2.7% |
| eTeam, Inc. | 2 | 2.7% |
| Insight Global | 2 | 2.7% |

### Top Skills (Title + Snippet)
| Skill | Frequency | Share |
| --- | --- | ---: |
| Python | seen in 58 of 74 snippets | 78.4% |
| SQL | seen in 14 of 74 snippets | 18.9% |
| AWS | seen in 9 of 74 snippets | 12.2% |
| Generative AI | seen in 9 of 74 snippets | 12.2% |
| C/C++ | seen in 6 of 74 snippets | 8.1% |
| Kubernetes | seen in 6 of 74 snippets | 8.1% |
| React | seen in 6 of 74 snippets | 8.1% |
| Linux | seen in 5 of 74 snippets | 6.8% |
| Snowflake | seen in 5 of 74 snippets | 6.8% |
| Angular | seen in 4 of 74 snippets | 5.4% |

## Run Notes
- Unique postings fetched: **99** | Relevant postings analysed: **74**
- Search broadening retries used: **0**
- Clarifying Q&A:
  - Round 1: ['What specific type of engineer are you hiring for (e.g., Software, Mechanical, Civil)?', 'Which city or metro area in Texas are you targeting for this role?'] → **python -m streamlit run app.py**
- Assumptions:
  - Applied saved work-mode preference 'on-site' from LangGraph Store.
  - Assumed Software Engineering discipline based on user input
  - Assumed statewide Texas scope since no specific city was provided
- Salary filtering log:
  - Excluded 63 posting(s) with Adzuna estimated salaries (salary_is_predicted=True).
  - Skipped 1 disclosed salary value(s) due to 'period_unclear' to keep USD annual data clean.
