# Talent Market Brief: UI Designer — Texas

**Data Source:** Adzuna Jobs API (`country=us`)

## Executive Summary
Our analysis of Adzuna Jobs API data for UI Designer roles in Texas shows 40 relevant postings across 27 unique employers. With 11 jobs posted in the last 7 days and 23 in the last 14 days, hiring activity remains active.

## Hiring Outlook
- **Outlook:** **Favourable** — Measured posting volume (40 postings) indicates manageable competition, though 7.5% pay disclosure requires salary validation.
- *Scope note:* Outlook reflects employer job-posting demand only; candidate supply is not measured.

## Key Insights
- **Hiring Demand & Recency** (`Confidence: High` | Based on `40` postings): Out of 40 relevant postings, 11 were posted in the last 7 days and 23 in the last 14 days, yielding a recent 7-day share of 27.5%.
  - *Evidence posting IDs:* `5993804328, 5974929828, 5977900467, 5988885014, 5972231224 (+35 more)`
- **Employer Concentration** (`Confidence: High` | Based on `40` postings): There are 27 unique employers hiring for this role, with the top 2 employers holding a 30.0% share of the market.
  - *Evidence posting IDs:* `5979405280, 5979405218, 5979405353, 5979405206, 5979405174 (+13 more)`
- **Compensation & Disclosure** (`Confidence: Low` | Based on `3` postings): Pay data is currently insufficient, with only 3 disclosed salaries out of 40 postings, representing a pay disclosure rate of 7.5%.
  - *Evidence posting IDs:* `5964063154, 5986357325, 5987542268`
- **In-Demand Skills (Snippet Coverage)** (`Confidence: Medium` | Based on `40` postings): Top skills include Angular and TypeScript, each seen in 3 of 40 snippets.
  - *Evidence posting IDs:* `5986357325, 5988885014, 5990439424, 5990439433, 5993804328 (+1 more)`

## Recommendations
- **Recommended Job Title:** UI Designer
- **Recommended Salary Band:** Insufficient pay data
- **Top Skills to Lead With:**
  - Angular (seen in 3 of 40 snippets)
  - TypeScript (seen in 3 of 40 snippets)
  - Adobe Lightroom (seen in 2 of 40 snippets)
  - Adobe Photoshop (seen in 2 of 40 snippets)
  - Adobe Substance 3D (seen in 2 of 40 snippets)
- *Data caveat:* Adzuna returns truncated description snippets, so skill frequencies reflect title + snippet occurrences and undercount skills mentioned later in full job descriptions.

## Market Metrics Snapshot
### Demand & Recency
- Relevant postings analysed: **40**
- Posted in last 7 / 14 / 30 days: **11** / **23** / **40** (27.5% within 7 days)
- Unique hiring employers: **27**

### Compensation
- Currency & period: **USD (annual)**
- Disclosed non-predicted salaries: **3** (7.5% of relevant postings; excluded 36 Adzuna-predicted salaries)
- Salary range: **Insufficient pay data** (< 5 disclosed non-predicted postings)

### Top Hiring Employers
| Employer | Postings | Share |
| --- | ---: | ---: |
| Hudson Manpower | 10 | 25.0% |
| Aditi Consulting | 2 | 5.0% |
| Cognizant | 2 | 5.0% |
| Q2 Software | 2 | 5.0% |
| Workada | 2 | 5.0% |

### Top Skills (Title + Snippet)
| Skill | Frequency | Share |
| --- | --- | ---: |
| Angular | seen in 3 of 40 snippets | 7.5% |
| TypeScript | seen in 3 of 40 snippets | 7.5% |
| Adobe Lightroom | seen in 2 of 40 snippets | 5.0% |
| Adobe Photoshop | seen in 2 of 40 snippets | 5.0% |
| Adobe Substance 3D | seen in 2 of 40 snippets | 5.0% |
| Canva | seen in 2 of 40 snippets | 5.0% |
| Figma | seen in 2 of 40 snippets | 5.0% |
| JavaScript | seen in 2 of 40 snippets | 5.0% |
| React | seen in 2 of 40 snippets | 5.0% |
| .NET | seen in 1 of 40 snippets | 2.5% |

## Run Notes
- Unique postings fetched: **93** | Relevant postings analysed: **40**
- Search broadening retries used: **0**
- Clarifying Q&A:
  - Round 1: ['What specific type of engineer are you looking for (e.g., Software, Mechanical, Civil)?', 'Which city or metro area in Texas would you like to target?'] → **UI Designer**
- Assumptions:
  - Location broadened to statewide Texas due to user providing UI Designer role after initial Texas request
- Salary filtering log:
  - Excluded 36 posting(s) with Adzuna estimated salaries (salary_is_predicted=True).
  - Skipped 1 disclosed salary value(s) due to 'period_unclear' to keep USD annual data clean.
- Warnings / Errors:
  - Batch 3 LLM analysis failed (RuntimeError); kept postings as relevant without extracted skills.
