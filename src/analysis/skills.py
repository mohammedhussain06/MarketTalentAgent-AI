"""Skill normalization, variant merging, and per-posting counting."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

# Canonical skill synonym map: lowercase alias -> canonical display name.
SKILL_SYNONYMS: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "mysql": "MySQL",
    "ms sql": "SQL Server",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "t-sql": "SQL Server",
    "tsql": "SQL Server",
    "sql": "SQL",
    "nosql": "NoSQL",
    "mongo": "MongoDB",
    "mongodb": "MongoDB",
    "py": "Python",
    "python": "Python",
    "python3": "Python",
    "r": "R",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "node": "Node.js",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "tableau": "Tableau",
    "looker": "Looker",
    "excel": "Excel",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "git": "Git",
    "github": "Git",
    "spark": "Apache Spark",
    "pyspark": "Apache Spark",
    "apache spark": "Apache Spark",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "dbt": "dbt",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "redshift": "Redshift",
    "etl": "ETL",
    "elt": "ELT",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "ai": "AI",
    "artificial intelligence": "AI",
    "genai": "Generative AI",
    "generative ai": "Generative AI",
    "ai/ml": "AI / Machine Learning",
    "ai / ml": "AI / Machine Learning",
    "devsecops": "DevSecOps",
    "sre": "SRE",
    "site reliability engineering": "SRE",
    "llm": "LLMs",
    "llms": "LLMs",
    "nlp": "NLP",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "java": "Java",
    "c#": "C#",
    "csharp": "C#",
    "c++": "C++",
    "cpp": "C++",
    "go": "Go",
    "golang": "Go",
    "rust": "Rust",
    "scala": "Scala",
    "terraform": "Terraform",
    "linux": "Linux",
    "jira": "Jira",
    "agile": "Agile",
    "scrum": "Scrum",
    "rest": "REST APIs",
    "rest api": "REST APIs",
    "restful": "REST APIs",
    "graphql": "GraphQL",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "spring boot": "Spring Boot",
    "springboot": "Spring Boot",
    "data visualization": "Data Visualization",
    "statistics": "Statistics",
    "statistical analysis": "Statistics",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
}


def normalize_skill(raw_skill: str) -> str:
    """Map a raw skill string to its canonical name while preserving unknown skills cleanly."""
    cleaned = re.sub(r"\s+", " ", (raw_skill or "").strip())
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if lowered in SKILL_SYNONYMS:
        return SKILL_SYNONYMS[lowered]
    # Preserve short uppercase acronyms (e.g. 'SAS', 'SAP'), title-case multi-word terms.
    if cleaned.isupper() and len(cleaned) <= 5:
        return cleaned
    return cleaned


def aggregate_skills(
    relevant_postings: list[dict[str, Any]],
    skills_by_id: dict[str, list[str]],
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """Count each canonical skill at most once per posting and format 'seen in x of n snippets'."""
    total = len(relevant_postings)
    if total == 0:
        return []

    posting_sets: dict[str, set[str]] = defaultdict(set)
    for posting in relevant_postings:
        pid = str(posting.get("id") or "")
        if not pid:
            continue
        raw_skills = skills_by_id.get(pid) or []
        canonical_in_posting = {
            norm for s in raw_skills if (norm := normalize_skill(s))
        }
        for skill in canonical_in_posting:
            posting_sets[skill].add(pid)

    ranked = sorted(
        posting_sets.items(),
        key=lambda item: (-len(item[1]), item[0].lower()),
    )[:top_n]

    results: list[dict[str, Any]] = []
    for skill_name, id_set in ranked:
        count = len(id_set)
        share_pct = round(100.0 * count / total, 1)
        results.append(
            {
                "skill": skill_name,
                "count": count,
                "total_postings": total,
                "share_pct": share_pct,
                "display_text": f"{skill_name} (seen in {count} of {total} snippets)",
                "posting_ids": sorted(id_set),
            }
        )
    return results
