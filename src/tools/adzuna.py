"""Adzuna Jobs API client (with cache, timeout, backoff) and LangChain @tool."""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Optional

import httpx
from langchain_core.tools import tool

from src.config import (
    ADZUNA_APP_ID,
    ADZUNA_APP_KEY,
    ADZUNA_BASE_URL,
    ADZUNA_CACHE_DIR,
    ADZUNA_CACHE_TTL_SECONDS,
    ADZUNA_MAX_RETRIES,
    ADZUNA_RESULTS_PER_PAGE,
    ADZUNA_TIMEOUT_SECONDS,
    DEFAULT_CURRENCY_BY_COUNTRY,
)

# In-memory cache of normalized postings keyed by cache_key so the @tool can pass
# a compact summary to the LLM while fetch_tools retrieves full posting objects.
_POSTING_BUFFER: dict[str, list[dict[str, Any]]] = {}


def _build_cache_key(params: dict[str, Any]) -> str:
    """Create a deterministic hash key from public search params (never secrets)."""
    serialized = json.dumps(params, sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:24]


def _normalize_posting(raw: dict[str, Any], country_code: str) -> dict[str, Any]:
    """Extract only the clean fields our pipeline needs from an Adzuna job object."""
    company_obj = raw.get("company") or {}
    location_obj = raw.get("location") or {}
    title = (raw.get("title") or "").strip()
    company = (company_obj.get("display_name") or "Unknown").strip()
    location = (location_obj.get("display_name") or "").strip()
    raw_id = str(raw.get("id") or "").strip()
    if not raw_id:
        raw_id = _build_cache_key({"title": title, "company": company, "location": location})

    return {
        "id": raw_id,
        "title": title,
        "company": company,
        "location": location,
        "created": (raw.get("created") or "").strip(),
        "description": (raw.get("description") or "").strip(),
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) in {"1", "true", "True"},
        "currency": DEFAULT_CURRENCY_BY_COUNTRY.get(country_code.lower(), "USD"),
        "redirect_url": (raw.get("redirect_url") or "").strip(),
        "country_code": country_code.lower(),
    }


def get_cached_postings(cache_key: str) -> list[dict[str, Any]]:
    """Retrieve normalized postings stored by a recent Adzuna tool call."""
    if cache_key in _POSTING_BUFFER:
        return list(_POSTING_BUFFER[cache_key])

    cache_file = ADZUNA_CACHE_DIR / f"{cache_key}.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return list(data.get("postings", []))
    return []


class AdzunaClient:
    """Resilient HTTP client for the Adzuna Jobs Search API."""

    def __init__(
        self,
        app_id: Optional[str] = None,
        app_key: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        use_cache: bool = True,
    ) -> None:
        self.app_id = app_id if app_id is not None else ADZUNA_APP_ID
        self.app_key = app_key if app_key is not None else ADZUNA_APP_KEY
        self.cache_dir = cache_dir if cache_dir is not None else ADZUNA_CACHE_DIR
        self.use_cache = use_cache

    def _read_disk_cache(self, cache_key: str) -> Optional[dict[str, Any]]:
        if not self.use_cache:
            return None
        cache_file = self.cache_dir / f"{cache_key}.json"
        if not cache_file.exists():
            return None
        try:
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            cached_at = float(payload.get("cached_at", 0))
            if time.time() - cached_at <= ADZUNA_CACHE_TTL_SECONDS:
                return payload
        except (OSError, ValueError, TypeError):
            return None
        return None

    def _write_disk_cache(self, cache_key: str, payload: dict[str, Any]) -> None:
        if not self.use_cache:
            return
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = self.cache_dir / f"{cache_key}.json"
            cache_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            pass

    def search(
        self,
        what: str,
        where: str = "",
        country_code: str = "us",
        max_days_old: int = 30,
        page: int = 1,
        results_per_page: int = ADZUNA_RESULTS_PER_PAGE,
    ) -> dict[str, Any]:
        """Fetch one page of job postings from Adzuna with caching and backoff."""
        country = (country_code or "us").strip().lower()
        safe_page = max(1, int(page))
        safe_rpp = min(50, max(1, int(results_per_page)))
        safe_days = max(1, int(max_days_old))

        public_params: dict[str, Any] = {
            "country": country,
            "page": safe_page,
            "what": what.strip(),
            "where": where.strip(),
            "max_days_old": safe_days,
            "results_per_page": safe_rpp,
        }
        cache_key = _build_cache_key(public_params)

        cached = self._read_disk_cache(cache_key)
        if cached is not None:
            postings = list(cached.get("postings", []))
            _POSTING_BUFFER[cache_key] = postings
            return {
                "cache_key": cache_key,
                "from_cache": True,
                "total_available": int(cached.get("total_available", len(postings))),
                "fetched_count": len(postings),
                "postings": postings,
                "error": None,
            }

        if not self.app_id or not self.app_key:
            return {
                "cache_key": cache_key,
                "from_cache": False,
                "total_available": 0,
                "fetched_count": 0,
                "postings": [],
                "error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment.",
            }

        url = f"{ADZUNA_BASE_URL}/{country}/search/{safe_page}"
        query_params: dict[str, Any] = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "what": what.strip(),
            "results_per_page": safe_rpp,
            "max_days_old": safe_days,
            "content-type": "application/json",
        }
        if where.strip():
            query_params["where"] = where.strip()

        last_error: Optional[str] = None
        for attempt in range(ADZUNA_MAX_RETRIES + 1):
            try:
                with httpx.Client(timeout=ADZUNA_TIMEOUT_SECONDS) as client:
                    resp = client.get(url, params=query_params)

                if resp.status_code == 200:
                    body = resp.json()
                    raw_results = body.get("results") or []
                    postings = [_normalize_posting(item, country) for item in raw_results]
                    total_available = int(body.get("count") or len(postings))

                    payload = {
                        "cached_at": time.time(),
                        "params": public_params,
                        "total_available": total_available,
                        "postings": postings,
                    }
                    self._write_disk_cache(cache_key, payload)
                    _POSTING_BUFFER[cache_key] = postings

                    return {
                        "cache_key": cache_key,
                        "from_cache": False,
                        "total_available": total_available,
                        "fetched_count": len(postings),
                        "postings": postings,
                        "error": None,
                    }

                if resp.status_code == 429 or resp.status_code >= 500:
                    last_error = f"Adzuna API returned HTTP {resp.status_code} on page {safe_page}."
                else:
                    # Non-retryable client error (e.g., 400/401/403)
                    return {
                        "cache_key": cache_key,
                        "from_cache": False,
                        "total_available": 0,
                        "fetched_count": 0,
                        "postings": [],
                        "error": f"Adzuna API error HTTP {resp.status_code} for country '{country}'.",
                    }
            except httpx.TimeoutException:
                last_error = f"Adzuna API request timed out after {ADZUNA_TIMEOUT_SECONDS}s."
            except httpx.HTTPError as exc:
                # Never include request URL/params in error text to avoid leaking keys.
                last_error = f"Adzuna HTTP transport error: {type(exc).__name__}."

            if attempt < ADZUNA_MAX_RETRIES:
                backoff = (2**attempt) + random.uniform(0.1, 0.5)
                time.sleep(backoff)

        return {
            "cache_key": cache_key,
            "from_cache": False,
            "total_available": 0,
            "fetched_count": 0,
            "postings": [],
            "error": last_error or "Unknown Adzuna API error.",
        }


# Default client instance used by the LangChain tool (can be swapped in tests)
_DEFAULT_CLIENT: Optional[AdzunaClient] = None


def set_adzuna_client(client: Optional[AdzunaClient]) -> None:
    """Override the Adzuna client (useful for offline fake-API tests)."""
    global _DEFAULT_CLIENT
    _DEFAULT_CLIENT = client


def get_adzuna_client() -> AdzunaClient:
    """Return the active AdzunaClient instance."""
    return _DEFAULT_CLIENT if _DEFAULT_CLIENT is not None else AdzunaClient()


@tool
def search_adzuna_jobs(
    what: str,
    where: str = "",
    country_code: str = "us",
    max_days_old: int = 30,
    page: int = 1,
) -> str:
    """Search live job postings via the Adzuna Jobs API.

    Args:
        what: Job title or role keywords (e.g. 'Data Analyst').
        where: City, state, or region (e.g. 'Bangalore' or 'Austin, Texas').
        country_code: Two-letter Adzuna country code ('in', 'us', 'gb', 'ca', 'au', 'de', 'sg').
        max_days_old: Maximum age of postings in days (e.g. 30 or 60).
        page: 1-based result page number (up to 50 results per page).

    Returns:
        JSON summary with cache_key, total_available, fetched_count, sample_titles, and error.
    """
    client = get_adzuna_client()
    result = client.search(
        what=what,
        where=where,
        country_code=country_code,
        max_days_old=max_days_old,
        page=page,
        results_per_page=ADZUNA_RESULTS_PER_PAGE,
    )

    sample_titles = [p["title"] for p in result["postings"][:5] if p.get("title")]
    compact_summary = {
        "cache_key": result["cache_key"],
        "from_cache": result["from_cache"],
        "total_available": result["total_available"],
        "fetched_count": result["fetched_count"],
        "sample_titles": sample_titles,
        "error": result["error"],
    }
    return json.dumps(compact_summary)
