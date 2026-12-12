"""Central configuration, thresholds, rate limits, and LLM factory."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# --- API Credentials & Model Selection ---
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_FALLBACK_MODEL: str = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash-lite")

ADZUNA_APP_ID: str = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY: str = os.getenv("ADZUNA_APP_KEY", "")

# --- Adzuna Client Limits & Caching ---
ADZUNA_BASE_URL: str = "https://api.adzuna.com/v1/api/jobs"
ADZUNA_RESULTS_PER_PAGE: int = 50
ADZUNA_TIMEOUT_SECONDS: float = 15.0
ADZUNA_MAX_RETRIES: int = 3
ADZUNA_CACHE_DIR: Path = Path(".cache/adzuna")
ADZUNA_CACHE_TTL_SECONDS: int = 60 * 60 * 24  # 24 hours to protect ~250 calls/day quota

# --- Graph Loop & Concurrency Caps (enforced in code, never in prompts) ---
MAX_CLARIFY_ROUNDS: int = 2
MAX_BROADEN_RETRIES: int = 2
MAX_TOOL_LOOPS: int = 3
MAX_PAGES_PER_FETCH: int = 5  # 5 pages * 50 results = 250 max postings per query
MIN_POSTINGS_THRESHOLD: int = 15
BATCH_SIZE: int = 25
MAX_CONCURRENCY: int = 3

# --- Confidence Thresholds (supporting posting counts) ---
CONFIDENCE_HIGH_MIN: int = 40
CONFIDENCE_MEDIUM_MIN: int = 15
MIN_DISCLOSED_SALARIES: int = 5

# --- Output Directory ---
OUTPUT_DIR: Path = Path("outputs")

# --- Location -> Adzuna Country Code Mapping ---
# Adzuna uses 2-letter country codes in its endpoint path.
COUNTRY_CODE_MAP: dict[str, str] = {
    # India
    "india": "in",
    "bangalore": "in",
    "bengaluru": "in",
    "mumbai": "in",
    "delhi": "in",
    "new delhi": "in",
    "ncr": "in",
    "gurgaon": "in",
    "gurugram": "in",
    "noida": "in",
    "hyderabad": "in",
    "pune": "in",
    "chennai": "in",
    "kolkata": "in",
    # United States
    "us": "us",
    "usa": "us",
    "united states": "us",
    "texas": "us",
    "austin": "us",
    "dallas": "us",
    "houston": "us",
    "california": "us",
    "san francisco": "us",
    "los angeles": "us",
    "new york": "us",
    "nyc": "us",
    "seattle": "us",
    "chicago": "us",
    "boston": "us",
    "atlanta": "us",
    "denver": "us",
    "florida": "us",
    # United Kingdom
    "uk": "gb",
    "gb": "gb",
    "united kingdom": "gb",
    "england": "gb",
    "london": "gb",
    "manchester": "gb",
    "birmingham": "gb",
    "edinburgh": "gb",
    # Canada
    "canada": "ca",
    "toronto": "ca",
    "vancouver": "ca",
    "montreal": "ca",
    # Australia
    "australia": "au",
    "sydney": "au",
    "melbourne": "au",
    # Germany
    "germany": "de",
    "berlin": "de",
    "munich": "de",
    # Singapore
    "singapore": "sg",
}

DEFAULT_CURRENCY_BY_COUNTRY: dict[str, str] = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "sg": "SGD",
}

# Shared rate limiter keeps Gemini Flash-Lite safely under free-tier ~15 RPM.
_GEMINI_RATE_LIMITER = InMemoryRateLimiter(
    requests_per_second=0.2,  # 12 requests per minute average
    check_every_n_seconds=0.1,
    max_bucket_size=3,
)

# Optional test override so Phase 3 tests can inject a fake LLM cleanly.
_LLM_OVERRIDE: Optional[Any] = None


def set_llm_override(llm: Optional[Any]) -> None:
    """Override get_llm() return value (used by offline tests)."""
    global _LLM_OVERRIDE
    _LLM_OVERRIDE = llm


def infer_country_code(location: str) -> tuple[str, Optional[str]]:
    """Infer a 2-letter Adzuna country code from a location string.

    Returns (country_code, assumption_note_if_defaulted).
    """
    normalized = (location or "").strip().lower()
    for keyword, code in COUNTRY_CODE_MAP.items():
        if re.search(rf"\b{re.escape(keyword)}\b", normalized):
            return code, None
    return "us", f"Could not infer country from '{location}'; defaulted Adzuna country code to 'us'."


def get_llm(
    temperature: Optional[float] = None,
    model_name: Optional[str] = None,
    with_fallback: bool = True,
) -> Any:
    """Create a configured Gemini chat model with rate limiting and optional fallback."""
    if _LLM_OVERRIDE is not None:
        return _LLM_OVERRIDE

    if not GEMINI_API_KEY:
        raise ValueError(
            "Missing GEMINI_API_KEY (or GOOGLE_API_KEY). Copy .env.example to .env and add your free key."
        )

    chosen_model = model_name or GEMINI_MODEL
    kwargs: dict[str, Any] = {
        "model": chosen_model,
        "api_key": GEMINI_API_KEY,
        "max_retries": 2,
        "rate_limiter": _GEMINI_RATE_LIMITER,
    }
    # Gemini 3.5 Flash-Lite uses fixed sampling defaults and warns if temperature is passed.
    if temperature is not None and "3.5" not in chosen_model:
        kwargs["temperature"] = temperature

    primary = ChatGoogleGenerativeAI(**kwargs)

    if with_fallback and GEMINI_FALLBACK_MODEL and chosen_model != GEMINI_FALLBACK_MODEL:
        fb_kwargs = {
            "model": GEMINI_FALLBACK_MODEL,
            "api_key": GEMINI_API_KEY,
            "max_retries": 2,
            "rate_limiter": _GEMINI_RATE_LIMITER,
        }
        if temperature is not None and "3.5" not in GEMINI_FALLBACK_MODEL:
            fb_kwargs["temperature"] = temperature
        fallback = ChatGoogleGenerativeAI(**fb_kwargs)
        return primary.with_fallbacks([fallback])  # type: ignore[return-value]

    return primary
