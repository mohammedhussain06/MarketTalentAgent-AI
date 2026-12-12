"""Offline tests for AdzunaClient resilience, caching, backoff, and key safety."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

import src.tools.adzuna as adzuna_mod
from src.tools.adzuna import AdzunaClient


def _patch_httpx_transport(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    transport = httpx.MockTransport(handler)
    real_client = httpx.Client

    def _factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(adzuna_mod.httpx, "Client", _factory)


def test_adzuna_cache_hit_and_secret_safety(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(adzuna_mod.time, "sleep", lambda _: None)
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        assert request.url.params["results_per_page"] == "50"
        return httpx.Response(
            200,
            json={
                "count": 1,
                "results": [
                    {
                        "id": "job-1",
                        "title": "Data Analyst",
                        "company": {"display_name": "TestCo"},
                        "location": {"display_name": "Bangalore"},
                        "created": "2026-12-10T10:00:00Z",
                        "description": "SQL and Python",
                        "salary_min": 1200000,
                        "salary_max": 1500000,
                        "salary_is_predicted": "0",
                    }
                ],
            },
        )

    _patch_httpx_transport(monkeypatch, handler)
    client = AdzunaClient(
        app_id="SECRET_APP_ID_123",
        app_key="SECRET_APP_KEY_456",
        cache_dir=tmp_path,
        use_cache=True,
    )

    res1 = client.search(what="Data Analyst", where="Bangalore", country_code="in", results_per_page=99)
    assert res1["error"] is None
    assert res1["from_cache"] is False
    assert res1["fetched_count"] == 1
    assert call_count == 1

    # Second identical search must use on-disk cache
    res2 = client.search(what="Data Analyst", where="Bangalore", country_code="in", results_per_page=50)
    assert res2["from_cache"] is True
    assert res2["fetched_count"] == 1
    assert call_count == 1

    # Verify secrets never appear in cached files
    cache_files = list(tmp_path.glob("*.json"))
    assert len(cache_files) == 1
    raw_cache = cache_files[0].read_text(encoding="utf-8")
    assert "SECRET_APP_ID_123" not in raw_cache
    assert "SECRET_APP_KEY_456" not in raw_cache


def test_adzuna_retries_429_and_500_with_backoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sleeps: list[float] = []
    monkeypatch.setattr(adzuna_mod.time, "sleep", lambda s: sleeps.append(s))

    statuses = [429, 503, 200]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        code = statuses[idx]
        idx += 1
        if code == 200:
            return httpx.Response(200, json={"count": 0, "results": []})
        return httpx.Response(code, json={"error": "rate limit"})

    _patch_httpx_transport(monkeypatch, handler)
    client = AdzunaClient(app_id="id", app_key="key", cache_dir=tmp_path, use_cache=False)

    res = client.search(what="Data Analyst", where="Austin", country_code="us")
    assert res["error"] is None
    assert idx == 3
    assert len(sleeps) == 2


def test_adzuna_timeout_returns_clean_error_without_leaking_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(adzuna_mod.time, "sleep", lambda _: None)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    _patch_httpx_transport(monkeypatch, handler)
    client = AdzunaClient(
        app_id="MY_SECRET_ID",
        app_key="MY_SECRET_KEY",
        cache_dir=tmp_path,
        use_cache=False,
    )

    res = client.search(what="Engineer", where="Texas", country_code="us")
    assert res["fetched_count"] == 0
    assert res["error"] is not None
    assert "timed out" in res["error"].lower()
    assert "MY_SECRET_ID" not in res["error"]
    assert "MY_SECRET_KEY" not in res["error"]
