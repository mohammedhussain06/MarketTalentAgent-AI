"""Long-term cross-run preference memory backed by LangGraph's InMemoryStore."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from langgraph.store.memory import InMemoryStore

PREFS_CACHE_PATH: Path = Path(".cache/user_preferences.json")
PREFS_KEY: str = "preferences"


def _prefs_namespace(user_id: str) -> tuple[str, str]:
    clean_id = (user_id or "default").strip() or "default"
    return ("users", clean_id)


def load_store_from_disk(store: InMemoryStore, prefs_path: Optional[Path] = None) -> None:
    """Hydrate InMemoryStore from local JSON mirror if present."""
    path = prefs_path or PREFS_CACHE_PATH
    if not path.exists():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for user_id, prefs in data.items():
                if isinstance(prefs, dict):
                    store.put(_prefs_namespace(user_id), PREFS_KEY, prefs)
    except (OSError, ValueError, TypeError):
        pass


def persist_store_to_disk(
    user_id: str,
    prefs: dict[str, Any],
    prefs_path: Optional[Path] = None,
) -> None:
    """Persist updated user preferences to local JSON so Store survives CLI restarts."""
    path = prefs_path or PREFS_CACHE_PATH
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        existing: dict[str, Any] = {}
        if path.exists():
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        existing[(user_id or "default").strip() or "default"] = prefs
        path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    except (OSError, ValueError, TypeError):
        pass


def create_preference_store(
    prefs_path: Optional[Path] = None,
    load_disk: bool = True,
) -> InMemoryStore:
    """Create a LangGraph InMemoryStore pre-loaded with saved user preferences."""
    store = InMemoryStore()
    if load_disk:
        load_store_from_disk(store, prefs_path=prefs_path)
    return store


def get_user_preferences(store: Any, user_id: str) -> dict[str, Any]:
    """Read saved preference dictionary for a user from LangGraph Store."""
    if store is None:
        return {}
    item = store.get(_prefs_namespace(user_id), PREFS_KEY)
    if item is None:
        return {}
    value = getattr(item, "value", None)
    return dict(value) if isinstance(value, dict) else {}


def save_user_preferences(
    store: Any,
    user_id: str,
    country_code: str,
    currency: Optional[str],
    work_mode: Optional[str],
    persist_disk: bool = True,
    prefs_path: Optional[Path] = None,
) -> None:
    """Update user preferences (currency per country + default work_mode) in LangGraph Store."""
    if store is None:
        return
    if not currency and not work_mode:
        return

    current = get_user_preferences(store, user_id)
    currency_map = dict(current.get("currency_by_country") or {})
    if currency:
        currency_map[country_code.lower()] = currency.strip().upper()
    if work_mode:
        current["work_mode"] = work_mode.strip().lower()
    current["currency_by_country"] = currency_map

    store.put(_prefs_namespace(user_id), PREFS_KEY, current)
    if persist_disk:
        persist_store_to_disk(user_id, current, prefs_path=prefs_path)
