"""
Persistent User Profile Store
File-based JSON store. Profiles survive restarts.

Schema:
  UserProfile:
    id: str                    — unique profile identifier
    name: str                  — human-readable label
    preferences:
      topics: List[str]        — broad interest areas
      keywords: List[str]      — specific terms to look for
      exclusions: List[str]    — topics/terms to avoid
      tone: str                — "formal" | "casual" | "technical"
      technical_depth: str     — "low" | "medium" | "high"
      preferred_sources: List[str]
    topic_weights: Dict[str, float]   — learned weights (start at 1.0, adjusted by feedback)
    keyword_weights: Dict[str, float] — learned keyword importance
    feedback_history: List[FeedbackEntry]
    newsletter_count: int      — total newsletters generated
    created_at: str
    updated_at: str
    schedule:
      enabled: bool
      time: str                — "HH:MM" in 24h format
      timezone: str            — e.g. "UTC", "America/New_York"
"""

import json
import os
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


STORE_PATH = Path(os.getenv("NEWSLETTER_STORE_PATH", "newsletter_pipeline/data/profiles.json"))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_profile(name: str, preferences: dict) -> dict:
    topics = preferences.get("topics", ["technology"])
    keywords = preferences.get("keywords", [])
    return {
        "id": str(uuid.uuid4())[:8],
        "name": name,
        "preferences": {
            "topics": topics,
            "keywords": keywords,
            "exclusions": preferences.get("exclusions", []),
            "tone": preferences.get("tone", "casual"),
            "technical_depth": preferences.get("technical_depth", "medium"),
            "preferred_sources": preferences.get("preferred_sources", []),
            "summary": preferences.get("summary", f"Newsletter about {', '.join(topics[:2])}"),
        },
        "topic_weights": {t: 1.0 for t in topics},
        "keyword_weights": {k: 1.0 for k in keywords},
        "feedback_history": [],
        "newsletter_count": 0,
        "created_at": _now(),
        "updated_at": _now(),
        "schedule": {
            "enabled": False,
            "time": "08:00",
            "timezone": "UTC",
        },
    }


def _load() -> dict:
    if not STORE_PATH.exists():
        return {"profiles": {}, "version": "1"}
    with open(STORE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _save(data: dict) -> None:
    STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(STORE_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def create_profile(name: str, preferences: dict) -> dict:
    """Create a new user profile and persist it."""
    data = _load()
    profile = _default_profile(name, preferences)
    data["profiles"][profile["id"]] = profile
    _save(data)
    return profile


def get_profile(profile_id: str) -> Optional[dict]:
    """Retrieve a profile by ID. Returns None if not found."""
    data = _load()
    return data["profiles"].get(profile_id)


def list_profiles() -> List[dict]:
    """Return all stored profiles."""
    data = _load()
    return list(data["profiles"].values())


def update_profile(profile_id: str, updates: dict) -> Optional[dict]:
    """Merge updates into a profile and persist."""
    data = _load()
    if profile_id not in data["profiles"]:
        return None
    profile = data["profiles"][profile_id]
    _deep_merge(profile, updates)
    profile["updated_at"] = _now()
    _save(data)
    return profile


def delete_profile(profile_id: str) -> bool:
    data = _load()
    if profile_id not in data["profiles"]:
        return False
    del data["profiles"][profile_id]
    _save(data)
    return True


def add_feedback(profile_id: str, newsletter_id: str, rating: int, comment: str = "") -> Optional[dict]:
    """Append a feedback entry to the profile's history."""
    data = _load()
    if profile_id not in data["profiles"]:
        return None
    entry = {
        "newsletter_id": newsletter_id,
        "rating": rating,
        "comment": comment,
        "timestamp": _now(),
    }
    data["profiles"][profile_id]["feedback_history"].append(entry)
    data["profiles"][profile_id]["updated_at"] = _now()
    _save(data)
    return entry


def increment_newsletter_count(profile_id: str) -> None:
    data = _load()
    if profile_id in data["profiles"]:
        data["profiles"][profile_id]["newsletter_count"] += 1
        data["profiles"][profile_id]["updated_at"] = _now()
        _save(data)


def update_weights(profile_id: str, topic_weights: dict, keyword_weights: dict) -> None:
    """Persist updated topic/keyword weights after feedback processing."""
    data = _load()
    if profile_id not in data["profiles"]:
        return
    data["profiles"][profile_id]["topic_weights"] = topic_weights
    data["profiles"][profile_id]["keyword_weights"] = keyword_weights
    data["profiles"][profile_id]["updated_at"] = _now()
    _save(data)


def _deep_merge(base: dict, updates: dict) -> None:
    for key, value in updates.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
