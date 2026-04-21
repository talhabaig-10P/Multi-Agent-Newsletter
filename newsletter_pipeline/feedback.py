"""
Feedback Loop — Preference Learning
After each newsletter, the user rates it 1–5.
Ratings above 3 reinforce preferences; below 3 weaken them.
Weights are stored persistently and applied during relevance scoring.
"""

from typing import Dict, List, Optional

from newsletter_pipeline import store
from newsletter_pipeline.agents.preference_agent import UserPreferences


# Adjustment step per rating delta from neutral (3)
WEIGHT_STEP = 0.15
MIN_WEIGHT = 0.1
MAX_WEIGHT = 3.0


def _adjust(current: float, rating: int) -> float:
    """Shift weight up or down based on rating vs neutral (3)."""
    delta = (rating - 3) * WEIGHT_STEP
    return max(MIN_WEIGHT, min(MAX_WEIGHT, current + delta))


def process_feedback(
    profile_id: str,
    newsletter_id: str,
    rating: int,
    comment: str = "",
    featured_topics: Optional[List[str]] = None,
    featured_keywords: Optional[List[str]] = None,
) -> dict:
    """
    Record feedback and update topic/keyword weights.

    Args:
        profile_id: The user's profile ID
        newsletter_id: Identifier for this newsletter run (e.g. timestamp)
        rating: 1-5 user rating (1=terrible, 3=neutral, 5=excellent)
        comment: Optional free-text feedback
        featured_topics: Topics that appeared prominently in this newsletter
        featured_keywords: Keywords that appeared prominently in this newsletter

    Returns:
        Updated weights dict
    """
    if not 1 <= rating <= 5:
        raise ValueError(f"Rating must be 1–5, got {rating}")

    profile = store.get_profile(profile_id)
    if not profile:
        raise ValueError(f"Profile '{profile_id}' not found")

    store.add_feedback(profile_id, newsletter_id, rating, comment)

    topic_weights: Dict[str, float] = dict(profile.get("topic_weights", {}))
    keyword_weights: Dict[str, float] = dict(profile.get("keyword_weights", {}))

    for topic in (featured_topics or profile["preferences"]["topics"]):
        current = topic_weights.get(topic, 1.0)
        topic_weights[topic] = _adjust(current, rating)

    for kw in (featured_keywords or profile["preferences"]["keywords"]):
        current = keyword_weights.get(kw, 1.0)
        keyword_weights[kw] = _adjust(current, rating)

    if comment:
        _process_comment_hints(comment, topic_weights, keyword_weights,
                               profile["preferences"]["exclusions"], rating)

    store.update_weights(profile_id, topic_weights, keyword_weights)

    return {
        "profile_id": profile_id,
        "rating": rating,
        "topic_weights": topic_weights,
        "keyword_weights": keyword_weights,
    }


def _process_comment_hints(
    comment: str,
    topic_weights: dict,
    keyword_weights: dict,
    exclusions: list,
    rating: int,
) -> None:
    """
    Simple rule-based comment parsing:
    - Words like "too much X" or "less X" → downweight X
    - Words like "more X" or "love X" → upweight X
    - "never X" or "hate X" → approach MIN_WEIGHT
    """
    import re
    comment_lower = comment.lower()

    more_patterns = [r"more (\w+)", r"love (\w+)", r"great (\w+)", r"keep (\w+)"]
    less_patterns = [r"less (\w+)", r"too much (\w+)", r"fewer (\w+)", r"skip (\w+)", r"never (\w+)", r"hate (\w+)"]

    for pattern in more_patterns:
        for word in re.findall(pattern, comment_lower):
            if word not in exclusions:
                for key in list(topic_weights.keys()):
                    if word in key.lower():
                        topic_weights[key] = min(MAX_WEIGHT, topic_weights[key] + WEIGHT_STEP)
                for key in list(keyword_weights.keys()):
                    if word in key.lower():
                        keyword_weights[key] = min(MAX_WEIGHT, keyword_weights[key] + WEIGHT_STEP)

    for pattern in less_patterns:
        for word in re.findall(pattern, comment_lower):
            for key in list(topic_weights.keys()):
                if word in key.lower():
                    topic_weights[key] = max(MIN_WEIGHT, topic_weights[key] - WEIGHT_STEP * 2)
            for key in list(keyword_weights.keys()):
                if word in key.lower():
                    keyword_weights[key] = max(MIN_WEIGHT, keyword_weights[key] - WEIGHT_STEP * 2)


def apply_weights_to_preferences(profile: dict, prefs: UserPreferences) -> UserPreferences:
    """
    Expand the preference query using learned weights.
    Topics/keywords with high weight appear more times in the query string,
    effectively boosting their TF-IDF score during relevance scoring.
    """
    topic_weights = profile.get("topic_weights", {})
    keyword_weights = profile.get("keyword_weights", {})

    weighted_topics = []
    for topic in prefs.topics:
        weight = topic_weights.get(topic, 1.0)
        repeats = max(1, round(weight * 2))
        weighted_topics.extend([topic] * repeats)

    weighted_keywords = []
    for kw in prefs.keywords:
        weight = keyword_weights.get(kw, 1.0)
        repeats = max(1, round(weight * 2))
        weighted_keywords.extend([kw] * repeats)

    return UserPreferences(
        topics=weighted_topics,
        keywords=weighted_keywords,
        exclusions=prefs.exclusions,
        preferred_sources=prefs.preferred_sources,
        technical_depth=prefs.technical_depth,
        summary=prefs.summary,
    )


def prompt_for_feedback(profile_id: str, newsletter_id: str) -> Optional[dict]:
    """
    Interactive CLI feedback prompt. Returns None if user skips.
    """
    print()
    print("━" * 60)
    print("  Feedback — How was this newsletter?")
    print("━" * 60)
    print("  Rate 1–5  (1=poor, 3=ok, 5=excellent)  or press Enter to skip")
    print()

    raw = input("  Rating: ").strip()
    if not raw:
        print("  Skipped. No changes to preferences.")
        return None

    try:
        rating = int(raw)
        if not 1 <= rating <= 5:
            raise ValueError()
    except ValueError:
        print("  Invalid rating — skipped.")
        return None

    comment = input("  Comments (optional, press Enter to skip): ").strip()

    result = process_feedback(
        profile_id=profile_id,
        newsletter_id=newsletter_id,
        rating=rating,
        comment=comment,
    )

    label = {1: "noted — adjusting down", 2: "ok — slightly adjusting down",
             3: "neutral — no changes", 4: "great — boosting these topics",
             5: "excellent — reinforcing preferences!"}
    print(f"\n  Saved! [{rating}/5] {label.get(rating, '')}")
    print()
    return result
