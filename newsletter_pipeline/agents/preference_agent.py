"""
Agent 1: Preference Agent
Parses natural language user input into a structured UserPreferences object.
"""

import json
import re
from typing import List, Optional

from pydantic import BaseModel, Field

from newsletter_pipeline.llm_client import call_llm


class UserPreferences(BaseModel):
    topics: List[str] = Field(
        description="List of topics the user is interested in (e.g. ['AI', 'open source', 'startups'])"
    )
    keywords: List[str] = Field(
        description="Specific keywords or technologies to look for"
    )
    exclusions: List[str] = Field(
        default_factory=list,
        description="Topics or keywords the user explicitly does NOT want"
    )
    preferred_sources: List[str] = Field(
        default_factory=list,
        description="Preferred news sources if mentioned (e.g. ['ArXiv', 'TechCrunch'])"
    )
    technical_depth: str = Field(
        default="medium",
        description="Preferred depth: 'low' (news/summaries), 'medium' (mixed), 'high' (research/technical)"
    )
    summary: str = Field(
        description="A one-sentence summary of what the user wants"
    )


SYSTEM_PROMPT = """You are a preference parser for a personalized newsletter system.
Your job is to extract structured preferences from natural language user input.
Always respond with valid JSON only — no markdown fences, no explanation."""

EXTRACTION_PROMPT = """Extract the user's newsletter preferences from this input:

"{user_input}"

Return a JSON object with these exact fields:
{{
  "topics": ["list of broad topics they care about"],
  "keywords": ["specific terms, technologies, people, or tools they mentioned"],
  "exclusions": ["things they explicitly do NOT want"],
  "preferred_sources": ["any specific sources they mentioned, or empty list"],
  "technical_depth": "low | medium | high",
  "summary": "one sentence describing what they want"
}}

Rules:
- topics should be broad (e.g. "artificial intelligence", "open source software")
- keywords should be specific (e.g. "LangChain", "Rust", "Sam Altman")
- if technical terms like "arxiv" or "papers" appear, set technical_depth to "high"
- if the user says "nothing about X" or "no X" or "avoid X", add X to exclusions
- if no exclusions mentioned, return empty list
- return ONLY valid JSON, no other text"""


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            return json.loads(match.group())
        raise ValueError(f"Could not parse JSON from LLM response:\n{text}")


def run_preference_agent(user_input: str) -> UserPreferences:
    """
    Parse natural language input into structured UserPreferences.
    Falls back to a simple rule-based extraction if LLM fails.
    """
    prompt = EXTRACTION_PROMPT.format(user_input=user_input)

    try:
        raw = call_llm(prompt, system=SYSTEM_PROMPT)
        data = _extract_json(raw)
        prefs = UserPreferences(**data)
    except Exception as e:
        print(f"[PreferenceAgent] LLM extraction failed ({e}), using fallback parser.")
        prefs = _fallback_parser(user_input)

    return prefs


def _fallback_parser(user_input: str) -> UserPreferences:
    """Simple rule-based fallback when LLM is unavailable."""
    text = user_input.lower()

    exclusion_patterns = [r"no (\w+)", r"nothing about (\w+)", r"avoid (\w+)", r"except (\w+)"]
    exclusions = []
    for pattern in exclusion_patterns:
        exclusions.extend(re.findall(pattern, text))

    topic_map = {
        "ai": "artificial intelligence",
        "artificial intelligence": "artificial intelligence",
        "ml": "machine learning",
        "machine learning": "machine learning",
        "open source": "open source software",
        "startup": "startups",
        "tech": "technology",
        "research": "research",
        "security": "cybersecurity",
        "crypto": "cryptocurrency",
        "web": "web development",
        "python": "python",
        "rust": "rust programming",
    }
    def _topic_excluded(kw: str, full: str) -> bool:
        return any(ex in kw or kw in ex or ex in full.lower() for ex in exclusions)

    topics = [
        full for kw, full in topic_map.items()
        if kw in text and not _topic_excluded(kw, full)
    ]
    if not topics:
        topics = ["technology"]

    keywords = [w for w in text.split() if len(w) > 4 and w not in exclusions][:10]

    depth = "high" if any(x in text for x in ["paper", "arxiv", "research", "technical"]) else "medium"

    return UserPreferences(
        topics=topics,
        keywords=keywords,
        exclusions=exclusions,
        preferred_sources=[],
        technical_depth=depth,
        summary=f"Newsletter about {', '.join(topics[:3])}",
    )
