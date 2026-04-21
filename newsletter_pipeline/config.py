"""
Configuration for the Newsletter Pipeline.
LLM provider is controlled by the LLM_PROVIDER environment variable:
  - "ollama"    (default) — local Ollama instance, no API key needed
  - "anthropic" — requires ANTHROPIC_API_KEY
  - "openai"    — requires OPENAI_API_KEY
"""

import os

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

MAX_ARTICLES_PER_FEED = 10
MAX_TOTAL_ARTICLES = 30
MAX_FEEDS = 5
TOP_ARTICLES_FOR_NEWSLETTER = 10
RELEVANCE_THRESHOLD = 0.02

RSS_FEEDS = [
    {
        "name": "Hacker News Top",
        "url": "https://news.ycombinator.com/rss",
        "category": "tech",
    },
    {
        "name": "The Guardian - Technology",
        "url": "https://www.theguardian.com/uk/technology/rss",
        "category": "tech",
    },
    {
        "name": "Google News - AI",
        "url": "https://news.google.com/rss/search?q=artificial+intelligence&hl=en-US&gl=US&ceid=US:en",
        "category": "ai",
    },
    {
        "name": "ArXiv CS.AI",
        "url": "https://arxiv.org/rss/cs.AI",
        "category": "research",
    },
    {
        "name": "TechCrunch",
        "url": "https://techcrunch.com/feed/",
        "category": "startup",
    },
]
