"""
Agent 2: Fetcher Agent
Pulls articles from a fixed set of RSS feeds in parallel and normalises them.
"""

import concurrent.futures
import hashlib
from datetime import datetime
from typing import List, Optional

import feedparser
from dateutil import parser as dateparser
from pydantic import BaseModel, Field

from newsletter_pipeline.config import MAX_ARTICLES_PER_FEED, MAX_FEEDS, RSS_FEEDS


class Article(BaseModel):
    id: str = Field(description="Unique hash-based identifier")
    title: str
    url: str
    summary: str
    source: str
    source_category: str
    published: Optional[str] = None
    published_dt: Optional[datetime] = None

    class Config:
        arbitrary_types_allowed = True


def _parse_date(entry) -> Optional[datetime]:
    for attr in ("published", "updated", "created"):
        raw = getattr(entry, attr, None)
        if raw:
            try:
                return dateparser.parse(raw)
            except Exception:
                pass
    return None


def _clean_html(text: str) -> str:
    import re
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _fetch_feed(feed_config: dict) -> List[Article]:
    name = feed_config["name"]
    url = feed_config["url"]
    category = feed_config["category"]
    articles = []

    try:
        feed = feedparser.parse(url)
        entries = feed.entries[:MAX_ARTICLES_PER_FEED]

        for entry in entries:
            title = getattr(entry, "title", "").strip()
            link = getattr(entry, "link", "").strip()
            if not title or not link:
                continue

            raw_summary = (
                getattr(entry, "summary", "")
                or getattr(entry, "description", "")
                or getattr(entry, "content", [{}])[0].get("value", "") if getattr(entry, "content", None) else ""
            )
            summary = _clean_html(raw_summary)[:800]
            if not summary:
                summary = title

            pub_dt = _parse_date(entry)
            pub_str = pub_dt.strftime("%Y-%m-%d") if pub_dt else None

            uid = hashlib.md5(link.encode()).hexdigest()[:12]

            articles.append(Article(
                id=uid,
                title=title,
                url=link,
                summary=summary,
                source=name,
                source_category=category,
                published=pub_str,
                published_dt=pub_dt,
            ))

    except Exception as e:
        print(f"[FetcherAgent] Failed to fetch {name}: {e}")

    return articles


def _deduplicate(articles: List[Article]) -> List[Article]:
    seen_titles = {}
    result = []
    for a in articles:
        key = a.title.lower()[:60]
        if key not in seen_titles:
            seen_titles[key] = True
            result.append(a)
    return result


def run_fetcher_agent(feeds: Optional[List[dict]] = None) -> List[Article]:
    """
    Fetch articles from RSS feeds in parallel.
    Returns a deduplicated, normalised list of Article objects.
    """
    feeds = feeds or RSS_FEEDS[:MAX_FEEDS]

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(feeds)) as executor:
        futures = {executor.submit(_fetch_feed, f): f["name"] for f in feeds}
        all_articles = []
        for future in concurrent.futures.as_completed(futures):
            name = futures[future]
            try:
                articles = future.result()
                print(f"[FetcherAgent] {name}: fetched {len(articles)} articles")
                all_articles.extend(articles)
            except Exception as e:
                print(f"[FetcherAgent] {name} raised an exception: {e}")

    deduped = _deduplicate(all_articles)
    print(f"[FetcherAgent] Total after deduplication: {len(deduped)} articles")
    return deduped
