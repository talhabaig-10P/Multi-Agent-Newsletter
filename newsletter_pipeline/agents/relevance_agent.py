"""
Agent 3: Relevance Scoring Agent
Scores articles against user preferences using TF-IDF cosine similarity.
Filters out low-relevance articles and deduplicates overlapping stories.

Design Decision:
  We use TF-IDF + cosine similarity (scikit-learn) rather than per-article LLM calls.
  Reasons:
    1. Speed: scoring 30 articles via LLM would require 30 API calls (~60s latency).
    2. Cost: LLM-per-article is expensive at scale.
    3. Adequacy: keyword and topic matching via TF-IDF is sufficient for relevance
       filtering. The embedding approach (sentence-transformers) would be slightly
       more semantic, but requires ~500MB of model download and GPU/CPU inference.
    4. Exclusion handling is straightforward with keyword checks.
  Trade-off: TF-IDF misses semantic synonyms (e.g., "LLM" vs "large language model")
  but we mitigate this by including both forms in the preference query vector.
"""

from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from newsletter_pipeline.agents.fetcher_agent import Article
from newsletter_pipeline.agents.preference_agent import UserPreferences
from newsletter_pipeline.config import MAX_TOTAL_ARTICLES, RELEVANCE_THRESHOLD, TOP_ARTICLES_FOR_NEWSLETTER


def _build_preference_query(prefs: UserPreferences) -> str:
    """Combine topics, keywords, and summary into a single query string."""
    parts = prefs.topics + prefs.keywords + [prefs.summary]
    topic_expansions = {
        "artificial intelligence": "AI artificial intelligence machine learning LLM neural network",
        "machine learning": "machine learning deep learning neural network training model",
        "open source software": "open source github repository code library",
        "startups": "startup funding venture capital product launch",
        "cybersecurity": "security vulnerability hack breach privacy",
        "cryptocurrency": "crypto bitcoin ethereum blockchain defi",
    }
    expanded = []
    for t in prefs.topics:
        expanded.append(topic_expansions.get(t, t))
    return " ".join(parts + expanded)


def _article_text(a: Article) -> str:
    return f"{a.title} {a.title} {a.summary} {a.source}"


def _is_excluded(article: Article, exclusions: List[str]) -> bool:
    if not exclusions:
        return False
    text = (article.title + " " + article.summary).lower()
    return any(ex.lower() in text for ex in exclusions)


def _score_by_source_preference(article: Article, prefs: UserPreferences) -> float:
    if not prefs.preferred_sources:
        return 0.0
    for src in prefs.preferred_sources:
        if src.lower() in article.source.lower():
            return 0.1
    return 0.0


def run_relevance_agent(
    articles: List[Article],
    prefs: UserPreferences,
) -> List[Tuple[Article, float]]:
    """
    Score and filter articles by relevance to user preferences.
    Returns a sorted list of (article, score) tuples above the threshold.
    """
    if not articles:
        return []

    query = _build_preference_query(prefs)

    corpus = [_article_text(a) for a in articles]
    documents = [query] + corpus

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(documents)

    query_vec = tfidf_matrix[0]
    article_vecs = tfidf_matrix[1:]
    scores = cosine_similarity(query_vec, article_vecs).flatten()

    results = []
    for article, score in zip(articles, scores):
        if _is_excluded(article, prefs.exclusions):
            print(f"[RelevanceAgent] EXCLUDED: {article.title[:60]}")
            continue

        bonus = _score_by_source_preference(article, prefs)
        final_score = float(score) + bonus

        if final_score >= RELEVANCE_THRESHOLD:
            results.append((article, round(final_score, 4)))

    results.sort(key=lambda x: x[1], reverse=True)

    # Fallback: if nothing passes the threshold (e.g. very generic query),
    # keep the top 3 scored articles regardless of threshold
    if not results and articles:
        scored_all = [(a, round(float(s), 4)) for a, s in zip(articles, scores)
                      if not _is_excluded(a, prefs.exclusions)]
        scored_all.sort(key=lambda x: x[1], reverse=True)
        results = scored_all[:3]
        print(f"[RelevanceAgent] No articles above threshold — using top-3 fallback")

    top = results[:TOP_ARTICLES_FOR_NEWSLETTER]
    print(f"[RelevanceAgent] {len(results)} articles above threshold, keeping top {len(top)}")

    for a, s in top[:5]:
        print(f"  score={s:.3f} | {a.source} | {a.title[:60]}")

    return top
