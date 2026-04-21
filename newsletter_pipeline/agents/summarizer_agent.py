"""
Agent 4: Summarizer Agent
Generates concise 2-3 sentence summaries for selected articles using the LLM.
Falls back to the existing article summary if LLM is unavailable.
"""

from typing import List, Tuple

from newsletter_pipeline.agents.fetcher_agent import Article
from newsletter_pipeline.agents.preference_agent import UserPreferences
from newsletter_pipeline.llm_client import call_llm


SYSTEM_PROMPT = """You are a precise, factual newsletter writer.
Write clear, accurate summaries without hallucination or embellishment.
Use only the information provided — never invent facts."""

SUMMARIZE_PROMPT = """Summarize this article in exactly 2-3 sentences for a newsletter reader interested in {topics}.

Article Title: {title}
Article Text: {text}

Write 2-3 factual sentences. Do not start with "This article" or "The article". 
Focus on the key finding, announcement, or insight. Be specific and direct."""


class SummarizedArticle:
    def __init__(self, article: Article, summary: str, score: float):
        self.article = article
        self.summary = summary
        self.score = score

    @property
    def title(self) -> str:
        return self.article.title

    @property
    def url(self) -> str:
        return self.article.url

    @property
    def source(self) -> str:
        return self.article.source

    @property
    def source_category(self) -> str:
        return self.article.source_category

    @property
    def published(self):
        return self.article.published


def _summarize_one(article: Article, topics: str) -> str:
    text = article.summary[:1200]
    if len(text) < 80:
        return text

    prompt = SUMMARIZE_PROMPT.format(
        topics=topics,
        title=article.title,
        text=text,
    )
    try:
        return call_llm(prompt, system=SYSTEM_PROMPT)
    except Exception as e:
        print(f"[SummarizerAgent] LLM failed for '{article.title[:40]}': {e}")
        sentences = text.split(". ")[:3]
        return ". ".join(sentences).strip()


def run_summarizer_agent(
    scored_articles: List[Tuple[Article, float]],
    prefs: UserPreferences,
) -> List[SummarizedArticle]:
    """
    Generate 2-3 sentence summaries for each article.
    Processes sequentially to avoid rate limits on local Ollama.
    """
    topics = ", ".join(prefs.topics[:3])
    results = []

    for i, (article, score) in enumerate(scored_articles):
        print(f"[SummarizerAgent] Summarizing {i+1}/{len(scored_articles)}: {article.title[:50]}...")
        summary = _summarize_one(article, topics)
        results.append(SummarizedArticle(article=article, summary=summary, score=score))

    return results
