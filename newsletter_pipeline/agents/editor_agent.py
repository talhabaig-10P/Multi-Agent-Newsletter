"""
Agent 5: Editor Agent
Assembles the final newsletter from summarized articles.
Groups articles by topic section, writes an intro blurb, and outputs clean Markdown.
"""

from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional

from newsletter_pipeline.agents.preference_agent import UserPreferences
from newsletter_pipeline.agents.summarizer_agent import SummarizedArticle
from newsletter_pipeline.llm_client import call_llm


INTRO_SYSTEM = """You are a sharp, engaging newsletter editor. Write compelling, concise introductions.
Keep a professional but warm tone. Be specific about today's themes."""

INTRO_PROMPT = """Write a 2-3 sentence introduction for a personalized newsletter.

Reader's interests: {topics}
Top themes in today's issue: {themes}
Number of articles: {count}
Date: {date}

Write a warm, engaging opening paragraph that tells the reader what's in store today.
Do not use greetings like "Hello" or "Dear reader". Start with the content."""

CATEGORY_LABELS: Dict[str, str] = {
    "ai": "Artificial Intelligence",
    "tech": "Technology",
    "research": "Research & Papers",
    "startup": "Startups & Business",
    "world": "World News",
    "general": "General",
}

TOPIC_SECTION_MAP = {
    "artificial intelligence": "Artificial Intelligence",
    "machine learning": "Artificial Intelligence",
    "llm": "Artificial Intelligence",
    "open source": "Open Source & Dev Tools",
    "python": "Open Source & Dev Tools",
    "rust": "Open Source & Dev Tools",
    "startup": "Startups & Business",
    "venture": "Startups & Business",
    "funding": "Startups & Business",
    "research": "Research & Papers",
    "paper": "Research & Papers",
    "arxiv": "Research & Papers",
    "security": "Cybersecurity",
    "privacy": "Cybersecurity",
    "crypto": "Cryptocurrency",
    "bitcoin": "Cryptocurrency",
}


def _assign_section(article: SummarizedArticle, prefs: UserPreferences) -> str:
    text = (article.title + " " + article.summary + " " + article.source_category).lower()

    if article.source_category == "research":
        return "Research & Papers"
    if article.source_category == "ai":
        return "Artificial Intelligence"

    for keyword, section in TOPIC_SECTION_MAP.items():
        if keyword in text:
            return section

    if article.source_category in CATEGORY_LABELS:
        return CATEGORY_LABELS[article.source_category]

    return prefs.topics[0].title() if prefs.topics else "Technology"


def _generate_intro(prefs: UserPreferences, sections: Dict[str, List], count: int) -> str:
    themes = list(sections.keys())[:4]
    prompt = INTRO_PROMPT.format(
        topics=", ".join(prefs.topics[:3]),
        themes=", ".join(themes),
        count=count,
        date=datetime.now().strftime("%B %d, %Y"),
    )
    try:
        return call_llm(prompt, system=INTRO_SYSTEM)
    except Exception as e:
        print(f"[EditorAgent] Intro generation failed: {e}")
        return (
            f"Here are today's top {count} stories covering "
            f"{', '.join(prefs.topics[:3])} and more."
        )


def _format_article_md(article: SummarizedArticle, index: int) -> str:
    pub = f" · {article.published}" if article.published else ""
    relevance_bar = "▓" * min(int(article.score * 100), 5) + "░" * (5 - min(int(article.score * 100), 5))
    return (
        f"### {index}. [{article.title}]({article.url})\n\n"
        f"*{article.source}{pub}* · Relevance: {relevance_bar}\n\n"
        f"{article.summary}\n"
    )


def run_editor_agent(
    summarized: List[SummarizedArticle],
    prefs: UserPreferences,
    output_path: Optional[str] = None,
) -> str:
    """
    Assemble the final newsletter as a Markdown string.
    Optionally writes to a file at output_path.
    """
    sections: Dict[str, List[SummarizedArticle]] = defaultdict(list)
    for article in summarized:
        section = _assign_section(article, prefs)
        sections[section].append(article)

    print(f"[EditorAgent] Generating intro blurb...")
    intro = _generate_intro(prefs, sections, len(summarized))

    date_str = datetime.now().strftime("%B %d, %Y")

    lines = [
        f"# Your Personalized Newsletter",
        f"*{date_str}*",
        f"",
        f"---",
        f"",
        intro,
        f"",
        f"---",
        f"",
        f"## What's Inside",
        "",
    ]

    for section_name in sections:
        lines.append(f"- [{section_name}](#{section_name.lower().replace(' ', '-').replace('&', '')})")
    lines.append("")
    lines.append("---")
    lines.append("")

    global_index = 1
    for section_name, articles in sections.items():
        anchor = section_name.lower().replace(" ", "-").replace("&", "")
        lines.append(f"## {section_name}")
        lines.append("")
        for article in articles:
            lines.append(_format_article_md(article, global_index))
            global_index += 1
        lines.append("---")
        lines.append("")

    lines += [
        "## About This Newsletter",
        "",
        f"**Your preferences:** {prefs.summary}",
        f"**Topics:** {', '.join(prefs.topics)}",
        f"**Excluded:** {', '.join(prefs.exclusions) if prefs.exclusions else 'None'}",
        f"**Articles fetched:** {global_index - 1}",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "*Generated by the Multi-Agent Newsletter Pipeline*",
    ]

    newsletter = "\n".join(lines)

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(newsletter)
        print(f"[EditorAgent] Newsletter saved to {output_path}")

    return newsletter
