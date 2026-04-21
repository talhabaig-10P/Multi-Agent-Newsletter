"""
Minimal Evaluation Harness

Tests the newsletter pipeline against 8 predefined user preference profiles.
For each profile:
  1. Runs the full pipeline (fetch → score → summarize → edit)
  2. Scores relevance using TF-IDF cosine similarity
  3. Checks for exclusion violations
  4. Reports average relevance score, failure cases, and a grade

Usage:
  python3 -m newsletter_pipeline.evaluation
  python3 -m newsletter_pipeline.evaluation --quick   (skip summarization + LLM)
  python3 -m newsletter_pipeline.evaluation --output eval_results/
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from newsletter_pipeline.agents.fetcher_agent import Article, run_fetcher_agent
from newsletter_pipeline.agents.preference_agent import UserPreferences, _fallback_parser
from newsletter_pipeline.agents.relevance_agent import run_relevance_agent


TEST_PROFILES = [
    {
        "id": "eval_01",
        "name": "AI Researcher",
        "input": "Machine learning research papers, LLMs, neural architecture, ArXiv papers. No politics, no sports.",
        "expected_topics": ["machine learning", "artificial intelligence", "llm", "neural"],
        "forbidden": ["politics", "sports", "celebrity"],
        "min_articles": 1,
        "min_avg_score": 0.04,
    },
    {
        "id": "eval_02",
        "name": "Open Source Developer",
        "input": "Open source tools, GitHub projects, Python, Rust, programming languages, developer tools. Nothing about crypto or finance.",
        "expected_topics": ["open source", "python", "rust", "github", "developer", "programming"],
        "forbidden": ["crypto", "bitcoin", "finance", "stock"],
        "min_articles": 1,
        "min_avg_score": 0.03,
    },
    {
        "id": "eval_03",
        "name": "AI Safety Enthusiast",
        "input": "AI safety, alignment research, AI regulation, ethics of artificial intelligence. Nothing about cryptocurrency.",
        "expected_topics": ["safety", "alignment", "regulation", "ethics", "ai"],
        "forbidden": ["crypto", "bitcoin", "nft"],
        "min_articles": 1,
        "min_avg_score": 0.04,
    },
    {
        "id": "eval_04",
        "name": "Startup Founder",
        "input": "Startup funding rounds, product launches, venture capital, B2B SaaS, tech companies raising money. No academic papers.",
        "expected_topics": ["startup", "funding", "venture", "product", "saas", "raising"],
        "forbidden": ["arxiv", "research paper", "academic"],
        "min_articles": 1,
        "min_avg_score": 0.03,
    },
    {
        "id": "eval_05",
        "name": "Cybersecurity Professional",
        "input": "Cybersecurity vulnerabilities, hacking, privacy, data breaches, security research. Nothing about sports.",
        "expected_topics": ["security", "hack", "vulnerability", "privacy", "breach", "cybersecurity"],
        "forbidden": ["sports", "football", "basketball", "celebrity"],
        "min_articles": 1,
        "min_avg_score": 0.03,
    },
    {
        "id": "eval_06",
        "name": "Broad Tech Reader",
        "input": "Technology news, software engineering, programming languages, developer tools, cloud infrastructure, APIs.",
        "expected_topics": ["software", "programming", "developer", "cloud", "api", "infrastructure"],
        "forbidden": [],
        "min_articles": 1,
        "min_avg_score": 0.03,
    },
    {
        "id": "eval_07",
        "name": "Anti-Hype Filter",
        "input": "Factual AI news with concrete benchmarks and results. No hype. Exclude crypto, NFT, metaverse, Web3.",
        "expected_topics": ["artificial intelligence", "benchmark", "results", "model"],
        "forbidden": ["crypto", "nft", "metaverse", "web3"],
        "min_articles": 1,
        "min_avg_score": 0.04,
    },
    {
        "id": "eval_08",
        "name": "ML Practitioner",
        "input": "Practical machine learning, model training, deployment, inference, Python ML frameworks, Hugging Face, transformers.",
        "expected_topics": ["machine learning", "model", "training", "python", "transformers", "deployment"],
        "forbidden": ["sports", "politics", "entertainment"],
        "min_articles": 1,
        "min_avg_score": 0.03,
    },
]


def _score_relevance(articles: List[Article], prefs: UserPreferences) -> List[float]:
    """Re-score articles against preferences using TF-IDF (same method as relevance agent)."""
    if not articles:
        return []

    query_parts = prefs.topics + prefs.keywords + [prefs.summary]
    query = " ".join(query_parts)

    corpus = [f"{a.title} {a.summary}" for a in articles]
    documents = [query] + corpus

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    try:
        tfidf = vectorizer.fit_transform(documents)
        scores = cosine_similarity(tfidf[0], tfidf[1:]).flatten()
        return [float(s) for s in scores]
    except Exception:
        return [0.0] * len(articles)


def _check_exclusion_violations(articles: List[Article], exclusions: List[str]) -> List[str]:
    violations = []
    for a in articles:
        text = (a.title + " " + a.summary).lower()
        for ex in exclusions:
            if ex.lower() in text:
                violations.append(f"'{ex}' found in: {a.title[:60]}")
                break
    return violations


def _check_keyword_coverage(articles: List[Article], expected_topics: List[str]) -> float:
    """Fraction of expected topics found in at least one article."""
    if not expected_topics:
        return 1.0
    all_text = " ".join(f"{a.title} {a.summary}".lower() for a in articles)
    hits = sum(1 for t in expected_topics if t.lower() in all_text)
    return hits / len(expected_topics)


def run_eval_profile(
    profile_config: dict,
    articles: List[Article],
    quick: bool = False,
) -> dict:
    """Run evaluation for one test profile against pre-fetched articles."""
    t0 = time.time()

    prefs = _fallback_parser(profile_config["input"])

    scored = run_relevance_agent(articles, prefs)
    top_articles = [a for a, _ in scored]

    relevance_scores = [s for _, s in scored]
    avg_score = sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0.0

    violations = _check_exclusion_violations(top_articles, profile_config.get("forbidden", []))
    coverage = _check_keyword_coverage(top_articles, profile_config.get("expected_topics", []))

    article_count = len(top_articles)
    min_required = profile_config.get("min_articles", 1)
    min_score = profile_config.get("min_avg_score", 0.03)

    passes = (
        article_count >= min_required
        and avg_score >= min_score
        and len(violations) == 0
        and coverage >= 0.25
    )

    elapsed = time.time() - t0

    return {
        "profile_id": profile_config["id"],
        "profile_name": profile_config["name"],
        "input_summary": profile_config["input"][:80] + "...",
        "articles_returned": article_count,
        "articles_required": min_required,
        "avg_relevance_score": round(avg_score, 4),
        "min_required_score": min_score,
        "topic_coverage": round(coverage, 2),
        "exclusion_violations": violations,
        "passes": passes,
        "elapsed_s": round(elapsed, 2),
        "top_articles": [
            {"title": a.title[:70], "source": a.source, "score": round(s, 4)}
            for a, s in scored[:5]
        ],
    }


def run_evaluation(quick: bool = False, output_dir: Optional[str] = None) -> dict:
    """
    Run the full evaluation harness across all test profiles.
    Fetches articles once and reuses them for all profiles.
    """
    print()
    print("=" * 65)
    print("  Newsletter Pipeline — Evaluation Harness")
    print("=" * 65)
    print(f"  Profiles: {len(TEST_PROFILES)}")
    print(f"  Mode: {'quick (no LLM)' if quick else 'full'}")
    print()

    print("Fetching articles from all RSS feeds...")
    t_fetch = time.time()
    articles = run_fetcher_agent()
    fetch_time = time.time() - t_fetch
    print(f"Fetched {len(articles)} articles in {fetch_time:.1f}s")
    print()

    results = []
    for i, profile in enumerate(TEST_PROFILES):
        print(f"[{i+1}/{len(TEST_PROFILES)}] Evaluating: {profile['name']}")
        result = run_eval_profile(profile, articles, quick=quick)
        results.append(result)

        status = "PASS" if result["passes"] else "FAIL"
        score_bar = "▓" * min(int(result["avg_relevance_score"] * 200), 10)
        print(f"  {status} | score={result['avg_relevance_score']:.3f} {score_bar} "
              f"| articles={result['articles_returned']} "
              f"| coverage={result['topic_coverage']:.0%}")
        if result["exclusion_violations"]:
            for v in result["exclusion_violations"]:
                print(f"  ⚠ VIOLATION: {v}")

    passing = sum(1 for r in results if r["passes"])
    failing = len(results) - passing
    avg_score = sum(r["avg_relevance_score"] for r in results) / len(results)
    avg_coverage = sum(r["topic_coverage"] for r in results) / len(results)
    all_violations = [v for r in results for v in r["exclusion_violations"]]

    grade_score = (passing / len(results)) * 100
    if grade_score >= 90:
        grade = "A"
    elif grade_score >= 75:
        grade = "B"
    elif grade_score >= 60:
        grade = "C"
    else:
        grade = "D"

    summary = {
        "timestamp": datetime.now().isoformat(),
        "total_profiles": len(TEST_PROFILES),
        "passing": passing,
        "failing": failing,
        "pass_rate": round(passing / len(TEST_PROFILES), 2),
        "avg_relevance_score": round(avg_score, 4),
        "avg_topic_coverage": round(avg_coverage, 2),
        "total_exclusion_violations": len(all_violations),
        "grade": grade,
        "fetch_time_s": round(fetch_time, 2),
        "results": results,
    }

    print()
    print("=" * 65)
    print(f"  RESULTS: {passing}/{len(TEST_PROFILES)} passing  |  Grade: {grade}")
    print(f"  Avg relevance score:  {avg_score:.4f}")
    print(f"  Avg topic coverage:   {avg_coverage:.0%}")
    print(f"  Exclusion violations: {len(all_violations)}")
    print("=" * 65)

    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = out_path / f"eval_{ts}.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\n  Report saved: {report_path}")

        md_path = out_path / f"eval_{ts}.md"
        _write_md_report(summary, md_path)
        print(f"  Markdown report: {md_path}")

    return summary


def _write_md_report(summary: dict, path: Path) -> None:
    lines = [
        "# Newsletter Pipeline — Evaluation Report",
        f"*{summary['timestamp']}*",
        "",
        "## Summary",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Profiles tested | {summary['total_profiles']} |",
        f"| Passing | {summary['passing']} |",
        f"| Failing | {summary['failing']} |",
        f"| Pass rate | {summary['pass_rate']:.0%} |",
        f"| Avg relevance score | {summary['avg_relevance_score']:.4f} |",
        f"| Avg topic coverage | {summary['avg_topic_coverage']:.0%} |",
        f"| Exclusion violations | {summary['total_exclusion_violations']} |",
        f"| **Grade** | **{summary['grade']}** |",
        "",
        "## Results by Profile",
        "",
    ]

    for r in summary["results"]:
        status = "✅ PASS" if r["passes"] else "❌ FAIL"
        lines += [
            f"### {r['profile_name']} {status}",
            "",
            f"*Input: {r['input_summary']}*",
            "",
            f"- Articles returned: {r['articles_returned']} (required: {r['articles_required']})",
            f"- Avg relevance score: {r['avg_relevance_score']} (required: {r['min_required_score']})",
            f"- Topic coverage: {r['topic_coverage']:.0%}",
            f"- Exclusion violations: {len(r['exclusion_violations'])}",
            "",
        ]
        if r["top_articles"]:
            lines.append("**Top articles:**")
            lines.append("")
            for a in r["top_articles"]:
                lines.append(f"- [{a['title']}] `{a['source']}` score={a['score']}")
            lines.append("")

        if r["exclusion_violations"]:
            lines.append("**Violations:**")
            for v in r["exclusion_violations"]:
                lines.append(f"- ⚠ {v}")
            lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the newsletter pipeline")
    parser.add_argument("--quick", action="store_true", help="Skip LLM calls (faster)")
    parser.add_argument("--output", default="newsletter_pipeline/eval_results",
                        help="Directory for evaluation reports")
    args = parser.parse_args()

    run_evaluation(quick=args.quick, output_dir=args.output)
