# Multi-Agent Newsletter Pipeline

A multi-agent AI pipeline that generates personalized newsletters from live RSS feeds, with persistent preferences, a feedback learning loop, daily scheduling, and an evaluation harness.

## Architecture

```
User Input (natural language)
    ↓
[Agent 1] Preference Agent   — Parses topics, keywords, exclusions via LLM + Pydantic
    ↓
[Agent 2] Fetcher Agent      — Pulls articles from 5 RSS feeds in parallel
    ↓
[Agent 3] Relevance Agent    — TF-IDF cosine similarity scoring + exclusion filtering
    ↓
[Agent 4] Summarizer Agent   — 2-3 sentence LLM summaries per article
    ↓
[Agent 5] Editor Agent       — Groups by topic, intro blurb, Markdown output
    ↓
newsletter_pipeline/outputs/<profile_id>/newsletter_YYYYMMDD_HHMMSS.md

                        Feedback Loop
               User rates newsletter 1–5
                    ↓
            Weights updated in profile store
                    ↓
         Next run uses reweighted topics/keywords
```

## Quick Start

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) running locally (default LLM)

### 1. Install Ollama and pull the model

```bash
ollama pull llama3.2
ollama serve   # keep running in a separate terminal
```

### 2. Install Python dependencies

```bash
pip install feedparser pydantic requests python-dateutil rich httpx \
            scikit-learn numpy anthropic openai apscheduler
```

### 3. First run — one-shot (no profile)

```bash
python3 -m newsletter_pipeline.main "I want AI news and open source tools, nothing about crypto"
```

### 4. Create a persistent profile (recommended)

```bash
python3 -m newsletter_pipeline.main --new-profile
```
You'll be prompted for your preferences and an optional daily schedule time.

### 5. Generate using your saved profile

```bash
python3 -m newsletter_pipeline.main --profile <profile-id>
```
After generation, you're prompted to rate the newsletter (1–5). Your feedback adjusts topic weights for next time.

---

## Web UI (Streamlit)

A 7-page web interface is included at `newsletter_pipeline/app.py`:

```bash
streamlit run newsletter_pipeline/app.py --server.port 5000
```

Then open `http://localhost:5000`. Pages:

- **Dashboard** — stats overview, recent newsletters, quick generate
- **Profiles** — create/view/delete profiles, see learned topic weights
- **Generate** — run the pipeline with live progress, read result inline, download
- **View Newsletters** — browse and read all past newsletters
- **Feedback** — rate newsletters 1-5 stars, see weight updates visualized
- **Evaluation** — run the test harness, view per-profile results, download report
- **Scheduler** — configure daily schedules per profile

Streamlit config lives in `.streamlit/config.toml`.

## Feature Overview

### 1. Persistent User Profiles

Profiles are saved in `newsletter_pipeline/data/profiles.json` and survive restarts.

**Schema:**
```json
{
  "id": "abc12345",
  "name": "Alice",
  "preferences": {
    "topics": ["artificial intelligence", "open source software"],
    "keywords": ["LLM", "Python", "GitHub"],
    "exclusions": ["crypto"],
    "tone": "casual",
    "technical_depth": "medium",
    "preferred_sources": [],
    "summary": "AI and open source news"
  },
  "topic_weights": {"artificial intelligence": 1.3, "open source software": 0.9},
  "keyword_weights": {"llm": 1.15, "python": 1.45},
  "feedback_history": [...],
  "newsletter_count": 7,
  "schedule": {"enabled": true, "time": "08:00", "timezone": "UTC"}
}
```

**Profile commands:**
```bash
python3 -m newsletter_pipeline.main --new-profile          # Create profile
python3 -m newsletter_pipeline.main --list-profiles        # List all profiles
python3 -m newsletter_pipeline.main --show-profile <id>   # Show profile details
python3 -m newsletter_pipeline.main --profile <id>        # Generate newsletter
```

---

### 2. Feedback Loop

After each newsletter, you're prompted to rate it 1–5 with optional comments.

| Rating | Effect on topic weights |
|--------|------------------------|
| 5 | +0.15 (reinforced) |
| 4 | +0.075 |
| 3 | No change |
| 2 | -0.075 |
| 1 | -0.15 |

Comment hints like "more Python" or "less startup" are also parsed to adjust individual keyword weights. Weights are clamped to [0.1, 3.0].

Higher-weighted topics appear more times in the TF-IDF query vector, boosting relevance scores for matching articles in future runs.

```bash
# Run without feedback prompt:
python3 -m newsletter_pipeline.main --profile <id> --no-feedback
```

---

### 3. Daily Scheduler

Run the scheduler as a persistent background process:

```bash
python3 -m newsletter_pipeline.scheduler
```

Or use the **Newsletter Scheduler** workflow in the console panel.

- Reads all profiles where `schedule.enabled = true`
- Fires at the configured `schedule.time` (HH:MM) in the profile's timezone
- Saves each newsletter to `newsletter_pipeline/outputs/<profile_id>/`
- Configurable default time: `NEWSLETTER_DAILY_TIME=08:00` env var

---

### 4. Evaluation Harness

Tests the pipeline against 8 predefined user profiles, fetching live articles and scoring relevance.

```bash
# Full evaluation (uses LLM for summaries):
python3 -m newsletter_pipeline.evaluation

# Quick mode (no LLM, faster):
python3 -m newsletter_pipeline.evaluation --quick

# Custom output directory:
python3 -m newsletter_pipeline.evaluation --quick --output my_eval/
```

**Test profiles include:** AI Researcher, Open Source Developer, AI Safety Enthusiast, Startup Founder, Cybersecurity Professional, Broad Tech Reader, Anti-Hype Filter, ML Practitioner.

**Scoring per profile:**
- Articles returned ≥ minimum required
- Average relevance score ≥ minimum threshold
- Topic coverage ≥ 25%
- Zero exclusion violations

Reports are saved as JSON and Markdown in `newsletter_pipeline/eval_results/`.

---

## LLM Provider Options

| Provider | Command | Requirements |
|----------|---------|-------------|
| Ollama (default) | `LLM_PROVIDER=ollama python3 -m newsletter_pipeline.main "..."` | Ollama running locally |
| Anthropic | `LLM_PROVIDER=anthropic python3 -m newsletter_pipeline.main "..."` | `ANTHROPIC_API_KEY` |
| OpenAI | `LLM_PROVIDER=openai python3 -m newsletter_pipeline.main "..."` | `OPENAI_API_KEY` |

```bash
# Environment variables
export LLM_PROVIDER=ollama             # default
export OLLAMA_BASE_URL=http://localhost:11434
export OLLAMA_MODEL=llama3.2

# For Anthropic:
export ANTHROPIC_API_KEY=sk-ant-...
export ANTHROPIC_MODEL=claude-haiku-4-5

# For OpenAI:
export OPENAI_API_KEY=sk-...
export OPENAI_MODEL=gpt-4o-mini
```

---

## RSS Feeds

| Source | Category |
|--------|----------|
| Hacker News Top | tech |
| The Guardian - Technology | tech |
| Google News - AI | ai |
| ArXiv CS.AI | research |
| TechCrunch | startup |

---

## Project Structure

```
newsletter_pipeline/
├── config.py              # RSS feeds, model settings, thresholds
├── llm_client.py          # Unified LLM client (Ollama/Anthropic/OpenAI)
├── store.py               # Persistent profile store (JSON file-based)
├── feedback.py            # Feedback loop + weight adjustment
├── scheduler.py           # APScheduler daily cron jobs
├── evaluation.py          # Evaluation harness (8 test profiles)
├── main.py                # CLI orchestrator
├── agents/
│   ├── preference_agent.py   # Agent 1: NLP → structured preferences
│   ├── fetcher_agent.py      # Agent 2: RSS → normalised articles
│   ├── relevance_agent.py    # Agent 3: TF-IDF scoring + filtering
│   ├── summarizer_agent.py   # Agent 4: LLM article summaries
│   └── editor_agent.py       # Agent 5: Markdown assembly
├── data/
│   └── profiles.json         # Persistent user profiles (auto-created)
├── outputs/               # Generated newsletters
│   └── <profile_id>/      # Per-profile subdirectories
└── eval_results/          # Evaluation reports (JSON + Markdown)
```

---

## Configuration

Edit `newsletter_pipeline/config.py` to tune:
- `MAX_ARTICLES_PER_FEED` (default: 10)
- `TOP_ARTICLES_FOR_NEWSLETTER` (default: 10)
- `RELEVANCE_THRESHOLD` (default: 0.02)
- RSS feed list (fixed set of 5)
