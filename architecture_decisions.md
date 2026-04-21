# Architecture Decision Write-up

## Multi-Agent Newsletter Pipeline

---

## 1. Relevance Scoring Approach

### Decision: TF-IDF Cosine Similarity (not LLM-per-article or embeddings)

Three approaches were considered for scoring article relevance against user preferences:

### Option A: LLM-per-article (rejected)
Prompt the LLM with each article and ask "is this relevant to X? Score 0–10."

**Pros:** Highly semantic, handles synonyms and paraphrase, nuanced  
**Cons:**
- **Latency**: 30 articles × ~3s per call = ~90s total. Unacceptable for interactive use.
- **Cost**: With cloud APIs, 30 LLM calls per run adds up quickly.
- **Overkill**: Whether an article about "GPT-4" is relevant to "AI" does not require full LLM reasoning.

### Option B: Sentence-Transformer Embeddings (evaluated, not used)
Encode preferences and article text as dense vectors, rank by cosine similarity.

**Pros:** Semantic matching, handles synonyms ("LLM" ≈ "large language model"), better than bag-of-words  
**Cons:**
- **Installation weight**: `sentence-transformers` requires ~500MB model download (e.g., `all-MiniLM-L6-v2`), which is heavy for a first run.
- **Inference time**: CPU inference is slow without a GPU; 30 articles takes 5–15s on average hardware.
- **Environment friction**: Model download + embedding computation makes the pipeline harder to run in constrained environments.
- **Marginal improvement**: For topic-keyword matching, bag-of-words catches most relevant articles. Semantic gap (e.g., "LLM" vs "large language model") is mitigated by expanding topics in the query vector (see `relevance_agent.py`).

### Option C: TF-IDF + Cosine Similarity (chosen)
Build a TF-IDF matrix over the preference query + all article texts, then compute cosine similarity.

**Pros:**
- **Fast**: All 30 articles scored in <0.5s (batch matrix operation).
- **Zero model download**: Pure scikit-learn, no large model weights.
- **Controllable**: Supports bigrams (1–2 ngrams), sublinear TF weighting, and English stop-word removal.
- **Transparent**: Scores are interpretable and threshold is easy to tune.
- **Sufficient**: With topic expansion (mapping "artificial intelligence" → full synonym set), it handles the main semantic gap.

**Cons:**
- Misses deep semantic synonyms not in the topic expansion map.
- Vocabulary-dependent: new jargon not in the preference query won't score well.

**Mitigation:** The preference query is augmented with synonym expansions at scoring time (e.g., "artificial intelligence" → "AI artificial intelligence machine learning LLM neural network"). This bridges the most common vocabulary gaps without a full embedding model.

---

## 2. LLM Provider Design

### Decision: Abstracted behind a single `call_llm()` function with env-var switching

All three agents that use the LLM (Preference, Summarizer, Editor) call `call_llm(prompt, system)`. The provider is resolved at runtime from `LLM_PROVIDER` env var. This means:
- **Default is Ollama** (free, local, private, no API key required).
- **Anthropic or OpenAI** can be enabled by setting one env var, no code changes needed.
- The same prompts work across all providers (they are format-agnostic).

Ollama's local inference is slower per-article than cloud APIs but respects privacy, has no cost, and is ideal for development. For production or latency-sensitive use, switching to Anthropic Claude Haiku or OpenAI GPT-4o-mini takes one env var change.

---

## 3. Parallelism: Fetching vs. Summarizing

### Fetching: Parallel (ThreadPoolExecutor)
RSS fetching is I/O-bound (network requests). All 5 feeds are fetched concurrently using `ThreadPoolExecutor`, reducing fetch time from ~15s sequential to ~5s.

### Summarizing: Sequential
Despite being independently parallelizable, article summarization is kept sequential for two reasons:
1. **Local Ollama**: A single Ollama process handles one request at a time; concurrent requests queue anyway.
2. **Rate limits**: Cloud providers (Anthropic, OpenAI) enforce RPM limits; sequential processing with retry is safer than concurrent bursting.

For cloud providers at scale, `batchProcess` with `concurrency=2` and exponential backoff would be the right approach.

---

## 4. Deduplication Strategy

Deduplication happens at two points:
1. **Title-level dedup** in the Fetcher Agent: Articles with the same first 60 characters of title (case-insensitive) are collapsed. This catches the same story appearing on both Hacker News and Google News.
2. **Relevance filtering** in the Relevance Agent: Low-scoring articles are dropped before summarization, which further reduces overlap since redundant stories score similarly and only the highest-scoring survives the `TOP_N` cutoff.

---

## 5. Exclusion Handling

Exclusions are enforced in the Relevance Agent by substring matching (e.g., "crypto" in article title+summary). This is intentionally strict — a partial match drops the article. This matches user expectations: if someone says "nothing about crypto," they mean it broadly.

---

## 6. Scope Constraints Adherence

| Constraint | Implementation |
|------------|---------------|
| Fixed RSS feeds | Defined in `config.py`, no dynamic discovery |
| Max 5 feeds | `RSS_FEEDS[:MAX_FEEDS]` in fetcher |
| Max 30 articles | `MAX_ARTICLES_PER_FEED=10 × 5 feeds = 50 raw, top 10 after scoring` |
| No email delivery | Output is a `.md` file written to `outputs/` |
| Stateless preferences | Parsed fresh each run; no persistence |
| No external web search | Only feedparser; no Tavily or web scraping |
