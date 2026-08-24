# Retrieval-augmented QA pipeline

A local retrieval-augmented-generation pipeline for company-policy Q&A. Runs entirely on local
Ollama models (no API costs) except the optional Cohere reranker.

## Structure

```
retrieval_augmented_qa_pipeline/
├── pyproject.toml            # Poetry project + package config
├── README.md
├── corpus/                   # source .txt policy documents
├── indexes/                  # built FAISS indexes (indexes/<name>/index.faiss + meta.json)
├── results/                  # evaluation output
├── prompts/
│   └── prompts.yaml          # all system prompts
├── data/                     # QA test sets (e.g. test_dataset.json)
└── src/
    └── rag_pipeline/         # the importable package
        ├── main.py           # CLI entrypoint
        ├── prompt_store.py   # prompt loader (reads ../../prompts/prompts.yaml)
        ├── pipeline.py       # composes all stages
        ├── indexing/         # chunking, embedder, retriever (FAISS + BM25 + Cohere rerank)
        ├── query/            # query_rewriter, query_decomposer, search_agent
        ├── generation/       # generator (grounded answering)
        └── evaluation/       # evaluator (retrieval + generation metrics)
```

**This layout:** `indexing/` owns turning docs into a searchable index; `query/` holds the
optional query-transformation stages (rewrite / decompose / agent); `generation/` produces
answers; `evaluation/` measures. `pipeline.py` sits at the package top because it composes all
of them. Data and outputs (`corpus/`, `indexes/`, `results/`, `data/`) live outside the code.

## Installation

Install Poetry by following the official installation guide:

https://python-poetry.org/docs/#installation

Install Ollama by following the official installation guide:

https://ollama.com/download

```bash
poetry install
poetry env activate

# Ollama must be running with the models pulled:
ollama pull nomic-embed-text
ollama pull llama3.2
ollama pull qwen2.5:7b

ollama serve
```

## Development (pre-commit hooks)

The project uses [pre-commit](https://pre-commit.com/) to auto-run linting, formatting, and
file-hygiene checks before each commit. `ruff` (lint + format) and `pre-commit` are installed as
dev dependencies by `poetry install`.

Enable the hooks once, after cloning:

```bash
poetry run pre-commit install
```

Now the hooks run automatically on every `git commit`, against staged files. To run them
manually across the whole project (useful right after setup, or in CI):

```bash
poetry run pre-commit run --all-files
```

## Running

The package uses a `src/` layout, so either install it (`poetry install` makes the `rag_pipeline`
command available) or run with `PYTHONPATH=src`.

**Via the installed console script:**
```bash
poetry run rag_pipeline build --folder corpus --index_dir indexes/baseline
poetry run rag_pipeline query --question "How many leave days do I get?" --index_dir indexes/baseline
```

**Or via module / PYTHONPATH (equivalent):**
```bash
PYTHONPATH=src poetry run python -m rag_pipeline.main build --folder corpus --index_dir indexes/baseline
```

### Common commands

```bash
# Build an index (choose chunking at build time)
poetry run rag_pipeline build --folder corpus --index_dir indexes/baseline --chunking_strategy fixed_size
poetry run rag_pipeline build --folder corpus --index_dir indexes/sentence --chunking_strategy sentence

# Query (search-time toggles: mode / rerank / rewrite / agent / decompose)
poetry run rag_pipeline query --question "..." --index_dir indexes/baseline --mode hybrid
poetry run rag_pipeline query --question "..." --index_dir indexes/baseline --rerank --cohere_api_key sk-...
poetry run rag_pipeline query --question "..." --index_dir indexes/baseline --rewrite_query
poetry run rag_pipeline query --question "..." --index_dir indexes/baseline --agent
poetry run rag_pipeline query --question "... and ..." --index_dir indexes/baseline --decompose

# Retrieval only (no generation) — useful for studying ranking
poetry run rag_pipeline retrieve --question "..." --index_dir indexes/baseline

# Answer Dataset
poetry run rag_pipeline answer --qa_pairs data/test_dataset.json --index_dir indexes/baseline --answers_out results/baseline/answers.json

# Evaluate Dataset
poetry run rag_pipeline evaluate --qa_pairs data/test_dataset.json --index_dir indexes/baseline --out_prefix results/baseline
```

## Editing prompts

All system prompts live in `prompts/prompts.yaml` — edit them there, no code changes needed.

## Improving the system

The techniques below were each explored to judge whether the improvement earned its overhead over the
baseline, measuring both answer quality (groundedness, correctness) and cost (latency, tokens).

### Chunking
Compared **fixed-size chunking (400 tokens with 50-token overlap)** against **sentence-based chunking**
to evaluate the impact of chunk boundaries on retrieval quality.

### Retrieval
Compared **dense vector retrieval** with **hybrid BM25 + vector retrieval** using Reciprocal Rank Fusion (RRF),
evaluating whether lexical matching improves retrieval of policy-specific terminology and identifiers.

### Reranking
The retriever can fetch an expanded candidate set using `rerank_candidate_k`, then **apply Cohere Rerank** to reorder
candidates based on query–document relevance. candidate_multiplier controls the initial candidate pool size, while
`top_k` determines the final number of results returned.

### Query Rewriting
Evaluated **query rewriting** against an **agentic cleanup approach**. The agent determines whether a query
requires cleanup and, when necessary, invokes the `clean_query` tool; otherwise, the original query is preserved.

### Query Decomposition
Tested **query decomposition** for multi-part questions, running retrieval independently for each extracted
sub-question before combining the resulting answers.

### Answer Evaluation
Compared a **custom LLM-as-a-judge implementation** with **Ragas** for evaluating **groundedness/faithfulness**
and **correctness** of generated answers.

### Retrieval Evaluation
Compared retrieval configurations using **Hit@K**, **Recall@K**, and **NDCG@3**, while also tracking latency and
answer quality to select the best overall quality/performance trade-off.

## Experiments

### Baseline Experiment
- Fixed Chunking

```bash
poetry run rag_pipeline answer --qa_pairs data/test_dataset.json --index_dir indexes/baseline --answers_out results/baseline/answers.json

poetry run rag_pipeline evaluate --answers results/baseline/answers.json --out_prefix results/baseline/results
```

### Improvement Experiment - #0
- Sentence Chunking

```bash
poetry run rag_pipeline answer --qa_pairs data/test_dataset.json --index_dir indexes/sentence --answers_out results/improvement_exp_no_0/answers.json

poetry run rag_pipeline evaluate --answers results/improvement_exp_no_0/answers.json --out_prefix results/improvement_exp_no_0/results
```

### Improvement Experiment - #1
- Fixed Chunking
- Hybrid Search
- Reranking

```bash
poetry run rag_pipeline answer --qa_pairs data/test_dataset.json --index_dir indexes/baseline --rerank --mode hybrid --answers_out results/improvement_exp_no_1/answers.json

poetry run rag_pipeline evaluate --answers results/improvement_exp_no_1/answers.json --out_prefix results/improvement_exp_no_1/results
```

### Improvement Experiment - #2
- Fixed Chunking
- Hybrid Search
- Reranking
- Query Rewriting

```bash
poetry run rag_pipeline answer --qa_pairs data/test_dataset.json --index_dir indexes/baseline --rerank --mode hybrid --rewrite_query --answers_out results/improvement_exp_no_2/answers.json

poetry run rag_pipeline evaluate --answers results/improvement_exp_no_2/answers.json --out_prefix results/improvement_exp_no_2/results
```

### Improvement Experiment - #3
- Fixed Chunking
- Hybrid Search
- Reranking
- Agent with cleanup tool

```bash
poetry run rag_pipeline answer --qa_pairs data/test_dataset.json --index_dir indexes/baseline --rerank --mode hybrid --agent --answers_out results/improvement_exp_no_3/answers.json

poetry run rag_pipeline evaluate --answers results/improvement_exp_no_3/answers.json --out_prefix results/improvement_exp_no_3/results
```

### Improvement Experiment - #4
- Fixed Chunking
- Hybrid Search
- Reranking
- Query Decomposition

```bash
poetry run rag_pipeline answer --qa_pairs data/test_dataset.json --index_dir indexes/baseline --rerank --mode hybrid --decompose --answers_out results/improvement_exp_no_4/answers.json

poetry run rag_pipeline evaluate --answers results/improvement_exp_no_4/answers.json --out_prefix results/improvement_exp_no_4/results
```

## Results

| Config                         | Hit@3 | Recall@3 | NDCG@3 | Grounded | Correct | Total latency | Prompt tokens | Added cost           |
|--------------------------------|-------|----------|--------|----------|---------|---------------|---------------|----------------------|
| Baseline (fixed-size chunk)    | 1.0   | 1.0      | 0.793  | 1.0      | 0.85    | 15.2s         | 488.6         | —                    |
| Baseline w/ sentence chunking  | 0.429 | 0.357    | 0.376  | 1.0      | 0.825   | 11.8s         | 376.2         | —                    |
| **Rerank + hybrid**            | 1.0   | 1.0      | **1.0**| 0.975    | 0.85    | **10.5s**     | 485.4         | rerank API call      |
| Rerank + hybrid + rewrite      | 1.0   | 1.0      | 1.0    | 0.975    | 0.725   | 13.1s         | 484.6         | +3.6s rewrite call   |
| Rerank + hybrid + agent cleanup| 1.0   | 1.0      | 1.0    | 0.975    | 0.85    | 16.7s         | 484.5         | +6.7s cleanup call   |
| Rerank + hybrid + decompose    | 1.0   | 1.0      | 1.0    | 0.975    | 0.85    | 21.0s         | 556.6         | +3.8s decompose call |

For detailed evaluation results, metrics, and experiment outputs, please check the `results/` folder.

**The trade-off**:
- Only rerank + hybrid earns its cost — it lifts NDCG from 0.793 to a perfect 1.0 (better chunk ordering)
  and cuts total latency from 15.2s to 10.5s, because cleaner context lets the generator answer faster, more than
  offsetting the rerank call.
- Sentence chunking was a clear regression: it split each policy into multiple fragments, so retrieval scattered
  across chunks of the same document and often missed the relevant one — hit rate collapsed from 1.0 to 0.429 and
  NDCG from 0.793 to 0.376. Fixed-size (one chunk per short policy) is the better fit for this corpus.
- Every technique layered on top of rerank + hybrid — query rewriting, agent cleanup, and decomposition — adds
  latency and/or token cost for no quality gain, because on this small, clean corpus with top_k=3, retrieval already
  succeeds.
- Rewriting is the worst of those: it drops correctness from 0.85 to 0.725 by mangling a typo query into a refusal
  while adding 3.6s.
- Decomposition is the most expensive (21s total, ~70 extra prompt tokens from merged sub-question context) yet
  returns the identical answer.

Notes:
- **Cost calculation**: Estimated cost includes only embedding tokens and generation input/output tokens; it excludes
  reranking, caching, infrastructure, and other operational costs.
- **Decomposition and multi-part queries**: Query decomposition becomes especially valuable when optimizing retrieval
  for top_k=1. Without decomposition, the single retrieved chunk may address only one part of a multi-part question,
  leaving the other unanswered; decomposition retrieves the top result independently for each sub-question, ensuring
  each part has relevant context.
- The dataset was initially evaluated using Ragas, but the evaluation was too slow for iterative experimentation.
  I therefore switched to a lightweight custom LLM-as-a-judge implementation for faster evaluation of groundedness
  and correctness.

## TODO For Later
- Unit Testing
- Evaluate multilingual robustness and select models that provide reliable performance across the languages expected
  in production.
- Expand LLM-as-a-judge evaluation beyond correctness and groundedness to include key metrics such as answer relevance
  and completeness.

## Production Deployment & Operations

### 1. Deployment & Scaling (~7 departments)

**API.** Wrap the pipeline in a stateless FastAPI service exposing `POST /query`, `POST /retrieve` (debug),
and `GET /health`. Statelessness enables horizontal scaling and high availability.

**Per-department isolation.** Maintain one FAISS index per department (7 total), routed by a `department` field.
This prevents cross-department leakage and allows indexes to be rebuilt independently.

**Containerisation.** Deploy the API and pipeline in Docker, with indexes on a mounted volume rather than baked
into the image. Use Docker Compose initially; move to Kubernetes if traffic or availability requirements grow.

**Model choice.** Deploy on Core42 Compass to keep HR/policy data UAE-hosted (sovereign): `gpt-4.1-mini` for generation,
`text-embedding-3-large` for embeddings, `qwen3-reranker` for reranking, and a stronger model such as `gpt-4.1`
for offline evaluation. Managed models avoid GPU infrastructure and simplify scaling.

**Latency & cost.** Generation dominates both. Hosted models give sub-second responses (vs.
several seconds on a local CPU model). Cache aggressively in Redis with department-scoped keys —
policy questions repeat heavily, so cache hits cut both latency and per-token cost. Corpus
embedding is a one-time index-build cost; per-query generation cost is a fraction of a cent, so
total spend is driven by query volume, which caching keeps low.

**High availability.** Run multiple API replicas behind a load balancer with health checks. Run
Redis with a replica + failover so a cache outage degrades to slower responses, not downtime.
Model-serving availability is handled by Compass; the app retries with backoff and falls back to
plain retrieval if reranking or the cache is unavailable

**Prompt & conversation storage.** Manage versioned prompts in Langfuse and cache frequently used prompts in Redis.
Store durable conversation history in MongoDB, scoped by `conversation_id`, user, and department; keep recent history
or summaries in Redis for fast query refinement.

**FAISS vs. Azure AI Search.** Start with **FAISS + BM25 + custom RRF** for seven departments because it is lightweight,
cost-effective, and fully controllable. **Azure AI Search** offers managed hybrid search, filtering, semantic ranking,
and easier scaling, but with greater service dependency and less retrieval control. Keep the retriever interface abstract
so it can be replaced later if scale or operational requirements grow.

**Suggested Generic Scalable RAG Flow.** After input validation and contextual query refinement using relevant chat history, multi-part
requests are decomposed into independent sub-questions. Each sub-question is classified by intent and processed through
its own RAG flow—keyword generation, hybrid retrieval, reranking, and grounded generation—in parallel where
possible. The resulting answers and evidence are then combined by a final synthesis step into one grounded response
with citations.


                         ┌──────────────────────┐
                         │       User / API     │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │ Input Validation &   │
                         │ Security Guardrails  │
                         │ • Max query length   │
                         │ • Filter topics      │
                         │ • Sanitization       │
                         └──────────┬───────────┘
                                    │
                                    ▼
                    ┌──────────────────────────────┐
                    │ Contextual Query Refinement  │
                    │ Uses relevant chat history   │
                    └──────────────┬───────────────┘
                                   │
                                   ▼
                    ┌──────────────────────────────┐
                    │      Query Decomposition     │
                    │ Split multi-part questions   │
                    └──────────────┬───────────────┘
                                   │
                  ┌────────────────┼────────────────┐
                  │                │                │
                  ▼                ▼                ▼
            ┌──────────┐     ┌──────────┐     ┌──────────┐
            │    Q1    │     │    Q2    │     │    Q3    │
            └────┬─────┘     └────┬─────┘     └────┬─────┘
                 │                │                │
                 ▼                ▼                ▼
        ┌────────────────┐ ┌────────────────┐ ┌────────────────┐
        │ Intent         │ │ Intent         │ │ Intent         │
        │ Classification │ │ Classification │ │ Classification │
        └───────┬────────┘ └───────┬────────┘ └───────┬────────┘
                │                  │                  │
                ▼                  ▼                  ▼
        ┌────────────────┐ ┌────────────────┐ ┌────────────────┐
        │ Keywords /     │ │ Keywords /     │ │ Keywords /     │
        │ Phrases        │ │ Phrases        │ │ Phrases        │
        └───────┬────────┘ └───────┬────────┘ └───────┬────────┘
                │                  │                  │
                ▼                  ▼                  ▼
        ┌────────────────┐ ┌────────────────┐ ┌────────────────┐
        │    RAG(Q1)     │ │    RAG(Q2)     │ │    RAG(Q3)     │
        │                │ │                │ │                │
        │ Hybrid Search  │ │ Hybrid Search  │ │ Hybrid Search  │
        │ BM25 + Vector  │ │ BM25 + Vector  │ │ BM25 + Vector  │
        │ Reranking      │ │ Reranking      │ │ Reranking      │
        │                │ │                │ │                │
        │                │ │                │ │                │
        │ Grounded       │ │ Grounded       │ │ Grounded       │
        │ Generation     │ │ Generation     │ │ Generation     │
        └───────┬────────┘ └───────┬────────┘ └───────┬────────┘
                │                  │                  │
                ▼                  ▼                  ▼
        ┌────────────────┐ ┌────────────────┐ ┌────────────────┐
        │ Answer +       │ │ Answer +       │ │ Answer +       │
        │ Evidence/Cites │ │ Evidence/Cites │ │ Evidence/Cites │
        └────────┬───────┘ └────────┬───────┘ └────────┬───────┘
                 │                  │                  │
                 └──────────────────┼──────────────────┘
                                    │
                                    ▼
                    ┌──────────────────────────────┐
                    │     Final Answer Synthesis   │
                    │           (LLM)              │
                    │                              │
                    │ • Combine sub-answers        │
                    │ • Preserve evidence/cites    │
                    │ • Use only supplied evidence │
                    └──────────────┬───────────────┘
                                   │
                                   ▼
                    ┌──────────────────────────────┐
                    │ Final Response + Chat History│
                    │            (Redis)           │
                    └──────────────────────────────┘

### 2. Guardrails & Monitoring

**Guardrails:**
- **Grounded-answer enforcement.** The generator prompt requires answers to be supported by
  retrieved context and to refuse ("the documents do not specify…") when they aren't —
  preventing fabrication when retrieval comes up empty.
- **Filter Topics**. Allow relevant questions and blocking or refusing out-of-scope queries.
- **Retrieval floor.** If the top retrieval score is below a relevance threshold, refuse rather
  than answer from weak context.
- **Citations.** Return source chunks with every answer so users can verify and ungrounded
  claims are visible.

**Tracing & observability (Langfuse).** Instrument the pipeline with Langfuse to trace every
request end-to-end — query, cleanup/decomposition, retrieved chunks, generation, and per-stage
latency/token/cost as spans. A slow or failing query can be inspected step by step rather than
guessed at.

**Online evaluation (Langfuse).** Run LLM-as-judge metrics (groundedness/faithfulness,
correctness) on a configurable **sample of live traffic** — not every request (too costly), but
enough to catch quality drift on real queries the fixed gold set never anticipated. Scored
traces feed dashboards and alerting when sampled groundedness/correctness drops below threshold.

**Offline regression eval.** Run the answer → evaluate pipeline on a fixed gold QA set on a
schedule and before each deploy, tracking retrieval metrics (hit/recall/NDCG), groundedness, and
correctness against a baseline. Offline eval catches regressions before they ship; online eval
catches drift after they ship.

**Operational monitoring.** Track latency, cost, cache hit rate, refusal rate, error rate, and QPS with
Prometheus/Grafana, with alerts for significant regressions. Langfuse provides trace-level and quality monitoring.

**Human-in-the-loop.** Thumbs-up/down feeds a review queue; flagged answers become new gold QA
cases, so the eval set grows with real failure modes.
