# Adaptive Agent Router

**A production-style LLM agent system that learns how to answer each query — cheap model, strong model, RAG, or tool-using agent — using a contextual bandit that trades off quality against cost and latency.**

Most agent demos hard-code one strategy for every query: always the biggest model, always RAG, always tools. That is simultaneously too expensive for easy questions and too weak for hard ones. This project treats strategy selection as what it actually is — a sequential decision problem under uncertainty — and solves it with online learning, full tracing, and an evaluation harness that measures regret against an oracle.

No paid API keys are required: model tiers are simulated with realistic quality/latency/cost trade-offs behind a pluggable backend interface, so the whole system (routing, retrieval, tools, evals, serving) runs and is benchmarked offline and reproducibly.

## Headline results

Online benchmark, 2,000 seeded tasks (42% retrieval QA, 26% tool/arithmetic, 32% general), every policy sees the identical stream, reward = `quality − 0.35·cost_norm − 0.10·latency_norm`. Full data in [`benchmarks/results.json`](benchmarks/results.json).

| Policy | Quality | Reward | Final-window reward | Cost/query | Latency p50 | Latency p95 | Cum. regret | Token F1 | Faithfulness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **linucb** | 0.761 | **0.634** | **0.647** | $0.00119 | 857ms | 2215ms | **69.2** | 0.650 | 0.386 |
| thompson | 0.742 | 0.611 | 0.621 | $0.00125 | 916ms | 2185ms | 114.3 | 0.633 | 0.370 |
| epsilon_greedy | 0.653 | 0.551 | 0.577 | $0.00069 | 1015ms | 1853ms | 229.6 | 0.546 | 0.318 |
| always_rag_strong | 0.773 | 0.427 | 0.405 | $0.00438 | 1515ms | 3075ms | 662.1 | 0.631 | 0.349 |
| random | 0.569 | 0.408 | 0.391 | $0.00173 | 900ms | 2491ms | 534.5 | 0.518 | 0.328 |
| always_strong | 0.598 | 0.311 | 0.289 | $0.00344 | 1410ms | 2939ms | 692.6 | 0.653 | n/a |
| always_cheap | 0.301 | 0.267 | 0.240 | $0.00014 | 419ms | 730ms | 774.8 | 0.335 | n/a |

**Reading the table:** LinUCB reaches 98% of the quality of always-RAG+strong (0.761 vs 0.773) at **27% of its cost** and ~72% of its p95 latency. Context matters: context-free epsilon-greedy plateaus far below both contextual policies, and "always strong" is actually *worse* than random on reward because a strong model without retrieval/tools still fails document and arithmetic questions — capability is not a substitute for the right strategy. Cumulative regret vs the per-query oracle arm is 69 for LinUCB vs 535 for random.

### Cost-penalty ablation (LinUCB, 1,200 tasks)

The reward's `lambda_cost` is a product knob: how much quality a dollar is worth. Sweeping it traces the efficient frontier ([`benchmarks/ablation.json`](benchmarks/ablation.json)):

| λ_cost | Quality | Cost/query | p95 latency | Dominant arms |
|---:|---:|---:|---:|---|
| 0.00 | 0.846 | $0.00275 | 2725ms | rag_strong, tool_agent |
| 0.15 | 0.810 | $0.00195 | 2452ms | tool_agent, rag_strong |
| 0.35 | 0.760 | $0.00123 | 2230ms | tool_agent, rag_cheap |
| 0.70 | 0.711 | $0.00054 | 1682ms | rag_cheap, tool_agent |
| 1.20 | 0.706 | $0.00042 | 1613ms | rag_cheap, cheap_direct |

Note `tool_agent` survives at every λ: for arithmetic, tools are both cheaper *and* more accurate than a bigger model — the router discovers this on its own.

## Architecture

```mermaid
flowchart LR
    Q[Query] --> P[Retrieval probe<br/>BM25 + TF-IDF + RRF]
    P --> F[Feature extraction<br/>13 context features]
    F --> B{Contextual bandit<br/>LinUCB / Thompson}
    B -->|cheap_direct| A[Agent runtime]
    B -->|strong_direct| A
    B -->|rag_cheap / rag_strong| A
    B -->|tool_agent| A
    P -. reuse probe results .-> A
    A --> T[Tool loop<br/>calculator · search · convert]
    A --> M[Model backend<br/>simulated tiers / pluggable real]
    A --> R[Answer + citations + trace]
    R --> FB[Feedback / reward]
    FB -->|online update| B
    A --> S[(SQLite store)]
```

Key design decisions:

- **Probe-then-route.** A lightweight hybrid search runs before routing; its confidence statistics (top score, score gap, term coverage) are bandit features, and the results are reused if a RAG arm wins — probing is never wasted work.
- **Disjoint LinUCB from scratch** (numpy only): per-arm ridge regression, UCB exploration from posterior covariance, Sherman–Morrison rank-1 inverse updates (O(d²), verified against direct inversion in tests). Linear Thompson sampling included for comparison.
- **Reward is explicit.** `r = quality − λ_cost·cost_norm − λ_lat·latency_norm`, normalised by the most expensive arm so penalties are O(1). The λ sweep above is the quality/cost frontier a product team would actually tune.
- **Honest simulation.** The simulated backend renders answer text whose token overlap with gold tracks the realised quality draw, so text metrics (token F1, faithfulness, citation precision) cross-check the hidden quality score instead of trusting it. Quality depends on difficulty and on whether the strategy supplies what the task needs (documents/tools) — the structure a router must learn. A real provider implements the same `ModelBackend` protocol.
- **Hybrid retrieval from scratch:** BM25 + TF-IDF cosine fused by reciprocal rank fusion, plus a cross-feature reranker (term coverage, title match) in the slot where a cross-encoder would go in production.
- **Production runtime concerns:** per-tool timeouts, tool errors as data (not crashes), exponential-backoff retries on transient backend failures, structured traces with per-step cost/latency attribution, request validation, optional SQLite persistence, `/feedback` closing the online-learning loop.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q                                   # 32 tests
python -m adaptive_agent_router.cli demo    # warm up router, route 3 queries
python -m adaptive_agent_router.cli benchmark --n 2000
python -m adaptive_agent_router.cli ablation
uvicorn adaptive_agent_router.serving.app:app --port 8000
```

```bash
curl -X POST localhost:8000/query -H 'content-type: application/json' \
  -d '{"query": "What does the knowledge base say about the ISA Allowance?"}'
curl -X POST localhost:8000/feedback -H 'content-type: application/json' \
  -d '{"request_id": "<id from /query>", "reward": 0.8}'
curl localhost:8000/metrics
```

Docker: `docker compose up` (persists request/feedback history to a volume).

## Layout

```
src/adaptive_agent_router/
  bandit.py      LinUCB, Thompson sampling, baselines (from scratch, numpy)
  features.py    13 pre-routing context features incl. retrieval confidence
  retrieval.py   BM25 + TF-IDF + RRF fusion + reranking (from scratch)
  agent.py       runtime: tool loop, timeouts, retries, structured tracing
  backends.py    ModelBackend protocol + simulated cheap/strong tiers
  system.py      probe -> featurise -> route -> execute -> learn; oracle regret
  corpus.py      seeded corpus + benchmark task generation (known ground truth)
  eval/          metrics (F1, faithfulness, citations) + online benchmark + ablation
  serving/app.py FastAPI: /query /feedback /metrics /health
  store.py       optional SQLite persistence
tests/           bandit learning, retrieval, tools, system, eval, API (32 tests)
benchmarks/      results.json + ablation.json from the runs above
```

## Limitations & roadmap

- Simulated tiers are a model of reality, not reality: absolute numbers won't transfer, but the routing structure, regret methodology and λ-frontier analysis do. Next step is a real backend (OpenAI/Anthropic/vLLM) behind the existing protocol, with quality from a judge model + human feedback via `/feedback`.
- Bandit assumes stationary rewards; production traffic drifts. Add discounted LinUCB / sliding-window updates and offline replay evaluation with inverse propensity scoring before shipping policy changes.
- Retrieval is lexical+TF-IDF; swap the vector leg for dense embeddings (FAISS/pgvector) and the reranker for a cross-encoder — interfaces already isolate both.
- Single-process serving; scale-out needs shared bandit state (the SQLite store is the seam) and request batching.
- Safety: add input/output guardrails and per-tenant cost budgets as hard constraints on arm selection (constrained bandit), not just reward penalties.

## References

- Li, Chu, Langford, Schapire (2010). *A Contextual-Bandit Approach to Personalized News Article Recommendation.* WWW.
- Chapelle & Li (2011). *An Empirical Evaluation of Thompson Sampling.* NeurIPS.
- Robertson & Zaragoza (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.*
- Cormack, Clarke, Büttcher (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR.

MIT licensed. Built by Camilla Jiang.
