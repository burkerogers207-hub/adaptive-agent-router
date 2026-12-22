"""Model backends.

The system talks to models through the :class:`ModelBackend` protocol, so a real
provider (OpenAI/Anthropic/self-hosted vLLM) can be dropped in without touching
the router, agent runtime or evaluation code.

For reproducible offline development and benchmarking we ship
:class:`SimulatedBackend`: a stochastic simulator with realistic
quality/latency/cost trade-offs between a cheap and a strong model tier.
Quality depends on task difficulty and on whether the strategy supplies the
context the task actually needs (retrieved documents / tool results), which is
exactly the structure a router has to learn.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .types import RetrievedDoc, Strategy


@dataclass
class GenerationRequest:
    query: str
    strategy: Strategy
    retrieved: list[RetrievedDoc] = field(default_factory=list)
    tool_results: list[dict] = field(default_factory=list)
    # Simulation-only ground truth. A real backend ignores these fields.
    gold_answer: str | None = None
    difficulty: float = 0.5
    needs_retrieval: bool = False
    needs_tool: bool = False
    relevant_doc_ids: frozenset[str] = frozenset()


@dataclass
class GenerationResponse:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    quality: float | None = None  # known only under simulation


class ModelBackend(Protocol):
    """Pluggable backend interface. Implement ``generate`` for a real provider."""

    name: str

    def generate(self, request: GenerationRequest) -> GenerationResponse: ...


@dataclass(frozen=True)
class TierProfile:
    """Capability / latency / price profile of one simulated model tier."""

    base_quality: float          # quality on an easy, self-contained question
    difficulty_slope: float      # quality lost as difficulty goes 0 -> 1
    retrieval_gain: float        # extra quality when relevant docs are in context
    tool_gain: float             # extra quality when tool results are in context
    latency_median_ms: float
    latency_sigma: float         # log-normal sigma
    input_price_per_1k: float    # USD
    output_price_per_1k: float   # USD
    failure_rate: float          # probability of a transient error (retryable)


CHEAP = TierProfile(
    base_quality=0.78, difficulty_slope=0.55, retrieval_gain=0.30, tool_gain=0.35,
    latency_median_ms=420, latency_sigma=0.35,
    input_price_per_1k=0.00015, output_price_per_1k=0.0006, failure_rate=0.01,
)
STRONG = TierProfile(
    base_quality=0.94, difficulty_slope=0.28, retrieval_gain=0.22, tool_gain=0.30,
    latency_median_ms=1450, latency_sigma=0.45,
    input_price_per_1k=0.003, output_price_per_1k=0.015, failure_rate=0.005,
)
TIERS = {"cheap": CHEAP, "strong": STRONG}

# Fixed per-strategy overheads (retrieval infra, tool execution, extra turns).
STRATEGY_OVERHEAD_USD = {
    Strategy.CHEAP_DIRECT: 0.0,
    Strategy.STRONG_DIRECT: 0.0,
    Strategy.RAG_CHEAP: 0.00008,
    Strategy.RAG_STRONG: 0.00008,
    Strategy.TOOL_AGENT: 0.00025,
}
STRATEGY_OVERHEAD_MS = {
    Strategy.CHEAP_DIRECT: 0.0,
    Strategy.STRONG_DIRECT: 0.0,
    Strategy.RAG_CHEAP: 55.0,
    Strategy.RAG_STRONG: 55.0,
    Strategy.TOOL_AGENT: 210.0,
}


class TransientBackendError(RuntimeError):
    """Retryable backend failure (rate limit, 5xx, timeout)."""


def expected_quality(
    strategy: Strategy,
    difficulty: float,
    needs_retrieval: bool,
    needs_tool: bool,
    retrieval_hit: bool,
) -> float:
    """Closed-form mean quality of a strategy on a task. Used for oracle regret."""
    p = TIERS[strategy.model_tier]
    q = p.base_quality - p.difficulty_slope * difficulty
    if needs_retrieval:
        if strategy.uses_retrieval and retrieval_hit:
            q += p.retrieval_gain
        elif not strategy.uses_retrieval:
            q -= 0.28  # answering a document question from parametric memory
    if needs_tool:
        if strategy.uses_tools:
            q += p.tool_gain
        else:
            q -= 0.30  # mental arithmetic / no live data
    if strategy.uses_retrieval and not needs_retrieval:
        q -= 0.03  # irrelevant context distracts
    return float(min(0.99, max(0.02, q)))


def expected_cost_usd(strategy: Strategy, query_tokens: int = 60) -> float:
    p = TIERS[strategy.model_tier]
    ctx = 900 if strategy.uses_retrieval else 0
    turns = 2.2 if strategy.uses_tools else 1.0
    in_tok = (query_tokens + ctx) * turns
    out_tok = 220 * turns
    return (
        in_tok / 1000 * p.input_price_per_1k
        + out_tok / 1000 * p.output_price_per_1k
        + STRATEGY_OVERHEAD_USD[strategy]
    )


def expected_latency_ms(strategy: Strategy) -> float:
    p = TIERS[strategy.model_tier]
    turns = 2.2 if strategy.uses_tools else 1.0
    return p.latency_median_ms * math.exp(p.latency_sigma**2 / 2) * turns + STRATEGY_OVERHEAD_MS[strategy]


class SimulatedBackend:
    """Stochastic offline backend. Deterministic given the RNG seed."""

    name = "simulated"

    def __init__(self, rng: np.random.Generator | None = None, simulate_sleep: bool = False):
        self.rng = rng or np.random.default_rng(0)
        self.simulate_sleep = simulate_sleep

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        profile = TIERS[request.strategy.model_tier]
        if self.rng.random() < profile.failure_rate:
            raise TransientBackendError(f"{request.strategy.model_tier} tier transient failure")

        retrieval_hit = any(
            r.document.doc_id in request.relevant_doc_ids for r in request.retrieved
        )
        mean_q = expected_quality(
            request.strategy, request.difficulty,
            request.needs_retrieval, request.needs_tool, retrieval_hit,
        )
        # Beta-distributed realised quality around the mean (concentration 18).
        a, b = mean_q * 18, (1 - mean_q) * 18
        quality = float(self.rng.beta(a, b))

        latency = float(self.rng.lognormal(
            mean=math.log(profile.latency_median_ms), sigma=profile.latency_sigma))
        turns = 2.2 if request.strategy.uses_tools else 1.0
        latency = latency * turns + STRATEGY_OVERHEAD_MS[request.strategy]

        ctx_tokens = sum(len(r.document.text.split()) for r in request.retrieved)
        input_tokens = int((len(request.query.split()) + ctx_tokens + 40) * turns)
        output_tokens = int(self.rng.normal(220, 45) * turns)
        cost = (
            input_tokens / 1000 * profile.input_price_per_1k
            + output_tokens / 1000 * profile.output_price_per_1k
            + STRATEGY_OVERHEAD_USD[request.strategy]
        )
        if self.simulate_sleep:
            time.sleep(min(latency, 50) / 1000)

        return GenerationResponse(
            text=self._render_answer(request, quality),
            input_tokens=input_tokens,
            output_tokens=max(output_tokens, 1),
            cost_usd=cost,
            latency_ms=latency,
            quality=quality,
        )

    def _render_answer(self, request: GenerationRequest, quality: float) -> str:
        """Render text whose token overlap with gold tracks realised quality.

        This keeps text metrics (exact match / token F1 / faithfulness) honest:
        a low-quality draw literally produces a worse answer, rather than the
        evaluator trusting a hidden score.
        """
        citations = " ".join(f"[{r.document.doc_id}]" for r in request.retrieved[:3])
        for call in request.tool_results:
            if call.get("tool") == "calculator" and call.get("output"):
                out = call["output"]
                return f"The exact result of {out['expression']} is {out['result']}. {citations}".strip()
        if request.gold_answer:
            gold_tokens = re.findall(r"[A-Za-z0-9%.$-]+", request.gold_answer)
            keep = int(round(quality * len(gold_tokens)))
            kept = gold_tokens[:keep]
            filler = ["approximately", "in", "general", "terms", "it", "varies"]
            n_filler = max(0, int((1 - quality) * 6))
            body = " ".join(kept + filler[:n_filler])
            return f"{body} {citations}".strip()
        if request.retrieved:
            top = request.retrieved[0].document
            snippet = " ".join(top.text.split()[:40])
            return f"Based on the retrieved sources: {snippet} {citations}".strip()
        return "Here is a direct answer based on general knowledge."
