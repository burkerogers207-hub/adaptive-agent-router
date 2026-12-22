"""AdaptiveAgentSystem: probe -> featurise -> bandit route -> execute -> learn.

Reward design is the product decision: r = quality - lambda_cost * cost_norm
- lambda_lat * latency_norm. The lambdas encode how much a point of quality
is worth in dollars/seconds; the benchmark reports sensitivity to them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .agent import AgentRuntime
from .backends import SimulatedBackend, expected_cost_usd, expected_latency_ms, expected_quality
from .bandit import LinUCB, Policy
from .corpus import BenchmarkTask, build_corpus
from .features import FEATURE_NAMES, extract_features
from .retrieval import HybridRetriever
from .tools import build_default_registry
from .types import AgentResult, Strategy

STRATEGIES: list[Strategy] = list(Strategy)
# Normalisers: cost/latency of the most expensive arm, so penalties are O(1).
_MAX_COST = max(expected_cost_usd(s) for s in STRATEGIES)
_MAX_LATENCY = max(expected_latency_ms(s) for s in STRATEGIES)


@dataclass
class RewardConfig:
    lambda_cost: float = 0.35
    lambda_latency: float = 0.10

    def reward(self, quality: float, cost_usd: float, latency_ms: float) -> float:
        return quality - self.lambda_cost * (cost_usd / _MAX_COST) - self.lambda_latency * (latency_ms / _MAX_LATENCY)


@dataclass
class RoutingDecision:
    strategy: Strategy
    features: np.ndarray
    arm_values: np.ndarray
    probe_hits: list[str] = field(default_factory=list)


class AdaptiveAgentSystem:
    def __init__(
        self,
        policy: Policy | None = None,
        backend: SimulatedBackend | None = None,
        retriever: HybridRetriever | None = None,
        reward_config: RewardConfig | None = None,
        seed: int = 0,
    ):
        self.retriever = retriever or HybridRetriever(build_corpus())
        self.backend = backend or SimulatedBackend(rng=np.random.default_rng(seed))
        self.runtime = AgentRuntime(self.backend, self.retriever, build_default_registry(self.retriever))
        self.policy = policy or LinUCB(n_arms=len(STRATEGIES), dim=len(FEATURE_NAMES), alpha=0.9)
        self.reward_config = reward_config or RewardConfig()
        self.history: list[dict] = []

    # -- routing -----------------------------------------------------------
    def decide(self, query: str) -> tuple[RoutingDecision, list]:
        probe = self.retriever.search(query, top_k=4)
        x = extract_features(query, probe)
        arm = self.policy.select(x)
        decision = RoutingDecision(
            strategy=STRATEGIES[arm], features=x,
            arm_values=self.policy.arm_values(x),
            probe_hits=[r.document.doc_id for r in probe],
        )
        return decision, probe

    def query(self, query: str, task: BenchmarkTask | None = None,
              learn: bool = True) -> tuple[AgentResult, RoutingDecision, float | None]:
        decision, probe = self.decide(query)
        result = self.runtime.run(query, decision.strategy, task=task, probe_results=probe)
        reward = None
        if result.quality is not None:
            reward = self.reward_config.reward(result.quality, result.cost_usd, result.latency_ms)
            if learn:
                self.learn(decision, reward)
        self.history.append({
            "request_id": result.request_id, "query": query,
            "strategy": decision.strategy.value, "quality": result.quality,
            "cost_usd": result.cost_usd, "latency_ms": result.latency_ms, "reward": reward,
        })
        return result, decision, reward

    def learn(self, decision: RoutingDecision, reward: float) -> None:
        self.policy.update(decision.features, STRATEGIES.index(decision.strategy), reward)

    def feedback(self, features: np.ndarray, strategy: Strategy, reward: float) -> None:
        """Online update from external feedback (e.g. thumbs up/down -> reward)."""
        self.policy.update(features, STRATEGIES.index(strategy), reward)

    # -- oracle (simulation only, for regret) ------------------------------
    def oracle_reward(self, task: BenchmarkTask) -> tuple[float, Strategy]:
        probe_ids = {r.document.doc_id for r in self.retriever.search(task.query, top_k=4)}
        hit = bool(probe_ids & set(task.relevant_doc_ids))
        best_r, best_s = -1e9, STRATEGIES[0]
        for s in STRATEGIES:
            q = expected_quality(s, task.difficulty, task.needs_retrieval, task.needs_tool, hit)
            r = self.reward_config.reward(q, expected_cost_usd(s), expected_latency_ms(s))
            if r > best_r:
                best_r, best_s = r, s
        return best_r, best_s

    def expected_reward(self, task: BenchmarkTask, strategy: Strategy) -> float:
        probe_ids = {r.document.doc_id for r in self.retriever.search(task.query, top_k=4)}
        hit = bool(probe_ids & set(task.relevant_doc_ids))
        q = expected_quality(strategy, task.difficulty, task.needs_retrieval, task.needs_tool, hit)
        return self.reward_config.reward(q, expected_cost_usd(strategy), expected_latency_ms(strategy))
