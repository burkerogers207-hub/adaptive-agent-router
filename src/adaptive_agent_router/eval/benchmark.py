"""Online-routing benchmark: every policy sees the identical seeded task stream.

Reports quality / cost / latency / cumulative regret vs the oracle arm, plus
text metrics (token F1, faithfulness, citation precision) so the simulated
quality score is cross-checked against observable answer text.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..backends import SimulatedBackend
from ..bandit import EpsilonGreedy, FixedPolicy, LinUCB, LinearThompsonSampling, Policy, RandomPolicy
from ..corpus import build_corpus, generate_tasks
from ..features import FEATURE_NAMES
from ..retrieval import HybridRetriever
from ..system import STRATEGIES, AdaptiveAgentSystem, RewardConfig
from ..types import Strategy
from .metrics import citation_precision, faithfulness, percentile, token_f1


@dataclass
class PolicyResult:
    policy: str
    n: int
    mean_quality: float
    mean_reward: float
    final_window_reward: float
    cost_per_query_usd: float
    total_cost_usd: float
    latency_p50_ms: float
    latency_p95_ms: float
    cumulative_regret: float
    mean_token_f1: float
    mean_faithfulness: float | None
    mean_citation_precision: float | None
    arm_distribution: dict[str, int] = field(default_factory=dict)
    regret_curve: list[float] = field(default_factory=list)


def make_policies(seed: int = 0) -> dict[str, Policy]:
    dim, k = len(FEATURE_NAMES), len(STRATEGIES)
    return {
        "linucb": LinUCB(k, dim, alpha=0.9),
        "thompson": LinearThompsonSampling(k, dim, v=0.6, rng=np.random.default_rng(seed + 1)),
        "epsilon_greedy": EpsilonGreedy(k, dim, epsilon=0.1, rng=np.random.default_rng(seed + 2)),
        "random": RandomPolicy(k, dim, rng=np.random.default_rng(seed + 3)),
        "always_cheap": FixedPolicy(k, dim, STRATEGIES.index(Strategy.CHEAP_DIRECT), "always_cheap"),
        "always_strong": FixedPolicy(k, dim, STRATEGIES.index(Strategy.STRONG_DIRECT), "always_strong"),
        "always_rag_strong": FixedPolicy(k, dim, STRATEGIES.index(Strategy.RAG_STRONG), "always_rag_strong"),
    }


def run_policy(name: str, policy: Policy, tasks, retriever, reward_config, seed: int) -> PolicyResult:
    system = AdaptiveAgentSystem(
        policy=policy,
        backend=SimulatedBackend(rng=np.random.default_rng(seed)),
        retriever=retriever,
        reward_config=reward_config,
    )
    qualities, rewards, costs, latencies, f1s = [], [], [], [], []
    faiths, cite_precs, arms = [], [], Counter()
    cumulative_regret, regret_curve = 0.0, []
    checkpoint = max(1, len(tasks) // 20)

    for i, task in enumerate(tasks):
        result, decision, reward = system.query(task.query, task=task, learn=True)
        oracle_r, _ = system.oracle_reward(task)
        cumulative_regret += oracle_r - system.expected_reward(task, decision.strategy)
        if (i + 1) % checkpoint == 0:
            regret_curve.append(round(cumulative_regret, 2))
        qualities.append(result.quality or 0.0)
        rewards.append(reward or 0.0)
        costs.append(result.cost_usd)
        latencies.append(result.latency_ms)
        f1s.append(token_f1(result.answer, task.gold_answer))
        f = faithfulness(result)
        if f is not None:
            faiths.append(f)
        cp = citation_precision(result, task.relevant_doc_ids)
        if cp is not None and task.needs_retrieval:
            cite_precs.append(cp)
        arms[decision.strategy.value] += 1

    window = rewards[-max(50, len(rewards) // 10):]
    return PolicyResult(
        policy=name, n=len(tasks),
        mean_quality=float(np.mean(qualities)),
        mean_reward=float(np.mean(rewards)),
        final_window_reward=float(np.mean(window)),
        cost_per_query_usd=float(np.mean(costs)),
        total_cost_usd=float(np.sum(costs)),
        latency_p50_ms=percentile(latencies, 50),
        latency_p95_ms=percentile(latencies, 95),
        cumulative_regret=float(cumulative_regret),
        mean_token_f1=float(np.mean(f1s)),
        mean_faithfulness=float(np.mean(faiths)) if faiths else None,
        mean_citation_precision=float(np.mean(cite_precs)) if cite_precs else None,
        arm_distribution=dict(arms),
        regret_curve=regret_curve,
    )


def run_benchmark(n_tasks: int = 2000, seed: int = 42,
                  reward_config: RewardConfig | None = None) -> list[PolicyResult]:
    corpus = build_corpus()
    retriever = HybridRetriever(corpus)
    tasks = generate_tasks(n_tasks, seed=seed, corpus=corpus)
    rc = reward_config or RewardConfig()
    return [
        run_policy(name, policy, tasks, retriever, rc, seed=seed + 100)
        for name, policy in make_policies(seed).items()
    ]


def results_to_markdown(results: list[PolicyResult]) -> str:
    lines = [
        "| Policy | Quality | Reward | Final-window reward | Cost/query | Latency p50 | Latency p95 | Cum. regret | Token F1 | Faithfulness |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(results, key=lambda x: -x.mean_reward):
        faith = f"{r.mean_faithfulness:.3f}" if r.mean_faithfulness is not None else "n/a"
        lines.append(
            f"| {r.policy} | {r.mean_quality:.3f} | {r.mean_reward:.3f} | {r.final_window_reward:.3f} "
            f"| ${r.cost_per_query_usd:.5f} | {r.latency_p50_ms:.0f}ms | {r.latency_p95_ms:.0f}ms "
            f"| {r.cumulative_regret:.1f} | {r.mean_token_f1:.3f} | {faith} |"
        )
    return "\n".join(lines)


def save_results(results: list[PolicyResult], path: str | Path) -> None:
    Path(path).write_text(json.dumps([asdict(r) for r in results], indent=2))


def ablation_lambda_cost(n_tasks: int = 1200, seed: int = 42) -> list[dict]:
    """How the cost penalty reshapes the learned policy (LinUCB only)."""
    corpus = build_corpus()
    retriever = HybridRetriever(corpus)
    tasks = generate_tasks(n_tasks, seed=seed, corpus=corpus)
    rows = []
    for lam in (0.0, 0.15, 0.35, 0.7, 1.2):
        rc = RewardConfig(lambda_cost=lam)
        policy = LinUCB(len(STRATEGIES), len(FEATURE_NAMES), alpha=0.9)
        r = run_policy("linucb", policy, tasks, retriever, rc, seed=seed + 100)
        rows.append({
            "lambda_cost": lam, "mean_quality": round(r.mean_quality, 4),
            "cost_per_query_usd": round(r.cost_per_query_usd, 6),
            "latency_p95_ms": round(r.latency_p95_ms, 1),
            "arm_distribution": r.arm_distribution,
        })
    return rows
