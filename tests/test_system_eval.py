import numpy as np
import pytest

from adaptive_agent_router.backends import SimulatedBackend, TransientBackendError, expected_quality
from adaptive_agent_router.corpus import generate_tasks
from adaptive_agent_router.eval.benchmark import run_benchmark
from adaptive_agent_router.eval.metrics import faithfulness, token_f1
from adaptive_agent_router.features import FEATURE_NAMES, extract_features
from adaptive_agent_router.system import AdaptiveAgentSystem, RewardConfig
from adaptive_agent_router.types import Strategy


def test_features_shape_and_signals():
    x = extract_features("Calculate exactly: 120 * 45 + 7, cite sources")
    assert x.shape == (len(FEATURE_NAMES),)
    d = dict(zip(FEATURE_NAMES, x))
    assert d["asks_calculation"] == 1.0 and d["has_number"] == 1.0 and d["asks_citation"] == 1.0


def test_reward_penalises_cost_and_latency():
    rc = RewardConfig(lambda_cost=0.35, lambda_latency=0.10)
    assert rc.reward(0.9, 0.0, 0.0) > rc.reward(0.9, 0.01, 3000)


def test_expected_quality_structure():
    # RAG helps retrieval tasks; tools help math; strong helps hard general.
    assert expected_quality(Strategy.RAG_CHEAP, 0.5, True, False, True) > \
        expected_quality(Strategy.CHEAP_DIRECT, 0.5, True, False, False)
    assert expected_quality(Strategy.TOOL_AGENT, 0.5, False, True, False) > \
        expected_quality(Strategy.STRONG_DIRECT, 0.5, False, True, False)
    assert expected_quality(Strategy.STRONG_DIRECT, 0.9, False, False, False) > \
        expected_quality(Strategy.CHEAP_DIRECT, 0.9, False, False, False)


def test_system_query_end_to_end_with_trace():
    system = AdaptiveAgentSystem(seed=5)
    result, decision, reward = system.query("What does the knowledge base say about the ISA Allowance?")
    assert result.answer and result.cost_usd > 0 and result.latency_ms > 0
    assert result.trace is not None and result.trace.spans
    assert decision.strategy in list(Strategy)


def test_tool_strategy_actually_calls_calculator():
    system = AdaptiveAgentSystem(seed=5)
    task = [t for t in generate_tasks(200, seed=3) if t.kind == "tool"][0]
    result = system.runtime.run(task.query, Strategy.TOOL_AGENT, task=task)
    calc = [c for c in result.tool_calls if c["tool"] == "calculator"]
    assert calc and calc[0]["status"] == "ok"
    assert calc[0]["output"]["result"] == task.metadata["answer"]


def test_backend_failure_retries_then_raises():
    class AlwaysFail:
        name = "fail"
        def generate(self, request):
            raise TransientBackendError("boom")

    system = AdaptiveAgentSystem(seed=5)
    system.runtime.backend = AlwaysFail()
    with pytest.raises(RuntimeError):
        system.runtime.run("hello", Strategy.CHEAP_DIRECT)


def test_token_f1_and_faithfulness():
    assert token_f1("the isa allowance is 20000 pounds", "isa allowance 20000 pounds") > 0.7
    assert token_f1("completely unrelated words", "isa allowance") == 0.0
    system = AdaptiveAgentSystem(seed=5)
    task = [t for t in generate_tasks(100, seed=9) if t.kind == "retrieval"][0]
    result = system.runtime.run(task.query, Strategy.RAG_STRONG, task=task)
    f = faithfulness(result)
    assert f is not None and 0.0 <= f <= 1.0


def test_benchmark_linucb_beats_random_and_always_cheap():
    results = {r.policy: r for r in run_benchmark(n_tasks=800, seed=42)}
    assert results["linucb"].mean_reward > results["random"].mean_reward
    assert results["linucb"].mean_reward > results["always_cheap"].mean_reward
    assert results["linucb"].cumulative_regret < results["random"].cumulative_regret
    # Router should be much cheaper than always-strong at comparable quality.
    assert results["linucb"].cost_per_query_usd < results["always_rag_strong"].cost_per_query_usd


def test_oracle_is_upper_bound():
    system = AdaptiveAgentSystem(seed=5)
    for task in generate_tasks(30, seed=11):
        oracle_r, _ = system.oracle_reward(task)
        for s in Strategy:
            assert oracle_r >= system.expected_reward(task, s) - 1e-9


def test_simulated_backend_deterministic_with_seed():
    from adaptive_agent_router.backends import GenerationRequest
    req = GenerationRequest(query="q", strategy=Strategy.CHEAP_DIRECT, gold_answer="a b c d e")
    r1 = SimulatedBackend(rng=np.random.default_rng(7)).generate(req)
    r2 = SimulatedBackend(rng=np.random.default_rng(7)).generate(req)
    assert r1.quality == r2.quality and r1.cost_usd == r2.cost_usd
