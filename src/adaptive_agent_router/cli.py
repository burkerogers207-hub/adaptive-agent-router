"""CLI: `python -m adaptive_agent_router.cli benchmark|demo|ablation`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .eval.benchmark import ablation_lambda_cost, results_to_markdown, run_benchmark, save_results
from .system import AdaptiveAgentSystem


def main() -> None:
    parser = argparse.ArgumentParser(prog="adaptive-agent-router")
    sub = parser.add_subparsers(dest="cmd", required=True)
    bench = sub.add_parser("benchmark")
    bench.add_argument("--n", type=int, default=2000)
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--out", default="benchmarks/results.json")
    abl = sub.add_parser("ablation")
    abl.add_argument("--n", type=int, default=1200)
    sub.add_parser("demo")
    args = parser.parse_args()

    if args.cmd == "benchmark":
        results = run_benchmark(n_tasks=args.n, seed=args.seed)
        print(results_to_markdown(results))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        save_results(results, args.out)
        print(f"\nSaved {args.out}")
    elif args.cmd == "ablation":
        print(json.dumps(ablation_lambda_cost(n_tasks=args.n), indent=2))
    elif args.cmd == "demo":
        from .corpus import generate_tasks
        system = AdaptiveAgentSystem(seed=1)
        print("Warming up router on 600 simulated tasks...")
        for task in generate_tasks(600, seed=99):
            system.query(task.query, task=task)
        for q in [
            "What does the knowledge base say about the ISA Allowance?",
            "Calculate exactly: 1450 * 37 + 320. Show the result.",
            "Why does the sky appear blue during the day?",
        ]:
            result, decision, _ = system.query(q)
            print(f"\nQ: {q}\n-> strategy={decision.strategy.value} cost=${result.cost_usd:.5f} "
                  f"latency={result.latency_ms:.0f}ms citations={result.citations}\nA: {result.answer[:220]}")


if __name__ == "__main__":
    main()
