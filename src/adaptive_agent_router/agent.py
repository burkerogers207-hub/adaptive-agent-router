"""Agent runtime: executes one strategy with tracing, retries and tool loop."""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any

from .backends import GenerationRequest, ModelBackend, TransientBackendError
from .corpus import BenchmarkTask
from .retrieval import HybridRetriever
from .tools import ToolRegistry
from .types import AgentResult, Span, Strategy, Trace, new_request_id

_EXPR = re.compile(r"(\d[\d\s.]*\s*[*+/x-]\s*[\d\s.+*/()-]+)")


class AgentRuntime:
    """Executes a chosen strategy end-to-end.

    Responsibilities: retrieval (when the arm requires it), a bounded
    tool-calling loop with per-tool timeouts, generation with exponential
    backoff retries on transient backend errors, and a structured trace with
    per-step latency/cost attribution.
    """

    def __init__(
        self,
        backend: ModelBackend,
        retriever: HybridRetriever,
        tools: ToolRegistry,
        max_tool_steps: int = 3,
        max_retries: int = 2,
        top_k: int = 4,
    ):
        self.backend = backend
        self.retriever = retriever
        self.tools = tools
        self.max_tool_steps = max_tool_steps
        self.max_retries = max_retries
        self.top_k = top_k

    def run(
        self,
        query: str,
        strategy: Strategy,
        task: BenchmarkTask | None = None,
        probe_results: list | None = None,
    ) -> AgentResult:
        request_id = new_request_id()
        trace = Trace(request_id=request_id, query=query, strategy=strategy)
        wall_start = time.perf_counter()

        retrieved = []
        if strategy.uses_retrieval:
            t0 = time.perf_counter()
            retrieved = probe_results if probe_results is not None else self.retriever.search(query, top_k=self.top_k)
            trace.add_span(Span(
                name="retrieval", start_ms=0.0,
                duration_ms=(time.perf_counter() - t0) * 1000,
                attributes={"top_k": self.top_k, "hits": [r.document.doc_id for r in retrieved],
                            "top_score": round(retrieved[0].score, 4) if retrieved else None},
            ))

        tool_calls: list[dict[str, Any]] = []
        if strategy.uses_tools:
            tool_calls = self._tool_loop(query, trace)

        response = self._generate_with_retries(query, strategy, retrieved, tool_calls, task, trace)

        trace.total_cost_usd = response.cost_usd
        trace.simulated_latency_ms = response.latency_ms
        trace.wall_latency_ms = (time.perf_counter() - wall_start) * 1000
        return AgentResult(
            request_id=request_id,
            answer=response.text,
            strategy=strategy,
            citations=[r.document.doc_id for r in retrieved[:3]] if strategy.uses_retrieval else [],
            retrieved=retrieved,
            tool_calls=tool_calls,
            cost_usd=response.cost_usd,
            latency_ms=response.latency_ms,
            trace=trace,
            quality=response.quality,
            metadata={"input_tokens": response.input_tokens, "output_tokens": response.output_tokens},
        )

    # -- internals ---------------------------------------------------------
    def _tool_loop(self, query: str, trace: Trace) -> list[dict[str, Any]]:
        """Deterministic planner stand-in for LLM tool selection.

        A real deployment lets the model emit tool calls; the loop, timeout,
        error handling and tracing around them are identical.
        """
        plan: list[tuple[str, dict[str, Any]]] = []
        match = _EXPR.search(query)
        if match:
            plan.append(("calculator", {"expression": match.group(1).replace("x", "*").strip()}))
        plan.append(("corpus_search", {"query": query, "top_k": 3}))

        results: list[dict[str, Any]] = []
        for name, args in plan[: self.max_tool_steps]:
            spec = self.tools.get(name)
            t0 = time.perf_counter()
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(spec.fn, **args)
                    output = future.result(timeout=spec.timeout_ms / 1000)
                status, error = "ok", None
            except FutureTimeout:
                output, status, error = None, "timeout", f"exceeded {spec.timeout_ms}ms"
            except Exception as exc:  # tool errors are data, not crashes
                output, status, error = None, "error", f"{type(exc).__name__}: {exc}"
            trace.add_span(Span(
                name=f"tool:{name}", start_ms=0.0,
                duration_ms=(time.perf_counter() - t0) * 1000,
                attributes={"args": {k: str(v)[:80] for k, v in args.items()}},
                status=status, error=error,
            ))
            results.append({"tool": name, "args": args, "output": output, "status": status})
        return results

    def _generate_with_retries(self, query, strategy, retrieved, tool_calls, task, trace):
        request = GenerationRequest(
            query=query,
            strategy=strategy,
            retrieved=retrieved,
            tool_results=tool_calls,
            gold_answer=task.gold_answer if task else None,
            difficulty=task.difficulty if task else 0.5,
            needs_retrieval=task.needs_retrieval if task else False,
            needs_tool=task.needs_tool if task else False,
            relevant_doc_ids=task.relevant_doc_ids if task else frozenset(),
        )
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                response = self.backend.generate(request)
                trace.add_span(Span(
                    name="generation", start_ms=0.0,
                    duration_ms=(time.perf_counter() - t0) * 1000,
                    attributes={"attempt": attempt, "tier": strategy.model_tier,
                                "simulated_latency_ms": round(response.latency_ms, 1),
                                "cost_usd": round(response.cost_usd, 6)},
                ))
                return response
            except TransientBackendError as exc:
                last_error = exc
                trace.add_span(Span(
                    name="generation", start_ms=0.0,
                    duration_ms=(time.perf_counter() - t0) * 1000,
                    attributes={"attempt": attempt}, status="error", error=str(exc),
                ))
                if attempt < self.max_retries:
                    time.sleep(0.01 * (2 ** attempt))  # backoff (scaled down for sim)
        raise RuntimeError(f"backend failed after {self.max_retries + 1} attempts") from last_error
