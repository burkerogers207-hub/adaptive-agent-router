"""FastAPI serving layer: /query, /feedback, /metrics, /health.

Feedback closes the online-learning loop: a thumbs-up/down (or an explicit
reward) updates the bandit for the exact feature vector that was routed.
"""
from __future__ import annotations

import os
import threading

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..features import FEATURE_NAMES
from ..store import SQLiteStore
from ..system import STRATEGIES, AdaptiveAgentSystem
from ..types import Strategy


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    learn: bool = True


class QueryResponse(BaseModel):
    request_id: str
    answer: str
    strategy: str
    citations: list[str]
    cost_usd: float
    latency_ms: float
    arm_values: dict[str, float]
    trace: dict


class FeedbackRequest(BaseModel):
    request_id: str
    reward: float = Field(ge=-2.0, le=2.0)


def create_app(system: AdaptiveAgentSystem | None = None,
               store: SQLiteStore | None = None) -> FastAPI:
    app = FastAPI(title="Adaptive Agent Router", version="0.1.0")
    state_system = system or AdaptiveAgentSystem(seed=123)
    state_store = store
    if state_store is None and os.environ.get("ROUTER_DB"):
        state_store = SQLiteStore(os.environ["ROUTER_DB"])
    lock = threading.Lock()
    pending: dict[str, tuple[np.ndarray, Strategy]] = {}

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "policy": state_system.policy.name,
                "arms": [s.value for s in STRATEGIES]}

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest) -> QueryResponse:
        with lock:
            result, decision, reward = state_system.query(req.query, learn=req.learn)
            pending[result.request_id] = (decision.features, decision.strategy)
            if state_store:
                state_store.log_request(
                    result.request_id, req.query, decision.strategy.value,
                    decision.features.tolist(), reward, result.cost_usd, result.latency_ms)
        return QueryResponse(
            request_id=result.request_id,
            answer=result.answer,
            strategy=decision.strategy.value,
            citations=result.citations,
            cost_usd=round(result.cost_usd, 6),
            latency_ms=round(result.latency_ms, 1),
            arm_values={s.value: round(float(v), 4)
                        for s, v in zip(STRATEGIES, decision.arm_values)},
            trace=result.trace.to_dict() if result.trace else {},
        )

    @app.post("/feedback")
    def feedback(req: FeedbackRequest) -> dict:
        with lock:
            entry = pending.pop(req.request_id, None)
            if entry is None and state_store:
                stored = state_store.get_request(req.request_id)
                if stored:
                    entry = (np.array(stored["features"]), Strategy(stored["strategy"]))
            if entry is None:
                raise HTTPException(status_code=404, detail="unknown request_id")
            features, strategy = entry
            state_system.feedback(features, strategy, req.reward)
            if state_store:
                state_store.log_feedback(req.request_id, req.reward)
        return {"status": "updated", "strategy": strategy.value, "reward": req.reward}

    @app.get("/metrics")
    def metrics() -> dict:
        with lock:
            history = state_system.history
            counts = getattr(state_system.policy, "counts", None)
            out = {
                "policy": state_system.policy.name,
                "feature_names": FEATURE_NAMES,
                "total_requests": len(history),
                "arm_counts": ({s.value: int(counts[i]) for i, s in enumerate(STRATEGIES)}
                               if counts is not None else {}),
                "avg_cost_usd": float(np.mean([h["cost_usd"] for h in history])) if history else 0.0,
                "avg_latency_ms": float(np.mean([h["latency_ms"] for h in history])) if history else 0.0,
            }
            if state_store:
                out["store"] = state_store.aggregate()
            return out

    return app


app = create_app()
