"""Core domain types shared across the runtime, router and evaluation layers."""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Strategy(str, Enum):
    """Routing arms. Each arm is a (model tier, retrieval, tools) configuration."""

    CHEAP_DIRECT = "cheap_direct"
    STRONG_DIRECT = "strong_direct"
    RAG_CHEAP = "rag_cheap"
    RAG_STRONG = "rag_strong"
    TOOL_AGENT = "tool_agent"

    @property
    def uses_retrieval(self) -> bool:
        return self in (Strategy.RAG_CHEAP, Strategy.RAG_STRONG, Strategy.TOOL_AGENT)

    @property
    def uses_tools(self) -> bool:
        return self is Strategy.TOOL_AGENT

    @property
    def model_tier(self) -> str:
        return "strong" if self in (Strategy.STRONG_DIRECT, Strategy.RAG_STRONG) else "cheap"


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    topic: str = ""


@dataclass
class RetrievedDoc:
    document: Document
    score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rank: int = 0


@dataclass
class Span:
    """One timed step inside a request trace (retrieval, tool call, generation...)."""

    name: str
    start_ms: float
    duration_ms: float
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    error: str | None = None


@dataclass
class Trace:
    request_id: str
    query: str
    strategy: Strategy | None = None
    spans: list[Span] = field(default_factory=list)
    total_cost_usd: float = 0.0
    simulated_latency_ms: float = 0.0
    wall_latency_ms: float = 0.0
    created_at: float = field(default_factory=time.time)

    def add_span(self, span: Span) -> None:
        self.spans.append(span)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "query": self.query,
            "strategy": self.strategy.value if self.strategy else None,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "simulated_latency_ms": round(self.simulated_latency_ms, 1),
            "wall_latency_ms": round(self.wall_latency_ms, 2),
            "spans": [
                {
                    "name": s.name,
                    "duration_ms": round(s.duration_ms, 2),
                    "status": s.status,
                    "error": s.error,
                    "attributes": s.attributes,
                }
                for s in self.spans
            ],
        }


@dataclass
class AgentResult:
    request_id: str
    answer: str
    strategy: Strategy
    citations: list[str] = field(default_factory=list)
    retrieved: list[RetrievedDoc] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    trace: Trace | None = None
    # Populated only in simulation/evaluation, where ground truth is known.
    quality: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def new_request_id() -> str:
    return uuid.uuid4().hex[:16]
