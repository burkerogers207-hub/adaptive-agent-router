"""Text and system metrics. No LLM judge required for the headline numbers."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

from ..retrieval import tokenize
from ..types import AgentResult


def token_f1(prediction: str, gold: str) -> float:
    pred, ref = Counter(tokenize(prediction)), Counter(tokenize(gold))
    if not pred or not ref:
        return 0.0
    overlap = sum((pred & ref).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(pred.values())
    recall = overlap / sum(ref.values())
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, gold: str) -> float:
    norm = lambda s: " ".join(re.findall(r"[a-z0-9]+", s.lower()))
    return 1.0 if norm(prediction) == norm(gold) else 0.0


def faithfulness(result: AgentResult) -> float | None:
    """Fraction of answer content tokens supported by cited documents.

    Returns None when the strategy retrieved nothing (metric not applicable),
    rather than silently scoring 0/1.
    """
    if not result.retrieved:
        return None
    cited = [r for r in result.retrieved if r.document.doc_id in result.citations]
    if not cited:
        return 0.0
    support: set[str] = set()
    for r in cited:
        support.update(tokenize(r.document.text))
    answer_tokens = [t for t in tokenize(result.answer) if not t.startswith("doc")]
    if not answer_tokens:
        return 0.0
    return sum(1 for t in answer_tokens if t in support) / len(answer_tokens)


def citation_precision(result: AgentResult, relevant_doc_ids: frozenset[str]) -> float | None:
    if not result.citations:
        return None
    return sum(1 for c in result.citations if c in relevant_doc_ids) / len(result.citations)


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.array(values), q)) if values else 0.0
