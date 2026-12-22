"""Query/context feature extraction for the contextual bandit.

Features must be computable *before* routing (cheap signals only) plus,
optionally, retrieval-confidence statistics from a lightweight probe search.
The probe is the key trick: we run retrieval once for feature extraction and
reuse the results if a RAG arm is chosen, so probing is not wasted work.
"""
from __future__ import annotations

import math
import re

import numpy as np

from .retrieval import tokenize
from .types import RetrievedDoc

FEATURE_NAMES = [
    "bias",
    "log_len",
    "has_number",
    "has_math_operator",
    "question_word",
    "asks_citation",
    "asks_calculation",
    "asks_comparison",
    "entity_density",
    "retrieval_top_score",
    "retrieval_score_gap",
    "retrieval_coverage",
    "difficulty_proxy",
]

_MATH = re.compile(r"\d\s*[*+/x-]\s*\d|calculate|compute|exactly|how much is", re.I)
_CITE = re.compile(r"cite|source|knowledge base|according to|document", re.I)
_COMPARE = re.compile(r"compare|difference|versus|vs\.?|trade-?off", re.I)
_QWORD = re.compile(r"^(what|why|how|when|where|which|who)\b", re.I)


def extract_features(query: str, probe: list[RetrievedDoc] | None = None) -> np.ndarray:
    tokens = tokenize(query)
    words = query.split()
    numbers = sum(1 for w in words if any(ch.isdigit() for ch in w))
    entities = sum(1 for w in words[1:] if w[:1].isupper())
    top = probe[0].score if probe else 0.0
    gap = (probe[0].score - probe[1].score) if probe and len(probe) > 1 else 0.0
    coverage = 0.0
    if probe and tokens:
        doc_tokens = set(tokenize(probe[0].document.text))
        coverage = len(set(tokens) & doc_tokens) / len(set(tokens))

    length_norm = min(math.log1p(len(words)) / math.log(60), 1.0)
    difficulty_proxy = float(np.clip(
        0.35 * length_norm
        + 0.25 * bool(_COMPARE.search(query))
        + 0.20 * min(entities / 4, 1.0)
        + 0.20 * (1.0 - coverage if probe else 0.5),
        0.0, 1.0,
    ))
    return np.array([
        1.0,
        length_norm,
        1.0 if numbers else 0.0,
        1.0 if _MATH.search(query) else 0.0,
        1.0 if _QWORD.search(query.strip()) else 0.0,
        1.0 if _CITE.search(query) else 0.0,
        1.0 if re.search(r"calculate|compute|exactly", query, re.I) else 0.0,
        1.0 if _COMPARE.search(query) else 0.0,
        min(entities / max(len(words), 1) * 3, 1.0),
        float(np.clip(top / 2.0, 0.0, 1.0)),
        float(np.clip(gap, 0.0, 1.0)),
        float(coverage),
        difficulty_proxy,
    ], dtype=float)


def feature_dict(query: str, probe: list[RetrievedDoc] | None = None) -> dict[str, float]:
    return dict(zip(FEATURE_NAMES, extract_features(query, probe).tolist()))
