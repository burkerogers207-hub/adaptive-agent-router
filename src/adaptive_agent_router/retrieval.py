"""Hybrid retrieval implemented from scratch: BM25 + TF-IDF cosine + RRF fusion.

Why from scratch instead of a vector DB: the interesting engineering here is
the fusion/reranking behaviour and its interaction with routing (retrieval
confidence is a bandit feature). The index interface is deliberately small so
FAISS/pgvector can replace the TF-IDF leg later.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

from .types import Document, RetrievedDoc

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be by for from how in is it of on or that the to was what when where which who why with".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


class HybridRetriever:
    """BM25 (lexical) + TF-IDF cosine (vector) fused with reciprocal rank fusion."""

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75):
        if not documents:
            raise ValueError("corpus must not be empty")
        self.documents = documents
        self.k1, self.b = k1, b
        self._tokens = [tokenize(f"{d.title} {d.text}") for d in documents]
        self._doc_len = np.array([len(t) for t in self._tokens], dtype=float)
        self._avg_len = float(self._doc_len.mean()) or 1.0

        df: Counter[str] = Counter()
        for toks in self._tokens:
            df.update(set(toks))
        n = len(documents)
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self._tf = [Counter(toks) for toks in self._tokens]

        # Inverted index for BM25 candidate generation.
        self._postings: dict[str, list[int]] = defaultdict(list)
        for i, toks in enumerate(self._tokens):
            for t in set(toks):
                self._postings[t].append(i)

        # TF-IDF matrix (L2-normalised rows) for cosine similarity.
        self._vocab = {t: i for i, t in enumerate(sorted(df))}
        matrix = np.zeros((n, len(self._vocab)), dtype=np.float32)
        for i, tf in enumerate(self._tf):
            for t, c in tf.items():
                matrix[i, self._vocab[t]] = (1 + math.log(c)) * self._idf[t]
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        self._tfidf = matrix / np.maximum(norms, 1e-9)

    # -- scoring legs ------------------------------------------------------
    def _bm25_scores(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(len(self.documents))
        for t in set(query_tokens):
            idf = self._idf.get(t)
            if idf is None:
                continue
            for i in self._postings[t]:
                tf = self._tf[i][t]
                denom = tf + self.k1 * (1 - self.b + self.b * self._doc_len[i] / self._avg_len)
                scores[i] += idf * tf * (self.k1 + 1) / denom
        return scores

    def _vector_scores(self, query_tokens: list[str]) -> np.ndarray:
        q = np.zeros(len(self._vocab), dtype=np.float32)
        for t, c in Counter(query_tokens).items():
            if t in self._vocab:
                q[self._vocab[t]] = (1 + math.log(c)) * self._idf[t]
        norm = np.linalg.norm(q)
        if norm == 0:
            return np.zeros(len(self.documents))
        return self._tfidf @ (q / norm)

    # -- public API --------------------------------------------------------
    def search(self, query: str, top_k: int = 5, rrf_k: int = 60) -> list[RetrievedDoc]:
        """Return top-k docs by RRF-fused score, then reranked."""
        tokens = tokenize(query)
        if not tokens:
            return []
        bm25 = self._bm25_scores(tokens)
        vec = self._vector_scores(tokens)
        fused = self._rrf(bm25, rrf_k) + self._rrf(vec, rrf_k)
        order = np.argsort(-fused)[: max(top_k * 3, top_k)]
        candidates = [
            RetrievedDoc(self.documents[i], float(fused[i]), float(bm25[i]), float(vec[i]))
            for i in order if fused[i] > 0
        ]
        ranked = self._rerank(query, tokens, candidates)[:top_k]
        for rank, doc in enumerate(ranked, start=1):
            doc.rank = rank
        return ranked

    @staticmethod
    def _rrf(scores: np.ndarray, k: int) -> np.ndarray:
        order = np.argsort(-scores)
        ranks = np.empty(len(scores))
        ranks[order] = np.arange(1, len(scores) + 1)
        # Zero-score docs get no fusion credit.
        return np.where(scores > 0, 1.0 / (k + ranks), 0.0)

    def _rerank(self, query: str, tokens: list[str], candidates: list[RetrievedDoc]) -> list[RetrievedDoc]:
        """Lightweight cross-feature reranker.

        Features: exact title phrase match, query-term coverage in the doc,
        and the fused retrieval score. In production this slot is where a
        cross-encoder would go; the interface is the same.
        """
        qset = set(tokens)
        qnorm = " ".join(tokens)
        for cand in candidates:
            doc_tokens = set(tokenize(f"{cand.document.title} {cand.document.text}"))
            coverage = len(qset & doc_tokens) / max(len(qset), 1)
            title_hit = 1.0 if qnorm and qnorm in cand.document.title.lower() else 0.0
            cand.score = cand.score * 100 + 0.35 * coverage + 0.25 * title_hit
        return sorted(candidates, key=lambda c: -c.score)
