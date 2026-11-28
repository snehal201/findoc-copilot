"""Retrieval strategies: vector, BM25, hybrid (Reciprocal Rank Fusion) + optional reranker."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .ingest import Chunk
from .store import IndexStore

RRF_K = 60  # standard constant from Cormack et al. (2009)

# Financial statements use different names for the same concept (banks report
# "net interest income", not "revenue"). Expanding the BM25 query with these terms
# lets keyword search find the line item whatever the company calls it.
FINANCE_SYNONYMS: dict[str, list[str]] = {
    "revenue": ["revenues", "total revenue", "net revenue", "sales", "turnover",
                "total interest income", "net interest income", "umsatz", "umsatzerlöse"],
    "net income": ["net profit", "net earnings", "profit for the year", "net loss",
                   "jahresüberschuss", "konzernergebnis"],
    "net profit": ["net income", "net earnings", "profit for the year", "jahresüberschuss"],
    "net loss": ["net income", "loss for the year", "net loss for the year"],
    "total assets": ["balance sheet total", "bilanzsumme"],
    "equity": ["total equity", "shareholders equity", "stockholders equity", "eigenkapital"],
    "operating cash flow": ["net cash provided by operating activities",
                            "net cash from operating activities", "cash flows from operating activities"],
    "cash from operations": ["net cash provided by operating activities", "operating activities"],
    "eps": ["earnings per share", "basic earnings per share", "loss per share"],
    "earnings per share": ["eps", "basic", "diluted"],
    "employees": ["headcount", "full-time equivalents", "fte", "mitarbeiter", "beschäftigte"],
    "cet1": ["common equity tier 1", "harte kernkapitalquote"],
    "kernkapitalquote": ["cet1", "common equity tier 1"],
}


def expand_query(query: str) -> str:
    """Append synonyms of financial terms found in the query (used for BM25 only)."""
    q = query.lower()
    extra = [s for term, syns in FINANCE_SYNONYMS.items()
             if re.search(rf"\b{re.escape(term)}\b", q) for s in syns]
    return f"{query} {' '.join(extra)}" if extra else query


@dataclass
class Hit:
    chunk: Chunk
    score: float


def reciprocal_rank_fusion(rankings: list[list[Chunk]], k: int = RRF_K) -> list[Hit]:
    """Fuse several ranked lists: score = sum(1 / (k + rank))."""
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rank)
            by_id[chunk.id] = chunk
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [Hit(by_id[cid], scores[cid]) for cid in ordered]


class Retriever:
    def __init__(self, store: IndexStore, mode: str = "hybrid", use_reranker: bool = False,
                 reranker_model: str | None = None, candidates: int = 20,
                 expand_synonyms: bool = True):
        if mode not in {"vector", "bm25", "hybrid"}:
            raise ValueError(f"Unknown retrieval mode: {mode}")
        self.store = store
        self.mode = mode
        self.use_reranker = use_reranker
        self.reranker_model = reranker_model
        self.candidates = candidates
        self.expand_synonyms = expand_synonyms
        self._reranker = None

    def _bm25_query(self, query: str) -> str:
        return expand_query(query) if self.expand_synonyms else query

    def _rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(self.reranker_model)
        scores = self._reranker.predict([(query, h.chunk.search_text) for h in hits])
        reranked = [Hit(h.chunk, float(s)) for h, s in zip(hits, scores)]
        return sorted(reranked, key=lambda h: h.score, reverse=True)

    def retrieve(self, query: str, top_k: int = 6, filters: dict | None = None) -> list[Hit]:
        n = max(self.candidates, top_k)
        if self.mode == "vector":
            hits = [Hit(c, s) for c, s in self.store.vector_search(query, n, filters)]
        elif self.mode == "bm25":
            hits = [Hit(c, s) for c, s in self.store.bm25_search(self._bm25_query(query), n, filters)]
        else:
            dense = [c for c, _ in self.store.vector_search(query, n, filters)]
            sparse = [c for c, _ in self.store.bm25_search(self._bm25_query(query), n, filters)]
            hits = reciprocal_rank_fusion([dense, sparse])

        if self.use_reranker and hits:
            hits = self._rerank(query, hits[:n])
        return hits[:top_k]
