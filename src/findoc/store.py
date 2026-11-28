"""Index storage: Chroma for dense vectors, BM25 for keyword search.

Chunks are also saved to ``chunks.jsonl`` so the BM25 index can be rebuilt on load
and so the app can list which documents are indexed.
"""
from __future__ import annotations

import json
import re
from functools import cached_property
from pathlib import Path
from typing import Protocol

from rank_bm25 import BM25Okapi

from .ingest import Chunk

COLLECTION = "findoc"
TOKEN_RE = re.compile(r"[a-zA-ZäöüÄÖÜß0-9]+(?:[.,][0-9]+)?")


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class E5Embedder:
    """Multilingual E5 embeddings (German + English).

    E5 models expect a "passage: " / "query: " prefix.
    """

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.uses_prefix = "e5" in model_name.lower()

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=len(texts) > 64)
        return vectors.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.uses_prefix:
            texts = [f"passage: {t}" for t in texts]
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([f"query: {text}" if self.uses_prefix else text])[0]


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def matches(meta: dict, filters: dict | None) -> bool:
    if not filters:
        return True
    return all(str(meta.get(k)) == str(v) for k, v in filters.items() if v not in (None, "", "All"))


def chroma_where(filters: dict | None) -> dict | None:
    clauses = [{k: str(v)} for k, v in (filters or {}).items() if v not in (None, "", "All")]
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class IndexStore:
    def __init__(self, index_dir: Path, embedder: Embedder | None = None):
        self.index_dir = index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_path = index_dir / "chunks.jsonl"
        self._embedder = embedder
        self._chunks: list[Chunk] | None = None
        self._bm25: BM25Okapi | None = None

    # ---------- lazy resources ----------
    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            from .config import settings

            self._embedder = E5Embedder(settings.embedding_model)
        return self._embedder

    @cached_property
    def collection(self):
        import chromadb

        client = chromadb.PersistentClient(path=str(self.index_dir / "chroma"))
        return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    @property
    def chunks(self) -> list[Chunk]:
        if self._chunks is None:
            self._chunks = []
            if self.chunks_path.exists():
                with self.chunks_path.open(encoding="utf-8") as f:
                    self._chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
        return self._chunks

    @property
    def bm25(self) -> BM25Okapi | None:
        if self._bm25 is None and self.chunks:
            self._bm25 = BM25Okapi([tokenize(c.search_text) for c in self.chunks])
        return self._bm25

    # ---------- write ----------
    def rebuild(self, chunks: list[Chunk], batch_size: int = 64) -> None:
        """Replace the whole index with ``chunks``."""
        import chromadb

        client = chromadb.PersistentClient(path=str(self.index_dir / "chroma"))
        try:
            client.delete_collection(COLLECTION)
        except Exception:  # collection did not exist yet
            pass
        self.__dict__.pop("collection", None)
        collection = self.collection

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            collection.add(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[c.metadata() for c in batch],
                embeddings=self.embedder.embed_documents([c.search_text for c in batch]),
            )

        with self.chunks_path.open("w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c.__dict__, ensure_ascii=False) + "\n")
        self._chunks = list(chunks)
        self._bm25 = None

    # ---------- read ----------
    def vector_search(self, query: str, k: int, filters: dict | None = None) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        by_id = {c.id: c for c in self.chunks}
        result = self.collection.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=min(k, len(self.chunks)),
            where=chroma_where(filters),
        )
        hits = []
        for cid, dist in zip(result["ids"][0], result["distances"][0]):
            if cid in by_id:
                hits.append((by_id[cid], 1.0 - float(dist)))
        return hits

    def bm25_search(self, query: str, k: int, filters: dict | None = None) -> list[tuple[Chunk, float]]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        hits = []
        for i in ranked:
            if scores[i] <= 0:
                break
            if matches(self.chunks[i].metadata(), filters):
                hits.append((self.chunks[i], float(scores[i])))
            if len(hits) >= k:
                break
        return hits

    def facets(self) -> dict[str, list[str]]:
        """Distinct values for UI filters."""
        out: dict[str, set[str]] = {"company": set(), "year": set(), "doc_type": set(), "source": set()}
        for c in self.chunks:
            for key in out:
                out[key].add(str(getattr(c, key)))
        return {k: sorted(v) for k, v in out.items()}
