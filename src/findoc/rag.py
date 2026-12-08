"""RAG pipeline: retrieve -> build cited context -> generate grounded answer."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .config import settings
from .llm import LLM, get_llm
from .retriever import Hit, Retriever
from .store import IndexStore

NOT_FOUND = "I could not find this in the indexed documents."

SYSTEM_PROMPT = f"""You are FinDoc Copilot, an assistant for financial analysts, controllers and
compliance teams. You answer questions about company annual reports and banking regulation.

Rules:
1. Answer ONLY from the numbered context passages. Never use outside knowledge.
2. Cite every factual statement with the passage number in square brackets, e.g. [2].
   Cite multiple passages like [1][3].
3. Copy figures exactly as written in the context, with units and currency. Tables often state
   the unit in a header or caption (e.g. "in thousands", "$m"); mention it when it is given.
4. Only report a metric if the context names it explicitly. NEVER build a metric yourself by adding
   or subtracting other line items, and never give one line item under another item's name
   (e.g. do not present "total interest income" as "net interest income").
   If the exact metric is missing but a closely related one is present, say so plainly:
   "The report does not state X; it reports Y = ... [n]".
5. Only compute growth rates or differences when asked, from figures that are explicitly in the
   context, and show the inputs and the calculation.
6. Watch the column headers: make sure a figure belongs to the requested year and company.
7. If the context does not contain the answer, reply exactly: "{NOT_FOUND}"
   If it contains only part of the answer, give that part and say what is missing.
8. Answer in the language of the question (German or English), even if the sources are in
   the other language. Be concise: short paragraphs or bullet points."""


@dataclass
class Source:
    ref: int
    source: str
    page: int
    company: str
    year: str
    doc_type: str
    score: float
    text: str
    cited: bool = False


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[Source] = field(default_factory=list)
    model: str = ""
    retrieval_mode: str = ""
    latency_s: float = 0.0

    @property
    def found(self) -> bool:
        return NOT_FOUND.lower() not in self.answer.lower()


def format_context(hits: list[Hit]) -> str:
    blocks = []
    for i, hit in enumerate(hits, start=1):
        c = hit.chunk
        section = f" | section: {c.section}" if c.section else ""
        header = f"[{i}] {c.company} | {c.year} | {c.doc_type} | {c.source}, page {c.page}{section}"
        blocks.append(f"{header}\n{c.text}")
    return "\n\n".join(blocks)


def cited_refs(answer: str) -> set[int]:
    return {int(n) for n in re.findall(r"\[(\d+)\]", answer)}


class RAGPipeline:
    def __init__(self, store: IndexStore | None = None, retriever: Retriever | None = None,
                 llm: LLM | None = None):
        self.store = store or IndexStore(settings.index_dir)
        self.retriever = retriever or Retriever(
            self.store,
            mode=settings.retrieval_mode,
            use_reranker=settings.use_reranker,
            reranker_model=settings.reranker_model,
        )
        self._llm = llm

    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = get_llm()
        return self._llm

    def set_provider(self, provider: str) -> None:
        self._llm = get_llm(provider)

    def search(self, question: str, filters: dict | None = None, top_k: int | None = None) -> Answer:
        """Retrieval only, no LLM call: returns the ranked passages as sources."""
        start = time.perf_counter()
        hits = self.retriever.retrieve(question, top_k=top_k or settings.top_k, filters=filters)
        sources = [
            Source(
                ref=i, source=h.chunk.source, page=h.chunk.page, company=h.chunk.company,
                year=h.chunk.year, doc_type=h.chunk.doc_type, score=round(h.score, 4),
                text=h.chunk.text,
            )
            for i, h in enumerate(hits, start=1)
        ]
        return Answer(question, "" if sources else NOT_FOUND, sources, "retrieval-only",
                      self.retriever.mode, round(time.perf_counter() - start, 2))

    def ask(self, question: str, filters: dict | None = None, top_k: int | None = None) -> Answer:
        start = time.perf_counter()
        hits = self.retriever.retrieve(question, top_k=top_k or settings.top_k, filters=filters)

        if not hits:
            return Answer(question, NOT_FOUND, [], self.llm.name, self.retriever.mode,
                          time.perf_counter() - start)

        user_msg = (
            f"Context passages:\n\n{format_context(hits)}\n\n"
            f"Question: {question}\n\nAnswer with citations:"
        )
        text = self.llm.generate(SYSTEM_PROMPT, user_msg)
        refs = cited_refs(text)

        sources = [
            Source(
                ref=i, source=h.chunk.source, page=h.chunk.page, company=h.chunk.company,
                year=h.chunk.year, doc_type=h.chunk.doc_type, score=round(h.score, 4),
                text=h.chunk.text, cited=i in refs,
            )
            for i, h in enumerate(hits, start=1)
        ]
        return Answer(question, text, sources, self.llm.name, self.retriever.mode,
                      round(time.perf_counter() - start, 2))
