"""Retrieval tests with a tiny fake embedder (no model download needed)."""
import math

from findoc.ingest import Chunk
from findoc.rag import NOT_FOUND, RAGPipeline, cited_refs
from findoc.retriever import Retriever, reciprocal_rank_fusion
from findoc.store import IndexStore

VOCAB = ["profit", "dividend", "capital", "loan", "risk", "coal"]


class FakeEmbedder:
    def _vec(self, text):
        t = text.lower()
        v = [float(t.count(w)) for w in VOCAB] + [0.01]
        n = math.sqrt(sum(x * x for x in v))
        return [x / n for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM:
    name = "fake"

    def generate(self, system, user):
        return "Net profit was EUR 412 m [1]."


def make_chunk(i, text, company="Acme", year="2024"):
    return Chunk(id=f"c{i}", text=text, source="acme_2024_report.md", page=i,
                 company=company, year=year, doc_type="report", language="en")


CHUNKS = [
    make_chunk(1, "Net profit rose to EUR 412 million, profit growth was strong."),
    make_chunk(2, "The dividend proposal is EUR 0.85 per share."),
    make_chunk(3, "The CET1 capital ratio was 14.8 percent."),
    make_chunk(4, "Coal companies are excluded from loan origination.", company="Other", year="2023"),
]


def build_store(tmp_path):
    store = IndexStore(tmp_path, embedder=FakeEmbedder())
    store.rebuild(CHUNKS)
    return store


def test_rrf_rewards_agreement():
    a, b, c = CHUNKS[:3]
    fused = reciprocal_rank_fusion([[a, b, c], [b, a, c]])
    assert {fused[0].chunk.id, fused[1].chunk.id} == {"c1", "c2"}
    assert fused[-1].chunk.id == "c3"


def test_all_modes_find_relevant_chunk(tmp_path):
    store = build_store(tmp_path)
    for mode in ("vector", "bm25", "hybrid"):
        hits = Retriever(store, mode=mode).retrieve("dividend per share", top_k=2)
        assert hits[0].chunk.id == "c2", mode


def test_metadata_filters(tmp_path):
    store = build_store(tmp_path)
    for mode in ("vector", "bm25", "hybrid"):
        hits = Retriever(store, mode=mode).retrieve("coal loan", top_k=4, filters={"company": "Acme"})
        assert all(h.chunk.company == "Acme" for h in hits), mode


def test_index_persists(tmp_path):
    build_store(tmp_path)
    reloaded = IndexStore(tmp_path, embedder=FakeEmbedder())
    assert len(reloaded.chunks) == 4
    assert reloaded.facets()["company"] == ["Acme", "Other"]


def test_pipeline_marks_cited_sources(tmp_path):
    store = build_store(tmp_path)
    rag = RAGPipeline(store=store, retriever=Retriever(store, mode="hybrid"), llm=FakeLLM())
    ans = rag.ask("What was the net profit?", top_k=3)
    assert ans.found
    assert [s.cited for s in ans.sources].count(True) == 1
    assert ans.sources[0].cited


def test_empty_index_returns_not_found(tmp_path):
    store = IndexStore(tmp_path, embedder=FakeEmbedder())
    rag = RAGPipeline(store=store, retriever=Retriever(store), llm=FakeLLM())
    assert rag.ask("anything").answer == NOT_FOUND


def test_cited_refs():
    assert cited_refs("A [1] and B [2][3].") == {1, 2, 3}


# ---------- finance synonyms ----------
from findoc.retriever import expand_query  # noqa: E402


def test_expand_query_adds_finance_synonyms():
    q = expand_query("What was the revenue in 2022?")
    assert "net interest income" in q and "umsatzerlöse" in q
    assert expand_query("Who is the CEO?") == "Who is the CEO?"


def test_bm25_finds_bank_line_item_for_revenue_question(tmp_path):
    store = IndexStore(tmp_path, embedder=FakeEmbedder())
    store.rebuild([
        make_chunk(1, "| Net interest income | $ 160,436 | $ 127,826 |"),
        make_chunk(2, "Our employees are our most important asset and we invest in training."),
        make_chunk(3, "The board met eleven times during the year to discuss strategy."),
        make_chunk(4, "Sustainability targets were set for all business units."),
        make_chunk(5, "The auditor issued an unqualified opinion on the financial statements."),
    ])
    hits = Retriever(store, mode="bm25").retrieve("What was the revenue?", top_k=1)
    assert hits and hits[0].chunk.id == "c1"
    plain = Retriever(store, mode="bm25", expand_synonyms=False).retrieve("What was the revenue?", top_k=1)
    assert not plain or plain[0].chunk.id != "c1"  # without synonyms the bank row is missed
