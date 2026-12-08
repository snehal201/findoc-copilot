"""Streamlit chat UI.

    streamlit run app/streamlit_app.py

Set DEMO_MODE=true for the public retrieval-only demo (no LLM calls).
"""
from __future__ import annotations

import streamlit as st

from findoc.config import settings
from findoc.llm import LLMError
from findoc.rag import RAGPipeline

DEMO = settings.demo_mode
REPO_URL = "https://github.com/snehal201/findoc-copilot"

st.set_page_config(page_title="FinDoc Copilot", page_icon="📊", layout="wide")


@st.cache_resource(show_spinner="Loading index and embedding model (first start can take a minute) ...")
def load_pipeline() -> RAGPipeline:
    rag = RAGPipeline()
    if DEMO and not rag.store.chunks:
        # Public demo: index the fictional sample documents on first start.
        from findoc.ingest import build_chunks, find_documents

        paths = find_documents(settings.sample_dir)
        rag.store.rebuild(build_chunks(paths, settings.chunk_size, settings.chunk_overlap))
    _ = rag.store.chunks
    return rag


rag = load_pipeline()
facets = rag.store.facets()

# ---------------- sidebar ----------------
with st.sidebar:
    st.title("📊 FinDoc Copilot")
    st.caption("RAG over annual reports & banking regulation, with page-level citations.")

    if DEMO:
        provider = None
    else:
        provider = st.radio("LLM provider", ["ollama", "claude"],
                            index=0 if settings.llm_provider == "ollama" else 1, horizontal=True)
    mode = st.selectbox("Retrieval", ["hybrid", "vector", "bm25"],
                        index=["hybrid", "vector", "bm25"].index(settings.retrieval_mode),
                        help="hybrid = BM25 + vector search fused with Reciprocal Rank Fusion")
    top_k = st.slider("Passages to retrieve", 2, 12, settings.top_k)

    st.subheader("Filters")
    company = st.selectbox("Company", ["All"] + facets["company"])
    year = st.selectbox("Year", ["All"] + facets["year"])
    doc_type = st.selectbox("Document type", ["All"] + facets["doc_type"])

    st.divider()
    st.caption(f"{len(rag.store.chunks)} chunks from {len(facets['source'])} documents indexed")
    with st.expander("Indexed documents"):
        for src in facets["source"]:
            st.write(f"- {src}")
    st.markdown(f"[Source code on GitHub]({REPO_URL})")

if not rag.store.chunks:
    st.warning("The index is empty. Run `python -m findoc.cli ingest` and reload this page.")
    st.stop()

rag.retriever.mode = mode
if provider and provider not in rag.llm.name:
    rag.set_provider(provider)

# ---------------- chat ----------------
if "history" not in st.session_state:
    st.session_state.history = []

st.header("Ask your financial documents")
if DEMO:
    st.info(
        "**Retrieval-only demo.** This public version shows the passages the hybrid search finds, "
        "with document, page and score. The full app also writes a cited answer with a local LLM "
        f"(Ollama) or the Claude API; see the [README]({REPO_URL}) to run it. "
        "The demo documents are a fictional bank (Musterbank) in German and English."
    )

examples = [
    "What was Musterbank's net profit in 2024 compared with 2023?",
    "Wie hoch war die harte Kernkapitalquote (CET1) Ende 2024?",
    "What are the maximum loan-to-value limits in the credit policy?",
]
cols = st.columns(len(examples))
clicked = None
for col, ex in zip(cols, examples):
    if col.button(ex, use_container_width=True):
        clicked = ex


def render_sources(sources: list) -> None:
    if DEMO:
        if not sources:
            st.write("No matching passages found.")
        for s in sources:
            with st.container(border=True):
                st.markdown(f"**[{s.ref}] {s.source}, page {s.page}** · {s.company} {s.year} · "
                            f"{s.doc_type} · score {s.score}")
                st.markdown(s.text[:1200] + ("..." if len(s.text) > 1200 else ""))
        return
    with st.expander(f"Sources ({sum(s.cited for s in sources)} cited / {len(sources)} retrieved)"):
        for s in sources:
            badge = "✅ cited" if s.cited else "retrieved"
            st.markdown(f"**[{s.ref}] {s.source}, page {s.page}** · {s.company} {s.year} · "
                        f"score {s.score} · {badge}")
            st.caption(s.text[:600] + ("..." if len(s.text) > 600 else ""))


def render_answer(answer) -> None:
    if not DEMO:
        st.markdown(answer.answer)
    render_sources(answer.sources)


for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        render_answer(turn["answer"])

question = st.chat_input("Ask about figures, risks or regulatory requirements ...") or clicked
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        spinner = f"Retrieving ({mode}) ..." if DEMO else f"Retrieving ({mode}) and generating with {provider} ..."
        with st.spinner(spinner):
            filters = {"company": company, "year": year, "doc_type": doc_type}
            try:
                if DEMO:
                    answer = rag.search(question, filters=filters, top_k=top_k)
                else:
                    answer = rag.ask(question, filters=filters, top_k=top_k)
            except LLMError as exc:
                st.error(str(exc))
                st.stop()
        st.caption(f"{answer.model} · {answer.retrieval_mode} · {answer.latency_s}s")
        render_answer(answer)
    st.session_state.history.append({"question": question, "answer": answer})
