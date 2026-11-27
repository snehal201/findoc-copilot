"""Streamlit chat UI.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import streamlit as st

from findoc.config import settings
from findoc.llm import LLMError
from findoc.rag import RAGPipeline

st.set_page_config(page_title="FinDoc Copilot", page_icon="📊", layout="wide")


@st.cache_resource(show_spinner="Loading index and embedding model ...")
def load_pipeline() -> RAGPipeline:
    rag = RAGPipeline()
    _ = rag.store.chunks
    return rag


rag = load_pipeline()
facets = rag.store.facets()

# ---------------- sidebar ----------------
with st.sidebar:
    st.title("📊 FinDoc Copilot")
    st.caption("RAG over annual reports & banking regulation, with page-level citations.")

    provider = st.radio("LLM provider", ["ollama", "claude"],
                        index=0 if settings.llm_provider == "ollama" else 1, horizontal=True)
    mode = st.selectbox("Retrieval", ["hybrid", "vector", "bm25"],
                        index=["hybrid", "vector", "bm25"].index(settings.retrieval_mode))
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

if not rag.store.chunks:
    st.warning("The index is empty. Run `python -m findoc.cli ingest` and reload this page.")
    st.stop()

rag.retriever.mode = mode
if provider not in rag.llm.name:
    rag.set_provider(provider)

# ---------------- chat ----------------
if "history" not in st.session_state:
    st.session_state.history = []

st.header("Ask your financial documents")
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
    with st.expander(f"Sources ({sum(s.cited for s in sources)} cited / {len(sources)} retrieved)"):
        for s in sources:
            badge = "✅ cited" if s.cited else "retrieved"
            st.markdown(f"**[{s.ref}] {s.source}, page {s.page}** · {s.company} {s.year} · "
                        f"score {s.score} · {badge}")
            st.caption(s.text[:600] + ("..." if len(s.text) > 600 else ""))


for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.markdown(turn["answer"].answer)
        render_sources(turn["answer"].sources)

question = st.chat_input("Ask about figures, risks or regulatory requirements ...") or clicked
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner(f"Retrieving ({mode}) and generating with {provider} ..."):
            try:
                filters = {"company": company, "year": year, "doc_type": doc_type}
                answer = rag.ask(question, filters=filters, top_k=top_k)
            except LLMError as exc:
                st.error(str(exc))
                st.stop()
        st.markdown(answer.answer)
        st.caption(f"{answer.model} · {answer.retrieval_mode} · {answer.latency_s}s")
        render_sources(answer.sources)
    st.session_state.history.append({"question": question, "answer": answer})
