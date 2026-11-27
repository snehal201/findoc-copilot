"""FastAPI backend.

    uvicorn findoc.api:app --reload
"""
from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .llm import LLMError
from .rag import RAGPipeline

app = FastAPI(title="FinDoc Copilot API", version=__version__,
              description="RAG over financial reports and banking regulation, with citations.")
pipeline = RAGPipeline()


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, examples=["What was the net profit in 2024?"])
    company: str | None = None
    year: str | None = None
    doc_type: str | None = None
    top_k: int | None = Field(None, ge=1, le=20)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks_indexed": len(pipeline.store.chunks),
            "retrieval_mode": pipeline.retriever.mode}


@app.get("/documents")
def documents() -> dict:
    return pipeline.store.facets()


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    if not pipeline.store.chunks:
        raise HTTPException(409, "Index is empty. Run `python -m findoc.cli ingest` first.")
    filters = {"company": req.company, "year": req.year, "doc_type": req.doc_type}
    try:
        answer = pipeline.ask(req.question, filters=filters, top_k=req.top_k)
    except LLMError as exc:
        raise HTTPException(503, str(exc)) from exc
    result = asdict(answer)
    result["found"] = answer.found
    return result
