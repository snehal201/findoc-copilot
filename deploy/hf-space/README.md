---
title: FinDoc Copilot
emoji: 📊
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
short_description: Bilingual hybrid-search RAG over financial documents
---

# FinDoc Copilot (retrieval-only demo)

Hybrid search (BM25 + multilingual-e5 vectors, Reciprocal Rank Fusion) over financial documents in
German and English, with document and page for every passage.

This public demo shows the retrieved passages only. The full app also writes a cited answer with a
local LLM (Ollama) or the Claude API. Source code and evaluation results:
https://github.com/snehal201/findoc-copilot
