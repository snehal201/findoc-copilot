# FinDoc Copilot

**A bilingual (German / English) RAG assistant for financial reports and banking regulation.**
Analysts, controllers and compliance teams can ask questions about annual reports and regulatory texts.
Every answer cites the document and page it came from.

**Live demo (retrieval only):** [findoc-copilot.streamlit.app](https://findoc-copilot.streamlit.app/)
shows the hybrid search over two fictional sample documents. The full app with LLM answers runs locally (see below).

> "What was the net profit in 2024 compared with 2023?"
> "Wie hoch war die harte Kernkapitalquote Ende 2024?"
> "Who has to approve a loan of EUR 8 million under our credit policy?"

## Why this project

Banks, insurers and finance teams have thousands of pages of reports, policies and regulation
(MaRisk, EBA guidelines, DORA, EU AI Act). Answers must be **traceable**, so the assistant:

- answers **only from the indexed documents** and cites every statement with document and page
- replies "not found" instead of guessing when the documents don't contain the answer
- answers in the language of the question, even when the sources are in the other language
- can run **fully on-premise** with a local LLM (Ollama), so no data leaves the machine

## Architecture

```
PDF / Markdown ──► loader (PyMuPDF) ──► chunking (LangChain splitter, page metadata)
                                              │
                    ┌─────────────────────────┴───────────────────────┐
                    ▼                                                 ▼
          multilingual-e5 embeddings                          BM25 keyword index
          ──► ChromaDB (vector store)                        (exact figures, terms)
                    │                                                 │
                    └──────────► Reciprocal Rank Fusion ◄─────────────┘
                                         │  (optional cross-encoder reranker)
                                         ▼
                         prompt with numbered passages [1]..[n]
                                         │
                       LLM: Ollama (local)  or  Claude (Anthropic API)
                                         │
                                         ▼
                 answer with [n] citations ──► FastAPI  /  Streamlit chat UI
```

| Component | Choice | Why |
|---|---|---|
| Parsing | PyMuPDF | Fast, keeps page numbers for citations |
| Chunking | LangChain `RecursiveCharacterTextSplitter` (1000 / 150 overlap) | Splits at paragraph and sentence boundaries |
| Embeddings | `intfloat/multilingual-e5-small` | German and English in one vector space |
| Vector DB | ChromaDB (persistent, cosine) | Local, metadata filtering |
| Keyword search | BM25 (`rank-bm25`) | Exact matches for figures, ratios and legal terms ("CET1", "§ 25a KWG") |
| Fusion | Reciprocal Rank Fusion (k = 60) | Combines both rankings without tuning score scales |
| Reranker (optional) | multilingual cross-encoder | Higher precision on top-k |
| LLM | Ollama (default) or Claude | Local/free, or highest quality |
| Serving | FastAPI + Streamlit, Docker Compose | API for integration, UI for demo |

## Quick start

```powershell
cd findoc-copilot
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
copy env.template .env

# local LLM (free): install Ollama, then
ollama pull gemma4

# 1. build the index (fictional sample docs + anything in data/raw)
python -m findoc.cli ingest

# 2. ask from the command line
python -m findoc.cli ask "What was Musterbank's net profit in 2024?"

# 3. chat UI
streamlit run app/streamlit_app.py

# 4. REST API  ->  http://localhost:8000/docs
uvicorn findoc.api:app --reload
```

To use Claude instead, set `LLM_PROVIDER=claude` and `ANTHROPIC_API_KEY` in `.env`, or pick it in the UI sidebar.

### Docker

```powershell
docker compose run --rm api python -m findoc.cli ingest
docker compose up
```
UI: http://localhost:8501 · API: http://localhost:8000/docs (Ollama keeps running on the host).

## Using real documents

The two files in `data/sample/` are **fictional** ("Musterbank AG") so the pipeline runs out of the box.

### Option A: Kaggle "Enterprise RAG challenge" dataset (annual reports as markdown)

1. Download the [Enterprise RAG challenge dataset](https://www.kaggle.com/datasets/rrr3try/enterprise-rag-markdown)
   from Kaggle (login required) and unzip it to `data/kaggle_enterprise_rag/`.
2. Convert it to the project's naming convention and extract its questions:
   ```powershell
   python scripts/prepare_kaggle.py data/kaggle_enterprise_rag            # add --limit 10 for a quick first run
   ```
3. Index the reports (without the fictional samples) and evaluate:
   ```powershell
   python -m findoc.cli ingest --no-sample
   python eval/run_eval.py --answers --questions eval/kaggle_questions.jsonl --limit 20
   ```
   The Kaggle questions come without reference answers, so the answers are saved to
   `eval/results_*.json` for manual review.

### Option B: your own PDFs

Add annual reports and regulation to `data/raw/` as described in [data/raw/README.md](data/raw/README.md),
then re-run `ingest`. Use the naming convention `<company>_<year>_<doctype>.pdf` so the company, year and document-type filters work.

## Data sources & licensing

| Source | Use in this project | License / basis |
|---|---|---|
| `data/sample/` (Musterbank AG) | Demo and unit/eval tests | Fictional, written for this project |
| [Enterprise RAG challenge dataset (Kaggle)](https://www.kaggle.com/datasets/rrr3try/enterprise-rag-markdown) | Real annual reports + questions | See the license on the dataset page (listed as Apache 2.0, verify before use) |
| Company annual reports (optional) | Real-world documents | Publicly published by the companies; used for analysis only |
| EU / German regulation (optional) | Regulatory Q&A | Official legal texts |

Downloaded datasets and PDFs are **not** committed to this repository (see `.gitignore`); download them from the original sources.
This project is not affiliated with or endorsed by any company whose public reports are used as examples.

## Evaluation

`eval/questions.jsonl` holds test questions with the expected source page and key figures. One question
can't be answered from the documents, to test that the assistant says "not found" instead of making something up.

```powershell
python eval/run_eval.py            # retrieval: vector vs BM25 vs hybrid (hit@1, hit@5, MRR)
python eval/run_eval.py --answers  # + answer accuracy, refusal accuracy, citation rate
```

Results are saved to `eval/results_<timestamp>.json`. When you add real documents, add questions about them too.

### Results on real annual reports

Gold set: 16 questions with known answers taken from the financial statements of 10 annual reports
from the Kaggle Enterprise RAG dataset (`eval/kaggle_gold.jsonl`; about 7,300 chunks; no company filter, top-6).
A hit means a passage from the page holding the correct figure was retrieved.

```powershell
python eval/run_eval.py --questions eval/kaggle_gold.jsonl -k 6 --rerank
```

| Retrieval | Baseline hit@1 | Baseline hit@6 | Baseline MRR | **Improved hit@1** | **Improved hit@6** | **Improved MRR** |
|---|---|---|---|---|---|---|
| Vector (multilingual-e5) | 0.13 | 0.38 | 0.20 | 0.31 | 0.63 | 0.42 |
| BM25 | 0.19 | 0.44 | 0.27 | 0.13 | 0.69 | 0.31 |
| **Hybrid (RRF)** | 0.19 | 0.44 | 0.29 | **0.56** | **0.69** | **0.63** |
| Hybrid + cross-encoder reranker | – | – | – | 0.50 | 0.75 | 0.57 |

What changed between baseline and improved:
1. **Table-aware chunking.** Markdown tables are kept intact, cleaned of converter padding, and split by rows
   with the header row repeated, so a line item never loses its column headers.
2. **Contextual chunk headers.** Each chunk is embedded and indexed together with
   `company | year | document type | section`, so a question naming the company or statement can match a bare table row.
3. **Finance synonym expansion for BM25.** For example "revenue" also searches "total interest income" and "net interest income".
4. **Stricter grounding prompt.** The model may not build a metric by adding other line items or give one line item under another's name.

Example of the fix (Medallion Financial, a bank, asked for net interest income; LLM: gemma4 via Ollama):
- Baseline: retrieval missed the income statement, and the model added interest income lines and called the result
  "net interest income" (USD 196.6m, **wrong**).
- Improved: USD 160.4m (2022) vs USD 127.8m (2021), citing the income statement on page 71 and noting "in thousands" (**correct**).

The reranker improves hit@6 but lowers hit@1 on this small set, so it stays optional (`USE_RERANKER=true`).
With 16 questions the numbers are indicative, not statistically robust.

## Tests

```powershell
pytest
```
The tests use a fake embedder and fake LLM, so they run in seconds without downloading models.

## Project structure

```
src/findoc/
  config.py      settings from .env
  ingest.py      PDF/Markdown loading, page-aware chunking, metadata, language detection
  store.py       ChromaDB vector index + BM25 index, metadata filters
  retriever.py   vector / bm25 / hybrid (RRF) retrieval + optional reranker
  llm.py         Ollama and Claude providers
  rag.py         prompt, grounded answer, citation tracking
  api.py         FastAPI: /ask, /documents, /health
  cli.py         ingest / ask commands
app/streamlit_app.py   chat UI with filters and source previews
eval/                  test questions + evaluation script
tests/                 pytest unit tests
```

## Roadmap

- [x] Week 1: core RAG, citations, hybrid search, CLI / API / UI, retrieval eval
- [x] Week 2: table-aware chunking, contextual chunk headers, finance synonyms, reranker comparison, gold eval on real reports
- [ ] Next: German regulatory documents (MaRisk), larger gold set, page-level answer check in the eval
- [ ] Week 3: RAGAS evaluation (faithfulness, answer relevance, context recall), LangGraph agent with a calculator tool for YoY growth
- [ ] Later: MLflow tracking, GitHub Actions CI, monitoring
