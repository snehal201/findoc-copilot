"""Evaluate retrieval (and optionally answers) on eval/questions.jsonl.

    python eval/run_eval.py                 # retrieval only: vector vs bm25 vs hybrid (no LLM)
    python eval/run_eval.py --answers       # also generate answers with the configured LLM

Retrieval metrics
- hit@k : share of questions where a passage from the expected source + page is in the top k
- MRR   : mean reciprocal rank of the first correct passage

Answer metrics (--answers)
- answer accuracy : answer contains one of the expected key figures / terms
- refusal accuracy: unanswerable questions correctly get the "not found" reply
- citation rate   : answers that cite at least one passage
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from findoc.config import settings  # noqa: E402
from findoc.retriever import Retriever  # noqa: E402
from findoc.store import IndexStore  # noqa: E402

QUESTIONS = ROOT / "eval" / "questions.jsonl"


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def first_correct_rank(hits, q: dict) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if hit.chunk.source == q["source"] and hit.chunk.page in q["pages"]:
            return rank
    return None


def eval_retrieval(store: IndexStore, questions: list[dict], k: int, rerank: bool = False) -> dict:
    answerable = [q for q in questions if q.get("source")]
    if not answerable:
        return {"note": "no questions with an expected source page; retrieval metrics skipped"}
    configs = {
        "vector": dict(mode="vector"),
        "bm25": dict(mode="bm25"),
        "hybrid": dict(mode="hybrid"),
    }
    if rerank:
        configs["hybrid+rerank"] = dict(mode="hybrid", use_reranker=True,
                                        reranker_model=settings.reranker_model)
    results = {}
    for name, cfg in configs.items():
        retriever = Retriever(store, **cfg)
        ranks = [first_correct_rank(retriever.retrieve(q["question"], top_k=k), q) for q in answerable]
        results[name] = {
            f"hit@{k}": round(sum(r is not None for r in ranks) / len(ranks), 3),
            "hit@1": round(sum(r == 1 for r in ranks) / len(ranks), 3),
            "mrr": round(sum(1 / r for r in ranks if r) / len(ranks), 3),
        }
    return results


def eval_answers(questions: list[dict]) -> dict:
    from findoc.rag import RAGPipeline

    rag = RAGPipeline()
    rows, correct, refusals_ok, cited, found = [], 0, 0, 0, 0
    scored = [q for q in questions if q.get("answer_contains")]
    unanswerable = [q for q in questions if q.get("expect_not_found")]
    unscored = [q for q in questions if not q.get("answer_contains") and not q.get("expect_not_found")]

    for q in questions:
        ans = rag.ask(q["question"])
        if q.get("expect_not_found"):
            ok = not ans.found
            refusals_ok += ok
            label = "PASS" if ok else "FAIL"
        elif q.get("answer_contains"):
            ok = any(term in ans.answer for term in q["answer_contains"])
            correct += ok
            label = "PASS" if ok else "FAIL"
        else:  # no gold answer (e.g. Kaggle questions): keep for manual review
            ok = None
            label = "REVIEW"
        if not q.get("expect_not_found"):
            cited += any(s.cited for s in ans.sources)
            found += ans.found
        rows.append({"id": q["id"], "question": q["question"], "ok": ok, "latency_s": ans.latency_s,
                     "answer": ans.answer,
                     "cited_sources": [f"{s.source} p.{s.page}" for s in ans.sources if s.cited]})
        print(f"  {q['id']} {label} ({ans.latency_s}s)")

    answered = len(questions) - len(unanswerable)
    return {
        "model": rag.llm.name,
        "answer_accuracy": round(correct / len(scored), 3) if scored else None,
        "refusal_accuracy": round(refusals_ok / len(unanswerable), 3) if unanswerable else None,
        "citation_rate": round(cited / max(answered, 1), 3),
        "answered_rate": round(found / max(answered, 1), 3),
        "n_unscored_for_review": len(unscored),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true", help="Also evaluate generated answers")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--questions", type=Path, default=QUESTIONS,
                        help="Questions file (default: eval/questions.jsonl)")
    parser.add_argument("--limit", type=int, default=0, help="Only use the first N questions")
    parser.add_argument("--rerank", action="store_true", help="Also evaluate hybrid + cross-encoder reranker")
    args = parser.parse_args()

    store = IndexStore(settings.index_dir)
    if not store.chunks:
        sys.exit("Index is empty. Run `python -m findoc.cli ingest` first.")
    questions = load_questions(args.questions)
    if args.limit:
        questions = questions[: args.limit]

    report = {"questions_file": args.questions.name, "k": args.k, "n_questions": len(questions),
              "retrieval": eval_retrieval(store, questions, args.k, args.rerank)}
    print("\nRetrieval results")
    if "note" in report["retrieval"]:
        print(f"  {report['retrieval']['note']}")
    else:
        print(f"{'mode':<14} {'hit@1':>7} {f'hit@{args.k}':>7} {'MRR':>7}")
        for mode, m in report["retrieval"].items():
            print(f"{mode:<14} {m['hit@1']:>7} {m[f'hit@{args.k}']:>7} {m['mrr']:>7}")

    if args.answers:
        print("\nAnswer evaluation")
        report["answers"] = eval_answers(questions)
        a = report["answers"]
        print(f"answer accuracy {a['answer_accuracy']} | refusal accuracy {a['refusal_accuracy']} | "
              f"citation rate {a['citation_rate']} | answered {a['answered_rate']} | "
              f"to review {a['n_unscored_for_review']} ({a['model']})")

    out = ROOT / "eval" / f"results_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
