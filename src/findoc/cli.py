"""Command line entry point.

    python -m findoc.cli ingest            # index data/raw + data/sample
    python -m findoc.cli ask "question"    # ask a question
"""
from __future__ import annotations

import argparse
import sys

from .config import settings
from .ingest import build_chunks, find_documents
from .store import IndexStore


def cmd_ingest(args: argparse.Namespace) -> None:
    folders = [settings.raw_dir] + ([] if args.no_sample else [settings.sample_dir])
    paths = find_documents(*folders)
    if not paths:
        sys.exit(f"No documents found in {', '.join(map(str, folders))}")

    print(f"Loading {len(paths)} document(s):")
    for p in paths:
        print(f"  - {p.name}")
    chunks = build_chunks(paths, settings.chunk_size, settings.chunk_overlap)
    print(f"Created {len(chunks)} chunks. Embedding with {settings.embedding_model} ...")
    IndexStore(settings.index_dir).rebuild(chunks)
    print(f"Index written to {settings.index_dir}")


def cmd_ask(args: argparse.Namespace) -> None:
    from .llm import LLMError
    from .rag import RAGPipeline

    rag = RAGPipeline()
    if args.provider:
        rag.set_provider(args.provider)
    filters = {k: v for k, v in {"company": args.company, "year": args.year}.items() if v}
    try:
        answer = rag.ask(args.question, filters=filters or None)
    except LLMError as exc:
        sys.exit(f"Error: {exc}")

    print(f"\n{answer.answer}\n")
    print(f"--- sources ({answer.retrieval_mode}, {answer.model}, {answer.latency_s}s) ---")
    for s in answer.sources:
        mark = "*" if s.cited else " "
        print(f"{mark}[{s.ref}] {s.source} p.{s.page}  (score {s.score})")


def main() -> None:
    parser = argparse.ArgumentParser(prog="findoc")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Build the index from data/raw and data/sample")
    p_ingest.add_argument("--no-sample", action="store_true", help="Skip the fictional sample docs")
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="Ask a question")
    p_ask.add_argument("question")
    p_ask.add_argument("--company")
    p_ask.add_argument("--year")
    p_ask.add_argument("--provider", choices=["ollama", "claude"])
    p_ask.set_defaults(func=cmd_ask)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
