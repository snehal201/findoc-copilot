"""Prepare the Kaggle "Enterprise RAG challenge" dataset for FinDoc Copilot.

1. Download and unzip the dataset yourself (Kaggle needs your login), e.g. to
   data/kaggle_enterprise_rag/
2. Run:
       python scripts/prepare_kaggle.py data/kaggle_enterprise_rag
3. Then:
       python -m findoc.cli ingest --no-sample

What it does
- Finds every .md report in the folder (any depth).
- Finds a metadata file (CSV or JSON) that maps file ids (e.g. sha1) to company names,
  and renames reports to <company>_<year>_annual-report.md so the UI filters work.
- Normalises common page-break styles to "--- page N ---" so citations get page numbers.
- Converts a questions file (JSON/CSV with a "text" or "question" field) to
  eval/kaggle_questions.jsonl for evaluation.

The layout of the dataset is not hard-coded: the script prints what it detected so you
can check it.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "raw"
QUESTIONS_OUT = ROOT / "eval" / "kaggle_questions.jsonl"

ID_KEYS = ("sha1", "sha", "id", "file", "filename", "file_name", "doc_id", "document_id")
COMPANY_KEYS = ("company_name", "company", "name", "issuer", "entity")
YEAR_KEYS = ("year", "fiscal_year", "report_year")
QUESTION_KEYS = ("text", "question", "query")

MANIFEST = ".kaggle_prepared.txt"  # lists files written by this script, so re-runs replace them

# (pattern, offset): offset 1 converts zero-based page numbers to normal page numbers
PAGE_PATTERNS = [
    # [ \t]* instead of \s* so a marker never swallows the line break of the next marker
    (re.compile(r"^[ \t]*\{(\d+)\}-{10,}[ \t]*$", re.M), 1),                           # {0}------ (marker-pdf)
    (re.compile(r"^[ \t]*<!--[ \t]*page[ \t]*[:#]?[ \t]*(\d+)[ \t]*-->[ \t]*$", re.I | re.M), 0),  # <!-- page 3 -->
    (re.compile(r"^[ \t]*#{1,6}[ \t]*page[ \t]+(\d+)[ \t]*$", re.I | re.M), 0),         # ## Page 3
    (re.compile(r"^[ \t]*\[page[ \t]+(\d+)\][ \t]*$", re.I | re.M), 0),                 # [Page 3]
]

YEAR_PATTERNS = [
    re.compile(r"\b(20\d{2})\s+annual\s+report\b", re.I),
    re.compile(r"\bannual\s+report\s+(20\d{2})\b", re.I),
    re.compile(r"\b(?:fiscal\s+)?year\s+ended\s+[A-Z][a-z]+\s+\d{1,2},?\s+(20\d{2})\b", re.I),
    re.compile(r"\b(?:30|31)\s+(?:June|December|March|September)\s+(20\d{2})\b", re.I),
]


# ---------------- helpers ----------------
def slug(text: str) -> str:
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE).strip().lower()
    return re.sub(r"[\s_]+", "-", text)[:60] or "unknown"


def read_records(path: Path) -> list[dict]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):  # {"id": {...}} or {"items": [...]}
        lists = [v for v in data.values() if isinstance(v, list)]
        if lists:
            return lists[0]
        return [{"id": k, **v} for k, v in data.items() if isinstance(v, dict)]
    return data if isinstance(data, list) else []


def pick(record: dict, keys: tuple[str, ...]) -> str | None:
    lower = {str(k).lower(): v for k, v in record.items()}
    for key in keys:
        value = lower.get(key)
        if value not in (None, ""):
            return str(value)
    return None


def find_metadata(files: list[Path]) -> tuple[Path | None, dict[str, dict]]:
    """Return the first CSV/JSON whose records have both an id and a company field."""
    for path in files:
        try:
            records = read_records(path)
        except (json.JSONDecodeError, UnicodeDecodeError, csv.Error):
            continue
        if not records or not isinstance(records[0], dict):
            continue
        if pick(records[0], ID_KEYS) and pick(records[0], COMPANY_KEYS):
            mapping = {}
            for r in records:
                rid = pick(r, ID_KEYS)
                if rid:
                    mapping[Path(rid).stem.lower()] = r
            return path, mapping
    return None, {}


def find_questions(files: list[Path], skip: Path | None) -> tuple[Path | None, list[dict]]:
    for path in files:
        if path == skip or "question" not in path.name.lower():
            continue
        try:
            records = read_records(path)
        except (json.JSONDecodeError, UnicodeDecodeError, csv.Error):
            continue
        if records and isinstance(records[0], dict) and pick(records[0], QUESTION_KEYS):
            return path, records
    return None, []


def infer_year(text: str) -> str:
    """Reporting year from the first pages, e.g. '2022 Annual Report' or 'year ended December 31, 2022'."""
    head = text[:20000]
    for pattern in YEAR_PATTERNS:
        match = pattern.search(head)
        if match:
            return match.group(1)
    return "unknown"


def normalise_pages(text: str) -> tuple[str, bool]:
    for pattern, offset in PAGE_PATTERNS:
        if len(pattern.findall(text)) >= 2:
            return pattern.sub(lambda m: f"--- page {int(m.group(1)) + offset} ---", text), True
    if text.count("\f") >= 2:  # form feeds from PDF converters
        pages = text.split("\f")
        return "\n".join(f"--- page {i} ---\n{p}" for i, p in enumerate(pages, start=1)), True
    return text, False


# ---------------- main ----------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="Folder with the unzipped Kaggle dataset")
    parser.add_argument("--limit", type=int, default=0, help="Only prepare the first N reports (0 = all)")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="Output folder for reports")
    parser.add_argument("--questions-out", type=Path, default=QUESTIONS_OUT, help="Output file for questions")
    args = parser.parse_args()
    out_dir, questions_out = args.out.resolve(), args.questions_out.resolve()

    if not args.source.exists():
        sys.exit(f"Folder not found: {args.source}")

    reports = sorted(p for p in args.source.rglob("*.md") if not p.name.lower().startswith("readme"))
    tables = sorted(p for p in args.source.rglob("*") if p.suffix.lower() in {".csv", ".json"})
    if not reports:
        sys.exit("No .md reports found. Is this the unzipped Enterprise RAG dataset?")

    meta_path, metadata = find_metadata(tables)
    q_path, questions = find_questions(tables, meta_path)

    print(f"Reports found      : {len(reports)}")
    print(f"Metadata file      : {meta_path or 'none (file names will be used as company names)'}")
    print(f"Questions file     : {q_path or 'none'}")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / MANIFEST
    if manifest.exists():  # remove reports written by a previous run of this script
        for old in manifest.read_text(encoding="utf-8").split():
            (out_dir / old).unlink(missing_ok=True)

    if args.limit:
        reports = reports[: args.limit]

    used_names: set[str] = set()
    companies: list[str] = []
    with_pages = matched = with_year = 0
    for report in reports:
        record = metadata.get(report.stem.lower(), {})
        matched += bool(record)
        company_name = pick(record, COMPANY_KEYS) or report.stem
        companies.append(company_name)
        raw = report.read_text(encoding="utf-8", errors="replace")

        year = pick(record, YEAR_KEYS) or infer_year(raw)
        year = year if re.fullmatch(r"\d{4}", year) else "unknown"
        with_year += year != "unknown"

        company = slug(company_name)
        name = f"{company}_{year}_annual-report"
        n = 2
        while name in used_names:
            name = f"{company}-{n}_{year}_annual-report"
            n += 1
        used_names.add(name)

        text, has_pages = normalise_pages(raw)
        with_pages += has_pages
        (out_dir / f"{name}.md").write_text(text, encoding="utf-8")

    manifest.write_text("\n".join(f"{n}.md" for n in sorted(used_names)), encoding="utf-8")

    print(f"\nWrote {len(reports)} reports to {out_dir}")
    print(f"  matched to metadata : {matched}/{len(reports)}")
    print(f"  with page numbers   : {with_pages}/{len(reports)}"
          + ("" if with_pages else "  (citations will show page 1; check the markdown page-break style)"))
    print(f"  with reporting year : {with_year}/{len(reports)}")

    if questions:
        # keep only questions about the companies that were prepared
        lowered = [c.lower() for c in companies]
        kept = [q for q in questions
                if any(c in (pick(q, QUESTION_KEYS) or "").lower() for c in lowered)]
        questions_out.parent.mkdir(parents=True, exist_ok=True)
        with questions_out.open("w", encoding="utf-8") as f:
            for i, q in enumerate(kept, start=1):
                row = {"id": f"k{i:03d}", "question": pick(q, QUESTION_KEYS), "kind": pick(q, ("kind", "type")),
                       "source": None, "pages": [], "answer_contains": []}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {len(kept)} of {len(questions)} questions (those about the prepared companies) to "
              f"{questions_out} (no gold answers: review manually)")

    print("\nNext: python -m findoc.cli ingest --no-sample")


if __name__ == "__main__":
    main()
