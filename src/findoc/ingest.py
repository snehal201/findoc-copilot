"""Document loading and chunking.

Supported inputs:
- PDF files (page numbers come from the PDF itself)
- Markdown / text files, split into pages with lines like ``--- page 3 ---``

Metadata is parsed from the filename convention
``<company>_<year>_<doctype>.<ext>``, e.g. ``allianz_2024_annual-report.pdf``.
Files that do not follow the convention still load; missing fields become "unknown".
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}
PAGE_MARKER = re.compile(r"^-{3}\s*page\s+(\d+)\s*-{3}\s*$", re.IGNORECASE | re.MULTILINE)

GERMAN_HINTS = {
    "der", "die", "das", "und", "nicht", "mit", "für", "von", "auf", "ist",
    "eine", "werden", "sind", "zur", "bei", "dem", "des", "sowie", "gemäß",
}
ENGLISH_HINTS = {
    "the", "and", "of", "to", "in", "is", "for", "with", "on", "are",
    "that", "by", "as", "be", "this", "from", "which", "our", "were",
}


@dataclass
class Page:
    text: str
    page: int
    source: str


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    page: int
    company: str
    year: str
    doc_type: str
    language: str

    def metadata(self) -> dict:
        data = asdict(self)
        data.pop("id")
        data.pop("text")
        return data


def detect_language(text: str) -> str:
    """Very small stop-word heuristic: returns 'de' or 'en'."""
    words = re.findall(r"[a-zäöüß]+", text.lower())
    de = sum(w in GERMAN_HINTS for w in words)
    en = sum(w in ENGLISH_HINTS for w in words)
    return "de" if de > en else "en"


def parse_filename(path: Path) -> dict:
    parts = path.stem.split("_")
    company = parts[0].replace("-", " ").title() if parts else "unknown"
    year = parts[1] if len(parts) > 1 and re.fullmatch(r"\d{4}", parts[1]) else "unknown"
    doc_type = parts[2].replace("-", " ") if len(parts) > 2 else "document"
    return {"company": company, "year": year, "doc_type": doc_type}


def load_pdf(path: Path) -> list[Page]:
    import fitz  # PyMuPDF

    pages: list[Page] = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append(Page(text=text, page=i, source=path.name))
    return pages


def load_text(path: Path) -> list[Page]:
    raw = path.read_text(encoding="utf-8")
    markers = list(PAGE_MARKER.finditer(raw))
    if not markers:
        return [Page(text=raw.strip(), page=1, source=path.name)] if raw.strip() else []

    pages: list[Page] = []
    for idx, match in enumerate(markers):
        start = match.end()
        end = markers[idx + 1].start() if idx + 1 < len(markers) else len(raw)
        text = raw[start:end].strip()
        if text:
            pages.append(Page(text=text, page=int(match.group(1)), source=path.name))
    return pages


def load_document(path: Path) -> list[Page]:
    if path.suffix.lower() == ".pdf":
        return load_pdf(path)
    return load_text(path)


def chunk_pages(pages: list[Page], meta: dict, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Chunk] = []
    for page in pages:
        for j, piece in enumerate(splitter.split_text(page.text)):
            piece = piece.strip()
            if len(piece) < 30:  # drop headers/footers and noise
                continue
            digest = hashlib.sha1(f"{page.source}|{page.page}|{j}|{piece}".encode()).hexdigest()[:16]
            chunks.append(
                Chunk(
                    id=digest,
                    text=piece,
                    source=page.source,
                    page=page.page,
                    language=detect_language(piece),
                    **meta,
                )
            )
    return chunks


def find_documents(*folders: Path) -> list[Path]:
    files: list[Path] = []
    for folder in folders:
        if folder.exists():
            files.extend(
                p for p in sorted(folder.iterdir())
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
                and not p.name.lower().startswith("readme")
            )
    return files


def build_chunks(paths: list[Path], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for path in paths:
        pages = load_document(path)
        all_chunks.extend(chunk_pages(pages, parse_filename(path), chunk_size, chunk_overlap))
    return all_chunks
