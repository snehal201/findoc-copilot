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
    section: str = ""   # nearest heading above the chunk
    kind: str = "text"  # "text" or "table"

    def metadata(self) -> dict:
        data = asdict(self)
        data.pop("id")
        data.pop("text")
        return data

    @property
    def context(self) -> str:
        """Short header prepended for embedding and BM25 ("contextual chunk header"),
        so a question naming the company or statement can match a bare table row."""
        parts = [self.company, self.year if self.year != "unknown" else "", self.doc_type, self.section]
        return " | ".join(p for p in parts if p)

    @property
    def search_text(self) -> str:
        return f"{self.context}\n{self.text}"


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


HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.+?)\s*$")
TABLE_SEPARATOR_RE = re.compile(r"^\|?[\s:|-]+\|?$")


def clean_heading(line: str) -> str:
    text = HEADING_RE.match(line).group(1)
    return re.sub(r"[*_`]+", "", text).strip()[:120]


def clean_table_row(row: str) -> str:
    """Remove the padding and markup that PDF-to-markdown converters leave in tables."""
    row = row.replace("<br>", " ").replace("\\$", "$")
    row = re.sub(r"[ \t]{2,}", " ", row)
    row = re.sub(r"\|\s*(?=\|)", "|", row)  # collapse empty cells "|   |" -> "||"
    return row.strip()


def split_blocks(text: str) -> list[tuple[str, list[str]]]:
    """Split page text into ("text", lines) and ("table", lines) blocks, in order."""
    blocks: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        kind = "table" if line.lstrip().startswith("|") else "text"
        if blocks and blocks[-1][0] == kind:
            blocks[-1][1].append(line)
        else:
            blocks.append((kind, [line]))
    return blocks


def chunk_table(lines: list[str], max_chars: int) -> list[str]:
    """Keep table rows together; when a table is too long, split it by rows and repeat
    the header row in every piece so each piece still knows its columns."""
    rows = [clean_table_row(r) for r in lines if r.strip()]
    rows = [r for r in rows if r.strip("| ")]
    if not rows:
        return []
    header: list[str] = []
    if len(rows) > 1 and TABLE_SEPARATOR_RE.match(rows[1]):
        header, rows = rows[:2], rows[2:]
    elif rows:
        header, rows = rows[:1], rows[1:]

    pieces, current = [], list(header)
    size = sum(len(r) + 1 for r in current)
    for row in rows:
        if size + len(row) > max_chars and len(current) > len(header):
            pieces.append("\n".join(current))
            current, size = list(header), sum(len(r) + 1 for r in header)
        current.append(row)
        size += len(row) + 1
    if len(current) > len(header) or not pieces:
        pieces.append("\n".join(current))
    return pieces


def chunk_pages(pages: list[Page], meta: dict, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Page-aware chunking: prose goes through a recursive splitter, tables are kept
    intact (or split by rows with the header repeated), and every chunk remembers the
    nearest heading so it can be given a contextual header."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Chunk] = []
    section = ""  # carried across pages: a statement often continues on the next page

    def add(piece: str, page: Page, j: int, kind: str) -> None:
        piece = piece.strip()
        if len(piece) < 30:  # drop headers/footers and noise
            return
        digest = hashlib.sha1(f"{page.source}|{page.page}|{j}|{piece}".encode()).hexdigest()[:16]
        chunks.append(Chunk(id=digest, text=piece, source=page.source, page=page.page,
                            language=detect_language(piece), section=section, kind=kind, **meta))

    for page in pages:
        j = 0
        for kind, lines in split_blocks(page.text):
            if kind == "table":
                for piece in chunk_table(lines, max_chars=int(chunk_size * 1.5)):
                    add(piece, page, j, "table")
                    j += 1
                continue
            # prose: split at headings so each piece gets the right section
            buffer: list[str] = []
            for line in lines + ["# <end>"]:
                if HEADING_RE.match(line):
                    for piece in splitter.split_text("\n".join(buffer)):
                        add(piece, page, j, "text")
                        j += 1
                    buffer = []
                    if line != "# <end>":
                        section = clean_heading(line)
                        buffer.append(line)
                else:
                    buffer.append(line)
    return chunks


def find_documents(*folders: Path) -> list[Path]:
    files: list[Path] = []
    for folder in folders:
        if folder.exists():
            files.extend(
                p for p in sorted(folder.iterdir())
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
                and not p.name.lower().startswith(("readme", "."))
            )
    return files


def build_chunks(paths: list[Path], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for path in paths:
        pages = load_document(path)
        all_chunks.extend(chunk_pages(pages, parse_filename(path), chunk_size, chunk_overlap))
    return all_chunks
