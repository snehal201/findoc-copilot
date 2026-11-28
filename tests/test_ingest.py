from pathlib import Path

from findoc.ingest import chunk_pages, detect_language, load_text, parse_filename


def test_parse_filename_convention():
    meta = parse_filename(Path("deutsche-bank_2024_annual-report.pdf"))
    assert meta == {"company": "Deutsche Bank", "year": "2024", "doc_type": "annual report"}


def test_parse_filename_fallback():
    meta = parse_filename(Path("report.pdf"))
    assert meta["year"] == "unknown"


def test_detect_language():
    assert detect_language("Die harte Kernkapitalquote lag bei 14,8 % und damit über der Anforderung.") == "de"
    assert detect_language("The net profit of the bank increased to EUR 412 million in 2024.") == "en"


def test_load_text_splits_page_markers(tmp_path):
    f = tmp_path / "acme_2024_report.md"
    f.write_text("disclaimer\n--- page 1 ---\nFirst page text\n--- page 2 ---\nSecond page", encoding="utf-8")
    pages = load_text(f)
    assert [p.page for p in pages] == [1, 2]
    assert pages[1].text == "Second page"


def test_chunks_keep_page_and_metadata(tmp_path):
    f = tmp_path / "acme_2024_report.md"
    body = " ".join(["The bank reported strong results this year."] * 60)
    f.write_text(f"--- page 7 ---\n{body}", encoding="utf-8")
    chunks = chunk_pages(load_text(f), parse_filename(f), chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(c.page == 7 and c.company == "Acme" and c.year == "2024" for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


# ---------- table-aware chunking ----------
from findoc.ingest import chunk_table, clean_table_row  # noqa: E402

TABLE_PAGE = r"""# CONSOLIDATED STATEMENTS OF OPERATIONS

Some introduction text that explains the statement in a few words for the reader.

| (in thousands)        |      2022     |     2021      |
|-----------------------|---------------|---------------|
| Total interest income |  \$ 196,621  |  \$ 158,966  |
| Net interest income   |  \$ 160,436  |  \$ 127,826  |
"""


def test_clean_table_row_removes_padding_and_markup():
    assert clean_table_row(r"| Net interest income   |  \$ 160,436<br>  |") == "| Net interest income | $ 160,436 |"


def test_tables_stay_intact_with_section(tmp_path):
    f = tmp_path / "bank_2022_annual-report.md"
    f.write_text("--- page 39 ---\n" + TABLE_PAGE, encoding="utf-8")
    chunks = chunk_pages(load_text(f), parse_filename(f), chunk_size=1000, chunk_overlap=100)
    tables = [c for c in chunks if c.kind == "table"]
    assert len(tables) == 1
    t = tables[0]
    assert "Net interest income | $ 160,436" in t.text and "(in thousands)" in t.text
    assert t.section == "CONSOLIDATED STATEMENTS OF OPERATIONS"
    assert t.page == 39
    assert t.search_text.startswith("Bank | 2022 | annual report | CONSOLIDATED STATEMENTS")


def test_long_tables_repeat_header_in_every_piece():
    lines = ["| Item | 2022 | 2021 |", "|---|---|---|"] + [f"| Line {i} | {i},000 | {i},500 |" for i in range(60)]
    pieces = chunk_table(lines, max_chars=300)
    assert len(pieces) > 1
    assert all(p.startswith("| Item | 2022 | 2021 |") for p in pieces)
    assert sum(p.count("| Line ") for p in pieces) == 60


def test_section_carries_over_to_next_page(tmp_path):
    f = tmp_path / "acme_2022_report.md"
    body = "Text " * 20
    f.write_text(f"--- page 1 ---\n# Balance Sheet\n{body}\n--- page 2 ---\n{body}", encoding="utf-8")
    chunks = chunk_pages(load_text(f), parse_filename(f), chunk_size=1000, chunk_overlap=100)
    assert [c.section for c in chunks if c.page == 2] == ["Balance Sheet"]
