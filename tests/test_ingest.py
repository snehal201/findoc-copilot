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
