"""Parser tests on a synthetic poster-style PDF (no network, no corpus needed)."""

from __future__ import annotations

import pymupdf as fitz

from ingest.parse import _clean_text, _is_heading, _split_heading, _strip_noise, parse_pdf


def test_clean_text_joins_hyphenation():
    assert _clean_text("serum creati-\nnine 0.3 mg/dL") == "serum creatinine 0.3 mg/dL"


def test_heading_detection():
    assert _is_heading("WHEN TO SUSPECT")
    assert not _is_heading("This is a normal sentence")
    assert not _is_heading("ICD-11-GB60")  # ICD codes are not headings


def test_multiline_heading_absorbed():
    heading, rest = _split_heading("RED FLAGS FOR URGENT\nREFERRAL\n• Dialysis\n• Sepsis")
    assert heading == "RED FLAGS FOR URGENT REFERRAL"
    assert "Dialysis" in rest


def test_disclaimer_lines_stripped():
    block = "TREATMENT\n• Give oxygen\nThis STW has been prepared by national experts"
    assert "prepared by national experts" not in _strip_noise(block)
    assert "Give oxygen" in _strip_noise(block)


def _make_pdf(path):
    doc = fitz.open()
    page = doc.new_page(width=600, height=1200)
    page.insert_text((30, 60), "Standard Treatment Workflow (STW)\nACUTE TEST CONDITION",
                     fontsize=14)
    page.insert_text((30, 120), "ICD-11-XX01", fontsize=10)
    page.insert_text((30, 180), "WHEN TO SUSPECT\n• Fever\n• Cough", fontsize=11)
    page.insert_text((30, 320), "TREATMENT\n• Give 10 ml of 10% calcium gluconate slow IV",
                     fontsize=11)
    page.insert_text((30, 1100), "This STW has been prepared by national experts", fontsize=8)
    doc.save(str(path))
    doc.close()


def test_parse_pdf_sections_and_metadata(tmp_path):
    pdf = tmp_path / "test_stw.pdf"
    _make_pdf(pdf)
    chunks = parse_pdf(pdf)
    assert chunks, "expected at least one chunk"
    assert all(c.page == 1 for c in chunks)
    sections = {c.section for c in chunks}
    assert "TREATMENT" in sections
    assert chunks[0].icd == "ICD-11-XX01"
    joined = " ".join(c.text for c in chunks)
    assert "calcium gluconate" in joined
    assert "prepared by national experts" not in joined  # disclaimer stripped
