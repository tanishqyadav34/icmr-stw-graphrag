"""pdfplumber fallback used when a PyMuPDF page yields no text blocks."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    import pymupdf as fitz

log = logging.getLogger(__name__)


def extract_blocks_pdfplumber(page: "fitz.Page") -> list[tuple[float, float, str]]:
    """Return (y, x, text) blocks for ``page`` using pdfplumber.

    Kept dependency-light and defensive: any failure yields an empty list and the
    caller carries on with PyMuPDF output.
    """
    try:
        import pdfplumber

        pdf = page.parent
        pdf_path = pdf.name
        with pdfplumber.open(pdf_path) as pl:
            pl_page = pl.pages[page.number]
            words = pl_page.extract_words(keep_blank_chars=False, use_text_flow=False)
    except Exception as exc:  # noqa: BLE001 - fallback must never crash ingestion
        log.warning("pdfplumber fallback failed: %s", exc)
        return []

    if not words:
        return []
    # group words into coarse rows (y buckets of ~14pt)
    rows: dict[int, list[dict]] = {}
    for w in words:
        rows.setdefault(int(w["top"] // 14), []).append(w)
    out: list[tuple[float, float, str]] = []
    for key in sorted(rows):
        row = sorted(rows[key], key=lambda w: w["x0"])
        text = " ".join(w["text"] for w in row).strip()
        if text:
            out.append((row[0]["top"], row[0]["x0"], text))
    return out
