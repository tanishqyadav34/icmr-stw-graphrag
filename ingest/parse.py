"""PDF -> section-aware chunks for ICMR Standard Treatment Workflows.

STW PDFs are single tall "poster" pages made of text boxes. We recover reading
order (top-to-bottom, left-to-right in y-bands), detect ALL-CAPS section
headings embedded in boxes, drop the repeated legal disclaimer / citation
footer, and emit ~400-token chunks that remember their section.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

import pymupdf as fitz

import config
from ingest.pdf_fallback import extract_blocks_pdfplumber

log = logging.getLogger(__name__)

ICD_RE = re.compile(r"\bICD[-\s]?1[01][-\s.:]?[A-Z0-9]{2,7}(?:[.\-][A-Z0-9]{1,4})*\b", re.I)

# Repeated header/footer boilerplate that must never be retrieved or extracted.
NOISE_PATTERNS = [
    r"standard treatment workflow \(stw\)",
    r"department of health research",
    r"ministry of health and family welfare",
    r"government of india",
    r"indian council of medical research",
    r"this stw has been prepared",
    r"for educational and informational purposes",
    r"not a substitute for clinical judgement",
    r"all rights reserved",
    r"^\s*(july|january|february|march|april|may|june|august|september|october|november|december)\s+\d{4}\s*$",
    r"^\s*reference[s]?\s*$",
    r"^\s*abbreviation[s]?\s*$",
]
NOISE_RE = re.compile("|".join(NOISE_PATTERNS), re.I)

DROPPED_SECTIONS = {"reference", "references", "abbreviations", "abbreviation"}


@dataclass
class Chunk:
    chunk_id: str
    doc: str
    page: int
    section: str
    text: str
    icd: str = ""


def _clean_text(text: str) -> str:
    """Normalise ligatures, hyphenation breaks and whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\ufb01", "fi").replace("\ufb02", "fl")
    text = text.replace("\u00ad", "")
    # join words hyphenated across a line break: "creati-\nnine" -> "creatinine"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def _is_heading(line: str) -> bool:
    if ICD_RE.fullmatch(line.strip().rstrip(".")):
        return False
    letters = [c for c in line if c.isalpha()]
    if len(letters) < 3 or len(line) > 90:
        return False
    upper = sum(1 for c in letters if c.isupper()) / len(letters)
    return upper > 0.85


def _blocks_with_order(page: fitz.Page) -> list[tuple[float, float, str]]:
    """Return (y, x, text) blocks sorted into a readable order."""
    blocks: list[tuple[float, float, str]] = []
    for b in page.get_text("blocks"):
        x0, y0, _x1, _y1, text, _bno, btype = b
        if btype != 0:  # skip images
            continue
        cleaned = _clean_text(text)
        if cleaned:
            blocks.append((float(y0), float(x0), cleaned))
    if not blocks:  # scanned/odd page: pdfplumber fallback
        blocks = extract_blocks_pdfplumber(page)
    # y-band then x: posters are laid out in rows of boxes
    blocks.sort(key=lambda t: (int(t[0] // 30), t[1], t[0]))
    return blocks


def _tokens(text: str) -> int:
    # cheap conservative estimate (~1 token per 0.75 words)
    return int(len(text.split()) / 0.75)


def _split_heading(block: str) -> tuple[str | None, str]:
    """Split a block whose first line may be an ALL-CAPS heading."""
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if not lines:
        return None, ""
    if _is_heading(lines[0]):
        heading_parts = [lines[0]]
        i = 1
        # multi-line headings: "RED FLAGS FOR URGENT" + "REFERRAL"
        while i < len(lines) and _is_heading(lines[i]) and len(lines[i].split()) <= 4:
            heading_parts.append(lines[i])
            i += 1
        heading = " ".join(heading_parts).rstrip(":").strip()
        rest = " ".join(lines[i:]).strip()
        return heading, rest
    return None, " ".join(lines).strip()


def _strip_noise(block: str) -> str:
    kept = [ln for ln in block.splitlines() if not NOISE_RE.search(ln)]
    return "\n".join(kept).strip()


def _doc_title(doc: fitz.Document, path: Path) -> str:
    meta_title = (doc.metadata or {}).get("title", "") or ""
    meta_title = _clean_text(meta_title)
    meta_title = re.sub(
        r"^(icmr\s+)?standard treatment workflows?\s*\(stw\)\s*", "", meta_title, flags=re.I
    ).strip()
    meta_title = re.sub(
        r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:january|february|march|april|may|june|july|august|"
        r"september|october|november|december)\b",
        "", meta_title, flags=re.I,
    )
    meta_title = re.sub(r"[\s_\-]+(?:final|updated|new|revised)\s*$", "", meta_title, flags=re.I)
    meta_title = re.sub(r"\s+", " ", meta_title).strip(" _-")
    if meta_title and len(meta_title) > 3:
        return meta_title.upper()
    return re.sub(r"[-_]+", " ", path.stem).strip().upper()


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def parse_pdf(path: Path) -> list[Chunk]:
    """Parse one STW PDF into chunks."""
    doc = fitz.open(path)
    title = _doc_title(doc, path)
    slug = _slug(title)
    chunks: list[Chunk] = []
    counter = 0

    for pno in range(doc.page_count):
        page = doc[pno]
        page_text = _clean_text(page.get_text())
        icd_match = ICD_RE.search(page_text) or ICD_RE.search(title)
        icd = icd_match.group(0) if icd_match else ""

        blocks = _blocks_with_order(page)
        section = "GENERAL"
        buffer: list[str] = []
        buffer_tokens = 0

        def flush() -> None:
            nonlocal buffer, buffer_tokens, counter
            text = " ".join(buffer).strip()
            if len(text) < 40:
                buffer, buffer_tokens = [], 0
                return
            chunks.append(Chunk(
                chunk_id=f"{slug}-p{pno + 1}-c{counter}",
                doc=title, page=pno + 1, section=section, text=text, icd=icd,
            ))
            counter += 1
            # small overlap: keep the tail words of the previous chunk
            words = text.split()
            overlap = words[-config.CHUNK_OVERLAP_TOKENS:]
            buffer = [" ".join(overlap)] if overlap else []
            buffer_tokens = _tokens(buffer[0]) if buffer else 0

        for _y, _x, raw in blocks:
            block = _strip_noise(raw)
            if not block:
                continue
            heading, rest = _split_heading(block)
            if heading and heading.lower() in DROPPED_SECTIONS:
                flush()
                section = heading
                continue
            if heading:
                flush()
                section = heading
            body = rest or block
            if not body:
                continue
            body_tokens = _tokens(body)
            if buffer_tokens + body_tokens > config.CHUNK_MAX_TOKENS and buffer:
                flush()
            buffer.append(body)
            buffer_tokens += body_tokens
        flush()

    # drop empty / reference-only chunks
    chunks = [c for c in chunks if c.section.lower() not in DROPPED_SECTIONS and len(c.text) >= 40]
    doc.close()
    return chunks


def parse_all(raw_dir: Path | None = None, out_path: Path | None = None) -> list[Chunk]:
    """Parse every PDF in ``raw_dir`` and write ``chunks.jsonl``."""
    raw_dir = raw_dir or config.RAW
    out_path = out_path or config.CHUNKS
    pdfs = sorted(raw_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs in {raw_dir}; run `make data` first.")

    all_chunks: list[Chunk] = []
    for pdf in pdfs:
        try:
            got = parse_pdf(pdf)
        except Exception as exc:  # noqa: BLE001
            log.exception("failed to parse %s: %s", pdf.name, exc)
            continue
        log.info("%-55s %3d chunks  icd=%s", pdf.name, len(got), got[0].icd if got else "-")
        all_chunks.extend(got)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for c in all_chunks:
            fh.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    log.info("wrote %d chunks -> %s", len(all_chunks), out_path)
    return all_chunks


def load_chunks(path: Path | None = None) -> list[dict]:
    """Load chunks.jsonl into a list of dicts."""
    path = path or config.CHUNKS
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parse_all()
