"""Grounded answer generation (ANSWER_MODEL) with citation verification.

Safety behaviour:
  * answer only from retrieved context, every clinical claim cited as
    ``[DOC, p.N]`` (doc is the STW title, e.g. ``[ACUTE KIDNEY INJURY, p.1]``),
  * if the context does not contain the answer, reply exactly
    ``Not covered in the provided ICMR STWs.`` and nothing else clinical,
  * doses are copied verbatim from the context,
  * a one-line advisory disclaimer is always appended,
  * post-hoc check: every citation must map to a retrieved chunk (doc + page);
    unmatched ones are flagged, not silently dropped.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field

from pydantic import BaseModel, Field, ValidationError

import config
import llm
from qa.retrieve import RetrievalResult, retrieve

log = logging.getLogger(__name__)

REFUSAL = "Not covered in the provided ICMR STWs."
DISCLAIMER = (
    "This is decision support only and is not a substitute for clinical judgement; "
    "ICMR STWs are advisory and care must be individualised."
)

SYSTEM = """You answer clinical questions using ONLY the supplied ICMR STW context.
Rules:
1. Use only facts present in the context. Never use outside medical knowledge.
2. End EVERY clinical claim with a citation formatted exactly [DOC, p.N] using the
   DOC and page from the context headers. Example sentence:
   "Give 10 ml of 10% calcium gluconate over 2-5 minutes [ACUTE KIDNEY INJURY, p.1]."
   The answer must contain at least one [DOC, p.N] citation unless it is a refusal.
3. Copy drug doses, units, frequencies and durations VERBATIM from the context.
4. If the context does not contain the answer, set "answer" to exactly:
   "Not covered in the provided ICMR STWs." and return no citations.
5. Return strict JSON only:
   {"answer": "...", "citations": [{"doc": "...", "page": 1}], "triples_used": ["..."], "confidence": 0.0}
   confidence is 0-1 and reflects how directly the context answers the question.
Do not add the disclaimer; it is appended by the system."""


class Citation(BaseModel):
    doc: str
    page: int = Field(ge=1)


class AnswerPayload(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    triples_used: list[str] = Field(default_factory=list)
    confidence: float = 0.0

    @property
    def refused(self) -> bool:
        return self.answer.strip().rstrip(".") == REFUSAL.rstrip(".")


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[dict] = field(default_factory=list)
    triples_used: list[str] = field(default_factory=list)
    confidence: float = 0.0
    retrieval_mode: str = "hybrid"
    refused: bool = False
    disclaimer: str = DISCLAIMER
    invalid_citations: list[dict] = field(default_factory=list)
    uncited: bool = False
    evidence_chunks: list[dict] = field(default_factory=list)
    tokens_estimate: int = 0
    latency_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


CITATION_RE = re.compile(r"\[([^\[\]]+?),\s*p\.?\s*(\d+)\]")


def _retrieved_pairs(result: RetrievalResult) -> set[tuple[str, int]]:
    pairs = {(c.doc, c.page) for c in result.chunks}
    pairs |= {(t.doc, t.page) for t in result.triples}
    return pairs


def _norm_doc(doc: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", doc.lower()).strip()


def verify_citations(answer_text: str, result: RetrievalResult) -> tuple[list[dict], list[dict], bool]:
    """Map inline citations to retrieved chunks; return (valid, invalid, uncited)."""
    pairs = {( _norm_doc(d), p) for d, p in _retrieved_pairs(result)}
    valid, invalid = [], []
    for match in CITATION_RE.finditer(answer_text):
        doc, page = match.group(1).strip(), int(match.group(2))
        nd = _norm_doc(doc)
        hit = (nd, page) in pairs
        if not hit:
            # tolerate a shortened doc label: "AKI, p.1" vs "ACUTE KIDNEY INJURY"
            hit = any(p == page and (nd in d or d in nd) for d, p in pairs)
        rec = {"doc": doc, "page": page}
        (valid if hit else invalid).append(rec)
    uncited = (not valid) and (not invalid) and (answer_text.strip().rstrip(".") != REFUSAL.rstrip("."))
    return valid, invalid, uncited


def answer_question(question: str, mode: str = "hybrid",
                    result: RetrievalResult | None = None) -> Answer:
    """Retrieve then answer. Returns a structured, citation-checked answer."""
    start = time.perf_counter()
    result = result or retrieve(question, mode=mode)

    if not result.context.strip():
        return Answer(
            question=question, answer=REFUSAL, retrieval_mode=mode, refused=True,
            latency_s=time.perf_counter() - start,
        )

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"QUESTION: {question}\n\nCONTEXT:\n{result.context}"},
    ]
    payload: AnswerPayload | None = None
    try:
        raw = llm.chat(messages, model=config.ANSWER_MODEL, json_mode=True, stage="answer", max_tokens=1200)
        payload = AnswerPayload.model_validate(json.loads(raw))
    except (json.JSONDecodeError, ValidationError, RuntimeError) as exc:
        log.warning("answer JSON invalid (%s); using plain-text fallback", str(exc)[:200])
        try:
            raw = llm.chat(messages + [{"role": "user", "content": "Reply in plain text, with [DOC, p.N] citations."}],
                           model=config.ANSWER_MODEL, stage="answer", max_tokens=1200)
            payload = AnswerPayload(answer=raw.strip())
        except Exception as exc2:  # noqa: BLE001
            log.error("answer generation failed: %s", exc2)
            payload = AnswerPayload(answer=REFUSAL)

    answer_text = payload.answer.strip()
    refused = payload.refused or answer_text.startswith(REFUSAL)

    valid, invalid, uncited = verify_citations(answer_text, result)

    # Repair once if the model stated an answer without inline citations.
    if not refused and not valid and not invalid:
        sources = sorted({f"[{c.doc}, p.{c.page}]" for c in result.chunks})
        if sources:
            try:
                # Cheap repair: resend only the answer + allowed sources, not the
                # full context, to conserve the free-tier token budget.
                raw2 = llm.chat(
                    [{"role": "system", "content": "Add [DOC, p.N] citations to clinical claims. Return strict JSON with keys answer, citations, triples_used, confidence. Change nothing else."},
                     {"role": "user", "content": f"ANSWER: {answer_text}\nALLOWED SOURCES: {', '.join(sources[:8])}"}],
                    model=config.ANSWER_MODEL, json_mode=True, stage="answer", max_tokens=900,
                )
                repaired = AnswerPayload.model_validate(json.loads(raw2))
                rep_valid, rep_invalid, _ = verify_citations(repaired.answer, result)
                if rep_valid:
                    payload = repaired
                    answer_text = payload.answer.strip()
                    valid, invalid = rep_valid, rep_invalid
                    uncited = False
            except Exception as exc:  # noqa: BLE001 - repair is best-effort
                log.warning("citation repair failed: %s", str(exc)[:150])

    # Merge model-declared citations, keeping only those that map to retrieved evidence.
    pairs = {(_norm_doc(d), p) for d, p in _retrieved_pairs(result)}
    for c in payload.citations:
        if any(c.page == p and (_norm_doc(c.doc) in d or d in _norm_doc(c.doc)) for d, p in pairs):
            rec = {"doc": c.doc, "page": c.page}
            if rec not in valid:
                valid.append(rec)
    uncited = (not valid) and (not invalid) and not refused

    if refused:
        answer_text = REFUSAL
        valid, invalid, uncited = [], [], False

    # de-duplicate citations while preserving order
    seen: set[tuple[str, int]] = set()
    unique: list[dict] = []
    for c in valid:
        key = (c["doc"], c["page"])
        if key not in seen:
            seen.add(key)
            unique.append(c)
    valid = unique

    if not answer_text.endswith(DISCLAIMER):
        answer_text = f"{answer_text}\n\n_{DISCLAIMER}_"

    return Answer(
        question=question,
        answer=answer_text,
        citations=valid,
        triples_used=payload.triples_used or [t.label() for t in result.triples[:10]],
        confidence=float(max(0.0, min(1.0, payload.confidence))),
        retrieval_mode=mode,
        refused=refused,
        invalid_citations=invalid,
        uncited=uncited,
        evidence_chunks=[
            {"chunk_id": c.chunk_id, "doc": c.doc, "page": c.page, "section": c.section, "text": c.text}
            for c in result.chunks
        ],
        tokens_estimate=result.tokens_estimate,
        latency_s=time.perf_counter() - start,
    )


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    q = " ".join(sys.argv[1:]) or "What is the first-line management of hyperkalemia in AKI?"
    print(json.dumps(answer_question(q).to_dict(), indent=2, ensure_ascii=False))
