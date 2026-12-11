"""LLM triple extraction per chunk, with validation and evidence filtering.

Design choices that matter for clinical safety:
  * the prompt states the ontology once and forbids outside knowledge,
  * doses/units/frequencies/durations must be copied verbatim,
  * output is validated with pydantic; one repair retry is attempted,
  * any triple whose evidence span is not literally in the chunk is dropped
    (the drop rate is logged),
  * extraction is resumable: completed chunk IDs are read from the JSONL output
    and skipped on rerun; LLM calls are additionally disk-cached.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from pydantic import ValidationError

import config
import llm
from ingest.parse import load_chunks
from kg.schema import ONTOLOGY_JSON, ChunkExtraction, Triple

log = logging.getLogger(__name__)

EXTRACTIONS = config.PROCESSED / "extractions.jsonl"

SYSTEM_PROMPT = """You extract clinical triples from an Indian ICMR Standard Treatment Workflow.
Rules:
1. Extract ONLY what the text explicitly states. No outside medical knowledge, no inference.
2. Copy doses, units, frequencies and durations VERBATIM (e.g. "10 ml of 10% calcium gluconate over 2-5 minutes slow IV").
3. Every triple needs an "evidence" span copied character-for-character from the chunk (<=30 words).
4. Use only these node types and edge types:
{schema}
Return STRICT JSON: {{"triples": [...]}}. If nothing is extractable, return {{"triples": []}}.
Do not add commentary or markdown."""


def _norm(text: str) -> str:
    """Whitespace/case/Punctuation-light normalisation for substring checks."""
    text = text.replace("\u2019", "'").replace("\u2013", "-").replace("\u2212", "-")
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def evidence_in_chunk(evidence: str, chunk_text: str) -> bool:
    """True when ``evidence`` occurs in ``chunk_text`` after whitespace normalisation."""
    ev = _norm(evidence)
    if not ev:
        return False
    return ev in _norm(chunk_text)


def build_messages(chunk: dict) -> list[dict[str, str]]:
    schema = json.dumps(ONTOLOGY_JSON, ensure_ascii=False)
    user = (
        f"DOC: {chunk['doc']} | PAGE: {chunk['page']} | SECTION: {chunk['section']}\n"
        f"CHUNK:\n{chunk['text']}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(schema=schema)},
        {"role": "user", "content": user},
    ]


def filter_triples(triples: list[Triple], chunk: dict) -> tuple[list[Triple], int]:
    """Attach provenance and drop triples whose evidence is not in the chunk."""
    kept: list[Triple] = []
    dropped = 0
    for t in triples:
        if evidence_in_chunk(t.provenance.evidence, chunk["text"]):
            kept.append(t)
        else:
            dropped += 1
    return kept, dropped


def _parse_json(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    return json.loads(raw)


def extract_chunk(chunk: dict) -> tuple[list[Triple], int]:
    """Extract validated triples for one chunk; returns (triples, dropped)."""
    messages = build_messages(chunk)
    raw = llm.chat(messages, model=config.EXTRACT_MODEL, json_mode=True, stage="extract", max_tokens=1400)
    try:
        parsed = _parse_json(raw)
        extraction = ChunkExtraction.model_validate(parsed)
    except (json.JSONDecodeError, ValidationError) as exc:
        log.warning("extraction invalid for %s (%s); retrying once", chunk["chunk_id"], str(exc)[:200])
        repair = messages + [
            {"role": "assistant", "content": raw[:4000]},
            {"role": "user", "content": f"Your JSON failed validation: {str(exc)[:300]}. Return corrected strict JSON only."},
        ]
        raw2 = llm.chat(repair, model=config.EXTRACT_MODEL, json_mode=True, stage="extract", max_tokens=1400)
        try:
            extraction = ChunkExtraction.model_validate(_parse_json(raw2))
        except (json.JSONDecodeError, ValidationError) as exc2:
            log.error("extraction skipped for %s: %s", chunk["chunk_id"], str(exc2)[:300])
            return [], 0

    for t in extraction.triples:
        t.provenance.doc = chunk["doc"]
        t.provenance.page = chunk["page"]
        t.provenance.chunk_id = chunk["chunk_id"]
    return filter_triples(extraction.triples, chunk)


def done_chunk_ids(path: Path = EXTRACTIONS) -> set[str]:
    """Chunk IDs already extracted (resume support)."""
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                done.add(json.loads(line)["chunk_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def run(limit: int | None = None) -> dict[str, int]:
    """Extract triples for all chunks, resuming from existing output."""
    llm.verify_models()
    chunks = load_chunks()
    if limit:
        chunks = chunks[:limit]
    done = done_chunk_ids()
    todo = [c for c in chunks if c["chunk_id"] not in done]
    log.info("chunks=%d done=%d to_extract=%d", len(chunks), len(done), len(todo))

    stats = {"chunks": 0, "triples": 0, "dropped": 0, "skipped": 0}
    EXTRACTIONS.parent.mkdir(parents=True, exist_ok=True)
    with EXTRACTIONS.open("a", encoding="utf-8") as fh:
        for i, chunk in enumerate(todo, 1):
            try:
                triples, dropped = extract_chunk(chunk)
            except llm.DailyQuotaExhausted as exc:
                log.error("daily Groq quota exhausted after %d chunks; progress saved. %s", i - 1, exc)
                break
            except Exception as exc:  # noqa: BLE001 - one bad chunk must not stop the run
                log.error("chunk %s failed: %s", chunk["chunk_id"], exc)
                stats["skipped"] += 1
                continue
            fh.write(json.dumps({
                "chunk_id": chunk["chunk_id"],
                "doc": chunk["doc"],
                "page": chunk["page"],
                "section": chunk["section"],
                "triples": [t.model_dump() for t in triples],
                "dropped": dropped,
            }, ensure_ascii=False) + "\n")
            fh.flush()
            stats["chunks"] += 1
            stats["triples"] += len(triples)
            stats["dropped"] += dropped
            if i % 20 == 0:
                log.info("progress %d/%d triples=%d dropped=%d", i, len(todo), stats["triples"], stats["dropped"])

    total = stats["triples"] + stats["dropped"]
    rate = 100 * stats["dropped"] / total if total else 0.0
    log.info(
        "extracted: chunks=%d triples=%d dropped=%d (evidence drop rate %.1f%%) skipped=%d",
        stats["chunks"], stats["triples"], stats["dropped"], rate, stats["skipped"],
    )
    llm.log_usage_summary()
    return stats


def load_extractions(path: Path = EXTRACTIONS) -> list[dict]:
    """Load all per-chunk extraction records."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run()
