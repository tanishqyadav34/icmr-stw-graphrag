"""Ontology validation tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from kg.schema import ChunkExtraction, Triple


def _triple(**over):
    base = {
        "subject": "acute kidney injury",
        "subject_type": "Condition",
        "predicate": "TREATED_WITH",
        "object": "calcium gluconate",
        "object_type": "Drug",
        "provenance": {
            "doc": "ACUTE KIDNEY INJURY", "page": 1, "chunk_id": "aki-p1-c1",
            "evidence": "10 ml of 10% calcium gluconate over 2-5 minutes slow IV",
        },
    }
    base.update(over)
    return base


def test_valid_triple():
    t = Triple.model_validate(_triple())
    assert t.predicate == "TREATED_WITH"
    assert t.provenance.page == 1


def test_evidence_word_limit():
    long_evidence = " ".join(["word"] * 31)
    with pytest.raises(ValidationError):
        Triple.model_validate(_triple(provenance={
            "doc": "D", "page": 1, "chunk_id": "c", "evidence": long_evidence}))


def test_unknown_node_type_rejected():
    with pytest.raises(ValidationError):
        Triple.model_validate(_triple(object_type="RandomThing"))


def test_unknown_predicate_rejected():
    with pytest.raises(ValidationError):
        Triple.model_validate(_triple(predicate="CAUSES"))


def test_llm_cannot_emit_source_chunk():
    with pytest.raises(ValidationError):
        Triple.model_validate(_triple(object_type="SourceChunk"))


def test_flat_evidence_is_wrapped():
    flat = _triple()
    ev = flat.pop("provenance")
    flat["evidence"] = ev["evidence"]  # LLM-style flat field
    t = Triple.model_validate(flat)
    assert t.provenance.evidence == ev["evidence"]


def test_chunk_extraction_parses_list():
    payload = {"triples": [_triple()]}
    ex = ChunkExtraction.model_validate(payload)
    assert len(ex.triples) == 1
