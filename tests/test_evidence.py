"""Evidence-substring filter and dosage safety tests."""

from __future__ import annotations

import json

import pytest

import config
from kg.extract import evidence_in_chunk, filter_triples
from kg.schema import Triple


CHUNK = {
    "chunk_id": "aki-p1-c6", "doc": "ACUTE KIDNEY INJURY", "page": 1, "section": "TREATMENT",
    "text": "10 ml of 10% calcium gluconate over 2-5 minutes slow IV under ECG monitoring; "
            "Inhaled Salbutamol : 10mg (4 respules of 2.5ml Salbutamol)",
}


def _t(evidence: str, obj: str = "10% calcium gluconate") -> Triple:
    return Triple.model_validate({
        "subject": "hyperkalemia", "subject_type": "Condition",
        "predicate": "TREATED_WITH", "object": obj, "object_type": "Drug",
        "provenance": {"doc": "ACUTE KIDNEY INJURY", "page": 1,
                       "chunk_id": "aki-p1-c6", "evidence": evidence},
    })


def test_exact_evidence_kept():
    kept, dropped = filter_triples([_t("10 ml of 10% calcium gluconate")], CHUNK)
    assert len(kept) == 1 and dropped == 0
    assert kept[0].provenance.chunk_id == "aki-p1-c6"


def test_whitespace_normalised_evidence_kept():
    esp = "10 ml  of 10% calcium\ngluconate over 2-5 minutes"
    assert evidence_in_chunk(esp, CHUNK["text"])
    kept, _ = filter_triples([_t(esp)], CHUNK)
    assert len(kept) == 1


def test_fabricated_evidence_dropped():
    kept, dropped = filter_triples([_t("give 20 ml of 10% calcium gluconate")], CHUNK)
    assert kept == [] and dropped == 1


def test_mixed_batch_counts():
    triples = [
        _t("10 ml of 10% calcium gluconate"),
        _t("completely invented sentence not present"),
        _t("Inhaled Salbutamol : 10mg (4 respules of 2.5ml Salbutamol)"),
    ]
    kept, dropped = filter_triples(triples, CHUNK)
    assert len(kept) == 2 and dropped == 1


def test_every_graph_dosage_is_verbatim_in_its_source_chunk():
    """No hallucinated doses: every dosage node must occur in its source chunk."""
    if not config.GRAPH_JSON.exists() or not config.CHUNKS.exists():
        pytest.skip("graph/chunks not built")
    chunks = {json.loads(l)["chunk_id"]: json.loads(l)["text"]
              for l in config.CHUNKS.open(encoding="utf-8") if l.strip()}
    data = json.loads(config.GRAPH_JSON.read_text(encoding="utf-8"))
    nodes = {n["id"]: n for n in data["nodes"]}
    checked = 0
    for edge in data["edges"]:
        if edge.get("predicate") != "HAS_DOSAGE":
            continue
        obj = nodes.get(edge["target"])
        src = chunks.get(edge.get("chunk_id", ""))
        if not obj or src is None:
            continue
        label = obj.get("label", "")
        assert evidence_in_chunk(label, src), f"dosage {label!r} not verbatim in {edge.get('chunk_id')}"
        checked += 1
    assert checked > 0, "expected at least one HAS_DOSAGE edge in the graph"
