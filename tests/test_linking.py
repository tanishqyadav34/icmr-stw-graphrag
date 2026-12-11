"""Entity linking tests against a hand-built graph (no LLM, no embeddings needed)."""

from __future__ import annotations

from kg.store import NetworkXGraphStore
from qa.retrieve import link_entities


def _store() -> NetworkXGraphStore:
    s = NetworkXGraphStore()
    s.add_node("Condition::acute kidney injury", type="Condition",
               label="acute kidney injury", aliases=["aki"])
    s.add_node("Drug::calcium gluconate", type="Drug",
               label="calcium gluconate", aliases=[])
    s.add_node("Condition::postpartum haemorrhage", type="Condition",
               label="postpartum haemorrhage", aliases=["pph"])
    s.add_node("Drug::misoprostol", type="Drug", label="misoprostol", aliases=[])
    s.add_edge("Condition::acute kidney injury", "TREATED_WITH", "Drug::calcium gluconate",
               doc="ACUTE KIDNEY INJURY", page=1, chunk_id="c1", evidence="calcium gluconate")
    return s


def test_exact_label_match():
    linked = link_entities("What drug treats acute kidney injury?", _store(), [])
    assert "Condition::acute kidney injury" in linked


def test_alias_match():
    linked = link_entities("How is AKI managed?", _store(), [])
    assert "Condition::acute kidney injury" in linked


def test_abbreviation_pph():
    linked = link_entities("First-line drug for PPH?", _store(), [])
    assert "Condition::postpartum haemorrhage" in linked


def test_llm_entity_match():
    linked = link_entities("dose?", _store(), [{"name": "misoprostol", "type": "Drug"}])
    assert "Drug::misoprostol" in linked


def test_unrelated_question_links_nothing_exact():
    linked = link_entities("What is the capital of France?", _store(), [])
    # no exact/alias substring hit; similarity fallback may return nothing or a weak node
    assert "Condition::acute kidney injury" not in linked
