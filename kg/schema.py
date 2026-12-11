"""Fixed ontology for the clinical knowledge graph.

Every clinical edge carries provenance (doc, page, chunk_id) and a verbatim
evidence span of at most 30 words copied from its source chunk. ``SourceChunk``
nodes are attached programmatically at graph-build time; the LLM never invents
node IDs.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

NodeType = Literal[
    "Condition",
    "Symptom",
    "Sign",
    "Investigation",
    "Drug",
    "DosageRegimen",
    "Procedure",
    "RedFlag",
    "ReferralCriterion",
    "CareLevel",
    "PatientGroup",
    "SourceChunk",
]

EdgeType = Literal[
    "HAS_SYMPTOM",
    "DIAGNOSED_BY",
    "TREATED_WITH",
    "HAS_DOSAGE",
    "FIRST_LINE_FOR",
    "CONTRAINDICATED_IN",
    "HAS_RED_FLAG",
    "REFER_IF",
    "MANAGED_AT",
    "APPLIES_TO",
    "COMPLICATION_OF",
    "SUPPORTED_BY",
]

CLINICAL_NODE_TYPES = set(NodeType.__args__) - {"SourceChunk"}

# Constraints used in prompts and validation.
MAX_EVIDENCE_WORDS = 30
MAX_NAME_CHARS = 120


class Provenance(BaseModel):
    """Where a triple came from. ``evidence`` is verbatim source text."""

    doc: str = Field(min_length=1, max_length=200)
    page: int = Field(ge=1)
    chunk_id: str = Field(min_length=1)
    evidence: str = Field(min_length=3, max_length=600)

    @field_validator("evidence")
    @classmethod
    def _evidence_word_limit(cls, v: str) -> str:
        words = v.split()
        if len(words) > MAX_EVIDENCE_WORDS:
            raise ValueError(f"evidence must be <= {MAX_EVIDENCE_WORDS} words, got {len(words)}")
        return v


class Triple(BaseModel):
    """One clinical assertion (subject -> predicate -> object) with provenance."""

    subject: str = Field(min_length=1, max_length=MAX_NAME_CHARS)
    subject_type: NodeType
    predicate: EdgeType
    object: str = Field(min_length=1, max_length=MAX_NAME_CHARS)
    object_type: NodeType
    provenance: Provenance

    @model_validator(mode="before")
    @classmethod
    def _accept_flat_evidence(cls, data: object) -> object:
        """LLMs tend to emit a flat ``evidence`` field; wrap it as provenance.

        The placeholder doc/page/chunk_id are overwritten by the extractor with
        the real source before any triple is stored.
        """
        if isinstance(data, dict) and "provenance" not in data and "evidence" in data:
            ev = data.pop("evidence")
            return {**data, "provenance": {"doc": "?", "page": 1, "chunk_id": "?", "evidence": ev}}
        return data

    @field_validator("subject", "object")
    @classmethod
    def _strip(cls, v: str) -> str:
        return " ".join(v.split()).strip(" .,;:")

    @field_validator("subject_type", "object_type")
    @classmethod
    def _no_source_chunk_from_llm(cls, v: str) -> str:
        if v == "SourceChunk":
            raise ValueError("LLM may not emit SourceChunk nodes; they are attached by the builder")
        if v not in CLINICAL_NODE_TYPES:
            raise ValueError(f"unknown node type {v!r}")
        return v


class ChunkExtraction(BaseModel):
    """Validated LLM output for a single chunk (JSON mode)."""

    triples: list[Triple] = Field(default_factory=list)

    @field_validator("triples")
    @classmethod
    def _cap(cls, v: list[Triple]) -> list[Triple]:
        return v[:40]


# --- prompt-facing schema -----------------------------------------------------
ONTOLOGY_JSON = {
    "node_types": sorted(CLINICAL_NODE_TYPES),
    "edge_types": list(EdgeType.__args__),
    "triple_format": {
        "subject": "string",
        "subject_type": "one node_type",
        "predicate": "one edge_type",
        "object": "string",
        "object_type": "one node_type",
        "evidence": "verbatim span from the chunk, <=30 words",
    },
}

# Intent -> edge types that retrieval should surface first.
INTENT_EDGES: dict[str, list[str]] = {
    "treatment": ["TREATED_WITH", "FIRST_LINE_FOR", "HAS_DOSAGE", "MANAGED_AT"],
    "dosage": ["HAS_DOSAGE", "TREATED_WITH", "FIRST_LINE_FOR"],
    "diagnosis": ["DIAGNOSED_BY", "HAS_SYMPTOM", "REFER_IF", "HAS_RED_FLAG"],
    "red_flags": ["HAS_RED_FLAG", "REFER_IF", "MANAGED_AT"],
    "symptoms": ["HAS_SYMPTOM", "COMPLICATION_OF", "DIAGNOSED_BY"],
    "general": list(EdgeType.__args__),
}
