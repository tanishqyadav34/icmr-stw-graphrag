"""Hybrid GraphRAG retrieval over the clinical knowledge graph + chunk vectors.

Pipeline:
  a. link entities in the question (one LLM call) and classify intent,
  b. expand 1–2 hops in the graph, filtered by intent-relevant predicates,
  c. vector search over chunks (top-k) for fallback/context,
  d. merge triples, their SUPPORTED_BY chunks and vector chunks, deduplicated
     and capped at ~3,000 tokens to respect Groq's per-minute limits.

Three modes are supported so the evaluator can compare them:
``graph_only``, ``vector_only`` and ``hybrid``.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field

import numpy as np

import config
import llm
from ingest.parse import load_chunks
from kg.schema import INTENT_EDGES
from kg.store import NetworkXGraphStore
from qa import embed

log = logging.getLogger(__name__)

INTENTS = {"treatment", "dosage", "diagnosis", "red_flags", "symptoms", "general"}

LINK_PROMPT = """You analyse a clinician's question about ICMR Standard Treatment Workflows.
Return strict JSON:
{"intent": one of ["treatment","dosage","diagnosis","red_flags","symptoms","general"],
 "entities": [{"name": "canonical clinical term", "type": one of ["Condition","Drug","Investigation","Symptom","Sign","Procedure","RedFlag","CareLevel","PatientGroup","ReferralCriterion","DosageRegimen"]}]}
Extract only explicitly mentioned or strongly implied clinical entities. No commentary."""


@dataclass
class Triple:
    subject: str
    predicate: str
    object: str
    doc: str
    page: int
    chunk_id: str
    evidence: str

    def label(self) -> str:
        return f"{self.subject} --{self.predicate}--> {self.object}"


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc: str
    page: int
    section: str
    text: str
    score: float = 0.0


@dataclass
class RetrievalResult:
    question: str
    mode: str
    intent: str
    entities: list[str] = field(default_factory=list)
    linked_nodes: list[str] = field(default_factory=list)
    triples: list[Triple] = field(default_factory=list)
    chunks: list[RetrievedChunk] = field(default_factory=list)
    context: str = ""
    tokens_estimate: int = 0
    latency_s: float = 0.0


# --- lazily loaded resources --------------------------------------------------
_CHUNKS: list[dict] | None = None
_CHUNK_VECS: np.ndarray | None = None
_STORE: NetworkXGraphStore | None = None


def get_chunks() -> list[dict]:
    global _CHUNKS
    if _CHUNKS is None:
        _CHUNKS = load_chunks()
    return _CHUNKS


def get_chunk_vectors() -> np.ndarray:
    global _CHUNK_VECS
    if _CHUNK_VECS is None:
        chunks = get_chunks()
        _CHUNK_VECS = embed.encode([f"{c['doc']} | {c['section']} | {c['text']}" for c in chunks])
    return _CHUNK_VECS


def get_store() -> NetworkXGraphStore:
    global _STORE
    if _STORE is None:
        store = NetworkXGraphStore()
        if not config.GRAPH_JSON.exists():
            raise FileNotFoundError("data/graph/graph.json missing; run `make graph` first.")
        store.load()
        _STORE = store
    return _STORE


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _label_of(store: NetworkXGraphStore, node: str) -> str:
    return store.node_data(node).get("label", node.split("::", 1)[-1])


def _estimate_tokens(text: str) -> int:
    return len(text) // 4


# --- (a) entity linking + intent ---------------------------------------------
def analyse_question(question: str) -> tuple[str, list[dict]]:
    """One LLM call: return (intent, entity dicts). Falls back to keywords."""
    try:
        raw = llm.chat(
            [{"role": "system", "content": LINK_PROMPT},
             {"role": "user", "content": question}],
            model=config.ANSWER_MODEL, json_mode=True, stage="link", max_tokens=400,
        )
        data = json.loads(raw)
        intent = data.get("intent", "general")
        if intent not in INTENTS:
            intent = "general"
        ents = [e for e in data.get("entities", []) if isinstance(e, dict) and e.get("name")]
        return intent, ents[:10]
    except Exception as exc:  # noqa: BLE001 - linking must degrade gracefully
        log.warning("entity-link LLM failed (%s); using lexical fallback", exc)
        return "general", []


def link_entities(question: str, store: NetworkXGraphStore, entities: list[dict]) -> list[str]:
    """Link question entities to graph node IDs (exact/alias, then embedding)."""
    q_norm = _norm(question)
    labels = [(n, store.node_data(n)) for n in store.all_node_ids()
              if store.node_data(n).get("type") != "SourceChunk"]

    def name_of(n: str, d: dict) -> list[str]:
        names = [_norm(d.get("label", n.split("::", 1)[-1]))]
        names += [_norm(a) for a in d.get("aliases", [])]
        return [x for x in names if x]

    GENERIC = {"iv", "bp", "dm", "k", "na", "usg", "ecg"}

    def mentioned(name: str, text: str) -> bool:
        """Whole-word mention; short clinical abbreviations are allowed."""
        if len(name) < 3 or name in GENERIC:
            return False
        return re.search(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", text) is not None

    linked: list[str] = []
    # 1. exact / alias matches on LLM entities and on the whole question
    for ent in entities:
        e = _norm(ent.get("name", ""))
        if not e:
            continue
        for n, d in labels:
            if any(e == nm or (len(nm) > 4 and nm in e) or (len(e) > 4 and e in nm)
                   or mentioned(nm, e) for nm in name_of(n, d)):
                if n not in linked:
                    linked.append(n)
    for n, d in labels:
        if any(mentioned(nm, q_norm) for nm in name_of(n, d)):
            if n not in linked:
                linked.append(n)

    # 2. embedding similarity fallback
    if not linked and labels:
        vecs = embed.encode([q_norm])
        node_vecs = embed.encode([_label_of(store, n) for n, _ in labels])
        sims = embed.cosine(node_vecs, vecs[0])
        order = np.argsort(-sims)[:5]
        for i in order:
            if sims[i] >= config.ENTITY_LINK_MIN_SIM:
                linked.append(labels[int(i)][0])
    return linked[:6]


# --- (b) graph retrieval ------------------------------------------------------
def graph_retrieve(store: NetworkXGraphStore, linked: list[str], intent: str,
                   max_triples: int = 45) -> list[Triple]:
    """Collect intent-filtered triples around linked nodes (1–2 hops)."""
    allowed = set(INTENT_EDGES.get(intent, INTENT_EDGES["general"])) | {"SUPPORTED_BY"}
    seen: set[tuple[str, str, str, str]] = set()
    out: list[Triple] = []
    for node in linked:
        hops = 2 if node == linked[0] else 1
        for u, pred, v, data in store.neighbours(node, hops=hops):
            if pred not in allowed or pred == "SUPPORTED_BY":
                continue
            if u.startswith("SourceChunk::") or v.startswith("SourceChunk::"):
                continue
            key = (u, pred, v, data.get("chunk_id", ""))
            if key in seen:
                continue
            seen.add(key)
            out.append(Triple(
                subject=_label_of(store, u), predicate=pred, object=_label_of(store, v),
                doc=data.get("doc", "?"), page=int(data.get("page", 1)),
                chunk_id=data.get("chunk_id", ""), evidence=data.get("evidence", ""),
            ))
            if len(out) >= max_triples:
                return out
    return out


# --- (c) vector retrieval -----------------------------------------------------
def vector_retrieve(question: str, k: int | None = None) -> list[RetrievedChunk]:
    """Top-k chunks by embedding cosine similarity."""
    k = k or config.VECTOR_TOP_K
    chunks = get_chunks()
    qv = embed.encode([question])[0]
    sims = embed.cosine(get_chunk_vectors(), qv)
    order = np.argsort(-sims)[:k]
    return [
        RetrievedChunk(
            chunk_id=chunks[int(i)]["chunk_id"], doc=chunks[int(i)]["doc"],
            page=chunks[int(i)]["page"], section=chunks[int(i)]["section"],
            text=chunks[int(i)]["text"], score=float(sims[int(i)]),
        )
        for i in order if sims[int(i)] > 0
    ]


# --- (d) merge + serialise ----------------------------------------------------
def _chunk_from_id(chunk_id: str, score: float = 0.0) -> RetrievedChunk | None:
    for c in get_chunks():
        if c["chunk_id"] == chunk_id:
            return RetrievedChunk(c["chunk_id"], c["doc"], c["page"], c["section"], c["text"], score)
    return None


def build_context(triples: list[Triple], chunks: list[RetrievedChunk],
                  max_tokens: int = config.CONTEXT_MAX_TOKENS) -> tuple[str, int]:
    """Serialise evidence to a token-capped context string."""
    chunk_by_id = {c.chunk_id: c for c in chunks}
    lines: list[str] = []
    used = 0

    if triples:
        lines.append("TRIPLES (provenance in brackets):")
        for t in triples:
            line = f"- [{t.doc}, p.{t.page}] {t.label()} | \"{t.evidence}\""
            cost = _estimate_tokens(line) + 1
            if used + cost > max_tokens * 0.55:
                break
            lines.append(line)
            used += cost

    available = max_tokens - used
    if chunks:
        lines.append("\nSOURCE CHUNKS:")
        for c in chunks:
            block = f"[{c.doc}, p.{c.page}] section={c.section}\n{c.text}"
            cost = _estimate_tokens(block) + 1
            if cost > available:
                continue
            lines.append(block)
            available -= cost
    return "\n".join(lines), used + (max_tokens - available)


def retrieve(question: str, mode: str = "hybrid") -> RetrievalResult:
    """Run retrieval in one of ``graph_only`` / ``vector_only`` / ``hybrid``."""
    start = time.perf_counter()
    if mode not in {"graph_only", "vector_only", "hybrid"}:
        raise ValueError(f"unknown mode {mode!r}")
    store = get_store()

    intent, ents = ("general", []) if mode == "vector_only" else analyse_question(question)
    linked: list[str] = []
    triples: list[Triple] = []
    chunks: list[RetrievedChunk] = []

    if mode in {"graph_only", "hybrid"}:
        linked = link_entities(question, store, ents)
        triples = graph_retrieve(store, linked, intent)

    if mode in {"vector_only", "hybrid"}:
        chunks = vector_retrieve(question)

    if mode == "graph_only":
        # attach the source chunks the triples point at
        seen = set()
        for t in triples:
            if t.chunk_id and t.chunk_id not in seen:
                c = _chunk_from_id(t.chunk_id)
                if c:
                    chunks.append(c)
                    seen.add(t.chunk_id)
        chunks.sort(key=lambda c: -len(c.text))
        chunks = chunks[:5]

    # hybrid: put support chunks of top triples ahead of pure vector hits
    if mode == "hybrid":
        support: list[RetrievedChunk] = []
        seen = {c.chunk_id for c in chunks}
        for t in triples[:12]:
            if t.chunk_id and t.chunk_id not in seen:
                c = _chunk_from_id(t.chunk_id)
                if c:
                    support.append(c)
                    seen.add(t.chunk_id)
        chunks = (support + chunks)[:8]

    context, tokens = build_context(triples, chunks)
    return RetrievalResult(
        question=question, mode=mode, intent=intent,
        entities=[e.get("name", "") for e in ents], linked_nodes=linked,
        triples=triples, chunks=chunks, context=context, tokens_estimate=tokens,
        latency_s=time.perf_counter() - start,
    )
