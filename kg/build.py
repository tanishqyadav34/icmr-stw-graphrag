"""Entity normalisation + graph build.

Steps:
  1. load validated triples from ``data/processed/extractions.jsonl``,
  2. normalise entity surfaces (lowercase, whitespace, synonym map),
  3. merge same-type duplicates whose embedding cosine > config.MERGE_SIM,
  4. add clinical nodes + provenance-bearing edges + SUPPORTED_BY -> SourceChunk,
  5. persist graph.json / graph.graphml and a pyvis view per condition,
  6. print node/edge statistics per type and the conditions covered.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import config
from kg.extract import evidence_in_chunk, load_extractions
from kg.store import NetworkXGraphStore
from qa import embed

log = logging.getLogger(__name__)

SYNONYMS = {
    "htn": "hypertension",
    "high blood pressure": "hypertension",
    "uti": "urinary tract infection",
    "aki": "acute kidney injury",
    "ckd": "chronic kidney disease",
    "pph": "postpartum haemorrhage",
    "copd": "chronic obstructive pulmonary disease",
    "t2dm": "type 2 diabetes mellitus",
    "dm": "diabetes mellitus",
    "sob": "shortness of breath",
    "bp": "blood pressure",
    "na": "sodium",
    "k": "potassium",
    "usg": "ultrasonography",
    "ecg": "electrocardiography",
    "iv": "intravenous",
    "preg": "pregnant woman",
}

STOP_SURFACES = {"", "?", "none", "n/a", "not stated", "not mentioned"}

# Section labels / fragments that the extractor sometimes mistypes as Condition.
NON_CONDITION_LABELS = {
    "diagnosis", "symptoms", "signs", "management", "treatment", "ask", "examine",
    "do", "facility", "investigations", "eat", "d", "refer", "general", "differential",
    "pathway", "score", "grade", "severity", "follow up", "referral", "therapy",
}
NOISY_PREFIXES = ("if ", "when ", "as ", "and ", "or ", "only ", "most ", "eg ", "e.g",
                  "unless ", "consider ", "a ", "an ", "the ")


def is_noisy_condition(label: str) -> bool:
    """Reject sentence fragments and measurements mistyped as Condition nodes."""
    if label in NON_CONDITION_LABELS:
        return True
    if len(label) > 70 or label.endswith("?"):
        return True
    if any(tok in label for tok in (">", "<", "=", " and/or ", ";")):
        return True
    return label.startswith(NOISY_PREFIXES)


def normalise_surface(surface: str) -> str:
    """Lowercase, collapse whitespace, strip punctuation and map synonyms."""
    s = re.sub(r"\s+", " ", surface).strip().lower()
    s = s.strip(" .,;:()[]\"'")
    s = SYNONYMS.get(s, s)
    return s


def canonical_id(node_type: str, canonical: str) -> str:
    return f"{node_type}::{canonical}"


def _cluster_surfaces(surfaces: list[str], threshold: float) -> dict[str, str]:
    """Greedy embedding clustering; returns surface -> cluster representative."""
    if len(surfaces) <= 1:
        return {s: s for s in surfaces}
    vecs = embed.encode(surfaces)
    reps: list[int] = []
    assign: dict[str, str] = {}
    for i, surf in enumerate(surfaces):
        best, best_sim = None, -1.0
        for j in reps:
            sim = float(np.dot(vecs[i], vecs[j]))
            if sim > best_sim:
                best, best_sim = j, sim
        if best is not None and best_sim >= threshold:
            assign[surf] = surfaces[best]
        else:
            reps.append(i)
            assign[surf] = surf
    return assign


def build_store(path_in: Path | None = None) -> NetworkXGraphStore:
    """Build and return the populated graph store."""
    records = load_extractions(path_in or config.PROCESSED / "extractions.jsonl")
    if not records:
        raise RuntimeError("No extractions found; run `make graph` after extraction.")

    # Collect triples + surface frequency per node type.
    triples: list[dict] = []
    for rec in records:
        for t in rec.get("triples", []):
            subj = normalise_surface(t["subject"])
            obj = normalise_surface(t["object"])
            # Dosage nodes must be verbatim substrings of their source chunk.
            # LLMs often normalise doses ("5mg/2.5ml 6-8 hourly"), so fall back
            # to the verbatim evidence span when the cleaned form is not present.
            prov0 = t.get("provenance") or {}
            if t["subject_type"] == "DosageRegimen":
                ev = prov0.get("evidence", "")
                if ev and not evidence_in_chunk(subj, ev):
                    subj = normalise_surface(ev)
            if t["object_type"] == "DosageRegimen":
                ev = prov0.get("evidence", "")
                if ev and not evidence_in_chunk(obj, ev):
                    obj = normalise_surface(ev)
            if subj in STOP_SURFACES or obj in STOP_SURFACES:
                continue
            if t["subject_type"] == "Condition" and is_noisy_condition(subj):
                continue
            if t["object_type"] == "Condition" and is_noisy_condition(obj):
                continue
            prov = t.get("provenance") or {}
            triples.append({
                "subject": subj,
                "subject_type": t["subject_type"],
                "predicate": t["predicate"],
                "object": obj,
                "object_type": t["object_type"],
                "doc": prov.get("doc", rec.get("doc", "?")),
                "page": int(prov.get("page", rec.get("page", 1))),
                "chunk_id": prov.get("chunk_id", rec["chunk_id"]),
                "evidence": prov.get("evidence", ""),
            })

    mentions: dict[str, Counter] = defaultdict(Counter)
    for t in triples:
        mentions[t["subject_type"]][t["subject"]] += 1
        mentions[t["object_type"]][t["object"]] += 1

    # Merge duplicates within each node type via embeddings.
    surface_to_canonical: dict[tuple[str, str], str] = {}
    canonical_label: dict[tuple[str, str], str] = {}
    for ntype, counter in mentions.items():
        surfaces = sorted(counter)
        if ntype == "DosageRegimen":
            assign = {s: s for s in surfaces}
        else:
            assign = _cluster_surfaces(surfaces, config.MERGE_SIM)
        cluster_counts: Counter = Counter()
        for s in surfaces:
            cluster_counts[assign[s]] += counter[s]
        for s, cluster in assign.items():
            surface_to_canonical[(ntype, s)] = cluster
        for cluster, count in cluster_counts.items():
            canonical_label[(ntype, cluster)] = cluster
        merged = len(surfaces) - len(cluster_counts)
        if merged:
            log.info("%s: merged %d duplicate surface forms", ntype, merged)

    store = NetworkXGraphStore()
    aliases: dict[str, set[str]] = defaultdict(set)

    def node_id(ntype: str, surface: str) -> str:
        canon = surface_to_canonical[(ntype, surface)]
        aliases[canonical_id(ntype, canon)].add(surface)
        return canonical_id(ntype, canon)

    chunk_texts = {}
    for t in triples:
        s_id = node_id(t["subject_type"], t["subject"])
        o_id = node_id(t["object_type"], t["object"])
        store.add_node(s_id, type=t["subject_type"], label=surface_to_canonical[(t["subject_type"], t["subject"])])
        store.add_node(o_id, type=t["object_type"], label=surface_to_canonical[(t["object_type"], t["object"])])
        store.add_edge(
            s_id, t["predicate"], o_id,
            doc=t["doc"], page=t["page"], chunk_id=t["chunk_id"], evidence=t["evidence"],
        )
        # provenance: clinical edge -> SourceChunk
        sc_id = f"SourceChunk::{t['chunk_id']}"
        store.add_node(sc_id, type="SourceChunk", label=t["chunk_id"], doc=t["doc"], page=t["page"])
        store.add_edge(s_id, "SUPPORTED_BY", sc_id, chunk_id=t["chunk_id"], doc=t["doc"], page=t["page"])
        chunk_texts[t["chunk_id"]] = True

    for nid, al in aliases.items():
        if store.g.has_node(nid):
            store.g.nodes[nid]["aliases"] = sorted(al - {store.g.nodes[nid]["label"]})

    stats = store.stats()
    log.info("graph: %d nodes, %d edges", stats["nodes"], stats["edges"])
    for k, v in stats["nodes_by_type"].items():
        log.info("  node %-20s %d", k, v)
    for k, v in stats["edges_by_predicate"].items():
        log.info("  edge %-20s %d", k, v)
    log.info("conditions (%d): %s%s", len(stats["conditions"]),
             ", ".join(stats["conditions"][:15]), " ..." if len(stats["conditions"]) > 15 else "")
    return store


def render_viz(store: NetworkXGraphStore) -> int:
    """Write one pyvis HTML per condition to data/graph/viz/."""
    from pyvis.network import Network

    config.VIZ_DIR.mkdir(parents=True, exist_ok=True)
    conditions = store.nodes_by_type("Condition")
    # Only substantive conditions get a view (no single-mined-phrase pages).
    conditions = [c for c in conditions
                  if store.g.degree(c) >= 2 or store.node_data(c).get("label") in {
                      "acute kidney injury", "chronic kidney disease", "asthma",
                      "chronic obstructive pulmonary disease", "hypertension",
                      "postpartum haemorrhage", "ante-natal management of normal pregnancy",
                  }]
    written = 0
    for cond in conditions:
        sub_nodes = {cond}
        try:
            triples = store.neighbours(cond, hops=1)
        except Exception:  # pragma: no cover
            triples = []
        for u, _, v, _ in triples:
            sub_nodes.add(u)
            sub_nodes.add(v)
        net = Network(height="650px", width="100%", directed=True, notebook=False, cdn_resources="in_line")
        colours = {
            "Condition": "#e45756", "Drug": "#4c78a8", "DosageRegimen": "#72b7b2",
            "Investigation": "#f58518", "Symptom": "#54a24b", "Sign": "#54a24b",
            "RedFlag": "#b279a2", "ReferralCriterion": "#b279a2", "CareLevel": "#9d755d",
            "Procedure": "#8c6d31", "PatientGroup": "#bab0ac", "SourceChunk": "#dcdcdc",
        }
        for n in sub_nodes:
            if n not in store.g:
                continue
            d = store.g.nodes[n]
            if d.get("type") == "SourceChunk":
                continue
            net.add_node(n, label=d.get("label", n), title=d.get("type", ""), color=colours.get(d.get("type"), "#999"))
        for u, v, d in store.g.edges(data=True):
            if u in sub_nodes and v in sub_nodes and not v.startswith("SourceChunk::"):
                net.add_edge(u, v, title=d.get("predicate", ""))
        safe = re.sub(r"[^a-z0-9]+", "-", cond.split("::")[-1]).strip("-")
        try:
            html = net.generate_html(notebook=False)
            (config.VIZ_DIR / f"{safe}.html").write_text(html, encoding="utf-8")
            written += 1
        except Exception as exc:  # noqa: BLE001 - viz must never break the build
            log.warning("viz failed for %s: %s", cond, exc)
    log.info("wrote %d condition views to %s", written, config.VIZ_DIR)
    return written


def main() -> None:
    store = build_store()
    store.save()
    log.info("saved %s and %s", config.GRAPH_JSON, config.GRAPH_GRAPHML)
    render_viz(store)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
