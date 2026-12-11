"""Graph storage behind a small interface so NetworkX can be swapped for Neo4j.

The pipeline only needs: build from triples, persist, load, neighbours and
triple serialisation. ``NetworkXGraphStore`` implements that today; a Neo4j
store would implement the same methods using the Cypher in
``docs/neo4j_schema.cypher``.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterable

import networkx as nx

import config

log = logging.getLogger(__name__)


class GraphStore(ABC):
    """Storage-agnostic clinical graph interface."""

    @abstractmethod
    def add_edge(self, subject: str, predicate: str, obj: str, **attrs: Any) -> None:
        ...

    @abstractmethod
    def neighbours(self, node: str, hops: int = 1) -> list[tuple[str, str, str, dict]]:
        """Return (subject, predicate, object, attrs) triples up to ``hops`` away."""

    @abstractmethod
    def nodes_by_type(self, node_type: str) -> list[str]:
        ...

    @abstractmethod
    def save(self, path: Path | None = None) -> None:
        ...

    @abstractmethod
    def load(self, path: Path | None = None) -> None:
        ...

    @abstractmethod
    def stats(self) -> dict[str, Any]:
        ...


class NetworkXGraphStore(GraphStore):
    """In-memory MultiDiGraph persisted to JSON + GraphML."""

    def __init__(self) -> None:
        self.g = nx.MultiDiGraph()

    # --- construction ------------------------------------------------------
    def add_node(self, node_id: str, **attrs: Any) -> None:
        if self.g.has_node(node_id):
            self.g.nodes[node_id].update({k: v for k, v in attrs.items() if v})
        else:
            self.g.add_node(node_id, **attrs)

    def add_edge(self, subject: str, predicate: str, obj: str, **attrs: Any) -> None:
        key = attrs.get("chunk_id") or attrs.get("evidence", "")[:40] or predicate
        self.g.add_edge(subject, obj, key=f"{predicate}::{key}", predicate=predicate, **attrs)

    # --- query -------------------------------------------------------------
    def neighbours(self, node: str, hops: int = 1) -> list[tuple[str, str, str, dict]]:
        if not self.g.has_node(node):
            return []
        seen = {node}
        frontier = {node}
        out: list[tuple[str, str, str, dict]] = []
        for _ in range(max(1, hops)):
            nxt: set[str] = set()
            for n in frontier:
                for u, v, data in self.g.out_edges(n, data=True):
                    out.append((u, data.get("predicate", ""), v, data))
                    nxt.add(v)
                for u, v, data in self.g.in_edges(n, data=True):
                    out.append((u, data.get("predicate", ""), v, data))
                    nxt.add(u)
            frontier = nxt - seen
            seen |= nxt
            if not frontier:
                break
        return out

    def nodes_by_type(self, node_type: str) -> list[str]:
        return [n for n, d in self.g.nodes(data=True) if d.get("type") == node_type]

    def all_node_ids(self) -> list[str]:
        return list(self.g.nodes())

    def node_data(self, node: str) -> dict:
        return dict(self.g.nodes.get(node, {}))

    def edges(self) -> Iterable[tuple[str, str, dict]]:
        for u, v, data in self.g.edges(data=True):
            yield u, v, data

    # --- persistence -------------------------------------------------------
    def save(self, path: Path | None = None) -> None:
        path = path or config.GRAPH_JSON
        path.parent.mkdir(parents=True, exist_ok=True)
        data = nx.node_link_data(self.g, edges="edges")
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

        gml = self.g.copy()
        for n in gml.nodes:
            for k, v in list(gml.nodes[n].items()):
                if isinstance(v, (list, dict)):
                    gml.nodes[n][k] = json.dumps(v, ensure_ascii=False)
        for u, v, k2, d in list(gml.edges(keys=True, data=True)):
            for k, val in list(d.items()):
                if isinstance(val, (list, dict)):
                    gml.edges[u, v, k2][k] = json.dumps(val, ensure_ascii=False)
        nx.write_graphml(gml, config.GRAPH_GRAPHML)

    def load(self, path: Path | None = None) -> None:
        path = path or config.GRAPH_JSON
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.g = nx.node_link_graph(data, directed=True, multigraph=True, edges="edges")

    # --- stats -------------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        by_type: dict[str, int] = {}
        for _, d in self.g.nodes(data=True):
            by_type[d.get("type", "?")] = by_type.get(d.get("type", "?"), 0) + 1
        by_pred: dict[str, int] = {}
        for _, _, d in self.g.edges(data=True):
            by_pred[d.get("predicate", "?")] = by_pred.get(d.get("predicate", "?"), 0) + 1
        conditions = sorted({
            d.get("label", n) for n, d in self.g.nodes(data=True) if d.get("type") == "Condition"
        })
        return {
            "nodes": self.g.number_of_nodes(),
            "edges": self.g.number_of_edges(),
            "nodes_by_type": dict(sorted(by_type.items())),
            "edges_by_predicate": dict(sorted(by_pred.items())),
            "conditions": conditions,
        }
