"""Unified Episodic-Semantic Graph and incremental construction (Algorithm 1).

Node kinds
----------
* episodic : one per conversation utterance/turn  (content, embedding, timestamp)
* semantic : LLM-extracted concept (entity / preference / event / technical)

Edge types
----------
* TEMPORAL    : links sequential episodes (bidirectional for spreading).
                propagation weight = exp(-rho * |dtau|)          (Eq. 2, temporal)
* ABSTRACTION : episode <-> concept within a consolidation window (bidirectional).
                propagation weight = cosine(h_episode, h_concept) (Eq. 2, semantic)
* ASSOCIATION : concept <-> concept latent correlation (bidirectional).
                propagation weight = cosine(h_i, h_j)             (Eq. 2, semantic)

Two weights are stored per edge:
  w_prop   -> used by the spreading-activation update (Eq. 2)
  w_struct -> construction weight (1.0 / 0.8 / sim) used for Top-K edge pruning
              and for weighted PageRank.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .config import SynapseConfig
from .embeddings import cosine

TEMPORAL = "TEMPORAL"
ABSTRACTION = "ABSTRACTION"
ASSOCIATION = "ASSOCIATION"


@dataclass
class Node:
    id: str
    kind: str                       # 'episodic' | 'semantic'
    content: str
    emb: np.ndarray
    ts: float = 0.0                 # timestamp in days (episodic); 0 for semantic
    # episodic meta
    speaker: str = ""
    dia_id: str = ""
    session: int = 0
    turn_index: int = 0
    date_str: str = ""
    # semantic meta
    name: str = ""
    ntype: str = ""
    confidence: float = 1.0
    dormant_windows: int = 0


class SynapseGraph:
    def __init__(self, cfg: SynapseConfig):
        self.cfg = cfg
        self.nodes: dict[str, Node] = {}
        self.episodic_ids: list[str] = []
        self.semantic_ids: list[str] = []
        self._name2sem: dict[str, str] = {}          # lowercase concept name -> node id
        # undirected adjacency: id -> {nbr_id -> {"prop":float,"struct":float,"type":str}}
        self.adj: dict[str, dict[str, dict]] = {}
        self._e_counter = 0
        self._s_counter = 0

    # --------------------------- node ops -------------------------------
    def _add_node(self, node: Node):
        self.nodes[node.id] = node
        self.adj.setdefault(node.id, {})
        if node.kind == "episodic":
            self.episodic_ids.append(node.id)
        else:
            self.semantic_ids.append(node.id)

    def add_episodic(self, content, emb, ts, speaker, dia_id, session, turn_index, date_str):
        nid = f"e{self._e_counter}"
        self._e_counter += 1
        self._add_node(Node(id=nid, kind="episodic", content=content, emb=emb, ts=ts,
                            speaker=speaker, dia_id=dia_id, session=session,
                            turn_index=turn_index, date_str=date_str))
        return nid

    def add_semantic(self, name, emb, ntype="Concept", confidence=1.0):
        nid = f"s{self._s_counter}"
        self._s_counter += 1
        self._add_node(Node(id=nid, kind="semantic", content=name, emb=emb,
                            name=name, ntype=ntype, confidence=confidence))
        self._name2sem[name.lower()] = nid
        return nid

    def find_semantic(self, emb) -> tuple[Optional[str], float]:
        """Return (node_id, sim) of the most-similar existing concept."""
        best, best_sim = None, -1.0
        for sid in self.semantic_ids:
            s = cosine(emb, self.nodes[sid].emb)
            if s > best_sim:
                best, best_sim = sid, s
        return best, best_sim

    def find_semantic_by_name(self, name: str) -> Optional[str]:
        return self._name2sem.get(name.lower())

    # --------------------------- edge ops -------------------------------
    def add_edge(self, a: str, b: str, etype: str, w_prop: float, w_struct: float):
        """Add an undirected edge (stored both ways). Keeps the strongest weights."""
        if a == b or a not in self.nodes or b not in self.nodes:
            return
        for (x, y) in ((a, b), (b, a)):
            e = self.adj[x].get(y)
            if e is None or w_struct > e["struct"]:
                self.adj[x][y] = {"prop": float(w_prop), "struct": float(w_struct),
                                  "type": etype}

    def prune_edges(self):
        """Keep only Top-K incoming edges per node (by structural weight)."""
        K = self.cfg.edge_prune_topK
        for nid in list(self.adj.keys()):
            nbrs = self.adj[nid]
            if len(nbrs) <= K:
                continue
            keep = sorted(nbrs.items(), key=lambda kv: kv[1]["struct"], reverse=True)[:K]
            keep_ids = {k for k, _ in keep}
            # drop non-kept (and mirror the drop on the other side)
            for other in list(nbrs.keys()):
                if other not in keep_ids:
                    del self.adj[nid][other]
                    self.adj.get(other, {}).pop(nid, None)

    # --------------------------- stats ----------------------------------
    def degree(self, nid: str) -> int:
        return len(self.adj.get(nid, {}))

    def num_edges(self) -> int:
        return sum(len(v) for v in self.adj.values()) // 2

    def summary(self) -> dict:
        from collections import Counter
        etypes = Counter()
        for nid, nbrs in self.adj.items():
            for o, e in nbrs.items():
                if nid < o:
                    etypes[e["type"]] += 1
        return {"episodic": len(self.episodic_ids),
                "semantic": len(self.semantic_ids),
                "edges": self.num_edges(),
                "edge_types": dict(etypes)}
