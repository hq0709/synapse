"""Retrieval: dual-trigger anchoring + triple-signal hybrid scoring (Eq. 5).

    S(v_i) = lambda_1 * sim(h_i, h_q)          (semantic)
           + lambda_2 * a_i^(T)                (spreading activation)
           + lambda_3 * PageRank(v_i)          (global structural prior)

Anchors T are the union of Top-k nodes from a BM25 *lexical* stream and a dense
*semantic* stream (Section 3.2, "Initialization"). Retrieval candidates for the
final context are the episodic nodes, ranked by S and re-ordered temporally.

Each signal is min-max normalized across the candidate set before the weighted
fusion, so that the paper's weights {0.5, 0.3, 0.2} are commensurable
(PageRank mass is otherwise ~1e-4 per node).
"""
from __future__ import annotations
import re
from dataclasses import dataclass

import numpy as np

from .config import SynapseConfig
from .graph import SynapseGraph
from .embeddings import Encoder
from .activation import ActivationEngine

_TOK = re.compile(r"[A-Za-z0-9']+")


def _tok(text: str) -> list[str]:
    return _TOK.findall(text.lower())


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


@dataclass
class RetrievalResult:
    episodic_ids: list[str]          # ranked top-k episodic node ids
    scores: list[float]              # hybrid scores (aligned)
    confidence: float                # C_ret = raw activation of top-ranked node
    activation: np.ndarray           # full a^(T) over all nodes (for inspection)


class RetrievalEngine:
    def __init__(self, graph: SynapseGraph, cfg: SynapseConfig, encoder: Encoder):
        self.g = graph
        self.cfg = cfg
        self.enc = encoder
        self.act = ActivationEngine(graph, cfg)
        self.node_ids = self.act.node_ids
        self.idx = self.act.idx
        self._build_indices()
        self._pagerank()

    def _build_indices(self):
        from rank_bm25 import BM25Okapi
        # Lexical stream indexes every node's text (episodic content + concept names).
        self.corpus_ids = self.node_ids
        tokenized = [_tok(self.g.nodes[nid].content) for nid in self.corpus_ids]
        # guard against empty docs
        tokenized = [t if t else ["<empty>"] for t in tokenized]
        self.bm25 = BM25Okapi(tokenized)
        # Dense embedding matrix (normalized) for all nodes.
        self.emb = np.vstack([self.g.nodes[nid].emb for nid in self.node_ids])
        # episodic candidate mask/positions
        self.epi_pos = np.array([self.idx[nid] for nid in self.g.episodic_ids],
                                dtype=np.int64)

    def _pagerank(self):
        import networkx as nx
        G = nx.Graph()
        G.add_nodes_from(self.node_ids)
        for nid, nbrs in self.g.adj.items():
            for other, e in nbrs.items():
                if nid < other:
                    G.add_edge(nid, other, weight=max(e["struct"], 1e-6))
        try:
            pr = nx.pagerank(G, alpha=0.85, weight="weight", max_iter=200)
        except Exception:
            pr = {nid: 1.0 / max(1, self.act.n) for nid in self.node_ids}
        self.pagerank = np.array([pr.get(nid, 0.0) for nid in self.node_ids])

    # ---------------------------------------------------------------
    def _anchors(self, q_emb: np.ndarray, question: str) -> dict[str, float]:
        cfg = self.cfg
        anchors: dict[str, float] = {}
        # (1) Lexical trigger: BM25 top-k
        scores = self.bm25.get_scores(_tok(question))
        for j in np.argsort(-scores)[: cfg.anchor_topk_lexical]:
            if scores[j] > 0:
                nid = self.corpus_ids[j]
                anchors[nid] = float(self.emb[self.idx[nid]] @ q_emb)
        # (2) Semantic trigger: dense top-k
        sims = self.emb @ q_emb
        for j in np.argsort(-sims)[: cfg.anchor_topk_semantic]:
            nid = self.node_ids[j]
            anchors[nid] = float(sims[j])
        # anchor energy uses cosine sim to query (Eq. 1); clip negatives to 0
        return {nid: max(0.0, s) for nid, s in anchors.items()}

    def retrieve(self, question: str) -> RetrievalResult:
        cfg = self.cfg
        q_emb = self.enc.encode_one(question)
        sims_all = self.emb @ q_emb                                   # semantic signal

        anchors = self._anchors(q_emb, question)
        a0 = self.act.initial_activation(anchors)
        full = self.act.run_full(a0)
        act_signal = full["linear"]     # gradient-rich spreading energy (ranking)
        sigmoid_a = full["sigmoid"]     # focused activation (confidence read-out)

        # --- triple-signal fusion over episodic candidates (Eq. 5) ---
        pos = self.epi_pos
        sem = _minmax(sims_all[pos])
        act = _minmax(act_signal[pos])
        pr = _minmax(self.pagerank[pos])
        hybrid = (cfg.lambda_semantic * sem +
                  cfg.lambda_activation * act +
                  cfg.lambda_structural * pr)

        order = np.argsort(-hybrid)[: cfg.retrieval_topk]
        top_positions = pos[order]
        top_ids = [self.node_ids[p] for p in top_positions]
        top_scores = [float(hybrid[o]) for o in order]

        # Confidence (Section 3.4): peak focused-activation energy across the
        # retrieved evidence -- high when the network "lights up" for the query,
        # near the floor when no memory is strongly activated.
        confidence = float(np.max(sigmoid_a[top_positions])) if len(top_positions) else 0.0

        # re-order retrieved memories temporally (topological / chronological)
        ranked = sorted(zip(top_ids, top_scores),
                        key=lambda kv: (self.g.nodes[kv[0]].session,
                                        self.g.nodes[kv[0]].turn_index))
        ep_ids = [i for i, _ in ranked]
        sc = [s for _, s in ranked]
        return RetrievalResult(episodic_ids=ep_ids, scores=sc,
                               confidence=confidence, activation=sigmoid_a)
