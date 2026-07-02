"""Spreading-activation dynamics (Section 3.2, Eqs. 1-4).

Cycle per iteration (paper): Propagation (Eq. 2) -> Lateral Inhibition (Eq. 3)
-> Non-linear Sigmoid Activation (Eq. 4). Stability within T = 3 iterations.

All operations are vectorised over the static (pruned) graph adjacency, which
is compiled once per graph and reused across queries.
"""
from __future__ import annotations
import numpy as np

from .config import SynapseConfig
from .graph import SynapseGraph


class ActivationEngine:
    def __init__(self, graph: SynapseGraph, cfg: SynapseConfig):
        self.g = graph
        self.cfg = cfg
        self.node_ids = list(graph.nodes.keys())
        self.n = len(self.node_ids)
        self.idx = {nid: i for i, nid in enumerate(self.node_ids)}
        self._compile_adjacency()

    def _compile_adjacency(self):
        """Directed-edge arrays for message passing j -> i, plus fan(j)=deg(j)."""
        src, dst, w = [], [], []
        fan = np.zeros(self.n, dtype=np.float64)
        for nid, nbrs in self.g.adj.items():
            i = self.idx[nid]
            fan[i] = len(nbrs)                       # undirected degree = out-degree
            for other, e in nbrs.items():
                j = self.idx[other]
                # message flows j -> i with propagation weight w_ji
                dst.append(i)
                src.append(j)
                w.append(e["prop"])
        self.src = np.asarray(src, dtype=np.int64)
        self.dst = np.asarray(dst, dtype=np.int64)
        self.w = np.asarray(w, dtype=np.float64)
        self.fan = np.maximum(fan, 1.0)              # avoid /0

    # ---------------------------------------------------------------
    def _propagate(self, a: np.ndarray) -> np.ndarray:
        """Eq. 2: u_i = (1-delta) a_i + sum_j S * w_ji * a_j / fan(j)."""
        cfg = self.cfg
        u = (1.0 - cfg.node_decay_delta) * a
        if self.src.size:
            contrib = cfg.spreading_S * self.w * a[self.src] / self.fan[self.src]
            np.add.at(u, self.dst, contrib)
        return u

    def _inhibit(self, u: np.ndarray) -> np.ndarray:
        """Eq. 3: lateral inhibition from the M highest-potential nodes."""
        cfg = self.cfg
        M = min(cfg.inhibition_M, self.n)
        if M <= 0:
            return np.maximum(0.0, u)
        # M largest potentials
        top_vals = np.partition(u, -M)[-M:]
        inhib = np.zeros_like(u)
        for tv in top_vals:
            inhib += np.maximum(0.0, tv - u)         # (u_k - u_i) * I[u_k > u_i]
        u_hat = np.maximum(0.0, u - cfg.inhibition_beta * inhib)
        return u_hat

    def _sigmoid(self, u_hat: np.ndarray) -> np.ndarray:
        """Eq. 4: a = sigma(gamma (u_hat - theta))."""
        cfg = self.cfg
        z = -cfg.steepness_gamma * (u_hat - cfg.threshold_theta)
        return 1.0 / (1.0 + np.exp(np.clip(z, -60, 60)))

    def run(self, a0: np.ndarray) -> np.ndarray:
        """Run T propagation cycles from a0; return final sigmoid activation a^(T)."""
        return self.run_full(a0)["sigmoid"]

    def run_full(self, a0: np.ndarray) -> dict:
        """Run T cycles and return several activation read-outs:

        * ``sigmoid``   : a^(T) exactly per Eqs. 2->3->4 (paper's read-out).
        * ``linear``    : energy from *linear* spreading (Eq. 2 only, no sigmoid /
                          inhibition) accumulated over T steps -- a gradient-rich
                          Personalized-PageRank-style signal (cf. HippoRAG). Used
                          as the activation ranking signal because the saturating
                          sigmoid otherwise collapses nearly all nodes onto the
                          floor sigma(-gamma*theta), erasing the ranking gradient.
        * ``potential`` : max pre-sigmoid potential u_hat seen at each node.
        """
        a = a0.astype(np.float64).copy()
        potential = np.zeros_like(a)
        # focused (paper) branch: propagation -> inhibition -> sigmoid
        for _ in range(self.cfg.propagation_T):
            u = self._propagate(a)
            u_hat = self._inhibit(u)
            potential = np.maximum(potential, u_hat)
            a = self._sigmoid(u_hat)
        sigmoid_a = a

        # linear branch: same propagation kernel, no squashing, energy accumulates
        lin = a0.astype(np.float64).copy()
        acc = lin.copy()
        for _ in range(self.cfg.propagation_T):
            lin = self._propagate(lin)
            acc = acc + lin
        return {"sigmoid": sigmoid_a, "linear": acc, "potential": potential}

    def initial_activation(self, anchor_scores: dict[str, float]) -> np.ndarray:
        """Eq. 1: inject alpha * sim(h_i, h_q) at anchors, 0 elsewhere."""
        a0 = np.zeros(self.n, dtype=np.float64)
        for nid, sim in anchor_scores.items():
            if nid in self.idx:
                a0[self.idx[nid]] = self.cfg.alpha * sim
        return a0
