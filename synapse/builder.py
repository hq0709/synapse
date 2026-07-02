"""Incremental graph construction --- faithful implementation of Algorithm 1.

Deviations from the printed algorithm (documented):
* Association-edge threshold. Algorithm 1 line 25 requires cosine > 0.92 for an
  ASSOCIATION edge, but line 14 already MERGES any two concepts with cosine > 0.92
  (deduplication), so distinct concepts can never exceed 0.92 and no association
  edge could ever form. This is an internal contradiction in the printed
  algorithm. We therefore expose `assoc_threshold` (default 0.5) for the
  similarity-based association edges, keeping the Top-K nearest-neighbour gate.
* We additionally realize the LLM "Task 2: Edge Formation" relations from the
  extraction prompt (Figure 3) as ASSOCIATION edges between named concepts,
  since the paper's prompt explicitly asks the model to link concepts.
"""
from __future__ import annotations
import re
from datetime import datetime

import numpy as np

from .config import SynapseConfig
from .embeddings import Encoder, cosine
from .graph import SynapseGraph, TEMPORAL, ABSTRACTION, ASSOCIATION
from .llm import LLM

_MONTHS = {m.lower(): i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}
_EPOCH = datetime(2020, 1, 1)


def parse_locomo_datetime(s: str) -> tuple[float, str]:
    """Parse strings like '1:56 pm on 8 May, 2023' -> (days_since_epoch, iso_date)."""
    if not s:
        return 0.0, ""
    s = s.strip()
    m = re.search(r"(\d{1,2}):(\d{2})\s*(am|pm)\s+on\s+(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})",
                  s, re.IGNORECASE)
    if m:
        hh, mm, ap, day, mon, yr = m.groups()
        hh = int(hh) % 12 + (12 if ap.lower() == "pm" else 0)
        mon_i = _MONTHS.get(mon.lower(), 1)
        try:
            dt = datetime(int(yr), mon_i, int(day), hh, int(mm))
        except ValueError:
            dt = datetime(int(yr), mon_i, min(int(day), 28), hh, int(mm))
        days = (dt - _EPOCH).total_seconds() / 86400.0
        return days, _fmt_date(dt)
    # fallback: date only
    m2 = re.search(r"(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})", s)
    if m2:
        day, mon, yr = m2.groups()
        mon_i = _MONTHS.get(mon.lower(), 1)
        dt = datetime(int(yr), mon_i, min(int(day), 28))
        return (dt - _EPOCH).total_seconds() / 86400.0, _fmt_date(dt)
    return 0.0, s


def _fmt_date(dt: datetime) -> str:
    """Format as '2 July 2023' (no zero-padding, full month) to match the
    LoCoMo gold-answer date convention so that correct dates score on token F1."""
    return f"{dt.day} {dt.strftime('%B')} {dt.year}"


class GraphBuilder:
    def __init__(self, cfg: SynapseConfig, encoder: Encoder, llm: LLM,
                 assoc_threshold: float = 0.5, use_llm_extraction: bool = True,
                 verbose: bool = False):
        self.cfg = cfg
        self.enc = encoder
        self.llm = llm
        self.assoc_threshold = assoc_threshold
        self.use_llm_extraction = use_llm_extraction
        self.verbose = verbose

    def build(self, turns: list[dict]) -> SynapseGraph:
        """turns: ordered list of dicts with keys
        {text, speaker, dia_id, session, date_str, ts}."""
        cfg = self.cfg
        g = SynapseGraph(cfg)
        N = cfg.consolidation_interval_N

        # Pre-encode all turn contents (batched) for speed.
        contents = [self._turn_content(t) for t in turns]
        embs = self.enc.encode(contents)

        prev_eid = None
        prev_ts = None
        for t_idx, (t, content, emb) in enumerate(zip(turns, contents, embs)):
            eid = g.add_episodic(content=content, emb=emb, ts=t["ts"],
                                 speaker=t["speaker"], dia_id=t["dia_id"],
                                 session=t["session"], turn_index=t_idx,
                                 date_str=t["date_str"])
            # (line 6-8) TEMPORAL edge to previous episode
            if prev_eid is not None:
                dtau = abs(t["ts"] - prev_ts)
                w_prop = float(np.exp(-cfg.temporal_rho * dtau))
                g.add_edge(prev_eid, eid, TEMPORAL, w_prop=w_prop,
                           w_struct=cfg.temporal_weight)
            prev_eid, prev_ts = eid, t["ts"]

            # (line 9) consolidation trigger every N turns
            if (t_idx + 1) % N == 0:
                window_ids = g.episodic_ids[-N:]
                self._consolidate(g, window_ids)

        # Final consolidation for any trailing (< N) turns.
        rem = len(turns) % N
        if rem:
            self._consolidate(g, g.episodic_ids[-rem:])

        g.prune_edges()
        return g

    # ------------------------------------------------------------------
    def _turn_content(self, t: dict) -> str:
        return f'{t["speaker"]}: {t["text"]}'

    def _consolidate(self, g: SynapseGraph, window_ids: list[str]):
        if not self.use_llm_extraction:
            return
        window_text = "\n".join(
            f'{g.nodes[i].date_str} | {g.nodes[i].content}' for i in window_ids)
        anchor_names = [g.nodes[s].name for s in g.semantic_ids]
        result = self.llm.extract_semantic(window_text, anchor_names,
                                            self.cfg.consolidation_interval_N)
        nodes, edges = result["nodes"], result["edges"]
        if not nodes:
            return

        # Encode all concept names at once.
        names = [nd["name"] for nd in nodes]
        name_embs = self.enc.encode(names)
        name2id: dict[str, str] = {}
        new_or_updated: list[str] = []

        for nd, h_s in zip(nodes, name_embs):
            # (line 14-18) dedup by embedding similarity
            existing_by_name = g.find_semantic_by_name(nd["name"])
            if existing_by_name is not None:
                sid, sim = existing_by_name, 1.0
            else:
                sid, sim = g.find_semantic(h_s)
            if sid is not None and sim > self.cfg.tau_dup:
                # EMA merge (line 15)
                node = g.nodes[sid]
                a = self.cfg.ema_alpha
                merged = a * node.emb + (1 - a) * h_s
                node.emb = merged / (np.linalg.norm(merged) + 1e-8)
            else:
                sid = g.add_semantic(nd["name"], h_s / (np.linalg.norm(h_s) + 1e-8),
                                     ntype=nd["type"], confidence=nd["confidence"])
            name2id[nd["name"].lower()] = sid
            new_or_updated.append(sid)

            # (line 19-21) ABSTRACTION edges: concept <-> every episode in window
            for eid in window_ids:
                w_prop = max(0.0, cosine(g.nodes[sid].emb, g.nodes[eid].emb))
                g.add_edge(eid, sid, ABSTRACTION,
                           w_prop=w_prop, w_struct=self.cfg.abstraction_weight)

        # (line 23-27) ASSOCIATION edges by similarity (Top-K nearest concepts).
        self._add_similarity_associations(g, new_or_updated)

        # LLM Task-2 relational edges as ASSOCIATION edges between named concepts.
        for ed in edges:
            sa = name2id.get(ed["src"].lower()) or g.find_semantic_by_name(ed["src"])
            sb = name2id.get(ed["tgt"].lower()) or g.find_semantic_by_name(ed["tgt"])
            if sa and sb and sa != sb:
                w_prop = max(0.0, cosine(g.nodes[sa].emb, g.nodes[sb].emb))
                g.add_edge(sa, sb, ASSOCIATION, w_prop=w_prop, w_struct=ed["w"])

    def _add_similarity_associations(self, g: SynapseGraph, new_ids: list[str]):
        if len(g.semantic_ids) < 2:
            return
        all_ids = g.semantic_ids
        M = np.vstack([g.nodes[s].emb for s in all_ids])   # (S, d), normalized
        idx = {s: i for i, s in enumerate(all_ids)}
        K = self.cfg.edge_prune_topK
        for sid in new_ids:
            q = g.nodes[sid].emb
            sims = M @ q                                    # cosine (normalized)
            order = np.argsort(-sims)
            added = 0
            for j in order:
                other = all_ids[j]
                if other == sid:
                    continue
                s = float(sims[j])
                if s < self.assoc_threshold:
                    break
                g.add_edge(sid, other, ASSOCIATION, w_prop=max(0.0, s), w_struct=s)
                added += 1
                if added >= K:
                    break
