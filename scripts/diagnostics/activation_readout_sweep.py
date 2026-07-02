"""Diagnostic 1 — activation read-out comparison (supports RESULTS.md implementation note 1).

Compares three read-outs of the spreading-activation dynamics as the ranking
signal inside the triple-signal fusion (Eq. 5), measured by gold-evidence
recall@k on one LoCoMo conversation:

  * ``sigmoid``   : the literal paper read-out a^(T) (Eqs. 2 -> 3 -> 4).
  * ``potential`` : max pre-sigmoid potential u_hat over the T iterations.
  * ``linear``    : linear spreading energy (Eq. 2 accumulated over T steps,
                    Personalized-PageRank-style).

Expected outcome (the reason the library ranks with ``linear``): the sigmoid
saturates almost every node onto the floor sigma(-gamma*theta), erasing the
ranking gradient, while the linear energy clearly improves recall over a
vectors-only baseline — especially on Multi-Hop.

Usage:
  python scripts/diagnostics/activation_readout_sweep.py [--conv 0] [--k 30]
"""
from __future__ import annotations
import argparse
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from dotenv import load_dotenv
load_dotenv(os.path.join(ROOT, ".env"))

import numpy as np  # noqa: E402
from synapse import SynapseConfig, Encoder, LLM, SynapseMemory  # noqa: E402
from synapse.retrieval import _minmax  # noqa: E402
from scripts.locomo_data import load_conversations, extract_turns, extract_qa  # noqa: E402

CAT = {1: "SingleHop", 2: "Temporal", 3: "OpenDomain", 4: "MultiHop"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv", type=int, default=0)
    ap.add_argument("--k", type=int, default=30)
    args = ap.parse_args()

    cfg = SynapseConfig()
    enc = Encoder(cfg.embed_model, cache_dir=os.path.join(ROOT, "cache"))
    llm = LLM(cfg.llm_model, cfg.llm_temperature, cache_dir=os.path.join(ROOT, "cache"))
    data = load_conversations(os.path.join(ROOT, "data/locomo10.json"))
    turns, spk = extract_turns(data[args.conv])
    qas = [q for q in extract_qa(data[args.conv]) if q["category"] != 5 and q["evidence"]]

    mem = SynapseMemory(cfg=cfg, encoder=enc, llm=llm, speakers=spk)
    mem.build(turns)
    retr, g = mem.retr, mem.graph
    dia2id = {g.nodes[i].dia_id: i for i in g.episodic_ids}
    pos = retr.epi_pos

    def recall(signal_key: str | None) -> tuple[float, dict]:
        """signal_key=None -> vectors-only baseline (no activation term)."""
        by = defaultdict(lambda: [0, 0])
        for q in qas:
            qe = enc.encode_one(q["question"])
            sims = retr.emb @ qe
            if signal_key is None:
                hybrid = sims[pos]
            else:
                anchors = retr._anchors(qe, q["question"])
                full = retr.act.run_full(retr.act.initial_activation(anchors))
                hybrid = (cfg.lambda_semantic * _minmax(sims[pos])
                          + cfg.lambda_activation * _minmax(full[signal_key][pos])
                          + cfg.lambda_structural * _minmax(retr.pagerank[pos]))
            order = pos[np.argsort(-hybrid)[: args.k]]
            rset = {retr.node_ids[p] for p in order}
            evn = [dia2id[e] for e in q["evidence"] if e in dia2id]
            if not evn:
                continue
            c = q["category"]
            by[c][1] += 1
            by[c][0] += any(n in rset for n in evn)
        hit = sum(v[0] for v in by.values())
        tot = sum(v[1] for v in by.values())
        return hit / tot, {CAT[c]: round(by[c][0] / by[c][1], 3) for c in sorted(by)}

    print(f"conv{args.conv}: {len(qas)} evidenced non-adversarial questions, k={args.k}\n")
    print(f"{'read-out':<14}{'overall':>8}   per-category")
    for name, key in [("vectors-only", None), ("sigmoid", "sigmoid"),
                      ("potential", "potential"), ("linear", "linear")]:
        ov, pc = recall(key)
        print(f"{name:<14}{ov:>8.3f}   {pc}")


if __name__ == "__main__":
    main()
