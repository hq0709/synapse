"""Retrieval-only evaluation: gold-evidence recall@k for the full triple-signal
retrieval vs. macro ablations. No QA generation, so it isolates the mechanism
(paper's core claim: spreading activation recovers evidence that pure vector
similarity misses).
"""
from __future__ import annotations
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dotenv import load_dotenv
load_dotenv(os.path.join(ROOT, ".env"))

from synapse import SynapseConfig, Encoder, LLM, SynapseMemory  # noqa: E402
from scripts.locomo_data import load_conversations, extract_turns, extract_qa  # noqa: E402

MODES = {
    "full":          dict(lambda_semantic=0.5, lambda_activation=0.3, lambda_structural=0.2),
    "no-activation": dict(lambda_semantic=0.7, lambda_activation=0.0, lambda_structural=0.3),
    "vectors-only":  dict(lambda_semantic=1.0, lambda_activation=0.0, lambda_structural=0.0),
}
CAT = {1: "SingleHop", 2: "Temporal", 3: "OpenDomain", 4: "MultiHop"}


def main():
    cfg = SynapseConfig()
    enc = Encoder(cfg.embed_model, cache_dir=os.path.join(ROOT, "cache"))
    llm = LLM(cfg.llm_model, cfg.llm_temperature, cache_dir=os.path.join(ROOT, "cache"))
    data = load_conversations(os.path.join(ROOT, "data/locomo10.json"))

    # build all memories once (graphs cached)
    mems, qsets = [], []
    for i, conv in enumerate(data):
        turns, spk = extract_turns(conv)
        mem = SynapseMemory(cfg=cfg, encoder=enc, llm=llm, speakers=spk)
        mem.build(turns)
        mems.append(mem)
        qsets.append([q for q in extract_qa(conv) if q["category"] != 5 and q["evidence"]])
        print(f"conv{i} ready", flush=True)

    results = {}
    for mode, lam in MODES.items():
        for k, v in lam.items():
            setattr(cfg, k, v)
        hit = defaultdict(int); tot = defaultdict(int)
        for mem, qs in zip(mems, qsets):
            dia2id = {mem.graph.nodes[n].dia_id: n for n in mem.graph.episodic_ids}
            for q in qs:
                evn = [dia2id[e] for e in q["evidence"] if e in dia2id]
                if not evn:
                    continue
                res = mem.retr.retrieve(q["question"])
                rset = set(res.episodic_ids)
                c = q["category"]
                tot[c] += 1; tot["all"] += 1
                if any(n in rset for n in evn):
                    hit[c] += 1; hit["all"] += 1
        results[mode] = {str(c): round(hit[c] / tot[c], 4) for c in tot}
        print(f"[{mode}] " + " ".join(
            f"{CAT.get(c, c)}={hit[c]/tot[c]:.3f}" for c in [4, 2, 3, 1, "all"]), flush=True)

    json.dump(results, open(os.path.join(ROOT, "results/recall_ablation.json"), "w"),
              indent=2)


if __name__ == "__main__":
    main()
