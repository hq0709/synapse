"""Diagnostic 2 — confidence-gate separability (supports RESULTS.md implementation note 2).

The paper's Section 3.4 gates retrieval on the activation energy of the
top-ranked node (C_ret < tau_gate => reject) and reports 96.6 Adversarial F1
with a 2.1% false-refusal rate at tau_gate = 0.12.

This script measures, on one LoCoMo conversation, the distribution of that
confidence signal (and, for reference, raw top semantic similarity) for
answerable (categories 1-4) vs adversarial (category 5) questions, then prints
the false-refusal rate (FRR) and adversarial rejection rate across thresholds.

Expected outcome on LoCoMo: the signal is *inverted* — adversarial questions
are deliberately plausible and activate the graph MORE than genuinely
answerable multi-hop questions — so no threshold achieves high adversarial
rejection at a low FRR. This is why the library ships with the gate disabled
(``enable_gating=False``) and relies on Section 3.4's verification prompting.

Usage:
  python scripts/diagnostics/confidence_gate_analysis.py [--conv 0]
"""
from __future__ import annotations
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from dotenv import load_dotenv
load_dotenv(os.path.join(ROOT, ".env"))

import numpy as np  # noqa: E402
from synapse import SynapseConfig, Encoder, LLM, SynapseMemory  # noqa: E402
from scripts.locomo_data import load_conversations, extract_turns, extract_qa  # noqa: E402


def stats(x: list[float]) -> str:
    a = np.asarray(x)
    return (f"mean={a.mean():.3f}  p10={np.percentile(a, 10):.3f}  "
            f"p50={np.percentile(a, 50):.3f}  p90={np.percentile(a, 90):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv", type=int, default=0)
    args = ap.parse_args()

    cfg = SynapseConfig()
    enc = Encoder(cfg.embed_model, cache_dir=os.path.join(ROOT, "cache"))
    llm = LLM(cfg.llm_model, cfg.llm_temperature, cache_dir=os.path.join(ROOT, "cache"))
    data = load_conversations(os.path.join(ROOT, "data/locomo10.json"))
    turns, spk = extract_turns(data[args.conv])
    qas = extract_qa(data[args.conv])

    mem = SynapseMemory(cfg=cfg, encoder=enc, llm=llm, speakers=spk)
    mem.build(turns)
    retr = mem.retr

    conf = {"answerable": [], "adversarial": []}
    sem = {"answerable": [], "adversarial": []}
    for q in qas:
        res = retr.retrieve(q["question"])
        top_sim = float(np.max(retr.emb @ enc.encode_one(q["question"])))
        key = "adversarial" if q["category"] == 5 else "answerable"
        conf[key].append(res.confidence)
        sem[key].append(top_sim)

    print(f"conv{args.conv}: {len(conf['answerable'])} answerable, "
          f"{len(conf['adversarial'])} adversarial\n")
    print("activation confidence C_ret (Section 3.4 gate signal):")
    for k in ("answerable", "adversarial"):
        print(f"  {k:<12} {stats(conf[k])}")
    print("raw top semantic similarity (reference):")
    for k in ("answerable", "adversarial"):
        print(f"  {k:<12} {stats(sem[k])}")

    ans, adv = np.asarray(conf["answerable"]), np.asarray(conf["adversarial"])
    print(f"\n{'tau_gate':>9}{'FRR (answerable)':>19}{'adversarial rejected':>22}")
    for tau in (0.08, 0.10, 0.12, 0.15, 0.20):
        print(f"{tau:>9}{float(np.mean(ans < tau)):>18.1%}{float(np.mean(adv < tau)):>21.1%}")
    print("\nPaper claim at tau=0.12: FRR 2.1%, Adversarial F1 96.6.")


if __name__ == "__main__":
    main()
