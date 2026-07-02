"""Run SYNAPSE on the LoCoMo benchmark and report F1 / BLEU-1 per category.

Usage:
  python scripts/run_locomo.py --convs all --workers 6
  python scripts/run_locomo.py --convs 0 --max-qa 40        # quick pilot
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# make repo importable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(ROOT, ".env"))

import numpy as np  # noqa: E402
from synapse import SynapseConfig, Encoder, LLM, SynapseMemory  # noqa: E402
from scripts.locomo_data import load_conversations, extract_turns, extract_qa  # noqa: E402
from scripts import metrics  # noqa: E402

CACHE = os.path.join(ROOT, "cache")
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)


def process_conversation(idx, conv_obj, cfg, encoder, llm, qa_workers,
                         assoc_threshold, use_llm_extraction, max_qa,
                         out_prefix="pred"):
    t0 = time.time()
    turns, speakers = extract_turns(conv_obj)
    qas = extract_qa(conv_obj)
    if max_qa:
        qas = qas[:max_qa]

    mem = SynapseMemory(cfg=cfg, encoder=encoder, llm=llm,
                        assoc_threshold=assoc_threshold,
                        use_llm_extraction=use_llm_extraction, speakers=speakers)
    summary = mem.build(turns)
    build_t = time.time() - t0

    def answer_one(qi_q):
        qi, q = qi_q
        out = mem.query(q["question"])
        return qi, {
            "conv": idx, "category": q["category"], "question": q["question"],
            "answer": q["answer"], "adversarial_answer": q["adversarial_answer"],
            "evidence": q["evidence"], "prediction": out.answer,
            "confidence": out.confidence, "rejected": out.rejected,
            "retrieved_dia_ids": out.retrieved_dia_ids,
        }

    records = [None] * len(qas)
    with ThreadPoolExecutor(max_workers=qa_workers) as ex:
        for qi, rec in ex.map(answer_one, list(enumerate(qas))):
            records[qi] = rec

    # persist
    with open(os.path.join(RESULTS, f"{out_prefix}_conv{idx}.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    dt = time.time() - t0
    print(f"[conv{idx}] {conv_obj['sample_id']} turns={len(turns)} qa={len(qas)} "
          f"graph={summary} build={build_t:.0f}s total={dt:.0f}s", flush=True)
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data/locomo10.json"))
    ap.add_argument("--convs", default="all", help="'all' or comma-separated indices")
    ap.add_argument("--workers", type=int, default=5, help="parallel conversations")
    ap.add_argument("--qa-workers", type=int, default=8, help="parallel QA per conv")
    ap.add_argument("--max-qa", type=int, default=0, help="limit QA per conv (pilot)")
    ap.add_argument("--assoc-threshold", type=float, default=0.5)
    ap.add_argument("--no-llm-extraction", action="store_true")
    ap.add_argument("--no-gating", action="store_true")
    ap.add_argument("--qa-mode", choices=["plain", "gentle", "strict"], default="gentle")
    ap.add_argument("--tau-gate", type=float, default=None)
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()

    cfg = SynapseConfig()
    if args.no_gating:
        cfg.enable_gating = False
    cfg.qa_mode = args.qa_mode
    if args.tau_gate is not None:
        cfg.tau_gate = args.tau_gate

    data = load_conversations(args.data)
    if args.convs == "all":
        conv_idxs = list(range(len(data)))
    else:
        conv_idxs = [int(x) for x in args.convs.split(",")]

    encoder = Encoder(cfg.embed_model, cache_dir=CACHE)
    llm = LLM(cfg.llm_model, cfg.llm_temperature, cache_dir=CACHE)

    print(f"Running SYNAPSE on {len(conv_idxs)} conversation(s) | "
          f"gating={cfg.enable_gating} qa_mode={cfg.qa_mode} "
          f"tau_gate={cfg.tau_gate} assoc={args.assoc_threshold}", flush=True)
    t0 = time.time()
    all_records = []
    if args.workers <= 1:
        for idx in conv_idxs:
            all_records += process_conversation(
                idx, data[idx], cfg, encoder, llm, args.qa_workers,
                args.assoc_threshold, not args.no_llm_extraction, args.max_qa)
            encoder.flush(); llm.flush()
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(process_conversation, idx, data[idx], cfg, encoder, llm,
                              args.qa_workers, args.assoc_threshold,
                              not args.no_llm_extraction, args.max_qa): idx
                    for idx in conv_idxs}
            for fut in as_completed(futs):
                all_records += fut.result()
                encoder.flush(); llm.flush()

    encoder.flush(); llm.flush()
    agg = metrics.aggregate(all_records)
    elapsed = time.time() - t0

    report = {
        "tag": args.tag, "n_convs": len(conv_idxs), "n_qa": len(all_records),
        "config": cfg.to_dict(), "assoc_threshold": args.assoc_threshold,
        "metrics": agg, "elapsed_sec": round(elapsed, 1),
        "llm_calls": llm.n_calls, "llm_cache_hits": llm.n_cache_hits,
        "prompt_tokens": llm.prompt_tokens, "completion_tokens": llm.completion_tokens,
    }
    with open(os.path.join(RESULTS, f"summary_{args.tag}.json"), "w") as f:
        json.dump(report, f, indent=2)

    # -------- pretty print --------
    print("\n" + "=" * 62)
    print(f"SYNAPSE on LoCoMo  ({len(all_records)} QA, {len(conv_idxs)} convs)")
    print("=" * 62)
    print(f"{'Category':<14}{'N':>6}{'F1':>9}{'BLEU-1':>9}")
    print("-" * 62)
    order = ["Multi-Hop", "Temporal", "Open-Domain", "Single-Hop", "Adversarial"]
    pc = agg["per_category"]
    for name in order:
        if name in pc:
            c = pc[name]
            print(f"{name:<14}{c['n']:>6}{c['f1']:>9}{c['bleu1']:>9}")
    print("-" * 62)
    w = agg["weighted"]
    print(f"{'Weighted*':<14}{w['n']:>6}{w['f1']:>9}{w['bleu1']:>9}")
    print("* weighted over non-adversarial categories (1-4), matching the paper")
    print(f"\nLLM calls={llm.n_calls} (cache hits={llm.n_cache_hits}) "
          f"prompt_tok={llm.prompt_tokens} compl_tok={llm.completion_tokens}")
    print(f"elapsed={elapsed:.0f}s -> summary_{args.tag}.json")


if __name__ == "__main__":
    main()
