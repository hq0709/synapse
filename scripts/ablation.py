"""Macro-architecture ablations (paper Table 3, System-Level rows):

  (-) Activation Dynamics : lambda = {0.7, 0.0, 0.3}  (no spreading signal;
                            semantic + structural only, on the same graph)
  Vectors Only (Baseline) : lambda = {1.0, 0.0, 0.0}  (pure dense retrieval)

Both reuse the cached graphs and the same fair QA prompt, isolating the
contribution of the spreading-activation signal.

Usage:
  python scripts/ablation.py --mode no-activation
  python scripts/ablation.py --mode vectors-only
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dotenv import load_dotenv
load_dotenv(os.path.join(ROOT, ".env"))

from synapse import SynapseConfig, Encoder, LLM  # noqa: E402
from scripts.locomo_data import load_conversations  # noqa: E402
from scripts import metrics  # noqa: E402
from scripts.run_locomo import process_conversation, RESULTS  # noqa: E402

MODES = {
    "no-activation": dict(lambda_semantic=0.7, lambda_activation=0.0, lambda_structural=0.3),
    "vectors-only": dict(lambda_semantic=1.0, lambda_activation=0.0, lambda_structural=0.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=list(MODES), required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--qa-workers", type=int, default=8)
    args = ap.parse_args()

    cfg = SynapseConfig()
    cfg.qa_mode = "plain"          # cleanest comparison: same official prompt
    for k, v in MODES[args.mode].items():
        setattr(cfg, k, v)

    data = load_conversations(os.path.join(ROOT, "data/locomo10.json"))
    encoder = Encoder(cfg.embed_model, cache_dir=os.path.join(ROOT, "cache"))
    llm = LLM(cfg.llm_model, cfg.llm_temperature, cache_dir=os.path.join(ROOT, "cache"))

    print(f"Ablation '{args.mode}': lambdas=({cfg.lambda_semantic}, "
          f"{cfg.lambda_activation}, {cfg.lambda_structural})", flush=True)
    t0 = time.time()
    all_records = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_conversation, i, data[i], cfg, encoder, llm,
                          args.qa_workers, 0.5, True, 0,
                          f"abl-{args.mode}"): i for i in range(len(data))}
        for fut in as_completed(futs):
            all_records += fut.result()
    encoder.flush(); llm.flush()

    agg = metrics.aggregate(all_records)
    tag = f"ablation_{args.mode}"
    json.dump({"tag": tag, "metrics": agg, "config": cfg.to_dict()},
              open(os.path.join(RESULTS, f"summary_{tag}.json"), "w"), indent=2)
    print(json.dumps(agg, indent=2))
    print(f"elapsed={time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
