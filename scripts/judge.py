"""LLM-as-a-Judge semantic evaluation (paper Table 10, scores 0-100).

A judge model (GPT-4o-mini) rates whether the prediction is semantically correct
given the question and the gold answer. This complements token-level F1, which
systematically undervalues correct-but-differently-phrased answers (paper's
"Metric Divergence", Appendix E.1 / Table 11). For adversarial (cat 5) the score
is 100 iff the model abstained, matching the F1 dispatch.
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dotenv import load_dotenv
load_dotenv(os.path.join(ROOT, ".env"))
from synapse.llm import LLM  # noqa: E402
from scripts.metrics import _abstained, CATEGORY_NAMES  # noqa: E402

JUDGE_SYS = ("You are a strict grader for a long-term conversational-memory QA "
             "benchmark. Judge whether the model's answer is semantically correct.")
JUDGE_USER = """Question: {q}
Reference (gold) answer: {gold}
Model answer: {pred}

Does the model answer convey the same information as the reference answer, \
allowing for paraphrase, synonyms, and different date/number formats? Ignore \
verbosity and phrasing. Output ONLY an integer score from 0 to 100 where 100 = \
fully correct and 0 = completely wrong."""


def judge_one(llm, q, gold, pred):
    msg = [{"role": "system", "content": JUDGE_SYS},
           {"role": "user", "content": JUDGE_USER.format(q=q, gold=gold, pred=pred)}]
    out = llm.chat(msg, max_tokens=6).strip()
    digits = "".join(ch for ch in out if ch.isdigit())
    try:
        return max(0, min(100, int(digits))) if digits else 0
    except Exception:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-model", default="gpt-4o-mini")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--dir", default=os.path.join(ROOT, "results"),
                    help="directory containing pred_conv*.jsonl")
    ap.add_argument("--tag", default="judge")
    args = ap.parse_args()

    llm = LLM(args.judge_model, temperature=0.0, cache_dir=os.path.join(ROOT, "cache"))
    recs = []
    for f in sorted(glob.glob(os.path.join(args.dir, "pred_conv*.jsonl"))):
        recs += [json.loads(l) for l in open(f)]
    print(f"judging {len(recs)} predictions from {args.dir}")

    def score(r):
        c = r["category"]
        if c == 5:
            return c, 100.0 if _abstained(r["prediction"]) else 0.0
        gold = r["answer"] if r["answer"] is not None else ""
        return c, float(judge_one(llm, r["question"], gold, r["prediction"]))

    per = defaultdict(list)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for c, s in ex.map(score, recs):
            per[c].append(s)
    llm.flush()

    out = {"per_category": {}}
    order = [1, 4, 3, 2, 5]
    print(f"\n{'Category':<13}{'N':>5}{'JudgeScore':>12}")
    print("-" * 32)
    for c in order:
        if c in per:
            name = CATEGORY_NAMES[c]
            sc = round(sum(per[c]) / len(per[c]), 1)
            out["per_category"][name] = {"n": len(per[c]), "judge": sc}
            print(f"{name:<13}{len(per[c]):>5}{sc:>12}")
    # overall over cats 1-4 (paper 'Overall' excludes adversarial in Table 10 header row)
    allv = [s for c in (1, 2, 3, 4) for s in per.get(c, [])]
    overall = round(sum(allv) / len(allv), 1) if allv else 0.0
    out["overall_1_4"] = overall
    print("-" * 32)
    print(f"{'Overall(1-4)':<13}{len(allv):>5}{overall:>12}")
    json.dump(out, open(os.path.join(ROOT, f"results/{args.tag}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
