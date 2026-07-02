"""LoCoMo evaluation metrics --- faithful port of snap-research/locomo
`task_eval/evaluation.py`, plus BLEU-1.

Category dispatch (official):
  cat 1 (Single-Hop)  -> multi-answer F1 (split gold/pred on commas)
  cat 2 (Temporal), 3 (Open-Domain), 4 (Multi-Hop) -> single-phrase token F1
     (cat 3 gold is truncated at the first ';')
  cat 5 (Adversarial) -> 1 if the prediction abstains
     ('no information available' / 'not mentioned'), else 0
"""
from __future__ import annotations
import re
import string
from collections import Counter

import numpy as np
import regex
from nltk.stem import PorterStemmer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

ps = PorterStemmer()
_smooth = SmoothingFunction().method1

CATEGORY_NAMES = {1: "Single-Hop", 2: "Temporal", 3: "Open-Domain",
                  4: "Multi-Hop", 5: "Adversarial"}


def normalize_answer(s: str) -> str:
    s = s.replace(",", "")

    def remove_articles(text):
        return regex.sub(r"\b(a|an|the|and)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = [ps.stem(w) for w in normalize_answer(prediction).split()]
    gt_tokens = [ps.stem(w) for w in normalize_answer(ground_truth).split()]
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(pred_tokens)
    recall = 1.0 * num_same / len(gt_tokens)
    return (2 * precision * recall) / (precision + recall)


def f1_multi(prediction: str, ground_truth: str) -> float:
    preds = [p.strip() for p in prediction.split(",")]
    gts = [g.strip() for g in ground_truth.split(",")]
    return float(np.mean([max(f1_score(p, gt) for p in preds) for gt in gts]))


def bleu1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens or not gt_tokens:
        return 0.0
    return float(sentence_bleu([gt_tokens], pred_tokens, weights=(1, 0, 0, 0),
                               smoothing_function=_smooth))


def _abstained(output: str) -> bool:
    o = output.lower()
    return ("no information available" in o) or ("not mentioned" in o)


def score_one(category: int, prediction: str, answer: str) -> tuple[float, float]:
    """Return (f1, bleu1) for a single QA pair following the official dispatch."""
    prediction = str(prediction)
    answer = str(answer)
    if category == 5:
        v = 1.0 if _abstained(prediction) else 0.0
        return v, v
    if category == 3:
        answer = answer.split(";")[0].strip()
    if category == 1:
        return f1_multi(prediction, answer), bleu1_score(prediction, answer)
    # categories 2, 3, 4
    return f1_score(prediction, answer), bleu1_score(prediction, answer)


def aggregate(records: list[dict]) -> dict:
    """records: list of {category, prediction, answer}. Returns per-category and
    weighted (excluding adversarial) F1/BLEU * 100."""
    from collections import defaultdict
    by_cat_f1 = defaultdict(list)
    by_cat_bleu = defaultdict(list)
    for r in records:
        cat = int(r["category"])
        gold = r.get("answer") if cat != 5 else r.get("adversarial_answer", "")
        f1, bleu = score_one(cat, r["prediction"], gold if gold is not None else "")
        by_cat_f1[cat].append(f1)
        by_cat_bleu[cat].append(bleu)

    out = {"per_category": {}}
    for cat in sorted(by_cat_f1):
        name = CATEGORY_NAMES.get(cat, str(cat))
        out["per_category"][name] = {
            "n": len(by_cat_f1[cat]),
            "f1": round(100 * float(np.mean(by_cat_f1[cat])), 2),
            "bleu1": round(100 * float(np.mean(by_cat_bleu[cat])), 2),
        }
    # weighted average over non-adversarial categories (1,2,3,4)
    num_f1 = den = num_bleu = 0.0
    for cat in (1, 2, 3, 4):
        if cat in by_cat_f1:
            n = len(by_cat_f1[cat])
            num_f1 += sum(by_cat_f1[cat])
            num_bleu += sum(by_cat_bleu[cat])
            den += n
    out["weighted"] = {
        "f1": round(100 * num_f1 / den, 2) if den else 0.0,
        "bleu1": round(100 * num_bleu / den, 2) if den else 0.0,
        "n": int(den),
    }
    return out
