"""Offline smoke test — verifies the full pipeline WITHOUT any OpenAI calls.

Builds an episodic-only graph (LLM extraction disabled) on a slice of one
LoCoMo conversation, runs dual-trigger retrieval + spreading activation, and
checks the official metric implementation. Requires only the embedding model
(downloaded from the HuggingFace Hub on first run) and data/locomo10.json.

Usage:
  python scripts/smoke_test.py
"""
from __future__ import annotations
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from synapse import SynapseConfig, Encoder  # noqa: E402
from synapse.builder import GraphBuilder  # noqa: E402
from synapse.retrieval import RetrievalEngine  # noqa: E402
from scripts.locomo_data import load_conversations, extract_turns, extract_qa  # noqa: E402
from scripts import metrics  # noqa: E402


def main():
    cfg = SynapseConfig()
    enc = Encoder(cfg.embed_model, cache_dir=os.path.join(ROOT, "cache"))
    data = load_conversations(os.path.join(ROOT, "data/locomo10.json"))
    turns, spk = extract_turns(data[0])
    assert len(turns) > 100 and spk[0], "data loading failed"

    t0 = time.time()
    builder = GraphBuilder(cfg, enc, llm=None, use_llm_extraction=False)
    g = builder.build(turns[:120])
    s = g.summary()
    assert s["episodic"] == 120 and s["edges"] >= 119, s
    print(f"[graph] {s} built in {time.time() - t0:.1f}s")

    retr = RetrievalEngine(g, cfg, enc)
    q = extract_qa(data[0])[0]
    res = retr.retrieve(q["question"])
    assert len(res.episodic_ids) == cfg.retrieval_topk
    assert 0.0 <= res.confidence <= 1.0
    top = [g.nodes[i].dia_id for i in res.episodic_ids[:5]]
    print(f"[retrieval] Q: {q['question']!r} -> top dia_ids {top}, "
          f"confidence={res.confidence:.3f}")

    assert metrics.f1_score("mental health", "mental health") == 1.0
    assert abs(metrics.f1_score("the mental health issue", "mental health") - 0.8) < 1e-9
    assert metrics.score_one(5, "No information available.", "x") == (1.0, 1.0)
    assert metrics.score_one(5, "She has a dog", "x") == (0.0, 0.0)
    print("[metrics] official F1 dispatch OK")

    enc.flush()
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
