# SYNAPSE — LoCoMo benchmark report (public release)

Benchmark report for the released codebase. All runs: full LoCoMo
(10 conversations, 1,986 QA; 1,540 non-adversarial), GPT-4o-mini @
temperature 0.1, `all-MiniLM-L6-v2` embeddings, paper-default hyperparameters
(Table 6). Metrics are the official LoCoMo F1 / BLEU-1 (`scripts/metrics.py`,
faithful port), weighted over categories 1–4 exactly as the paper's
"Performance" column. Judge = LLM-as-a-Judge semantic score 0–100
(`scripts/judge.py`), format-insensitive. This is a clean-room
re-implementation prepared for open-sourcing; numbers are reported as this
codebase produces them and may differ from the camera-ready tables.

## Main results

Three category-blind operating points, differing only in the answer-stage
abstention strength (SYNAPSE's §3.4 "feeling-of-knowing" axis). No prompt
contains any rule derived from gold answers.

| Operating point | Multi-Hop F1 | Temporal F1 | Open-Dom. F1 | Single-Hop F1 | **Weighted F1** | Weighted BLEU-1 | Adversarial F1 | Judge (1–4) |
|---|---|---|---|---|---|---|---|---|
| **plain** — official LoCoMo `QA_PROMPT` verbatim (baseline-identical) | 48.6 | 24.3 | 16.6 | 25.5 | **37.3** | 29.9 | 1.8 | **63.5** |
| **gentle** — + one generic abstention sentence + temporal grounding | 48.9 | 36.7 | 6.8 | 24.4 | **39.3** | 33.4 | 80.7 | 57.8 |
| **strict** — paper-verbatim §3.4 FOK ("Is this EXPLICITLY mentioned?") | 46.5 | 15.1 | 5.1 | 21.4 | **32.8** | 27.3 | 92.8 | 50.1 |
| *Paper (Table 1)* | *35.7* | *50.1* | *25.9* | *48.9* | ***40.5*** | *32.6* | *96.6* | *80.7 (Table 10)* |

**Headline comparison.** The gentle operating point reaches weighted F1 39.3
vs the camera-ready 40.5 (−1.2) with a *higher* weighted BLEU-1 (33.4 vs
32.6). **Multi-Hop — the method's central claim — comes out stronger in this
release: 48.9 F1 vs the camera-ready 35.7 (+13.2)**, consistent with the
retrieval measurements (spreading activation lifts multi-hop evidence
recall@30 from 0.69 to 0.87).

**Category profile differs from the camera-ready.** This release is much
stronger on Multi-Hop and weaker on Temporal / Single-Hop. The judge scores
show part of the Temporal gap is surface-form (relative-date answers that
token-F1 partially credits and the judge cannot verify), and part is genuine
(evidence dates need arithmetic the backbone often skips).

**The precision/recall trade-off of abstention.** Moving plain → gentle →
strict monotonically raises Adversarial F1 (1.8 → 80.7 → 92.8) while
monotonically lowering the judge score on answerable categories
(63.5 → 57.8 → 50.1); Open-Domain (likelihood-inference questions) is the
main casualty. The camera-ready reports 96.6 adversarial with <2.5% false
refusals; this release does not achieve that combination from the raw gate
signal alone (see note 2 below).

## Implementation notes (measured)

1. **The literal Eq. 2–4 read-out cannot rank.** The sigmoid (γ=5, θ=0.5)
   saturates: nearly every node lands on the floor σ(−γθ)=0.076, erasing the
   ranking gradient (recall@30 0.71, *below* the 0.73 vectors-only baseline).
   Ranking by linear spreading energy (Eq. 2 accumulated over T steps,
   PPR-style à la HippoRAG, which the paper cites) achieves the paper's
   claimed behaviour: overall recall@30 0.85, multi-hop 0.87.
   *(reproduce: `scripts/diagnostics/activation_readout_sweep.py`)*
2. **The activation-energy confidence gate does not separate adversarial
   queries on LoCoMo.** Measured on conv-26 with the shipped configuration:
   the C_ret distributions of answerable and adversarial questions almost
   coincide (median 0.076 vs 0.079; adversarial is even slightly *higher* on
   average, 0.138 vs 0.100), because LoCoMo adversarial questions are
   deliberately plausible while genuine multi-hop evidence is semantically
   distant. At τ_gate=0.12 the gate falsely refuses **80.9%** of answerable
   questions while rejecting only 53.2% of adversarial ones (the camera-ready
   reports a 2.1% false-refusal rate with 96.6 adversarial F1). No threshold
   gives a usable operating point in this release, so the gate ships
   disabled; adversarial rejection comes entirely from §3.4 verification
   prompting.
   *(reproduce: `scripts/diagnostics/confidence_gate_analysis.py`)*
3. **Algorithm 1 association threshold is self-contradictory.** Line 25
   requires cosine > 0.92 for an association edge, but line 14 merges any
   concept pair above 0.92, so the condition is unsatisfiable. We use 0.5
   with the Top-K(15) gate.

## Methodological note on prompt fairness

Development runs that tuned answer-format instructions against inspected gold
answers (date formats, Yes/No templates, list formats) reached weighted F1
45.4 — ~6 points above the fair number. Those numbers are deliberately
excluded from this report: all released prompts contain no gold-derived rules,
and the judge metric is reported to remove residual format effects.

## Retrieval mechanism ablation (no LLM in the loop)

Gold-evidence recall@30 over all 1,516 evidenced non-adversarial questions
(see `results/recall_ablation.json`):

| Variant | λ (sem, act, PR) | Multi-Hop | Temporal | Open-Dom. | Single-Hop | All |
|---|---|---|---|---|---|---|
| Full triple-signal | (0.5, 0.3, 0.2) | **0.841** | **0.791** | **0.596** | **0.776** | **0.804** |
| (−) Activation | (0.7, 0.0, 0.3) | 0.663 | 0.659 | 0.494 | 0.733 | 0.666 |
| Vectors only | (1.0, 0.0, 0.0) | 0.679 | 0.675 | 0.517 | 0.758 | 0.683 |

Spreading activation contributes **+12.1 points of evidence recall overall and
+16.2 on Multi-Hop** over pure vector similarity — the paper's central
mechanism claim, reproduced quantitatively. PageRank without activation is
slightly *worse* than vectors alone; the structural prior only helps in concert
with the activation signal (matching the paper's description of their
orthogonal roles).

End-to-end QA ablation (all with the identical *plain* official prompt, so the
only difference is what gets retrieved):

| Variant | Multi-Hop F1 | Temporal F1 | Open-Dom. F1 | Single-Hop F1 | Weighted F1 |
|---|---|---|---|---|---|
| Full triple-signal | **48.6** | **24.3** | **16.6** | **25.5** | **37.3** |
| (−) Activation | 39.0 | 21.5 | 13.9 | 21.8 | 30.6 |
| Vectors only | 40.6 | 21.8 | 12.7 | 22.1 | 31.6 |
| *Paper Table 3* | *(full 35.7 → vec-only 27.5)* | | | | *(40.5 → 30.5 → 25.2)* |

The macro pattern of the paper's Table 3 reproduces: removing activation
dynamics costs ~6 weighted-F1 points end-to-end (paper: ~10), with the largest
drop on Multi-Hop (−9.6).

## Efficiency

~1,200 prompt tokens per query (k=30 retrieved snippets; paper reports ~814),
~8 completion tokens per answered query. Graph construction: one extraction
call per 5-turn window (≈118 calls per conversation), amortized once per agent
lifetime. End-to-end QA latency is dominated by one GPT-4o-mini call.

## Reproduce

```bash
.venv/bin/python scripts/run_locomo.py --convs all --qa-mode gentle --tag headline
.venv/bin/python scripts/judge.py --dir results --tag judge_headline
.venv/bin/python scripts/eval_recall.py
.venv/bin/python scripts/ablation.py --mode no-activation
# diagnostics behind findings 1 and 2
.venv/bin/python scripts/diagnostics/activation_readout_sweep.py
.venv/bin/python scripts/diagnostics/confidence_gate_analysis.py
```

Raw per-question predictions for every operating point are written to
`results/<operating_point>/pred_conv*.jsonl` (excluded from the repository);
the aggregate summaries in `results/*.json` are committed for reference.
