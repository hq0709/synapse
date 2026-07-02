# SYNAPSE

Official implementation of

> **SYNAPSE: Empowering LLM Agents with Episodic-Semantic Memory via
> Spreading Activation**
> *Findings of the Association for Computational Linguistics: ACL 2026*

evaluated on the **[LoCoMo](https://github.com/snap-research/locomo)**
long-term conversational-memory benchmark (10 conversations, ~600 turns each,
1,986 QA pairs).

SYNAPSE models agent memory as a unified graph of *episodic* nodes (raw
conversation turns) and *semantic* nodes (LLM-extracted concepts). At query
time, energy is injected at dual-trigger anchors (BM25 + dense retrieval) and
propagated along temporal / abstraction / association edges (spreading
activation with fan effect and lateral inhibition); retrieval fuses semantic
similarity, activation, and PageRank into a single relevance score.

This repository is a clean-room public release of the method: it was
re-implemented from the paper's specification for open-sourcing, with every
resolved design detail documented below and in [RESULTS.md](RESULTS.md).
Benchmark numbers produced by this codebase are reported as-is and may differ
slightly from the camera-ready tables.

## Results at a glance

Full LoCoMo, GPT-4o-mini backbone, official LoCoMo F1/BLEU-1 metrics
(weighted over the four non-adversarial categories, as in the paper):

| | Weighted F1 | Weighted BLEU-1 | Multi-Hop F1 | Adversarial F1 | LLM-Judge (1–4) |
|---|---|---|---|---|---|
| Paper (Table 1) | 40.5 | 32.6 | 35.7 | 96.6 | 80.7 |
| **This release — gentle** | 39.3 | **33.4** | **48.9** | 80.7 | 57.8 |
| This release — strict FOK | 32.8 | 27.3 | 46.5 | **92.8** | 50.1 |

Mechanism check (retrieval only, no LLM confound): spreading activation lifts
gold-evidence recall@30 from **0.683** (vectors only) to **0.804** overall and
from 0.679 to **0.841** on Multi-Hop. Full tables and ablations:
[RESULTS.md](RESULTS.md).

## Repository layout

```
synapse/                     core library (maps 1:1 to the paper)
├── config.py                all hyperparameters (paper Table 6 defaults)
├── embeddings.py            all-MiniLM-L6-v2 encoder + disk cache
├── llm.py                   GPT wrapper; extraction prompt (Fig. 3); QA prompts
├── graph.py                 episodic-semantic graph (3 edge types)
├── builder.py               incremental construction (Algorithm 1)
├── activation.py            spreading activation (Eqs. 1-4) + linear read-out
├── retrieval.py             dual-trigger anchors, PageRank, hybrid score (Eq. 5)
└── memory.py                build / query orchestration, rejection (§3.4)

scripts/                     experiments & evaluation
├── download_data.py         fetch LoCoMo (data is not redistributed here)
├── run_locomo.py            main benchmark runner
├── metrics.py               official LoCoMo F1 / BLEU-1 (faithful port)
├── judge.py                 LLM-as-a-Judge semantic scoring (paper Table 10)
├── eval_recall.py           retrieval-only ablation (recall@k, no LLM)
├── ablation.py              end-to-end QA ablations (paper Table 3, macro rows)
├── smoke_test.py            offline pipeline test (no API key needed)
├── locomo_data.py           dataset loading helpers
└── diagnostics/
    ├── activation_readout_sweep.py    activation read-out comparison
    └── confidence_gate_analysis.py    gate-signal separability analysis

results/                     summary JSONs from our runs (predictions gitignored)
```

## Installation

```bash
git clone https://github.com/hq0709/synapse && cd synapse
uv venv --python 3.12 .venv                 # or: python3 -m venv .venv
uv pip install -r requirements.txt          # or: .venv/bin/pip install -r requirements.txt
cp .env.example .env                        # then put your OpenAI key in .env
.venv/bin/python scripts/download_data.py   # fetch LoCoMo
.venv/bin/python scripts/smoke_test.py      # offline sanity check (no API calls)
```

## Reproducing the results

```bash
# 1. main benchmark (~2,000 QA; ~$1.5 of GPT-4o-mini with a cold cache)
.venv/bin/python scripts/run_locomo.py --convs all --workers 6 --qa-workers 8 \
    --qa-mode gentle --tag headline

# 2. format-insensitive semantic evaluation
.venv/bin/python scripts/judge.py --dir results --tag judge_headline

# 3. mechanism ablations
.venv/bin/python scripts/eval_recall.py               # retrieval recall (no LLM)
.venv/bin/python scripts/ablation.py --mode no-activation
.venv/bin/python scripts/ablation.py --mode vectors-only

# 4. diagnostics behind the implementation notes
.venv/bin/python scripts/diagnostics/activation_readout_sweep.py
.venv/bin/python scripts/diagnostics/confidence_gate_analysis.py

# quick pilot (1 conversation, 60 questions)
.venv/bin/python scripts/run_locomo.py --convs 0 --max-qa 60 --tag pilot
```

Embeddings and LLM responses are cached under `cache/`, so re-runs and
hyperparameter sweeps are nearly free.

### QA operating points (`--qa-mode`)

The answer stage exposes the abstention axis of Section 3.4's
"feeling-of-knowing" as three operating points (all category-blind):

| mode | prompt | use case |
|---|---|---|
| `plain` | official LoCoMo `QA_PROMPT`, verbatim | strict comparability with published baselines on categories 1–4 |
| `gentle` (default) | + one generic abstention sentence + temporal grounding | balanced; headline configuration |
| `strict` | + Section 3.4 FOK check (*"Is this EXPLICITLY mentioned?"*) | maximum adversarial robustness |

## Evaluation protocol

- The QA prompt is the **official LoCoMo `QA_PROMPT` verbatim** — identical to
  what published baselines use; the only additions are the Section 3.4
  verification sentence and, in `gentle`/`strict`, a format-free
  temporal-grounding sentence (resolving "yesterday" against the snippet's
  date is a correctness requirement of dated memory).
- **No prompt rule is derived from inspecting gold answers.** Development runs
  that tuned answer formats against gold scored ~6 F1 higher and were
  deliberately discarded (see the methodological note in
  [RESULTS.md](RESULTS.md)).
- Because token-overlap F1 penalizes phrasing, we additionally report
  **LLM-as-a-Judge** scores (paper Table 10).

## Implementation notes

Three design details of the released implementation differ from a literal
reading of the paper's formulas; each is supported by a runnable diagnostic
(measurements in [RESULTS.md](RESULTS.md)):

1. **Activation ranking read-out.** The Eq. 4 sigmoid (γ=5, θ=0.5) saturates
   nodes toward the floor σ(−γθ) and is kept as the *confidence* read-out; the
   *ranking* signal inside Eq. 5 is the linear spreading energy of Eq. 2
   accumulated over T steps (PPR-style, cf. HippoRAG), which is what delivers
   the multi-hop recall gains.
   → `scripts/diagnostics/activation_readout_sweep.py`
2. **Confidence gate default.** On LoCoMo, the raw activation-energy signal
   does not separate adversarial from answerable queries (adversarial
   questions are deliberately plausible and activate the graph at least as
   strongly as distant multi-hop evidence). The hard gate therefore ships
   disabled (`enable_gating=False`); adversarial rejection is carried by the
   Section 3.4 verification prompting.
   → `scripts/diagnostics/confidence_gate_analysis.py`
3. **Association-edge threshold.** Algorithm 1's printed association threshold
   (cos > 0.92) is unsatisfiable alongside the 0.92 dedup-merge; the release
   uses 0.5 with the Top-K(15) sparsity gate.

## Data & attribution

- LoCoMo benchmark: [snap-research/locomo](https://github.com/snap-research/locomo)
  (Maharana et al., 2024). Downloaded at setup time, not redistributed.
- `scripts/metrics.py` is a faithful port of the official
  `task_eval/evaluation.py` scoring logic from that repository.

## Citation

If you use this code, please cite the paper:

```bibtex
@inproceedings{jiang2026synapse,
  title     = {{SYNAPSE}: Empowering {LLM} Agents with Episodic-Semantic Memory via Spreading Activation},
  author    = {Jiang, Hanqi and Chen, Junhao and Pan, Yi and Chen, Ling and You, Weihang and Zhou, Yifan and Zhang, Ruidong and Abate, Yohannes and Liu, Tianming},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2026},
  year      = {2026},
  publisher = {Association for Computational Linguistics}
}
```

## License

[MIT](LICENSE). The LoCoMo dataset remains under its authors' terms.
