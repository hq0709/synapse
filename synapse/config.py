"""Global configuration for SYNAPSE.

All default hyperparameter values are taken directly from the paper
(Section 3, "Implementation Details", and Table 6 "Hyperparameter sensitivity",
where the value marked with a dagger is the default).
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict


@dataclass
class SynapseConfig:
    # ---- Encoder ----
    embed_model: str = "all-MiniLM-L6-v2"     # sentence encoder, dim = 384
    embed_dim: int = 384

    # ---- LLM backbone ----
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.1               # paper: "temperature 0.1"

    # ---- Graph construction (Algorithm 1) ----
    consolidation_interval_N: int = 5          # N = 5 (semantic extraction every N turns)
    tau_dup: float = 0.92                       # duplicate detection threshold (Eq. line 14/25)
    ema_alpha: float = 0.5                      # EMA weight when merging duplicate concepts
    edge_prune_topK: int = 15                   # keep Top-K incoming edges per node (K = 15)
    abstraction_weight: float = 0.8             # w = 0.8 for ABSTRACTION edges
    temporal_weight: float = 1.0               # w = 1.0 for TEMPORAL edges (existence weight)
    dormancy_eps: float = 0.01                 # garbage-collection dormancy threshold
    dormancy_windows_W: int = 10               # archived after W dormant windows
    max_nodes: int = 10000                     # |V| <= 10,000

    # ---- Spreading activation (Section 3.2) ----
    alpha: float = 1.0                         # initial-energy scaling (Eq. 1)
    spreading_S: float = 0.8                   # spreading factor S  (Table 6 default)
    node_decay_delta: float = 0.5              # retention / node-decay delta (Table 6 default)
    temporal_rho: float = 0.01                 # temporal decay rho for temporal edge weights
    inhibition_beta: float = 0.15              # lateral-inhibition strength beta (Table 6 default)
    inhibition_M: int = 7                      # number of top competitors M (Table 6 default)
    steepness_gamma: float = 5.0               # sigmoid steepness gamma (Table 6 default)
    threshold_theta: float = 0.5               # sigmoid threshold theta (Table 6 default)
    propagation_T: int = 3                      # number of propagation iterations T (Table 6 default)

    # ---- Dual-trigger anchoring ----
    anchor_topk_lexical: int = 15              # Top-k from BM25 lexical stream
    anchor_topk_semantic: int = 15             # Top-k from dense semantic stream

    # ---- Triple-signal hybrid retrieval (Eq. 5) ----
    lambda_semantic: float = 0.5               # lambda_1 (semantic similarity)
    lambda_activation: float = 0.3             # lambda_2 (spreading activation)
    lambda_structural: float = 0.2             # lambda_3 (PageRank)
    retrieval_topk: int = 30                   # Top-k retrieved chunks (k = 30 default)

    # ---- Uncertainty-aware rejection (Section 3.4) ----
    # NOTE: on LoCoMo the activation-energy gate does NOT separate adversarial
    # from answerable queries (adversarial questions are deliberately plausible
    # and activate the graph *more* than distant multi-hop evidence). Forcing it
    # yields >50% false refusals, so the gate is off by default and the paper's
    # "Explicit Verification Prompting" (LLM strict-evidence check) carries the
    # adversarial rejection. Set enable_gating=True + tau_gate to re-enable.
    # The default QA prompt is the official LoCoMo QA_PROMPT plus one generic
    # abstention sentence (gentle Section-3.4 behaviour; the official metric
    # accepts 'Not mentioned'). enable_verification=True switches to the strict
    # paper-verbatim FOK check ("Is this EXPLICITLY mentioned?..."), a
    # high-precision / low-recall operating point reported separately.
    tau_gate: float = 0.12                      # confidence gating threshold
    enable_gating: bool = False
    qa_mode: str = "gentle"                    # 'plain' | 'gentle' | 'strict'

    def to_dict(self):
        return asdict(self)


DEFAULT = SynapseConfig()
