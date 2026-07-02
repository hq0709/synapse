"""Top-level SYNAPSE memory: build the graph, then answer queries with
spreading-activation retrieval + uncertainty-aware rejection (Section 3.4)."""
from __future__ import annotations
from dataclasses import dataclass

from .config import SynapseConfig, DEFAULT
from .embeddings import Encoder
from .llm import LLM
from .builder import GraphBuilder
from .retrieval import RetrievalEngine

_ABSTAIN = "No information available."


@dataclass
class QueryOutput:
    answer: str
    confidence: float
    retrieved_dia_ids: list[str]
    rejected: bool
    context: str


class SynapseMemory:
    def __init__(self, cfg: SynapseConfig | None = None, encoder: Encoder | None = None,
                 llm: LLM | None = None, assoc_threshold: float = 0.5,
                 use_llm_extraction: bool = True, speakers: tuple[str, str] = ("A", "B")):
        self.cfg = cfg or DEFAULT
        self.enc = encoder or Encoder(self.cfg.embed_model)
        self.llm = llm or LLM(self.cfg.llm_model, self.cfg.llm_temperature)
        self.speakers = speakers
        self.builder = GraphBuilder(self.cfg, self.enc, self.llm,
                                    assoc_threshold=assoc_threshold,
                                    use_llm_extraction=use_llm_extraction)
        self.graph = None
        self.retr: RetrievalEngine | None = None

    def build(self, turns: list[dict]):
        self.graph = self.builder.build(turns)
        self.retr = RetrievalEngine(self.graph, self.cfg, self.enc)
        return self.graph.summary()

    def _assemble_context(self, episodic_ids: list[str]) -> str:
        lines = []
        for eid in episodic_ids:
            n = self.graph.nodes[eid]
            lines.append(f"[{n.date_str}] {n.content}")
        return "\n".join(lines)

    def query(self, question: str) -> QueryOutput:
        assert self.retr is not None, "call build() first"
        res = self.retr.retrieve(question)
        dia_ids = [self.graph.nodes[i].dia_id for i in res.episodic_ids]

        # (1) Confidence-based gating (Section 3.4)
        if self.cfg.enable_gating and res.confidence < self.cfg.tau_gate:
            return QueryOutput(answer=_ABSTAIN, confidence=res.confidence,
                               retrieved_dia_ids=dia_ids, rejected=True, context="")

        context = self._assemble_context(res.episodic_ids)
        # (2) Answer generation under the configured operating point
        # ('plain' = official prompt, 'gentle' = +abstention, 'strict' = FOK).
        answer = self.llm.answer(question, context, self.speakers[0], self.speakers[1],
                                 mode=self.cfg.qa_mode)
        rejected = ("no information available" in answer.lower()
                    or "not mentioned" in answer.lower())
        return QueryOutput(answer=answer, confidence=res.confidence,
                           retrieved_dia_ids=dia_ids, rejected=rejected, context=context)

    def flush_caches(self):
        self.enc.flush()
        self.llm.flush()
