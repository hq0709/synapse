"""OpenAI GPT-4o-mini wrapper: semantic extraction, QA generation, verification.

Includes an on-disk response cache (keyed by a hash of the full request) so
that re-running an experiment does not re-pay for identical calls, and simple
exponential-backoff retries.
"""
from __future__ import annotations
import hashlib
import json
import os
import pickle
import threading
import time
from typing import Any

# ----------------------------- Prompts --------------------------------------

# Semantic extraction prompt --- verbatim structure from Figure 3 of the paper
# ("LLM Prompt: Graph Construction"). Enforces a strict Reason-then-Extract
# (Chain-of-Thought) workflow and categorizes memories into cognitive types.
EXTRACTION_SYSTEM = (
    "You are an expert knowledge engineer building a semantic graph from "
    "conversation history. Your goal is to consolidate episodic details into "
    "structured knowledge nodes."
)

EXTRACTION_USER_TEMPLATE = """Input Context: {n} recent conversation turns.

--- CONVERSATION WINDOW ---
{window}
--- END WINDOW ---

Existing anchor concepts already in the graph (may be empty):
{anchors}

Reasoning (Chain of Thought):
1. Analyze: Identify new facts not present in previous context.
2. Classify: Categorize facts into Identity, Preference, Event, or Technical.
3. Extract: Form canonical node names (e.g., "likes camping" -> "Camping Preference").

Task 1: Node Extraction. Produce a list of concept nodes. Each node has:
  "name" (canonical concept name, a short noun phrase),
  "type" (one of Identity | Preference | Event | Technical),
  "confidence" (0.0-1.0).

Task 2: Edge Formation. Link new nodes to existing anchors or to each other.
Each edge has "src", "rel" (a short UPPER_CASE relation), "tgt", "w" (0.0-1.0).

Respond with ONLY a JSON object of the exact form:
{{"nodes": [{{"name": "...", "type": "...", "confidence": 0.9}}],
  "edges": [{{"src": "...", "rel": "...", "tgt": "...", "w": 0.8}}]}}
"""

# QA generation --- the OFFICIAL LoCoMo QA prompt (task_eval/gpt_utils.py,
# QA_PROMPT), used verbatim so the comparison with published baselines is fair.
# The retrieved-memory framing replaces the full conversation dump, which is the
# method under test; the instruction itself is unchanged.
QA_SYSTEM = (
    "You are a helpful assistant answering questions about a conversation "
    "between {sa} and {sb} based on retrieved snippets of that conversation. "
    "Each snippet is prefixed with the date on which it was said."
)

# Three operating points for the answer stage, all category-blind:
#   plain  : the official LoCoMo QA_PROMPT verbatim (no abstention option) --
#            exactly what the published baselines use for categories 1-4.
#   gentle : official prompt + one generic abstention sentence (soft FOK).
#   strict : paper-verbatim Section-3.4 verification ("EXPLICITLY mentioned").
QA_USER_PLAIN = """{context}

Based on the above context, write an answer in the form of a short phrase for \
the following question. Answer with exact words from the context whenever possible.

Question: {question} Short answer:"""

# Temporal grounding sentence: resolving relative time expressions against the
# snippet timestamp is a correctness requirement of answering from externalized
# dated memory (a snippet saying "yesterday" dated 8 May objectively means
# 7 May), and matches the paper's own system outputs (Table 11). It prescribes
# no output format.
_TEMPORAL_GROUNDING = (
    "When a question asks about time, resolve relative time expressions in the "
    "context (such as 'yesterday' or 'last week') against the date shown on "
    "that snippet, and answer with the resulting date or duration."
)

QA_USER_TEMPLATE = """{context}

Based on the above context, write an answer in the form of a short phrase for \
the following question. Answer with exact words from the context whenever possible.
""" + _TEMPORAL_GROUNDING + """
If the context does not contain the information needed to answer the question, \
output 'Not mentioned'.

Question: {question} Short answer:"""

# SYNAPSE's Explicit Verification Prompting (Section 3.4). The paper specifies
# the verification instruction verbatim: "Is this EXPLICITLY mentioned? If not,
# output 'Not mentioned'." It is appended to the same official QA instruction.
VERIFY_USER_TEMPLATE = """{context}

Based on the above context, write an answer in the form of a short phrase for \
the following question. Answer with exact words from the context whenever possible.
""" + _TEMPORAL_GROUNDING + """
Is this EXPLICITLY mentioned in the context? If not, output 'Not mentioned'.

Question: {question} Short answer:"""


class LLM:
    _lock = threading.Lock()

    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.1,
                 cache_dir: str | None = None, api_key: str | None = None):
        self.model = model
        self.temperature = temperature
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self.cache_dir = cache_dir
        self._cache: dict[str, str] = {}
        self._wlock = threading.Lock()
        self._disk_path = None
        self.n_calls = 0
        self.n_cache_hits = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            self._disk_path = os.path.join(cache_dir, f"llm_{model}.pkl")
            if os.path.exists(self._disk_path):
                try:
                    with open(self._disk_path, "rb") as f:
                        self._cache = pickle.load(f)
                except Exception:
                    self._cache = {}

    def _key(self, messages, max_tokens, response_format) -> str:
        payload = json.dumps(
            {"m": self.model, "t": self.temperature, "msg": messages,
             "mt": max_tokens, "rf": response_format},
            sort_keys=True,
        )
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()

    def chat(self, messages: list[dict], max_tokens: int = 256,
             response_format: dict | None = None, use_cache: bool = True) -> str:
        key = self._key(messages, max_tokens, response_format)
        if use_cache:
            with self._wlock:
                if key in self._cache:
                    self.n_cache_hits += 1
                    return self._cache[key]
        last_err = None
        for attempt in range(6):
            try:
                kwargs: dict[str, Any] = dict(
                    model=self.model, messages=messages,
                    temperature=self.temperature, max_tokens=max_tokens,
                )
                if response_format:
                    kwargs["response_format"] = response_format
                resp = self.client.chat.completions.create(**kwargs)
                text = resp.choices[0].message.content or ""
                with self._wlock:
                    self.n_calls += 1
                    if resp.usage:
                        self.prompt_tokens += resp.usage.prompt_tokens
                        self.completion_tokens += resp.usage.completion_tokens
                    self._cache[key] = text
                return text
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(min(2 ** attempt, 30))
        raise RuntimeError(f"LLM call failed after retries: {last_err}")

    # ------------------------ high-level helpers -------------------------
    def extract_semantic(self, window_text: str, anchors: list[str], n: int) -> dict:
        anchors_s = ", ".join(anchors[:40]) if anchors else "(none)"
        messages = [
            {"role": "system", "content": EXTRACTION_SYSTEM},
            {"role": "user", "content": EXTRACTION_USER_TEMPLATE.format(
                n=n, window=window_text, anchors=anchors_s)},
        ]
        raw = self.chat(messages, max_tokens=800,
                        response_format={"type": "json_object"})
        try:
            data = json.loads(raw)
        except Exception:
            return {"nodes": [], "edges": []}
        nodes = data.get("nodes", []) or []
        edges = data.get("edges", []) or []
        # sanitize
        clean_nodes = []
        for nd in nodes:
            name = str(nd.get("name", "")).strip()
            if not name:
                continue
            clean_nodes.append({
                "name": name,
                "type": str(nd.get("type", "Concept")).strip() or "Concept",
                "confidence": float(nd.get("confidence", 0.8) or 0.8),
            })
        clean_edges = []
        for ed in edges:
            src = str(ed.get("src", "")).strip()
            tgt = str(ed.get("tgt", "")).strip()
            if not src or not tgt:
                continue
            try:
                w = float(ed.get("w", 0.8))
            except Exception:
                w = 0.8
            clean_edges.append({"src": src, "tgt": tgt,
                                "rel": str(ed.get("rel", "RELATED")).strip() or "RELATED",
                                "w": max(0.0, min(1.0, w))})
        return {"nodes": clean_nodes, "edges": clean_edges}

    def answer(self, question: str, context: str, sa: str, sb: str,
               mode: str = "gentle") -> str:
        tmpl = {"plain": QA_USER_PLAIN, "gentle": QA_USER_TEMPLATE,
                "strict": VERIFY_USER_TEMPLATE}[mode]
        user = tmpl.format(context=context, question=question)
        messages = [{"role": "system", "content": QA_SYSTEM.format(sa=sa, sb=sb)},
                    {"role": "user", "content": user}]
        return self.chat(messages, max_tokens=64).strip()

    def flush(self):
        if self._disk_path:
            with self._wlock:
                snapshot = dict(self._cache)        # avoid "changed size during iteration"
            with open(self._disk_path, "wb") as f:
                pickle.dump(snapshot, f)
