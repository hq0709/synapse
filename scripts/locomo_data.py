"""LoCoMo data loading: turn extraction and QA extraction."""
from __future__ import annotations
import json
import re

from synapse.builder import parse_locomo_datetime


def _session_num(key: str) -> int:
    m = re.search(r"session_(\d+)$", key)
    return int(m.group(1)) if m else 0


def load_conversations(path: str) -> list[dict]:
    return json.load(open(path))


def extract_turns(conv_obj: dict) -> tuple[list[dict], tuple[str, str]]:
    """Return (ordered turns, (speaker_a, speaker_b)).

    Each turn: {text, speaker, dia_id, session, date_str, ts}.
    Multimodal turns fold their BLIP caption into the text (LoCoMo convention).
    """
    conv = conv_obj["conversation"]
    sa, sb = conv.get("speaker_a", "A"), conv.get("speaker_b", "B")
    sess_keys = sorted([k for k in conv
                        if k.startswith("session") and "date_time" not in k],
                       key=_session_num)
    turns = []
    for k in sess_keys:
        snum = _session_num(k)
        dt_raw = conv.get(f"{k}_date_time", "")
        ts, date_str = parse_locomo_datetime(dt_raw)
        for li, t in enumerate(conv[k]):
            text = t.get("text", "") or ""
            cap = t.get("blip_caption")
            if cap:
                text = f"{text} [shares an image: {cap}]".strip()
            turns.append({
                "text": text,
                "speaker": t.get("speaker", ""),
                "dia_id": t.get("dia_id", ""),
                "session": snum,
                "date_str": date_str,
                # small intra-session offset preserves turn order; decay ~0 within a session
                "ts": ts + li * 1e-4,
            })
    return turns, (sa, sb)


def extract_qa(conv_obj: dict) -> list[dict]:
    out = []
    for q in conv_obj["qa"]:
        out.append({
            "question": q.get("question", ""),
            "answer": q.get("answer"),
            "adversarial_answer": q.get("adversarial_answer"),
            "category": int(q.get("category", 0)),
            "evidence": q.get("evidence", []),
        })
    return out
