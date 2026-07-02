"""Sentence encoder wrapper with an on-disk + in-memory cache.

Uses `all-MiniLM-L6-v2` (384-dim) exactly as specified in the paper. All
embeddings are L2-normalized so that a dot product == cosine similarity.
"""
from __future__ import annotations
import hashlib
import os
import pickle
import threading
from typing import Iterable

import numpy as np


class Encoder:
    _model_cache: dict = {}
    _lock = threading.Lock()

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", cache_dir: str | None = None):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._mem: dict[str, np.ndarray] = {}
        self._disk_path = None
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            safe = model_name.replace("/", "_")
            self._disk_path = os.path.join(cache_dir, f"emb_{safe}.pkl")
            if os.path.exists(self._disk_path):
                try:
                    with open(self._disk_path, "rb") as f:
                        self._mem = pickle.load(f)
                except Exception:
                    self._mem = {}
        self._model = None  # lazy

    # -- lazy shared model load (a single model instance per process) --
    @property
    def model(self):
        if self._model is None:
            with Encoder._lock:
                if self.model_name not in Encoder._model_cache:
                    from sentence_transformers import SentenceTransformer
                    Encoder._model_cache[self.model_name] = SentenceTransformer(self.model_name)
                self._model = Encoder._model_cache[self.model_name]
        return self._model

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def encode(self, texts: Iterable[str], batch_size: int = 256) -> np.ndarray:
        """Return an (N, dim) float32 array of L2-normalized embeddings."""
        texts = list(texts)
        out: list[np.ndarray | None] = [None] * len(texts)
        missing_idx, missing_txt = [], []
        for i, t in enumerate(texts):
            k = self._key(t)
            v = self._mem.get(k)
            if v is None:
                missing_idx.append(i)
                missing_txt.append(t)
            else:
                out[i] = v
        if missing_txt:
            vecs = self.model.encode(
                missing_txt, batch_size=batch_size, normalize_embeddings=True,
                show_progress_bar=False, convert_to_numpy=True,
            ).astype(np.float32)
            for j, i in enumerate(missing_idx):
                v = vecs[j]
                out[i] = v
                self._mem[self._key(texts[i])] = v
        return np.vstack(out) if out else np.zeros((0, 384), dtype=np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

    def flush(self):
        if self._disk_path:
            with Encoder._lock:
                snapshot = dict(self._mem)          # avoid "changed size during iteration"
            with open(self._disk_path, "wb") as f:
                pickle.dump(snapshot, f)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity for (already-normalized) vectors; robust to non-normalized."""
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))
