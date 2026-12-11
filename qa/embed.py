"""Local embeddings (sentence-transformers) with a small disk-backed cache.

Used for (a) entity normalisation/merging, (b) entity linking fallback and
(c) chunk vector retrieval. No API cost.
"""

from __future__ import annotations

import hashlib
import json
import logging
from functools import lru_cache

import numpy as np

import config

log = logging.getLogger(__name__)

_MODEL = None
_CACHE_FILE = config.PROCESSED / "embed_cache.json"


def _model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer

        log.info("loading embedding model %s", config.EMBED_MODEL)
        _MODEL = SentenceTransformer(config.EMBED_MODEL)
    return _MODEL


def _load_cache() -> dict[str, list[float]]:
    if _CACHE_FILE.exists():
        try:
            return json.loads(_CACHE_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _save_cache(cache: dict[str, list[float]]) -> None:
    if len(cache) > 20000:  # keep the file bounded
        cache = dict(list(cache.items())[-15000:])
    _CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")


def encode(texts: list[str]) -> np.ndarray:
    """Encode texts to L2-normalised vectors (cached by content hash)."""
    texts = list(texts)
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    cache = _load_cache()
    keys = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
    missing = [t for t, k in zip(texts, keys) if k not in cache]
    if missing:
        vecs = _model().encode(missing, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        for t, k, v in zip(missing, [k for t, k in zip(texts, keys) if k not in cache], vecs):
            cache[k] = [round(float(x), 6) for x in v]
        _save_cache(cache)
    return np.array([cache[k] for k in keys], dtype=np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between a matrix and a vector (both L2-normalised)."""
    if a.size == 0 or b.size == 0:
        return np.zeros(0, dtype=np.float32)
    return a @ b


@lru_cache(maxsize=4096)
def encode_one(text: str) -> tuple[float, ...]:
    return tuple(float(x) for x in encode([text])[0])
