"""Embedding backends. A multilingual local model is used when available; a hashed n-gram embedder is the always-working fallback."""
from __future__ import annotations

import hashlib
import logging
import re
import threading

import numpy as np

from .. import config
from ..utils import STOPWORDS

log = logging.getLogger("audiomind.embed")


class HashEmbedder:
    """Deterministic lexical embedder (word + char-trigram hashing). Language-agnostic, no downloads."""
    id = "hash1024"
    dim = 1024

    def embed(self, texts: list[str], kind: str = "passage") -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            t = (t or "").lower()
            words = [w for w in re.findall(r"\w+", t, flags=re.UNICODE)]
            feats = [w for w in words if w not in STOPWORDS and len(w) > 1]
            grams: list[str] = []
            for w in feats:
                if len(w) >= 6:
                    grams.append(w[:5])  # crude stemming: shared prefixes
                if not w.isascii():
                    grams += [w[j:j + 3] for j in range(max(1, len(w) - 2))]
            for f, wt in [(f, 1.0) for f in feats] + [(g, 0.5) for g in grams]:
                h = int(hashlib.md5(f.encode()).hexdigest()[:8], 16)
                out[i, h % self.dim] += wt
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


class LocalEmbedder:
    """Multilingual sentence embeddings via fastembed (ONNX, CPU). Downloads the model on first use."""
    MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    id = "fastembed-mminilm"
    dim = 384

    def __init__(self) -> None:
        from fastembed import TextEmbedding  # type: ignore
        self.model = TextEmbedding(self.MODEL, cache_dir=str(config.settings.data_dir / "models"))
        list(self.model.embed(["warm-up"]))

    def embed(self, texts: list[str], kind: str = "passage") -> np.ndarray:
        arr = np.array(list(self.model.embed([t or " " for t in texts])), dtype=np.float32)
        n = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.clip(n, 1e-9, None)


_lock = threading.Lock()
_emb = None


def get_embedder():
    global _emb
    with _lock:
        if _emb is not None:
            return _emb
        mode = config.settings.embed_provider
        if mode in ("auto", "local"):
            try:
                _emb = LocalEmbedder()
                log.info("Embeddings: local multilingual model")
            except Exception as e:  # noqa: BLE001
                log.warning("Local embedding model unavailable (%s); using hashed lexical embeddings", str(e)[:120])
        if _emb is None:
            _emb = HashEmbedder()
        return _emb


def reset_embedder() -> None:
    global _emb
    _emb = None
