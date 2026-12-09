"""Embedding backends.

* ``LocalEmbedder`` - offline stand-in: TF-IDF (1-2 grams) -> truncated SVD (LSA) -> L2 normalised dense vectors.
  Dimensionality is configurable, so the "embedding dimension" experiment also works without any API.
* ``GeminiEmbedder`` - ``gemini-embedding-001`` through google-genai, with Matryoshka dimensionality
  (``output_dimensionality``). Vectors below 3072 dims are not unit length, so they are normalised here.
"""
from __future__ import annotations

import time
from typing import Protocol, Sequence

import numpy as np

from .config import EMBED_MODEL
from .textutil import approx_tokens


class Embedder(Protocol):
    dim: int
    tokens_used: int

    def fit_docs(self, texts: Sequence[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _unit(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


class LocalEmbedder:
    def __init__(self, dim: int = 128, seed: int = 0):
        self.requested_dim = dim
        self.dim = dim
        self.seed = seed
        self.tokens_used = 0
        self._vec = None
        self._svd = None

    def fit_docs(self, texts: Sequence[str]) -> np.ndarray:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), stop_words="english", min_df=1,
                                    token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9]+\b")
        X = self._vec.fit_transform(texts)
        k = max(2, min(self.requested_dim, X.shape[0] - 1, X.shape[1] - 1))
        self.dim = k
        self._svd = TruncatedSVD(n_components=k, random_state=self.seed)
        return _unit(self._svd.fit_transform(X))

    def embed_query(self, text: str) -> np.ndarray:
        q = self._svd.transform(self._vec.transform([text]))
        return _unit(q)[0]


class GeminiEmbedder:
    BATCH = 50

    def __init__(self, dim: int = 768, client=None, model: str = EMBED_MODEL, sleep: float = 0.0):
        self.dim = dim
        self.model = model
        self.tokens_used = 0            # estimated (embed_content does not report usage)
        self._sleep = sleep
        if client is None:
            import os
            from google import genai
            key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
            if not key:
                raise RuntimeError("GOOGLE_API_KEY is not set (put it in .env)")
            client = genai.Client(api_key=key)
        self.client = client

    def _embed(self, texts: Sequence[str], task_type: str) -> np.ndarray:
        from google.genai import types
        out: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH):
            batch = list(texts[i:i + self.BATCH])
            for attempt in range(6):
                try:
                    res = self.client.models.embed_content(
                        model=self.model, contents=batch,
                        config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dim))
                    break
                except Exception as e:  # rate limit / transient
                    if attempt == 5 or not any(s in str(e) for s in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                        raise
                    time.sleep(2 ** attempt)
            out.extend(e.values for e in res.embeddings)
            self.tokens_used += sum(approx_tokens(t) for t in batch)
            if self._sleep:
                time.sleep(self._sleep)
        return _unit(np.asarray(out, dtype=np.float32))

    def fit_docs(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


def make_embedder(backend: str, dim: int, **kw):
    if backend == "local":
        return LocalEmbedder(dim)
    if backend == "gemini":
        return GeminiEmbedder(dim, **kw)
    raise ValueError(f"unknown embed backend {backend!r}")
