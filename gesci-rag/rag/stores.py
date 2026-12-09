"""Vector stores: an in-memory numpy store (offline) and Pinecone (serverless, cosine)."""
from __future__ import annotations

import os
import time
from typing import Sequence

import numpy as np

from .chunking import Chunk
from .config import PINECONE_INDEX_BASE


class LocalStore:
    """Exact cosine search over unit vectors held in memory."""

    def __init__(self):
        self.vectors: np.ndarray | None = None
        self.ids: list[int] = []

    def is_populated(self, n: int) -> bool:
        return False

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.ids = [c.id for c in chunks]

    def query(self, vec: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        sims = self.vectors @ np.asarray(vec, dtype=np.float32)
        order = np.argsort(-sims)[:top_k]
        return [(self.ids[i], float(sims[i])) for i in order]


class PineconeStore:
    """One serverless index per embedding dimension (a Pinecone index has a fixed dimension) and one
    namespace per chunking configuration, so experiments never overwrite each other."""

    def __init__(self, dim: int, namespace: str, client=None, index_base: str = PINECONE_INDEX_BASE,
                 cloud: str = "aws", region: str = "us-east-1"):
        from pinecone import Pinecone, ServerlessSpec
        if client is None:
            key = os.getenv("PINECONE_API_KEY")
            if not key:
                raise RuntimeError("PINECONE_API_KEY is not set (put it in .env)")
            client = Pinecone(api_key=key)
        self.pc = client
        self.namespace = namespace
        self.name = f"{index_base}-{dim}"
        if not self.pc.has_index(self.name):
            self.pc.create_index(name=self.name, dimension=dim, metric="cosine",
                                 spec=ServerlessSpec(cloud=cloud, region=region))
            while not self.pc.describe_index(self.name).status["ready"]:
                time.sleep(2)
        self.index = self.pc.Index(self.name)

    def _count(self) -> int:
        ns = self.index.describe_index_stats().namespaces or {}
        info = ns.get(self.namespace)
        return int(info["vector_count"] if isinstance(info, dict) else getattr(info, "vector_count", 0)) if info else 0

    def is_populated(self, n: int) -> bool:
        """True when this namespace already holds n vectors, so ingestion can be skipped (saves embedding cost)."""
        return self._count() == n

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        records = [{
            "id": f"chunk-{c.id}",
            "values": [float(x) for x in v],
            "metadata": {"text": c.text, "sections": list(c.sections), "title": c.title,
                         "page_start": c.page_start, "page_end": c.page_end},
        } for c, v in zip(chunks, vectors)]
        for i in range(0, len(records), 50):
            self.index.upsert(vectors=records[i:i + 50], namespace=self.namespace)
        for _ in range(30):                       # serverless indexes are eventually consistent
            if self._count() >= len(records):
                break
            time.sleep(1)

    def query(self, vec: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        res = self.index.query(vector=[float(x) for x in vec], top_k=top_k, namespace=self.namespace,
                               include_metadata=False)
        return [(int(m.id.split("-")[-1]), float(m.score)) for m in res.matches]


def make_store(backend: str, dim: int, namespace: str, **kw):
    if backend == "local":
        return LocalStore()
    if backend == "pinecone":
        return PineconeStore(dim, namespace, **kw)
    raise ValueError(f"unknown store backend {backend!r}")
