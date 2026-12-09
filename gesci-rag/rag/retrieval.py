"""Retrieval strategies over the chunk list: dense, BM25, hybrid (reciprocal-rank fusion) and neighbour expansion."""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

from .chunking import Chunk
from .textutil import tokenize


class BM25:
    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(1, len(self.len))
        df: Counter = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, ln in zip(self.tf, self.len):
            s = 0.0
            for w in q:
                f = tf.get(w, 0)
                if f:
                    s += self.idf.get(w, 0.0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))
            out.append(s)
        return out

    def top(self, query: str, k: int) -> list[tuple[int, float]]:
        sc = self.scores(query)
        order = sorted(range(len(sc)), key=lambda i: -sc[i])[:k]
        return [(i, sc[i]) for i in order if sc[i] > 0]


@dataclass
class Retrieval:
    chunks: list[Chunk]
    scores: list[float]
    embed_s: float = 0.0
    search_s: float = 0.0
    query_tokens: int = 0
    ranks: dict = field(default_factory=dict)


def rrf(lists: Sequence[Sequence[tuple[int, float]]], k: int = 60) -> list[tuple[int, float]]:
    fused: dict[int, float] = {}
    for lst in lists:
        for rank, (cid, _) in enumerate(lst):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(fused.items(), key=lambda kv: -kv[1])


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder, store, strategy: str = "dense", top_k: int = 5,
                 expand_neighbors: int = 0):
        self.chunks = chunks
        self.by_id = {c.id: c for c in chunks}
        self.embedder, self.store = embedder, store
        self.strategy, self.top_k, self.expand = strategy, top_k, expand_neighbors
        self.bm25 = BM25([c.text for c in chunks]) if strategy in ("bm25", "hybrid") else None

    def retrieve(self, question: str) -> Retrieval:
        fetch = max(self.top_k * 4, 20)
        t0 = time.perf_counter()
        qvec = None
        if self.strategy in ("dense", "hybrid"):
            qvec = self.embedder.embed_query(question)
        t1 = time.perf_counter()
        dense = self.store.query(qvec, fetch) if qvec is not None else []
        lex = self.bm25.top(question, fetch) if self.bm25 else []
        if self.strategy == "dense":
            ranked = dense
        elif self.strategy == "bm25":
            ranked = lex
        elif self.strategy == "hybrid":
            ranked = rrf([dense, lex])
        else:
            raise ValueError(f"unknown strategy {self.strategy!r}")
        top = ranked[: self.top_k]
        t2 = time.perf_counter()

        ids = [cid for cid, _ in top]
        scores = [s for _, s in top]
        if self.expand:
            # pull in adjacent windows that belong to the same section(s), so an answer split by the window
            # boundary is still seen whole. They are appended after the ranked hits with score 0.
            seen = set(ids)
            for cid, _ in top:
                c = self.by_id[cid]
                for d in range(1, self.expand + 1):
                    for nid in (cid - d, cid + d):
                        n = self.by_id.get(nid)
                        if n is not None and nid not in seen and set(n.sections) & set(c.sections):
                            ids.append(nid)
                            scores.append(0.0)
                            seen.add(nid)
        return Retrieval(
            chunks=[self.by_id[i] for i in ids], scores=scores, embed_s=t1 - t0, search_s=t2 - t1,
            query_tokens=0,
        )
