"""End-to-end RAG pipeline: chunk -> embed -> store -> retrieve -> generate."""
from __future__ import annotations

import time
from dataclasses import dataclass

from .chunking import Chunk, build_chunks
from .config import ASSUMED_ANSWER_TOKENS, DATA_TXT, Config, prices
from .embeddings import make_embedder
from .generation import Generation, build_prompt, make_generator
from .retrieval import Retriever
from .stores import make_store
from .textutil import approx_tokens


@dataclass
class Answer:
    question: str
    response: str
    chunks: list[Chunk]
    retrieve_s: float
    generate_s: float
    context_words: int
    prompt_tokens: int
    output_tokens: int
    token_counts_estimated: bool
    projected_cost_usd: float            # embedding the query + prompt/answer tokens at the configured Gemini prices
    actual_cost_usd: float | None        # only when the Gemini generator reported real usage

    @property
    def total_s(self) -> float:
        return self.retrieve_s + self.generate_s


class RAGPipeline:
    def __init__(self, cfg: Config, raw_text: str | None = None, embedder=None, store=None, generator=None):
        self.cfg = cfg
        raw = raw_text if raw_text is not None else DATA_TXT.read_text(encoding="utf-8")
        t0 = time.perf_counter()
        self.chunks = build_chunks(raw, cfg.chunk_mode, cfg.chunk_words, cfg.overlap_words, cfg.min_chunk_words)
        self.embedder = embedder or make_embedder(cfg.embed_backend, cfg.embed_dim)
        self.store = store or make_store(cfg.store_backend, cfg.embed_dim, cfg.chunk_signature)

        self.index_tokens = sum(approx_tokens(c.text) for c in self.chunks)
        self.reused_index = False
        if cfg.strategy == "bm25":
            pass                                              # lexical only: nothing to embed
        elif self.store.is_populated(len(self.chunks)):
            self.reused_index = True                          # Pinecone namespace already built: no embedding spend
        else:
            vectors = self.embedder.fit_docs([c.text for c in self.chunks])
            self.store.upsert(self.chunks, vectors)
        self.index_build_s = time.perf_counter() - t0
        self.retriever = Retriever(self.chunks, self.embedder, self.store, cfg.strategy, cfg.top_k, cfg.expand_neighbors)
        self.generator = generator or make_generator(cfg.generator)
        self.price = prices()

    @property
    def index_cost_usd(self) -> float:
        if self.cfg.strategy == "bm25" or self.reused_index:
            return 0.0
        return self.index_tokens * self.price["embed_in"] / 1e6

    def ask(self, question: str) -> Answer:
        t0 = time.perf_counter()
        ret = self.retriever.retrieve(question)
        retrieve_s = time.perf_counter() - t0
        gen: Generation = self.generator.generate(question, ret.chunks)

        prompt_tokens = gen.input_tokens or approx_tokens(build_prompt(question, ret.chunks))
        out_tokens = gen.output_tokens or ASSUMED_ANSWER_TOKENS
        estimated = gen.estimated or not gen.input_tokens
        embed_q = approx_tokens(question) if self.cfg.strategy != "bm25" else 0
        p = self.price
        projected = (embed_q * p["embed_in"] + prompt_tokens * p["gen_in"] + out_tokens * p["gen_out"]) / 1e6
        actual = None
        if not estimated:
            actual = (embed_q * p["embed_in"] + gen.input_tokens * p["gen_in"] + gen.output_tokens * p["gen_out"]) / 1e6
        return Answer(
            question=question, response=gen.text, chunks=ret.chunks, retrieve_s=retrieve_s, generate_s=gen.latency_s,
            context_words=sum(c.words for c in ret.chunks), prompt_tokens=prompt_tokens, output_tokens=out_tokens,
            token_counts_estimated=estimated, projected_cost_usd=projected, actual_cost_usd=actual,
        )
