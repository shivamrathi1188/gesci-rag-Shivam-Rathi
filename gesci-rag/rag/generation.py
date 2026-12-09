"""Answer generation: Gemini (grounded, cited) or a deterministic extractive fallback that needs no API."""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Sequence

from .chunking import Chunk
from .config import GEN_MODEL
from .textutil import approx_tokens, split_sentences, tokenize
from .retrieval import BM25

SYSTEM_PROMPT = """You answer questions about the GESCI Human Resource Policies and Procedures Manual (revised 2018).

Rules:
- Use ONLY the numbered context passages provided. Never use outside knowledge.
- Be concise: answer directly in 1-4 sentences, or a short list when the question asks for several items.
- Cite the manual section for each fact as (Section X.Y.Z), using the section numbers in the passage headers.
- If the context does not contain the answer, reply "Not specified in the manual." (you may add what the manual does say).
- If the question assumes something the manual does not cover (for example a contract length it never mentions), say so instead of guessing.
- If the manual contradicts itself or contains an apparent drafting error that affects the answer, point it out briefly."""

NOT_FOUND = "Not specified in the manual."
_HEADING_LINE = re.compile(r"^\d+(?:\.\d+)+\.?\s*[A-Z][^.]{0,90}$")


@dataclass
class Generation:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    estimated: bool = False       # token counts are estimates (offline generator)


def build_prompt(question: str, chunks: Sequence[Chunk]) -> str:
    ctx = "\n\n".join(f"[{i}] {c.text}" for i, c in enumerate(chunks, 1))
    return f"Context passages:\n{ctx}\n\nQuestion: {question}\n\nAnswer:"


class GeminiGenerator:
    def __init__(self, client=None, model: str = GEN_MODEL):
        self.model = model
        if client is None:
            from google import genai
            key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
            if not key:
                raise RuntimeError("GOOGLE_API_KEY is not set (put it in .env)")
            client = genai.Client(api_key=key)
        self.client = client

    def generate(self, question: str, chunks: Sequence[Chunk]) -> Generation:
        from google.genai import types
        prompt = build_prompt(question, chunks)
        t0 = time.perf_counter()
        for attempt in range(6):
            try:
                r = self.client.models.generate_content(
                    model=self.model, contents=prompt,
                    config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.0))
                break
            except Exception as e:
                if attempt == 5 or not any(s in str(e) for s in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                    raise
                time.sleep(2 ** attempt)
        dt = time.perf_counter() - t0
        u = getattr(r, "usage_metadata", None)
        in_tok = int(getattr(u, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(u, "candidates_token_count", 0) or 0) + int(getattr(u, "thoughts_token_count", 0) or 0)
        return Generation((r.text or "").strip(), in_tok, out_tok, dt)


class ExtractiveGenerator:
    """Picks the sentences from the retrieved chunks that best overlap the question and cites their section.

    This is NOT an LLM: it cannot do arithmetic, combine facts or reason about an unusual case. It exists so the whole
    pipeline (and the retrieval experiments) can run offline and deterministically, and as a lower-bound baseline.
    """

    def __init__(self, max_sentences: int = 3, min_score: float = 2.0):
        self.max_sentences = max_sentences
        self.min_score = min_score

    def generate(self, question: str, chunks: Sequence[Chunk]) -> Generation:
        t0 = time.perf_counter()
        q = set(tokenize(question))
        sents: list[tuple[str, str]] = []
        for c in chunks:
            body = c.text.split("\n", 1)[1] if c.text.startswith("[") and "\n" in c.text else c.text
            sec = c.sections[-1] if len(c.sections) == 1 else None
            for s in split_sentences(body):
                if len(s.split()) < 4 or _HEADING_LINE.match(s):
                    continue                                  # skip stray fragments and bare headings
                sents.append((s, sec or c.sections[0]))
        if not sents or not q:
            return Generation(NOT_FOUND, estimated=True)
        bm = BM25([s for s, _ in sents])
        idf = bm.idf
        scored = []
        for (s, sec), tf in zip(sents, bm.tf):
            overlap = sum(idf.get(w, 0.0) for w in q if w in tf)
            scored.append((overlap, s, sec))
        scored.sort(key=lambda x: -x[0])
        picked = [x for x in scored[: self.max_sentences] if x[0] >= self.min_score]
        if not picked:
            return Generation(NOT_FOUND, estimated=True)
        parts, seen = [], set()
        for _, s, sec in picked:
            if s in seen:
                continue
            seen.add(s)
            parts.append(f"{s} (Section {sec})")
        text = " ".join(parts)
        return Generation(text, 0, 0, time.perf_counter() - t0, estimated=True)


def make_generator(kind: str, **kw):
    if kind == "extractive":
        return ExtractiveGenerator()
    if kind == "gemini":
        return GeminiGenerator(**kw)
    raise ValueError(f"unknown generator {kind!r}")
