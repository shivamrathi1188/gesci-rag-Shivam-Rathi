"""Central configuration: one frozen dataclass per experiment + price table + env loading."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_TXT = ROOT / "data" / "Gesci_Project.txt"
EVAL_XLSX = ROOT / "data" / "Gesci_RAG_Evaluation.xlsx"
RESULTS_DIR = ROOT / "results"


def load_env() -> None:
    """Load .env if python-dotenv is installed (it is optional)."""
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, default))


# USD per 1M tokens. These are ESTIMATES used for the cost column - check https://ai.google.dev/gemini-api/docs/pricing
# and override through the environment variables below if they have changed.
def prices() -> dict[str, float]:
    return {
        "embed_in": _f("PRICE_EMBED_IN", 0.15),      # gemini-embedding-001 input
        "gen_in": _f("PRICE_GEN_IN", 0.75),          # Flash-class model input (promotional price to 31 Dec 2026)
        "gen_out": _f("PRICE_GEN_OUT", 3.75),        # Flash-class model output incl. thinking tokens
    }


GEN_MODEL = os.getenv("GEMINI_GEN_MODEL", "gemini-3.6-flash")
JUDGE_MODEL = os.getenv("GEMINI_JUDGE_MODEL", "gemini-3.6-flash")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
PINECONE_INDEX_BASE = os.getenv("PINECONE_INDEX_BASE", "gesci-rag")

# Assumed average answer length (tokens) when projecting generation cost for offline runs.
ASSUMED_ANSWER_TOKENS = 110
ASSUMED_JUDGE_IN_TOKENS = 450
ASSUMED_JUDGE_OUT_TOKENS = 120


@dataclass(frozen=True)
class Config:
    name: str = "baseline"
    # --- chunking
    chunk_mode: str = "section"          # section | fixed
    chunk_words: int = 300
    overlap_words: int = 50
    min_chunk_words: int = 25
    # --- retrieval
    top_k: int = 5
    strategy: str = "dense"              # dense | bm25 | hybrid
    expand_neighbors: int = 0            # also pull +-N neighbouring chunks of the same section
    # --- embeddings / store
    embed_backend: str = "local"         # local (TF-IDF + SVD, offline) | gemini
    embed_dim: int = 128
    store_backend: str = "local"         # local (numpy) | pinecone
    # --- generation / judging
    generator: str = "extractive"        # extractive (offline) | gemini
    judge: str = "heuristic"             # heuristic (offline) | gemini

    def with_(self, **kw) -> "Config":
        return replace(self, **kw)

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def chunk_signature(self) -> str:
        return f"{self.chunk_mode}-{self.chunk_words}-{self.overlap_words}"
