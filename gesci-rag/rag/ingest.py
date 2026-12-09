"""Build the vector index (replacement for the original index.py).

    python -m rag.ingest --embed-backend gemini --store pinecone --embed-dim 768 --chunk-words 300 --overlap-words 50

Idempotent: if the Pinecone namespace for this chunking config already holds all chunks, nothing is re-embedded.
"""
from __future__ import annotations

import argparse

from .config import load_env
from .evaluate import add_config_args, config_from_args
from .pipeline import RAGPipeline


def main(argv=None):
    load_env()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    a = ap.parse_args(argv)
    cfg = config_from_args(a, "ingest")
    p = RAGPipeline(cfg)
    print(f"chunks: {len(p.chunks)} (avg {sum(c.words for c in p.chunks) / len(p.chunks):.0f} words) | "
          f"embed={cfg.embed_backend} dim={cfg.embed_dim} store={cfg.store_backend} namespace={cfg.chunk_signature}")
    print("reused existing index" if p.reused_index else f"indexed in {p.index_build_s:.1f}s, "
          f"~{p.index_tokens} tokens, est. embedding cost ${p.index_cost_usd:.5f}")


if __name__ == "__main__":
    main()
