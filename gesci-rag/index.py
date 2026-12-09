"""Backwards-compatible entry point: `python index.py` now builds the Gemini + Pinecone index (see rag/ingest.py).

The original script had a syntax error (the record dict in the upsert loop was never closed), used fixed 1000-word
windows, and stored no section metadata. It is replaced by rag.ingest, which chunks by the manual's numbered sections.
"""
import sys

from rag.ingest import main

if __name__ == "__main__":
    main(["--embed-backend", "gemini", "--store", "pinecone", "--embed-dim", "768", *sys.argv[1:]])
