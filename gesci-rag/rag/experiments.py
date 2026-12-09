"""One-factor-at-a-time experiments around a baseline: top-K, chunk size, overlap, embedding dimension, strategy.

    python -m rag.experiments                                   # offline sweep (local embeddings)
    python -m rag.experiments --embed-backend gemini --store pinecone --dims 256,768,1536,3072
    python -m rag.experiments --embed-backend gemini --store pinecone --generator gemini --judge gemini --only baseline,strategy-hybrid

Tip for real runs: sweep everything once with the free offline generator/judge to compare *retrieval* (those metrics do not
depend on the generator), then repeat with --generator gemini --judge gemini only for the few configs worth the spend.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from .config import EVAL_XLSX, RESULTS_DIR, Config, load_env
from .evalset import load_items
from .evaluate import add_config_args, config_from_args, run_eval, write_outputs
from .pipeline import RAGPipeline


def grid(base: Config, dims: list[int]) -> list[Config]:
    c = [base.with_(name="baseline")]
    c += [base.with_(name=f"topk-{k}", top_k=k) for k in (1, 3, 8, 12)]
    c += [base.with_(name=f"chunk-{w}-{o}", chunk_words=w, overlap_words=o) for w, o in ((150, 30), (600, 100))]
    c += [base.with_(name=f"overlap-{o}", overlap_words=o) for o in (0, 100)]
    c += [base.with_(name="fixed-1000-200-original", chunk_mode="fixed", chunk_words=1000, overlap_words=200),
          base.with_(name="fixed-1000-200-k1", chunk_mode="fixed", chunk_words=1000, overlap_words=200, top_k=1),
          base.with_(name="fixed-300-50", chunk_mode="fixed", chunk_words=300, overlap_words=50)]
    c += [base.with_(name=f"dim-{d}", embed_dim=d) for d in dims if d != base.embed_dim]
    c += [base.with_(name="strategy-bm25", strategy="bm25"), base.with_(name="strategy-hybrid", strategy="hybrid"),
          base.with_(name="hybrid-neighbors1", strategy="hybrid", expand_neighbors=1)]
    return c


COLS = ["name", "judge_type", "n_chunks", "avg_chunk_words", "top_k", "score_mean", "score_se", "correctness_mean",
        "citations_mean", "conciseness_mean", "hit_any_at_k", "hit_all_at_k", "mrr", "ctx_recall", "abstain_correct", "ctx_words_mean",
        "retrieve_ms_mean", "retrieve_ms_p95", "total_ms_mean", "index_tokens_est", "index_cost_usd",
        "proj_cost_per_100q_usd", "judge_cost_per_100q_usd", "index_build_s"]


def to_markdown(rows: list[dict]) -> str:
    base = next((r for r in rows if r["name"] == "baseline"), rows[0])
    head = ["config", "chunks", "k", "ctx words", "hit@k (any)", "hit@k (all)", "MRR", "ctx recall", "score /10 (±se)",
            "retrieve ms", "$/100 q (proj.)", "Δhit vs base", "Δscore vs base"]
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for r in rows:
        out.append("| " + " | ".join([
            f"`{r['name']}`", str(r["n_chunks"]), str(r["top_k"]), f"{r['ctx_words_mean']:.0f}", f"{r['hit_any_at_k']:.3f}",
            f"{r['hit_all_at_k']:.3f}", f"{r['mrr']:.3f}", f"{r['ctx_recall']:.3f}", f"{r['score_mean']:.2f} (±{r['score_se']:.2f})",
            f"{r['retrieve_ms_mean']:.1f}", f"{r['proj_cost_per_100q_usd']:.3f}",
            f"{r['hit_any_at_k'] - base['hit_any_at_k']:+.3f}", f"{r['score_mean'] - base['score_mean']:+.2f}",
        ]) + " |")
    return "\n".join(out)


def main(argv=None):
    load_env()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--dims", default="", help="comma-separated embedding dims to sweep (default depends on backend)")
    ap.add_argument("--only", default="", help="comma-separated config names to run")
    ap.add_argument("--list", action="store_true", help="print config names and exit")
    ap.add_argument("--out", default=str(RESULTS_DIR))
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. 'gemini'")
    a = ap.parse_args(argv)

    base = config_from_args(a, "baseline")
    if a.dims:
        dims = [int(x) for x in a.dims.split(",")]
    else:
        dims = [256, 768, 1536, 3072] if base.embed_backend == "gemini" else [16, 32, 64, 128]
    if base.embed_backend == "gemini" and base.embed_dim == Config().embed_dim:
        base = base.with_(embed_dim=768)                      # sensible default for Gemini; the dim sweep covers the rest
    cfgs = grid(base, dims)
    if a.list:
        print("\n".join(c.name for c in cfgs))
        return
    if a.only:
        want = set(a.only.split(","))
        cfgs = [c for c in cfgs if c.name in want]

    items = load_items(EVAL_XLSX)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for cfg in cfgs:
        print(f"== {cfg.name}", flush=True)
        pipe = RAGPipeline(cfg)
        r, s = run_eval(cfg, items, pipe)
        write_outputs(f"{cfg.name}{('-' + a.tag) if a.tag else ''}", r, s, out / "per_config", xlsx=False)
        rows.append(s)
        print(f"   hit@k={s['hit_any_at_k']}  mrr={s['mrr']}  score={s['score_mean']}  ctx={s['ctx_words_mean']:.0f}w", flush=True)

    tag = f"_{a.tag}" if a.tag else ""
    with open(out / f"experiments{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (out / f"experiments{tag}.md").write_text(to_markdown(rows) + "\n")
    (out / f"experiments{tag}.json").write_text(json.dumps(rows, indent=2))
    print("wrote", out / f"experiments{tag}.csv")


if __name__ == "__main__":
    main()
