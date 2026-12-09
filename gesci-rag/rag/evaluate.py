"""Run every question in the evaluation sheet through the pipeline, judge the answers, write results.

    python -m rag.evaluate                                   # fully offline (local embeddings, extractive, heuristic judge)
    python -m rag.evaluate --embed-backend gemini --store pinecone --generator gemini --judge gemini
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill

from .config import (ASSUMED_JUDGE_IN_TOKENS, ASSUMED_JUDGE_OUT_TOKENS, EVAL_XLSX, RESULTS_DIR, Config, load_env,
                     prices)
from .evalset import Item, load_items, retrieval_metrics
from .judge import context_recall, make_judge
from .pipeline import RAGPipeline


def run_eval(cfg: Config, items: list[Item], pipeline: RAGPipeline | None = None, judge=None, verbose: bool = False):
    pipe = pipeline or RAGPipeline(cfg)
    judge = judge or make_judge(cfg.judge)
    known = {s for c in pipe.chunks for s in c.sections}
    rows = []
    for it in items:
        a = pipe.ask(it.question)
        rm = retrieval_metrics(it, a.chunks, known)
        j = judge.judge(it.question, it.expected, a.response)
        row = {
            "n": it.n, "question": it.question, "expected": it.expected, "response": a.response,
            "judge_score": j.score, "correctness": j.correctness, "citations": j.citations, "conciseness": j.conciseness,
            "justification": j.justification, "judge_type": j.judge_type,
            "retrieved_sections": "; ".join(dict.fromkeys(s for c in a.chunks for s in c.sections)),
            "gold_sections": ", ".join(it.gold), "abstain_expected": it.abstain,
            "any_hit": rm["any_hit"], "all_hit": rm["all_hit"], "rr": rm["rr"],
            "ctx_recall": context_recall(it.expected, "\n".join(c.text for c in a.chunks)),
            "retrieve_ms": a.retrieve_s * 1000, "generate_ms": a.generate_s * 1000, "total_ms": a.total_s * 1000,
            "context_words": a.context_words, "prompt_tokens": a.prompt_tokens, "output_tokens": a.output_tokens,
            "tokens_estimated": a.token_counts_estimated, "proj_cost_usd": a.projected_cost_usd,
            "actual_cost_usd": a.actual_cost_usd,
            "judge_in": j.input_tokens, "judge_out": j.output_tokens,
        }
        rows.append(row)
        if verbose:
            print(f"  Q{it.n:>2} score {j.score:>5.2f}  hit={rm['any_hit']}  {a.response[:70]!r}")
    return rows, summarize(cfg, pipe, rows)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def summarize(cfg: Config, pipe: RAGPipeline, rows: list[dict]) -> dict:
    p = prices()
    scored = [r for r in rows if r["any_hit"] is not None]
    abst = [r for r in rows if r["abstain_expected"]]
    judge_cost = sum(((r["judge_in"] or ASSUMED_JUDGE_IN_TOKENS) * p["gen_in"] + (r["judge_out"] or ASSUMED_JUDGE_OUT_TOKENS) * p["gen_out"]) / 1e6 for r in rows)
    proj_100 = _mean([r["proj_cost_usd"] for r in rows]) * 100
    return {
        **cfg.as_dict(),
        "judge_type": rows[0]["judge_type"] if rows else "",
        "n_questions": len(rows), "n_chunks": len(pipe.chunks),
        "avg_chunk_words": round(_mean([c.words for c in pipe.chunks]), 1),
        "score_mean": round(_mean([r["judge_score"] for r in rows]), 3),
        "score_se": round(st.pstdev([r["judge_score"] for r in rows]) / max(1, len(rows)) ** 0.5, 3) if rows else 0,
        "correctness_mean": round(_mean([r["correctness"] for r in rows]), 3),
        "citations_mean": round(_mean([r["citations"] for r in rows]), 3),
        "conciseness_mean": round(_mean([r["conciseness"] for r in rows]), 3),
        "hit_any_at_k": round(_mean([1.0 if r["any_hit"] else 0.0 for r in scored]), 3),
        "hit_all_at_k": round(_mean([1.0 if r["all_hit"] else 0.0 for r in scored]), 3),
        "mrr": round(_mean([r["rr"] for r in scored]), 3),
        "ctx_recall": round(_mean([r["ctx_recall"] for r in rows]), 3),
        "n_retrieval_scored": len(scored),
        "abstain_correct": f"{sum(1 for r in abst if r['correctness'] >= 4)}/{len(abst)}",
        "ctx_words_mean": round(_mean([r["context_words"] for r in rows]), 0),
        "retrieve_ms_mean": round(_mean([r["retrieve_ms"] for r in rows]), 2),
        "retrieve_ms_p95": round(sorted(r["retrieve_ms"] for r in rows)[int(0.95 * (len(rows) - 1))], 2) if rows else 0,
        "total_ms_mean": round(_mean([r["total_ms"] for r in rows]), 2),
        "index_build_s": round(pipe.index_build_s, 2),
        "index_tokens_est": pipe.index_tokens,
        "index_cost_usd": round(pipe.index_cost_usd, 6),
        "proj_cost_per_100q_usd": round(proj_100, 4),
        "judge_cost_per_100q_usd": round(judge_cost / max(1, len(rows)) * 100, 4),
    }


# ---------------------------------------------------------------------------------------------------------------
def write_xlsx(src: Path, dst: Path, rows: list[dict], summary: dict) -> None:
    wb = openpyxl.load_workbook(src)
    ws = wb.active
    extra = ["Correctness (0-5)", "Citations (0-5)", "Conciseness (0-5)", "Judge justification", "Retrieved sections",
             "Gold sections", "Retrieved gold? (any)", "Judge type"]
    for i, h in enumerate(extra):
        c = ws.cell(row=1, column=6 + i, value=h)
        c.font = Font(bold=True)
    ws.cell(row=1, column=5).value = "LLM Judge score (0-10)" if summary["judge_type"] == "gemini" else "Judge score (0-10, heuristic)"
    by_n = {r["n"]: r for r in rows}
    for r in range(2, ws.max_row + 1):
        n = ws.cell(row=r, column=1).value
        if n not in by_n:
            continue
        x = by_n[n]
        vals = [x["response"], x["judge_score"], x["correctness"], x["citations"], x["conciseness"], x["justification"],
                x["retrieved_sections"], x["gold_sections"], "n/a" if x["any_hit"] is None else ("yes" if x["any_hit"] else "no"),
                x["judge_type"]]
        for i, v in enumerate(vals):
            ws.cell(row=r, column=4 + i, value=v)
    wrap = Alignment(wrap_text=True, vertical="top")
    for col, width in zip("ABCDEFGHIJKLM", (6, 48, 52, 60, 14, 12, 12, 12, 55, 28, 14, 14, 12)):
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows(min_row=1, max_row=ws.max_row):
        for c in row:
            c.alignment = wrap
    ws.freeze_panes = "C2"
    s = wb.create_sheet("Summary")
    for k, v in summary.items():
        s.append([k, v])
    s.column_dimensions["A"].width = 28
    s.column_dimensions["B"].width = 24
    wb.save(dst)


def write_outputs(name: str, rows: list[dict], summary: dict, out_dir: Path, src_xlsx: Path = EVAL_XLSX,
                  xlsx: bool = True) -> Path | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    with open(out_dir / f"{name}_rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if not xlsx:
        return None
    dst = out_dir / f"Gesci_RAG_Evaluation_{name}.xlsx"
    write_xlsx(src_xlsx, dst, rows, summary)
    return dst


def add_config_args(ap: argparse.ArgumentParser) -> None:
    d = Config()
    ap.add_argument("--embed-backend", choices=["local", "gemini"], default=d.embed_backend)
    ap.add_argument("--store", choices=["local", "pinecone"], default=d.store_backend)
    ap.add_argument("--generator", choices=["extractive", "gemini"], default=d.generator)
    ap.add_argument("--judge", choices=["heuristic", "gemini"], default=d.judge)
    ap.add_argument("--chunk-mode", choices=["section", "fixed"], default=d.chunk_mode)
    ap.add_argument("--chunk-words", type=int, default=d.chunk_words)
    ap.add_argument("--overlap-words", type=int, default=d.overlap_words)
    ap.add_argument("--top-k", type=int, default=d.top_k)
    ap.add_argument("--strategy", choices=["dense", "bm25", "hybrid"], default=d.strategy)
    ap.add_argument("--expand-neighbors", type=int, default=d.expand_neighbors)
    ap.add_argument("--embed-dim", type=int, default=d.embed_dim)


def config_from_args(a, name: str = "run") -> Config:
    return Config(name=name, chunk_mode=a.chunk_mode, chunk_words=a.chunk_words, overlap_words=a.overlap_words,
                  top_k=a.top_k, strategy=a.strategy, expand_neighbors=a.expand_neighbors,
                  embed_backend=a.embed_backend, embed_dim=a.embed_dim, store_backend=a.store,
                  generator=a.generator, judge=a.judge)


def main(argv=None):
    load_env()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--name", default="run")
    ap.add_argument("--out", default=str(RESULTS_DIR))
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (smoke test)")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    cfg = config_from_args(a, a.name)
    items = load_items(EVAL_XLSX)
    if a.limit:
        items = items[: a.limit]
    rows, summary = run_eval(cfg, items, verbose=a.verbose)
    dst = write_outputs(a.name, rows, summary, Path(a.out))
    keys = ["judge_type", "score_mean", "correctness_mean", "citations_mean", "conciseness_mean", "hit_any_at_k",
            "hit_all_at_k", "mrr", "abstain_correct", "retrieve_ms_mean", "total_ms_mean", "proj_cost_per_100q_usd"]
    print(json.dumps({k: summary[k] for k in keys}, indent=2))
    print("wrote", dst)


if __name__ == "__main__":
    main()
