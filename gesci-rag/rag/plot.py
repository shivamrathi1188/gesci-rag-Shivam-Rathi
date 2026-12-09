"""Chart for the experiment table: retrieval quality vs projected cost. Usage: python -m rag.plot results/experiments_offline.json"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE = "#257de0", "#f47230"         # categorical slots 1-2 of the reference palette
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# name -> (label, x/y offset in points); only the points that carry the story are labelled, the rest are in the table
LABELS = {"baseline": ("baseline (k=5)", (28, -34)), "topk-1": ("k=1", (6, 5)),
          "fixed-1000-200-original": ("original index.py\n(fixed 1000/200, k=5)", (-130, -22)),
          "fixed-1000-200-k1": ("fixed 1000/200, k=1", (6, 5)), "dim-16": ("16-dim vectors", (6, 5))}


def main(src: str, dst: str | None = None):
    rows = json.loads(Path(src).read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    for ax, (key, title) in zip(axes, [("hit_all_at_k", "All gold sections retrieved"), ("mrr", "Mean reciprocal rank")]):
        for fixed, color, name in [(False, BLUE, "section-aware chunks"), (True, ORANGE, "fixed word windows")]:
            pts = [r for r in rows if (r["chunk_mode"] == "fixed") == fixed]
            ax.scatter([r["proj_cost_per_100q_usd"] for r in pts], [r[key] for r in pts], s=46, color=color,
                       edgecolor="white", linewidth=1.5, label=name, zorder=3)
        for r in rows:
            if r["name"] in LABELS and not (key == "mrr" and r["name"] == "fixed-1000-200-k1"):
                text, off = LABELS[r["name"]]
                ax.annotate(text, (r["proj_cost_per_100q_usd"], r[key]), xytext=off, textcoords="offset points",
                            fontsize=8, color=MUTED, arrowprops=dict(arrowstyle="-", color="#b0b0b0", lw=0.8, shrinkA=0, shrinkB=4))
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("projected generation cost, USD per 100 questions", fontsize=9, color=MUTED)
        ax.grid(color=GRID, linewidth=0.8, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Offline sweep (TF-IDF/LSA vectors): retrieval quality vs cost", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    out = dst or str(Path(src).with_suffix(".png"))
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
