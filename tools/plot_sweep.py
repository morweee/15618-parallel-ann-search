"""Experiment A figure for the report: queries/s vs. list size L, SIFT1M and GIST1M side by side.

Usage: python3 tools/plot_sweep.py [RESULTS_ROOT=results] [FIGURES_ROOT=figures]
Reads RESULTS_ROOT/<dataset>/{cpu,gpu_*}_sweep_M16_ef200_test.csv and hnsw_baseline_M16_ef200.csv,
writes FIGURES_ROOT/qps_vs_L.png. All our versions return the same neighbors at the same L; the recall
at the main setting is written next to its dotted line (hnswlib is plotted at ef = L).
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullLocator

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results"
FIGURES = sys.argv[2] if len(sys.argv) > 2 else "figures"
TAG = "M16_ef200"
# dataset, title, main L (recall >= 0.95 on validation), L values labeled on the x-axis
DATASETS = [("sift", "SIFT1M (128 dims)", 60, (10, 20, 40, 60, 100, 200)),
            ("gist", "GIST1M (960 dims)", 400, (10, 40, 100, 200, 400, 800))]
# Same colors and markers as tools/plot_results.py.
STYLE = {
    "omp1":   dict(color="tab:blue", marker="o", label="OpenMP, 1 thread"),
    "omp8":   dict(color="tab:orange", marker="s", label="OpenMP, 8 threads"),
    "thread": dict(color="tab:green", marker="^", label="GPU, thread per query"),
    "warp":   dict(color="tab:red", marker="v", label="GPU, warp per query"),
    "warp_shared": dict(color="tab:purple", marker="D", label="GPU, warp per query, shared-memory list"),
}


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return [{k: (float(v) if k != "split" else v) for k, v in r.items()} for r in rows]


fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), sharey=False)
for ax, (ds, title, main_L, tick_L) in zip(axes, DATASETS):
    cpu = read_rows(f"{ROOT}/{ds}/cpu_sweep_{TAG}_test.csv")
    recall = {r["L"]: r["recall_at_10"] for r in cpu if r["threads"] == 1}
    for threads, key in [(1, "omp1"), (8, "omp8")]:
        rows = [r for r in cpu if r["threads"] == threads]
        ax.plot([r["L"] for r in rows], [r["qps"] for r in rows], ms=4, lw=1.4, **STYLE[key])
    for key in ["thread", "warp", "warp_shared"]:
        rows = read_rows(f"{ROOT}/{ds}/gpu_{key}_sweep_{TAG}_test.csv")
        ax.plot([r["L"] for r in rows], [r["qps"] for r in rows], ms=4, lw=1.4, **STYLE[key])
    hnsw = read_rows(f"{ROOT}/{ds}/hnsw_baseline_{TAG}.csv")
    for threads, style in [(1, "x--"), (8, "+:")]:
        rows = [r for r in hnsw if r.get("split") == "test" and r["threads"] == threads]
        ax.plot([r["ef"] for r in rows], [r["qps"] for r in rows], style, color="gray", ms=4, lw=1.2,
                label=f"hnswlib, {threads} thread{'s' if threads > 1 else ''}")

    ax.axvline(main_L, color="0.5", lw=0.8, ls=":", zorder=0)
    ax.text(main_L / 1.06, 0.97, f"main setting\nrecall {recall[main_L]:.3f}", transform=ax.get_xaxis_transform(),
            ha="right", va="top", fontsize=6.5, color="0.35")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(tick_L))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.set_xlabel("List size $L$", fontsize=8)
    ax.yaxis.set_major_locator(LogLocator(subs=(1,)))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.tick_params(labelsize=7)
    ax.grid(True, which="major", color="0.88", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=9)
axes[0].set_ylabel("Queries per second (log)", fontsize=8)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7,
           bbox_to_anchor=(0.5, -0.14))
fig.tight_layout()
os.makedirs(FIGURES, exist_ok=True)
path = os.path.join(FIGURES, "qps_vs_L.png")
fig.savefig(path, dpi=200, bbox_inches="tight")
print("wrote", path)
