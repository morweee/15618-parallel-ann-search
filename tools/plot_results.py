"""Make one dataset's report figures from its CSVs (make figures, or make DATASET=gist figures).

Usage: python3 tools/plot_results.py RESULTS_DIR FIGURES_DIR [DATASET=sift] [MAIN_L=60]
Writes FIGURES_DIR/recall_vs_qps.png  (experiment A)
       FIGURES_DIR/batch_size.png     (experiment B, at L = MAIN_L)
       FIGURES_DIR/thread_scaling.png (OpenMP thread scaling)

A version is drawn when its CSV exists in RESULTS_DIR (cpu_*, gpu_thread_*, gpu_warp_*,
gpu_warp_shared_*, hnsw_baseline_*). The SIFT1M vs. GIST1M figure is tools/plot_compare.py.
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator

RESULTS = sys.argv[1] if len(sys.argv) > 1 else "results/sift"
FIGURES = sys.argv[2] if len(sys.argv) > 2 else "figures/sift"
DATASET = sys.argv[3] if len(sys.argv) > 3 else "sift"
MAIN_L = int(sys.argv[4]) if len(sys.argv) > 4 else 60  # main setting (recall >= 0.95 on validation)
NAME = {"sift": "SIFT1M", "gist": "GIST1M"}.get(DATASET, DATASET)
TAG = "M16_ef200"
LABEL_L = {"sift": (10, 40, 60, 200), "gist": (10, 100, 400, 800)}  # L values labeled in the recall plot

# One color and marker per version, the same in every figure.
STYLE = {
    "omp1":   dict(color="tab:blue", marker="o", label="OpenMP, 1 thread"),
    "omp8":   dict(color="tab:orange", marker="s", label="OpenMP, 8 threads"),
    "thread": dict(color="tab:green", marker="^", label="GPU, thread per query"),
    "warp":   dict(color="tab:red", marker="v", label="GPU, warp per query"),
    "warp_shared": dict(color="tab:purple", marker="D", label="GPU, warp per query, shared-memory list"),
}


def number_or_text(value):
    try:
        return float(value)
    except ValueError:
        return value  # e.g. the "split" column (val / test)


def read_rows(name):
    """Rows of RESULTS_DIR/<name> as dicts (numbers where possible), or [] if the file does not exist."""
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [{key: number_or_text(value) for key, value in row.items()} for row in csv.DictReader(f)]


def plot_recall_vs_qps():
    """Experiment A: recall@10 vs. queries/s, one line per version (higher and further right is better)."""
    fig, ax = plt.subplots(figsize=(6.8, 4.0))  # about the report page width, so text is not shrunk

    sweep = read_rows(f"cpu_sweep_{TAG}_test.csv")
    for threads, key in [(1, "omp1"), (8, "omp8")]:
        rows = [r for r in sweep if r["threads"] == threads]
        ax.plot([r["recall_at_10"] for r in rows], [r["qps"] for r in rows], "-", **STYLE[key])

    for key in ["thread", "warp", "warp_shared"]:
        rows = read_rows(f"gpu_{key}_sweep_{TAG}_test.csv")
        if rows:
            ax.plot([r["recall_at_10"] for r in rows], [r["qps"] for r in rows], "-", **STYLE[key])

    # Full hnswlib (all layers) on the same test queries, 1 and 8 threads. Older baseline files
    # only have the validation queries with 1 thread, so they are labeled as such.
    hnsw = read_rows(f"hnsw_baseline_{TAG}.csv")
    if hnsw and "split" in hnsw[0]:
        for threads, style in [(1, "x--"), (8, "+:")]:
            rows = [r for r in hnsw if r["split"] == "test" and r["threads"] == threads]
            ax.plot([r["recall_at_10"] for r in rows], [r["qps"] for r in rows], style, color="gray",
                    label=f"hnswlib, {threads} thread{'s' if threads > 1 else ''}")
    elif hnsw:
        ax.plot([r["recall_at_10"] for r in hnsw], [r["qps_1thread"] for r in hnsw], "x--",
                color="gray", label="hnswlib, 1 thread (val queries)")

    # Label L on the fastest GPU curve, so points can be matched to the text, and mark the main setting.
    best = read_rows(f"gpu_warp_shared_sweep_{TAG}_test.csv")
    for r in best:
        if int(r["L"]) in LABEL_L.get(DATASET, ()):
            ax.annotate(f"L = {int(r['L'])}", (r["recall_at_10"], r["qps"]), textcoords="offset points",
                        xytext=(7, 5), ha="left", va="bottom", fontsize=8, color="0.25")
    main = [r for r in best if int(r["L"]) == MAIN_L]
    if main:
        ax.axvline(main[0]["recall_at_10"], color="0.5", lw=0.8, ls=":", zorder=0)

    ax.set_yscale("log")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.6)  # room for the labels above the top curve
    ax.set_xlim(right=1.03)
    plain_numbers(ax.yaxis)
    ax.set_xlabel("Recall@10")
    ax.set_ylabel("Queries per second (log scale)")
    ax.set_title(f"Recall vs. throughput, {NAME}")
    light_grid(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=8)  # below, hides no line
    save(fig, "recall_vs_qps.png")


def plot_batch_size():
    """Experiment B: throughput and batch latency vs. batch size, at L = MAIN_L."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))

    versions = [(f"cpu_batch_{TAG}_test.csv", "omp8"),
                (f"gpu_thread_batch_{TAG}_test.csv", "thread"),
                (f"gpu_warp_batch_{TAG}_test.csv", "warp"),
                (f"gpu_warp_shared_batch_{TAG}_test.csv", "warp_shared")]
    tested = set()  # batch sizes that appear in any file, used as the x ticks
    for name, key in versions:
        rows = [r for r in read_rows(name) if r["L"] == MAIN_L]
        if not rows:
            continue
        batches = [r["batch"] for r in rows]
        tested.update(batches)
        left.plot(batches, [r["qps"] for r in rows], "-", **STYLE[key])
        right.plot(batches, [r["avg_batch_latency_ms"] for r in rows], "-", **STYLE[key])

    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_yscale("log")
        # Label every tested batch size, but leave a label out when it is too close to the
        # previous one on the log axis (800 and 1,024 on SIFT1M would overlap).
        ticks, labels, last = sorted(tested), [], None
        for t in ticks:
            close = last is not None and t / last < 1.5
            labels.append("" if close else f"{t:,.0f}")
            if not close:
                last = t
        ax.set_xticks(ticks, labels)
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        plain_numbers(ax.yaxis)
        ax.set_xlabel("Batch size (queries)")
        light_grid(ax)
    # One legend for both panels, below them, so it never covers a line.
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.09), frameon=False)
    left.set_ylabel("Queries per second")
    left.set_title(f"Throughput vs. batch size, {NAME} (L = {MAIN_L})")
    right.set_ylabel("Time per batch (ms)")
    right.set_title(f"Latency vs. batch size, {NAME} (L = {MAIN_L})")
    save(fig, "batch_size.png")


def plot_thread_scaling():
    """OpenMP speedup over serial vs. number of threads, with the ideal line."""
    rows = read_rows(f"omp_{TAG}_val.csv")
    fig, ax = plt.subplots(figsize=(5, 4))
    threads = sorted({r["threads"] for r in rows})
    ax.plot(threads, threads, "--", color="gray", label="ideal")
    for L, style in zip(sorted({r["L"] for r in rows}), ["o-", "s-", "^-", "v-"]):
        mine = [r for r in rows if r["L"] == L]
        ax.plot([r["threads"] for r in mine], [r["speedup_vs_serial"] for r in mine], style, label=f"L = {L:.0f}")
    ax.set_xlabel("Threads")
    ax.set_ylabel("Speedup over serial")
    ax.set_title(f"OpenMP thread scaling, {NAME}")
    ax.set_xticks(threads)
    ax.grid(True, alpha=0.3)
    ax.legend()
    save(fig, "thread_scaling.png")


def plain_numbers(axis):
    """Label a log axis 20,000 instead of 2 x 10^4, with ticks at 1, 2, 5, 10, 20, 50, ..."""
    axis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    axis.set_minor_formatter(FuncFormatter(lambda v, _: ""))


def light_grid(ax):
    """Only the labeled values get a grid line, kept faint so the data stands out."""
    ax.grid(True, which="major", color="0.88", linewidth=0.6)
    ax.grid(False, which="minor")
    ax.set_axisbelow(True)


def save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    path = os.path.join(FIGURES, name)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")  # keep legends placed outside the axes
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    plot_recall_vs_qps()
    plot_batch_size()
    plot_thread_scaling()
