"""Experiment C figure: SIFT1M vs. GIST1M at a common batch size (make compare-figure).

Usage: python3 tools/plot_compare.py [RESULTS_ROOT=results] [FIGURES_ROOT=figures]
Reads RESULTS_ROOT/<dataset>/{cpu,gpu_*}_batch_M16_ef200_test.csv for sift and gist, at each
dataset's main L (the first L in its batch CSV, chosen for recall >= 0.95 on validation) and a
batch of 800 queries (all GIST1M test queries). Writes FIGURES_ROOT/sift_vs_gist.png and prints
the numbers behind it.
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results"
FIGURES = sys.argv[2] if len(sys.argv) > 2 else "figures"
TAG = "M16_ef200"
BATCH = 800
DATASETS = [("sift", "SIFT1M (128-d)"), ("gist", "GIST1M (960-d)")]
# Same colors as tools/plot_results.py.
VERSIONS = [("cpu", "OpenMP, 8 threads", "tab:orange"),
            ("gpu_thread", "GPU, thread per query", "tab:green"),
            ("gpu_warp", "GPU, warp per query", "tab:red"),
            ("gpu_warp_shared", "GPU, warp per query,\nshared-memory list", "tab:purple")]


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


# qps[dataset][version] at the dataset's main L and batch 800
qps, labels = {}, {}
for ds, name in DATASETS:
    cpu = read_rows(f"{ROOT}/{ds}/cpu_batch_{TAG}_test.csv")
    if not cpu:
        continue
    main_L = cpu[0]["L"]
    recall = next((r["recall_at_10"] for r in cpu if r["L"] == main_L and r["batch"] == BATCH), None)
    qps[ds] = {}
    for key, _, _ in VERSIONS:
        rows = read_rows(f"{ROOT}/{ds}/{key}_batch_{TAG}_test.csv")
        row = next((r for r in rows if r["L"] == main_L and r["batch"] == BATCH
                    and r.get("threads", 8) == 8), None)
        if row:
            qps[ds][key] = row["qps"]
    labels[ds] = f"{name}\nL = {main_L:.0f}" + (f", recall {recall:.3f}" if recall else "")

datasets = [ds for ds, _ in DATASETS if qps.get(ds)]
if not datasets:
    raise SystemExit(f"no batch results with a batch of {BATCH} under {ROOT}/")

# Print the table behind the figure.
print(f"queries/s at batch {BATCH} (speedup over OpenMP 8 threads)")
for ds in datasets:
    base = qps[ds].get("cpu")
    cells = [f"{key}: {q:,.0f}" + (f" ({q / base:.1f}x)" if base else "") for key, q in qps[ds].items()]
    print(f"  {ds}: " + ", ".join(cells))

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
width = 0.8 / len(VERSIONS)
for i, (key, label, color) in enumerate(VERSIONS):
    xs = [d + (i - (len(VERSIONS) - 1) / 2) * width for d in range(len(datasets))]
    q = [qps[ds].get(key, 0) for ds in datasets]
    speedup = [qps[ds].get(key, 0) / qps[ds]["cpu"] if qps[ds].get("cpu") else 0 for ds in datasets]
    left.bar(xs, q, width, color=color, label=label)
    right.bar(xs, speedup, width, color=color, label=label)
    for x, s in zip(xs, speedup):
        if s:
            right.text(x, s, f"{s:.1f}x", ha="center", va="bottom", fontsize=8)

for ax in (left, right):
    ax.set_xticks(range(len(datasets)), [labels[ds] for ds in datasets])
    ax.grid(True, axis="y", which="both", alpha=0.3)
left.set_yscale("log")
left.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))  # 1,000 / 2,000 / 5,000 / ...
left.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
left.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
left.set_ylabel("Queries per second (log scale)")
left.set_title(f"Throughput at a batch of {BATCH} queries")
right.set_ylabel("Speedup over OpenMP, 8 threads")
right.set_title("Speedup over the 8-core CPU version")
handles, names = left.get_legend_handles_labels()
fig.legend(handles, names, loc="lower center", ncol=len(names), bbox_to_anchor=(0.5, -0.12), frameon=False)

os.makedirs(FIGURES, exist_ok=True)
path = os.path.join(FIGURES, "sift_vs_gist.png")
fig.tight_layout()
fig.savefig(path, dpi=200, bbox_inches="tight")
print("wrote", path)
