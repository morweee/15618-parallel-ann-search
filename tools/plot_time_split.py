"""Where one query's time goes in the two warp-per-query versions, from the in-kernel timers.

Usage: python3 tools/plot_time_split.py [RESULTS_ROOT=results] [FIGURES_ROOT=figures]
Reads RESULTS_ROOT/<dataset>/gpu_warp{,_shared}_lane_timing_M16_ef200_test.csv (block 64, all test
queries, main L) and writes FIGURES_ROOT/time_split.png. Each bar is cycles per query, scaled so the
version with the list in global memory is 100 on each dataset. Lanes 1-31 are idle exactly while lane 0
works alone, so the bar splits into: all lanes working (mostly distances), lane 0 inserting, and lane 0
checking visited or picking the next candidate.
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results"
FIGURES = sys.argv[2] if len(sys.argv) > 2 else "figures"
TAG = "M16_ef200"
# dataset, label, main L, batch = all test queries
DATASETS = [("sift", "SIFT1M, $L = 60$", 60, 9000), ("gist", "GIST1M, $L = 400$", 400, 800)]
VERSIONS = [("gpu_warp", "list in global memory"), ("gpu_warp_shared", "list in shared memory")]
PARTS = [("all", "all 32 lanes working (mostly distances)", "#4c72b0"),
         ("insert", "lane 0 alone: insert into list", "#dd8452"),
         ("visited", "lane 0 alone: visited check and pick", "#55a868")]


def row(dataset, version, L, batch):
    path = os.path.join(ROOT, dataset, f"{version}_lane_timing_{TAG}_test.csv")
    with open(path) as f:
        for r in csv.DictReader(f):
            if int(r["L"]) == L and int(r["block_size"]) == 64 and int(r["batch"]) == batch:
                return {k: float(v) for k, v in r.items()}
    sys.exit(f"no row with L = {L}, block 64, batch {batch} in {path}")


bars = []  # (label, segments as % of the global-list cycles, cycles, note)
for dataset, name, L, batch in DATASETS:
    base = row(dataset, VERSIONS[0][0], L, batch)["cycles_per_query"]
    for version, vlabel in VERSIONS:
        r = row(dataset, version, L, batch)
        scale = r["cycles_per_query"] / base * 100
        seg = {"all": 100 - r["idle_pct"], "insert": r["insert_pct"],
               "visited": r["visited_pct"] + r["select_pct"]}
        note = f"{r['cycles_per_query'] / 1e6:.1f}M cycles"
        if version != VERSIONS[0][0]:
            note += f" ({base / r['cycles_per_query']:.2f}x fewer)"
        bars.append((vlabel, {k: v * scale / 100 for k, v in seg.items()}, note))

fig, ax = plt.subplots(figsize=(6.0, 2.4))
ys = [3.4, 2.7, 1.0, 0.3]  # gap between the two datasets
for y, (label, seg, note) in zip(ys, bars):
    left = 0
    for key, plabel, color in PARTS:
        ax.barh(y, seg[key], left=left, height=0.62, color=color, edgecolor="white", linewidth=0.8,
                label=plabel if y == ys[0] else None)
        if seg[key] >= 9:
            ax.text(left + seg[key] / 2, y, f"{seg[key]:.0f}", ha="center", va="center",
                    fontsize=8, color="white")
        left += seg[key]
    ax.text(left + 1.5, y, note, va="center", fontsize=8)
ax.set_yticks(ys, [b[0] for b in bars], fontsize=8)
for (dataset, name, L, batch), y in zip(DATASETS, (ys[0], ys[2])):
    ax.text(0, y + 0.52, name, fontsize=9, fontweight="bold", va="bottom")
ax.set_xlim(0, 140)
ax.set_xticks(range(0, 101, 20))
ax.tick_params(axis="x", labelsize=8)
ax.set_xlabel("Cycles per query (list in global memory = 100)", fontsize=9)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.04), ncol=2, fontsize=8, frameon=False)
fig.tight_layout()
os.makedirs(FIGURES, exist_ok=True)
out = os.path.join(FIGURES, "time_split.png")
fig.savefig(out, dpi=200, bbox_inches="tight")
print("wrote", out)
