"""Experiment D summary table: one row per metric, one column per kernel and batch size.

Reads the ncu exports written by tools/profile.sh (launch 0 = batch 32, launch 1 = full batch)
and the lane timing CSV from `make lane-timing` (block size 64 row), and writes one CSV.

Usage: python3 tools/profile_summary.py [profile_dir] [lane_timing.csv] [out.csv]
"""
import csv
import re
import sys

profile_dir = sys.argv[1] if len(sys.argv) > 1 else "results/sift/profile"
lane_csv = sys.argv[2] if len(sys.argv) > 2 else "results/sift/gpu_warp_lane_timing_M16_ef200_test.csv"
out_csv = sys.argv[3] if len(sys.argv) > 3 else "results/sift/profile_summary_M16_ef200_test.csv"

COLUMNS = [("thread", "0", "thread_batch32"), ("thread", "1", "thread_full"),
           ("warp", "0", "warp_batch32"), ("warp", "1", "warp_full")]
BATCH = {"0": "32", "1": None}  # None: the largest batch in the lane timing file

# (row name, unit, ncu section, ncu metric name) taken straight from the details page.
DETAILS = [
    ("kernel_time", "ms", "GPU Speed Of Light Throughput", "Duration"),
    ("grid_blocks", "blocks", "Launch Statistics", "Grid Size"),
    ("waves_per_sm", "waves", "Launch Statistics", "Waves Per SM"),
    ("registers_per_thread", "registers", "Launch Statistics", "Registers Per Thread"),
    ("theoretical_occupancy", "%", "Occupancy", "Theoretical Occupancy"),
    ("achieved_occupancy", "%", "Occupancy", "Achieved Occupancy"),
    ("achieved_warps_per_sm", "warps", "Occupancy", "Achieved Active Warps Per SM"),
    ("no_eligible_warp", "% of cycles", "Scheduler Statistics", "No Eligible"),
    ("issue_slots_busy", "%", "Compute Workload Analysis", "Issue Slots Busy"),
    ("active_threads_per_warp", "of 32", "Warp State Statistics", "Avg. Active Threads Per Warp"),
    ("not_predicated_off_threads_per_warp", "of 32", "Warp State Statistics",
     "Avg. Not Predicated Off Threads Per Warp"),
    ("branch_efficiency", "%", "Source Counters", "Branch Efficiency"),
    ("divergent_branches_per_scheduler", "branches", "Source Counters", "Avg. Divergent Branches"),
    ("warp_cycles_per_issued_instruction", "cycles", "Warp State Statistics",
     "Warp Cycles Per Issued Instruction"),
    ("l1_hit_rate", "%", "Memory Workload Analysis", "L1/TEX Hit Rate"),
    ("l2_hit_rate", "%", "Memory Workload Analysis", "L2 Hit Rate"),
    ("dram_throughput", "% of peak", "GPU Speed Of Light Throughput", "DRAM Throughput"),
    ("memory_throughput", "% of peak", "GPU Speed Of Light Throughput", "Memory [%]"),
    ("compute_throughput", "% of peak", "GPU Speed Of Light Throughput", "Compute (SM) [%]"),
]


def number(text):
    return float(text.replace(",", ""))


def read_details(kind):
    values, rules = {}, {}
    with open(f"{profile_dir}/{kind}_details.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["Metric Name"]:
                values[(r["ID"], r["Section Name"], r["Metric Name"])] = r["Metric Value"]
            if r["Rule Name"]:  # a rule can appear more than once; keep every message
                rules[(r["ID"], r["Rule Name"])] = rules.get((r["ID"], r["Rule Name"]), "") + " " + r["Rule Description"]
    return values, rules


def read_metrics(kind):
    with open(f"{profile_dir}/{kind}_metrics.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return {r["ID"]: r for r in rows[1:]}  # row 0 holds the units


def rule_number(text, pattern):
    """The number captured by `pattern` in an ncu rule message, or None if it is not there."""
    m = re.search(pattern, text)
    return number(m.group(1)) if m else None


details = {kind: read_details(kind) for kind in ("thread", "warp")}
metrics = {kind: read_metrics(kind) for kind in ("thread", "warp")}
with open(lane_csv, newline="") as f:
    lane_rows = [r for r in csv.DictReader(f) if r["block_size"] == "64"]
lane_full = max(lane_rows, key=lambda r: int(r["batch"]))["batch"]

rows = []
for name, unit, section, metric in DETAILS:
    rows.append([name, unit] + [number(details[k][0][(i, section, metric)]) for k, i, _ in COLUMNS])


def derived(name, unit, fn):
    rows.append([name, unit] + [fn(k, i) for k, i, _ in COLUMNS])


def detail(k, i, section, metric):
    return number(details[k][0][(i, section, metric)])


def metric(k, i, m):
    return number(metrics[k][i][m])


derived("sm_active", "% of cycles", lambda k, i: 100 * detail(k, i, "GPU Speed Of Light Throughput", "SM Active Cycles")
        / detail(k, i, "GPU Speed Of Light Throughput", "Elapsed Cycles"))
derived("sectors_per_global_load", "sectors", lambda k, i: metric(k, i, "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum")
        / metric(k, i, "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"))
derived("dram_read", "GB", lambda k, i: metric(k, i, "dram__bytes_read.sum"))
# Not plain metrics in the CSV export, so read them from ncu's rule messages.
derived("global_memory_wait_share", "% of cycles between instructions", lambda k, i: rule_number(
    details[k][1].get((i, "CPIStall"), ""), r"L1TEX \(local.*?This represents about ([\d.]+)%"))
derived("uncoalesced_excess_sectors", "% of global sectors", lambda k, i: rule_number(
    details[k][1].get((i, "UncoalescedGlobalAccess"), ""), r"excessive sectors \(([\d.]+)%") or 0.0)


def lane(field):
    by_batch = {r["batch"]: r for r in lane_rows}
    return [None, None, number(by_batch["32"][field]), number(by_batch[lane_full][field])]


for name, field in [("lanes_1_31_idle", "idle_pct"), ("lane0_insert", "insert_pct"),
                    ("lane0_visited_check", "visited_pct"), ("lane0_select_next", "select_pct")]:
    rows.append([name, "% of cycles"] + lane(field))

def fmt(v):
    if v is None:
        return ""
    return f"{v:.0f}" if abs(v) >= 1000 else f"{v:.4g}"


with open(out_csv, "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["metric", "unit"] + [c for _, _, c in COLUMNS])
    for row in rows:
        w.writerow(row[:2] + [fmt(v) for v in row[2:]])
print(f"wrote {out_csv}")
