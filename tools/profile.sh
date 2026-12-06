#!/bin/sh
# Experiment D: Nsight Compute profiles of both CUDA kernels at batch 32 and at full batch (L = 60).
# Usage: tools/profile.sh [DATA_DIR] [GRAPH_FILE] [block_size]
#   NCU=/path/to/ncu   ncu to use (default: CUDA 11.7's on GHC, otherwise ncu on PATH)
#   OUT=dir            where reports go (default results/profile; *.ncu-rep files are not committed)
#
# For each kernel this writes:
#   results/gpu_<kind>_profile_M16_ef200_test.csv  timings and occupancy from a normal run (no ncu)
#   $OUT/<kind>.ncu-rep        full report (--set full, with source), open in the Nsight Compute GUI
#   $OUT/<kind>_details.csv    every section of the report, launch 0 = batch 32, launch 1 = full batch
#   $OUT/<kind>_metrics.csv    the metrics below, used in the report table
set -e
DATA=${1:-data/sift}
GRAPH=${2:-$DATA/graph_M16_ef200.bin}
BLOCK=${3:-64}
OUT=${OUT:-results/profile}
if [ -z "$NCU" ]; then
    if [ -x /usr/local/cuda-11.7/bin/ncu ]; then NCU=/usr/local/cuda-11.7/bin/ncu; else NCU=ncu; fi
fi

# How full the GPU is, divergence / idle lanes, and memory access pattern.
METRICS=gpu__time_duration.sum,\
launch__grid_size,launch__block_size,launch__registers_per_thread,launch__waves_per_multiprocessor,\
sm__maximum_warps_per_active_cycle_pct,sm__warps_active.avg.pct_of_peak_sustained_active,\
sm__cycles_active.avg,sm__cycles_elapsed.avg,\
sm__throughput.avg.pct_of_peak_sustained_elapsed,\
gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,\
smsp__inst_executed.sum,smsp__thread_inst_executed.sum,smsp__thread_inst_executed_per_inst_executed.ratio,\
smsp__sass_average_branch_targets_threads_uniform.pct,smsp__sass_branch_targets_threads_divergent.sum,\
l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct

mkdir -p "$OUT" results
for kind in thread warp; do
    case $kind in
        thread) kernel=search_threads ;;
        warp) kernel=search_warps ;;
    esac
    bin=./bin/cuda_${kind}_search
    # Timings under ncu are meaningless (each kernel is replayed many times), so time without it.
    $bin "$DATA" "$GRAPH" test profile "results/gpu_${kind}_profile_M16_ef200_test.csv" "$BLOCK"
    "$NCU" --set full --import-source yes -k "$kernel" -f -o "$OUT/$kind" \
        $bin "$DATA" "$GRAPH" test profile "$OUT/${kind}_under_ncu.csv" "$BLOCK"
    "$NCU" --import "$OUT/$kind.ncu-rep" --page details --csv > "$OUT/${kind}_details.csv"
    "$NCU" --import "$OUT/$kind.ncu-rep" --page raw --csv --metrics "$METRICS" > "$OUT/${kind}_metrics.csv"
done
echo "wrote $OUT/{thread,warp}.ncu-rep and CSV exports"
