# Parallel Graph-Based Approximate Nearest-Neighbor Search on CPUs and GPUs

**15-418/618, Fall 2026 final project**  
**Team:** Mu-Wei Hsieh, Ryder (ShengHua) Chou

We parallelized graph-based approximate nearest-neighbor search (beam search on the bottom layer of
an HNSW graph) with OpenMP on an 8-core Intel CPU and with CUDA on an NVIDIA RTX 2080 (GHC machines),
and compared three ways of mapping queries onto the GPU. For a batch of 800 queries, our best
GPU version is 6.5 to 7.5 times faster than 8 CPU threads, but the CPU is faster for single queries and
small batches.

## Reports

- [Project Proposal](proposal.md) ([PDF](proposal.pdf))
- [Milestone Report](milestone.md) ([PDF](milestone.pdf))
- Final Report, Dec 10

## Versions

| Version | Source | Mapping |
|---|---|---|
| Serial | `src/search.h` | the reference search, also used by OpenMP |
| OpenMP | `src/omp_search.cpp` | one CPU thread per query |
| GPU, thread per query | `src/cuda_thread_search.cu` | one GPU thread per query |
| GPU, warp per query | `src/cuda_warp_search.cu` | one warp per query: 32 lanes share each distance, lane 0 updates the candidate list |
| GPU, warp per query, shared-memory list | `src/cuda_warp_shared_search.cu` | same, with each warp's candidate list in shared memory |

Every run is checked against the serial search query by query. All match, except one GIST1M query
at L = 80 in the warp versions (a different summation order); recall is the same.

## Results

Queries per second at a batch of 800 queries, at recall@10 of about 0.95 (Intel i7-9700, 8 cores;
NVIDIA RTX 2080). Speedups are over OpenMP with 8 threads.

| Version | SIFT1M (128-d, L = 60) | GIST1M (960-d, L = 400) |
|---|---|---|
| OpenMP, 8 threads | 28,249 (1.0x) | 1,071 (1.0x) |
| hnswlib, 8 threads | 30,804 (1.1x) | 1,056 (1.0x) |
| GPU, thread per query | 14,271 (0.5x) | 172 (0.2x) |
| GPU, warp per query | 121,006 (4.3x) | 6,403 (6.0x) |
| GPU, warp per query, shared-memory list | 183,328 (6.5x) | 8,001 (7.5x) |

![Queries per second vs. list size](figures/qps_vs_L.png)

- **Batch size decides the winner.** The GPU wins from a batch of 256 queries; with all 9K SIFT1M
  queries it is 9.9 times faster than 8 CPU threads. A single query is about 12 times faster on the CPU.
- **Warp per query beats thread per query** (8.5x on SIFT1M, 37x on GIST1M) through coalesced reads,
  less divergence and more warps to hide memory latency.
- **What limits the GPU** is lane 0's serial work on the candidate list while lanes 1–31 wait
  (`figures/time_split.png`); the CPU is limited by memory bandwidth.

## Running the code

On a GHC machine. Every target runs on SIFT1M by default; add `DATASET=gist` for GIST1M
(for example `make DATASET=gist graph-check`). Each dataset has its own `data/<dataset>`,
`results/<dataset>` and `figures/<dataset>`.

```
make graph-check         # downloads and converts the dataset, builds and exports the graph (an existing
                         # graph is kept), hnswlib baseline, bottom-layer search over L (validation queries)
make hnsw-baseline       # only the full-hnswlib baseline: validation and test queries, 1 and 8 threads
make omp-check           # OpenMP thread scaling (validation queries)
make cpu-experiments     # OpenMP recall vs. QPS sweep and batch sizes (test queries)
make cuda-check          # all CUDA versions vs. serial, block sizes 64/128/256 (validation queries)
make gpu-experiments     # CUDA recall vs. QPS sweep and batch sizes (test queries); CUDA_BLOCK=64 by default
make shared-experiments  # only the shared-memory-list version (check, sweep, batch)
make profile             # Nsight Compute reports for both kernels at batch 32 and full batch
make lane-timing         # in-kernel timers: how long lanes 1-31 wait for lane 0 in both warp versions
make profile-summary     # one table from the two above
make figures             # one dataset's plots into figures/<dataset>/
make compare-figure      # cross-dataset figures: figures/{qps_vs_L,time_split,sift_vs_gist}.png
```

Settings per dataset are at the top of the Makefile: the number of validation queries, the L values
to sweep (`L_SWEEP`) and the main L (`L_MAIN`, the smallest L with recall@10 >= 0.95 on the
validation queries: 60 for SIFT1M, 400 for GIST1M). On GIST1M the thread-per-query batch run uses only
batches of 256 and 800 (`THREAD_BATCHES`), because a batch of 1 would take hours.

The CUDA build uses CUDA 11.7 and `g++-11` when they exist (GHC). GPU QPS counts the whole batch:
copying queries in, clearing the visited bitmaps, the kernel, and copying results back. The base
vectors and the graph are uploaded once, before timing. On macOS without OpenMP, build with `make OMP=`.

**GHC notes.** GIST1M does not fit in the AFS quota, so keep the data on local disk with
`mkdir -p /tmp/$USER/data && ln -s /tmp/$USER/data data` (the daily reboot clears `/tmp`). GHC
machines are shared, so before timing check `uptime` and `nvidia-smi`, and run a quick speed test:
`./bin/cuda_warp_shared_search data/sift data/sift/graph_M16_ef200.bin val check /tmp/$USER/check.csv 64 60`
should give about 200,000 QPS at a batch of 1,000 on an RTX 2080.
