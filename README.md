# Parallel Graph-Based Approximate Nearest-Neighbor Search on GPUs

**15-418/618, Fall 2026 final project**  
**Team:** Mu-Wei Hsieh, Ryder (ShengHua) Chou

We are going to implement graph-based nearest-neighbor search on both GPU and multi-core CPU platforms, and analyze how different ways of mapping queries onto GPU threads affect performance.

## Reports

- [Project Proposal](proposal.md) ([PDF](proposal.pdf)), Nov 9
- [Milestone Report](milestone.md) ([PDF](milestone.pdf))
- Final Report, due Dec 10

## Schedule

Completed: serial, OpenMP and three CUDA versions, and experiments A–D on SIFT1M and GIST1M (results in `results/`, plots in `figures/`). Remaining: final report and poster.

| Dates | Mu-Wei Hsieh | Ryder Chou |
|------|--------------|--------------|
| Nov 24–26 | 1. OpenMP version<br>2. Verify results match serial<br>3. CPU thread scaling (1/2/4/8 threads) | 1. Thread-per-query CUDA kernel<br>2. Decide visited-set storage<br>3. Check recall matches serial |
| Nov 27–29 | 1. GIST1M conversion and graph check<br>2. Experiment scripts (CSV output)<br>3. Plotting script | 1. First GPU timings<br>2. Test block sizes 64/128/256<br>3. Start warp-per-query kernel |
| Nov 30–Dec 2 | 1. Experiment A (recall vs. throughput) for CPU and thread-per-query<br>2. Experiment B (batch size) for CPU and thread-per-query | 1. Finish and verify warp-per-query kernel<br>2. Nsight Compute profiling (experiment D) |
| Dec 3–6 | 1. Experiment C (SIFT1M vs. GIST1M)<br>2. Final plots | 1. Bottleneck analysis from profiling<br>2. Stretch goals, if core results are done |
| Dec 7–9 | 1. Final report: results and analysis sections | 1. Final report: GPU design and profiling sections |
| Dec 10–11 | 1. Submit report (Dec 10)<br>2. Poster<br>3. Submit source code to Autolab | 1. Submit report (Dec 10)<br>2. Poster<br>3. Poster session (Dec 11, 8:30am) |

Detailed task checklist and work split: [PLAN.md](PLAN.md)

## Results

Queries per second at a batch of 800 queries, at recall@10 of about 0.95 (GHC: Intel i7-9700, 8 cores; NVIDIA RTX 2080).
Speedups are over OpenMP with 8 threads.

| Version | SIFT1M (128-d, L = 60) | GIST1M (960-d, L = 400) |
|---|---|---|
| OpenMP, 8 threads | 28,249 (1.0x) | 1,071 (1.0x) |
| GPU, thread per query | 14,271 (0.5x) | 172 (0.2x) |
| GPU, warp per query | 121,006 (4.3x) | 6,403 (6.0x) |
| GPU, warp per query, shared-memory list | 183,328 (6.5x) | 8,001 (7.5x) |

![SIFT1M vs. GIST1M](figures/sift_vs_gist.png)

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
make cuda-check          # all CUDA kernels vs. serial, block sizes 64/128/256 (validation queries)
make gpu-experiments     # CUDA recall vs. QPS sweep and batch sizes (test queries); CUDA_BLOCK=64 by default
make shared-experiments  # only the warp version with its candidate list in shared memory (check, sweep, batch)
make profile             # experiment D: ncu reports for both kernels at batch 32 and full batch
make lane-timing         # experiment D: how long lanes 1-31 wait for lane 0 in warp-per-query
make profile-summary     # experiment D: one table from the two above
make figures             # one dataset's plots into figures/<dataset>/
make compare-figure      # experiment C: SIFT1M vs. GIST1M at a batch of 800 queries (figures/sift_vs_gist.png)
```

Settings per dataset are at the top of the Makefile: the number of validation queries, the L
values to sweep (`L_SWEEP`) and the main and high-recall L (`L_MAIN`, chosen from the graph
check so that recall@10 >= 0.95 on the validation queries). SIFT1M uses L = 60 and 100, GIST1M
L = 400 and 600. On GIST1M the GPU thread-per-query batch run uses only batches of 256 and 800
(`THREAD_BATCHES`), because a batch of 1 would take hours.

The CUDA build uses CUDA 11.7 and `g++-11` automatically when they exist (GHC). Each query
has a global-memory visited bitmap. In warp-per-query mode, 32 lanes cooperate on each
distance and lane 0 updates the candidate list. A third version (`cuda_warp_shared_search`) is
the same warp search with each warp's candidate list in shared memory, because profiling showed
lane 0's list insertions in global memory take about 66% of the time. GPU QPS uses total time per batch: copying
queries in, clearing the bitmaps, the kernel, and copying ids back. The base vectors and the
graph are uploaded once, before timing.

Outputs go to `results/<dataset>/`. On macOS without OpenMP, build with `make OMP=`.

On GHC, GIST1M does not fit in the AFS quota: put the data on the machine's local disk with
`mkdir -p /tmp/$USER/data && ln -s /tmp/$USER/data data` (the daily reboot clears `/tmp`, so
redo the data setup after it). GHC machines are shared, and one had a GPU about 12x slower than
the others, so before timing check `uptime`, `nvidia-smi`, and run a quick speed test:
`./bin/cuda_warp_shared_search data/sift data/sift/graph_M16_ef200.bin val check /tmp/$USER/check.csv 64 60`
should give about 200,000 QPS at a batch of 1000 on an RTX 2080.
