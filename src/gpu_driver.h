// Shared code for the three CUDA versions (cuda_thread_search.cu, cuda_warp_search.cu and
// cuda_warp_shared_search.cu): device helpers used by the kernels, GPU buffers, timing, the check against serial, and main.
// Each version only supplies its kernel and a launch function.
//
// Usage: <binary> DATA_DIR GRAPH_FILE [val|test] [check|sweep|batch|profile] [out.csv] [block_size] [L list] [batch list]
//   check: L = 60, 100; block sizes 64/128/256; batches of 256 and all queries (pick the block size)
//   sweep: L = 10..200, all queries in one batch (experiment A, recall vs. QPS)
//   batch: L = 60, 100; batches of 1/32/256/800/1024/all queries (experiment B)
//   profile: L = 60; exactly two kernel launches, a batch of 32 then all queries (experiment D,
//            run under ncu; no warm-up or repeats so launch 0 is batch 32 and launch 1 is full)
// The L values above are the SIFT1M defaults; an L list such as 60,100 replaces them
// (profile uses only its first value). A batch list such as 256,800 replaces the batch sizes of
// the batch experiment (used for thread-per-query on GIST1M, where a batch of 1 takes seconds).
// QPS uses the total time per batch: copying queries in, clearing visited bitmaps, the
// kernel, and copying ids back. Base vectors and the graph are uploaded once, before timing.
#pragma once

#include <cuda_runtime.h>

#include <cstdlib>

#include "search.h"

constexpr int k = 10;
constexpr int warp_width = 32;
constexpr unsigned warp_mask = 0xffffffffu;

__device__ bool mark_visited(uint32_t *visited, int32_t v) {
    uint32_t &word = visited[v / 32];
    uint32_t bit = uint32_t{1} << (v % 32);
    bool seen = (word & bit) != 0;
    word |= bit;
    return seen;
}

__device__ int insert_candidate(Candidate *list, int &size, int L, int32_t v, float dist) {
    if (size == L && dist >= list[size - 1].dist) return size;

    int i = size;
    while (i > 0 && list[i - 1].dist > dist) {
        list[i] = list[i - 1];
        i--;
    }
    list[i] = {dist, v, false};
    if (size < L) size++;
    return i;
}

static void check_cuda(cudaError_t status, const char *call) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(status));
    std::exit(1);
}

#define CUDA(call) check_cuda((call), #call)

template <typename T>
static T *device_array(size_t count) {
    T *ptr = nullptr;
    CUDA(cudaMalloc(&ptr, count * sizeof(T)));
    return ptr;
}


// Device buffers, sized once for the largest batch and the largest L.
struct GpuBuffers {
    float *base, *queries;
    int32_t *adj, *ids;
    uint32_t *visited;      // one bitmap of bitmap_words per query in the batch
    Candidate *candidates;  // room for one list of max_L + 1 per query (kernels use L + 1 each)
    size_t bitmap_words;
};

// Each version provides this: launch its kernel on the first `count` queries in d.queries.
typedef void (*LaunchFn)(const GpuBuffers &d, const Graph &g, size_t dim, int count, int L, int block);

struct GpuResult {
    double total_ms = 0;   // copies + clearing bitmaps + kernels, all batches
    double kernel_ms = 0;  // kernels only
    double recall = 0;
    size_t mismatches = 0;
};

// Search the first `n` queries, `batch` at a time. A batch must finish before the next starts.
static GpuResult run_gpu(LaunchFn launch, const GpuBuffers &d, const Graph &g, const FloatVecs &q,
                         const IntVecs &gt, const std::vector<int32_t> &ref, size_t n, size_t batch,
                         int L, int block, std::vector<int32_t> &ids, cudaEvent_t start, cudaEvent_t stop) {
    GpuResult r;
    double t0 = now_sec();
    for (size_t offset = 0; offset < n; offset += batch) {
        int count = (int)std::min(batch, n - offset);
        CUDA(cudaMemcpy(d.queries, q.row(offset), count * q.d * sizeof(float), cudaMemcpyHostToDevice));
        CUDA(cudaMemset(d.visited, 0, count * d.bitmap_words * sizeof(uint32_t)));
        CUDA(cudaEventRecord(start));
        launch(d, g, q.d, count, L, block);
        CUDA(cudaGetLastError());
        CUDA(cudaEventRecord(stop));
        CUDA(cudaMemcpy(&ids[offset * k], d.ids, (size_t)count * k * sizeof(int32_t), cudaMemcpyDeviceToHost));
        float elapsed = 0;
        CUDA(cudaEventElapsedTime(&elapsed, start, stop));
        r.kernel_ms += elapsed;
    }
    r.total_ms = (now_sec() - t0) * 1000;

    for (size_t i = 0; i < n; i++) {
        r.recall += recall_at_k(&ids[i * k], gt.row(i), k);
        if (!std::equal(&ref[i * k], &ref[i * k] + k, &ids[i * k])) r.mismatches++;
    }
    r.recall /= n;
    return r;
}

// How full a launch makes the GPU, from the occupancy API (profile mode; ncu measures the rest).
struct Occupancy {
    int sms, regs_per_thread, blocks_per_sm;
    double theoretical_pct;  // resident warps per SM / maximum warps per SM
    size_t grid_blocks, sms_busy;
    double waves;            // grid blocks / blocks the whole GPU holds at once
    double useful_thread_pct;  // threads that own or help a query / threads launched
};

static Occupancy occupancy(const void *kernel, int block, int threads_per_query, size_t count) {
    cudaDeviceProp p;
    cudaFuncAttributes a;
    Occupancy o;
    CUDA(cudaGetDeviceProperties(&p, 0));
    CUDA(cudaFuncGetAttributes(&a, kernel));
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o.blocks_per_sm, kernel, block, 0));
    o.sms = p.multiProcessorCount;
    o.regs_per_thread = a.numRegs;
    o.theoretical_pct = 100.0 * o.blocks_per_sm * block / p.maxThreadsPerMultiProcessor;
    size_t queries_per_block = block / threads_per_query;
    o.grid_blocks = (count + queries_per_block - 1) / queries_per_block;
    o.sms_busy = std::min(o.grid_blocks, (size_t)o.sms);
    o.waves = (double)o.grid_blocks / ((size_t)o.blocks_per_sm * o.sms);
    o.useful_thread_pct = 100.0 * count * threads_per_query / (o.grid_blocks * block);
    return o;
}

// The whole program; `name` is "thread" or "warp" (used in output and the default CSV name).
// `kernel` and `threads_per_query` (1 or 32) are only used for the occupancy columns in profile mode.
static int gpu_main(int argc, char **argv, const std::string &name, LaunchFn launch,
                    const void *kernel, int threads_per_query) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s DATA_DIR GRAPH_FILE [val|test] [check|sweep|batch|profile] [out.csv] [block_size] [L list] [batch list]\n", argv[0]);
        return 1;
    }
    std::string dir = argv[1];
    std::string split = argc > 3 ? argv[3] : "val";
    std::string exp = argc > 4 ? argv[4] : "check";
    std::string csv = argc > 5 ? argv[5] : "results/gpu_" + name + "_" + exp + "_" + split + ".csv";
    int block_arg = argc > 6 ? std::atoi(argv[6]) : 64;
    std::vector<int> L_arg = argc > 7 ? parse_ints(argv[7]) : std::vector<int>();
    std::vector<int> batch_arg = argc > 8 ? parse_ints(argv[8]) : std::vector<int>();
    if (block_arg < warp_width || block_arg % warp_width != 0 || block_arg > 1024) {
        std::fprintf(stderr, "block_size must be a multiple of 32, at most 1024\n");
        return 1;
    }

    auto base = read_fvecs(dir + "/base.fvecs");
    auto q = read_fvecs(dir + "/query_" + split + ".fvecs");
    auto gt = read_ivecs(dir + "/gt_" + split + ".ivecs");
    Graph g = read_graph(argv[2]);
    if ((size_t)g.n != base.n || q.n != gt.n || q.d != base.d || gt.d < (size_t)k) {
        std::fprintf(stderr, "size mismatch: graph %d, base %zu, queries %zu, gt %zu\n", g.n, base.n, q.n, gt.n);
        return 1;
    }

    // What to run in each experiment. "All queries" is written as batch = q.n.
    std::vector<int> Ls, blocks;
    std::vector<size_t> batches;
    if (exp == "check") {
        Ls = {60, 100};
        blocks = {64, 128, 256};
        batches = {256, q.n};
    } else if (exp == "sweep") {
        Ls = {10, 20, 40, 60, 80, 100, 120, 150, 200};
        blocks = {block_arg};
        batches = {q.n};
    } else if (exp == "batch") {
        Ls = {60, 100};
        blocks = {block_arg};
        batches = batch_sizes(q.n);
        if (!batch_arg.empty()) batches.assign(batch_arg.begin(), batch_arg.end());
    } else if (exp == "profile") {
        Ls = {60};
        blocks = {block_arg};
        batches = {32, q.n};
    } else {
        std::fprintf(stderr, "unknown experiment %s (use check, sweep, batch, or profile)\n", exp.c_str());
        return 1;
    }
    if (!L_arg.empty()) Ls = exp == "profile" ? std::vector<int>{L_arg[0]} : L_arg;
    const int max_L = *std::max_element(Ls.begin(), Ls.end());
    const bool profiling = exp == "profile";
    const int repeats = profiling ? 1 : 5;  // keep the fastest run (GHC GPUs are shared)

    // Upload the base vectors and graph once; size the per-query buffers for the largest batch.
    GpuBuffers d;
    d.bitmap_words = ((size_t)g.n + 31) / 32;
    size_t capacity = *std::max_element(batches.begin(), batches.end());
    if (capacity > q.n) capacity = q.n;
    d.base = device_array<float>(base.data.size());
    d.adj = device_array<int32_t>(g.adj.size());
    d.queries = device_array<float>(capacity * q.d);
    d.visited = device_array<uint32_t>(capacity * d.bitmap_words);
    d.candidates = device_array<Candidate>(capacity * (max_L + 1));
    d.ids = device_array<int32_t>(capacity * k);
    CUDA(cudaMemcpy(d.base, base.data.data(), base.data.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(d.adj, g.adj.data(), g.adj.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));

    FILE *out = std::fopen(csv.c_str(), "w");
    if (!out) { std::perror(csv.c_str()); return 1; }
    std::fprintf(out, "L,block_size,batch,queries,recall_at_10,qps,kernel_qps,avg_batch_latency_ms,mismatched_queries%s\n",
                 profiling ? ",sms,regs_per_thread,blocks_per_sm,theoretical_occupancy_pct,grid_blocks,sms_busy,"
                             "waves,useful_thread_pct" : "");
    std::printf("%s-per-query, base %zu x %zu, %zu %s queries, experiment %s\n",
                name.c_str(), base.n, base.d, q.n, split.c_str(), exp.c_str());

    Searcher serial(g, base);
    std::vector<int32_t> ref(q.n * k), ids(q.n * k);
    size_t total_mismatches = 0;
    for (int L : Ls) {
        double serial_recall = 0;
        for (size_t i = 0; i < q.n; i++) {
            serial.search(q.row(i), L, k, &ref[i * k]);
            serial_recall += recall_at_k(&ref[i * k], gt.row(i), k);
        }
        std::printf("\nL = %d: serial recall@10 %.4f\n", L, serial_recall / q.n);
        std::printf("%6s %6s %8s %10s %10s %10s %11s %9s\n", "block", "batch", "queries", "recall@10",
                    "QPS", "kernel_QPS", "latency_ms", "mismatch");

        for (int block : blocks) {
            for (size_t batch : batches) {
                if (batch > q.n) continue;  // fewer queries than this batch size (q.n is also in the list)
                // Small batches run one after another, so timing all queries would take minutes
                // (one thread-per-query batch of 1 takes tens of ms). Time a prefix instead.
                size_t n = profiling ? batch : std::min(q.n, std::max<size_t>(256, batch * 4));
                if (!profiling) {
                    // Warm up before timing every setting: the first launch pays one-time CUDA setup
                    // costs, and while the CPU computes the serial reference the idle GPU lowers its
                    // clock. Short runs (30-60 ms) then measured 13-22% slow, so keep the GPU busy
                    // with this same setting for at least 0.5 s first.
                    double warm_start = now_sec();
                    do run_gpu(launch, d, g, q, gt, ref, n, batch, L, block, ids, start, stop);
                    while (now_sec() - warm_start < 0.5);
                }
                GpuResult best;
                for (int rep = 0; rep < repeats; rep++) {
                    GpuResult r = run_gpu(launch, d, g, q, gt, ref, n, batch, L, block, ids, start, stop);
                    if (rep == 0 || r.total_ms < best.total_ms) best = r;
                }
                size_t num_batches = (n + batch - 1) / batch;
                double qps = n * 1000.0 / best.total_ms;
                double kernel_qps = n * 1000.0 / best.kernel_ms;
                double latency_ms = best.total_ms / num_batches;  // average time per batch
                total_mismatches += best.mismatches;
                std::printf("%6d %6zu %8zu %10.4f %10.0f %10.0f %11.3f %9zu\n", block, batch, n, best.recall,
                            qps, kernel_qps, latency_ms, best.mismatches);
                std::fprintf(out, "%d,%d,%zu,%zu,%.5f,%.1f,%.1f,%.4f,%zu", L, block, batch, n, best.recall,
                             qps, kernel_qps, latency_ms, best.mismatches);
                if (profiling) {
                    Occupancy o = occupancy(kernel, block, threads_per_query, batch);
                    std::printf("  occupancy: %d SMs, %d regs/thread, %d blocks/SM (%.0f%% theoretical); "
                                "%zu blocks on %zu SMs, %.3f waves, %.0f%% of launched threads useful\n",
                                o.sms, o.regs_per_thread, o.blocks_per_sm, o.theoretical_pct, o.grid_blocks,
                                o.sms_busy, o.waves, o.useful_thread_pct);
                    std::fprintf(out, ",%d,%d,%d,%.1f,%zu,%zu,%.4f,%.1f", o.sms, o.regs_per_thread, o.blocks_per_sm,
                                 o.theoretical_pct, o.grid_blocks, o.sms_busy, o.waves, o.useful_thread_pct);
                }
                std::fprintf(out, "\n");
            }
        }
    }
    std::fclose(out);
    std::printf("wrote %s\n", csv.c_str());
    if (total_mismatches > 0)
        std::printf("warning: %zu query results differ from serial (expected 0 on SIFT1M)\n", total_mismatches);

    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
    CUDA(cudaFree(d.ids));
    CUDA(cudaFree(d.candidates));
    CUDA(cudaFree(d.visited));
    CUDA(cudaFree(d.queries));
    CUDA(cudaFree(d.adj));
    CUDA(cudaFree(d.base));
    return 0;
}
