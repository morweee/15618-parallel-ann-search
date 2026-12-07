// OpenMP version: queries are searched in parallel, one Searcher per thread.
// The search itself is the serial one in search.h; only the loop over queries is parallel.
//
// Usage: omp_search DATA_DIR GRAPH_FILE [val|test] [scaling|sweep|batch] [out.csv] [L list]
//   scaling: L = 60, 100 on 1/2/4/8 threads, all queries at once (thread scaling)
//   sweep:   L = 10..200 on 1 and 8 threads, all queries at once (experiment A, recall vs. QPS)
//   batch:   L = 60, 100 on 8 threads, batches of 1/32/256/800/1024/all queries (experiment B)
// The L values above are the SIFT1M defaults; an L list such as 60,100 replaces them.
// Every row is also checked against the serial results (mismatched queries should be 0).
#include <algorithm>

#include "search.h"

#ifdef _OPENMP
#include <omp.h>
#endif

struct RunResult {
    double seconds = 0;  // time for the search loop only (no setup)
    double recall = 0;   // average recall@10
    long dist_count = 0; // distance computations, summed over all queries
};

static int thread_id() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

// Serial reference: search every query with one Searcher and keep all result ids.
// ids has q.n * k entries; query i's results go in ids[i * k .. i * k + k).
static RunResult run_serial(const Graph &g, const FloatVecs &base, const FloatVecs &q,
                            const IntVecs &gt, int L, int k, std::vector<int32_t> &ids) {
    RunResult r;
    Searcher s(g, base);
    double recall_sum = 0, t0 = now_sec();
    for (size_t i = 0; i < q.n; i++) {
        s.search(q.row(i), L, k, &ids[i * k]);
        recall_sum += recall_at_k(&ids[i * k], gt.row(i), k);
    }
    r.seconds = now_sec() - t0;
    r.recall = recall_sum / q.n;
    r.dist_count = s.dist_count;
    return r;
}

// Parallel version: same searches, spread over `threads` threads.
// Queries are handed over `batch` at a time, and a batch must finish before the next
// one starts (like a server answering one batch of requests at a time).
// With batch = q.n, all queries are searched in one parallel loop.
static RunResult run_omp(const Graph &g, const FloatVecs &base, const FloatVecs &q,
                         const IntVecs &gt, int L, int k, int threads, size_t batch,
                         std::vector<int32_t> &ids) {
    RunResult r;
    // One Searcher per thread, created before timing: each has its own visited array
    // (g.n entries, 4 MB) and candidate list, so threads never share search state.
    std::vector<Searcher> searchers;
    searchers.reserve(threads);
    for (int t = 0; t < threads; t++) searchers.emplace_back(g, base);

    // Queries take different numbers of steps, so dynamic scheduling balances the load.
    // Each query writes only its own slice of ids, so no locking is needed.
    double recall_sum = 0, t0 = now_sec();
    for (size_t start = 0; start < q.n; start += batch) {
        long end = (long)std::min(q.n, start + batch);
#pragma omp parallel for num_threads(threads) schedule(dynamic) reduction(+ : recall_sum)
        for (long i = (long)start; i < end; i++) {
            Searcher &s = searchers[thread_id()];
            s.search(q.row(i), L, k, &ids[i * k]);
            recall_sum += recall_at_k(&ids[i * k], gt.row(i), k);
        }
    }
    r.seconds = now_sec() - t0;
    r.recall = recall_sum / q.n;
    for (const Searcher &s : searchers) r.dist_count += s.dist_count;
    return r;
}

// Number of queries whose k result ids differ from the reference.
// Each query runs the same serial search, so this should be 0.
static long count_mismatches(const std::vector<int32_t> &a, const std::vector<int32_t> &b, int k) {
    long bad = 0;
    for (size_t i = 0; i < a.size(); i += k)
        for (int j = 0; j < k; j++)
            if (a[i + j] != b[i + j]) { bad++; break; }
    return bad;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s DATA_DIR GRAPH_FILE [val|test] [scaling|sweep|batch] [out.csv] [L list]\n", argv[0]);
        return 1;
    }
    std::string dir = argv[1];
    std::string split = argc > 3 ? argv[3] : "val";
    std::string mode = argc > 4 ? argv[4] : "scaling";
    std::string csv = argc > 5 ? argv[5] : "results/omp_" + mode + "_" + split + ".csv";
    std::vector<int> L_arg = argc > 6 ? parse_ints(argv[6]) : std::vector<int>();

    auto base = read_fvecs(dir + "/base.fvecs");
    auto q = read_fvecs(dir + "/query_" + split + ".fvecs");
    auto gt = read_ivecs(dir + "/gt_" + split + ".ivecs");
    Graph g = read_graph(argv[2]);
    if ((size_t)g.n != base.n || q.n != gt.n) {
        std::fprintf(stderr, "size mismatch: graph %d, base %zu, queries %zu, gt %zu\n",
                     g.n, base.n, q.n, gt.n);
        return 1;
    }

    // What to run in each mode. "All queries" is written as batch = q.n.
    std::vector<int> Ls, thread_counts;
    std::vector<size_t> batches;
    if (mode == "scaling") {
        Ls = {60, 100};                 // main and high-recall settings from the graph check
        thread_counts = {1, 2, 4, 8};   // GHC i7-9700: 8 cores, no hyperthreading
        batches = {q.n};
    } else if (mode == "sweep") {
        Ls = {10, 20, 40, 60, 80, 100, 120, 150, 200};
        thread_counts = {1, 8};
        batches = {q.n};
    } else if (mode == "batch") {
        Ls = {60, 100};
        thread_counts = {8};
        batches = batch_sizes(q.n);
    } else {
        std::fprintf(stderr, "unknown mode %s (use scaling, sweep, or batch)\n", mode.c_str());
        return 1;
    }
    if (!L_arg.empty()) Ls = L_arg;

#ifndef _OPENMP
    std::printf("warning: built without OpenMP, every run uses 1 thread\n");
#endif
    std::printf("base %zu x %zu, %zu %s queries, graph width %d, entry %d, mode %s\n",
                base.n, base.d, q.n, split.c_str(), g.width, g.entry, mode.c_str());

    const int k = 10;
    const int repeats = 3;  // keep the fastest run (GHC machines are shared)

    FILE *out = std::fopen(csv.c_str(), "w");
    if (!out) { std::perror(csv.c_str()); return 1; }
    std::fprintf(out, "L,threads,batch,recall_at_10,avg_dist_computations,qps,"
                      "avg_batch_latency_ms,speedup_vs_serial,mismatched_queries\n");

    std::vector<int32_t> ref(q.n * k), ids(q.n * k);
    for (int L : Ls) {
        RunResult serial;
        for (int rep = 0; rep < repeats; rep++) {
            RunResult r = run_serial(g, base, q, gt, L, k, ref);
            if (rep == 0 || r.seconds < serial.seconds) serial = r;
        }
        std::printf("\nL = %d: serial recall@10 %.4f, %.0f QPS\n", L, serial.recall, q.n / serial.seconds);
        std::printf("%8s %6s %10s %12s %10s %11s %8s %9s\n", "threads", "batch", "recall@10",
                    "dists/query", "QPS", "latency_ms", "speedup", "mismatch");

        for (int threads : thread_counts) {
            for (size_t batch : batches) {
                if (batch > q.n) continue;  // fewer queries than this batch size (q.n is also in the list)
                RunResult best;
                for (int rep = 0; rep < repeats; rep++) {
                    RunResult r = run_omp(g, base, q, gt, L, k, threads, batch, ids);
                    if (rep == 0 || r.seconds < best.seconds) best = r;
                }
                long bad = count_mismatches(ref, ids, k);
                size_t num_batches = (q.n + batch - 1) / batch;
                double dpq = (double)best.dist_count / q.n;
                double qps = q.n / best.seconds;
                double latency_ms = best.seconds / num_batches * 1000;  // average time per batch
                double speedup = serial.seconds / best.seconds;
                std::printf("%8d %6zu %10.4f %12.0f %10.0f %11.3f %8.2f %9ld\n", threads, batch,
                            best.recall, dpq, qps, latency_ms, speedup, bad);
                std::fprintf(out, "%d,%d,%zu,%.5f,%.1f,%.1f,%.4f,%.3f,%ld\n", L, threads, batch,
                             best.recall, dpq, qps, latency_ms, speedup, bad);
            }
        }
    }
    std::fclose(out);
    std::printf("wrote %s\n", csv.c_str());
    return 0;
}
