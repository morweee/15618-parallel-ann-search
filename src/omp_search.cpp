// OpenMP version: queries are searched in parallel, one Searcher per thread.
// The search itself is the serial one in search.h; only the loop over queries is parallel.
//
// Usage: omp_search DATA_DIR GRAPH_FILE [val|test] [out.csv]
// For each L and thread count, prints and writes recall@10, QPS, speedup over 1 thread,
// and how many queries differ from the serial results (should be 0).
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
static RunResult run_omp(const Graph &g, const FloatVecs &base, const FloatVecs &q,
                         const IntVecs &gt, int L, int k, int threads,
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
#pragma omp parallel for num_threads(threads) schedule(dynamic) reduction(+ : recall_sum)
    for (long i = 0; i < (long)q.n; i++) {
        Searcher &s = searchers[thread_id()];
        s.search(q.row(i), L, k, &ids[i * k]);
        recall_sum += recall_at_k(&ids[i * k], gt.row(i), k);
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
        std::fprintf(stderr, "usage: %s DATA_DIR GRAPH_FILE [val|test] [out.csv]\n", argv[0]);
        return 1;
    }
    std::string dir = argv[1];
    std::string split = argc > 3 ? argv[3] : "val";
    std::string csv = argc > 4 ? argv[4] : "results/omp_" + split + ".csv";

    auto base = read_fvecs(dir + "/base.fvecs");
    auto q = read_fvecs(dir + "/query_" + split + ".fvecs");
    auto gt = read_ivecs(dir + "/gt_" + split + ".ivecs");
    Graph g = read_graph(argv[2]);
    if ((size_t)g.n != base.n || q.n != gt.n) {
        std::fprintf(stderr, "size mismatch: graph %d, base %zu, queries %zu, gt %zu\n",
                     g.n, base.n, q.n, gt.n);
        return 1;
    }
#ifndef _OPENMP
    std::printf("warning: built without OpenMP, every run uses 1 thread\n");
#endif
    std::printf("base %zu x %zu, %zu %s queries, graph width %d, entry %d\n",
                base.n, base.d, q.n, split.c_str(), g.width, g.entry);

    const int k = 10;
    const int Ls[] = {60, 100};               // main and high-recall settings from the graph check
    const int thread_counts[] = {1, 2, 4, 8}; // GHC i7-9700: 8 cores, no hyperthreading
    const int repeats = 3;                    // keep the fastest run (GHC machines are shared)

    FILE *out = std::fopen(csv.c_str(), "w");
    if (!out) { std::perror(csv.c_str()); return 1; }
    std::fprintf(out, "L,threads,recall_at_10,avg_dist_computations,qps,speedup_vs_1thread,mismatched_queries\n");

    std::vector<int32_t> ref(q.n * k), ids(q.n * k);
    for (int L : Ls) {
        RunResult serial = run_serial(g, base, q, gt, L, k, ref);
        std::printf("\nL = %d: serial recall@10 %.4f, %.0f QPS\n", L, serial.recall, q.n / serial.seconds);
        std::printf("%8s %10s %12s %10s %8s %10s\n", "threads", "recall@10", "dists/query", "QPS", "speedup", "mismatch");

        double t1 = 0;  // time with 1 thread
        for (int threads : thread_counts) {
            RunResult best;
            for (int rep = 0; rep < repeats; rep++) {
                RunResult r = run_omp(g, base, q, gt, L, k, threads, ids);
                if (rep == 0 || r.seconds < best.seconds) best = r;
            }
            if (threads == 1) t1 = best.seconds;
            long bad = count_mismatches(ref, ids, k);
            double dpq = (double)best.dist_count / q.n, qps = q.n / best.seconds, speedup = t1 / best.seconds;
            std::printf("%8d %10.4f %12.0f %10.0f %8.2f %10ld\n", threads, best.recall, dpq, qps, speedup, bad);
            std::fprintf(out, "%d,%d,%.5f,%.1f,%.1f,%.3f,%ld\n", L, threads, best.recall, dpq, qps, speedup, bad);
        }
    }
    std::fclose(out);
    std::printf("wrote %s\n", csv.c_str());
    return 0;
}
