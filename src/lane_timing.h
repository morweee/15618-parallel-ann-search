// Lane timing for the two warp-per-query versions (experiment D), used when built with -DLANE_TIMING
// (make lane-timing). Lane 0 times its serial work with clock64: picking the next candidate, the
// visited checks, and inserting into the list. Lanes 1-31 wait at the next shuffle during that time,
// so it is how long they sit idle. Without LANE_TIMING, STAMP() is 0 and the compiler drops the timing.
#pragma once
#include "gpu_driver.h"

#ifdef LANE_TIMING
#include <algorithm>
#include <cstdlib>
#include <vector>
#define STAMP() clock64()

struct LaneTiming {
    long long total, select, visit, insert;  // cycles measured by lane 0
    int dists, expansions;                   // distance computations, expanded candidates
};
__device__ LaneTiming *lane_timing;

// Device buffer for `count` queries' timings, grown when a launch needs more
static LaneTiming *lane_timing_buffer(int count) {
    static LaneTiming *timing = nullptr;
    static int capacity = 0;
    if (count > capacity) {
        if (timing) CUDA(cudaFree(timing));
        timing = device_array<LaneTiming>(count);
        capacity = count;
        CUDA(cudaMemcpyToSymbol(lane_timing, &timing, sizeof(timing)));
    }
    return timing;
}

// One summary line per launch, also appended to $LANE_TIMING_CSV if set
static void report_lane_timing(const LaneTiming *dev, int count, int L, int block) {
    std::vector<LaneTiming> t(count);
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaMemcpy(t.data(), dev, count * sizeof(LaneTiming), cudaMemcpyDeviceToHost));
    double total = 0, select = 0, visit = 0, insert = 0, dists = 0, expansions = 0;
    std::vector<long long> totals(count);
    for (int i = 0; i < count; i++) {
        total += t[i].total, select += t[i].select, visit += t[i].visit, insert += t[i].insert;
        dists += t[i].dists, expansions += t[i].expansions;
        totals[i] = t[i].total;
    }
    std::sort(totals.begin(), totals.end());
    double idle = select + visit + insert;
    std::printf("lane timing: L %d batch %d: lanes 1-31 idle %.1f%% of cycles (select %.1f%%, visited %.1f%%, "
                "insert %.1f%%); %.0f dists, %.0f cycles per query (median %lld, max %lld)\n",
                L, count, 100 * idle / total, 100 * select / total, 100 * visit / total, 100 * insert / total,
                dists / count, total / count, totals[count / 2], totals[count - 1]);
    if (const char *path = std::getenv("LANE_TIMING_CSV")) {
        FILE *f = std::fopen(path, "a");
        if (!f) {
            std::perror(path);
            return;
        }
        std::fseek(f, 0, SEEK_END);  // some C libraries report 0 for a new append stream
        if (std::ftell(f) == 0) {
            std::fprintf(f, "L,block_size,batch,idle_pct,select_pct,visited_pct,insert_pct,dists_per_query,"
                            "expansions_per_query,cycles_per_query,cycles_median,cycles_max,cycles_per_dist,"
                            "idle_cycles_per_dist\n");
        }
        std::fprintf(f, "%d,%d,%d,%.2f,%.2f,%.2f,%.2f,%.1f,%.1f,%.0f,%lld,%lld,%.1f,%.1f\n", L, block, count,
                     100 * idle / total, 100 * select / total, 100 * visit / total, 100 * insert / total,
                     dists / count, expansions / count, total / count, totals[count / 2], totals[count - 1],
                     total / dists, idle / dists);
        std::fclose(f);
    }
}
#else
#define STAMP() 0LL
#endif
