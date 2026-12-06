// CUDA warp-per-query version: each warp of 32 threads searches one query.
// The 32 lanes split each distance computation; lane 0 checks visited and updates the candidate list.
// Shared setup, timing, and the check against serial are in gpu_driver.h.
//
// Building with -DLANE_TIMING (make lane-timing) makes lane 0 time its serial work with clock64:
// picking the next candidate, the visited checks, and inserting into the list. Lanes 1-31 wait at
// the next shuffle during that time, so it is how long they sit idle (experiment D).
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
#else
#define STAMP() 0LL
#endif

__device__ float warp_l2sq(const float *q, const float *v, size_t dim, int lane) {
    float sum = 0;
    for (size_t i = lane; i < dim; i += warp_width) {
        float diff = q[i] - v[i];
        sum += diff * diff;
    }
    for (int offset = warp_width / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(warp_mask, sum, offset);
    }
    return sum;
}

__global__ void search_warps(const float *base, const int32_t *adj, int width,
                             int32_t entry, const float *queries, size_t dim,
                             int count, int L, size_t bitmap_words,
                             uint32_t *bitmaps, Candidate *candidates, int32_t *ids) {
    size_t qi = (size_t)blockIdx.x * (blockDim.x / warp_width) + threadIdx.x / warp_width;
    int lane = threadIdx.x % warp_width;
    if (qi >= (size_t)count) return;

    // Only used with LANE_TIMING; otherwise STAMP() is 0 and the compiler drops them.
    [[maybe_unused]] long long t_start = STAMP();
    long long t_select = 0, t_visit = 0, t_insert = 0;
    int dists = 1, expansions = 0;

    const float *q = queries + qi * dim;
    uint32_t *visited = bitmaps + qi * bitmap_words;
    Candidate *list = candidates + qi * (L + 1);
    float dist = warp_l2sq(q, base + (size_t)entry * dim, dim, lane);
    int size = 1, pos = 0;

    // Lane 0 owns the search state and broadcasts work to the warp.
    if (lane == 0) {
        mark_visited(visited, entry);
        list[0] = {dist, entry, false};
    }
    while (true) {
        int32_t current = -1;
        if (lane == 0) {
            long long t = STAMP();
            while (pos < size && list[pos].expanded) pos++;
            if (pos < size) {
                list[pos].expanded = true;
                current = list[pos].id;
            }
            t_select += STAMP() - t;
        }
        current = __shfl_sync(warp_mask, current, 0);
        if (current < 0) break;
        expansions++;

        const int32_t *neighbors = adj + (size_t)current * width;
        int next = pos + 1;
        constexpr int32_t seen = -2;
        for (int j = 0; j < width; j++) {
            int32_t v = -1;
            if (lane == 0) {
                long long t = STAMP();
                v = neighbors[j];
                if (v >= 0 && mark_visited(visited, v)) v = seen;
                t_visit += STAMP() - t;
            }
            v = __shfl_sync(warp_mask, v, 0);
            if (v == seen) continue;
            if (v < 0) break;

            dist = warp_l2sq(q, base + (size_t)v * dim, dim, lane);
            dists++;
            if (lane == 0) {
                long long t = STAMP();
                int i = insert_candidate(list, size, L, v, dist);
                if (i < next) next = i;
                t_insert += STAMP() - t;
            }
        }
        if (lane == 0) pos = next;
    }
    if (lane == 0) {
        for (int i = 0; i < k; i++) ids[qi * k + i] = i < size ? list[i].id : -1;
#ifdef LANE_TIMING
        lane_timing[qi] = {STAMP() - t_start, t_select, t_visit, t_insert, dists, expansions};
#endif
    }
}

#ifdef LANE_TIMING
// Print one summary line per launch, and append it to $LANE_TIMING_CSV if that is set.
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
        if (!f) { std::perror(path); return; }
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
#endif

static void launch(const GpuBuffers &d, const Graph &g, size_t dim, int count, int L, int block) {
    int warps = block / warp_width;  // one warp per query
    int blocks = (count - 1) / warps + 1;
#ifdef LANE_TIMING
    static LaneTiming *timing = nullptr;
    static int capacity = 0;
    if (count > capacity) {
        if (timing) CUDA(cudaFree(timing));
        timing = device_array<LaneTiming>(count);
        capacity = count;
        CUDA(cudaMemcpyToSymbol(lane_timing, &timing, sizeof(timing)));
    }
#endif
    search_warps<<<blocks, block>>>(d.base, d.adj, g.width, g.entry, d.queries, dim, count, L,
                                    d.bitmap_words, d.visited, d.candidates, d.ids);
#ifdef LANE_TIMING
    CUDA(cudaGetLastError());
    report_lane_timing(timing, count, L, block);
#endif
}

int main(int argc, char **argv) { return gpu_main(argc, argv, "warp", launch, (const void *)search_warps, warp_width); }
