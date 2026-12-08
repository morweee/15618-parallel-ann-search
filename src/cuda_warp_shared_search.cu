// CUDA warp-per-query version with the candidate list in shared memory.
// Same search as cuda_warp_search.cu, step for step; the only change is where each query's sorted
// candidate list lives. Profiling the original showed lane 0 spends about 66% of the time inserting
// into that list in global memory, so here each warp keeps its list in fast on-chip shared memory.
// The visited bitmaps (125 KB per query) are too big for shared memory and stay in global memory.
// Shared setup, timing, and the check against serial are in gpu_driver.h.
//
// Building with -DLANE_TIMING (make lane-timing) makes lane 0 time its serial work; see lane_timing.h.
#include "lane_timing.h"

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

__global__ void search_warps_shared(const float *base, const int32_t *adj, int width,
                                    int32_t entry, const float *queries, size_t dim,
                                    int count, int L, size_t bitmap_words,
                                    uint32_t *bitmaps, int32_t *ids) {
    // One list of L + 1 candidates per warp in the block; the launch sets the size (see launch below).
    extern __shared__ Candidate lists[];

    size_t qi = (size_t)blockIdx.x * (blockDim.x / warp_width) + threadIdx.x / warp_width;
    int lane = threadIdx.x % warp_width;
    if (qi >= (size_t)count) return;

    // Only used with LANE_TIMING; otherwise STAMP() is 0 and the compiler drops them.
    [[maybe_unused]] long long t_start = STAMP();
    long long t_select = 0, t_visit = 0, t_insert = 0;
    int dists = 1, expansions = 0;

    const float *q = queries + qi * dim;
    uint32_t *visited = bitmaps + qi * bitmap_words;
    Candidate *list = lists + (threadIdx.x / warp_width) * (L + 1);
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

static void launch(const GpuBuffers &d, const Graph &g, size_t dim, int count, int L, int block) {
    int warps = block / warp_width;  // one warp per query
    int blocks = (count - 1) / warps + 1;
    // Shared memory per block: one list per warp, sized for this L (1.5 KB at L = 60, block 64).
    // Above 48 KB (large L on GIST1M with 8 warps per block) CUDA needs explicit permission,
    // up to the GPU's per-block limit (64 KB on the RTX 2080).
    size_t shared_bytes = (size_t)warps * (L + 1) * sizeof(Candidate);
    if (shared_bytes > 48 * 1024) {
        int max_bytes = 0;
        CUDA(cudaDeviceGetAttribute(&max_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
        if (shared_bytes > (size_t)max_bytes) {
            std::fprintf(stderr, "L = %d with block %d needs %zu bytes of shared memory, over the %d limit\n",
                         L, block, shared_bytes, max_bytes);
            std::exit(1);
        }
        CUDA(cudaFuncSetAttribute(search_warps_shared, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  (int)shared_bytes));
    }
#ifdef LANE_TIMING
    LaneTiming *timing = lane_timing_buffer(count);
#endif
    search_warps_shared<<<blocks, block, shared_bytes>>>(d.base, d.adj, g.width, g.entry, d.queries, dim,
                                                         count, L, d.bitmap_words, d.visited, d.ids);
#ifdef LANE_TIMING
    CUDA(cudaGetLastError());
    report_lane_timing(timing, count, L, block);
#endif
}

int main(int argc, char **argv) {
    return gpu_main(argc, argv, "warp_shared", launch, (const void *)search_warps_shared, warp_width);
}
