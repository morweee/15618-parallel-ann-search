// CUDA thread-per-query version: each GPU thread runs the serial search for one query.
// The graph, visited bitmaps, and candidate lists live in global memory.
// Shared setup, timing, and the check against serial are in gpu_driver.h.
#include "gpu_driver.h"

__global__ void search_threads(const float *base, const int32_t *adj, int width,
                               int32_t entry, const float *queries, size_t dim,
                               int count, int L, size_t bitmap_words,
                               uint32_t *bitmaps, Candidate *candidates, int32_t *ids) {
    size_t qi = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (qi >= (size_t)count) return;

    const float *q = queries + qi * dim;
    uint32_t *visited = bitmaps + qi * bitmap_words;
    Candidate *list = candidates + qi * (L + 1);
    mark_visited(visited, entry);
    list[0] = {l2sq(q, base + (size_t)entry * dim, dim), entry, false};

    int size = 1, pos = 0;
    while (pos < size) {
        if (list[pos].expanded) {
            pos++;
            continue;
        }
        list[pos].expanded = true;
        const int32_t *neighbors = adj + (size_t)list[pos].id * width;
        int lowest_insert = size;
        for (int j = 0; j < width && neighbors[j] >= 0; j++) {
            int32_t v = neighbors[j];
            if (mark_visited(visited, v)) continue;
            float dist = l2sq(q, base + (size_t)v * dim, dim);
            int i = insert_candidate(list, size, L, v, dist);
            if (i < lowest_insert) lowest_insert = i;
        }
        // New candidates may land ahead of the current position
        if (pos + 1 < lowest_insert) {
            pos = pos + 1;
        } else {
            pos = lowest_insert;
        }
    }
    for (int i = 0; i < k; i++) {
        if (i < size) {
            ids[qi * k + i] = list[i].id;
        } else {
            ids[qi * k + i] = -1;
        }
    }
}

static void launch(const GpuBuffers &d, const Graph &g, size_t dim, int count, int L, int block) {
    int blocks = (count - 1) / block + 1;  // one thread per query
    search_threads<<<blocks, block>>>(d.base, d.adj, g.width, g.entry, d.queries, dim, count, L,
                                      d.bitmap_words, d.visited, d.candidates, d.ids);
}

int main(int argc, char **argv) {
    return gpu_main(argc, argv, "thread", launch, (const void *)search_threads, 1);
}
