#include <cuda_runtime.h>

#include <cerrno>
#include <climits>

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
        if (list[pos].expanded) { pos++; continue; }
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
        // A new candidate can go ahead of the current position.
        pos = pos + 1 < lowest_insert ? pos + 1 : lowest_insert;
    }
    for (int i = 0; i < k; i++) ids[qi * k + i] = i < size ? list[i].id : -1;
}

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
            while (pos < size && list[pos].expanded) pos++;
            if (pos < size) {
                list[pos].expanded = true;
                current = list[pos].id;
            }
        }
        current = __shfl_sync(warp_mask, current, 0);
        if (current < 0) break;

        const int32_t *neighbors = adj + (size_t)current * width;
        int next = pos + 1;
        constexpr int32_t seen = -2;
        for (int j = 0; j < width; j++) {
            int32_t v = -1;
            if (lane == 0) {
                v = neighbors[j];
                if (v >= 0 && mark_visited(visited, v)) v = seen;
            }
            v = __shfl_sync(warp_mask, v, 0);
            if (v == seen) continue;
            if (v < 0) break;

            dist = warp_l2sq(q, base + (size_t)v * dim, dim, lane);
            if (lane == 0) {
                int i = insert_candidate(list, size, L, v, dist);
                if (i < next) next = i;
            }
        }
        if (lane == 0) pos = next;
    }
    if (lane == 0) {
        for (int i = 0; i < k; i++) ids[qi * k + i] = i < size ? list[i].id : -1;
    }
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

int main(int argc, char **argv) {
    if (argc < 3 || argc > 7) {
        std::fprintf(stderr, "usage: %s DATA_DIR GRAPH_FILE [val|test] [out.csv] [batch_size] [thread|warp]\n", argv[0]);
        return 1;
    }
    std::string dir = argv[1];
    std::string split = argc > 3 ? argv[3] : "val";
    std::string mode = argc > 6 ? argv[6] : "thread";
    if (mode != "thread" && mode != "warp") {
        std::fprintf(stderr, "mode must be thread or warp\n");
        return 1;
    }
    std::string csv = argc > 4 ? argv[4] : "results/cuda_" + mode + "_" + split + ".csv";
    if (split != "val" && split != "test") {
        std::fprintf(stderr, "split must be val or test\n");
        return 1;
    }
    long batch_size = 256;
    if (argc > 5) {
        char *end = nullptr;
        errno = 0;
        batch_size = std::strtol(argv[5], &end, 10);
        if (errno || *end || batch_size < 1 || batch_size > INT_MAX) {
            std::fprintf(stderr, "batch_size must be a positive integer\n");
            return 1;
        }
    }

    auto base = read_fvecs(dir + "/base.fvecs");
    auto queries = read_fvecs(dir + "/query_" + split + ".fvecs");
    auto gt = read_ivecs(dir + "/gt_" + split + ".ivecs");
    Graph g = read_graph(argv[2]);
    if (g.n <= 0 || g.width <= 0 || g.entry < 0 || g.entry >= g.n ||
        (size_t)g.n != base.n || base.d == 0 || queries.d != base.d ||
        queries.n == 0 || queries.n != gt.n || gt.d < k) {
        std::fprintf(stderr, "invalid graph or inconsistent dataset sizes\n");
        return 1;
    }
    for (int32_t v : g.adj) {
        if (v < -1 || v >= g.n) {
            std::fprintf(stderr, "invalid graph neighbor: %d\n", v);
            return 1;
        }
    }

    constexpr int max_L = 100;
    size_t capacity = std::min((size_t)batch_size, queries.n);
    size_t bitmap_words = ((size_t)g.n + 31) / 32;
    float *d_base = device_array<float>(base.data.size());
    int32_t *d_adj = device_array<int32_t>(g.adj.size());
    float *d_queries = device_array<float>(capacity * base.d);
    uint32_t *d_visited = device_array<uint32_t>(capacity * bitmap_words);
    Candidate *d_candidates = device_array<Candidate>(capacity * (max_L + 1));
    int32_t *d_ids = device_array<int32_t>(capacity * k);
    CUDA(cudaMemcpy(d_base, base.data.data(), base.data.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(d_adj, g.adj.data(), g.adj.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    auto launch_search = [&](int count, int threads, int L) {
        if (mode == "warp") {
            int warps = threads / warp_width;
            int blocks = (count - 1) / warps + 1;
            search_warps<<<blocks, threads>>>(d_base, d_adj, g.width, g.entry, d_queries,
                                             base.d, count, L, bitmap_words, d_visited,
                                             d_candidates, d_ids);
        } else {
            int blocks = (count - 1) / threads + 1;
            search_threads<<<blocks, threads>>>(d_base, d_adj, g.width, g.entry, d_queries,
                                               base.d, count, L, bitmap_words, d_visited,
                                               d_candidates, d_ids);
        }
        CUDA(cudaGetLastError());
    };

    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));

    // Warm up before recording timings.
    CUDA(cudaMemcpy(d_queries, queries.row(0), base.d * sizeof(float), cudaMemcpyHostToDevice));
    CUDA(cudaMemset(d_visited, 0, bitmap_words * sizeof(uint32_t)));
    launch_search(1, 128, 60);
    CUDA(cudaDeviceSynchronize());

    FILE *out = std::fopen(csv.c_str(), "w");
    if (!out) { std::perror(csv.c_str()); return 1; }
    std::fprintf(out, "L,block_size,batch_size,queries,recall_at_10,serial_recall_at_10,mismatched_queries,"
                      "kernel_ms,total_ms,kernel_qps,total_qps\n");
    std::printf("%s-per-query, base %zu x %zu, %zu %s queries, batch size %zu\n",
                mode.c_str(), base.n, base.d, queries.n, split.c_str(), capacity);

    Searcher serial(g, base);
    std::vector<int32_t> ref(queries.n * k), ids(queries.n * k);
    bool failed = false;
    for (int L : {60, max_L}) {
        double serial_recall = 0;
        for (size_t i = 0; i < queries.n; i++) {
            serial.search(queries.row(i), L, k, &ref[i * k]);
            serial_recall += recall_at_k(&ref[i * k], gt.row(i), k);
        }
        serial_recall /= queries.n;

        for (int threads : {64, 128, 256}) {
            double kernel_ms = 0;
            auto t0 = now_sec();
            for (size_t offset = 0; offset < queries.n; offset += capacity) {
                int count = (int)std::min(capacity, queries.n - offset);
                CUDA(cudaMemcpy(d_queries, queries.row(offset), count * base.d * sizeof(float), cudaMemcpyHostToDevice));
                CUDA(cudaMemset(d_visited, 0, count * bitmap_words * sizeof(uint32_t)));
                CUDA(cudaEventRecord(start));
                launch_search(count, threads, L);
                CUDA(cudaEventRecord(stop));
                CUDA(cudaMemcpy(&ids[offset * k], d_ids, (size_t)count * k * sizeof(int32_t), cudaMemcpyDeviceToHost));
                float elapsed = 0;
                CUDA(cudaEventElapsedTime(&elapsed, start, stop));
                kernel_ms += elapsed;
            }
            double total_ms = (now_sec() - t0) * 1000;

            size_t mismatches = 0;
            double recall = 0;
            for (size_t i = 0; i < queries.n; i++) {
                const int32_t *result = &ids[i * k];
                const int32_t *expected = &ref[i * k];
                recall += recall_at_k(result, gt.row(i), k);
                if (!std::equal(expected, expected + k, result)) {
                    if (mismatches == 0) {
                        std::fprintf(stderr, "L=%d block=%d: first mismatch at query %zu\n", L, threads, i);
                    }
                    mismatches++;
                }
            }
            failed |= mismatches != 0;
            recall /= queries.n;
            double kernel_qps = kernel_ms > 0 ? queries.n * 1000.0 / kernel_ms : 0;
            double total_qps = total_ms > 0 ? queries.n * 1000.0 / total_ms : 0;
            std::printf("L=%d block=%d recall=%.5f (serial %.5f) mismatches=%zu kernel=%.3f ms total=%.3f ms\n",
                        L, threads, recall, serial_recall, mismatches, kernel_ms, total_ms);
            std::fprintf(out, "%d,%d,%zu,%zu,%.5f,%.5f,%zu,%.3f,%.3f,%.1f,%.1f\n",
                         L, threads, capacity, queries.n, recall, serial_recall, mismatches,
                         kernel_ms, total_ms, kernel_qps, total_qps);
        }
    }

    if (std::fclose(out) != 0) { std::perror(csv.c_str()); failed = true; }
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
    CUDA(cudaFree(d_ids));
    CUDA(cudaFree(d_candidates));
    CUDA(cudaFree(d_visited));
    CUDA(cudaFree(d_queries));
    CUDA(cudaFree(d_adj));
    CUDA(cudaFree(d_base));
    return failed ? 1 : 0;
}
