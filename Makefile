# Builds on GHC (g++ with OpenMP). On macOS without libomp: make OMP=
CXX      ?= g++
OMP      ?= -fopenmp
# -fopenmp-simd: use the `omp simd` hint in l2sq (common.h) even in programs built without OpenMP.
CXXFLAGS ?= -O3 -march=native -fopenmp-simd -std=c++17 -Wall
# CUDA: on GHC use CUDA 11.7, which only accepts gcc <= 11, so build host code with g++-11.
NVCC     ?= $(if $(wildcard /usr/local/cuda-11.7/bin/nvcc),/usr/local/cuda-11.7/bin/nvcc,nvcc)
CUDA_CXX ?= $(shell command -v g++-11 2>/dev/null)
CUDA_ARCH ?= sm_75
CUDAFLAGS ?= -O3 -std=c++17 --fmad=false -Xcompiler=-ffp-contract=off $(if $(CUDA_CXX),-ccbin $(CUDA_CXX))
CUDA_BLOCK ?= 64
HNSWLIB  := third_party/hnswlib
M        ?= 16
EFC      ?= 200

# Dataset: SIFT1M by default, GIST1M with `make DATASET=gist ...`. Each dataset keeps its own
# data (data/<dataset>), results (results/<dataset>) and figures (figures/<dataset>).
#   NVAL     validation queries (the rest are test queries)
#   L_SWEEP  L values for the graph check, the hnswlib baseline and experiment A
#   L_MAIN   main L (recall >= 0.95 on validation) and a high-recall L, for scaling, batch, check
DATASET  ?= sift
ifeq ($(DATASET),gist)
HDF5_NAME := gist-960-euclidean
NVAL     := 200
L_SWEEP  ?= 10,20,40,60,80,100,150,200,300,400,600,800
# Graph check (Dec 6): recall@10 0.959 at L = 400 and 0.973 at L = 600 on validation.
L_MAIN   ?= 400,600
# Thread-per-query is too slow for small batches on GIST1M: even a batch of 256 takes 4.4 s at
# L = 400 (ghc56, Dec 7), so a batch of 1 (256 queries one after another, 6 runs) would take
# 1-2 hours per L. Its batch experiment skips batches of 1 and 32 here.
THREAD_BATCHES ?= 256,800
else
HDF5_NAME := sift-128-euclidean
NVAL     := 1000
L_SWEEP  ?= 10,20,40,60,80,100,120,150,200
L_MAIN   ?= 60,100
endif
DATA     ?= data/$(DATASET)
OUT      ?= results/$(DATASET)
FIG      ?= figures/$(DATASET)
GRAPH    ?= $(DATA)/graph_M$(M)_ef$(EFC).bin
comma    := ,
L_FIRST   = $(firstword $(subst $(comma), ,$(L_MAIN)))
# Experiments that use L_MAIN stop here until it is set (pick it from the graph check first).
NEED_L_MAIN = $(if $(L_MAIN),,$(error set L_MAIN for $(DATASET), e.g. make DATASET=$(DATASET) L_MAIN=400,600 ...))

BINS := bin/export_graph bin/graph_check bin/omp_search

all: $(BINS)

$(HNSWLIB):
	git clone --depth 1 --branch v0.8.0 https://github.com/nmslib/hnswlib.git $(HNSWLIB)

bin/export_graph: tools/export_graph.cpp src/common.h | $(HNSWLIB)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) $(OMP) -I$(HNSWLIB) $< -o $@

bin/graph_check: src/graph_check.cpp src/search.h src/common.h
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) $< -o $@

bin/omp_search: src/omp_search.cpp src/search.h src/common.h
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) $(OMP) $< -o $@

bin/cuda_thread_search: src/cuda_thread_search.cu src/gpu_driver.h src/search.h src/common.h
	@mkdir -p bin
	$(NVCC) $(CUDAFLAGS) -arch=$(CUDA_ARCH) $< -o $@

bin/cuda_warp_search: src/cuda_warp_search.cu src/lane_timing.h src/gpu_driver.h src/search.h src/common.h
	@mkdir -p bin
	$(NVCC) $(CUDAFLAGS) -arch=$(CUDA_ARCH) $< -o $@

bin/cuda_warp_shared_search: src/cuda_warp_shared_search.cu src/lane_timing.h src/gpu_driver.h src/search.h src/common.h
	@mkdir -p bin
	$(NVCC) $(CUDAFLAGS) -arch=$(CUDA_ARCH) $< -o $@

# Both warp versions with lane 0 timing its serial work (experiment D); slower, only for lane-timing.
bin/cuda_warp_lane_timing: src/cuda_warp_search.cu src/lane_timing.h src/gpu_driver.h src/search.h src/common.h
	@mkdir -p bin
	$(NVCC) $(CUDAFLAGS) -arch=$(CUDA_ARCH) -DLANE_TIMING $< -o $@

bin/cuda_warp_shared_lane_timing: src/cuda_warp_shared_search.cu src/lane_timing.h src/gpu_driver.h src/search.h src/common.h
	@mkdir -p bin
	$(NVCC) $(CUDAFLAGS) -arch=$(CUDA_ARCH) -DLANE_TIMING $< -o $@

# Data: download the ANN-Benchmarks file and convert it (see tools/convert_hdf5.py).
data/$(HDF5_NAME).hdf5:
	@mkdir -p data
	curl -L -o $@ http://ann-benchmarks.com/$(HDF5_NAME).hdf5

$(DATA)/base.fvecs: data/$(HDF5_NAME).hdf5
	python3 tools/convert_hdf5.py $< $(DATA) --val $(NVAL)

# Graph check: build the index and export the graph (an existing graph is kept), hnswlib
# baseline, then the bottom-layer-only search over L_SWEEP on the validation queries.
graph-check: $(BINS) $(DATA)/base.fvecs
	@mkdir -p $(OUT)
	./bin/export_graph $(DATA) $(M) $(EFC) $(OUT) $(L_SWEEP)
	./bin/graph_check $(DATA) $(GRAPH) val $(OUT)/graph_check_M$(M)_ef$(EFC)_val.csv $(L_SWEEP)

# Only the full-hnswlib baseline (validation and test queries, 1 and 8 threads).
hnsw-baseline: bin/export_graph $(DATA)/base.fvecs
	@mkdir -p $(OUT)
	./bin/export_graph $(DATA) $(M) $(EFC) $(OUT) $(L_SWEEP)

# OpenMP thread scaling on the validation queries (run graph-check first).
omp-check: bin/omp_search
	$(NEED_L_MAIN)
	@mkdir -p $(OUT)
	./bin/omp_search $(DATA) $(GRAPH) val scaling $(OUT)/omp_M$(M)_ef$(EFC)_val.csv $(L_MAIN)

# CPU side of experiments A (recall vs. QPS) and B (batch size), on the test queries.
cpu-experiments: bin/omp_search
	$(NEED_L_MAIN)
	@mkdir -p $(OUT)
	./bin/omp_search $(DATA) $(GRAPH) test sweep $(OUT)/cpu_sweep_M$(M)_ef$(EFC)_test.csv $(L_SWEEP)
	./bin/omp_search $(DATA) $(GRAPH) test batch $(OUT)/cpu_batch_M$(M)_ef$(EFC)_test.csv $(L_MAIN)

# Report figures for one dataset, and the two-dataset figures (C, and A as QPS vs. L); need matplotlib.
figures:
	$(NEED_L_MAIN)
	python3 tools/plot_results.py $(OUT) $(FIG) $(DATASET) $(L_FIRST)

compare-figure:
	python3 tools/plot_compare.py results figures
	python3 tools/plot_sweep.py results figures
	python3 tools/plot_time_split.py results figures

# GPU correctness and block-size check on the validation queries (all three kernels).
cuda-check: bin/cuda_thread_search bin/cuda_warp_search bin/cuda_warp_shared_search
	$(NEED_L_MAIN)
	@mkdir -p $(OUT)
	./bin/cuda_thread_search $(DATA) $(GRAPH) val check $(OUT)/gpu_thread_check_M$(M)_ef$(EFC)_val.csv $(CUDA_BLOCK) $(L_MAIN)
	./bin/cuda_warp_search $(DATA) $(GRAPH) val check $(OUT)/gpu_warp_check_M$(M)_ef$(EFC)_val.csv $(CUDA_BLOCK) $(L_MAIN)
	./bin/cuda_warp_shared_search $(DATA) $(GRAPH) val check $(OUT)/gpu_warp_shared_check_M$(M)_ef$(EFC)_val.csv $(CUDA_BLOCK) $(L_MAIN)

# GPU side of experiments A (recall vs. QPS) and B (batch size), on the test queries.
gpu-experiments: bin/cuda_thread_search bin/cuda_warp_search shared-experiments
	$(NEED_L_MAIN)
	@mkdir -p $(OUT)
	./bin/cuda_thread_search $(DATA) $(GRAPH) test sweep $(OUT)/gpu_thread_sweep_M$(M)_ef$(EFC)_test.csv $(CUDA_BLOCK) $(L_SWEEP)
	./bin/cuda_warp_search $(DATA) $(GRAPH) test sweep $(OUT)/gpu_warp_sweep_M$(M)_ef$(EFC)_test.csv $(CUDA_BLOCK) $(L_SWEEP)
	./bin/cuda_thread_search $(DATA) $(GRAPH) test batch $(OUT)/gpu_thread_batch_M$(M)_ef$(EFC)_test.csv $(CUDA_BLOCK) $(L_MAIN) $(THREAD_BATCHES)
	./bin/cuda_warp_search $(DATA) $(GRAPH) test batch $(OUT)/gpu_warp_batch_M$(M)_ef$(EFC)_test.csv $(CUDA_BLOCK) $(L_MAIN)

# Only the shared-memory warp version: its check, then sweep and batch sizes on the test queries.
shared-experiments: bin/cuda_warp_shared_search
	$(NEED_L_MAIN)
	@mkdir -p $(OUT)
	./bin/cuda_warp_shared_search $(DATA) $(GRAPH) val check $(OUT)/gpu_warp_shared_check_M$(M)_ef$(EFC)_val.csv $(CUDA_BLOCK) $(L_MAIN)
	./bin/cuda_warp_shared_search $(DATA) $(GRAPH) test sweep $(OUT)/gpu_warp_shared_sweep_M$(M)_ef$(EFC)_test.csv $(CUDA_BLOCK) $(L_SWEEP)
	./bin/cuda_warp_shared_search $(DATA) $(GRAPH) test batch $(OUT)/gpu_warp_shared_batch_M$(M)_ef$(EFC)_test.csv $(CUDA_BLOCK) $(L_MAIN)

# Experiment D: ncu profiles of both kernels at batch 32 and full batch, at the main L
# (see tools/profile.sh).
profile: bin/cuda_thread_search bin/cuda_warp_search
	$(NEED_L_MAIN)
	RESULTS=$(OUT) L=$(L_FIRST) sh tools/profile.sh $(DATA) $(GRAPH) $(CUDA_BLOCK)

# Experiment D: how long lanes 1-31 wait for lane 0 in both warp versions, block sizes 64/128/256.
LANE_CSV = $(OUT)/gpu_warp_lane_timing_M$(M)_ef$(EFC)_test.csv
SHARED_LANE_CSV = $(OUT)/gpu_warp_shared_lane_timing_M$(M)_ef$(EFC)_test.csv
lane-timing: bin/cuda_warp_lane_timing bin/cuda_warp_shared_lane_timing
	$(NEED_L_MAIN)
	@mkdir -p $(OUT)
	rm -f $(LANE_CSV) $(SHARED_LANE_CSV)
	for b in 64 128 256; do \
	  LANE_TIMING_CSV=$(LANE_CSV) ./bin/cuda_warp_lane_timing $(DATA) $(GRAPH) test profile /dev/null $$b $(L_FIRST); \
	  LANE_TIMING_CSV=$(SHARED_LANE_CSV) ./bin/cuda_warp_shared_lane_timing $(DATA) $(GRAPH) test profile /dev/null $$b $(L_FIRST); \
	done

# Experiment D table: ncu exports + lane timing -> results/<dataset>/profile_summary_M$(M)_ef$(EFC)_test.csv
profile-summary:
	python3 tools/profile_summary.py $(OUT)/profile $(LANE_CSV) $(OUT)/profile_summary_M$(M)_ef$(EFC)_test.csv

# Report PDFs, e.g. make milestone.pdf (needs pandoc and xelatex)
%.pdf: %.md docs/pdf-style.tex docs/pdf-filter.lua
	pandoc $< -o $@ --pdf-engine=xelatex -V geometry:margin=1in -V mainfont=Helvetica \
	  -V colorlinks=true -V urlcolor=blue -V linkcolor=blue \
	  -H docs/pdf-style.tex --lua-filter=docs/pdf-filter.lua

clean:
	rm -rf bin

.PHONY: all graph-check hnsw-baseline omp-check cpu-experiments figures compare-figure cuda-check gpu-experiments shared-experiments profile lane-timing profile-summary clean
