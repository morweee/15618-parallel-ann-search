# Builds on GHC (g++ with OpenMP). On macOS without libomp: make OMP=
CXX      ?= g++
OMP      ?= -fopenmp
CXXFLAGS ?= -O3 -march=native -std=c++17 -Wall
# CUDA: on GHC use CUDA 11.7, which only accepts gcc <= 11, so build host code with g++-11.
NVCC     ?= $(if $(wildcard /usr/local/cuda-11.7/bin/nvcc),/usr/local/cuda-11.7/bin/nvcc,nvcc)
CUDA_CXX ?= $(shell command -v g++-11 2>/dev/null)
CUDA_ARCH ?= sm_75
CUDAFLAGS ?= -O3 -std=c++17 --fmad=false -Xcompiler=-ffp-contract=off $(if $(CUDA_CXX),-ccbin $(CUDA_CXX))
CUDA_BLOCK ?= 64
HNSWLIB  := third_party/hnswlib
DATA     ?= data/sift
M        ?= 16
EFC      ?= 200
GRAPH    ?= $(DATA)/graph_M$(M)_ef$(EFC).bin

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

bin/cuda_warp_search: src/cuda_warp_search.cu src/gpu_driver.h src/search.h src/common.h
	@mkdir -p bin
	$(NVCC) $(CUDAFLAGS) -arch=$(CUDA_ARCH) $< -o $@

bin/cuda_warp_shared_search: src/cuda_warp_shared_search.cu src/gpu_driver.h src/search.h src/common.h
	@mkdir -p bin
	$(NVCC) $(CUDAFLAGS) -arch=$(CUDA_ARCH) $< -o $@

# Warp-per-query with lane 0 timing its serial work (experiment D); slower, only for lane-timing.
bin/cuda_warp_lane_timing: src/cuda_warp_search.cu src/gpu_driver.h src/search.h src/common.h
	@mkdir -p bin
	$(NVCC) $(CUDAFLAGS) -arch=$(CUDA_ARCH) -DLANE_TIMING $< -o $@

# Full milestone pipeline (expects data/sift-128-euclidean.hdf5).
data/sift-128-euclidean.hdf5:
	@mkdir -p data
	curl -L -o $@ http://ann-benchmarks.com/sift-128-euclidean.hdf5

$(DATA)/base.fvecs: data/sift-128-euclidean.hdf5
	python3 tools/convert_hdf5.py $< $(DATA) --val 1000

graph-check: $(BINS) $(DATA)/base.fvecs
	@mkdir -p results
	./bin/export_graph $(DATA) $(M) $(EFC)
	./bin/graph_check $(DATA) $(GRAPH) val results/graph_check_M$(M)_ef$(EFC)_val.csv

# OpenMP thread scaling on the validation queries (run graph-check first).
omp-check: bin/omp_search
	@mkdir -p results
	./bin/omp_search $(DATA) $(GRAPH) val scaling results/omp_M$(M)_ef$(EFC)_val.csv

# CPU side of experiments A (recall vs. QPS) and B (batch size), on the test queries.
cpu-experiments: bin/omp_search
	@mkdir -p results
	./bin/omp_search $(DATA) $(GRAPH) test sweep results/cpu_sweep_M$(M)_ef$(EFC)_test.csv
	./bin/omp_search $(DATA) $(GRAPH) test batch results/cpu_batch_M$(M)_ef$(EFC)_test.csv

# Report figures from the CSVs in results/ (needs matplotlib)
figures:
	python3 tools/plot_results.py results figures

# GPU correctness and block-size check on the validation queries (both kernels).
cuda-check: bin/cuda_thread_search bin/cuda_warp_search bin/cuda_warp_shared_search
	@mkdir -p results
	./bin/cuda_thread_search $(DATA) $(GRAPH) val check results/gpu_thread_check_M$(M)_ef$(EFC)_val.csv
	./bin/cuda_warp_search $(DATA) $(GRAPH) val check results/gpu_warp_check_M$(M)_ef$(EFC)_val.csv
	./bin/cuda_warp_shared_search $(DATA) $(GRAPH) val check results/gpu_warp_shared_check_M$(M)_ef$(EFC)_val.csv

# GPU side of experiments A (recall vs. QPS) and B (batch size), on the test queries.
gpu-experiments: bin/cuda_thread_search bin/cuda_warp_search shared-experiments
	@mkdir -p results
	./bin/cuda_thread_search $(DATA) $(GRAPH) test sweep results/gpu_thread_sweep_M$(M)_ef$(EFC)_test.csv $(CUDA_BLOCK)
	./bin/cuda_warp_search $(DATA) $(GRAPH) test sweep results/gpu_warp_sweep_M$(M)_ef$(EFC)_test.csv $(CUDA_BLOCK)
	./bin/cuda_thread_search $(DATA) $(GRAPH) test batch results/gpu_thread_batch_M$(M)_ef$(EFC)_test.csv $(CUDA_BLOCK)
	./bin/cuda_warp_search $(DATA) $(GRAPH) test batch results/gpu_warp_batch_M$(M)_ef$(EFC)_test.csv $(CUDA_BLOCK)

# Only the shared-memory warp version: its check, then sweep and batch sizes on the test queries.
shared-experiments: bin/cuda_warp_shared_search
	@mkdir -p results
	./bin/cuda_warp_shared_search $(DATA) $(GRAPH) val check results/gpu_warp_shared_check_M$(M)_ef$(EFC)_val.csv
	./bin/cuda_warp_shared_search $(DATA) $(GRAPH) test sweep results/gpu_warp_shared_sweep_M$(M)_ef$(EFC)_test.csv $(CUDA_BLOCK)
	./bin/cuda_warp_shared_search $(DATA) $(GRAPH) test batch results/gpu_warp_shared_batch_M$(M)_ef$(EFC)_test.csv $(CUDA_BLOCK)

# Experiment D: ncu profiles of both kernels at batch 32 and full batch (see tools/profile.sh).
profile: bin/cuda_thread_search bin/cuda_warp_search
	sh tools/profile.sh $(DATA) $(GRAPH) $(CUDA_BLOCK)

# Experiment D: how long lanes 1-31 wait for lane 0 in warp-per-query, block sizes 64/128/256.
LANE_CSV := results/gpu_warp_lane_timing_M$(M)_ef$(EFC)_test.csv
lane-timing: bin/cuda_warp_lane_timing
	rm -f $(LANE_CSV)
	for b in 64 128 256; do \
	  LANE_TIMING_CSV=$(LANE_CSV) ./bin/cuda_warp_lane_timing $(DATA) $(GRAPH) test profile /dev/null $$b; \
	done

# Experiment D table: ncu exports + lane timing -> results/profile_summary_M$(M)_ef$(EFC)_test.csv
profile-summary:
	python3 tools/profile_summary.py results/profile $(LANE_CSV) results/profile_summary_M$(M)_ef$(EFC)_test.csv

# Report PDFs, e.g. make milestone.pdf (needs pandoc and xelatex)
%.pdf: %.md docs/pdf-style.tex docs/pdf-filter.lua
	pandoc $< -o $@ --pdf-engine=xelatex -V geometry:margin=1in -V mainfont=Helvetica \
	  -V colorlinks=true -V urlcolor=blue -V linkcolor=blue \
	  -H docs/pdf-style.tex --lua-filter=docs/pdf-filter.lua

clean:
	rm -rf bin

.PHONY: all graph-check omp-check cpu-experiments figures cuda-check gpu-experiments shared-experiments profile lane-timing profile-summary clean
