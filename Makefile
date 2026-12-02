# Builds on GHC (g++ with OpenMP). On macOS without libomp: make OMP=
CXX      ?= g++
OMP      ?= -fopenmp
CXXFLAGS ?= -O3 -march=native -std=c++17 -Wall
NVCC     ?= nvcc
CUDA_ARCH ?= sm_75
CUDAFLAGS ?= -O3 -std=c++17 --fmad=false -Xcompiler=-ffp-contract=off
CUDA_BATCH ?= 256
CUDA_SPLIT ?= val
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

bin/cuda_thread_search: src/cuda_thread_search.cu src/search.h src/common.h
	@mkdir -p bin
	$(NVCC) $(CUDAFLAGS) -arch=$(CUDA_ARCH) $< -o $@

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

cuda-check: bin/cuda_thread_search
	@mkdir -p results
	./bin/cuda_thread_search $(DATA) $(GRAPH) $(CUDA_SPLIT) results/cuda_thread_M$(M)_ef$(EFC)_$(CUDA_SPLIT)_b$(CUDA_BATCH).csv $(CUDA_BATCH)

cuda-warp-check: bin/cuda_thread_search
	@mkdir -p results
	./bin/cuda_thread_search $(DATA) $(GRAPH) $(CUDA_SPLIT) results/cuda_warp_M$(M)_ef$(EFC)_$(CUDA_SPLIT)_b$(CUDA_BATCH).csv $(CUDA_BATCH) warp

# Report PDFs, e.g. make milestone.pdf (needs pandoc and xelatex)
%.pdf: %.md docs/pdf-style.tex docs/pdf-filter.lua
	pandoc $< -o $@ --pdf-engine=xelatex -V geometry:margin=1in -V mainfont=Helvetica \
	  -V colorlinks=true -V urlcolor=blue -V linkcolor=blue \
	  -H docs/pdf-style.tex --lua-filter=docs/pdf-filter.lua

clean:
	rm -rf bin

.PHONY: all graph-check omp-check cpu-experiments figures cuda-check cuda-warp-check clean
