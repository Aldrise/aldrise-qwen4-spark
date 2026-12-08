# ALDRISE Qwen4-35B-A3B Standalone C++17 / CUDA 13 Build
SM_ARCH ?= sm_121a
COMPUTE_ARCH := $(patsubst sm_%,compute_%,$(SM_ARCH))
NVCC ?= nvcc
CXX  ?= g++
BUILD_DIR ?= build

PREFIX_MAP := -ffile-prefix-map=$(CURDIR)=.

all: $(BUILD_DIR)/q4_engine $(BUILD_DIR)/libdual_sam_v2.so

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/libdual_sam_v2.so: src/dual_sam_v2.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -shared -fPIC $(PREFIX_MAP) $< -o $@

$(BUILD_DIR)/q4_weight_loader.o: src/q4_weight_loader.cpp src/q4_weight_loader.h src/q4_plan.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -I/usr/local/cuda/include -Isrc $(PREFIX_MAP) -c $< -o $@

$(BUILD_DIR)/q4_engine: src/q4_engine.cu $(BUILD_DIR)/q4_weight_loader.o | $(BUILD_DIR)
	$(NVCC) -O3 -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) -std=c++17 --use_fast_math \
		-Isrc -Xcompiler "$(PREFIX_MAP)" \
		src/q4_engine.cu $(BUILD_DIR)/q4_weight_loader.o \
		-o $@ -lcublasLt -lcublas -ldl -lpthread

# Optional TP=2 Dual-Rail 200G ConnectX-7 RoCE v2 IBVerbs plugin (loaded on-demand when --tp 2)
rdma: $(BUILD_DIR)/libspark_rdma_tp3.so

$(BUILD_DIR)/libspark_rdma_tp3.so: src/spark_rdma_tp3.cu | $(BUILD_DIR)
	$(NVCC) -O3 -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) -std=c++17 -shared \
		-Xcompiler "-fPIC $(PREFIX_MAP)" $< -o $@ -libverbs -lpthread

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all rdma clean
