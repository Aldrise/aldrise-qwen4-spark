# ALDRISE Engine V8.2 Standalone C++17 / CUDA 13 Build
# Target sm_121a only. CUDA 13.0 -arch=sm_121a also emits incompatible sm_121 PTX.
CUDA_HOME ?= /usr/local/cuda
SM_ARCH ?= sm_121a
COMPUTE_ARCH := $(patsubst sm_%,compute_%,$(SM_ARCH))
NVCC ?= $(CUDA_HOME)/bin/nvcc
CXX  ?= g++
BUILD_DIR ?= build

PREFIX_MAP := -ffile-prefix-map=$(CURDIR)=.
DEPFLAGS := -MMD -MP
RDMA_TARGET := $(if $(wildcard /usr/include/infiniband/verbs.h),$(BUILD_DIR)/libspark_rdma_tp3.so,)

all: $(BUILD_DIR)/q4_engine $(BUILD_DIR)/libdual_sam_v2.so $(BUILD_DIR)/q4_http $(RDMA_TARGET)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/libdual_sam_v2.so: src/dual_sam_v2.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -shared -fPIC $(DEPFLAGS) -MF $(BUILD_DIR)/libdual_sam_v2.d $(PREFIX_MAP) $< -o $@

$(BUILD_DIR)/q4_http: src/aldrise_q4_http.cpp src/q4_media_decode.h src/third_party/stb_image.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -pthread $(DEPFLAGS) -MF $(BUILD_DIR)/q4_http.d -Isrc $(PREFIX_MAP) src/aldrise_q4_http.cpp -o $@ -ldl

$(BUILD_DIR)/q4_weight_loader.o: src/q4_weight_loader.cpp src/q4_weight_loader.h src/q4_plan.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 $(DEPFLAGS) -MF $(BUILD_DIR)/q4_weight_loader.d -I$(CUDA_HOME)/include -Isrc $(PREFIX_MAP) -c $< -o $@

$(BUILD_DIR)/w17_span.o: NVCC += --use_fast_math
W17_OBJECTS = $(BUILD_DIR)/w19_stoch.o $(BUILD_DIR)/w17_cs.o $(BUILD_DIR)/w17_span.o
$(BUILD_DIR)/w%.o: src/w%.cu | $(BUILD_DIR)
	$(NVCC) -std=c++17 -Isrc -O3 -Xptxas=-v -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) $(DEPFLAGS) -MF $(@:.o=.d) -Xcompiler "$(PREFIX_MAP)" -c $< -o $@

$(BUILD_DIR)/q4_engine.o: src/q4_engine.cu | $(BUILD_DIR)
	$(NVCC) --Ofast-compile=0 --split-compile 1 --threads 1 -O3 -Xptxas=-v,--register-usage-level=3 -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) -std=c++17 --use_fast_math \
		$(DEPFLAGS) -MF $(BUILD_DIR)/q4_engine.d \
		-Isrc -Xcompiler "$(PREFIX_MAP)" \
		-c src/q4_engine.cu -o $@

$(BUILD_DIR)/q4_vision.o: src/q4_vision.cu src/q4_vision.h | $(BUILD_DIR)
	$(NVCC) -std=c++17 -Isrc -O3 -Xptxas=-v -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) $(DEPFLAGS) -MF $(BUILD_DIR)/q4_vision.d -Xcompiler "$(PREFIX_MAP)" -c $< -o $@

$(BUILD_DIR)/q4_engine: $(BUILD_DIR)/q4_engine.o $(BUILD_DIR)/q4_weight_loader.o $(BUILD_DIR)/q4_vision.o $(W17_OBJECTS)
	$(NVCC) -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) $^ \
		-o $@ -L$(CUDA_HOME)/lib64 -lcublasLt -lcublas -lcuda -ldl -lpthread

# TP=2..4 Dual-Rail 200G ConnectX-7 RoCE v2 IBVerbs plugin (loaded on demand when --tp 2..4)
rdma: $(BUILD_DIR)/libspark_rdma_tp3.so

$(BUILD_DIR)/libspark_rdma_tp3.so: src/spark_rdma_tp3.cu | $(BUILD_DIR)
	$(NVCC) -O3 -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) -std=c++17 -shared \
		$(DEPFLAGS) -MF $(BUILD_DIR)/libspark_rdma_tp3.d \
		-Xcompiler "-fPIC $(PREFIX_MAP)" $< -o $@ -L$(CUDA_HOME)/lib64 -libverbs -lpthread

# Single-GPU TP=1..4 kernel-slice parity test (~175 ms, zero checkpoint load)
$(BUILD_DIR)/tp_slice_parity: src/tp_slice_parity.cu src/q4_plan.h | $(BUILD_DIR)
	$(NVCC) --split-compile 8 --threads 8 -O3 -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) -std=c++17 --use_fast_math \
		-Isrc -Xcompiler "$(PREFIX_MAP)" $< -o $@ -L$(CUDA_HOME)/lib64 -lcublasLt -lcublas -lcuda -ldl -lpthread

# Elastic VMM KV allocator unit tests (need a GPU, no checkpoint)
$(BUILD_DIR)/test_vmm_kv_release: tests/test_vmm_kv_release.cu src/q4_elastic_vmm_kv.h | $(BUILD_DIR)
	$(NVCC) -O2 -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) -std=c++17 -Isrc -Xcompiler "$(PREFIX_MAP)" \
		$< -o $@ -L$(CUDA_HOME)/lib64 -lcuda

$(BUILD_DIR)/test_vmm_kv_trim: tests/test_vmm_kv_trim.cu src/q4_elastic_vmm_kv.h | $(BUILD_DIR)
	$(NVCC) -O2 -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) -std=c++17 -Isrc -Xcompiler "$(PREFIX_MAP)" \
		$< -o $@ -L$(CUDA_HOME)/lib64 -lcuda

$(BUILD_DIR)/test_vmm_kv_trim_fail: tests/test_vmm_kv_trim_fail.cu src/q4_elastic_vmm_kv.h | $(BUILD_DIR)
	$(NVCC) -O2 -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) -std=c++17 -Isrc -Xcompiler "$(PREFIX_MAP)" \
		$< -o $@ -L$(CUDA_HOME)/lib64 -lcuda

test: $(BUILD_DIR)/test_vmm_kv_release $(BUILD_DIR)/test_vmm_kv_trim $(BUILD_DIR)/test_vmm_kv_trim_fail
	$(BUILD_DIR)/test_vmm_kv_release
	$(BUILD_DIR)/test_vmm_kv_trim 100000 20000 0
	$(BUILD_DIR)/test_vmm_kv_trim_fail

clean:
	rm -rf $(BUILD_DIR)

# Auto-generated header dependencies (CUDA + C++). Included after targets so a
# touched .cuh/.h schedules the corresponding rebuild (never test a stale binary).
-include $(wildcard $(BUILD_DIR)/*.d)

.PHONY: all rdma clean test
