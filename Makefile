# ALDRISE Qwen4-35B-A3B Standalone C++17 / CUDA 13 Build
# Target sm_121a only. CUDA 13.0 -arch=sm_121a also emits incompatible sm_121 PTX.
SM_ARCH ?= sm_121a
COMPUTE_ARCH := $(patsubst sm_%,compute_%,$(SM_ARCH))
NVCC ?= nvcc
CXX  ?= g++
BUILD_DIR ?= build

PREFIX_MAP := -ffile-prefix-map=$(CURDIR)=.
DEPFLAGS := -MMD -MP

all: $(BUILD_DIR)/q4_engine $(BUILD_DIR)/libdual_sam_v2.so

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/libdual_sam_v2.so: src/dual_sam_v2.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -shared -fPIC $(DEPFLAGS) -MF $(BUILD_DIR)/libdual_sam_v2.d $(PREFIX_MAP) $< -o $@

$(BUILD_DIR)/q4_weight_loader.o: src/q4_weight_loader.cpp src/q4_weight_loader.h src/q4_plan.h | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 $(DEPFLAGS) -MF $(BUILD_DIR)/q4_weight_loader.d -I/usr/local/cuda/include -Isrc $(PREFIX_MAP) -c $< -o $@

$(BUILD_DIR)/w17_span.o: NVCC += --use_fast_math
W17_OBJECTS = $(BUILD_DIR)/w19_stoch.o $(BUILD_DIR)/w17_cs.o $(BUILD_DIR)/w17_span.o
$(BUILD_DIR)/w%.o: src/w%.cu | $(BUILD_DIR)
	$(NVCC) -std=c++17 -Isrc -O3 -lineinfo -Xptxas=-v -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) $(DEPFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(BUILD_DIR)/q4_engine.o: src/q4_engine.cu | $(BUILD_DIR)
	$(NVCC) --Ofast-compile=0 --split-compile 1 --threads 1 -O3 -Xptxas=-v,--register-usage-level=3 -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) -std=c++17 --use_fast_math \
		$(DEPFLAGS) -MF $(BUILD_DIR)/q4_engine.d \
		-Isrc -Xcompiler "$(PREFIX_MAP)" \
		-c src/q4_engine.cu -o $@

$(BUILD_DIR)/q4_engine: $(BUILD_DIR)/q4_engine.o $(BUILD_DIR)/q4_weight_loader.o $(W17_OBJECTS)
	$(NVCC) -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) $^ \
		-o $@ -lcublasLt -lcublas -lcuda -ldl -lpthread

# Optional TP=2 Dual-Rail 200G ConnectX-7 RoCE v2 IBVerbs plugin (loaded on-demand when --tp 2)
rdma: $(BUILD_DIR)/libspark_rdma_tp3.so

$(BUILD_DIR)/libspark_rdma_tp3.so: src/spark_rdma_tp3.cu | $(BUILD_DIR)
	$(NVCC) -O3 -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) -std=c++17 -shared \
		$(DEPFLAGS) -MF $(BUILD_DIR)/libspark_rdma_tp3.d \
		-Xcompiler "-fPIC $(PREFIX_MAP)" $< -o $@ -libverbs -lpthread

clean:
	rm -rf $(BUILD_DIR)

# Auto-generated header dependencies (CUDA + C++). Included after targets so a
# touched .cuh/.h schedules the corresponding rebuild (never test a stale binary).
-include $(wildcard $(BUILD_DIR)/*.d)

.PHONY: all rdma clean

# Optional BF16-KV + Top-12 Eq. 4 precision verifier (isolated headers/intermediates).
.PHONY: precision leaderboard
precision:
	$(MAKE) -C modes/precision BUILD_DIR="$(abspath $(BUILD_DIR))/precision"
leaderboard: precision
