# ALDRISE Qwen4-35B-A3B Standalone C++17 / CUDA 13 Build
SM_ARCH ?= sm_121a
# CUDA 13 shorthand -arch=sm_121a adds generic compute_121 PTX, which
# rejects .e2m1x2. Emit only the architecture-specific sm_121a image.
COMPUTE_ARCH := $(patsubst sm_%,compute_%,$(SM_ARCH))
CUDA_TARGET := -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH)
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

$(BUILD_DIR)/q4_engine: src/q4_engine.cu $(BUILD_DIR)/q4_weight_loader.o | $(BUILD_DIR)
	$(NVCC) --Ofast-compile=0 --split-compile 1 --threads 1 -O3 -Xptxas=-v,--register-usage-level=3 -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) -std=c++17 --use_fast_math \
		$(DEPFLAGS) -MF $(BUILD_DIR)/q4_engine.d \
		-Isrc -Xcompiler "$(PREFIX_MAP)" \
		src/q4_engine.cu $(BUILD_DIR)/q4_weight_loader.o \
		-o $@ -lcublasLt -lcublas -lcuda -ldl -lpthread

-include $(wildcard $(BUILD_DIR)/*.d)
.PHONY: all
