# Multi-stage ~2.5 GB CUDA 13 image for ALDRISE Qwen4-35B-A3B (zero PyTorch / vLLM bloat)
ARG CUDA_TAG=13.0.0
FROM nvidia/cuda:${CUDA_TAG}-devel-ubuntu24.04 AS builder
ARG SM_ARCH=sm_121a
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libibverbs-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY Makefile ./
COPY src ./src
RUN make -j"$(nproc)" SM_ARCH=${SM_ARCH} && (make rdma SM_ARCH=${SM_ARCH} || true)

FROM nvidia/cuda:${CUDA_TAG}-base-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip libcublas-13-0 libibverbs1 ca-certificates curl && \
    pip3 install --no-cache-dir --break-system-packages \
      fastapi uvicorn transformers tiktoken huggingface_hub jinja2 && \
    rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=builder /src/build/ /app/bin/
COPY server/server_ipc.py /app/server/server_ipc.py
COPY eval/aldrise_quickgate.py /app/eval/aldrise_quickgate.py
COPY scripts/ /app/scripts/
EXPOSE 8014
