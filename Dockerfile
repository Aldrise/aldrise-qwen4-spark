# Optional compiler image. Export host binaries with:
#   docker build --output type=local,dest=build .
# Add --build-arg PRECISION=1 to compile both standard and precision modes.
ARG CUDA_TAG=13.0.0
FROM nvidia/cuda:${CUDA_TAG}-devel-ubuntu24.04 AS builder
ARG SM_ARCH=sm_121a
ARG PRECISION=0
ARG LEADERBOARD=0
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY Makefile ./
COPY src/ ./src/
COPY modes/precision/ ./modes/precision/
# The driver is supplied by the host at runtime. Only its link stub is needed here.
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs
RUN set -eu; make -j4 SM_ARCH="$SM_ARCH"; \
    mkdir /out; cp build/q4_engine build/libdual_sam_v2.so /out/; \
    if [ "$PRECISION" = 1 ] || [ "$LEADERBOARD" = 1 ]; then \
        make -j4 precision SM_ARCH="$SM_ARCH"; mkdir /out/precision; \
        cp build/precision/q4_engine build/precision/libdual_sam_v2.so /out/precision/; \
    fi
FROM scratch
COPY --from=builder /out/ /
