# syntax=docker/dockerfile:1.7
# ==============================================================================
# PearlHash Pre-Baked Multi-Arch Fast-Boot Image (`linux/amd64` + `linux/arm64`)
# ==============================================================================
# Build context MUST be the repository root:
#   docker buildx build --platform linux/amd64,linux/arm64 \
#     -f pearl_gpu_aggregator/docker/Dockerfile \
#     -t ghcr.io/eh-a0/pearl-miner:latest --push .
#
# Runtime base is bare `ubuntu:22.04` so Vast.ai hosts that already cache
# `ubuntu:22.04` pull ONLY our small delta layer (< 45 MB compressed).
# ==============================================================================

ARG CUDA_DEVEL_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu22.04

# ------------------------------------------------------------------------------
# Stage 1: Native Per-Arch Builder (`amd64`: SRBMiner 3.9.0 + Apex sm120a/portable;
#          `arm64`: Apex v5.1 GB10 SM 12.1 / compute_120)
# ------------------------------------------------------------------------------
FROM ${CUDA_DEVEL_IMAGE} AS builder
ARG TARGETARCH
ARG SM121=0
ARG SRB_URL=https://github.com/doktor83/SRBMiner-Multi/releases/download/3.9.0/SRBMiner-Multi-3-9-0-Linux.tar.gz
ARG SRB_SHA256=97de152513ab256bf57d966bac35268403fb55a9f184b553846213350790aa7a
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update -qq && \
    apt-get install -y -qq --no-install-recommends curl ca-certificates tar gzip make g++ && \
    mkdir -p /out/bin /src/pearl_gpu_miner && \
    rm -rf /var/lib/apt/lists/*

COPY pearl_gpu_miner/Makefile /src/pearl_gpu_miner/Makefile
COPY pearl_gpu_miner/src /src/pearl_gpu_miner/src
COPY pearl_gpu_miner/include /src/pearl_gpu_miner/include

RUN set -eux; \
    cd /src/pearl_gpu_miner; \
    if [ "${TARGETARCH}" = "amd64" ]; then \
        curl -fsSL --retry 3 --connect-timeout 10 "${SRB_URL}" -o /tmp/srb.tar.gz; \
        echo "${SRB_SHA256}  /tmp/srb.tar.gz" | sha256sum -c -; \
        tar -xzf /tmp/srb.tar.gz --strip-components=1 -C /out/bin SRBMiner-Multi-3-9-0/SRBMiner-MULTI; \
        rm -f /tmp/srb.tar.gz; \
        make sm120a; \
        make portable; \
        cp -f bin/pearl_miner_v5_sm120a /out/bin/pearl_miner_v5_sm120a; \
        cp -f bin/pearl_miner_v5_portable /out/bin/pearl_miner_v5_portable; \
    elif [ "${TARGETARCH}" = "arm64" ]; then \
        make arm64_gb10 SM121="${SM121}"; \
        cp -f bin/pearl_miner_v5_gb10 /out/bin/pearl_miner_v5_gb10; \
    else \
        echo "Unsupported TARGETARCH=${TARGETARCH}" >&2; exit 1; \
    fi; \
    chmod +x /out/bin/*; \
    ls -lh /out/bin/

# ------------------------------------------------------------------------------
# Stage 2: Minimal Ubuntu 22.04 Runtime Layer (Vast.ai Host Cache Friendly)
# ------------------------------------------------------------------------------
FROM ubuntu:22.04 AS runtime
ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PEARL_PREBAKED=1 \
    PATH="/opt/pearl/bin:${PATH}"

RUN apt-get update -qq && \
    apt-get install -y -qq --no-install-recommends \
      openssh-server \
      python3-minimal \
      python3 \
      ca-certificates \
      curl \
      procps \
      libgomp1 && \
    mkdir -p /run/sshd /opt/pearl/bin /root/pearl_run && \
    rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

COPY --from=builder /out/bin/ /opt/pearl/bin/
COPY pearl_gpu_miner/scripts/peryn_stratum_bridge.py /opt/pearl/peryn_stratum_bridge.py
COPY pearl_gpu_aggregator/docker/start_miner.sh /opt/pearl/start_miner.sh

RUN chmod +x /opt/pearl/peryn_stratum_bridge.py /opt/pearl/start_miner.sh /opt/pearl/bin/* && \
    python3 -m py_compile /opt/pearl/peryn_stratum_bridge.py && \
    bash -n /opt/pearl/start_miner.sh && \
    python3 -c "import json, gzip, hmac, http.server, concurrent.futures, urllib.request" && \
    ls -lh /opt/pearl/bin/

EXPOSE 22 3334
WORKDIR /root/pearl_run
