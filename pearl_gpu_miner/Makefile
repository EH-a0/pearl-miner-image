# PearlHash Apex CUDA/PTX Miner Makefile (v5.1 — x86_64 + ARM64 GB10 SM 12.1)
NVCC      ?= nvcc
CUDA_HOME ?= /usr/local/cuda

CUDA_ARCH ?= -gencode arch=compute_80,code=sm_80 \
             -gencode arch=compute_86,code=sm_86 \
             -gencode arch=compute_89,code=sm_89 \
             -gencode arch=compute_90a,code=sm_90a \
             -gencode arch=compute_120,code=sm_120 \
             -gencode arch=compute_120,code=compute_120 \
             -gencode arch=compute_120a,code=sm_120a

SM120A_ARCH = -gencode arch=compute_120a,code=sm_120a

ifeq ($(SM121),1)
GB10_ARCH = -gencode arch=compute_120,code=compute_120 \
            -gencode arch=compute_120,code=sm_120 \
            -gencode arch=compute_121,code=compute_121 \
            -gencode arch=compute_121,code=sm_121
else
GB10_ARCH = -gencode arch=compute_120,code=compute_120 \
            -gencode arch=compute_120,code=sm_120
endif

CXXFLAGS   ?= -O3 -std=c++20 --cudart static -Iinclude
STUB_FLAGS := $(if $(wildcard $(CUDA_HOME)/lib64/stubs),-L$(CUDA_HOME)/lib64/stubs,)
LIBS       ?= $(STUB_FLAGS) -lcuda -lnvidia-ml -lpthread
DEPS        = src/pearl_miner.cu include/pearl_protocol.hpp include/stratum_client.hpp

.PHONY: all sm120a portable arm64_gb10 clean

all: pearl_miner

pearl_miner: $(DEPS)
	$(NVCC) $(CXXFLAGS) $(SM120A_ARCH) src/pearl_miner.cu $(LIBS) -o pearl_miner

sm120a: $(DEPS)
	@mkdir -p bin
	$(NVCC) $(CXXFLAGS) $(SM120A_ARCH) src/pearl_miner.cu $(LIBS) -o bin/pearl_miner_v5_sm120a

portable: $(DEPS)
	@mkdir -p bin
	$(NVCC) $(CXXFLAGS) $(CUDA_ARCH) src/pearl_miner.cu $(LIBS) -o bin/pearl_miner_v5_portable
	cp -f bin/pearl_miner_v5_portable pearl_miner

arm64_gb10: $(DEPS)
	@mkdir -p bin
	$(NVCC) $(CXXFLAGS) $(GB10_ARCH) src/pearl_miner.cu $(LIBS) -o bin/pearl_miner_v5_gb10

clean:
	rm -f pearl_miner
