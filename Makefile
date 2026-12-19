# bloxy-cuda-racer native build.
#   make            build build/libbloxy.so for the GPU in this machine
#   make rebuild    clean build, timed (Phase 0 criterion: < 15 s)
#   make test       build, then run the test suite
#   make info       show the detected settings
#
# The GPU target is auto-detected: sm_120 on the RTX 5070, sm_121 on the GB10.
# Override with `make SM=sm_121`. Parallel jobs are capped at 2 under WSL2 (8 GB RAM).

SHELL := /bin/bash

CUDA_HOME ?= /usr/local/cuda
NVCC      := $(CUDA_HOME)/bin/nvcc
CXX       ?= g++

IS_WSL := $(shell grep -qi microsoft /proc/version 2>/dev/null && echo 1)
ifeq ($(IS_WSL),1)
MAX_JOBS ?= 2
else
MAX_JOBS ?= $(shell nproc)
endif
ifeq ($(MAKELEVEL),0)
MAKEFLAGS += --jobs=$(MAX_JOBS)
endif

COMPUTE_CAP := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '. ')
ifeq ($(COMPUTE_CAP),)
SM ?= native
else
SM ?= sm_$(COMPUTE_CAP)
endif

BUILD   := build
SRC     := engine/cuda
LIB     := $(BUILD)/libbloxy.so
HEADERS := $(wildcard $(SRC)/*.h)
CU_OBJS := $(patsubst $(SRC)/%.cu,$(BUILD)/%.cu.o,$(wildcard $(SRC)/*.cu))
CC_OBJS := $(patsubst $(SRC)/%.cpp,$(BUILD)/%.cpp.o,$(wildcard $(SRC)/*.cpp))

DEFS      := -DBLOXY_SM='"$(SM)"'
NVCCFLAGS := -O3 -std=c++17 -arch=$(SM) -Xcompiler -fPIC $(DEFS)
CXXFLAGS  := -O2 -std=c++17 -fPIC -Wall -Wextra $(DEFS)
LDFLAGS   := -shared -L$(CUDA_HOME)/lib64 -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64

.PHONY: all clean rebuild test info

all: $(LIB)

$(BUILD):
	@mkdir -p $(BUILD)

$(BUILD)/%.cu.o: $(SRC)/%.cu $(HEADERS) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/%.cpp.o: $(SRC)/%.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(LIB): $(CU_OBJS) $(CC_OBJS)
	$(CXX) -o $@ $^ $(LDFLAGS)

clean:
	rm -f $(BUILD)/*.o $(LIB)

rebuild:
	@$(MAKE) --no-print-directory clean
	@time $(MAKE) --no-print-directory all

test: all
	uv run pytest

info:
	@echo "SM=$(SM) MAX_JOBS=$(MAX_JOBS) IS_WSL=$(IS_WSL) NVCC=$(NVCC)"
	@$(NVCC) --version | tail -n2
