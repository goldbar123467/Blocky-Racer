// Shared declarations between the CUDA kernels (.cu) and the C ABI (binding.cpp).
//
// Every launcher takes raw device pointers into memory that PyTorch owns, runs on
// the default CUDA stream (the one PyTorch uses), and returns a cudaError_t as int
// (0 = success). Nothing here allocates or copies: the tensors are edited in place.
#pragma once

#include <cstdint>

// hello.cu
int bloxy_launch_hello_axpb(float* x, int64_t n, float a, float b);

// util (hello.cu)
int bloxy_cuda_sync();
const char* bloxy_cuda_error_string(int code);
