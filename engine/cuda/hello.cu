// Phase 0 dummy kernel: x[i] = a * x[i] + b, in place on a PyTorch-owned buffer.
#include <cuda_runtime.h>

#include "bloxy.h"

__global__ void hello_axpb_kernel(float* x, int64_t n, float a, float b) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = a * x[i] + b;
}

int bloxy_launch_hello_axpb(float* x, int64_t n, float a, float b) {
    if (n <= 0) return 0;
    const int block = 256;
    const unsigned grid = (unsigned)((n + block - 1) / block);
    hello_axpb_kernel<<<grid, block>>>(x, n, a, b);
    return (int)cudaGetLastError();
}

int bloxy_cuda_sync() { return (int)cudaDeviceSynchronize(); }

const char* bloxy_cuda_error_string(int code) {
    return cudaGetErrorString((cudaError_t)code);
}
