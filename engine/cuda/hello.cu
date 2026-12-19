// Phase 0 dummy kernel: x[i] = a * x[i] + b, in place on a PyTorch-owned buffer.
#include <cuda_runtime.h>
#include <unistd.h>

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

// Wait for everything queued on the default stream, sleeping between polls instead of
// spinning a CPU core (cudaDeviceSynchronize spins under PyTorch's context flags).
int bloxy_cuda_wait(int poll_us) {
    cudaEvent_t ev;
    cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (err != cudaSuccess) return (int)err;
    err = cudaEventRecord(ev, 0);
    while (err == cudaSuccess) {
        err = cudaEventQuery(ev);
        if (err != cudaErrorNotReady) break;
        usleep(poll_us > 0 ? poll_us : 100);
        err = cudaSuccess;
    }
    cudaEventDestroy(ev);
    return (int)err;
}

const char* bloxy_cuda_error_string(int code) {
    return cudaGetErrorString((cudaError_t)code);
}
