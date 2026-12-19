// C ABI of libbloxy.so, loaded from Python with ctypes (engine/native.py).
//
// Zero-copy contract: Python passes `tensor.data_ptr()` of contiguous CUDA tensors.
// The kernels write straight into that memory, so the same torch.Tensor object sees
// the result with no CPU round trip and no extra allocation.
//
// A plain C ABI (rather than a torch C++ extension) keeps this file free of torch
// headers: the whole library rebuilds in a few seconds inside the 8 GB WSL2 cap, has
// no ABI tie to a torch version, and the .cu files stay portable to PufferLib's
// native backend.
#include "bloxy.h"

#define BLOXY_ABI_VERSION 1

#ifndef BLOXY_SM
#define BLOXY_SM "unknown"
#endif

extern "C" {

int bloxy_abi_version() { return BLOXY_ABI_VERSION; }

const char* bloxy_build_info() { return "libbloxy " BLOXY_SM " built " __DATE__ " " __TIME__; }

const char* bloxy_strerror(int code) { return bloxy_cuda_error_string(code); }

int bloxy_sync() { return bloxy_cuda_sync(); }

int bloxy_hello_axpb(void* x, int64_t n, float a, float b) {
    return bloxy_launch_hello_axpb(static_cast<float*>(x), n, a, b);
}

}  // extern "C"
