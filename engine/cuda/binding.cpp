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
#include <cstring>

#include "bloxy.h"

#define BLOXY_ABI_VERSION 4

// The parameter structs cross the ABI as flat int32 / float arrays in table order.
#define X(name) +1
enum { NIP = 0 BLOXY_IPARAMS(X) };
#undef X
#define X(name, def) +1
enum { NFP = 0 BLOXY_FPARAMS(X) };
#undef X
static_assert(sizeof(BloxyIParams) == NIP * sizeof(int32_t), "BloxyIParams must be a flat int32 array");
static_assert(sizeof(BloxyFParams) == NFP * sizeof(float), "BloxyFParams must be a flat float array");
static_assert(sizeof(BloxyEnvPtrs) == 12 * sizeof(void*), "BloxyEnvPtrs must be 12 pointers");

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

int bloxy_wait(int poll_us) { return bloxy_cuda_wait(poll_us); }

// Comma-separated names, in table order. which: 0 int params, 1 float params,
// 2 float state rows, 3 int state rows, 4 episode summary columns.
const char* bloxy_names(int which) {
    switch (which) {
#define X(name) #name ","
        case 0: return BLOXY_IPARAMS(X);
        case 2: return BLOXY_SF(X);
        case 3: return BLOXY_SI(X);
        case 4: return BLOXY_INFO(X);
#undef X
#define X(name, def) #name ","
        case 1: return BLOXY_FPARAMS(X);
#undef X
        default: return "";
    }
}

void bloxy_default_fparams(float* out) {
    const BloxyFParams d = {
#define X(name, def) def,
        BLOXY_FPARAMS(X)
#undef X
    };
    std::memcpy(out, &d, sizeof d);
}

// sizes: 0 NAUX, 1 NINFO, 2 KSC, 3 NSC, 4 KCOIN
int bloxy_const(int which) {
    const int v[] = {BLOXY_NAUX, BLOXY_NINFO, BLOXY_KSC, BLOXY_NSC, BLOXY_KCOIN};
    return which >= 0 && which < 5 ? v[which] : -1;
}

// ptrs: the 12 device pointers of BloxyEnvPtrs, in declaration order.
int bloxy_env_reset(const int32_t* ip, const float* fp, void* const* ptrs, int stagger) {
    BloxyIParams i; BloxyFParams f; BloxyEnvPtrs p;
    std::memcpy(&i, ip, sizeof i); std::memcpy(&f, fp, sizeof f); std::memcpy(&p, ptrs, sizeof p);
    return bloxy_launch_reset(i, f, p, stagger);
}

int bloxy_env_step(const int32_t* ip, const float* fp, void* const* ptrs, int repeat) {
    BloxyIParams i; BloxyFParams f; BloxyEnvPtrs p;
    std::memcpy(&i, ip, sizeof i); std::memcpy(&f, fp, sizeof f); std::memcpy(&p, ptrs, sizeof p);
    return bloxy_launch_step(i, f, p, repeat);
}

int bloxy_env_raster(const int32_t* ip, void* const* ptrs, const void* seg, void* obs, int width, int height,
                     int ego, float ppt, float car_row) {
    BloxyIParams i; BloxyEnvPtrs p;
    std::memcpy(&i, ip, sizeof i); std::memcpy(&p, ptrs, sizeof p);
    return bloxy_launch_raster(i, p, static_cast<const uint8_t*>(seg), static_cast<uint8_t*>(obs), width, height,
                               ego, ppt, car_row);
}

void bloxy_philox(const uint32_t* ctr, const uint32_t* key, uint32_t* out) { bloxy_philox_host(ctr, key, out); }

}  // extern "C"
