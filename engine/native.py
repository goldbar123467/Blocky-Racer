"""ctypes loader for build/libbloxy.so and zero-copy pointer helpers.

Kernels run on PyTorch's CUDA context and default stream, and write directly into
tensor memory via `tensor.data_ptr()`. Nothing is copied to the CPU.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import torch

ABI_VERSION = 1
LIB_PATH = Path(__file__).resolve().parent.parent / "build" / "libbloxy.so"

_lib: ctypes.CDLL | None = None


def lib() -> ctypes.CDLL:
    """Load libbloxy.so once, after PyTorch has brought up CUDA."""
    global _lib
    if _lib is not None:
        return _lib
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available to PyTorch")
    # Initialise torch's CUDA context first so libbloxy binds to the same libcudart
    # and the same primary context.
    torch.cuda.init()
    if not LIB_PATH.exists():
        raise FileNotFoundError(f"{LIB_PATH} is missing: run `make` in the repo root")
    cdll = ctypes.CDLL(str(LIB_PATH))

    cdll.bloxy_abi_version.restype = ctypes.c_int
    cdll.bloxy_build_info.restype = ctypes.c_char_p
    cdll.bloxy_strerror.restype = ctypes.c_char_p
    cdll.bloxy_strerror.argtypes = [ctypes.c_int]
    cdll.bloxy_sync.restype = ctypes.c_int
    cdll.bloxy_hello_axpb.restype = ctypes.c_int
    cdll.bloxy_hello_axpb.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_float, ctypes.c_float]

    got = cdll.bloxy_abi_version()
    if got != ABI_VERSION:
        raise RuntimeError(f"libbloxy ABI {got} != expected {ABI_VERSION}: run `make`")
    _lib = cdll
    return cdll


def build_info() -> str:
    return lib().bloxy_build_info().decode()


def check(code: int) -> None:
    """Raise if a launcher returned a CUDA error code."""
    if code != 0:
        raise RuntimeError(f"libbloxy CUDA error {code}: {lib().bloxy_strerror(code).decode()}")


def dptr(t: torch.Tensor, dtype: torch.dtype) -> ctypes.c_void_p:
    """Device pointer of a contiguous CUDA tensor of the given dtype."""
    if not t.is_cuda:
        raise ValueError("tensor must live on a CUDA device")
    if t.dtype != dtype:
        raise ValueError(f"expected {dtype}, got {t.dtype}")
    if not t.is_contiguous():
        raise ValueError("tensor must be contiguous")
    return ctypes.c_void_p(t.data_ptr())


def sync() -> None:
    check(lib().bloxy_sync())


def hello_axpb(x: torch.Tensor, a: float, b: float) -> None:
    """Phase 0 dummy op: x <- a * x + b, in place on the GPU."""
    check(lib().bloxy_hello_axpb(dptr(x, torch.float32), x.numel(), a, b))
