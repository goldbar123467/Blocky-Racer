"""Phase 0: the native library edits a GPU torch.Tensor in place with no CPU copy."""

import pytest
import torch

from engine import native

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def test_library_loads():
    assert "libbloxy" in native.build_info()


def test_in_place_no_copy():
    x = torch.arange(1 << 20, dtype=torch.float32, device="cuda")
    expected = x * 2.0 + 1.0
    ptr = x.data_ptr()
    allocated = torch.cuda.memory_allocated()

    native.hello_axpb(x, 2.0, 1.0)

    assert x.data_ptr() == ptr, "tensor storage must not move"
    assert torch.cuda.memory_allocated() == allocated, "no new GPU allocation"
    assert torch.equal(x, expected)


def test_view_edits_only_its_slice():
    x = torch.zeros(1000, dtype=torch.float32, device="cuda")
    native.hello_axpb(x[100:200], 1.0, 5.0)
    assert x.sum().item() == 500.0
    assert x[100:200].min().item() == 5.0
    assert x[:100].abs().sum().item() == 0.0 and x[200:].abs().sum().item() == 0.0


def test_rejects_cpu_and_wrong_dtype():
    with pytest.raises(ValueError):
        native.hello_axpb(torch.zeros(4), 1.0, 0.0)
    with pytest.raises(ValueError):
        native.hello_axpb(torch.zeros(4, dtype=torch.int32, device="cuda"), 1.0, 0.0)
    with pytest.raises(ValueError):
        native.hello_axpb(torch.zeros(8, 8, device="cuda")[:, ::2], 1.0, 0.0)
