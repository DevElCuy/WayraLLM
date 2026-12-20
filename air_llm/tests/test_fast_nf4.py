import pytest
import torch
import torch.nn as nn
from airllm.fast_nf4 import FastNF4Linear


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA/ROCm GPU")
def test_fast_nf4_linear_decode_gemv():
    dev = torch.device('cuda:0')
    in_features = 4096
    out_features = 4096

    ref_linear = nn.Linear(in_features, out_features, bias=True, device=dev, dtype=torch.bfloat16)
    nf4_linear = FastNF4Linear(in_features, out_features, bias=True, device=dev, dtype=torch.bfloat16)

    nf4_linear.quantize_and_set(ref_linear.weight.data, ref_linear.bias.data)

    x = torch.randn(1, in_features, dtype=torch.bfloat16, device=dev)

    with torch.no_grad():
        ref_out = ref_linear(x)
        nf4_out = nf4_linear(x)

    assert nf4_out.shape == ref_out.shape
    assert torch.isfinite(nf4_out).all()
    # NF4 4-bit vs BF16 relative error is expected to be ~3-10%
    rel_err = (ref_out - nf4_out).float().norm() / ref_out.float().norm()
    assert rel_err.item() < 0.15


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA/ROCm GPU")
def test_fast_nf4_linear_prefill():
    dev = torch.device('cuda:0')
    in_features = 2048
    out_features = 1024

    ref_linear = nn.Linear(in_features, out_features, bias=False, device=dev, dtype=torch.bfloat16)
    nf4_linear = FastNF4Linear(in_features, out_features, bias=False, device=dev, dtype=torch.bfloat16)

    nf4_linear.quantize_and_set(ref_linear.weight.data)

    # 4 prompt tokens
    x = torch.randn(4, in_features, dtype=torch.bfloat16, device=dev)

    with torch.no_grad():
        ref_out = ref_linear(x)
        nf4_out = nf4_linear(x)

    assert nf4_out.shape == (4, out_features)
    assert torch.isfinite(nf4_out).all()
    rel_err = (ref_out - nf4_out).float().norm() / ref_out.float().norm()
    assert rel_err.item() < 0.15
