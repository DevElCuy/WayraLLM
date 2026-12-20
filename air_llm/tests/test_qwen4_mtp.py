import pytest
import torch
from pathlib import Path
from airllm.qwen4_mtp import WayraQwen4MTPEngine

MTP_PATH = Path('/sandbox/models/qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf')


@pytest.mark.skipif(not MTP_PATH.exists(), reason="Qwen4 MTP weights not available")
def test_qwen4_mtp_moe_forward():
    mtp = WayraQwen4MTPEngine(str(MTP_PATH), use_gpu=False)
    x = torch.randn(1, 2048, dtype=torch.float32)
    indices = torch.tensor([2, 15, 33, 80, 105, 140, 199, 250], dtype=torch.int32)
    weights = torch.softmax(torch.randn(8), dim=0).to(torch.float32)

    y = mtp.forward_moe(x, weights, indices)
    assert y.shape == (1, 2048)
    assert torch.isfinite(y).all()
    mtp.close()
