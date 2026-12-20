import pytest
import torch
from airllm.native_pipeline import get_native_lib, WayraQwen4SlotEngine


def test_wayra_qwen4_symbols_exist():
    lib = get_native_lib()
    assert hasattr(lib, "wayra_qwen4_slot_init")
    assert hasattr(lib, "wayra_qwen4_slot_forward")
    assert hasattr(lib, "wayra_qwen4_slot_free")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA/ROCm GPU")
def test_qwen4_slot_engine_mock():
    # Verify binding and invalid handle handling
    lib = get_native_lib()
    assert lib.wayra_qwen4_slot_forward(None, None, None, None, None) == 1
    lib.wayra_qwen4_slot_free(None)
