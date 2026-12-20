import pytest
import torch
from pathlib import Path
from airllm.dflash_engine import WayraDFlashDrafter

DFLASH_PATH = Path('/sandbox/models/muse-glimmer-1.5/dflash-Muse-Glimmer-30B-Q4_K_M.gguf')


@pytest.mark.skipif(not DFLASH_PATH.exists(), reason="DFlash weights not available")
def test_dflash_encode_taps_and_block():
    drafter = WayraDFlashDrafter(str(DFLASH_PATH), device='cpu')
    taps = {l: torch.randn(1, 6656) for l in drafter.target_layers}

    h_enc = drafter.encode_taps(taps)
    assert h_enc.shape == (1, 6656)
    assert torch.isfinite(h_enc).all()

    out = drafter.block_step(h_enc, 0)
    assert out.shape == (1, 6656)
    assert torch.isfinite(out).all()
