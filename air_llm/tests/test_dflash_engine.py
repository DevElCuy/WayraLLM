from pathlib import Path

import pytest
import torch

from airllm.dflash_engine import WayraDFlashDrafter

DFLASH_PATH = Path('/sandbox/models/muse-glimmer-1.5/dflash-Muse-Glimmer-30B-Q4_K_M.gguf')


def test_dflash_neox_rope_breaks_mask_symmetry():
    """Identical MASK tokens at distinct positions must diverge after NeoX RoPE + block attention."""
    drafter = WayraDFlashDrafter.__new__(WayraDFlashDrafter)
    drafter.device = torch.device('cpu')
    drafter.n_layers = 1
    drafter.n_embd = 8
    drafter.n_heads = 2
    drafter.n_kv_heads = 1
    drafter.head_dim = 4
    drafter.rope_freq_base = 500000.0
    drafter.rms_eps = 1e-5
    drafter.sliding_window = 2048
    drafter._rope_freqs = drafter.rope_freq_base ** (
        -torch.arange(0, 4, 2, dtype=torch.float32) / 4
    )
    torch.manual_seed(0)
    x = torch.randn(1, 2, 4).repeat(3, 1, 1)  # 3 identical vectors
    pos = torch.tensor([10, 11, 12], dtype=torch.int64)
    rot = drafter._apply_rope(x, pos)
    assert rot.shape == (3, 2, 4)
    assert not torch.allclose(rot[0], rot[1])
    assert not torch.allclose(rot[1], rot[2])
    # NeoX RoPE preserves L2 norm per head
    assert torch.allclose(rot.norm(dim=-1), x.norm(dim=-1), atol=1e-5)


@pytest.mark.skipif(not DFLASH_PATH.exists(), reason="DFlash weights not available")
def test_dflash_encode_inject_and_block():
    drafter = WayraDFlashDrafter(str(DFLASH_PATH), device='cpu')
    taps = {l: torch.randn(2, 6656) for l in drafter.target_layers}

    inp_g = drafter.inject_context(taps, start_pos=0)
    assert inp_g.shape == (2, 6656)
    assert torch.isfinite(inp_g).all()
    assert drafter.context_len == 2
    assert drafter.kv_cache[0][0].shape == (2, 8, 128)

    # Identical noise rows at positions [2, 3] must produce distinct outputs via RoPE + ctx KV
    noise = torch.randn(1, 6656).repeat(2, 1)
    pos = torch.tensor([2, 3], dtype=torch.int64)
    out = drafter.block_step(noise, 0, positions=pos, kv_ctx=drafter.kv_cache[0])
    assert out.shape == (2, 6656)
    assert torch.isfinite(out).all()
    assert not torch.allclose(out[0], out[1])
