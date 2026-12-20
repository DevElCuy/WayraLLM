from types import SimpleNamespace

import numpy as np
import pytest
import torch

from airllm.gguf_muse_block import MuseGGUFBlockReader


def test_gguf_projection_budget_checked_before_decode():
    reader = MuseGGUFBlockReader.__new__(MuseGGUFBlockReader)
    data = np.arange(24, dtype=np.float32).reshape(6, 4)
    reader.tensors = {'test': SimpleNamespace(data=data, shape=(4, 6),
                                              tensor_type=SimpleNamespace(name='F32'))}
    reader.max_tensor_bytes = 32
    decoded = []

    def decode(rows, kind):
        decoded.append(rows.shape)
        return rows

    reader.dequantize = decode
    with pytest.raises(ValueError, match='decoded tensor budget'):
        reader.weight('test', 'cpu')
    assert decoded == []
    torch.testing.assert_close(reader.weight('test', 'cpu', slice(1, 3)),
                               torch.from_numpy(data[1:3]))
    assert decoded == [(2, 4)]


@pytest.fixture
def synthetic_block(monkeypatch):
    reader = MuseGGUFBlockReader.__new__(MuseGGUFBlockReader)
    sizes = {'attn_q': 4096, 'attn_k': 256, 'attn_v': 256, 'attn_gate': 4096,
             'attn_output': 6656, 'ffn_gate': 64, 'ffn_up': 64, 'ffn_down': 6656}
    reader.tensors = {f'blk.0.{name}.weight': name for name in sizes}
    monkeypatch.setattr(reader, 'weight', lambda name, device: torch.ones(
        128 if name.endswith(('attn_q_norm.weight', 'attn_k_norm.weight')) else 6656,
        device=device))

    def project(name, x):
        return x[:, :1].expand(-1, sizes[name]).contiguous()

    return reader, project


def test_grouped_projection_preserves_block_output_and_kv(synthetic_block):
    reader, project = synthetic_block
    groups = []

    def group(names, x):
        groups.append(names)
        return tuple(project(name, x) for name in names)

    h = torch.linspace(0.1, 2, 2*6656).reshape(2, 6656)
    a, ka = reader.block_step(h, 0, project=project)
    b, kb = reader.block_step(h, 0, project=project, project_group=group)
    assert groups == [('attn_q', 'attn_k', 'attn_v', 'attn_gate'), ('ffn_gate', 'ffn_up')]
    assert ka[0] == kb[0]
    for x, y in zip((a, *ka[1:]), (b, *kb[1:])):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_batched_cpu_attention_preserves_cached_mask_and_output(synthetic_block):
    reader, project = synthetic_block
    h = torch.linspace(0.1, 2, 2*6656).reshape(2, 6656)
    _, cache = reader.block_step(h, 0, project=project)
    seen = []

    def record(name, value):
        if name == 'attn_out-0':
            seen.append(value)

    a, ka = reader.block_step(h, 0, record, project=project, cache=cache)
    b, kb = reader.block_step(h, 0, record, project=project, cache=cache,
                              batched_cpu_attention=True)
    assert ka[0] == kb[0] == 4
    for x, y in zip((a, *ka[1:], seen[0]), (b, *kb[1:], seen[1])):
        torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-5)


def test_swa_ring_cache_clamping_at_window_boundary(synthetic_block):
    reader, project = synthetic_block
    h = torch.ones(1, 6656)
    # Simulate a cache of 2048 prior tokens on sliding layer (layer 0)
    fake_k = torch.zeros(2048, 2, 128)
    fake_v = torch.zeros(2048, 2, 128)
    cache_2048 = (2048, fake_k, fake_v)

    out, (next_pos, next_k, next_v) = reader.block_step(h, 0, project=project, cache=cache_2048)
    assert next_pos == 2049
    # SWA layer clamps cache at window size 2048
    assert next_k.shape == (2048, 2, 128)
    assert next_v.shape == (2048, 2, 128)
    assert torch.isfinite(out).all()

