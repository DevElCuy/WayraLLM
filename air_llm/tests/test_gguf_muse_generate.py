from types import SimpleNamespace

import pytest
import torch

from airllm.gguf_muse_generate import MuseGGUFGeneration


def test_rejects_unverified_model_metadata_before_running():
    reader = SimpleNamespace(reader=SimpleNamespace(get_field=lambda name: None))
    with pytest.raises(ValueError, match='block_count'):
        MuseGGUFGeneration(reader, project=None)


def test_native_cpu_block_hook_is_dispatched():
    calls = []

    def mock_native_block(reader, h, i, cache):
        calls.append((i, cache))
        return h + 1.0, (cache or 0) + 1

    model = MuseGGUFGeneration.__new__(MuseGGUFGeneration)
    model.cpu_prefix = 52
    model.native_cpu_block = mock_native_block
    model.reader = SimpleNamespace(
        weight=lambda name, device, slice_=None: (torch.zeros((1, 6656)) if slice_ else torch.zeros(6656)),
        tensors={'output.weight': SimpleNamespace(name='output.weight')},
    )
    model.project = lambda tensor, h: torch.zeros((1, 202048))
    model.device = torch.device('cpu')
    model.reset()

    logits = model.step([10])
    assert len(calls) == 52
    assert calls[0] == (0, None)
    assert calls[1] == (1, None)
    assert model.cache[0] == 1
    assert model.cache[1] == 1
    assert logits.shape == (1, 202048)


def test_step_captures_pre_block_taps_for_all_tokens():
    """Taps must record inpL BEFORE each tapped block (matching llama.cpp res->t_layer_inp[il])."""
    def mock_native_block(reader, h, i, cache):
        # Each block adds 1.0 so after block i, h equals i + 1 (starting from 0.0).
        return h + 1.0, (len(h), torch.zeros(len(h), 2, 128), torch.zeros(len(h), 2, 128))

    model = MuseGGUFGeneration.__new__(MuseGGUFGeneration)
    model.cpu_prefix = 52
    model.native_cpu_block = mock_native_block
    model.reader = SimpleNamespace(
        weight=lambda name, device, slice_=None: (torch.zeros((1, 6656)) if slice_ else torch.ones(6656)),
        tensors={'output.weight': SimpleNamespace(name='output.weight')},
    )
    model.project = lambda tensor, h: torch.zeros((len(h), 202048))
    model.device = torch.device('cpu')
    model.reset()

    logits, taps = model.step([10, 11, 12], capture_taps=True, return_all=True)
    assert logits.shape == (3, 202048)
    assert set(taps.keys()) == {2, 14, 26, 38, 50}
    for layer_idx, tensor in taps.items():
        assert tensor.shape == (3, 6656)
        # Before block `layer_idx`, `layer_idx` blocks have each added +1.0.
        assert torch.allclose(tensor, torch.full((3, 6656), float(layer_idx)))


def test_greedy_generation_feeds_tokens_resets_and_stops_on_eos():
    model = MuseGGUFGeneration.__new__(MuseGGUFGeneration)
    model.position = 10
    steps = []

    def step(ids):
        steps.append((model.position, ids))
        model.position += len(ids)
        return torch.tensor([[0.0, 8.0, 1.0]] if len(steps) == 1 else [[0.0, 1.0, 8.0]])

    model.step = step
    assert list(model.generate([4, 7], 4, eos_ids=[2])) == [1, 2]
    assert steps == [(0, (4, 7)), (2, (1,))]
    assert model.position == 3
    with pytest.raises(ValueError, match='position budget'):
        list(model.generate([4, 7], 64))


def test_step_rejects_invalid_tokens_before_loading_weights():
    model = MuseGGUFGeneration.__new__(MuseGGUFGeneration)
    model.reset()
    with pytest.raises(ValueError, match='valid token IDs'):
        model.step([202048])
    assert model.position == 0
    assert model.cache == [None] * 52


def _make_deterministic_target(next_token_map):
    """Build a stateful mock MuseGGUFGeneration whose target prediction depends on full prefix."""
    model = MuseGGUFGeneration.__new__(MuseGGUFGeneration)
    model.cpu_prefix = 52
    model.device = torch.device('cpu')
    model.max_positions = 64
    model.reader = SimpleNamespace(
        weight=lambda name, device, slice_=None: torch.zeros((1, 6656)),
        tensors={'output.weight': SimpleNamespace(name='output.weight')},
    )
    model.project = lambda tensor, h: torch.zeros((len(h), 100))

    def step(tokens, *, capture_taps=False, return_all=False):
        ids = tuple(tokens)
        prev_pos = model.position
        # Track actual token history in cache[0]'s K tensor first coordinate so rollback is tested!
        if model.cache[0] is None:
            hist = []
            old_k = torch.zeros((0, 2, 128))
            old_v = torch.zeros((0, 2, 128))
        else:
            _, old_k, old_v = model.cache[0]
            hist = [int(x) for x in old_k[:, 0, 0].tolist()]

        logits_rows = []
        new_k_rows = []
        for idx, tok in enumerate(ids):
            hist.append(tok)
            pred = next_token_map.get(tuple(hist), (tok + 1) % 97)
            row = torch.zeros(1, 100)
            row[0, pred] = 5.0
            logits_rows.append(row)
            krow = torch.full((1, 2, 128), float(tok))
            new_k_rows.append(krow)

        k_cat = torch.cat([old_k] + new_k_rows, dim=0)
        v_cat = k_cat.clone()
        model.position = prev_pos + len(ids)
        model.cache = [(model.position, k_cat.clone(), v_cat.clone()) for _ in range(52)]

        all_logits = torch.cat(logits_rows, dim=0)
        out_logits = all_logits if return_all else all_logits[-1:]
        if capture_taps:
            taps = {l: torch.full((len(ids), 6656), float(l)) for l in (2, 14, 26, 38, 50)}
            return out_logits, taps
        return out_logits

    model.step = step
    model.reset()
    return model


@pytest.mark.parametrize(
    'proposals_seq',
    [
        # 1. Zero acceptance (every draft rejected)
        [[90, 91, 92], [93, 94, 95], [96, 90, 91], [92, 93, 94], [95, 96, 90], [91, 92, 93]],
        # 2. Partial acceptance (1 accepted, 2nd rejected)
        [[20, 99, 98], [40, 99, 98], [60, 99, 98]],
        # 3. Full acceptance + bonus token!
        [[20, 30, 40], [60, 70, 80]],
    ],
)
def test_speculative_exact_greedy_parity_and_kv_rollback(proposals_seq):
    # Target sequence after prompt (4, 7): 10, 20, 30, 40, 50, 60, 70, 80
    target_map = {
        (4, 7): 10,
        (4, 7, 10): 20,
        (4, 7, 10, 20): 30,
        (4, 7, 10, 20, 30): 40,
        (4, 7, 10, 20, 30, 40): 50,
        (4, 7, 10, 20, 30, 40, 50): 60,
        (4, 7, 10, 20, 30, 40, 50, 60): 70,
        (4, 7, 10, 20, 30, 40, 50, 60, 70): 80,
    }
    base_model = _make_deterministic_target(target_map)
    expected = list(base_model.generate([4, 7], 8, drafter=None))
    assert expected == [10, 20, 30, 40, 50, 60, 70, 80]

    class SequenceDrafter:
        block_size = 16

        def __init__(self):
            self.idx = 0
            self.injected_spans = []

        def reset(self):
            self.idx = 0
            self.injected_spans = []

        def inject_context(self, taps, start_pos):
            m = next(iter(taps.values())).shape[0]
            self.injected_spans.append((start_pos, m))

        def draft(self, taps, project_fn, output_weight, anchor_token, embed_fn, n_draft=3, **kwargs):
            props = proposals_seq[min(self.idx, len(proposals_seq) - 1)]
            self.idx += 1
            return props[:n_draft]

    spec_model = _make_deterministic_target(target_map)
    drafter = SequenceDrafter()
    stats = {}
    got = list(spec_model.generate([4, 7], 8, drafter=drafter, n_draft=3, stats=stats))
    assert got == expected
    # Verify injected spans are strictly contiguous with zero gaps or overlaps!
    cursor = 0
    for start_pos, m in drafter.injected_spans:
        assert start_pos == cursor
        cursor += m


def test_swa_boundary_rollback_restores_evicted_prefix():
    """Verify _rollback_kv restores evicted sliding-window rows cleanly across 2048."""
    model = MuseGGUFGeneration.__new__(MuseGGUFGeneration)
    # Build cache at position 2046 (sliding layers have 2046 entries: positions 0..2045)
    pos_vals = torch.arange(2046, dtype=torch.float32)[:, None, None].expand(2046, 2, 128).clone()
    model.cache = [(2046, pos_vals.clone(), pos_vals.clone()) for _ in range(52)]
    model.position = 2046

    # Simulate verify batch of length 4 (positions 2046..2049): sliding layers evict 2 oldest rows (0, 1)
    swa_saved = {}
    for l in range(52):
        if l % 4 != 3:
            old_pos, old_k, old_v = model.cache[l]
            evict = old_pos + 4 - 2048
            swa_saved[l] = (old_k[:evict].clone(), old_v[:evict].clone())

    new_vals = torch.arange(2046, 2050, dtype=torch.float32)[:, None, None].expand(4, 2, 128).clone()
    for l in range(52):
        _, ok, ov = model.cache[l]
        k = torch.cat((ok, new_vals), dim=0)
        v = torch.cat((ov, new_vals), dim=0)
        if l % 4 != 3:
            k, v = k[-2048:].clone(), v[-2048:].clone()
        model.cache[l] = (2050, k, v)
    model.position = 2050

    # Suppose only anchor (n_commit=1) is kept, 3 draft tokens discarded -> target pos = 2047 (positions 0..2046)
    model._rollback_kv(prev_pos=2046, n_commit=1, n_discarded=3, swa_saved=swa_saved)
    assert model.position == 2047
    # Sliding layer 0 must have exact positions 0..2046 (len 2047)
    p0, k0, _ = model.cache[0]
    assert p0 == 2047 and k0.shape[0] == 2047
    assert torch.equal(k0[:, 0, 0], torch.arange(2047, dtype=torch.float32))
    # Full layer 3 must also have exact positions 0..2046 (len 2047)
    p3, k3, _ = model.cache[3]
    assert p3 == 2047 and k3.shape[0] == 2047
    assert torch.equal(k3[:, 0, 0], torch.arange(2047, dtype=torch.float32))
