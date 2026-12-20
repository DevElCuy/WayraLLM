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


def test_speculative_generation_with_drafter():
    model = MuseGGUFGeneration.__new__(MuseGGUFGeneration)
    model.position = 0
    model.cpu_prefix = 52
    model.cache = [(0, torch.zeros(0, 2, 128), torch.zeros(0, 2, 128))] * 52
    model.reader = SimpleNamespace(
        weight=lambda name, device, slice_=None: torch.zeros((1, 6656)),
        tensors={'output.weight': SimpleNamespace(name='output.weight')},
    )
    model.project = lambda tensor, h: torch.zeros((len(h), 100))

    class MockDrafter:
        def draft(self, taps, project_fn, output_weight, anchor_token, embed_fn, n_draft=3):
            # Propose candidate tokens [20, 30]
            return [20, 30]

    step_count = 0

    def mock_step(tokens, *, capture_taps=False, return_all=False):
        nonlocal step_count
        step_count += 1
        taps = {2: torch.zeros(1, 6656), 14: torch.zeros(1, 6656), 26: torch.zeros(1, 6656),
                38: torch.zeros(1, 6656), 50: torch.zeros(1, 6656)}
        if tuple(tokens) == (4, 7):
            # Prefill: return token 10
            logits = torch.zeros(1, 100)
            logits[0, 10] = 5.0
            return (logits, taps) if capture_taps else logits
        else:
            # Verification step: token 20 matches, token 30 rejected -> target chooses 35
            logits = torch.zeros(len(tokens), 100)
            logits[0, 20] = 5.0 # Accepted
            logits[1, 35] = 5.0 # Target wants 35, rejects 30
            model.position += len(tokens)
            return (logits, taps) if capture_taps else logits

    model.step = mock_step
    drafter = MockDrafter()
    tokens = list(model.generate([4, 7], 3, drafter=drafter, n_draft=2))
    assert tokens == [10, 20, 35]

