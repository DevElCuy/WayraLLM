"""Parity test for the opt-in O_DIRECT layer loader.

``load_layer(..., direct_io=True)`` must return exactly the tensors the default loader returns:
same keys, same dtypes, same shapes, same bytes. The loader reads a shard with O_DIRECT into one
pinned buffer and exposes tensors as views over it, so the main risks are an offset mistake in the
safetensors header handling and a lost dtype. Both are checked here on a shard whose data section
is deliberately not 512-byte aligned, since that is the case the unaligned-tail path exists for.
"""

import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

_AIRLLM_DIR = Path(__file__).resolve().parents[1] / 'airllm'

if 'airllm' not in sys.modules:
    _pkg = types.ModuleType('airllm')
    _pkg.__path__ = [str(_AIRLLM_DIR)]
    sys.modules['airllm'] = _pkg

from airllm.utils import load_layer


def _build_shard(directory, layer_name, seed=0):
    generator = torch.Generator().manual_seed(seed)
    state_dict = {
        'self_attn.q_proj.weight': torch.randn(64, 64, generator=generator, dtype=torch.bfloat16),
        'self_attn.k_proj.weight': torch.randn(16, 64, generator=generator, dtype=torch.bfloat16),
        'self_attn.v_proj.weight': torch.randn(16, 64, generator=generator, dtype=torch.bfloat16),
        'self_attn.o_proj.weight': torch.randn(64, 64, generator=generator, dtype=torch.bfloat16),
        'mlp.gate_proj.weight': torch.randn(128, 64, generator=generator, dtype=torch.bfloat16),
        'mlp.up_proj.weight': torch.randn(128, 64, generator=generator, dtype=torch.bfloat16),
        'mlp.down_proj.weight': torch.randn(64, 128, generator=generator, dtype=torch.bfloat16),
        'input_layernorm.weight': torch.randn(64, generator=generator, dtype=torch.float32),
    }
    save_file(state_dict, str(Path(directory) / (layer_name + '.safetensors')))
    return state_dict


class DirectIOLoaderParityTest(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.directory = self._tmp.name
        self.layer_name = 'model.layers.0'
        self.expected = _build_shard(self.directory, self.layer_name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_matches_default_loader_bitwise(self):
        default = load_layer(self.directory, self.layer_name)
        direct = load_layer(self.directory, self.layer_name, direct_io=True)

        self.assertEqual(set(default), set(direct))
        for name, reference in default.items():
            candidate = direct[name]
            self.assertEqual(reference.dtype, candidate.dtype, name)
            self.assertEqual(reference.shape, candidate.shape, name)
            self.assertTrue(torch.equal(reference, candidate), name)

    def test_values_match_saved_checkpoint(self):
        direct = load_layer(self.directory, self.layer_name, direct_io=True)
        for name, reference in self.expected.items():
            self.assertTrue(torch.equal(reference, direct[name]), name)

    def test_single_worker_matches(self):
        from airllm.utils import _load_layer_direct_pinned
        path = Path(self.directory) / (self.layer_name + '.safetensors')
        default = load_layer(self.directory, self.layer_name)
        single = _load_layer_direct_pinned(path, workers=1)
        for name, reference in default.items():
            self.assertTrue(torch.equal(reference, single[name]), name)


if __name__ == '__main__':
    unittest.main()
