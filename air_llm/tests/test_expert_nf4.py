import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from airllm.expert_nf4 import NF4ExpertWeights
from airllm.expert_slot_cache import ExpertHostBank, ExpertSlotRuntime


@unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA or ROCm')
class TestNF4ExpertWeights(unittest.TestCase):
    def setUp(self):
        self.device = torch.device('cuda:0')
        try:
            self.codec = NF4ExpertWeights(self.device, torch.float16)
        except (ImportError, RuntimeError) as exc:
            self.skipTest(str(exc))

    def test_incompatible_width_rejected(self):
        with self.assertRaisesRegex(ValueError, 'divisible by the block size'):
            self.codec.storage_specs(((64, 32), (64, 32), (32, 64)))

    def test_per_projection_blocksizes_pack_with_their_own_scale_slices(self):
        codec = NF4ExpertWeights(self.device, torch.float16, blocksizes=(64, 64, 32))
        shapes = ((64, 128), (64, 128), (128, 64))
        specs = codec.storage_specs(shapes)
        self.assertEqual(codec.blocksizes, (64, 64, 32))
        # gate/up at 64 add 128 scales each; down at 32 adds 256.
        self.assertEqual(codec.expert_bytes, (64 * 128 * 3) // 2 + 4 * (128 + 128 + 256))
        packed = torch.zeros(specs['packed'][0], dtype=specs['packed'][1])
        absmax = torch.zeros(specs['absmax'][0], dtype=specs['absmax'][1])
        gen = torch.Generator().manual_seed(7)
        weights = [torch.randn(shape, generator=gen, dtype=torch.float16) * 0.05 for shape in shapes]
        for index, weight in enumerate(weights):
            codec.encode(index, weight, packed, absmax)
        x = torch.randn(1, 128, generator=gen, dtype=torch.float16).to(self.device)
        slot = (packed.to(self.device), absmax.to(self.device))
        with patch.object(codec.bnb, 'dequantize_nf4', side_effect=AssertionError):
            out = codec.gated_mlp(x, slot, F.silu)
        refs = [codec.bnb.dequantize_nf4(*codec.bnb.quantize_nf4(w.to(self.device),
                                                                 blocksize=bs))
                for w, bs in zip(weights, (64, 64, 32))]
        expected = F.linear(F.silu(F.linear(x, refs[0])) * F.linear(x, refs[1]), refs[2])
        torch.testing.assert_close(out, expected, rtol=0.01, atol=0.001)

    def test_packed_slot_decode_and_prefill_match_dequantized_weights(self):
        names = ('gate_proj.weight', 'up_proj.weight', 'down_proj.weight')
        layer = 'model.layers.0'
        prefixes = {(0, i): f'{layer}.mlp.experts.{i}' for i in range(2)}
        keys = {0: {i: [f'{prefixes[0, i]}.{name}' for name in names] for i in range(2)}}
        gen = torch.Generator().manual_seed(123)
        tensors = {key: torch.randn(shape, dtype=torch.float16, generator=gen) * 0.05
                   for i in range(2)
                   for key, shape in zip(keys[0][i], ((64, 128), (64, 128), (128, 64)))}
        with tempfile.TemporaryDirectory() as tmp:
            save_file(tensors, Path(tmp) / f'{layer}.safetensors')
            bank = ExpertHostBank(tmp, [layer], keys, prefixes, torch.float16, names,
                                  weight_codec=self.codec)
        packed, scales = bank.tensors((0, 0))
        self.assertEqual((packed.dtype, scales.dtype), (torch.uint8, torch.float32))
        self.assertEqual(bank.expert_bytes, (64 * 128 * 3) * 9 // 16)
        self.assertEqual(bank.nbytes, bank.expert_bytes * 2)
        runtime = ExpertSlotRuntime(bank, bank.expert_bytes, self.device)
        self.addCleanup(runtime.close)
        refs = {}
        for i in range(2):
            refs[i] = []
            for key in keys[0][i]:
                weight = tensors[key].to(self.device)
                q, state = self.codec.bnb.quantize_nf4(weight, blocksize=64)
                refs[i].append(self.codec.bnb.dequantize_nf4(q, state))

        def check(n, admit, indices):
            x = torch.randn(n, 128, generator=gen).to(device=self.device, dtype=torch.float16)
            outputs = {}

            def callback(expert, slot):
                outputs[expert] = self.codec.gated_mlp(x, slot, F.silu)

            if n == 1:
                with patch.object(self.codec.bnb, 'dequantize_nf4', side_effect=AssertionError):
                    runtime.execute(0, indices, admit=admit, callback=callback)
            else:
                runtime.execute(0, indices, admit=admit, callback=callback)
            for expert in indices:
                gate, up, down = refs[expert]
                ref = F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)
                torch.testing.assert_close(outputs[expert], ref, rtol=0.01, atol=0.001)

        check(3, False, (0, 1))   # prefill uses scratch, no cache insertions
        self.assertEqual(runtime.lru.resident_count, 0)
        check(1, True, (0,))
        check(1, True, (0,))      # cache hit
        check(1, True, (1,))      # forced eviction from the single slot
        stats = runtime.stats()
        self.assertEqual(stats['weight_format'], 'nf4')
        self.assertEqual(stats['hits'], 1)
        self.assertEqual(stats['evictions'], 1)
        self.assertEqual(stats['h2d_bytes'], 4 * bank.expert_bytes)
