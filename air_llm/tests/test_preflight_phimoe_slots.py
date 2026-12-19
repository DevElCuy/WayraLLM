import importlib.util
from pathlib import Path
import unittest


spec = importlib.util.spec_from_file_location(
    "preflight_phimoe_slots",
    Path(__file__).resolve().parents[1] / "examples" / "preflight_phimoe_slots.py",
)
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)


class TestPhiMoESlotPreflight(unittest.TestCase):
    def setUp(self):
        self.config = dict(model_type="phimoe", torch_dtype="bfloat16", num_hidden_layers=32,
                           num_local_experts=16, hidden_size=4096, intermediate_size=6400)
        self.index = {
            "metadata": {"total_size": 83746306688},
            "weight_map": {
                f"model.layers.{layer}.block_sparse_moe.experts.{expert}.w{projection}.weight": "shard"
                for layer in range(32) for expert in range(16) for projection in (1, 2, 3)
            },
        }

    def estimate(self, cache_mib, free_mib=4080, weight_format='native'):
        return preflight.estimate(
            self.config, self.index, cache_bytes=cache_mib * preflight.MIB,
            vram_total_bytes=4080 * preflight.MIB, vram_free_bytes=free_mib * preflight.MIB,
            expert_cache_format=weight_format,
        )

    def test_documented_budget_fails_even_with_all_vram_free(self):
        result = self.estimate(768)
        self.assertEqual(result["gpu_slots"], 5)
        self.assertEqual(result["eager_host_expert_bytes"], 75 * preflight.GIB)
        self.assertFalse(result["gpu_startup_budget_passes_estimate"])

    def test_one_slot_requires_nearly_all_free_vram(self):
        self.assertTrue(self.estimate(150)["gpu_startup_budget_passes_estimate"])
        self.assertFalse(self.estimate(150, free_mib=4028)["gpu_startup_budget_passes_estimate"])

    def test_nf4_sizes_slots_and_host_bank_but_not_dense_or_disk(self):
        native = self.estimate(150)
        result = self.estimate(380, free_mib=4046, weight_format='nf4')
        self.assertEqual(result['gpu_slots'], 9)
        self.assertTrue(result['gpu_startup_budget_passes_estimate'])
        self.assertEqual(result['expert_bytes'], native['expert_bytes'] * 9 // 32)
        self.assertEqual(result['eager_host_expert_bytes'], native['eager_host_expert_bytes'] * 9 // 32)
        self.assertEqual(result['nf4_blocksizes'], (64, 64, 64))
        for name in ('dense_bytes_estimate', 'original_plus_splits_payload_estimate_bytes'):
            self.assertEqual(result[name], native[name])

        # Explicit (64, 64, 32) allocates additional scale bytes for down_proj
        custom = preflight.estimate(
            self.config, self.index, cache_bytes=380 * preflight.MIB,
            vram_total_bytes=4080 * preflight.MIB, vram_free_bytes=4046 * preflight.MIB,
            expert_cache_format='nf4', expert_cache_blocksizes=(64, 64, 32),
        )
        self.assertEqual(custom['nf4_blocksizes'], (64, 64, 32))
        self.assertGreater(custom['expert_bytes'], result['expert_bytes'])

    def test_subslot_budget_and_invalid_layout(self):
        with self.assertRaisesRegex(ValueError, "fit one expert"):
            self.estimate(149)
        self.index["weight_map"].popitem()
        with self.assertRaisesRegex(ValueError, "numbered PhiMoE expert layout"):
            self.estimate(150)
