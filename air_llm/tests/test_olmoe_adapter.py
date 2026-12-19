import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from airllm.airllm_olmoe import AirLLMOlmoe, OlmoeStreamedExperts, _EXPERT_PROJECTIONS
from airllm.auto_model import AutoModel
from airllm.expert_slot_cache import ExpertHostBank


def _config():
    return types.SimpleNamespace(
        hidden_size=4,
        intermediate_size=3,
        num_experts=3,
        hidden_act="silu",
    )


class TestOlmoeStreamedExperts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.experts = OlmoeStreamedExperts(_config()).to_empty(device="cpu")
        with torch.no_grad():
            for parameter in self.experts.parameters():
                parameter.uniform_(-0.25, 0.25)

    def test_numeric_child_keys_match_published_checkpoint(self):
        self.assertEqual(
            set(self.experts.state_dict()),
            {
                f"{expert}.{projection}"
                for expert in range(3)
                for projection in _EXPERT_PROJECTIONS
            },
        )

    def test_output_matches_packed_bank_equations(self):
        hidden = torch.randn(5, 4)
        top_k_index = torch.tensor([[0, 2], [1, 0], [2, 1], [0, 1], [2, 0]])
        top_k_weights = torch.softmax(torch.randn(5, 2), dim=-1)

        actual = self.experts(hidden, top_k_index, top_k_weights)

        gate_up = torch.stack([
            torch.cat((self.experts[idx].gate_proj.weight, self.experts[idx].up_proj.weight), dim=0)
            for idx in range(3)
        ])
        down = torch.stack([self.experts[idx].down_proj.weight for idx in range(3)])
        expected = torch.zeros_like(hidden)
        expert_mask = F.one_hot(top_k_index, num_classes=3).permute(2, 1, 0)
        for expert_idx in range(3):
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current = hidden[token_idx]
            gate, up = F.linear(current, gate_up[expert_idx]).chunk(2, dim=-1)
            current = F.linear(F.silu(gate) * up, down[expert_idx])
            current = current * top_k_weights[token_idx, top_k_pos, None]
            expected.index_add_(0, token_idx, current)

        torch.testing.assert_close(actual, expected)

    def test_slot_runtime_uses_projection_order_without_calling_expert_modules(self):
        class FakeSlotRuntime:
            def __init__(self, experts):
                self.experts = experts
                self.calls = []

            def execute(self, layer_idx, expert_indices, *, admit, callback):
                self.calls.append((layer_idx, tuple(expert_indices), admit))
                for expert_idx in expert_indices:
                    expert = self.experts[expert_idx]
                    callback(expert_idx, (
                        expert.gate_proj.weight,
                        expert.up_proj.weight,
                        expert.down_proj.weight,
                    ))

        hidden = torch.randn(1, 4)
        indices = torch.tensor([[2, 0]])  # router order != accumulation order
        weights = torch.tensor([[0.4, 0.6]])
        expected = self.experts(hidden, indices, weights)

        calls = [0, 0, 0]
        hooks = [
            self.experts[idx].register_forward_hook(
                lambda _module, _args, _out, expert_idx=idx: calls.__setitem__(
                    expert_idx, calls[expert_idx] + 1
                )
            )
            for idx in range(3)
        ]
        runtime = FakeSlotRuntime(self.experts)
        self.experts._airllm_slot_runtime = runtime
        self.experts._airllm_layer_idx = 4
        try:
            actual = self.experts(hidden, indices, weights)
        finally:
            for hook in hooks:
                hook.remove()

        torch.testing.assert_close(actual, expected)
        self.assertEqual(calls, [0, 0, 0])
        self.assertEqual(runtime.calls, [(4, (0, 2), True)])

        self.experts._airllm_slot_runtime = None
        multi = hidden.repeat(2, 1)
        multi_ids = torch.tensor([[2, 0], [0, 1]])
        multi_weights = weights.repeat(2, 1)
        expected_multi = self.experts(multi, multi_ids, multi_weights)
        self.experts._airllm_slot_runtime = runtime
        torch.testing.assert_close(self.experts(multi, multi_ids, multi_weights), expected_multi)
        self.assertEqual(runtime.calls[-1], (4, (0, 1, 2), False))

    def test_automodel_selects_olmoe_adapter(self):
        config = types.SimpleNamespace(architectures=["OlmoeForCausalLM"])
        with patch("airllm.auto_model.AutoConfig.from_pretrained", return_value=config):
            module, class_name = AutoModel.get_module_class("unused")
        self.assertEqual(module, "airllm")
        self.assertEqual(class_name, "AirLLMOlmoe")

    def test_nf4_requires_slot_backend_before_checkpoint_access(self):
        with self.assertRaisesRegex(ValueError, "requires expert_cache_backend='slot'"):
            AirLLMOlmoe("unused", expert_cache_format="nf4")

    def test_slot_backend_is_rejected_on_cpu_before_checkpoint_access(self):
        with self.assertRaisesRegex(ValueError, "requires a CUDA-compatible device"):
            AirLLMOlmoe("unused", device="cpu", expert_cache_backend="slot", expert_cache_gb=1.0)


class TestOlmoeProjectionBank(unittest.TestCase):
    def test_bank_accepts_gate_up_down_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tensors = {}
            for expert in range(2):
                prefix = f"model.layers.0.mlp.experts.{expert}"
                tensors[f"{prefix}.gate_proj.weight"] = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4) + expert
                tensors[f"{prefix}.up_proj.weight"] = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4) + expert + 2
                tensors[f"{prefix}.down_proj.weight"] = torch.arange(12, dtype=torch.bfloat16).reshape(4, 3) + expert + 4
            save_file(tensors, root / "model.layers.0.safetensors")
            keys = {
                0: {
                    expert: [f"model.layers.0.mlp.experts.{expert}.{name}" for name in _EXPERT_PROJECTIONS]
                    for expert in range(2)
                }
            }
            prefixes = {(0, expert): f"model.layers.0.mlp.experts.{expert}" for expert in range(2)}
            bank = ExpertHostBank(
                root, ["model.layers.0"], keys, prefixes, torch.float16, _EXPERT_PROJECTIONS,
            )
            self.assertEqual(bank.projection_names, _EXPERT_PROJECTIONS)
            actual = bank.tensors((0, 1))
            for name, tensor in zip(_EXPERT_PROJECTIONS, actual):
                torch.testing.assert_close(
                    tensor, tensors[f"model.layers.0.mlp.experts.1.{name}"].to(torch.float16),
                )


if __name__ == "__main__":
    unittest.main()
