"""OLMoE adapter exposing checkpoint experts as independently streamable modules."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers.activations import ACT2FN

from .airllm_base import AirLLMBaseModel
from .utils import clean_memory, default_device, layer_tensor_names


_EXPERT_PROJECTIONS = ("gate_proj.weight", "up_proj.weight", "down_proj.weight")


def _expert_count(config) -> int:
    count = getattr(config, "num_experts", None)
    if count is None:
        count = getattr(config, "num_local_experts", None)
    if not count:
        raise ValueError("OLMoE config is missing num_experts")
    return int(count)


class OlmoeStreamedExpert(nn.Module):
    """Checkpoint-compatible OLMoE gated MLP allocated entirely on ``meta``."""

    def __init__(self, config):
        super().__init__()
        hidden = config.hidden_size
        intermediate = config.intermediate_size
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False, device="meta")
        self.up_proj = nn.Linear(hidden, intermediate, bias=False, device="meta")
        self.down_proj = nn.Linear(intermediate, hidden, bias=False, device="meta")
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states):
        return self.down_proj(self.act_fn(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class OlmoeStreamedExperts(nn.Module):
    """Indexed expert collection with Transformers' packed-bank calling convention.

    Numeric child names produce state-dict paths such as
    ``mlp.experts.3.gate_proj.weight``, matching the published OLMoE checkpoint.
    """

    def __init__(self, config):
        super().__init__()
        self.num_experts = _expert_count(config)
        self._airllm_slot_runtime = None
        self._airllm_layer_idx = None
        self._airllm_weight_codec = None
        for expert_idx in range(self.num_experts):
            self.add_module(str(expert_idx), OlmoeStreamedExpert(config))

    def __len__(self):
        return self.num_experts

    def __getitem__(self, expert_idx):
        return self._modules[str(int(expert_idx))]

    def _slot_mlp(self, hidden_states, expert_idx, weights):
        act = self[expert_idx].act_fn
        if self._airllm_weight_codec is not None:
            return self._airllm_weight_codec.gated_mlp(hidden_states, weights, act)
        gate, up, down = weights
        return F.linear(act(F.linear(hidden_states, gate)) * F.linear(hidden_states, up), down)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        runtime = self._airllm_slot_runtime
        if runtime is not None and hidden_states.shape[0] == 1:
            # The router returns unique IDs per token. Read them back once: no one-hot mask,
            # per-expert dynamic where(), or gather/scatter is needed for a single token.
            positions = {expert: pos for pos, expert in enumerate(top_k_index[0].tolist())}

            def execute_decode(expert_idx, weights):
                output = self._slot_mlp(hidden_states, expert_idx, weights)
                weighted = output * top_k_weights[0, positions[expert_idx]]
                final_hidden_states.add_(weighted.to(final_hidden_states.dtype))

            # Match the original ascending-ID accumulation order and LRU access order.
            runtime.execute(self._airllm_layer_idx, sorted(positions), admit=True, callback=execute_decode)
            return final_hidden_states

        # Group routes with one counts readback per layer, rather than a dynamic GPU where()
        # (and synchronization) for every expert. Flatten in [top-k, token] order to preserve
        # the previous dispatch's input row order within each expert.
        flat_ids = top_k_index.T.reshape(-1)
        order = flat_ids.argsort(stable=True)
        counts = flat_ids.new_zeros(self.num_experts).scatter_add_(
            0, flat_ids, torch.ones_like(flat_ids),
        ).tolist()
        token_indices = order.remainder(hidden_states.shape[0])
        route_scores = top_k_weights.T.reshape(-1).index_select(0, order).unsqueeze(-1)
        groups = {}
        start = 0
        for expert, count in enumerate(counts):
            if count:
                groups[expert] = slice(start, start + count)
                start += count

        def execute_group(expert, weights=None):
            rows = groups[expert]
            tokens = token_indices[rows]
            inputs = hidden_states.index_select(0, tokens)
            output = self[expert](inputs) if weights is None else self._slot_mlp(inputs, expert, weights)
            final_hidden_states.index_add_(0, tokens, (output * route_scores[rows]).to(final_hidden_states.dtype))

        if runtime is None:
            for expert in groups:
                execute_group(expert)
        else:
            # Multi-token forwards use scratch slots without evicting decode experts.
            runtime.execute(self._airllm_layer_idx, groups, admit=False, callback=execute_group)
        return final_hidden_states


class AirLLMOlmoe(AirLLMBaseModel):
    """AirLLM adapter for ``OlmoeForCausalLM`` checkpoints.

    Transformers packs each layer's experts into ``gate_up_proj`` and ``down_proj``. The published
    checkpoint still stores numbered ``gate_proj`` / ``up_proj`` / ``down_proj`` tensors. This
    adapter restores that layout so each routed expert can be loaded on its own, and optionally
    keeps a fixed GPU slot cache in front of a pageable host bank.

    Attention, routing, KV cache, and generation stay with Transformers.
    """

    def __init__(self, model_local_path_or_repo_id, device=None, *args,
                 expert_cache_backend="none", expert_cache_gb=0.0, expert_cache_format="native",
                 **kwargs):
        """Opt into slots with a GiB budget; ``expert_cache_format='nf4'`` packs experts only."""
        if expert_cache_backend not in ("none", "slot"):
            raise ValueError("expert_cache_backend must be 'none' or 'slot'")
        if expert_cache_format not in ("native", "nf4"):
            raise ValueError("expert_cache_format must be 'native' or 'nf4'")
        if expert_cache_format != "native" and expert_cache_backend != "slot":
            raise ValueError("expert_cache_format='nf4' requires expert_cache_backend='slot'")
        self._expert_cache_format = expert_cache_format
        try:
            budget_bytes = float(expert_cache_gb) * 1024 ** 3
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("expert_cache_gb must be finite and non-negative") from exc
        if not math.isfinite(budget_bytes) or budget_bytes < 0:
            raise ValueError("expert_cache_gb must be finite and non-negative")
        self._expert_slot_runtime = None
        self._slot_budget_bytes = int(budget_bytes)
        if expert_cache_backend == "none" and budget_bytes:
            raise ValueError("expert_cache_gb requires expert_cache_backend='slot'")
        if expert_cache_backend == "slot":
            if not self._slot_budget_bytes:
                raise ValueError("expert_cache_backend='slot' requires expert_cache_gb > 0")
            device = default_device() if device is None else device
            if torch.device(device).type != "cuda" or not torch.cuda.is_available():
                raise ValueError("slot backend requires a CUDA-compatible device (CUDA or ROCm)")
            if kwargs.get("compression") is not None:
                raise ValueError("slot backend does not support compressed shards")
            if not kwargs.get("install_hooks", True):
                raise ValueError("slot backend requires install_hooks=True")
        super().__init__(model_local_path_or_repo_id, device, *args, **kwargs)

    def set_layer_names_dict(self):
        self.layer_names_dict = {
            "embed": "model.embed_tokens",
            "layer_prefix": "model.layers",
            "norm": "model.norm",
            "lm_head": "lm_head",
            "expert_prefix": "mlp.experts",
            "expert_projections": _EXPERT_PROJECTIONS,
        }

    def _install_expert_backend(self):
        if not self._slot_budget_bytes:
            return False
        from .expert_slot_cache import install_phimoe_slots

        weight_codec = None
        if self._expert_cache_format == "nf4":
            from .expert_nf4 import NF4ExpertWeights

            weight_codec = NF4ExpertWeights(self.device, self.running_dtype)
        self._setup_expert_streaming(install_hooks=False)
        self._expert_slot_runtime = install_phimoe_slots(
            self, self._slot_budget_bytes, weight_codec=weight_codec,
        )
        if self._executor is not None:
            self._executor.shutdown()
            self._executor = None
        self.prefetching = False
        return True

    def get_expert_cache_stats(self):
        runtime = self._expert_slot_runtime
        return runtime.stats() if runtime is not None else {"enabled": False, "backend": "none"}

    def reset_expert_cache_stats(self):
        if self._expert_slot_runtime is not None:
            self._expert_slot_runtime.reset_stats()

    def clear_expert_cache(self):
        if self._expert_slot_runtime is not None:
            self._expert_slot_runtime.clear()
        clean_memory()

    def init_model(self):
        if getattr(self, "_slot_budget_bytes", 0):
            if self.compression is not None:
                raise ValueError("slot backend does not support compressed shards")
            if getattr(self.config, "quantization_config", None) is not None:
                raise ValueError("slot backend does not support pre-quantized checkpoints")
        super().init_model()
        try:
            keys = layer_tensor_names(self.checkpoint_path, "model.layers.0")
        except FileNotFoundError:
            keys = ()
        if any(key.endswith(".experts.gate_up_proj") for key in keys):
            if getattr(self, "_slot_budget_bytes", 0):
                raise ValueError("slot backend requires separate checkpoint experts, not packed tensors")
            return
        for layer in self.model.model.layers:
            packed = layer.mlp.experts
            if self._is_checkpoint_indexed(packed):
                if getattr(self, "_slot_budget_bytes", 0):
                    raise ValueError("slot backend requires the Transformers 5 OLMoE expert dispatch")
                continue
            if not (hasattr(packed, "gate_up_proj") and hasattr(packed, "down_proj")):
                raise RuntimeError(
                    f"Unsupported OLMoE expert representation: {type(packed).__name__}"
                )
            self.config._experts_implementation = "eager"
            replacement = OlmoeStreamedExperts(self.config)
            replacement.train(packed.training)
            layer.mlp.experts = replacement

    @staticmethod
    def _is_checkpoint_indexed(experts):
        try:
            first = experts[0]
        except (KeyError, TypeError, IndexError):
            return False
        return all(hasattr(first, name) for name in ("gate_proj", "up_proj", "down_proj"))
