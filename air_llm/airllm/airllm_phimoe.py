"""PhiMoE adapter exposing checkpoint experts as independently streamable modules."""

from __future__ import annotations

import math

import torch
from torch import nn
from transformers.activations import ACT2FN

from .airllm_base import AirLLMBaseModel
from .expert_dispatch import GatedExpertDispatch
from .utils import clean_memory, default_device, layer_tensor_names


class PhiMoEStreamedExpert(nn.Module):
    """Checkpoint-compatible PhiMoE gated MLP allocated entirely on ``meta``."""

    def __init__(self, config):
        super().__init__()
        hidden = config.hidden_size
        intermediate = config.intermediate_size
        self.w1 = nn.Linear(hidden, intermediate, bias=False, device='meta')
        self.w2 = nn.Linear(intermediate, hidden, bias=False, device='meta')
        self.w3 = nn.Linear(hidden, intermediate, bias=False, device='meta')
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states):
        return self.w2(self.act_fn(self.w1(hidden_states)) * self.w3(hidden_states))


class PhiMoEStreamedExperts(GatedExpertDispatch):
    """Preserve the numbered checkpoint keys and legacy native slot order."""

    native_weight_order = (0, 2, 1)  # w1=gate, w3=up, w2=down

    def __init__(self, config):
        super().__init__(config.num_local_experts, lambda: PhiMoEStreamedExpert(config))


class AirLLMPhiMoE(AirLLMBaseModel):
    """AirLLM adapter for ``PhiMoEForCausalLM`` checkpoints.

    Current Transformers packs every layer's experts into two bank parameters. AirLLM instead
    needs the checkpoint's original per-expert module layout so each routed expert can be loaded
    independently. Attention, routing, KV caching, and generation remain owned by Transformers.
    """

    def __init__(self, model_local_path_or_repo_id, device=None, *args,
                 expert_cache_backend='none', expert_cache_gb=0.0, expert_cache_format='native',
                 expert_cache_blocksizes=None, quantize_dense_attn_nf4=False, **kwargs):
        """Opt into slots with a GiB budget; ``expert_cache_format='nf4'`` packs experts only.

        ``expert_cache_blocksizes`` optionally sets NF4 block sizes for (gate, up, down), or one
        integer for all three. ``quantize_dense_attn_nf4=True`` quantizes dense attention projections
        (q, k, v, o) to NF4 upon layer transfer, speeding up decode attention by >20x.
        """
        self.quantize_dense_attn_nf4 = quantize_dense_attn_nf4
        if expert_cache_backend not in ('none', 'slot'):
            raise ValueError("expert_cache_backend must be 'none' or 'slot'")
        if expert_cache_format not in ('native', 'nf4'):
            raise ValueError("expert_cache_format must be 'native' or 'nf4'")
        if expert_cache_format != 'native' and expert_cache_backend != 'slot':
            raise ValueError("expert_cache_format='nf4' requires expert_cache_backend='slot'")
        if expert_cache_blocksizes is not None and expert_cache_format != 'nf4':
            raise ValueError("expert_cache_blocksizes requires expert_cache_format='nf4'")
        self._expert_cache_format = expert_cache_format
        # Full 32-layer PhiMoE perplexity (8192 wikitext tokens) does not reproduce OLMoE's gain
        # from a smaller down_proj block: all-64 was best (7.368, +0.63% over BF16) and 64/64/32
        # was worst (7.411, +1.22%), though the pair is not significant at n=16. Keep 64 everywhere.
        if expert_cache_format == 'nf4' and expert_cache_blocksizes is None:
            expert_cache_blocksizes = (64, 64, 64)
        self._expert_cache_blocksizes = expert_cache_blocksizes
        try:
            budget_bytes = float(expert_cache_gb) * 1024 ** 3
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('expert_cache_gb must be finite and non-negative') from exc
        if not math.isfinite(budget_bytes) or budget_bytes < 0:
            raise ValueError('expert_cache_gb must be finite and non-negative')
        self._expert_slot_runtime = None
        self._slot_budget_bytes = int(budget_bytes)
        if expert_cache_backend == 'none' and budget_bytes:
            raise ValueError("expert_cache_gb requires expert_cache_backend='slot'")
        if expert_cache_backend == 'slot':
            if not self._slot_budget_bytes:
                raise ValueError("expert_cache_backend='slot' requires expert_cache_gb > 0")
            device = default_device() if device is None else device
            if torch.device(device).type != 'cuda' or not torch.cuda.is_available():
                raise ValueError('slot backend requires a CUDA-compatible device (CUDA or ROCm)')
            if kwargs.get('compression') is not None:
                raise ValueError('slot backend does not support compressed shards')
            if not kwargs.get('install_hooks', True):
                raise ValueError('slot backend requires install_hooks=True')
        super().__init__(model_local_path_or_repo_id, device, *args, **kwargs)

    def set_layer_names_dict(self):
        self.layer_names_dict = {
            'embed': 'model.embed_tokens',
            'layer_prefix': 'model.layers',
            'norm': 'model.norm',
            'lm_head': 'lm_head',
            'expert_prefix': 'block_sparse_moe.experts',
            # The codec expects gate/up/down; retain the old native order for existing callers.
            'expert_projections': (('w1.weight', 'w3.weight', 'w2.weight')
                                   if self._expert_cache_format == 'nf4'
                                   else ('w1.weight', 'w2.weight', 'w3.weight')),
        }

    def _install_expert_backend(self):
        if not self._slot_budget_bytes:
            return False
        from .expert_slot_cache import install_phimoe_slots

        codec = None
        if self._expert_cache_format == 'nf4':
            from .expert_nf4 import NF4ExpertWeights

            codec = NF4ExpertWeights(self.device, self.running_dtype,
                                     blocksizes=self._expert_cache_blocksizes)
        self._setup_expert_streaming(install_hooks=False)
        self._expert_slot_runtime = install_phimoe_slots(
            self, self._slot_budget_bytes, weight_codec=codec,
        )
        if self._executor is not None:
            self._executor.shutdown()
            self._executor = None
        self.prefetching = False
        return True

    def get_expert_cache_stats(self):
        runtime = self._expert_slot_runtime
        return runtime.stats() if runtime is not None else {'enabled': False, 'backend': 'none'}

    def reset_expert_cache_stats(self):
        if self._expert_slot_runtime is not None:
            self._expert_slot_runtime.reset_stats()

    def clear_expert_cache(self):
        if self._expert_slot_runtime is not None:
            self._expert_slot_runtime.clear()
        clean_memory()

    def init_model(self):
        if getattr(self, '_slot_budget_bytes', 0):
            if self.compression is not None:
                raise ValueError('slot backend does not support compressed shards')
            if getattr(self.config, 'quantization_config', None) is not None:
                raise ValueError('slot backend does not support pre-quantized checkpoints')
        super().init_model()
        # A checkpoint saved in Transformers' native packed layout already works with the ordinary
        # whole-layer streamer. Only adapt the published, numbered-expert layout.
        try:
            keys = layer_tensor_names(self.checkpoint_path, 'model.layers.0')
        except FileNotFoundError:  # non-safetensors persister
            keys = ()
        if any(key.endswith('.experts.gate_up_proj') for key in keys):
            if getattr(self, '_slot_budget_bytes', 0):
                raise ValueError('slot backend requires separate checkpoint experts, not packed tensors')
            return
        layers = self.model.model.layers
        for layer in layers:
            # Transformers 5 renamed the checkpoint's ``block_sparse_moe`` module to ``mlp`` and
            # its ``gate`` child to ``router``.  AirLLM deliberately streams the original shard
            # keys, so retain aliases for those published names while the native forward keeps
            # calling ``layer.mlp``.  Older Transformers releases already expose the old names.
            sparse_moe = getattr(layer, 'block_sparse_moe', None)
            if sparse_moe is None:
                sparse_moe = getattr(layer, 'mlp', None)
                if sparse_moe is None:
                    raise RuntimeError(
                        f"Unsupported PhiMoE decoder layout: {type(layer).__name__}"
                    )
                layer.block_sparse_moe = sparse_moe
            if not hasattr(sparse_moe, 'gate') and hasattr(sparse_moe, 'router'):
                sparse_moe.gate = sparse_moe.router

            packed = sparse_moe.experts
            if self._is_checkpoint_indexed(packed):
                if getattr(self, '_slot_budget_bytes', 0):
                    raise ValueError('slot backend requires the Transformers 5 PhiMoE expert dispatch')
                continue
            if not (hasattr(packed, 'gate_up_proj') and hasattr(packed, 'down_proj')):
                raise RuntimeError(
                    f"Unsupported PhiMoE expert representation: {type(packed).__name__}"
                )
            # The replacement owns expert dispatch. Transformers must not switch its implementation
            # to grouped_mm/batched_mm around generation and try restoring the packed implementation.
            self.config._experts_implementation = 'eager'
            replacement = PhiMoEStreamedExperts(self.config)
            replacement.train(packed.training)
            sparse_moe.experts = replacement

            if getattr(self, 'quantize_dense_attn_nf4', False):
                from .fast_nf4 import FastNF4Linear
                attn = layer.self_attn
                for proj_name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
                    old_proj = getattr(attn, proj_name)
                    has_bias = getattr(old_proj, 'bias', None) is not None
                    fast_linear = FastNF4Linear(
                        old_proj.in_features, old_proj.out_features,
                        bias=has_bias, device=self.device, dtype=self.running_dtype
                    )
                    setattr(attn, proj_name, fast_linear)

    def move_layer_to_device(self, state_dict):
        if not getattr(self, 'quantize_dense_attn_nf4', False):
            return super().move_layer_to_device(state_dict)

        dense_attn_keys = {'self_attn.q_proj.weight', 'self_attn.k_proj.weight',
                           'self_attn.v_proj.weight', 'self_attn.o_proj.weight'}

        # Intercept dense attention projections to quantize into FastNF4Linear
        filtered_dict = {}
        for k, v in state_dict.items():
            is_dense_attn = any(k.endswith(p) for p in dense_attn_keys)
            if is_dense_attn:
                # Find submodule and update FastNF4Linear
                mod_name, _, param = k.rpartition('.')
                module = self.model.get_submodule(mod_name) if mod_name else self.model
                bias_key = k[:-7] + '.bias'
                bias_val = state_dict.get(bias_key)
                module.quantize_and_set(v, bias_val)
            else:
                filtered_dict[k] = v

        return super().move_layer_to_device(filtered_dict)

    @staticmethod
    def _is_checkpoint_indexed(experts):
        try:
            first = experts[0]
        except (KeyError, TypeError, IndexError):
            return False
        return all(hasattr(first, name) for name in ('w1', 'w2', 'w3'))
