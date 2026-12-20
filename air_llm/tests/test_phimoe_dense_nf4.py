import pytest
import torch
import torch.nn as nn
from unittest.mock import patch
from airllm.airllm_phimoe import AirLLMPhiMoE
from airllm.fast_nf4 import FastNF4Linear
from transformers import PhimoeConfig


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA/ROCm GPU")
def test_phimoe_quantize_dense_attn_nf4_replaces_projections():
    cfg = PhimoeConfig(
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=1,
        num_local_experts=4,
        num_experts_per_tok=2,
    )
    with patch("airllm.airllm_phimoe.layer_tensor_names", return_value=["model.layers.0.block_sparse_moe.experts.0.w1.weight"]):
        wrapper = object.__new__(AirLLMPhiMoE)
        wrapper.device = torch.device('cuda:0')
        wrapper.running_device = wrapper.device
        wrapper.running_dtype = torch.bfloat16
        wrapper.config = cfg
        wrapper.quantize_dense_attn_nf4 = True
        wrapper._expert_cache_format = 'native'
        wrapper.checkpoint_path = "unused"
        wrapper.trust_remote_code = False
        wrapper.generation_config = None
        wrapper.set_layer_names_dict()

        from transformers.models.phimoe.modeling_phimoe import PhimoeForCausalLM
        with torch.device("meta"):
            wrapper.model = PhimoeForCausalLM(cfg)

        wrapper.init_model()

        attn = wrapper.model.model.layers[0].self_attn
        assert isinstance(attn.q_proj, FastNF4Linear)
        assert isinstance(attn.k_proj, FastNF4Linear)
        assert isinstance(attn.v_proj, FastNF4Linear)
        assert isinstance(attn.o_proj, FastNF4Linear)
