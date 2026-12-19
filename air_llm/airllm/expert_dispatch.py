"""Shared execution of numbered, bias-free Transformer MoE experts."""

import torch
from torch import nn
from torch.nn import functional as F


class GatedExpertDispatch(nn.Module):
    """Use the router's expert IDs and scores without changing their semantics."""

    native_weight_order = (0, 1, 2)  # gate, up, down indices in the native slot

    def __init__(self, num_experts, make_expert):
        super().__init__()
        self.num_experts = num_experts
        self._airllm_slot_runtime = None
        self._airllm_layer_idx = None
        self._airllm_weight_codec = None
        for expert_idx in range(num_experts):
            self.add_module(str(expert_idx), make_expert())

    def __len__(self):
        return self.num_experts

    def __getitem__(self, expert_idx):
        return self._modules[str(int(expert_idx))]

    def _slot_mlp(self, hidden_states, expert_idx, weights):
        act = self[expert_idx].act_fn
        if self._airllm_weight_codec is not None:
            return self._airllm_weight_codec.gated_mlp(hidden_states, weights, act)
        gate, up, down = (weights[i] for i in self.native_weight_order)
        return F.linear(act(F.linear(hidden_states, gate)) * F.linear(hidden_states, up), down)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        result = torch.zeros_like(hidden_states)
        n_tokens = hidden_states.shape[0]
        if n_tokens == 0:
            return result
        runtime = self._airllm_slot_runtime
        if runtime is not None and n_tokens == 1:
            # No gather/scatter when each selected expert sees the same single input.
            selected = top_k_index[0].tolist()
            positions = {expert: pos for pos, expert in enumerate(selected)}
            if len(positions) == len(selected):
                def execute_decode(expert, weights):
                    output = self._slot_mlp(hidden_states, expert, weights)
                    weighted = output * top_k_weights[0, positions[expert]]
                    result.add_(weighted.to(result.dtype))

                # Preserve accumulation and cache access order, independent of the router's order.
                runtime.execute(self._airllm_layer_idx, sorted(positions), admit=True,
                                callback=execute_decode)
                return result

        # Group routes with one counts readback per layer, not one dynamic where() per expert.
        # Flatten in [top-k, token] order to preserve the row order within each expert.
        flat_ids = top_k_index.T.reshape(-1)
        order = flat_ids.argsort(stable=True)
        counts = flat_ids.new_zeros(self.num_experts).scatter_add_(
            0, flat_ids, torch.ones_like(flat_ids),
        ).tolist()
        token_indices = order.remainder(n_tokens)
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
            result.index_add_(0, tokens, (output * route_scores[rows]).to(result.dtype))

        if runtime is None:
            for expert in groups:
                execute_group(expert)
        else:
            runtime.execute(self._airllm_layer_idx, groups, admit=n_tokens == 1,
                            callback=execute_group)
        return result