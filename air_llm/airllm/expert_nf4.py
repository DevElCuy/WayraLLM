"""Packed NF4 slot storage and execution for numbered, bias-free gated MLP experts."""

from math import prod

import torch
from torch.nn import functional as F


class NF4ExpertWeights:
    """Store gate, up and down in one packed buffer and one scale buffer per expert."""

    name = 'nf4'
    blocksize = 64

    def __init__(self, device, dtype):
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("NF4 expert slots require FP16 or BF16 activations")
        try:
            from bitsandbytes import functional as bnb
            from bitsandbytes.cextension import lib
        except ImportError as exc:
            raise ImportError("NF4 expert slots require bitsandbytes") from exc
        if (not getattr(lib, 'compiled_with_cuda', False)
                or not hasattr(torch.ops.bitsandbytes, 'gemv_4bit')
                or not torch._C._dispatch_has_kernel_for_dispatch_key('bitsandbytes::gemv_4bit', 'CUDA')):
            raise RuntimeError("NF4 expert slots require a native bitsandbytes GPU GEMV kernel")
        self.bnb = bnb
        self.device = device
        self.dtype = dtype
        self.code = bnb.get_4bit_type('nf4', device=device)

    def storage_specs(self, shapes):
        if len(shapes) != 3 or any(len(shape) != 2 or min(shape) <= 0 or shape[-1] % self.blocksize
                                   for shape in shapes):
            raise ValueError("NF4 slots require three matrices with input widths divisible by 64")
        gate, up, down = shapes
        if gate != up or gate[::-1] != down:
            raise ValueError("NF4 slots require gate/up matrices and a matching down matrix")
        self.layout = []
        offset = 0
        for shape in shapes:
            end = offset + prod(shape)
            self.layout.append((shape, slice(offset // 2, end // 2),
                                slice(offset // self.blocksize, end // self.blocksize)))
            offset = end
        self.expert_bytes = offset // 2 + 4 * (offset // self.blocksize)
        return {'packed': ((offset // 2, 1), torch.uint8),
                'absmax': ((offset // self.blocksize,), torch.float32)}

    def encode(self, index, weight, packed, absmax):
        _, q_slice, scale_slice = self.layout[index]
        quant, state = self.bnb.quantize_nf4(weight.to(device=self.device, dtype=self.dtype),
                                             blocksize=self.blocksize, compress_statistics=False)
        packed[q_slice].copy_(quant)
        absmax[scale_slice].copy_(state.absmax)

    def _linear(self, x, slot, index):
        shape, q_slice, scale_slice = self.layout[index]
        packed, absmax = slot
        quant = packed[q_slice]
        state = self.bnb.QuantState(absmax=absmax[scale_slice], shape=shape, code=self.code,
                                    dtype=self.dtype, blocksize=self.blocksize, quant_type='nf4')
        if x.numel() == x.shape[-1]:
            return self.bnb.gemv_4bit(x.contiguous(), quant, state=state)
        # Wide inputs use the ordinary GEMM, but expand only this routed projection.
        return F.linear(x, self.bnb.dequantize_nf4(quant, state))

    def gated_mlp(self, x, slot, activation):
        mid = activation(self._linear(x, slot, 0)) * self._linear(x, slot, 1)
        return self._linear(mid, slot, 2)
