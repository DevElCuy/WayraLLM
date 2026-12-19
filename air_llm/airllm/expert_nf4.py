"""Packed NF4 slot storage and execution for numbered, bias-free gated MLP experts."""

from collections import namedtuple
from math import prod

import torch
from torch.nn import functional as F


_VALID_BLOCKSIZES = (32, 64, 128, 256, 512, 1024, 2048, 4096)

# One routed projection: shape, its block size, and the packed / scale slices it owns.
_Projection = namedtuple('_Projection', 'shape blocksize packed absmax')


class NF4ExpertWeights:
    """Store gate, up and down in one packed buffer and one scale buffer per expert.

    Each projection may use its own block size, because the down projection carries most of the
    quantization error (its input is a product of two gated activations). ``blocksizes`` accepts a
    single size for every projection or one size per projection in ``(gate, up, down)`` order.
    """

    name = 'nf4'
    default_blocksize = 64

    def __init__(self, device, dtype, blocksizes=None):
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("NF4 expert slots require FP16 or BF16 activations")
        if blocksizes is not None:
            if isinstance(blocksizes, int):
                blocksizes = (blocksizes,) * 3
            blocksizes = tuple(blocksizes)
            if len(blocksizes) != 3 or any(size not in _VALID_BLOCKSIZES for size in blocksizes):
                raise ValueError(f"NF4 blocksizes must be three of {_VALID_BLOCKSIZES}")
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
        self._blocksizes = blocksizes

    @property
    def blocksizes(self):
        """Per-projection block sizes, available after :meth:`storage_specs`."""
        return tuple(entry.blocksize for entry in getattr(self, 'layout', ()))

    def _resolve_blocksizes(self, count):
        if self._blocksizes is None:
            return (self.default_blocksize,) * count
        return self._blocksizes

    def storage_specs(self, shapes):
        if len(shapes) != 3:
            raise ValueError("NF4 slots require exactly three projections")
        blocksizes = self._resolve_blocksizes(len(shapes))
        for shape, blocksize in zip(shapes, blocksizes):
            if len(shape) != 2 or min(shape) <= 0 or shape[-1] % blocksize:
                raise ValueError(
                    f"NF4 slots require two-dimensional projections whose input width is "
                    f"divisible by the block size ({blocksize})"
                )
        gate, up, down = shapes
        if gate != up or gate[::-1] != down:
            raise ValueError("NF4 slots require gate/up matrices and a matching down matrix")
        self.layout = []
        offset = 0
        scales = 0
        for shape, blocksize in zip(shapes, blocksizes):
            end = offset + prod(shape)
            blocks = (end - offset) // blocksize
            self.layout.append(_Projection(shape, blocksize, slice(offset // 2, end // 2),
                                           slice(scales, scales + blocks)))
            offset = end
            scales += blocks
        self.expert_bytes = offset // 2 + 4 * scales
        return {'packed': ((offset // 2, 1), torch.uint8),
                'absmax': ((scales,), torch.float32)}

    def encode(self, index, weight, packed, absmax):
        projection = self.layout[index]
        quant, state = self.bnb.quantize_nf4(
            weight.to(device=self.device, dtype=self.dtype),
            blocksize=projection.blocksize, compress_statistics=False,
        )
        packed[projection.packed].copy_(quant)
        absmax[projection.absmax].copy_(state.absmax)

    def _linear(self, x, slot, index):
        projection = self.layout[index]
        packed, absmax = slot
        quant = packed[projection.packed]
        state = self.bnb.QuantState(absmax=absmax[projection.absmax], shape=projection.shape,
                                    code=self.code, dtype=self.dtype,
                                    blocksize=projection.blocksize, quant_type='nf4')
        if x.numel() == x.shape[-1]:
            return self.bnb.gemv_4bit(x.contiguous(), quant, state=state)
        # Wide inputs use the ordinary GEMM, but expand only this routed projection.
        return F.linear(x, self.bnb.dequantize_nf4(quant, state))

    def gated_mlp(self, x, slot, activation):
        mid = activation(self._linear(x, slot, 0)) * self._linear(x, slot, 1)
        return self._linear(mid, slot, 2)
