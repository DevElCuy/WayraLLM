"""Fast NF4 Linear Module using native bitsandbytes gemv_4bit on GPU."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FastNF4Linear(nn.Module):
    """Drop-in replacement for nn.Linear executing via native bitsandbytes gemv_4bit."""

    def __init__(self, in_features, out_features, bias=False, device='cuda', dtype=torch.bfloat16, blocksize=64):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.blocksize = blocksize
        self.device = torch.device(device)
        self.dtype = dtype

        from bitsandbytes import functional as bnb
        self.bnb = bnb
        self.code = bnb.get_4bit_type('nf4', device=self.device)

        packed_rows = (in_features * out_features) // 2
        scales_count = (in_features * out_features) // blocksize

        self.register_buffer('weight_packed', torch.empty(packed_rows, 1, dtype=torch.uint8, device=self.device))
        self.register_buffer('weight_absmax', torch.empty(scales_count, dtype=torch.float32, device=self.device))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, dtype=dtype, device=self.device))
        else:
            self.register_parameter('bias', None)

    @torch.no_grad()
    def quantize_and_set(self, weight_tensor, bias_tensor=None):
        """Quantize unquantized 2D weight tensor into NF4 buffers."""
        w = weight_tensor.to(device=self.device, dtype=self.dtype).contiguous()
        quant, state = self.bnb.quantize_nf4(w, blocksize=self.blocksize, compress_statistics=False)
        self.weight_packed.copy_(quant)
        self.weight_absmax.copy_(state.absmax)
        if bias_tensor is not None and self.bias is not None:
            self.bias.copy_(bias_tensor.to(device=self.device, dtype=self.dtype))

    def forward(self, x):
        state = self.bnb.QuantState(
            absmax=self.weight_absmax,
            shape=(self.out_features, self.in_features),
            code=self.code,
            dtype=self.dtype,
            blocksize=self.blocksize,
            quant_type='nf4',
        )
        if x.numel() == x.shape[-1]:
            # Single-token decode GEMV: fast path!
            out = self.bnb.gemv_4bit(x.contiguous(), self.weight_packed, state=state)
        else:
            # Multi-token prefill: unpack and linear
            out = F.linear(x, self.bnb.dequantize_nf4(self.weight_packed, state))
        if self.bias is not None:
            out = out + self.bias
        return out
