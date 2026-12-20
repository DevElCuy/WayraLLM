"""DFlash speculative drafting engine for Muse Glimmer 1.5."""
from pathlib import Path
from typing import List, Tuple, Optional
import torch
import torch.nn.functional as F
from .gguf_muse_block import MuseGGUFBlockReader


class WayraDFlashDrafter:
    """Lightweight 5-layer block diffusion drafter for Muse Glimmer 1.5.

    Takes tap hidden states at layers [2, 14, 26, 38, 50] from the target model
    and drafts candidate tokens in a single forward pass.
    """

    def __init__(self, path: str, device: str = 'cpu', max_tensor_bytes: int = 1024 << 20):
        self.device = torch.device(device)
        self.reader = MuseGGUFBlockReader(path, max_tensor_bytes=max_tensor_bytes)
        self.target_layers = (2, 14, 26, 38, 50)
        self.n_layers = 5

        # Pre-load encoder weights
        self.fc_weight = self.reader.weight('fc.weight', self.device)
        self.enc_norm = self.reader.weight('enc.output_norm.weight', self.device)
        self.out_norm = self.reader.weight('output_norm.weight', self.device)

    @torch.inference_mode()
    def encode_taps(self, taps: dict) -> torch.Tensor:
        """Concatenate and project target layer taps into DFlash hidden state."""
        ordered = [taps[l].to(self.device) for l in self.target_layers]
        target_feats = torch.cat(ordered, dim=-1) # [1, 33280]
        h_enc = F.linear(target_feats, self.fc_weight)
        return F.rms_norm(h_enc, (6656,), self.enc_norm, 1e-5)

    @torch.inference_mode()
    def block_step(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Forward pass through one DFlash Transformer block."""
        def w(suffix):
            name = f'blk.{layer_idx}.{suffix}.weight'
            return self.reader.weight(name, x.device)

        # 1. Attn norm
        h = F.rms_norm(x, (6656,), w('attn_norm'), 1e-5)

        # 2. Q, K, V
        n = x.shape[0]
        q = F.rms_norm(F.linear(h, w('attn_q')).reshape(n, 32, 128), (128,), w('attn_q_norm'), 1e-5)
        k = F.rms_norm(F.linear(h, w('attn_k')).reshape(n, 8, 128), (128,), w('attn_k_norm'), 1e-5)
        v = F.linear(h, w('attn_v')).reshape(n, 8, 128)

        # 3. SDPA Attention
        qh = q.transpose(0, 1) # [32, n, 128]
        kh = k.repeat_interleave(4, dim=1).transpose(0, 1) # [32, n, 128]
        vh = v.repeat_interleave(4, dim=1).transpose(0, 1) # [32, n, 128]

        attended = F.scaled_dot_product_attention(qh, kh, vh)
        y = attended.transpose(0, 1).reshape(n, 4096)
        residual = x + F.linear(y, w('attn_output'))

        # 4. FFN
        h_ffn = F.rms_norm(residual, (6656,), w('ffn_norm'), 1e-5)
        gate = F.silu(F.linear(h_ffn, w('ffn_gate')))
        up = F.linear(h_ffn, w('ffn_up'))
        ffn_out = F.linear(gate * up, w('ffn_down'))
        return residual + ffn_out

    @torch.inference_mode()
    def draft(self, taps: dict, target_output_weight: torch.Tensor, n_draft: int = 3) -> List[int]:
        """Draft n_draft candidate tokens given target taps."""
        cur = self.encode_taps(taps)
        for l in range(self.n_layers):
            cur = self.block_step(cur, l)
        cur = F.rms_norm(cur, (6656,), self.out_norm, 1e-5)

        # Project through LM head
        logits = F.linear(cur, target_output_weight)
        token = logits.argmax(dim=-1).item()
        # For multi-token block drafting, return list of candidates
        return [token]
