"""DFlash block-diffusion speculative drafting engine for Muse Glimmer 1.5.

Matches the reference architecture in llama.cpp/src/models/dflash.cpp:
  - Target hidden-state taps extracted BEFORE target blocks [2, 14, 26, 38, 50]
    are concatenated ([m, 5 * 6656]), projected through `fc.weight`, and
    RMS-normalized (`enc.output_norm.weight`).
  - Context K/V injection projects those fused features through every DFlash
    layer's `attn_k` (+ `attn_k_norm` + NeoX RoPE) and `attn_v`, appending them
    to a persistent sliding-window KV cache.
  - Parallel block drafting embeds `[anchor_token, MASK, ..., MASK]` using raw
    target `token_embd` rows (no extra embedding RMSNorm), applies NeoX RoPE at
    positions `[pos0, ..., pos0 + n_draft]`, and runs non-causal attention over
    `[injected_context_kv, noise_block_kv]` through all 5 DFlash blocks.
"""
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .gguf_muse_block import MuseGGUFBlockReader


class WayraDFlashDrafter:
    """Lightweight 5-layer block-diffusion drafter for Muse Glimmer 1.5."""

    MASK_TOKEN_ID: int = 201818

    def __init__(
        self,
        path: str,
        device: str = 'cpu',
        max_tensor_bytes: int = 1024 << 20,
        project: Optional[Callable[[object, torch.Tensor], torch.Tensor]] = None,
    ):
        self.device = torch.device(device)
        self.reader = MuseGGUFBlockReader(path, max_tensor_bytes=max_tensor_bytes)
        self.project = project

        r = self.reader.reader
        self.target_layers: Tuple[int, ...] = tuple(
            int(x) for x in r.get_field('dflash.target_layers').contents()
        )
        self.n_layers: int = int(r.get_field('dflash.block_count').contents())
        self.n_embd: int = int(r.get_field('dflash.embedding_length').contents())
        self.n_heads: int = int(r.get_field('dflash.attention.head_count').contents())
        self.n_kv_heads: int = int(r.get_field('dflash.attention.head_count_kv').contents())
        self.head_dim: int = int(r.get_field('dflash.attention.key_length').contents())
        self.rope_freq_base: float = float(r.get_field('dflash.rope.freq_base').contents())
        self.rms_eps: float = float(
            r.get_field('dflash.attention.layer_norm_rms_epsilon').contents()
        )
        swa_field = r.get_field('dflash.attention.sliding_window')
        self.sliding_window: int = int(swa_field.contents()) if swa_field is not None else 0
        bs_field = r.get_field('dflash.block_size')
        self.block_size: int = int(bs_field.contents()) if bs_field is not None else 16
        mask_field = r.get_field('tokenizer.ggml.mask_token_id')
        self.mask_token_id: int = (
            int(mask_field.contents()) if mask_field is not None else self.MASK_TOKEN_ID
        )

        # Pre-load tiny F32 norm weights (<1 MiB total) onto self.device.
        self.enc_norm = self.reader.weight('enc.output_norm.weight', self.device)
        self.out_norm = self.reader.weight('output_norm.weight', self.device)
        self.layer_norms: List[Dict[str, torch.Tensor]] = []
        for l in range(self.n_layers):
            self.layer_norms.append({
                'attn_norm': self.reader.weight(f'blk.{l}.attn_norm.weight', self.device),
                'attn_q_norm': self.reader.weight(f'blk.{l}.attn_q_norm.weight', self.device),
                'attn_k_norm': self.reader.weight(f'blk.{l}.attn_k_norm.weight', self.device),
                'ffn_norm': self.reader.weight(f'blk.{l}.ffn_norm.weight', self.device),
            })

        # Precompute NeoX RoPE inverse frequencies.
        self._rope_freqs = self.rope_freq_base ** (
            -torch.arange(0, self.head_dim, 2, device=self.device, dtype=torch.float32)
            / self.head_dim
        )

        self.reset()

    def reset(self) -> None:
        """Clear persistent injected context KV caches."""
        self.kv_cache: List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = [
            None
        ] * self.n_layers
        self.context_len: int = 0

    def _linear(self, name: str, x: torch.Tensor) -> torch.Tensor:
        if self.project is not None:
            return self.project(self.reader.tensors[name], x)
        return F.linear(x, self.reader.weight(name, x.device))

    def _apply_rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Apply NeoX (split-half) RoPE matching llama.cpp LLM_ARCH_DFLASH."""
        half = self.head_dim // 2
        freqs = self._rope_freqs.to(device=x.device)
        angles = positions.to(device=x.device, dtype=torch.float32)[:, None, None] * freqs
        c, s = angles.cos(), angles.sin()
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)

    @torch.inference_mode()
    def encode_taps(self, taps: Dict[int, torch.Tensor]) -> torch.Tensor:
        """Concatenate and project target layer-input taps into DFlash hidden space."""
        ordered = [taps[l].to(self.device) for l in self.target_layers]
        target_feats = torch.cat(ordered, dim=-1)
        h_enc = self._linear('fc.weight', target_feats)
        return F.rms_norm(h_enc, (self.n_embd,), self.enc_norm, self.rms_eps)

    @torch.inference_mode()
    def inject_context(self, taps: Dict[int, torch.Tensor], start_pos: int) -> torch.Tensor:
        """Fuse target taps and inject context K/V into every DFlash layer cache."""
        inp_g = self.encode_taps(taps)
        m = inp_g.shape[0]
        positions = torch.arange(start_pos, start_pos + m, device=self.device, dtype=torch.int64)

        for l in range(self.n_layers):
            k = self._linear(f'blk.{l}.attn_k.weight', inp_g).reshape(
                m, self.n_kv_heads, self.head_dim
            )
            v = self._linear(f'blk.{l}.attn_v.weight', inp_g).reshape(
                m, self.n_kv_heads, self.head_dim
            )
            k = F.rms_norm(k, (self.head_dim,), self.layer_norms[l]['attn_k_norm'], self.rms_eps)
            k = self._apply_rope(k, positions)

            prev = self.kv_cache[l]
            if prev is not None:
                pk, pv, ppos = prev
                k = torch.cat((pk, k), dim=0)
                v = torch.cat((pv, v), dim=0)
                pos_cat = torch.cat((ppos, positions), dim=0)
            else:
                pos_cat = positions

            if self.sliding_window > 0 and k.shape[0] > self.sliding_window:
                k = k[-self.sliding_window:].contiguous()
                v = v[-self.sliding_window:].contiguous()
                pos_cat = pos_cat[-self.sliding_window:].contiguous()

            self.kv_cache[l] = (k, v, pos_cat)

        self.context_len = start_pos + m
        return inp_g

    @torch.inference_mode()
    def block_step(
        self,
        x: torch.Tensor,
        layer_idx: int,
        *,
        positions: Optional[torch.Tensor] = None,
        kv_ctx: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Forward pass through one DFlash Transformer block (non-causal over ctx + block)."""
        n = x.shape[0]
        if positions is None:
            positions = torch.arange(n, device=x.device, dtype=torch.int64)
        norms = self.layer_norms[layer_idx]

        # 1. Pre-attention norm
        h = F.rms_norm(x, (self.n_embd,), norms['attn_norm'], self.rms_eps)

        # 2. Q, K, V + QK-norm + NeoX RoPE
        q = self._linear(f'blk.{layer_idx}.attn_q.weight', h).reshape(
            n, self.n_heads, self.head_dim
        )
        k = self._linear(f'blk.{layer_idx}.attn_k.weight', h).reshape(
            n, self.n_kv_heads, self.head_dim
        )
        v = self._linear(f'blk.{layer_idx}.attn_v.weight', h).reshape(
            n, self.n_kv_heads, self.head_dim
        )
        q = F.rms_norm(q, (self.head_dim,), norms['attn_q_norm'], self.rms_eps)
        k = F.rms_norm(k, (self.head_dim,), norms['attn_k_norm'], self.rms_eps)
        q = self._apply_rope(q, positions)
        k = self._apply_rope(k, positions)

        if kv_ctx is not None:
            k_ctx, v_ctx, pos_ctx = kv_ctx
            k_all = torch.cat((k_ctx.to(x.device), k), dim=0)
            v_all = torch.cat((v_ctx.to(x.device), v), dim=0)
            pos_all = torch.cat((pos_ctx.to(x.device), positions), dim=0)
        else:
            k_all, v_all, pos_all = k, v, positions

        # 3. Non-causal (block-bidirectional) GQA attention with sliding window
        repeat = self.n_heads // self.n_kv_heads
        qh = q.transpose(0, 1)  # [n_heads, n, head_dim]
        kh = k_all.repeat_interleave(repeat, dim=1).transpose(0, 1)
        vh = v_all.repeat_interleave(repeat, dim=1).transpose(0, 1)

        attn_mask = None
        if self.sliding_window > 0 and int(positions[-1] - pos_all[0]) >= self.sliding_window:
            attn_mask = (positions[:, None] - pos_all[None, :]) < self.sliding_window

        attended = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_mask)
        y = attended.transpose(0, 1).reshape(n, self.n_heads * self.head_dim)
        residual = x + self._linear(f'blk.{layer_idx}.attn_output.weight', y)

        # 4. SwiGLU FFN
        h_ffn = F.rms_norm(residual, (self.n_embd,), norms['ffn_norm'], self.rms_eps)
        gate = F.silu(self._linear(f'blk.{layer_idx}.ffn_gate.weight', h_ffn))
        up = self._linear(f'blk.{layer_idx}.ffn_up.weight', h_ffn)
        ffn_out = self._linear(f'blk.{layer_idx}.ffn_down.weight', gate * up)
        return residual + ffn_out

    @torch.inference_mode()
    def draft(
        self,
        taps: Optional[Dict[int, torch.Tensor]],
        target_project_fn: Callable[[object, torch.Tensor], torch.Tensor],
        target_output_tensor: object,
        anchor_token: int,
        embed_fn: Callable[[int], torch.Tensor],
        n_draft: int = 3,
        *,
        pos0: Optional[int] = None,
        output_device: Optional[torch.device] = None,
    ) -> List[int]:
        """Draft a block of `n_draft` candidate tokens via parallel denoising.

        Context taps should normally be injected beforehand via `inject_context`.
        If `taps` is passed directly, it is injected starting at `self.context_len`.
        """
        if taps is not None:
            self.inject_context(taps, start_pos=self.context_len)
        if pos0 is None:
            pos0 = self.context_len

        max_draft = max(1, self.block_size - 1)
        n_draft = min(int(n_draft), max_draft)
        if n_draft < 1:
            return []

        # 1. Embed [anchor_token, MASK, ..., MASK] with raw target token embeddings
        input_tokens = [anchor_token] + [self.mask_token_id] * n_draft
        cur = torch.cat([embed_fn(t) for t in input_tokens], dim=0).to(self.device)
        positions = torch.arange(
            pos0, pos0 + len(input_tokens), device=self.device, dtype=torch.int64
        )

        # 2. Forward through the 5 DFlash layers attending over injected ctx + noise block
        for l in range(self.n_layers):
            cur = self.block_step(cur, l, positions=positions, kv_ctx=self.kv_cache[l])
        cur = F.rms_norm(cur, (self.n_embd,), self.out_norm, self.rms_eps)

        # 3. Project noise positions 1..n_draft through shared target LM head
        proj_in = cur[1:]
        if output_device is not None and proj_in.device != output_device:
            proj_in = proj_in.to(output_device)
        logits = target_project_fn(target_output_tensor, proj_in)
        return logits.argmax(dim=-1).tolist()
