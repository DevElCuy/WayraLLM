"""Experimental eager GGUF block reference; not a generation backend."""
import math

import numpy as np
import torch
import torch.nn.functional as F


class MuseGGUFBlockReader:
    """Map one artifact and materialize one projection at a time as FP32."""

    def __init__(self, path, *, max_tensor_bytes=384 << 20):
        from gguf import GGUFReader, dequantize

        reader = GGUFReader(path)
        arch = reader.get_field('general.architecture').contents()
        if arch not in ('muse-glimmer', 'dflash'):
            raise ValueError(f'expected a muse-glimmer or dflash GGUF, got {arch}')
        self.reader = reader
        self.tensors = {t.name: t for t in reader.tensors}
        self.dequantize = dequantize
        self.max_tensor_bytes = max_tensor_bytes

    def weight(self, name, device, rows=None):
        t = self.tensors[name]
        if t.tensor_type.name not in ('F32', 'Q4_K', 'Q6_K'):
            raise ValueError(f'{name}: unsupported tensor type {t.tensor_type.name}')
        expected = tuple(int(n) for n in reversed(t.shape))
        data = t.data
        if rows is not None:
            if len(expected) != 2:
                raise ValueError(f'{name}: expected a matrix')
            data = data[rows]
            expected = (len(data), expected[1])
        if math.prod(expected) * 4 > self.max_tensor_bytes:
            raise ValueError(f'{name}: exceeds the decoded tensor budget')
        value = self.dequantize(data, t.tensor_type)
        if value.shape != expected or value.dtype != np.float32:
            raise ValueError(f'{name}: unexpected decoded layout')
        if not value.flags.writeable:
            value = value.copy()
        return torch.from_numpy(value).to(device)

    @torch.inference_mode()
    def layer0(self, hidden, observe=None, *, project=None):
        """Layer zero, starting from normalized embeddings."""
        return self.block(hidden, 0, observe, project=project)

    @torch.inference_mode()
    def block(self, hidden, index, observe=None, *, project=None):
        """Muse Glimmer 1.5 short contiguous prefill, no prior KV state."""
        return self.block_step(hidden, index, observe, project=project)[0]

    @torch.inference_mode()
    def block_step(self, hidden, index, observe=None, *, project=None, project_group=None,
                   cache=None, batched_cpu_attention=False):
        """Diagnostic contiguous replay; return output and (next_position, keys, values)."""
        if not 0 <= index < 52:
            raise ValueError('expected a Muse Glimmer 1.5 decoder layer index')
        if hidden.ndim != 2 or hidden.shape[1] != 6656 or hidden.dtype != torch.float32:
            raise ValueError('expected float32 [tokens, 6656] normalized embeddings')
        n = hidden.shape[0]
        if not 1 <= n <= 32:
            raise ValueError('reference probe supports 1–32 prefill tokens')
        sliding = index % 4 != 3
        start = 0
        if cache is not None:
            start, prior_k, prior_v = cache
            expected = min(start, 2048) if sliding else start
            if (start < 1 or prior_k.shape != (expected, 2, 128)
                    or prior_v.shape != prior_k.shape
                    or any(t.device != hidden.device or t.dtype != hidden.dtype for t in (prior_k, prior_v))):
                raise ValueError('invalid contiguous block KV cache')
        query_pos = torch.arange(start, start + n, device=hidden.device)
        callback = observe or (lambda name, value: None)

        def observe(name, value):
            callback(f'{name}-{index}', value)

        def w(suffix):
            return self.weight(f'blk.{index}.{suffix}.weight', hidden.device)

        def linear(x, suffix):
            name = f'blk.{index}.{suffix}.weight'
            if project is not None:
                return project(self.tensors[name], x)
            k, m = map(int, self.tensors[name].shape)
            rows = min(1024, self.max_tensor_bytes // (4 * k))
            if not rows:
                raise ValueError(f'{name}: one row exceeds the tensor budget')
            return torch.cat([F.linear(x, self.weight(name, x.device, slice(i, i + rows)))
                              for i in range(0, m, rows)], dim=-1)

        def projections(x, *suffixes):
            if project_group is None:
                return tuple(linear(x, name) for name in suffixes)
            return project_group(tuple(self.tensors[f'blk.{index}.{s}.weight'] for s in suffixes), x)

        def norm(x, suffix, eps=1e-5):
            return F.rms_norm(x, (x.shape[-1],), w(suffix), eps)

        def rope(x):
            freqs = 500000.0 ** (-torch.arange(0, 128, 2, device=x.device) / 128)
            angles = query_pos[:, None, None] * freqs
            a, b = x[..., ::2], x[..., 1::2]
            c, s = angles.cos(), angles.sin()
            return torch.stack((a*c-b*s, a*s+b*c), dim=-1).flatten(-2)

        x = norm(hidden, 'attn_norm')
        observe('attn_norm', x)
        qkv = ('attn_q', 'attn_k', 'attn_v', 'attn_gate')
        packed = dict(zip(qkv, projections(x, *qkv))) if project_group is not None else None

        def attention_projection(name):
            return packed[name] if packed is not None else linear(x, name)

        q = norm(attention_projection('attn_q').reshape(n, 32, 128), 'attn_q_norm')
        k = norm(attention_projection('attn_k').reshape(n, 2, 128), 'attn_k_norm')
        observe('Qcur_normed', q)
        observe('Kcur_normed', k)
        if sliding:
            q, k = rope(q), rope(k)
        observe('Qcur_rope', q)
        observe('Kcur_rope', k)
        v = attention_projection('attn_v').reshape(n, 2, 128)
        observe('Vcur', v)
        if cache is not None:
            k = torch.cat((prior_k, k), dim=0)
            v = torch.cat((prior_v, v), dim=0)
        key_pos = torch.arange(start + n - len(k), start + n, device=hidden.device)
        distance = query_pos[:, None] - key_pos
        allowed = distance >= 0
        if sliding:
            allowed &= distance < 2048
        qh = q.transpose(0, 1)
        kh = k.repeat_interleave(16, dim=1).transpose(0, 1)
        vh = v.repeat_interleave(16, dim=1).transpose(0, 1)
        if batched_cpu_attention and hidden.device.type == 'cpu':
            # A leading batch axis permits PyTorch's fused CPU SDPA without changing the mask.
            attended = F.scaled_dot_product_attention(qh[None], kh[None], vh[None], attn_mask=allowed)[0]
        else:
            attended = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=allowed)
        y = attended.transpose(0, 1).reshape(n, 4096)
        observe('attn_out', y)
        gate = attention_projection('attn_gate').sigmoid()
        observe('attn_gate_sig', gate)
        y = y * gate
        observe('attn_gated', y)
        projected = linear(y, 'attn_output')
        observe('attn_o_proj', projected)
        residual = hidden + norm(projected, 'post_attention_norm', 1e-8)
        observe('ffn_inp', residual)
        x = norm(residual, 'ffn_norm')
        observe('ffn_norm', x)
        if project_group is None:
            y = linear(F.silu(linear(x, 'ffn_gate')) * linear(x, 'ffn_up'), 'ffn_down')
        else:
            gate, up = projections(x, 'ffn_gate', 'ffn_up')
            y = linear(F.silu(gate) * up, 'ffn_down')
        observe('ffn_out', y)
        out = residual + norm(y, 'post_ffw_norm', 1e-8)
        observe('l_out', out)
        if sliding and len(k) > 2048:
            k, v = k[-2048:].clone(), v[-2048:].clone()
        return out, (start + n, k, v)
