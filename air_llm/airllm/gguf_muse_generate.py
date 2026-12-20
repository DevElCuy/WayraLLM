"""Experimental, bounded token-ID generation over the Muse Glimmer 1.5 GGUF path."""
from operator import index as as_index

import torch
import torch.nn.functional as F


class MuseGGUFGeneration:
    """One request; projection workspace is provided by the caller and may be reused.

    No tokenizer or model download is performed. This is not wired into AutoModel.
    A session is not reentrant: consume one generation iterator before starting another.
    """

    max_positions: int = 64

    def __init__(self, reader, project, *, cpu_prefix=50, device='cuda:0', native_cpu_block=None, max_positions=64):
        if not 0 <= cpu_prefix <= 52:
            raise ValueError('invalid CPU prefix')
        spec = {
            'block_count': 52, 'embedding_length': 6656, 'feed_forward_length': 19968,
            'vocab_size': 202048, 'attention.head_count': 32, 'attention.head_count_kv': 2,
            'attention.key_length': 128, 'attention.value_length': 128,
            'attention.sliding_window': 2048,
            'attention.sliding_window_pattern': [True, True, True, False] * 13,
            'attention.layer_norm_rms_epsilon': 9.999999747378752e-06,
            'rope.freq_base_swa': 500000.0, 'rope.dimension_count': 128,
            'final_logit_softcapping': 20.0, 'logit_scale': 0.1961161345243454,
        }
        for key, expected in spec.items():
            field = reader.reader.get_field(f'muse-glimmer.{key}')
            if field is None or field.contents() != expected:
                raise ValueError(f'unsupported Muse Glimmer GGUF metadata: {key}')
        self.reader = reader
        self.project = project
        self.cpu_prefix = cpu_prefix
        self.native_cpu_block = native_cpu_block
        if self.native_cpu_block is None:
            # Check if C++ native engine is available
            try:
                from .native_pipeline import get_native_lib
                lib = get_native_lib()
                self._native_fn = lib.wayra_muse_cpu_block
            except Exception:
                self._native_fn = None
        else:
            self._native_fn = None
        self.device = torch.device(device)
        self.max_positions = max_positions
        self.reset()

    def reset(self):
        self.cache = [None] * 52
        self.position = 0

    @torch.inference_mode()
    def step(self, tokens):
        """Prefill or append tokens and return the last-token logits."""
        ids = tuple(as_index(t) for t in tokens)
        if (not 1 <= len(ids) <= 32 or self.position + len(ids) > self.max_positions
                or any(t < 0 or t >= 202048 for t in ids)):
            raise ValueError(f'expected 1–32 valid token IDs and at most {self.max_positions} total positions')
        device = torch.device('cpu') if self.cpu_prefix else self.device
        h = torch.cat([self.reader.weight('token_embd.weight', device, slice(i, i+1)) for i in ids])
        h = F.rms_norm(h, (6656,), eps=1e-5)
        next_cache = []
        for i, cache in enumerate(self.cache):
            if i == self.cpu_prefix:
                h = h.to(self.device)
            if i < self.cpu_prefix and self.native_cpu_block is not None:
                h, state = self.native_cpu_block(self.reader, h, i, cache)
            else:
                h, state = self.reader.block_step(h, i, project=self.project, cache=cache)
            next_cache.append(state)
        h = h[-1:].to(self.device)
        norm = self.reader.weight('output_norm.weight', self.device)
        h = F.rms_norm(h, (6656,), norm, 1e-5)
        logits = self.project(self.reader.tensors['output.weight'], h) * 0.1961161345243454
        logits = (logits / 20.0).tanh() * 20.0
        if not torch.isfinite(logits).all().item():
            raise RuntimeError('nonfinite Muse Glimmer logits')
        self.cache = next_cache
        self.position += len(ids)
        return logits

    def generate(self, tokens, max_new_tokens, *, eos_ids=()):
        """Yield greedy tokens; optionally stop on a caller-supplied EOS token ID."""
        ids = tuple(tokens)
        count = as_index(max_new_tokens)
        if count < 1 or len(ids) + count - 1 > self.max_positions:
            raise ValueError(f'generation would exceed the {self.max_positions}-position budget')
        self.reset()
        eos_ids = frozenset(eos_ids)
        for _ in range(count):
            token = self.step(ids).argmax().item()
            yield token
            if token in eos_ids:
                break
            ids = (token,)
