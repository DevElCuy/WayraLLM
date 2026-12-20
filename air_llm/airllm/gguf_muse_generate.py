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
    def step(self, tokens, *, capture_taps: bool = False, return_all: bool = False):
        """Prefill or append tokens and return the last-token (or all) logits."""
        ids = tuple(as_index(t) for t in tokens)
        if (not 1 <= len(ids) <= 32 or self.position + len(ids) > self.max_positions
                or any(t < 0 or t >= 202048 for t in ids)):
            raise ValueError(f'expected 1–32 valid token IDs and at most {self.max_positions} total positions')
        device = torch.device('cpu') if self.cpu_prefix else self.device
        h = torch.cat([self.reader.weight('token_embd.weight', device, slice(i, i+1)) for i in ids])
        h = F.rms_norm(h, (6656,), eps=1e-5)
        next_cache = []
        taps = {} if capture_taps else None
        for i, cache in enumerate(self.cache):
            if i == self.cpu_prefix:
                h = h.to(self.device)
            if i < self.cpu_prefix and self.native_cpu_block is not None:
                h, state = self.native_cpu_block(self.reader, h, i, cache)
            else:
                h, state = self.reader.block_step(h, i, project=self.project, cache=cache)
            if capture_taps and i in (2, 14, 26, 38, 50):
                taps[i] = h[-1:].detach()
            next_cache.append(state)
        h_out = h if return_all else h[-1:]
        h_out = h_out.to(self.device)
        norm = self.reader.weight('output_norm.weight', self.device)
        h_norm = F.rms_norm(h_out, (6656,), norm, 1e-5)
        logits = self.project(self.reader.tensors['output.weight'], h_norm) * 0.1961161345243454
        logits = (logits / 20.0).tanh() * 20.0
        if not torch.isfinite(logits).all().item():
            raise RuntimeError('nonfinite Muse Glimmer logits')
        self.cache = next_cache
        self.position += len(ids)
        if capture_taps:
            return logits, taps
        return logits

    def generate(self, tokens, max_new_tokens, *, eos_ids=(), drafter=None, n_draft: int = 3):
        """Yield greedy tokens; optionally stop on a caller-supplied EOS token ID."""
        ids = tuple(tokens)
        count = as_index(max_new_tokens)
        if count < 1 or len(ids) + count - 1 > self.max_positions:
            raise ValueError(f'generation would exceed the {self.max_positions}-position budget')
        self.reset()
        eos_ids = frozenset(eos_ids)

        if drafter is None:
            # Standard autoregressive decoding
            for _ in range(count):
                token = self.step(ids).argmax().item()
                yield token
                if token in eos_ids:
                    break
                ids = (token,)
            return

        # Speculative decoding with DFlash
        def embed_fn(tok):
            dev = torch.device('cpu') if self.cpu_prefix else self.device
            return self.reader.weight('token_embd.weight', dev, slice(tok, tok + 1))

        logits, taps = self.step(ids, capture_taps=True)
        token = logits[-1:].argmax().item()
        yield token
        generated_count = 1
        if token in eos_ids:
            return

        while generated_count < count:
            k_draft = min(n_draft, count - generated_count)
            candidates = drafter.draft(
                taps,
                self.project,
                self.reader.tensors['output.weight'],
                anchor_token=token,
                embed_fn=embed_fn,
                n_draft=k_draft,
            )
            prev_pos = self.position
            batch_logits, next_taps = self.step(candidates, capture_taps=True, return_all=True)
            target_preds = batch_logits.argmax(dim=-1).tolist()

            accepted = 0
            for c_idx in range(len(candidates)):
                cand = candidates[c_idx]
                pred = target_preds[c_idx]
                if cand == pred:
                    yield cand
                    generated_count += 1
                    accepted += 1
                    token = cand
                    if token in eos_ids or generated_count >= count:
                        return
                else:
                    yield pred
                    generated_count += 1
                    accepted += 1
                    token = pred
                    if token in eos_ids or generated_count >= count:
                        return
                    break

            n_discarded = len(candidates) - accepted
            if n_discarded > 0:
                self.position = prev_pos + accepted
                for l in range(52):
                    start, k, v = self.cache[l]
                    self.cache[l] = (self.position, k[:-n_discarded], v[:-n_discarded])
            taps = next_taps
