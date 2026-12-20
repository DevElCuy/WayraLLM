"""Experimental, bounded token-ID generation over the Muse Glimmer 1.5 GGUF path."""
from operator import index as as_index
import time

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
    def step(self, tokens, *, capture_taps: bool = False, return_all: bool = False,
             tap_layers=(2, 14, 26, 38, 50)):
        """Prefill or append tokens and return the last-token (or all) logits.

        When `capture_taps=True`, captures the layer-input residual stream `inpL`
        BEFORE each block in `tap_layers` for every token in the batch (shape
        `[len(tokens), 6656]`), matching llama.cpp `muse-glimmer.cpp` `res->t_layer_inp[il]`.
        """
        ids = tuple(as_index(t) for t in tokens)
        if (not 1 <= len(ids) <= 32 or self.position + len(ids) > self.max_positions
                or any(t < 0 or t >= 202048 for t in ids)):
            raise ValueError(f'expected 1–32 valid token IDs and at most {self.max_positions} total positions')
        device = torch.device('cpu') if self.cpu_prefix else self.device
        h = torch.cat([self.reader.weight('token_embd.weight', device, slice(i, i+1)) for i in ids])
        h = F.rms_norm(h, (6656,), eps=1e-5)
        next_cache = []
        tap_set = frozenset(tap_layers) if capture_taps else frozenset()
        taps = {} if capture_taps else None
        for i, cache in enumerate(self.cache):
            if capture_taps and i in tap_set:
                taps[i] = h.detach().clone()
            if i == self.cpu_prefix:
                h = h.to(self.device)
            if i < self.cpu_prefix and self.native_cpu_block is not None:
                h, state = self.native_cpu_block(self.reader, h, i, cache)
            else:
                h, state = self.reader.block_step(h, i, project=self.project, cache=cache)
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

    def _rollback_kv(self, prev_pos: int, n_commit: int, n_discarded: int, swa_saved: dict):
        """Roll back KV cache after partial acceptance in a speculative verify batch."""
        self.position = prev_pos + n_commit
        for l in range(52):
            entry = self.cache[l]
            if entry is None:
                continue
            _, k, v = entry
            if l in swa_saved:
                saved_k, saved_v = swa_saved[l]
                restore = min(n_discarded, saved_k.shape[0])
                k = torch.cat((saved_k[-restore:], k[:-n_discarded]), dim=0).contiguous()
                v = torch.cat((saved_v[-restore:], v[:-n_discarded]), dim=0).contiguous()
            else:
                k = k[:-n_discarded].contiguous()
                v = v[:-n_discarded].contiguous()
            self.cache[l] = (self.position, k, v)

    def generate(self, tokens, max_new_tokens, *, eos_ids=(), drafter=None, n_draft: int = 3,
                 stats: dict = None):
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

        # Speculative decoding with DFlash (exact greedy parity with drafter=None)
        if hasattr(drafter, 'reset'):
            drafter.reset()
        if stats is not None:
            stats.update(
                prefill_s=0.0,
                inject_s=0.0,
                draft_s=0.0,
                verify_s=0.0,
                draft_calls=0,
                verify_calls=0,
                draft_tokens_proposed=0,
                draft_tokens_accepted=0,
                bonus_tokens=0,
            )

        def embed_fn(tok):
            dev = torch.device('cpu') if self.cpu_prefix else self.device
            return self.reader.weight('token_embd.weight', dev, slice(tok, tok + 1))

        t0 = time.perf_counter()
        logits, prefill_taps = self.step(ids, capture_taps=True)
        if stats is not None:
            stats['prefill_s'] += time.perf_counter() - t0

        token = logits[-1:].argmax().item()
        yield token
        generated_count = 1
        if token in eos_ids or generated_count >= count:
            return

        if hasattr(drafter, 'inject_context'):
            t0 = time.perf_counter()
            drafter.inject_context(prefill_taps, start_pos=0)
            if stats is not None:
                stats['inject_s'] += time.perf_counter() - t0
            pending_taps = None
        else:
            pending_taps = prefill_taps

        while generated_count < count:
            remaining = count - generated_count
            max_verify = min(32, self.max_positions - self.position)
            k_draft = min(int(n_draft), remaining - 1, max_verify - 1)
            if hasattr(drafter, 'block_size'):
                k_draft = min(k_draft, max(0, int(drafter.block_size) - 1))

            if k_draft < 1:
                # Only 1 token remaining (or budget room for 1): single target step
                t0 = time.perf_counter()
                logits = self.step((token,))
                if stats is not None:
                    stats['verify_s'] += time.perf_counter() - t0
                    stats['verify_calls'] += 1
                next_token = logits[-1:].argmax().item()
                yield next_token
                return

            # 1. Draft k_draft candidate tokens conditioned on injected context + anchor_token
            t0 = time.perf_counter()
            if hasattr(drafter, 'inject_context'):
                candidates = drafter.draft(
                    None,
                    self.project,
                    self.reader.tensors['output.weight'],
                    anchor_token=token,
                    embed_fn=embed_fn,
                    n_draft=k_draft,
                    pos0=self.position,
                    output_device=self.device,
                )
            else:
                candidates = drafter.draft(
                    pending_taps,
                    self.project,
                    self.reader.tensors['output.weight'],
                    anchor_token=token,
                    embed_fn=embed_fn,
                    n_draft=k_draft,
                )
            if stats is not None:
                stats['draft_s'] += time.perf_counter() - t0
                stats['draft_calls'] += 1
                stats['draft_tokens_proposed'] += len(candidates)

            # 2. Verify [anchor_token, *candidates] in one parallel target forward pass
            verify_tokens = (token,) + tuple(candidates)
            prev_pos = self.position
            swa_saved = {}
            for l in range(52):
                if l % 4 != 3 and self.cache[l] is not None:
                    old_pos, old_k, old_v = self.cache[l]
                    if old_pos + len(verify_tokens) > 2048:
                        evict = old_pos + len(verify_tokens) - 2048
                        swa_saved[l] = (old_k[:evict].clone(), old_v[:evict].clone())

            t0 = time.perf_counter()
            batch_logits, batch_taps = self.step(verify_tokens, capture_taps=True, return_all=True)
            if stats is not None:
                stats['verify_s'] += time.perf_counter() - t0
                stats['verify_calls'] += 1

            target_preds = batch_logits.argmax(dim=-1).tolist()

            # Position 0 (anchor_token) predicts target_preds[0] -> verifies candidates[0], etc.
            n_matched = 0
            for j, cand in enumerate(candidates):
                if cand == target_preds[j]:
                    n_matched += 1
                else:
                    break
            next_token = target_preds[n_matched]

            if stats is not None:
                stats['draft_tokens_accepted'] += n_matched
                if n_matched == len(candidates):
                    stats['bonus_tokens'] += 1

            emitted = list(candidates[:n_matched]) + [next_token]
            for out_tok in emitted:
                yield out_tok
                generated_count += 1
                if out_tok in eos_ids or generated_count >= count:
                    return

            # 3. Roll back rejected draft KV entries; keep anchor_token + n_matched candidates
            n_commit = 1 + n_matched
            n_discarded = len(verify_tokens) - n_commit
            if n_discarded > 0:
                self._rollback_kv(prev_pos, n_commit, n_discarded, swa_saved)

            # 4. Inject committed target taps into drafter KV cache
            if hasattr(drafter, 'inject_context'):
                t0 = time.perf_counter()
                committed_taps = {l: batch_taps[l][:n_commit] for l in batch_taps}
                drafter.inject_context(committed_taps, start_pos=prev_pos)
                if stats is not None:
                    stats['inject_s'] += time.perf_counter() - t0
            else:
                pending_taps = {l: batch_taps[l][n_commit - 1:n_commit] for l in batch_taps}

            token = next_token
