"""Text-only Muse Glimmer 1.5 template and recipient framing for the HTTP server."""
import codecs
import ctypes as C
import os
from datetime import date

from ._native_runtime import shim_path
from .muse_native import N_VOCAB, _LIB


class MuseTokenizer:
    """Use the target GGUF's vocabulary and template, never the drafter's."""

    def __init__(self, path):
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        self.lib = lib = C.CDLL(str(shim_path(_LIB)))
        ptr, string, integer, boolean = C.c_void_p, C.c_char_p, C.c_int32, C.c_bool
        for name, result, args in (
            ('wmg_vocab_open', ptr, [string]),
            ('wmg_error', string, []),
            ('llama_model_free', None, [ptr]),
            ('llama_model_get_vocab', ptr, [ptr]),
            ('llama_model_chat_template', string, [ptr, string]),
            ('llama_vocab_n_tokens', integer, [ptr]),
            ('llama_vocab_is_eog', boolean, [ptr, integer]),
            ('llama_tokenize', integer, [ptr, string, integer, C.POINTER(integer), integer, boolean, boolean]),
            ('llama_token_to_piece', integer, [ptr, integer, string, integer, integer, boolean]),
        ):
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = result, args
        self.model = lib.wmg_vocab_open(os.fsencode(path))
        if not self.model:
            raise RuntimeError(lib.wmg_error().decode())
        try:
            self.vocab = lib.llama_model_get_vocab(self.model)
            template = lib.llama_model_chat_template(self.model, None)
            if not self.vocab or lib.llama_vocab_n_tokens(self.vocab) != N_VOCAB or not template:
                raise ValueError('Expected Muse Glimmer 1.5 vocabulary and chat template')
            self.eog_ids = tuple(i for i in range(N_VOCAB) if lib.llama_vocab_is_eog(self.vocab, i))
            self.controls = {}
            for marker in ('<|start|>', '<|message|>', '<|eom|>', '<|eot|>'):
                ids = self.encode(marker)
                if len(ids) != 1 or self.token_bytes(ids[0]) != marker.encode():
                    raise ValueError(f'Missing Muse control token {marker}')
                self.controls[ids[0]] = marker
            if not any(self.controls.get(i) == '<|eot|>' for i in self.eog_ids):
                raise ValueError('Muse end-of-turn token is not marked as EOG')
            # The generation tags annotate training spans, not inference text.
            source = template.decode().replace('{%- generation %}', '').replace('{%- endgeneration %}', '')
            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
            self.template = env.from_string(source)
        except Exception:
            self.close()
            raise

    def encode(self, text):
        if not self.vocab:
            raise RuntimeError('Muse tokenizer is closed')
        raw = text.encode('utf-8')
        ids = (C.c_int32 * (len(raw) + 1))()
        n = self.lib.llama_tokenize(self.vocab, raw, len(raw), ids, len(ids), False, True)
        if n < 0:
            raise ValueError('Muse tokenization failed')
        return ids[:n]

    def encode_chat(self, messages, effort, direct=False, today=None):
        # As in the GGUF /apply-template path: no extra BOS. The template
        # escapes user text; only template-generated markers are structural.
        text = self.template.render(messages=messages, add_generation_prompt=True, bos_token='',
                                    current_date=today or date.today().isoformat(), reasoning_effort=effort)
        if direct:
            text += ' to=user<|message|>'
        return self.encode(text)

    def token_bytes(self, tid):
        if not self.vocab:
            raise RuntimeError('Muse tokenizer is closed')
        buf = C.create_string_buffer(128)
        n = self.lib.llama_token_to_piece(self.vocab, tid, buf, len(buf), 0, True)
        if n < 0:
            buf = C.create_string_buffer(-n)
            n = self.lib.llama_token_to_piece(self.vocab, tid, buf, len(buf), 0, True)
        if n < 0:
            raise RuntimeError('Muse token decoding failed')
        return buf.raw[:n]

    def close(self):
        if self.model:
            self.lib.llama_model_free(self.model)
            self.model = self.vocab = None


def visible_text(tokenizer, tokens, session, direct):
    """Emit only assistant-to-user text. Never stream self or incomplete headers."""
    # The template has supplied "assistant" only for the first frame.
    # Match a complete literal, never a truncated header or a roleless restart.
    remaining = None if direct else b' to=user'
    visible = direct
    decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
    try:
        for tid in tokens:
            if session.on_progress is not None:
                session.on_progress()
            if tid in tokenizer.eog_ids:
                break
            session.completion_tokens += 1  # includes generated framing and hidden tokens
            control = tokenizer.controls.get(tid)
            if control:
                if visible:
                    tail = decoder.decode(b'', final=True)
                    decoder.reset()
                    if tail:
                        yield tail
                visible = control == '<|message|>' and remaining == b''
                remaining = b'assistant to=user' if control == '<|start|>' else None
            elif remaining is not None:
                piece = tokenizer.token_bytes(tid)
                remaining = remaining[len(piece):] if piece and remaining.startswith(piece) else None
            elif visible:
                piece = decoder.decode(tokenizer.token_bytes(tid))
                if piece:
                    yield piece
        else:
            session.finish_reason = 'length'
        tail = decoder.decode(b'', final=True)
        if tail:
            yield tail
    finally:
        if hasattr(tokens, 'close'):
            tokens.close()
