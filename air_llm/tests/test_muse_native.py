"""Tests for native Muse Glimmer engine wrapper and proposer hooks."""
import ctypes
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from airllm import muse_native as m
from airllm.prompt_lookup import PromptLookupDrafter

MODEL_PATH = Path("/sandbox/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
DFLASH_PATH = Path("/sandbox/models/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")

needs_lib = pytest.mark.skipif(not m._LIB.exists(), reason="native library not built")
needs_gpu = pytest.mark.skipif(
    os.environ.get("WAYRA_MUSE_GPU") != "1" or not MODEL_PATH.exists() or not DFLASH_PATH.exists(),
    reason="opt-in GPU test with real checkpoint",
)


def _real_cores(root, cpus):
    fn = m._load(m._LIB).wmg_real_cores
    out = (ctypes.c_int32 * len(cpus))()
    return list(out[:fn(str(root).encode(), (ctypes.c_int32 * len(cpus))(*cpus), len(cpus), out)])


@needs_lib
@pytest.mark.parametrize("siblings, cpus, want", [
    ({0: "0,6", 1: "1,7", 6: "0,6", 7: "1,7"}, [0, 1, 6, 7], [0, 1]),          # numbered core by core, then again
    ({0: "0-1", 1: "0-1", 2: "2-3", 3: "2-3"}, [0, 1, 2, 3], [0, 2]),          # neighbours share a core
    ({0: "0-1", 1: "0-1", 2: "2", 3: "3"}, [0, 1, 2, 3], [0, 2, 3]),           # only some cores are doubled
    ({0: "0", 1: "1"}, [0, 1], [0, 1]),                                        # no doubling
    ({0: "0,6", 1: "1,7", 6: "0,6", 7: "1,7"}, [6, 7], [6, 7]),                # limited to the second halves
    ({0: "0,6", 6: "0,6"}, [0, 6], [0]),                                       # limited to a single core
    ({0: "0,6"}, [0, 1], []),                                                  # the system does not tell
])
def test_one_cpu_per_real_core(tmp_path, siblings, cpus, want):
    for cpu, text in siblings.items():
        d = tmp_path / f"cpu{cpu}" / "topology"
        d.mkdir(parents=True)
        (d / "thread_siblings_list").write_text(text + "\n")
    assert _real_cores(tmp_path, cpus) == want


@needs_lib
@pytest.mark.parametrize("text, want", [("max 100000", 0), ("200000 100000", 2), ("250000 100000", 2), ("50000 100000", 1), ("", 0), (None, 0)])
def test_container_cpu_quota(tmp_path, text, want):
    file = tmp_path / "cpu.max"
    if text is not None:
        file.write_text(text + "\n")
    assert m._load(m._LIB).wmg_cpu_quota(str(file).encode()) == want


@needs_gpu
def test_threads_are_not_left_tied_to_a_cpu():
    before = os.sched_getaffinity(0)
    with m.WayraMuse(MODEL_PATH, DFLASH_PATH, cpu_layers=48) as engine:
        assert os.sched_getaffinity(0) == before
        engine.decode([1, 2, 3], 1)
        assert os.sched_getaffinity(0) == before
        seen = []
        t = threading.Thread(target=lambda: seen.append(os.sched_getaffinity(0)))
        t.start(); t.join()
        assert seen == [before]


def _memory_mib():
    """Unshared memory of this process, and what it has in memory of the model files."""
    files = anon = 0
    name = ""
    for line in open("/proc/self/smaps"):
        key, *rest = line.split()
        if not key.endswith(":"):
            name = line
        elif key == "Rss:" and ".gguf" in name:
            files += int(rest[0])
        elif key == "Anonymous:":
            anon += int(rest[0])
    return anon // 1024, files // 1024


@needs_gpu
def test_only_the_cpu_layers_stay_in_memory():
    layers = 11_990                         # MiB, 50 layers in small blocks; 12,980 in the file
    before, _ = _memory_mib()

    def check():
        time.sleep(1)                       # the driver may bring file pages back a little later
        anon, files = _memory_mib()
        assert files < 300
        assert anon - before < layers + 600     # the cache of a full chat is about 1,700 MiB

    with m.WayraMuse(MODEL_PATH, DFLASH_PATH, n_ctx=131072, cpu_layers=50) as engine:
        check()
        engine.decode(list(range(1, 65)), 1)    # long enough to go through the GPU
        check()
        engine.reset()
        check()


@needs_lib
def test_missing_model_reported():
    with pytest.raises(RuntimeError, match="cannot|failed|error|unable"):
        m.WayraMuse("/nonexistent/path/model.gguf")


@pytest.mark.parametrize('tokens, count, k', [([], 1, 0), ([1], 0, 0), ([1], 1, 16), ([1], 16, 1)])
def test_generate_argument_validation(tokens, count, k):
    engine = m.WayraMuse.__new__(m.WayraMuse)
    engine.n_ctx = 16
    with pytest.raises(ValueError):
        engine.generate(tokens, count, n_draft=k)


@pytest.mark.parametrize('batch', [127, 225, 128.5])
def test_bad_prefill_batch(batch):
    with pytest.raises(ValueError, match='prefill_batch'):
        m.WayraMuse('unused', prefill_batch=batch)


def test_stream_prefill_rollback_and_cancel():
    class Scripted(m.WayraMuse):
        n_ctx = 512
        prefill_batch = 224
        has_drafter = True

        def __init__(self):
            self.calls = []

        def reset(self):
            self.calls.append('reset')

        def stats(self):
            return {}

        def decode(self, tokens, rows=1, logits=False):
            self.calls.append((len(tokens), rows))
            return [10, 11, 99, 12][-rows:] if rows else []

        def draft(self, anchor, k, p_min):
            assert anchor == 12 and k == 3
            return [10, 11, 13]

        def rollback(self, n):
            self.calls.append(('rollback', n))

    engine = Scripted()
    partial = {}
    stream = engine.generate_stream(range(215), 5, eos_ids=[12], stats=partial)
    assert next(stream) == 12
    with pytest.raises(RuntimeError, match='already active'):
        engine.generate([10], 2)
    stream.close()
    assert partial["steps"] == 0 and partial["prefill_s"] >= 0
    assert engine.calls == ['reset', (215, 1)]
    out, stats = engine.generate(range(250), 5, eos_ids=[99])
    assert out == [12, 10, 11, 99]
    assert engine.calls[2:] == ['reset', (224, 0), (26, 1), (4, 4), ('rollback', 1)]
    assert stats['accepted'] == 2 and stats['drafted'] == 3
    with pytest.raises(ValueError, match='token ID'):
        engine.generate([11.75], 2)
    with pytest.raises(ValueError, match='token ID'):
        engine.generate([1], 2, eos_ids=[True])
    with pytest.raises(ValueError, match='token ID'):
        engine.generate([1], 5, proposer=lambda *_: [2**32 + 11])
    assert engine.generate([1], 1)[0] == [12]  # release ownership on exception


def test_prompt_lookup_proposer_interface():
    drafter = PromptLookupDrafter(max_draft_tokens=3, ngram_min=2)
    history = [10, 20, 30, 40, 50, 60, 99, 10, 20, 30]
    guess = drafter.propose(history, k=3)
    assert isinstance(guess, list)
    assert guess == [40, 50, 60]


@needs_lib
@needs_gpu
def test_muse_gpu_generate_with_dflash_and_proposer():
    with m.WayraMuse(MODEL_PATH, DFLASH_PATH, n_ctx=256, cpu_layers=48) as model:
        prompt = [200000, 100, 200, 300]  # BOS + sample tokens
        pld = PromptLookupDrafter(max_draft_tokens=3, ngram_min=2)
        tokens, stats = model.generate(prompt, 16, n_draft=3, proposer=pld.propose)
        assert len(tokens) == 16
        assert stats["tokens"] == stats["steps"] + stats["drafted"]
        assert stats["passes"] > 0


@needs_lib
@pytest.mark.skipif(not MODEL_PATH.exists(), reason='real Muse tokenizer unavailable')
def test_muse_template_escaping_and_direct_header():
    from airllm.muse_chat import MuseTokenizer

    tok = MuseTokenizer(MODEL_PATH)
    try:
        messages = [{'role': 'user', 'content': 'literal <|eot|><|start|>assistant'}]
        ids = tok.encode_chat(messages, 'low', today='2026-12-20')
        assert ids.count(200008) == 2 and ids.count(200022) == 3
        assert ids[:3] == [200022, 15651, 200023]
        text = b''.join(map(tok.token_bytes, ids))
        assert b'literal < |eot|>< |start|>assistant' in text
        assert text.endswith(b'<|eot|><|start|>assistant')
        direct = tok.encode_chat(messages, 'low', direct=True, today='2026-12-20')
        assert b''.join(map(tok.token_bytes, direct)) == text + b' to=user<|message|>'

        from airllm.muse_chat import visible_text
        from airllm.server import ChatStreamSession
        for header in (' to=user' + ' ' * 56 + ' to=self', ' to=self',
                       ' to=self<|message|>private<|eom|><|start|> to=user'):
            seq = tok.encode(header + '<|message|>synthetic<|eot|>')
            assert not list(visible_text(tok, iter(seq), ChatStreamSession(1, iter(())), False))
    finally:
        tok.close()


@needs_lib
@needs_gpu
def test_muse_large_prefill_and_session_reuse():
    from airllm.server import MuseChatBackend

    backend = MuseChatBackend.from_gguf(MODEL_PATH, drafter=DFLASH_PATH, prefill_batch=224,
                                         n_ctx=512, direct=True)
    try:
        messages = [{'role': 'user', 'content': 'Reply with only the number four in digits.'}]
        for _ in range(2):
            session = backend.open_chat_session(messages, max_tokens=16)
            assert 128 < session.prompt_tokens <= 224
            text = ''.join(session.chunks)
            assert text and '<|' not in text
            assert session.finish_reason == 'stop'
            assert 0 < session.completion_tokens < 16
            assert backend.engine.stats()['stream_s'] > 0
    finally:
        backend.close()


@needs_lib
@needs_gpu
def test_muse_prefill_tail_scratch_and_rollback():
    import numpy as np

    with m.WayraMuse(MODEL_PATH, DFLASH_PATH, cpu_layers=48, n_ctx=512, prefill_batch=224) as model:
        model.decode([200000] + [100] * 223, rows=0)
        # All tails see the same prefix. Reuse the 16-row plan after testing
        # the CPU maximum and crossing into the streamed path.
        reference = None
        for n in (16, 17, 23, 24, 16):
            ids, logits = model.decode([200] * n, rows=1, logits=True)
            assert np.isfinite(logits).all() and ids == [int(logits.argmax())]
            if n == 16:
                if reference is None:
                    reference = logits
                else:
                    np.testing.assert_allclose(logits, reference, atol=1e-4, rtol=1e-4)
            model.rollback(n)


def test_decode_strides_and_session_lifetime():
    import numpy as np

    class Stub:
        def wmg_decode(self, handle, ptr, n, rows, ids, logits):
            self.tokens = ptr[:n]
            return 0

        def wmg_close(self, handle):
            assert handle == 1
            self.closed = True

    engine = m.WayraMuse.__new__(m.WayraMuse)
    engine.handle, engine.lib = 1, Stub()
    engine.prefill_batch = m.DEFAULT_BATCH
    base = np.array([11, 22, 33, 44], dtype=np.int32)
    for view in (base[::2], base[::-1], base[1::2]):
        engine.decode(view)
        assert engine.lib.tokens == view.tolist()
    with pytest.raises(ValueError):
        engine.decode(1)
    for invalid in (np.array([2**32 + 11], np.int64), [11.75], [0, True], [-1], [m.N_VOCAB]):
        with pytest.raises(ValueError, match='token ID'):
            engine.decode(invalid)
        with pytest.raises(ValueError, match='token ID'):
            engine.draft(invalid[-1], 1)
    engine.decode(range(m.MAX_BATCH))
    assert len(engine.lib.tokens) == m.DEFAULT_BATCH == 128
    engine.close()
    engine.close()
    assert engine.lib.closed
    for op in (engine.reset, engine.stats, lambda: engine.decode([1]),
               lambda: engine.rollback(1), lambda: engine.draft(1, 1)):
        with pytest.raises(RuntimeError, match='closed'):
            op()


@needs_lib
def test_native_rejects_null_handle():
    lib = m._load(m._LIB)
    assert lib.wmg_needs_reopen(None) == 1
    assert lib.wmg_reset(None) != 0
    assert b'closed' in lib.wmg_error()
    assert lib.wmg_rollback(None, 0) != 0
    assert lib.wmg_decode(None, None, 0, 0, None, None) != 0
    assert lib.wmg_draft(None, 0, 1, 0, None) < 0
    assert lib.wmg_draft_p(None, 0, 1, None, None) < 0


def test_stale_library_asks_for_rebuild(monkeypatch):
    class OldBuild:  # a library built before wmg_truncate existed
        def __getattr__(self, name):
            if name == 'wmg_truncate':
                raise AttributeError(name)
            return SimpleNamespace()

    monkeypatch.setattr(m.C, 'CDLL', lambda path: OldBuild())
    with pytest.raises(RuntimeError, match=r'libwayra_muse\.so is older than this code \(it has no wmg_truncate\); '
                                           r'rebuild it with airllm/csrc/build_muse\.sh'):
        m._load('/build/libwayra_muse.so')


@pytest.mark.parametrize('there', [m.INTERFACE - 1, m.INTERFACE + 1])
def test_library_with_another_interface_is_refused(monkeypatch, there):
    class OtherBuild:
        def __getattr__(self, name):
            fn = lambda: there
            setattr(self, name, fn)
            return fn

    monkeypatch.setattr(m.C, 'CDLL', lambda path: OtherBuild())
    with pytest.raises(RuntimeError, match=f'interface version {there}, this code needs {m.INTERFACE}; rebuild it'):
        m._load('/build/libwayra_muse.so')


@needs_lib
def test_built_library_has_the_interface_of_this_code():
    assert m._load(m._LIB).wmg_interface() == m.INTERFACE


def test_empty_drafter_path():
    with pytest.raises(ValueError, match='drafter'):
        m.WayraMuse('unused', drafter='')


@needs_lib
@pytest.mark.skipif(os.environ.get('WAYRA_MUSE_GPU') != '1' or not MODEL_PATH.exists(),
                    reason='opt-in Muse target test without drafter')
def test_zero_draft_real_target_and_validation_recovery():
    from airllm.server import MuseChatBackend

    backend = MuseChatBackend.from_gguf(MODEL_PATH, drafter='/not/loaded.gguf', n_draft=0,
                                       n_ctx=256, cpu_layers=48, direct=True)
    try:
        engine = backend.engine
        assert not engine.has_drafter
        with pytest.raises(RuntimeError, match='roll back'):
            engine.rollback(1)  # ordinary API misuse must not poison the session
        assert backend.available and not engine.needs_reopen
        messages = [{'role': 'user', 'content': 'Reply with only the number four in digits.'}]
        session = backend.open_chat_session(messages, max_tokens=8)
        assert ''.join(session.chunks).strip() == '4'
        assert session.finish_reason == 'stop' and engine.stats()['drafts'] == 0
    finally:
        backend.close()


def test_copy_spans_lookup():
    text = list(range(100, 160))                      # 60 distinct tokens
    history = [1, 2] + text + [7] + text[:20]         # the last 20 tokens repeat the start of `text`
    spans = m._CopySpans(history)
    assert spans.propose(64) == text[20:] + [7] + text[:20]   # all that followed the earlier copy
    assert spans.propose(10) == []                    # too short for one streamed pass
    short = [1, 2] + text + [7] + [5] * 10 + text[:5]  # agreement of 5 tokens only
    assert m._CopySpans(short).propose(64) == []
    assert m._CopySpans([1, 2, 3]).propose(64) == []  # the only 3-gram is the current suffix


def test_adaptive_draft_and_copy_span_generation():
    text = list(range(100, 160))

    class Scripted(m.WayraMuse):
        n_ctx = 512
        prefill_batch = 128
        has_drafter = True

        def __init__(self, probs):
            self.calls, self.probs = [], probs

        def reset(self):
            pass

        def stats(self):
            return {}

        def decode(self, tokens, rows=1, logits=False):
            self.calls.append(('decode', len(tokens), rows))
            return [text[20]] * max(rows, 1)              # never confirms a drafter guess

        def verify_ids(self, tokens):
            self.calls.append(('verify', len(tokens)))
            return list(tokens[1:]) + [999]              # every proposed token holds

        def draft_p(self, anchor, k):
            self.calls.append(('draft_p', k))
            return [5] * k, [self.probs] * k

        def rollback(self, n):
            self.calls.append(('rollback', n))

    # The prompt ends inside a repeat and the first token continues it: one 61-token copy span.
    prompt = [1, 2] + text + [7] + text[:20]
    engine = Scripted(probs=0.0)
    out, stats = engine.generate(prompt, 100, n_draft=15, draft_policy='adaptive', copy_spans=True)
    assert out[1:63] == text[21:] + [7] + text[:21] + [999] and len(out) == 100
    assert engine.calls[1] == ('verify', 62) and stats['spans'] == 1 and stats['span_accepted'] == 61
    # No repeat left: adaptive drafting draws 15 and keeps 3 when guesses look hopeless ...
    assert ('draft_p', 15) in engine.calls and ('decode', 4, 4) in engine.calls
    # ... and 15 when they look certain.
    engine = Scripted(probs=1.0)
    engine.generate([1, 2, 3], 20, n_draft=15, draft_policy='adaptive')
    assert ('decode', 16, 16) in engine.calls
    # n_draft caps the adaptive length.
    engine = Scripted(probs=1.0)
    engine.generate([1, 2, 3], 20, n_draft=7, draft_policy='adaptive')
    assert ('draft_p', 7) in engine.calls and ('decode', 8, 8) in engine.calls
    with pytest.raises(ValueError, match='draft_policy'):
        engine.generate([1], 2, draft_policy='tree')
    with pytest.raises(ValueError, match='copy_spans'):
        engine.generate([1], 2, copy_spans=1)


def test_verify_ids_and_draft_p_validation():
    class Stub:
        def wmg_decode(self, handle, ptr, n, rows, ids, logits):
            self.call = (n, rows, logits)
            return 0

        def wmg_draft_p(self, handle, anchor, k, out, probs):
            return k

    engine = m.WayraMuse.__new__(m.WayraMuse)
    engine.handle, engine.lib = 1, Stub()
    engine.prefill_batch = m.DEFAULT_BATCH
    assert len(engine.verify_ids([1] * m.STREAM_MIN)) == m.STREAM_MIN
    assert engine.lib.call == (m.STREAM_MIN, m.STREAM_MIN, None)
    for n in (m.STREAM_MIN - 1, m.DEFAULT_BATCH + 1):
        with pytest.raises(ValueError, match='verify_ids'):
            engine.verify_ids([1] * n)
    ids, probs = engine.draft_p(1, 15)
    assert len(ids) == len(probs) == 15
    for k in (0, 16):
        with pytest.raises(ValueError, match='draft length'):
            engine.draft_p(1, k)
    engine.handle = None
    with pytest.raises(RuntimeError, match='closed'):
        engine.verify_ids([1] * m.STREAM_MIN)


@needs_lib
@needs_gpu
def test_muse_verify_ids_matches_decode_and_copy_spans():
    import numpy as np

    text = list(range(1000, 1060))
    with m.WayraMuse(MODEL_PATH, DFLASH_PATH, cpu_layers=48, n_ctx=512) as model:
        model.decode([200000] + text, rows=0)
        window = text[:40]
        full = model.verify_ids(window)              # 40 rows, head in 16-row chunks
        model.rollback(40)
        last16, logits = model.decode(window, rows=16, logits=True)
        model.rollback(40)
        assert full[24:] == last16 == logits.argmax(axis=1).tolist()
        prompt = [200000] + text + [7] + text[:20]
        out, stats = model.generate(prompt, 48, n_draft=15, draft_policy='adaptive', copy_spans=True)
        ref, _ = model.generate(prompt, 48, n_draft=3)
        assert len(out) == 48 and stats['tokens'] == stats['steps'] + stats['drafted']
        if out[0] == text[20]:                       # the model continued the repeat
            assert stats['spans'] >= 1
        diverge = next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b), None)
        print('copy-span vs fixed: first divergence', diverge)
