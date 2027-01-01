"""KV reuse across Muse requests, against a fake native library that mirrors the engine's sequence state.

The fake keeps n_past, the last batch, ring cells (position % ring) and the rows saved from them like
wayra_muse.cpp, applies the same truncation check, and fails loudly if a position is ever read from a cell it does not own. Its toy model
mostly copies the oldest token it can see, so a token held in the wrong cell reaches the output; every
reuse result is compared with a fresh run.
"""
import os
import random
from pathlib import Path

import pytest

from airllm import muse_native as m

V, W, EOS = 50, 32, 7      # toy vocabulary, attention window, an end token used by some tests


class FakeLib:
    def __init__(self, n_ctx=4096, batch=128, history=4096):
        self.n_ctx, self.history = n_ctx, history   # history: how many overwritten positions are kept
        self.ring = min(n_ctx + batch, W + batch)   # as the engine: min(pad(n_ctx + batch), WINDOW + batch)
        self.refused, self.fail_after, self.err = 0, None, b''
        self.calls = []
        self.wmg_reset(None)
        self.calls.clear()

    def _token(self, p, extra):
        if p in extra:
            return extra[p]
        pos, tok = self.cells[p % self.ring]
        assert pos == p, f'position {p} was read from a cell holding {pos}'
        return tok

    def _next(self, q, extra=None):
        window = [self._token(p, extra or {}) for p in range(max(0, q - W + 1), q + 1)]
        if q % 37:
            return window[0]                        # copy: the sequence repeats with period W - 1
        h = 17
        for t in window:
            h = (h * 1000003 + t + 1) % (1 << 61)
        return h % V

    def wmg_reset(self, h):
        self.calls.append(('reset',))
        self.cells = [(-1, None)] * self.ring
        self.dpos = [-1] * self.ring
        self.saved, self.dsaved = {}, {}            # slot -> (position, token) and slot -> position
        self.n_past = self.last = 0
        return 0

    def _save(self, n, target):
        for p in range(self.n_past, self.n_past + n):
            pos, tok = self.cells[p % self.ring]
            if self.history and target and 0 <= pos < self.n_past:
                self.saved[pos % self.history] = (pos, tok)
            pos = self.dpos[p % self.ring]
            if self.history and 0 <= pos < self.n_past:
                self.dsaved[pos % self.history] = pos

    def wmg_decode(self, h, tok, n, rows, ids, logits):
        if self.fail_after is not None:
            self.fail_after -= 1
            if self.fail_after < 0:
                self.fail_after, self.err = None, b'injected failure'
                return 1
        toks = [tok[i] for i in range(n)]
        self.calls.append(('decode', toks, rows))
        assert self.n_past + n <= self.n_ctx
        p0 = self.n_past
        self._save(n, True)
        for i, t in enumerate(toks):                # the whole batch is written before anything is read
            self.cells[(p0 + i) % self.ring] = (p0 + i, t)
            self.dpos[(p0 + i) % self.ring] = p0 + i
        for j in range(rows):
            ids[j] = self._next(p0 + n - rows + j)
        self.n_past, self.last = self.n_past + n, n
        return 0

    def wmg_rollback(self, h, n):
        self.calls.append(('rollback', n))
        if not 0 <= n <= self.last:
            self.err = b'can only roll back tokens of the last batch'
            return 1
        self.n_past, self.last = self.n_past - n, self.last - n
        return 0

    def wmg_truncate(self, h, expected, keep):
        self.calls.append(('truncate', expected, keep))
        if expected != self.n_past or not 0 <= keep <= self.n_past:
            self.err = b'cached length does not match the session'
            return -1
        for p in range(max(0, keep - W + 1), keep):
            slot = p % self.history if self.history else None
            if (self.cells[p % self.ring][0] != p and self.saved.get(slot, (-1,))[0] != p) or \
                    (self.dpos[p % self.ring] != p and self.dsaved.get(slot, -1) != p):
                self.refused += 1
                return 0
        for p in range(max(0, keep - W + 1), keep):
            if self.cells[p % self.ring][0] != p:
                self.cells[p % self.ring] = self.saved[p % self.history]
            self.dpos[p % self.ring] = p
        self.saved = {k: v for k, v in self.saved.items() if v[0] < keep}
        self.dsaved = {k: v for k, v in self.dsaved.items() if v < keep}
        self.n_past, self.last = keep, 0
        return 1

    def _draft(self, anchor, k, out, probs=None):
        p0, extra = self.n_past, {self.n_past: anchor}
        for i in range(k):
            t = self._next(p0 + i, extra)
            if i % 5 == 4:
                t = (t + 1) % V                     # the drafter is sometimes wrong
            extra[p0 + i + 1] = out[i] = t
            if probs is not None:
                probs[i] = 0.9
        self._save(k + 1, False)
        for i in range(k + 1):                      # the engine's drafter writes scratch cells too
            self.dpos[(p0 + i) % self.ring] = p0 + i
        return k

    def wmg_draft(self, h, anchor, k, p_min, out):
        return self._draft(anchor, k, out)

    def wmg_draft_p(self, h, anchor, k, out, probs):
        return self._draft(anchor, k, out, probs)

    def wmg_stats(self, h, out):
        for i in range(len(m._STATS)):
            out[i] = 0.0

    def wmg_needs_reopen(self, h):
        return 0

    def wmg_error(self):
        return self.err

    def wmg_close(self, h):
        pass


def engine(n_ctx=4096, drafter=True, history=4096):
    e = m.WayraMuse.__new__(m.WayraMuse)
    e.handle, e.lib, e.needs_reopen = 1, FakeLib(n_ctx, history=history), False
    e.n_ctx, e.prefill_batch, e.has_drafter = n_ctx, 128, drafter
    return e


def fresh(prompt, n, **kw):
    out, _ = engine().generate(prompt, n, **kw)
    return out


def tokens(rng, n):
    return [rng.randrange(V) for _ in range(n)]


def since(lib, mark):
    return lib.calls[mark:]


KW = dict(n_draft=15, draft_policy='adaptive', copy_spans=True)


def test_reuse_keeps_the_shared_prefix_and_prefills_only_the_rest():
    rng = random.Random(1)
    e, p1 = engine(), tokens(rng, 100)
    out1, st1 = e.generate(p1, 30, reuse_cache=True, **KW)
    assert st1['reused'] == 0 and out1 == fresh(p1, 30, **KW)
    record = e._cached
    assert record == p1 + out1[:-1]                 # the last output token has not been decoded yet
    p2 = p1 + out1 + tokens(rng, 5)
    mark = len(e.lib.calls)
    out2, st2 = e.generate(p2, 30, reuse_cache=True, **KW)
    calls = since(e.lib, mark)
    assert calls[0] == ('truncate', len(record), len(record)) and st2['reused'] == len(record)
    assert calls[1] == ('decode', p2[len(record):], 1)
    assert out2 == fresh(p2, 30, **KW)


@pytest.mark.parametrize('case', ['same', 'diverge', 'unrelated', 'short'])
def test_reuse_prefix_cases(case):
    rng = random.Random(2)
    e, p1 = engine(), tokens(rng, 80)
    e.generate(p1, 20, reuse_cache=True, **KW)
    p2 = {'same': p1, 'diverge': p1[:50] + tokens(rng, 30), 'unrelated': [(p1[0] + 1) % V] + p1[1:],
          'short': p1[:1]}[case]
    keep = {'same': len(p1) - 1, 'diverge': 50, 'unrelated': 0, 'short': 0}[case]
    if case == 'diverge':
        while p2[50] == p1[50]:
            p2[50] = (p2[50] + 1) % V
    mark = len(e.lib.calls)
    out2, st2 = e.generate(p2, 20, reuse_cache=True, **KW)
    calls = since(e.lib, mark)
    assert st2['reused'] == keep and out2 == fresh(p2, 20, **KW)
    if keep:
        assert calls[0][0] == 'truncate' and calls[0][2] == keep and calls[1] == ('decode', p2[keep:], 1)
    else:
        assert calls[0] == ('reset',) and not any(c[0] == 'truncate' for c in calls)


def test_reuse_off_still_records_and_reuse_can_follow():
    rng = random.Random(3)
    e, p1 = engine(), tokens(rng, 60)
    out1, _ = e.generate(p1, 20)
    assert e._cached == p1 + out1[:-1]
    p2 = p1 + out1 + [1, 2]
    out2, st2 = e.generate(p2, 20, reuse_cache=True)
    assert st2['reused'] == len(p1) + len(out1) - 1 and out2 == fresh(p2, 20)
    mark = len(e.lib.calls)
    e.generate(p2, 20)                              # reuse off: always a reset and a full prefill
    assert since(e.lib, mark)[0] == ('reset',)


@pytest.mark.parametrize('call', ['decode', 'rollback', 'verify_ids', 'reset', 'close'])
def test_low_level_calls_drop_the_record(call):
    rng = random.Random(4)
    e, p1 = engine(), tokens(rng, 60)
    out1, _ = e.generate(p1, 20, reuse_cache=True, **KW)
    {'decode': lambda: e.decode([1, 2], 1), 'rollback': lambda: e.rollback(0),
     'verify_ids': lambda: e.verify_ids([3] * m.STREAM_MIN), 'reset': e.reset, 'close': e.close}[call]()
    assert e._cached == ([] if call == 'reset' else None)
    if call == 'close':
        return
    p2 = p1 + out1 + [5]
    mark = len(e.lib.calls)
    out2, st2 = e.generate(p2, 20, reuse_cache=True, **KW)
    assert since(e.lib, mark)[0] == ('reset',) and st2['reused'] == 0 and out2 == fresh(p2, 20, **KW)


@pytest.mark.parametrize('end', ['exhaust', 'close'])
@pytest.mark.parametrize('call', ['reset', 'decode'])
def test_calls_while_a_stream_is_suspended_drop_its_record(call, end):
    rng = random.Random(5)
    e, p1 = engine(), tokens(rng, 60)
    stream = e.generate_stream(p1, 40, reuse_cache=True, **KW)
    next(stream), next(stream)
    if call == 'reset':                             # other tokens, same length: a length check alone would pass
        n = e.lib.n_past
        e.reset()
        e.decode(tokens(rng, n), 1)
    else:
        e.decode([1], 1)
    list(stream) if end == 'exhaust' else stream.close()
    assert e._cached is None
    mark = len(e.lib.calls)
    out2, st2 = e.generate(p1, 20, reuse_cache=True, **KW)
    assert since(e.lib, mark)[0] == ('reset',) and out2 == fresh(p1, 20, **KW)


def test_cancelled_stream_keeps_what_it_committed():
    rng = random.Random(6)
    e, p1 = engine(), tokens(rng, 90)
    full = fresh(p1, 60, **KW)
    stream = e.generate_stream(p1, 60, reuse_cache=True, **KW)
    got = [next(stream) for _ in range(17)]
    stream.close()
    assert got == full[:17]
    record = e._cached
    assert record[:len(p1) + 16] == p1 + got[:-1] and len(record) == e.lib.n_past
    p2 = p1 + got + tokens(rng, 4)
    out2, st2 = e.generate(p2, 30, reuse_cache=True, **KW)
    assert st2['reused'] >= len(p1) + 16 and out2 == fresh(p2, 30, **KW)


def test_native_error_drops_the_record():
    rng = random.Random(7)
    e, p1 = engine(), tokens(rng, 60)
    out1, _ = e.generate(p1, 20, reuse_cache=True, **KW)
    p2 = p1 + out1 + [3]
    e.lib.fail_after = 2
    with pytest.raises(RuntimeError, match='injected failure'):
        e.generate(p2, 30, reuse_cache=True, **KW)
    assert e._cached is None
    mark = len(e.lib.calls)
    out3, st3 = e.generate(p2, 30, reuse_cache=True, **KW)
    assert since(e.lib, mark)[0] == ('reset',) and out3 == fresh(p2, 30, **KW)


def test_long_replies_can_be_cut_off_after_the_ring_wrapped():
    # A chat: the client drops each reply's hidden start, so every request diverges where the last reply began.
    rng = random.Random(15)
    e, prompt = engine(), tokens(rng, 300)
    for turn in range(6):
        out, st = e.generate(prompt, 200, reuse_cache=True, **KW)
        assert out == fresh(prompt, 200, **KW) and e.lib.refused == 0
        assert st['reused'] == (len(prompt) - added if turn else 0)
        extra = [(out[0] + 1) % V] + out[60:] + tokens(rng, 20)
        added, prompt = len(extra), prompt + extra


def test_ring_wrap_refuses_lost_prefixes_and_accepts_recent_ones():
    rng = random.Random(8)
    e, p1 = engine(history=16), tokens(rng, 300)    # ring is W + 128 = 160 cells, so it has wrapped
    out1, _ = e.generate(p1, 40, reuse_cache=True, **KW)
    record = e._cached
    p2 = p1[:20] + tokens(rng, 10)
    mark = len(e.lib.calls)
    out2, st2 = e.generate(p2, 20, reuse_cache=True, **KW)
    calls = since(e.lib, mark)
    assert calls[0] == ('truncate', len(record), 20) and calls[1] == ('reset',) and e.lib.refused == 1
    assert st2['reused'] == 0 and out2 == fresh(p2, 20, **KW)
    e.generate(p1, 40, reuse_cache=True, **KW)
    record = e._cached
    p3 = record[:-10] + [(record[-10] + 1) % V]
    out3, st3 = e.generate(p3, 20, reuse_cache=True, **KW)
    assert st3['reused'] == len(record) - 10 and e.lib.refused == 1 and out3 == fresh(p3, 20, **KW)


@pytest.mark.parametrize('history', [0, 50])
def test_window_bound_is_exact(history):
    # After 300 + 40 positions in 160 cells, the oldest position still in its cell is n_past - 160,
    # and the `history` positions before that one were saved.
    rng = random.Random(9)
    e, p1 = engine(history=history), tokens(rng, 300)
    e.generate(p1, 40, reuse_cache=True, n_draft=0)
    n = e.lib.n_past
    oldest = n - e.lib.ring
    lib = e.lib
    assert lib.cells[oldest % lib.ring][0] == oldest and lib.cells[(oldest - 1) % lib.ring][0] != oldest - 1
    oldest -= history
    state = (list(lib.cells), list(lib.dpos), dict(lib.saved), dict(lib.dsaved), lib.n_past, lib.last)
    assert lib.wmg_truncate(None, n, oldest + W - 1) == 1          # its window starts at `oldest`
    lib.cells, lib.dpos, lib.saved, lib.dsaved, lib.n_past, lib.last = state
    assert lib.wmg_truncate(None, n, oldest + W - 2) == 0          # its window would need oldest - 1


def test_eos_inside_accepted_drafts_is_recorded():
    rng = random.Random(10)
    e = engine()
    body = tokens(rng, W - 1)
    body[5] = EOS
    p1 = [x for x in body if x != EOS] * 3 + body * 3   # the copy model will emit EOS with accepted drafts after it
    out1, _ = e.generate(p1, 60, eos_ids=(EOS,), reuse_cache=True, **KW)
    assert out1[-1] == EOS and out1 == fresh(p1, 60, eos_ids=(EOS,), **KW)
    record = e._cached
    assert len(record) == e.lib.n_past and record[:len(p1) + len(out1) - 1] == p1 + out1[:-1]
    assert len(record) > len(p1) + len(out1) - 1    # the engine holds accepted drafts after the EOS
    p2 = p1 + out1 + tokens(rng, 3)
    out2, st2 = e.generate(p2, 30, eos_ids=(EOS,), reuse_cache=True, **KW)
    assert st2['reused'] >= len(p1) + len(out1) - 1 and out2 == fresh(p2, 30, eos_ids=(EOS,), **KW)


def test_inconsistent_record_fails_loudly_then_recovers():
    rng = random.Random(11)
    e, p1 = engine(), tokens(rng, 50)
    e.generate(p1, 10, reuse_cache=True)
    e._cached = e._cached + [1]                     # a bug elsewhere: the record no longer matches the session
    with pytest.raises(RuntimeError, match='does not match'):
        e.generate(e._cached + [2], 10, reuse_cache=True)
    assert e._cached is None
    out, st = e.generate(p1, 10, reuse_cache=True)
    assert st['reused'] == 0 and out == fresh(p1, 10)


def test_reuse_cache_must_be_bool():
    with pytest.raises(ValueError, match='reuse_cache'):
        engine().generate([1, 2], 2, reuse_cache=1)


@pytest.mark.parametrize('history', [0, 100, 4096])    # nothing, some and everything saved from the ring
def test_randomized_requests_match_fresh_runs(history):
    rng = random.Random(20261221)
    e = engine(history=history)
    seen = dict.fromkeys(['reused', 'cancel', 'error', 'touched', 'between', 'spans', 'beyond_eos'], 0)
    last = []
    for _ in range(220):
        r = rng.random()
        if r < 0.55 and last and len(last) < 700:
            prompt = last + tokens(rng, rng.randint(1, 30))
        elif r < 0.75 and last:
            prompt = last[:rng.randint(1, min(len(last), 700))] + tokens(rng, rng.randint(0, 20))
        else:
            prompt = tokens(rng, rng.randint(1, 260))
        n = rng.randint(1, 50)
        kw = dict(n_draft=rng.choice([0, 3, 15]), draft_policy=rng.choice(['fixed', 'adaptive']),
                  copy_spans=rng.random() < 0.6, eos_ids=rng.choice([(), (EOS,)]))
        expected = fresh(prompt, n, **kw)
        action = rng.random()
        if action < 0.08:
            e.lib.fail_after = rng.randint(0, 3)
            try:
                out, _ = e.generate(prompt, n, reuse_cache=True, **kw)
            except RuntimeError as exc:
                assert 'injected' in str(exc) and e._cached is None
                seen['error'] += 1
                last = prompt
                continue
            finally:
                e.lib.fail_after = None
            assert out == expected
        elif action < 0.22:
            stream = e.generate_stream(prompt, n, reuse_cache=True, **kw)
            got = [t for _, t in zip(range(rng.randint(1, n)), stream)]
            stream.close()
            assert got == expected[:len(got)] and len(e._cached) == e.lib.n_past
            seen['cancel'] += 1
            out = got
        elif action < 0.27:
            stream = e.generate_stream(prompt, n, reuse_cache=True, **kw)
            next(stream)
            e.decode([rng.randrange(V)], 1) if rng.random() < 0.5 else e.reset()
            list(stream)
            assert e._cached is None
            seen['touched'] += 1
            last = prompt
            continue
        else:
            st = {}
            out = list(e.generate_stream(prompt, n, stats=st, reuse_cache=True, **kw))
            assert out == expected
            seen['reused'] += st['reused'] > 0
            seen['spans'] += st['spans'] > 0
            seen['beyond_eos'] += len(e._cached) > len(prompt) + len(out) - 1
            assert len(e._cached) == e.lib.n_past
        last = prompt + out
        if rng.random() < 0.07:
            e.rollback(0) if rng.random() < 0.5 else e.decode([rng.randrange(V)], 0)
            assert e._cached is None
            seen['between'] += 1
    assert all(seen.values()) and (e.lib.refused > 0) == (history < 4096), (seen, e.lib.refused)


# ---- real engine (opt-in): WAYRA_MUSE_GPU=1

MODEL = Path('/sandbox/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf')
DRAFTER = Path('/sandbox/models/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf')
needs_gpu = pytest.mark.skipif(
    os.environ.get('WAYRA_MUSE_GPU') != '1' or not MODEL.exists() or not DRAFTER.exists() or not m._LIB.exists(),
    reason='opt-in GPU test with real checkpoint')


def text_ids(rng, n):
    return [rng.randrange(1000, 60000) for _ in range(n)]


def same_draft(a, b):
    # The GPU drafter repeats its tokens, but the last bits of its probabilities vary between identical calls.
    return a[0] == b[0] and a[1] == pytest.approx(b[1], rel=0, abs=1e-5)


@needs_gpu
@pytest.mark.parametrize('cpu_layers', [48, 0])          # fixed, and shared out automatically
def test_gpu_truncate_matches_rollback(cpu_layers):
    # The same 200 positions reached by rollback within the last batch (trusted) and by truncating
    # 100 positions of a later batch must give identical logits, on the CPU (5 rows) and streamed (40)
    # paths, and identical drafts (a stale drafter cell would only cost speed, so text tests miss it).
    import numpy as np
    rng = random.Random(12)
    hist, probes = [200000] + text_ids(rng, 299), (text_ids(rng, 5), text_ids(rng, 40))
    with m.WayraMuse(MODEL, DRAFTER, cpu_layers=cpu_layers, n_ctx=512) as e:
        e.reset()
        e.decode(hist[:128], 0)
        e.decode(hist[128:256], 0)
        e.rollback(56)
        want = []
        for probe in probes:
            want.append(e.decode(probe, 1, logits=True)[1][0].copy())
            e.rollback(len(probe))
        draft = e.draft_p(hist[200], 7)
        e.decode(hist[200:], 0)
        assert e.lib.wmg_truncate(e.handle, 300, 200) == 1
        for probe, ref in zip(probes, want):
            _, lg = e.decode(probe, 1, logits=True)
            e.rollback(len(probe))
            assert np.isfinite(lg).all() and np.array_equal(lg[0], ref)
        assert same_draft(e.draft_p(hist[200], 7), draft)


@needs_gpu
@pytest.mark.parametrize('cpu_layers', [48, 0])          # fixed, and shared out automatically
def test_gpu_truncate_after_ring_wrap(cpu_layers):
    # n_ctx 4096: the sliding ring has 2048 + 128 = 2176 cells, so 2700 positions overwrite cells 0..523 and
    # both cuts below need saved rows. Each must give the same bits as before the later positions existed.
    import numpy as np
    rng = random.Random(13)
    hist, probes = [200000] + text_ids(rng, 2699), (text_ids(rng, 5), text_ids(rng, 40))   # CPU and streamed passes
    with m.WayraMuse(MODEL, DRAFTER, cpu_layers=cpu_layers, n_ctx=4096) as e:
        trunc = e.lib.wmg_truncate

        def extend(a, b):
            for i in range(a, b, 128):
                e.decode(hist[i:min(i + 128, b)], 0)

        def look(n):
            out = []
            for probe in probes:
                out.append(e.decode(probe, 1, logits=True)[1][0].copy())
                e.rollback(len(probe))
            return out, e.draft_p(hist[n], 7)

        def same(a, b):
            return all(np.isfinite(x).all() and np.array_equal(x, y) for x, y in zip(a[0], b[0])) and same_draft(a[1], b[1])

        e.reset()
        extend(0, 1500)
        at_1500 = look(1500)
        extend(1500, 2400)
        at_2400 = look(2400)
        extend(2400, 2700)
        assert trunc(e.handle, 2700, 2400) == 1 and same(look(2400), at_2400)
        # Errors change nothing and leave the session usable (the server would otherwise go unavailable).
        assert trunc(e.handle, 2400, 2401) == -1 and 'bad truncation' in e._error()
        assert trunc(e.handle, 9999, 100) == -1 and 'does not match' in e._error()
        assert not e.lib.wmg_needs_reopen(e.handle) and same(look(2400), at_2400)
        assert trunc(e.handle, 2400, 1500) == 1 and same(look(1500), at_1500)
        extend(1500, 2400)                                        # saved again after being restored
        assert same(look(2400), at_2400)
        assert trunc(e.handle, 2400, 1500) == 1 and same(look(1500), at_1500)


@needs_gpu
@pytest.mark.parametrize('cpu_layers', [48, 0])          # fixed, and shared out automatically
def test_gpu_generate_reuses_the_previous_turn(cpu_layers):
    rng = random.Random(14)
    p1 = [200000] + text_ids(rng, 150)
    kw = dict(n_draft=15, draft_policy='adaptive', copy_spans=True)
    with m.WayraMuse(MODEL, DRAFTER, cpu_layers=cpu_layers, n_ctx=1024) as e:
        out1, _ = e.generate(p1, 32, reuse_cache=True, **kw)
        p2 = p1 + out1 + text_ids(rng, 20)
        out2, st2 = e.generate(p2, 32, reuse_cache=True, **kw)
        ref, st3 = e.generate(p2, 32, **kw)
        assert st2['reused'] >= len(p1) + len(out1) - 1 and st3['reused'] == 0
        assert len(out2) == len(ref) == 32 and st2['prefill_s'] < st3['prefill_s']
        diverge = next((i for i, (a, b) in enumerate(zip(out2, ref)) if a != b), None)
        print('reuse vs fresh: reused', st2['reused'], 'of', len(p2), 'first divergence', diverge,
              'prefill %.2f s vs %.2f s' % (st2['prefill_s'], st3['prefill_s']))


@needs_gpu
def test_gpu_layers_move_as_the_chat_grows_and_shrinks(monkeypatch):
    # Keep so much GPU memory free that the history outgrows its first place after about 8,000 positions. A layer then moves
    # to the CPU; cutting the chat back brings it to the GPU again, with the same bits as before.
    import numpy as np
    rng = random.Random(15)
    kw = dict(n_ctx=131072, prefill_batch=224)
    spare = 400                                                 # no longer room for all histories at full length
    for _ in range(6):                                          # what is free differs from run to run: measure, then adjust
        monkeypatch.setenv('WAYRA_SPARE_VRAM_MIB', str(spare))
        with m.WayraMuse(MODEL, DRAFTER, cpu_layers=0, **kw) as e:
            start = e.layout()
        if start['cpu_layers'] == 52:
            pytest.skip('this GPU has no room for a layer')
        if 5000 < start['gpu_positions'] < 10000:
            break
        spare += (start['gpu_positions'] - 8192) * 13 * 544 // 2**20
    with m.WayraMuse(MODEL, DRAFTER, cpu_layers=0, **kw) as e:
        first = e.layout()
        n = first['gpu_positions'] - 2048 - 64          # a request leaves room for 2,048 more
        assert first['cpu_layers'] < 52 and first['gpu_histories'] == 13 and 2000 < n < 8000
        hist = [200000] + text_ids(rng, n + 2300)

        def look(n):
            out = []
            for probe in hist[100:105], hist[200:240]:              # CPU and streamed passes
                out.append(e.decode(probe, 1, logits=True)[1][0].copy())
                e.rollback(len(probe))
            return out, e.draft_p(hist[n - 1], 7)

        def extend(a, b):
            for i in range(a, b, 224):
                e.decode(hist[i:min(i + 224, b)], 0)

        extend(0, n)
        before = look(n)
        extend(n, n + 2300)
        moved = e.layout()
        assert moved['cpu_layers'] == first['cpu_layers'] + 1 and moved['gpu_positions'] > n + 2300
        far = look(n + 2300)
        assert all(np.isfinite(x).all() for x in far[0])
        assert e.lib.wmg_truncate(e.handle, n + 2300, n) == 1
        after = look(n)
        assert e.layout()['cpu_layers'] == first['cpu_layers']
        assert all(np.array_equal(x, y) for x, y in zip(after[0], before[0])) and same_draft(after[1], before[1])


def repeat_rows(e, hist, far):
    # Makes a chat of `far` positions out of copies of the real rows of `hist` (2,240 tokens).
    import numpy as np
    u8, read, wide = lambda x: m._ptr(x, m.C.c_uint8), len(hist), 2176
    for i in range(0, read, 224):
        e.decode(hist[i:i + 224], 0)
    old, new = np.zeros(13 * 1024 * 2000, np.uint8), np.zeros(59 * 1024 * wide, np.uint8)
    assert not e.lib.wmg_get_rows(e.handle, 0, 2000, 0, u8(old), old.nbytes)
    assert not e.lib.wmg_get_rows(e.handle, read - wide, read, 1, u8(new), new.nbytes)
    assert not e.lib.wmg_rebuild(e.handle, far)
    for a in range(0, far, 2000):
        assert not e.lib.wmg_put_rows(e.handle, a, a + 2000, 0, u8(old), old.nbytes)
    assert not e.lib.wmg_put_rows(e.handle, far - wide, far, 1, u8(new), new.nbytes) and not e.lib.wmg_rebuild(e.handle, 0)


@needs_gpu
def test_gpu_long_chats_need_a_precise_card():
    # 40,000 positions made of copies of real rows. A card that adds up attention in 16 bits must leave the CPU's part to the
    # CPU there, and take it back for a short chat.
    import numpy as np
    rng, far = random.Random(16), 40000
    hist = [200000] + text_ids(rng, 2239)
    with m.WayraMuse(MODEL, DRAFTER, cpu_layers=0, n_ctx=131072, prefill_batch=224) as e:
        e.decode(hist[:5], 1)
        near = e.layout()
        assert near['gpu_histories'] == 13 and near['gpu_error_ppm'] > 0
        e.reset()
        repeat_rows(e, hist, far)
        for n in 5, 40, 5:                                      # CPU, streamed, CPU again
            _, lg = e.decode(hist[100:100 + n], 1, logits=True)
            assert np.isfinite(lg).all()
        there = e.layout()
        assert (there['gpu_histories'] == 13) == (near['gpu_error_ppm'] <= 20000)
        assert there['gpu_histories'] >= (52 - there['cpu_layers'] + 3) // 4 and there['gpu_positions'] >= far + 50
        e.reset()
        e.decode(hist[:5], 1)
        assert e.layout() == near


@needs_gpu
def test_gpu_works_with_almost_no_free_memory(monkeypatch):
    rng = random.Random(3)
    ids, kw = [200000] + text_ids(rng, 599), dict(n_ctx=2048, prefill_batch=224)
    monkeypatch.setenv('WAYRA_SPARE_VRAM_MIB', 'lots')
    with pytest.raises(RuntimeError, match='WAYRA_SPARE_VRAM_MIB must be a whole number'):
        m.WayraMuse(MODEL, DRAFTER, **kw)
    monkeypatch.setenv('WAYRA_SPARE_VRAM_MIB', '1000000')       # leave more free than there is: nothing for layers or histories
    texts = []
    for cpu_layers in (0, 52):
        with m.WayraMuse(MODEL, DRAFTER, cpu_layers=cpu_layers, **kw) as e:
            assert e.layout()['cpu_layers'] == 52 and e.layout()['gpu_histories'] == 0
            texts.append([e.generate(x, 24, reuse_cache=True)[0] for x in (ids, ids[:400] + ids[:50])])
    assert texts[0] == texts[1]


@needs_gpu
def test_gpu_imprecise_copies_end_with_little_memory(monkeypatch):
    # So little GPU memory that not even 32,768 positions of all histories fit: a chat that grows past them must still give
    # up the copies on a card that adds up attention in 16 bits.
    rng, far = random.Random(17), 30000
    hist, kw = [200000] + text_ids(rng, 2239), dict(n_ctx=131072, prefill_batch=224)
    with m.WayraMuse(MODEL, DRAFTER, cpu_layers=0, **kw) as e:
        spare = 256 + (52 - e.layout()['cpu_layers']) * 260
    for _ in range(8):                                          # what is free differs from run to run: measure, then adjust
        monkeypatch.setenv('WAYRA_SPARE_VRAM_MIB', str(spare))
        with m.WayraMuse(MODEL, DRAFTER, cpu_layers=0, **kw) as e:
            start = e.layout()
            if start['cpu_layers'] < 52 or not start['gpu_histories']:
                spare += 100 if start['cpu_layers'] < 52 else -100
                continue
            if not 14000 < start['gpu_positions'] < 25000:
                spare += (start['gpu_positions'] - 19000) * 13 * 544 // 2**20
                continue
            repeat_rows(e, hist, far)
            e.decode(hist[100:105], 1)
            assert 0 < e.layout()['gpu_histories'] < 13
            for i in range(0, 2912, 224):
                e.decode((hist + hist)[i:i + 224], 0)
            e.decode(hist[100:105], 1)
            assert (e.layout()['gpu_histories'] > 0) == (start['gpu_error_ppm'] <= 20000)
            return
    pytest.skip('found no setting with little memory on this GPU')
