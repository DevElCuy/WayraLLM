"""Saved chats: the choice of what to save and load, against the fake engine, and exact restores on the real one."""
import os
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pytest

from airllm import muse_native as m
from airllm import muse_saved as ms
sys.path.insert(0, str(Path(__file__).parent))
from test_muse_cache import KW, V, W, FakeLib, fresh, tokens
from test_muse_cache import engine as plain_engine


class Lib(FakeLib):
    """A row is (position, token), so that a row in the wrong place gives another answer or an error."""
    broken = False

    def __init__(self, *a, **kw):
        self.full = {}                              # the global layers keep every position
        super().__init__(*a, **kw)

    def wmg_decode(self, h, tok, n, rows, ids, logits):
        p0 = self.n_past
        rc = super().wmg_decode(h, tok, n, rows, ids, logits)
        self.full.update({p0 + i: tok[i] for i in range(n)} if not rc else {})
        return rc

    def wmg_reset(self, h):
        self.full = {}
        return super().wmg_reset(h)

    def wmg_get_rows(self, h, a, b, recent, d, size):
        self.calls.append(('get', a, b, recent))
        assert 0 <= a < b <= self.n_past and size == 8 * (b - a)
        out = []
        for p in range(a, b):
            pos, tok = (p, self.full[p]) if not recent else self.cells[p % self.ring]
            if pos != p:
                pos, tok = self.saved.get(p % self.history, (-1, 0))
            if pos != p or (recent and self.dpos[p % self.ring] != p and self.dsaved.get(p % self.history) != p):
                self.err = b'the session no longer holds these rows'
                return 1
            out += [pos, tok]
        m.C.memmove(d, np.array(out, '<i4').tobytes(), size)
        return 0

    def wmg_rebuild(self, h, n):
        self.calls.append(('rebuild', n))
        if n:
            self.wmg_reset(h)
            self.building = n
            return 0
        n = self.building
        held = lambda p: self.cells[p % self.ring][0] == p
        if self.broken or any(self.full.get(p) is None for p in range(n)) or not all(map(held, range(max(0, n - W + 1), n))):
            self.err = b'saved rows are incomplete'
            return 1
        self.n_past, self.last = n, 0
        return 0

    def wmg_put_rows(self, h, a, b, recent, d, size):
        self.calls.append(('put', a, b, recent))
        assert 0 <= a < b <= self.building and size == 8 * (b - a)
        for p, (pos, tok) in zip(range(a, b), np.ctypeslib.as_array(d, (size,)).view('<i4').reshape(-1, 2).tolist()):
            assert pos == p
            if not recent:
                self.full[p] = tok
            elif p >= self.building - self.ring:
                self.cells[p % self.ring], self.dpos[p % self.ring] = (p, tok), p
            elif p >= self.building - self.ring - self.history:
                self.saved[p % self.history], self.dsaved[p % self.history] = (p, tok), p
        return 0


class Codec:
    def pack(self, kind, n, rows):
        return zlib.compress(rows, 1)

    def unpack(self, kind, n, packed):
        try:
            return np.frombuffer(zlib.decompress(packed), np.uint8)
        except zlib.error:
            return None


@pytest.fixture
def make(monkeypatch, tmp_path):
    monkeypatch.setattr(ms, 'WINDOW', W)
    monkeypatch.setattr(ms, 'MARGIN', 64)
    monkeypatch.setattr(ms, 'SPARE', 0)
    stores = []

    def make(folder='chats', model='a' * 64, **kw):
        for s in stores:
            s.close()
        e = plain_engine()
        e.lib = Lib()
        e.saved_chats = ms.SavedChats(tmp_path / folder, model, Codec(), **kw)
        e.saved_chats.row_bytes = 8, 8
        stores.append(e.saved_chats)
        return e
    yield make
    for s in stores:
        s.close()


def did(e, what):
    return [c for c in e.lib.calls if c[0] == what]


def ask(e, prompt, n=30):
    out, st = e.generate(prompt, n, reuse_cache=True, **KW)
    assert out == fresh(prompt, n, **KW)            # whatever was reused, the answer is that of a fresh run
    return out, st['reused']


def check(s):
    s.flush()
    pieces = [p for b in s.blocks.values() for p in b.pieces if p]
    files = {f.name: f.stat().st_size for f in s.folder.iterdir()}
    assert files == {s._path(p).name: p.size for p in pieces} and s.disk == sum(files.values()) + sum(x[1] for x in s.others)
    assert s.waiting == 0 and s.cached == sum(len(p.data) for p in pieces if p.data is not None) <= s.ram_limit - s.queue_limit
    assert sorted(k for kids in s.children.values() for k in kids) == sorted(s.blocks) and s.disk <= s.disk_limit
    for b in s.blocks.values():
        assert b.pieces[0] is not None and (not b.parent or len(s.blocks[b.parent].tokens) == s.block)


@pytest.mark.parametrize('block', [64, 256, 1024])
def test_switching_between_chats_reuses_both(make, block):
    rng, e = random.Random(1), make(block=block)
    a, b = tokens(rng, 1500), tokens(rng, 1300)
    ask(e, a)
    assert ask(e, b)[1] < 128
    assert ask(e, a + tokens(rng, 9))[1] == 1500
    assert ask(e, b + tokens(rng, 9))[1] == 1300
    check(e.saved_chats)


def test_only_what_is_new_is_copied(make):
    rng, e = random.Random(13), make()
    a = tokens(rng, 1500)
    ask(e, a)
    e.lib.calls.clear()
    ask(e, a + tokens(rng, 300))
    assert min(c[1] for c in did(e, 'get') if c[3] == 0) == 1280 and len(did(e, 'get')) <= 8 and not did(e, 'put')
    check(e.saved_chats)


def test_same_beginning_is_stored_once(make):
    rng, e = random.Random(14), make()
    doc = tokens(rng, 1500)
    ask(e, doc + tokens(rng, 20))
    ask(e, tokens(rng, 400))
    assert 1500 <= ask(e, doc + tokens(rng, 20))[1] < 1510      # another question about the same document
    starts = [b.start for b in e.saved_chats.blocks.values() if b.start and b.start < 1280]
    assert sorted(starts) == [256, 256, 512, 768, 1024]         # one of them is the other chat's


def test_a_big_read_stays_a_resume_point_and_old_rows_go(make):
    rng, e = random.Random(19), make()
    doc = tokens(rng, 1500)
    p = doc + tokens(rng, 20)
    for _ in range(12):
        ask(e, p)
        p = p + tokens(rng, 200)
    check(e.saved_chats)
    recent = sorted(b.start for b in e.saved_chats.blocks.values() if b.pieces[1])
    assert len(recent) <= 5 and 1280 in recent
    ask(e, tokens(rng, 400))
    assert ask(e, doc + tokens(rng, 20))[1] >= 1500


def test_a_long_read_is_saved_on_the_way(make, monkeypatch):
    monkeypatch.setattr(ms, 'CHECKPOINT', 512)
    rng, e = random.Random(20), make()
    p = tokens(rng, 3000)
    e.lib.fail_after = 20                           # the server dies in the middle of the prompt
    with pytest.raises(RuntimeError):
        e.generate(p, 5, reuse_cache=True, **KW)
    e.lib.fail_after = None
    e = make()
    assert ask(e, p)[1] == 2560
    check(e.saved_chats)


def test_restart_and_kill(make, tmp_path):
    rng, e = random.Random(3), make()
    a, b = tokens(rng, 1500), tokens(rng, 1300)
    ask(e, a); ask(e, b)
    check(e.saved_chats)
    part = e.saved_chats.folder / ('0' * 64 + '.global.01234567.part')
    part.write_bytes(b'cut short')
    e2 = make()                                     # the first store never had to write an index or a last state
    assert not part.exists()
    check(e2.saved_chats)
    assert ask(e2, a + tokens(rng, 5))[1] == 1500 and ask(e2, b + tokens(rng, 5))[1] == 1300
    e2.saved_chats.flush()
    assert all(f.stat().st_mode & 0o777 == 0o600 for f in e2.saved_chats.folder.iterdir())


def test_rows_come_from_memory_or_from_disk(make):
    rng = random.Random(21)
    a, b = tokens(rng, 1500), tokens(rng, 1300)
    for ram in 1 << 30, 1 << 28, 0:
        e = make(folder=f'ram{ram}', ram_bytes=ram)
        ask(e, a); ask(e, b)
        check(e.saved_chats)
        assert bool(e.saved_chats.cached) == (ram > 1 << 28) and ask(e, a + [1, 2])[1] == 1500


def test_damaged_and_missing_files(make):
    rng = random.Random(16)
    a = tokens(rng, 1500)
    for n, damage in enumerate((lambda f, d: f.write_bytes(d[:-1]), lambda f, d: f.write_bytes(d[:-9] + bytes([d[-9] ^ 1]) + d[-8:]),
                                lambda f, d: f.write_bytes(d[:30] + b'x' + d[31:]), lambda f, d: f.write_bytes(b''), lambda f, d: f.unlink())):
        for restart in False, True:
            for kind in 'global', 'recent':
                e = make(folder=f'{n}{restart}{kind}', ram_bytes=0)
                ask(e, a); ask(e, tokens(rng, 300)); e.saved_chats.flush()
                block = next(b for b in e.saved_chats.find(a + [1])[0] if b.start == (512 if kind == 'global' else 1280))
                f = e.saved_chats.folder / f'{block.key.hex()}.{kind}'
                damage(f, f.read_bytes())
                if restart:
                    e = make(folder=f'{n}{restart}{kind}', ram_bytes=0)
                assert ask(e, a + tokens(rng, 5))[1] <= 1280        # only what is damaged and what follows is lost
                check(e.saved_chats)
                assert ask(e, tokens(rng, 300)) and ask(e, a + tokens(rng, 5))[1] == 1500       # and it is saved again


def test_a_full_disk_only_stops_the_saving(make, monkeypatch):
    rng, e = random.Random(17), make()
    a = tokens(rng, 1500)
    ask(e, a); e.saved_chats.flush()
    monkeypatch.setattr(ms, 'SPARE', 1 << 60)
    ask(e, tokens(rng, 1500)); ask(e, tokens(rng, 1500))
    check(e.saved_chats)
    assert ask(e, a + tokens(rng, 600))[1] == 1500
    monkeypatch.setattr(ms, 'SPARE', 0)
    check(e.saved_chats)
    b = tokens(rng, 1500)
    ask(e, b); ask(e, a)
    assert ask(e, b + [3, 4])[1] == 1500


def test_no_memory_for_saving_or_loading_does_not_cost_the_answer(make, monkeypatch):
    rng, e = random.Random(26), make()
    a = tokens(rng, 1500)
    ask(e, a); ask(e, tokens(rng, 1500)); e.saved_chats.flush()

    def fail(*args):
        raise OSError(12, 'Cannot allocate memory')
    monkeypatch.setattr(ms, 'buffer', fail)
    assert ask(e, a + tokens(rng, 5))[1] == 0       # neither loaded nor saved, but answered
    monkeypatch.undo()
    monkeypatch.setattr(ms, 'WINDOW', W); monkeypatch.setattr(ms, 'SPARE', 0)
    check(e.saved_chats)
    ask(e, tokens(rng, 1500))
    assert ask(e, a + tokens(rng, 5))[1] == 1500


def test_size_limit_removes_the_least_recently_used(make):
    rng, e = random.Random(7), make()
    chats = [tokens(rng, 1500) for _ in range(4)]
    ask(e, chats[0]); check(e.saved_chats)
    e = make(folder='small', disk_bytes=int(e.saved_chats.disk * 3.3), ram_bytes=0)
    for c in chats[:3]:
        ask(e, c)
    ask(e, chats[0] + tokens(rng, 3))               # uses A again, so B is the oldest
    ask(e, chats[3])
    check(e.saved_chats)
    held = [e.saved_chats.find(c + [1])[1] for c in chats]
    assert held[0] == held[2] == held[3] == 1500 and held[1] < 1500


def test_a_chat_beyond_the_limit_leaves_the_others_alone(make):
    rng, e = random.Random(25), make(disk_bytes=25000)
    a, big = tokens(rng, 1000), tokens(rng, 3900)
    ask(e, a); ask(e, big)
    check(e.saved_chats)
    assert ask(e, a + [1, 2])[1] == 1000 and e.saved_chats.find(big)[1] < 128


def test_unused_chats_expire(make):
    rng, e = random.Random(22), make()
    a, b = tokens(rng, 1500), tokens(rng, 1500)
    ask(e, a); ask(e, b); e.saved_chats.flush()
    s, old = e.saved_chats, time.time() - 31 * 86400
    for block in s.find(a + [1])[0]:
        for p in filter(None, block.pieces):
            os.utime(s._path(p), (old, old))
    assert make(days=0).saved_chats.find(a + [1])[1] == 1500
    s = make().saved_chats
    check(s)
    assert s.find(a + [1])[1] == 0 and s.find(b + [1])[1] == 1500
    for block in s.blocks.values():                 # and while the server runs; a used chat starts anew
        for p in filter(None, block.pieces):
            p.time = old
    s.touch(s.find(b + [1])[0], 1500)
    s._expire()
    assert s.find(b + [1])[1] == 1500


def test_files_of_other_models_count_and_go_first(make):
    rng, e = random.Random(23), make()
    a = tokens(rng, 1500)
    ask(e, a); check(e.saved_chats)
    size, first = e.saved_chats.disk, e.saved_chats.folder
    (first / 'notes.txt').write_text('not ours')
    e = make(model='b' * 64, disk_bytes=int(size * 1.5))
    assert e.saved_chats.disk == size and e.saved_chats.find(a + [1])[1] == 0
    b = tokens(rng, 1500)
    ask(e, b); check(e.saved_chats)
    assert e.saved_chats.find(b + [1])[1] == 1500 and (first / 'notes.txt').read_text() == 'not ours'


def test_the_folder(make, tmp_path):
    e = make()
    root = e.saved_chats.root
    assert root.stat().st_mode & 0o777 == 0o700
    with pytest.raises(ValueError, match='another server'):
        ms.SavedChats(root, 'c' * 64, Codec())
    e.saved_chats.close()
    root.chmod(0o755)
    with pytest.raises(ValueError, match='chmod 700'):
        make()
    root.chmod(0o700)
    for bad in 0, 100, 4096:
        with pytest.raises(ValueError, match='block size'):
            ms.SavedChats(root, 'c' * 64, Codec(), block=bad)


def test_short_chats_are_not_saved(make):
    rng, e = random.Random(4), make()
    ask(e, tokens(rng, 200)); ask(e, tokens(rng, 200))
    assert not e.saved_chats.blocks


def test_a_refused_restore_starts_fresh(make):
    rng, e = random.Random(5), make()
    a = tokens(rng, 1500)
    ask(e, a); ask(e, tokens(rng, 1500))
    e.lib.broken = True
    assert ask(e, a + tokens(rng, 5))[1] == 0
    e.lib.broken = False
    ask(e, tokens(rng, 1500))
    assert ask(e, a + tokens(rng, 5))[1] >= 1500


def test_chats_longer_than_the_context_are_skipped(make):
    rng, e = random.Random(12), make()
    a = tokens(rng, 1500)
    ask(e, a)
    assert e.saved_chats.find(a + [1], 4096)[1] == 1500 and e.saved_chats.find(a + [1], 1510)[1] == 1500
    assert e.saved_chats.find(a[:1400] + [1, 2], 1450)[1] <= 1280


@pytest.mark.parametrize('seed', range(8))
def test_random_switching_matches_fresh_runs(make, seed):
    kw = dict(disk_bytes=[1 << 30, 60000, 30000, 15000][seed % 4], ram_bytes=[1 << 30, 0, (256 << 20) + 20000, 3000][seed % 4], block=[256, 64, 128, 512][seed % 4])
    rng, e = random.Random(100 + seed), make(**kw)
    start = tokens(rng, 700)
    chats = [(start if i % 2 else []) + tokens(rng, rng.randrange(300, 1400)) for i in range(5)]
    total = asked = 0
    for _ in range(60):
        i = rng.randrange(5)
        out, reused = ask(e, chats[i], rng.randrange(1, 80))
        total, asked = total + reused, asked + len(chats[i])
        cut = rng.randrange(200, len(chats[i])) if rng.random() < .25 else None
        chats[i] = (chats[i][:cut] if cut else chats[i] + out)[:3500] + tokens(rng, rng.randrange(1, 60))
        if rng.random() < .2:
            check(e.saved_chats)
        if rng.random() < .1:
            e = make(**kw)
    print('reused', seed, round(total / asked, 2))
    assert total > [.6, .3, .1, .05][seed % 4] * asked


def test_a_chat_keeps_its_date_and_closing_releases_the_folder(make):
    from airllm import server

    class Tok:
        def encode_chat(self, messages, effort, direct=False, today=None):
            return [int(x) % V for x in today.split('-')] + [t for x in messages for t in x['content']]

        def close(self):
            pass
    say = lambda role, n: {'role': role, 'content': tokens(rng, n)}
    rng, e = random.Random(10), make()
    backend, today = server.MuseChatBackend(e, Tok()), server.date.today().isoformat()
    backend._owns_resources = True
    system, user = say('system', 1000), say('user', 500)
    old = Tok().encode_chat([system, user], 'low', today='2026-12-01')
    e.chat_note = '2026-12-01'
    ask(e, old)
    more = [system, user, say('assistant', 20), say('user', 20)]
    for _ in range(2):                              # held by the session, then only saved
        ids = backend._encode(more)
        assert ids[:len(old)] == old and e.chat_note == '2026-12-01'
        for new in [system, say('user', 500)], [system, user], [system, say('user', 9), say('assistant', 9), say('user', 9)]:
            backend._encode(new)                    # another chat with the same system prompt; the same question again
            assert e.chat_note == today
        ask(e, tokens(rng, 1500))
    e.close = lambda: None
    backend.close()
    assert make().saved_chats.find(old + [1])[1] == 1503


def test_expiry_does_not_wait_for_a_quiet_moment(make, monkeypatch):
    monkeypatch.setattr(ms, 'SWEEP', .3)
    rng, e = random.Random(24), make()
    a, b = tokens(rng, 1500), tokens(rng, 1500)
    ask(e, a); ask(e, b); s = e.saved_chats; s.flush()
    for block in s.find(a + [1])[0]:
        for p in filter(None, block.pieces):
            p.time = time.time() - 31 * 86400
    chain, stop = s.find(b + [1])[0], time.time() + 1.5
    while time.time() < stop:                       # never idle for as long as a sweep
        s.touch(chain, 1500)
        time.sleep(.02)
    assert s.find(a + [1])[1] == 0 and s.find(b + [1])[1] == 1500
    future = time.time() + 1e6
    for f in s.folder.iterdir():
        os.utime(f, (future, future))
    assert all(p.time <= time.time() for x in make().saved_chats.blocks.values() for p in x.pieces if p)


def test_model_key_sees_the_content(tmp_path):
    f = tmp_path / 'model'
    f.write_bytes(bytes(5_000_000)); os.utime(f, (1, 1))
    key = ms.model_key(f, None)
    assert key == ms.model_key(f, None) != ms.model_key(f, f)
    f.write_bytes(bytes(4_999_999) + b'x'); os.utime(f, (1, 1))
    assert ms.model_key(f, None) != key


def test_packing_is_lossless():
    try:
        lib = m._load(m._LIB)
        lib.wmg_pack
    except (OSError, AttributeError, RuntimeError) as exc:      # not built, or built before this feature
        pytest.skip(str(exc))
    codec, g = m.RowCodec(lib, True), np.random.default_rng(1)
    for n in 1, 7, 64, 200:
        for kind in 0, 1:
            size = n * (13, 59)[kind] * 1024
            for rows in (g.integers(0, 256, size, np.uint8), np.zeros(size, np.uint8), np.full(size, 255, np.uint8),
                         g.normal(0, 1, size // 2).astype('<f2').view(np.uint8), np.where(g.random(size) < .001, 124, 60).astype(np.uint8)):
                packed = codec.pack(kind, n, rows)
                assert np.array_equal(codec.unpack(kind, n, packed), rows)
                assert codec.unpack(kind, n, packed[:-1].copy()) is None
    assert len(codec.pack(1, 200, g.normal(0, 1, 200 * 59 * 512).astype('<f2').view(np.uint8))) < .9 * 200 * 59 * 1024


D = Path('/sandbox/models/muse-glimmer-1.5')


gpu = pytest.mark.skipif(os.environ.get('WAYRA_MUSE_GPU') != '1', reason='set WAYRA_MUSE_GPU=1 to use the real model')
_r = random.Random(11)
CHAT = np.array([200000] + [_r.randrange(1000, 60000) for _ in range(2699)], np.int32)


class Real(m.WayraMuse):
    def __init__(self, **kw):
        super().__init__(D / 'Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf', D / 'dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf', **kw)

    def read(self, a, b):
        for i in range(a, b, 128):
            self.decode(CHAT[i:min(i + 128, b)].tolist(), 0)

    def look(self, n):
        rows = []
        for p in CHAT[100:105].tolist(), CHAT[200:240].tolist():
            rows.append(self.decode(p, 1, logits=True)[1][0].copy())
            self.rollback(len(p))
        return rows, self.draft_p(int(CHAT[n - 1]), 7)

    def store(self, folder, **kw):
        self.saved_chats = ms.SavedChats(folder, 'model' * 8, m.RowCodec(self.lib, True), **kw)
        return self.saved_chats

    def load(self, n):
        blocks, there = self.saved_chats.find(CHAT[:n + 1].tolist() if n < 2700 else CHAT.tolist(), self.n_ctx)
        assert there == n and self._load(blocks, n)
        if n < blocks[-1].end:
            assert self.cut(blocks[-1].end, n) == 1

    def cut(self, a, b):
        return self.lib.wmg_truncate(self.handle, a, b)


def same(x, y):
    return all(np.array_equal(a, b) for a, b in zip(x[0], y[0])) and x[1][0] == y[1][0] and \
        np.allclose(x[1][1], y[1][1], rtol=0, atol=1e-5)


@gpu
@pytest.mark.parametrize('cpu_layers', [48, 0])          # fixed, and shared out automatically
def test_gpu_saved_chat_is_restored_exactly(tmp_path, cpu_layers):
    with Real(n_ctx=4096, cpu_layers=cpu_layers) as e:
        saved = e.store(tmp_path / 'chats', ram_bytes=0)            # everything is read back from the files
        e.read(0, 2400)
        at_2400 = e.look(2400)
        e.read(2400, 2699)
        at_2699 = e.look(2699)
        assert e._save(CHAT[:2699].tolist())
        assert same(at_2699, e.look(2699))                          # saving changes nothing
        saved.flush()
        assert not saved.cached and saved.disk < .87 * 72 * 1024 * 2699
        e.reset(); e.read(0, 100)                                   # another chat
        e.load(2699)
        assert same(at_2699, e.look(2699))
        e.load(2400)                                                # in the middle of a block
        assert same(at_2400, e.look(2400))
        saved.close()
        e.store(tmp_path / 'chats')                                 # as after a restart
        e.reset(); e.load(2699)
        assert same(at_2699, e.look(2699))
        blocks, _ = e.saved_chats.find(CHAT.tolist())
        e.saved_chats._discard(blocks[-2].pieces[1])                # incomplete: refused, and the session works afterwards
        assert not e._load(blocks, 2699)
        e.reset(); e.read(0, 2400)
        assert same(at_2400, e.look(2400))
        e.saved_chats.close()


@gpu
def test_gpu_saved_chat_fits_other_settings(tmp_path):
    with Real(n_ctx=4096, cpu_layers=48) as e:
        e.store(tmp_path / 'chats')
        e.read(0, 2699)
        assert e._save(CHAT[:2699].tolist())
        e.saved_chats.close()
    with Real(n_ctx=8192, cpu_layers=50) as e:                      # other context size and CPU/GPU split
        e.store(tmp_path / 'chats')
        e.read(0, 2400)
        at_2400 = e.look(2400)
        e.load(2400)
        moved = e.look(2400)
        # CPU and GPU layers round differently, so only nearly the same
        assert moved[1][0] == at_2400[1][0]
        for a, b in zip(moved[0], at_2400[0]):
            assert a.argmax() == b.argmax() and np.linalg.norm(a - b) < 0.15 * np.linalg.norm(b)
        e.saved_chats.close()
