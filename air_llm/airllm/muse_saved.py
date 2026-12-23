"""Saved Muse chats: cache rows of prompts the session has read, on disk, in blocks (256 tokens by default).

A block is identified by its tokens and everything before them, so conversations with the same beginning share it and only
new blocks are written. Rows depend on earlier tokens only: a block is usable up to the first token that differs. It has two
pieces: the rows of the global layers, always, and those of the sliding layers and the drafter, which only the 2,048
positions before a resume point need.

Each piece is one file, written under a temporary name, synced and renamed, so a crash leaves whole files only. There is no
index: the folder is read at the start. Pieces not used for `days`, and the least recently used beyond the size limit, are deleted. A background thread compresses (lossless) and writes; memory holds only the pieces waiting
for it, plus a cache of packed pieces if `ram_bytes` is above 256 MB. The folder is a cache in the sense that losing it costs only time, but it contains conversations.
"""
import errno
import fcntl
import hashlib
import json
import logging
import mmap
import os
import re
import secrets
import shutil
import threading
import time
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

_LOG = logging.getLogger(__name__)
WINDOW = 2048
MARGIN = 512            # another question at the end of the same prompt can branch off this far before its end
MIN_TOKENS = 256        # shorter chats are cheap to read again
MIN_GAIN = 128          # tokens that must be spared before saved rows replace the session's
SWEEP = 3600            # seconds between searches for expired pieces
CHECKPOINT = 4096       # a long prompt is saved each time this many more tokens have been read
BIG_READ = 1024         # the end of a read of at least this many tokens stays a resume point as the chat grows
SPARE = 5 << 30         # disk space always left free
LOADERS = 5             # threads that read, check and unpack while the engine waits
_MAGIC = b'WMPIECE1'
_NAME = re.compile(r'[0-9a-f]{64}\.(global|recent)')
_FOLDER = re.compile(r'[0-9a-f]{16}-[0-9]+')
_PART = re.compile(r'[0-9a-f]{64}\.(global|recent)\.[0-9a-f]{8}\.part')
_KINDS = 'global', 'recent'


def shared(a, b):
    """Length of the common prefix of two token lists."""
    n = min(len(a), len(b))
    diff = np.flatnonzero(np.asarray(a[:n]) != np.asarray(b[:n]))
    return int(diff[0]) if len(diff) else n


def model_key(*paths):
    """Identifies the model files by size, time and 64 samples of their content; a full hash would read 17 GB at each start."""
    h = hashlib.sha256(b'layout 1')                             # change it when rows or files change their meaning
    for path in paths:
        if path is None:
            h.update(b'none')
            continue
        with open(path, 'rb') as f:
            info = os.fstat(f.fileno())
            h.update(f'{info.st_size}:{info.st_mtime_ns}'.encode())
            for i in range(64):
                f.seek(max(0, info.st_size - (1 << 16)) * i // 63)
                h.update(f.read(1 << 16))
    return h.hexdigest()


def sync_folder(path):
    """Make new names in a folder survive a power failure."""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def buffer(size):
    """Memory that goes back to the system as soon as it is dropped."""
    return np.frombuffer(mmap.mmap(-1, size), np.uint8)


class Piece:
    def __init__(self, block, kind, used, raw=None, pin=False, size=0):
        self.block, self.kind, self.used, self.pin = block, kind, used, pin
        self.raw, self.data, self.size = raw, None, size        # rows not written yet; packed rows; bytes on disk
        self.gone, self.time = False, time.time()               # last use, for the expiry


class Block:
    def __init__(self, key, parent, start, tokens, note=''):
        self.key, self.parent, self.start, self.tokens, self.note = key, parent, start, tokens, note
        self.pieces, self.pin = [None, None], False

    @property
    def end(self):
        return self.start + len(self.tokens)


class SavedChats:
    """`codec` packs and unpacks rows: pack(kind, positions, rows) and unpack(kind, positions, packed), None if invalid."""

    def __init__(self, folder, model, codec, *, disk_bytes=10 << 30, ram_bytes=1 << 28, days=30, block=256,
                 draft=True):
        if type(block) is not int or not 64 <= block <= 2048 or block % 64:
            raise ValueError('The block size must be a multiple of 64 from 64 to 2048')
        self.block, self.expiry = block, days * 86400           # 0 days: never
        self.codec, self.disk_limit, self.ram_limit = codec, int(disk_bytes), int(ram_bytes)
        self.row_bytes = 13 * 1024, 39 * 1024 + 5 * 4096 * bool(draft)
        self.blocks, self.children = {}, {}
        self.disk = self.cached = self.waiting = self.clock = 0
        self.lock, self.queue, self.closing = threading.Condition(threading.RLock()), deque(), False
        folder = Path(folder)
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = folder.stat()
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError(f'{folder} must belong to the user running the server and be closed to others (chmod 700)')
        self.model, self.root, self.folder = model, folder, folder / f'{model[:16]}-{block}'
        self.folder.mkdir(mode=0o700, exist_ok=True)
        self.guard = os.open(folder / 'lock', os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(self.guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(self.guard)
            raise ValueError(f'{folder} is in use by another server') from None
        try:
            for path in folder.parent, folder:
                sync_folder(path)
            self._scan()
            self.worker = threading.Thread(target=self._work, name='saved-chats', daemon=True)
            self.worker.start()
        except BaseException:
            os.close(self.guard)
            raise

    # -- files -----------------------------------------------------------------------------------------------------
    def _path(self, piece):
        return self.folder / f'{piece.block.key.hex()}.{_KINDS[piece.kind]}'

    def _unlink(self, path):
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            _LOG.warning('cannot remove a saved chat file: %s', exc)

    def _write(self, piece, packed):
        b, path = piece.block, self._path(piece)
        head = json.dumps({'model': self.model, 'key': b.key.hex(), 'parent': b.parent.hex(), 'start': b.start, 'tokens': b.tokens.tolist(),
                           'note': b.note, 'pin': piece.pin, 'size': len(packed), 'crc': zlib.crc32(packed)}).encode()
        head = _MAGIC + len(head).to_bytes(4, 'little') + zlib.crc32(head).to_bytes(4, 'little') + head
        if shutil.disk_usage(self.folder).free < len(packed) + SPARE:
            raise OSError('too little free disk space')
        part = path.with_name(f'{path.name}.{secrets.token_hex(4)}.part')
        try:
            fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
            with open(fd, 'wb', buffering=0) as f:
                for data in memoryview(head), memoryview(packed):
                    while len(data):
                        data = data[f.write(data):]
                os.fdatasync(fd)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)      # do not push the model out of memory
            os.replace(part, path)
        except BaseException:
            self._unlink(part)
            raise
        return len(head) + len(packed)

    def _header(self, f):
        head = f.read(16)
        n = int.from_bytes(head[8:12], 'little')
        if len(head) != 16 or head[:8] != _MAGIC or n > 1 << 16:
            return None
        text = f.read(n)
        if len(text) != n or zlib.crc32(text) != int.from_bytes(head[12:], 'little'):
            return None
        head = json.loads(text)
        return head if head['model'] == self.model and os.fstat(f.fileno()).st_size == 16 + n + head['size'] else None

    def _scan(self):
        found = []
        for path in self.folder.iterdir():
            if _PART.fullmatch(path.name):
                self._unlink(path)                              # a write cut short by a crash
            elif _NAME.fullmatch(path.name):
                try:
                    with open(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), 'rb') as f:
                        head, info = self._header(f), os.fstat(f.fileno())
                except OSError as exc:
                    _LOG.warning('saved chat file skipped: %s', exc)
                    continue
                if head is None or path.name.split('.')[0] != head['key']:
                    _LOG.warning('damaged saved chat file removed: %s', path.name)
                    self._unlink(path)
                else:
                    found.append((head['start'], path.name, head, info.st_mtime_ns, info.st_size))
        rank = {t: i + 1 for i, t in enumerate(sorted({x[3] for x in found}))}
        self.clock = len(rank)
        found.sort(key=lambda x: x[:2])                         # parents first, global before recent
        for _, name, head, mtime, size in found:
            key, parent, kind = bytes.fromhex(head['key']), bytes.fromhex(head['parent']), _KINDS.index(name.split('.')[1])
            if kind == 0 and (not parent or parent in self.blocks):
                self._insert(Block(key, parent, head['start'], np.array(head['tokens'], np.int32), head['note']))
            elif key not in self.blocks:
                self._unlink(self.folder / name)                # what it continues is gone
                continue
            block = self.blocks[key]
            piece = block.pieces[kind] = Piece(block, kind, rank[mtime], pin=head['pin'], size=size)
            piece.time = min(mtime / 1e9, time.time())          # a time in the future would never expire
            self.disk += size
        # Files for other models or block sizes are of no use now, but they take up room.
        self.others = deque(sorted((f.stat().st_mtime, f.stat().st_size, f) for d in self.root.iterdir()
                                   if _FOLDER.fullmatch(d.name) and d != self.folder and d.is_dir() and not d.is_symlink()
                                   for f in d.iterdir() if (_NAME.fullmatch(f.name) or _PART.fullmatch(f.name)) and f.is_file()))
        self.disk += sum(x[1] for x in self.others)
        self._expire()
        self._limit_disk()

    def _drop_other(self):
        _, size, path = self.others.popleft()
        self.disk -= size
        self._unlink(path)

    def _expire(self):
        if not self.expiry:
            return
        limit = time.time() - self.expiry
        while self.others and self.others[0][0] < limit:
            self._drop_other()
        for piece in [p for b in self.blocks.values() for p in b.pieces if p and p.size and p.time < limit]:
            self._discard(piece)

    # -- the background thread -------------------------------------------------------------------------------------
    def _work(self):
        sweep, renamed = time.monotonic() + SWEEP, False
        while True:
            with self.lock:
                if time.monotonic() >= sweep:
                    self._expire()
                    sweep = time.monotonic() + SWEEP
                while not self.queue and not self.closing:
                    self.lock.wait(max(0, sweep - time.monotonic()))
                    if time.monotonic() >= sweep:
                        self._expire()
                        sweep = time.monotonic() + SWEEP
                if not self.queue:
                    return
                item = self.queue[0]
            try:
                if isinstance(item, Piece):
                    self._store(item)
                    renamed = True
                else:
                    for path in item:                           # last use, for the next start
                        try:
                            os.utime(path)
                        except OSError:
                            pass
            except Exception:                                   # keep serving: the piece is only not saved
                _LOG.exception('saved chats: unexpected error')
                with self.lock:
                    self._discard(item) if isinstance(item, Piece) else None
            finally:
                if renamed and len(self.queue) == 1:            # the last one waiting: once for the whole batch
                    renamed = False
                    try:
                        sync_folder(self.folder)
                    except OSError as exc:
                        _LOG.warning('cannot sync the folder of saved chats: %s', exc)
                with self.lock:
                    self.queue.popleft()
                    if isinstance(item, Piece):
                        self.waiting -= self.raw_size(item)
                        item.raw = None
                    self.lock.notify_all()

    def _store(self, piece):
        if piece.gone:
            return
        try:
            packed = self.codec.pack(piece.kind, len(piece.block.tokens), piece.raw)
            size = self._write(piece, packed)
        except (OSError, ValueError) as exc:
            _LOG.warning('chat not saved: %s', exc)
            with self.lock:
                self._discard(piece)
            return
        with self.lock:
            if piece.gone:                                      # dropped meanwhile; the same block may be waiting again
                self._unlink(self._path(piece))
                return
            piece.size = size
            self.disk += size
            self._cache(piece, packed)
            self._limit_disk()

    def _cache(self, piece, packed):
        limit = self.ram_limit - self.queue_limit
        if len(packed) > limit or piece.data is not None:
            return
        while self.cached + len(packed) > limit:
            old = min((p for b in self.blocks.values() for p in b.pieces if p and p.data is not None), key=lambda p: (p.used, -p.kind))
            self.cached -= len(old.data)
            old.data = None
        piece.data = packed
        self.cached += len(packed)

    @property
    def queue_limit(self):
        return min(256 << 20, self.ram_limit)

    def flush(self):
        """Wait until everything saved so far is on disk."""
        with self.lock:
            while self.queue:
                self.lock.wait()

    def close(self):
        """Finish writing and release the folder."""
        with self.lock:
            if self.guard is None:
                return
            self.closing = True
            self.lock.notify_all()
        self.worker.join()
        os.close(self.guard)
        self.guard = None

    # -- the tree of blocks ----------------------------------------------------------------------------------------
    def raw_size(self, piece):
        return self.row_bytes[piece.kind] * len(piece.block.tokens)

    def _insert(self, block):
        self.blocks[block.key] = block
        self.children.setdefault(block.parent, []).append(block.key)

    def _discard(self, piece):
        """Remove a piece; without its global rows a block and all that continues it are useless."""
        if piece.gone:
            return
        if piece.kind == 0:
            self._drop(piece.block)
            return
        piece.gone = True
        piece.block.pieces[piece.kind] = None
        self._forget(piece)

    def _forget(self, piece):
        if piece.data is not None:
            self.cached -= len(piece.data)
            piece.data = None
        if piece.size:
            self.disk -= piece.size
            self._unlink(self._path(piece))

    def _drop(self, block):
        todo = [block]
        for b in todo:
            todo += [self.blocks[k] for k in self.children.get(b.key, ())]
        for b in reversed(todo):
            for piece in b.pieces:
                if piece is not None:
                    piece.gone = True
                    self._forget(piece)
            b.pieces = [None, None]
            del self.blocks[b.key]
            self.children[b.parent].remove(b.key)
            if not self.children[b.parent]:
                del self.children[b.parent]

    def _limit_disk(self):
        while self.disk > self.disk_limit and self.others:
            self._drop_other()
        while self.disk > self.disk_limit:
            # Least recently used first. A block is used whenever one after it is, so the last block goes before earlier ones.
            old = min((p for b in self.blocks.values() for p in b.pieces if p and p.size and (p.kind or b.key not in self.children)),
                      key=lambda p: (p.used, p.pin, -p.block.start, -p.kind), default=None)
            if old is None:
                return
            self._discard(old)

    def _walk(self, tokens):
        """Blocks along `tokens`, and the number of tokens they share with it."""
        chain, parent, at = [], b'', 0
        while at < len(tokens):
            best, most = None, (0, False)
            for key in self.children.get(parent, ()):
                block = self.blocks[key]
                n = shared(block.tokens, tokens[at:at + len(block.tokens)])
                if n and (n, block.pieces[1] is not None) > most:
                    best, most = block, (n, block.pieces[1] is not None)
            if best is None:
                break
            chain.append(best)
            at += most[0]
            if most[0] < self.block:
                break
            parent = best.key
        return chain, at

    def find(self, tokens, n_ctx=131072):
        """(blocks, n): the longest prefix of `tokens` that can be resumed. The last token is always decoded again."""
        with self.lock:
            chain, n = self._walk(np.asarray(tokens[:-1], np.int32))
            if chain and chain[-1].end > n_ctx:
                n = min(n, chain[-1].start)
            while n > 0:
                chain = chain[:(n - 1) // self.block + 1]
                gap = [i for i in range(max(0, n - WINDOW + 1) // self.block, len(chain)) if chain[i].pieces[1] is None]
                if not gap:
                    return chain, n
                n = gap[-1] * self.block
            return [], 0

    def notes(self):
        with self.lock:
            roots = [self.blocks[k] for k in self.children.get(b'', ())]
            return list(dict.fromkeys(b.note for b in sorted(roots, key=lambda b: -b.pieces[0].used) if b.note))

    # -- loading and saving ----------------------------------------------------------------------------------------
    def rows(self, blocks, n):
        """(block, kind, rows) of everything a session needs to resume at `n`; raises LookupError if a piece is unusable."""
        wanted = deque((block, kind) for block in blocks for kind in (0, 1) if kind == 0 or block.end > n - WINDOW)
        pool, ahead = ThreadPoolExecutor(LOADERS, 'saved-chats-load'), deque()
        try:
            while wanted or ahead:
                while wanted and len(ahead) < LOADERS + 1:          # few at a time: unpacked rows are large
                    block, kind = wanted.popleft()
                    ahead.append((block, kind, pool.submit(self._rows, block, kind)))
                block, kind, rows = ahead.popleft()
                yield block, kind, rows.result()
        finally:
            pool.shutdown(cancel_futures=True)

    def _rows(self, block, kind):
        with self.lock:
            piece = block.pieces[kind]
            if piece is None:
                raise LookupError('a saved piece is gone')
            rows, packed = piece.raw, piece.data
        if rows is None:
            if packed is None:
                packed = self._read(piece)
            rows = None if packed is None else self.codec.unpack(kind, len(block.tokens), packed)
            if rows is None:
                with self.lock:
                    self._discard(piece)
                raise LookupError('a saved piece is damaged or missing')
        return rows

    def _read(self, piece):
        try:
            with open(os.open(self._path(piece), os.O_RDONLY | os.O_NOFOLLOW), 'rb', buffering=0) as f:
                head = self._header(f)
                if head is None:
                    return None
                packed, got = buffer(head['size']), 0
                while got < len(packed):
                    k = f.readinto(memoryview(packed)[got:])
                    if not k:
                        return None
                    got += k
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError as exc:
            if exc.errno not in (errno.ENOENT, errno.EIO, errno.ELOOP):
                raise                                           # for example no memory: the file may be fine
            _LOG.warning('cannot read a saved chat: %s', exc)
            return None
        if zlib.crc32(packed) != head['crc'] or head['key'] != piece.block.key.hex():
            return None
        with self.lock:
            if not piece.gone:
                self._cache(piece, packed)
        return packed

    def _use(self, chain, n):
        paths = []
        for block in chain:
            for piece in block.pieces:
                if piece is not None and (piece.kind == 0 or block.end > n - WINDOW):
                    piece.used, piece.time = self.clock, time.time()
                    if piece.size:
                        paths.append(self._path(piece))
        if paths:
            self.queue.append(paths)
            self.lock.notify_all()

    def touch(self, chain, n):
        with self.lock:
            self.clock += 1
            self._use(chain, n)

    def save(self, tokens, note, get, final=True):
        """Keep the rows of a prompt that has been read. Copies them and returns; the background thread does the rest.

        `get(a, b, kind)` returns the rows of positions a..b-1, or None if the session lost them. It is called for what is
        not saved yet. `final` is False while the prompt is still being read.
        """
        tokens = np.asarray(tokens, np.int32)
        if len(tokens) < MIN_TOKENS or self.guard is None:
            return False
        first = max(0, len(tokens) - WINDOW - MARGIN * final)
        if .8 * (len(tokens) * self.row_bytes[0] + (len(tokens) - first) * self.row_bytes[1]) > self.disk_limit:
            # It would push out every other chat and still not fit. What was saved on the way remains.
            _LOG.warning('chat of %d tokens not saved: it does not fit the size limit of the folder', len(tokens))
            return False
        with self.lock:
            self.clock += 1
            chain, parent, new = [], b'', 0
            for a in range(0, len(tokens), self.block):
                part = tokens[a:a + self.block]
                kids = [self.blocks[k] for k in self.children.get(parent, ())]
                block = next((b for b in kids if shared(b.tokens, part) == len(part) and
                              (len(b.tokens) == len(part) or b.pieces[1] is not None)), None)        # the same, or longer
                if block is None:
                    if len(part) < self.block and not final:
                        break
                    block = Block(hashlib.sha256(parent + part.tobytes()).digest(), parent, a, part.copy(), '' if a else note)
                    new += len(part)
                chain.append(block)
                parent = block.key
            self._use([b for b in chain if b.key in self.blocks], len(tokens))
        pin = final and new >= BIG_READ
        for block in chain:
            if block.pieces[0] is None and not self._add(block, 0, get, pin):
                return False
        for block in reversed(chain):                           # the session loses the oldest rows first
            if block.end <= first and not block.pin:            # pin: it replaced the marked end of a big read
                continue
            if block.pieces[1] is None and not self._add(block, 1, get, pin):
                break
        self._prune(chain, first)
        return True

    def _add(self, block, kind, get, pin):
        rows = get(block.start, block.end, kind)
        if rows is None:
            return False
        with self.lock:
            while self.waiting and self.waiting + rows.nbytes > self.queue_limit:
                self.lock.wait()
            if kind == 0:
                if block.parent and block.parent not in self.blocks:
                    return False                                # its beginning could not be written
                self._insert(block)
                for k in list(self.children[block.parent]):     # the shorter end of an earlier save
                    b = self.blocks[k]
                    if len(b.tokens) < len(block.tokens) and shared(b.tokens, block.tokens) == len(b.tokens):
                        block.pin = block.pin or bool(b.pieces[1] and b.pieces[1].pin)
                        self._drop(b)
            elif block.key not in self.blocks:
                return False
            piece = block.pieces[kind] = Piece(block, kind, self.clock, rows, pin or block.pin)
            self.waiting += rows.nbytes
            self.queue.append(piece)
            self.lock.notify_all()
        return True

    def _prune(self, chain, first):
        """Drop recent rows that no likely resume point needs: not near the end, a branch, or the end of a big read."""
        with self.lock:
            need = first
            for block in reversed(chain):
                if len(self.children.get(block.key, ())) > 1:
                    need = min(need, block.end - WINDOW)
                piece = block.pieces[1]
                if piece is not None and block.end <= need and not piece.pin:
                    self._discard(piece)
