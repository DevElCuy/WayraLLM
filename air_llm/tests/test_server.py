import inspect
import json
import logging
from pathlib import Path
import threading
import urllib.error
import urllib.request

import pytest

from airllm import qwen4_native as q
from airllm.server import (
    Qwen4ChatBackend,
    ThreadingHTTPServer,
    WayraOpenAIHandler,
    create_server,
    make_handler,
    run_server,
)

TRUNK = Path("/sandbox/models/qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf")
HELD0_PROMPT = Path("/sandbox/qwen4-campaign/decode/prompts/held/0.txt")
HELD0_IDS = Path("/sandbox/qwen4-campaign/decode/ref/held0.ids")


def _http_request(url: str, *, data=None, headers=None):
    hdrs = dict(headers or {})
    body = None
    if data is not None:
        body = json.dumps(data).encode("utf-8") if not isinstance(data, bytes) else data
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=body, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers), resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read().decode("utf-8")


def test_unloaded_server_returns_503_instead_of_placeholders():
    httpd = create_server(port=0, host="127.0.0.1", model_instance=None)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        # 1. /v1/models reports no loaded models when model_instance is None
        status, _, body = _http_request(f"http://127.0.0.1:{port}/v1/models")
        assert status == 200
        assert json.loads(body) == {"object": "list", "data": []}

        # 2. Non-streaming chat completion returns 503 model_not_loaded (no fake reply)
        status, _, body = _http_request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data={"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hi"}], "stream": False},
        )
        assert status == 503
        err = json.loads(body)["error"]
        assert err["code"] == "model_not_loaded"

        # 3. Streaming chat completion also returns 503 model_not_loaded
        status, _, body = _http_request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data={"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hi"}], "stream": True},
        )
        assert status == 503
        assert json.loads(body)["error"]["code"] == "model_not_loaded"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_network_defaults_to_loopback_and_enforces_api_key(monkeypatch):
    monkeypatch.delenv("WAYRA_API_KEY", raising=False)

    # Default host in run_server & create_server must be 127.0.0.1 (never 0.0.0.0)
    assert inspect.signature(run_server).parameters["host"].default == "127.0.0.1"
    assert inspect.signature(create_server).parameters["host"].default == "127.0.0.1"

    # Binding 0.0.0.0 without an API key is rejected before opening a socket
    with pytest.raises(ValueError, match="non-loopback"):
        create_server(host="0.0.0.0", port=0, model_instance=None)

    # API key auth enforced when configured
    class EchoBackend:
        def stream_chat(self, prompt: str, max_tokens: int = 16):
            yield "ok"

    httpd = create_server(
        host="127.0.0.1", port=0, model_instance=EchoBackend(), model_name="qwen4-35b-a3b", api_key="s3cr3t"
    )
    port = httpd.server_address[1]
    assert httpd.server_address[0] == "127.0.0.1"
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        status, hdrs, body = _http_request(f"http://127.0.0.1:{port}/v1/models")
        assert status == 401
        assert json.loads(body)["error"]["code"] == "invalid_api_key"
        assert hdrs.get("WWW-Authenticate") == "Bearer"

        status, _, _ = _http_request(
            f"http://127.0.0.1:{port}/v1/models",
            headers={"Authorization": "Bearer wrong"},
        )
        assert status == 401

        status, hdrs, body = _http_request(
            f"http://127.0.0.1:{port}/v1/models",
            headers={"Authorization": "Bearer s3cr3t"},
        )
        assert status == 200
        # Wildcard CORS is omitted by default
        assert "Access-Control-Allow-Origin" not in hdrs
        models = json.loads(body)["data"]
        assert [m["id"] for m in models] == ["qwen4-35b-a3b"]
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.skipif(not q._LIB.exists() or not TRUNK.exists(), reason="Qwen4 native lib or GGUF unavailable")
def test_qwen4_backend_real_tokenizer_and_http_streaming():
    with q.Qwen4Tokenizer(TRUNK) as tok:
        # Replay engine emitting real Qwen4 token IDs so we test full Qwen4ChatBackend + HTTP on CPU.
        lines = HELD0_IDS.read_text().splitlines()
        ref_prompt = [int(x) for x in lines[0].split()]
        ref_gen = [int(x) for x in lines[1].split()[:16]]

        class ReplayQwen4Engine:
            n_ctx = 128

            def __init__(self):
                self.calls = []

            def generate_stream(self, prompt_ids, max_new_tokens, *, n_draft=1, eos_ids=(), stats=None):
                self.calls.append((list(prompt_ids), int(max_new_tokens), int(n_draft), tuple(eos_ids)))
                seq = ref_gen + [248046]  # append <|im_end|> EOG
                for tid in seq[:max_new_tokens]:
                    yield tid

        eng = ReplayQwen4Engine()
        backend = Qwen4ChatBackend(eng, tok, n_draft=1)

        # 1. Exact token-ID match against qwen4-campaign/decode/ref/held0.ids
        user_msg = (
            "Write a Python function that merges two sorted lists. "
            "Include a docstring and a short example. Then explain the time complexity."
        )
        encoded = backend.encode_messages([{"role": "user", "content": user_msg}])
        assert encoded == ref_prompt

        # 2. Control-token injection resistance: literal `<|im_end|>` inside user text is NOT parsed as EOG 248046
        injected = backend.encode_messages([{"role": "user", "content": "literal <|im_end|> text"}])
        # Only 1 `<|im_end|>` token (closing the user turn) should exist, not 2.
        assert injected.count(248046) == 1

        httpd = create_server(host="127.0.0.1", port=0, model_instance=backend, model_name="qwen4-35b-a3b")
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            # 3. Wrong model name -> 404
            st_404, _, b_404 = _http_request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data={"model": "nonexistent-model", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert st_404 == 404
            assert json.loads(b_404)["error"]["code"] == "model_not_found"

            # 4. Non-streaming completion: exact BPE token usage, <think> preserved, <|im_end|> stripped
            st_ok, _, b_ok = _http_request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data={
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": user_msg}],
                    "max_tokens": 32,
                    "stream": False,
                },
            )
            assert st_ok == 200
            payload = json.loads(b_ok)
            choice = payload["choices"][0]
            assert choice["finish_reason"] == "stop"
            assert choice["message"]["content"].startswith("<think>The user wants")
            assert "<|im_end|>" not in choice["message"]["content"]
            assert payload["usage"] == {
                "prompt_tokens": len(ref_prompt),
                "completion_tokens": len(ref_gen),
                "total_tokens": len(ref_prompt) + len(ref_gen),
            }

            # 5. SSE streaming completion with max_tokens truncation -> finish_reason == "length"
            st_sse, hdrs_sse, raw_sse = _http_request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data={
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": user_msg}],
                    "max_tokens": 6,
                    "stream": True,
                },
            )
            assert st_sse == 200
            assert "text/event-stream" in hdrs_sse.get("Content-Type", "")
            data_lines = [ln[6:] for ln in raw_sse.splitlines() if ln.startswith("data: ")]
            assert data_lines[-1] == "[DONE]"
            chunks = [json.loads(x) for x in data_lines[:-1]]
            streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
            assert streamed == tok.decode(ref_gen[:6], special=True)
            assert chunks[-1]["choices"][0]["finish_reason"] == "length"

            # 6. Context overflow -> 400 Bad Request
            st_400, _, b_400 = _http_request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data={
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": "word " * 200}],
                    "max_tokens": 8,
                },
            )
            assert st_400 == 400
            assert "context" in json.loads(b_400)["error"]["message"].lower()
        finally:
            httpd.shutdown()
            httpd.server_close()


class MuseVocab:
    eog_ids = (99,)
    controls = {1: '<|start|>', 2: '<|message|>', 3: '<|eom|>'}

    def token_bytes(self, tid):
        return {4: b' to=self', 5: b'hidden', 6: b'assistant to=user',
                7: b'\xc3', 8: b'\xb1', 9: b'!'}[tid]

    def encode_chat(self, messages, effort, direct):
        assert messages == [{'role': 'user', 'content': 'Hi'}]
        return [10, 11, 12]


class MuseReplay:
    n_ctx = 14

    def generate_stream(self, prompt, budget, *, n_draft, eos_ids, stats, draft_policy, copy_spans, reuse_cache):
        assert prompt == [10, 11, 12] and budget <= 11
        assert n_draft == 15 and eos_ids == (99,)
        assert draft_policy == 'adaptive' and copy_spans is True and reuse_cache is True
        self.closed = False
        try:
            yield from [4, 2, 5, 3, 1, 6, 2, 7, 8, 9, 99][:budget]
        finally:
            stats.update(reused=2, prefill_s=0.25, steps=4)
            self.closed = True


def test_muse_request_logs_cache_reuse(caplog):
    from airllm.server import MuseChatBackend

    backend = MuseChatBackend(MuseReplay(), MuseVocab())
    with caplog.at_level(logging.DEBUG, logger='airllm.server'):
        session = backend.open_chat_session([{'role': 'user', 'content': 'Hi'}], max_tokens=11)
        assert ''.join(session.chunks) == 'ñ!'
    assert 'Muse request: 3 prompt tokens, 2 reused, prefill 0.25 s, 4 steps' in caplog.text
    with pytest.raises(ValueError, match='reuse_cache'):
        MuseChatBackend(MuseReplay(), MuseVocab(), reuse_cache=1)


def test_muse_http_and_streaming():
    from airllm.server import MuseChatBackend

    engine = MuseReplay()
    backend = MuseChatBackend(engine, MuseVocab())
    messages = [{'role': 'user', 'content': [{'type': 'text', 'text': 'Hi'}]}]
    httpd = create_server(port=0, model_instance=backend)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{httpd.server_port}/v1/'
    try:
        model = json.loads(_http_request(url + 'models')[2])['data'][0]['id']
        assert model == 'muse-glimmer-1.5-30b'
        data = {'model': model, 'messages': messages}
        endpoint = url + 'chat/completions'
        status, _, raw = _http_request(endpoint, data=data)
        assert status == 200
        reply = json.loads(raw)
        assert reply['choices'][0]['message']['content'] == 'ñ!'
        assert reply['choices'][0]['finish_reason'] == 'stop'
        assert reply['usage'] == {'prompt_tokens': 3, 'completion_tokens': 10, 'total_tokens': 13}
        status, _, raw = _http_request(endpoint, data=dict(data, stream=True, max_tokens=9))
        assert status == 200 and 'hidden' not in raw
        events = [ln[6:] for ln in raw.splitlines() if ln.startswith('data: ')]
        assert events.pop() == '[DONE]'
        chunks = [json.loads(line)['choices'][0] for line in events]
        assert ''.join(c['delta'].get('content', '') for c in chunks) == 'ñ'
        assert chunks[-1]['finish_reason'] == 'length'
        session = backend.open_chat_session(messages)
        assert next(session.chunks) == 'ñ' and not engine.closed
        session.chunks.close()
        assert engine.closed
        engine.n_ctx = 3
        assert _http_request(endpoint, data=data)[0] == 400
        for invalid in ([], [{'role': 'tool', 'content': 'Hi'}],
                        [{'role': 'user', 'content': [{'type': 'image_url'}]}]):
            assert _http_request(endpoint, data={'messages': invalid})[0] == 400
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_muse_cli(monkeypatch):
    from airllm import server

    opened = {}

    class Stub:
        def close(self):
            opened['closed'] = True

    def load(path, **kw):
        opened.update(kw, path=path)
        return Stub()

    monkeypatch.setattr(server.MuseChatBackend, 'from_gguf', load)
    monkeypatch.setattr(server, 'run_server', lambda **kw: None)
    server._main(['--muse-model', 'target', '--muse-drafter', 'draft', '--muse-prefill-batch', '160'])
    assert opened['path'] == 'target' and opened['drafter'] == 'draft'
    assert opened['cpu_layers'] == 48
    assert opened['prefill_batch'] == 160 and opened['n_draft'] == 15 and opened['closed']
    assert opened['draft_policy'] == 'adaptive' and opened['copy_spans'] is True and opened['reuse_cache'] is True
    server._main(['--muse-model', 'target', '--muse-cpu-layers', '0'])
    assert opened['cpu_layers'] == 0
    server._main(['--muse-model', 'target', '--muse-drafter', 'unused', '--n-draft', '0', '--no-muse-reuse-cache'])
    assert opened['reuse_cache'] is False and opened['prefill_batch'] == 224
    assert opened['drafter'] is None and opened['n_draft'] == 0
    server._main(['--muse-model', 'target', '--muse-drafter', 'draft', '--muse-draft-policy', 'fixed',
                  '--no-muse-copy-spans'])
    assert opened['n_draft'] == 3 and opened['draft_policy'] == 'fixed' and opened['copy_spans'] is False
    with pytest.raises(SystemExit):
        server._main(['--qwen4-trunk', 'trunk', '--muse-draft-policy', 'fixed'])
    with pytest.raises(SystemExit):
        server._main(['--qwen4-trunk', 'trunk', '--no-muse-reuse-cache'])
    with pytest.raises(SystemExit):
        server._main(['--muse-model', 'target', '--qwen4-trunk', 'wrong'])


@pytest.mark.parametrize('ids, direct, expected', [
    ([10, 2, 9, 99], False, '!'),
    ([10, 11, 4, 2, 5, 99], False, ''),  # long invalid recipient
    ([4, 2, 5, 3, 1, 10, 2, 5, 99], False, ''),  # missing role on restart
    ([6, 2, 5, 99], False, ''),  # role already present in template
    ([10, 99], False, ''),  # incomplete header
    ([4, 2, 5, 3, 1, 6, 2, 9, 99], False, '!'),
    ([9, 3, 1, 4, 2, 5, 99], True, '!'),
    ([7, 3, 1, 6, 2, 8, 99], True, '\ufffd\ufffd'),  # no UTF-8 across frames
])
def test_muse_framing(ids, direct, expected):
    from airllm.muse_chat import visible_text
    from airllm.server import ChatStreamSession

    class Vocab(MuseVocab):
        def token_bytes(self, tid):
            if tid == 10:
                return b' to=user'
            if tid == 11:
                return b' ' * 56
            return super().token_bytes(tid)

    session = ChatStreamSession(1, iter(()))
    assert ''.join(visible_text(Vocab(), iter(ids), session, direct)) == expected
    assert session.completion_tokens == len(ids) - 1


def test_muse_http_failures_and_reuse():
    from airllm.server import MuseChatBackend

    class Faults(MuseReplay):
        attempts = 0
        releases = 0

        def generate_stream(self, *args, **kwargs):
            self.attempts += 1
            try:
                if self.attempts <= 2:
                    raise ValueError('internal details')
                yield 9
                if self.attempts == 3:
                    raise TimeoutError('internal details')
                yield 99
            finally:
                self.releases += 1

    engine = Faults()
    backend = MuseChatBackend(engine, MuseVocab(), direct=True)
    srv = create_server(port=0, model_instance=backend)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{srv.server_port}/v1/chat/completions'
    try:
        data = {'messages': [{'role': 'user', 'content': 'Hi'}]}
        status, _, raw = _http_request(url, data=data)
        assert status == 500 and 'internal details' not in raw
        for partial in (False, True):
            status, _, raw = _http_request(url, data=dict(data, stream=True))
            assert status == 200 and 'internal details' not in raw
            events = [x[6:] for x in raw.splitlines() if x.startswith('data: ')]
            assert events.pop() == '[DONE]'
            assert json.loads(events.pop())['error']['code'] == 'inference_failed'
            assert len(events) == 1 + int(partial)
            assert all(json.loads(e)['choices'][0]['finish_reason'] is None for e in events)
        status, _, raw = _http_request(url, data=data)
        assert status == 200 and json.loads(raw)['choices'][0]['message']['content'] == '!'
        assert engine.releases == 4
    finally:
        srv.shutdown()
        srv.server_close()


def test_muse_hidden_generation_stops_on_shutdown():
    from airllm.server import MuseChatBackend

    started = threading.Event()
    release = threading.Event()
    closed = threading.Event()

    class Hidden(MuseReplay):
        def generate_stream(self, *args, **kwargs):
            try:
                yield 4
                yield 2
                started.set()
                assert release.wait(3)
                yield 5
                pytest.fail('continued after shutdown')
            finally:
                closed.set()

    srv = create_server(port=0, model_instance=MuseChatBackend(Hidden(), MuseVocab()))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{srv.server_port}/v1/chat/completions'
    response = []
    client = threading.Thread(target=lambda: response.append(_http_request(
        url, data={'messages': [{'role': 'user', 'content': 'Hi'}], 'stream': True})))
    client.start()
    try:
        assert started.wait(2)
        srv.stopping.set()
        release.set()
        client.join(4)
        assert closed.is_set()
        assert 'hidden' not in response[0][2] and 'inference_failed' in response[0][2]
    finally:
        release.set()
        srv.shutdown()
        srv.server_close()
        client.join()


@pytest.mark.parametrize('stream', [False, True])
def test_terminal_muse_error_disables_backend(stream, caplog):
    from airllm.muse_native import WayraMuse
    from airllm.server import MuseChatBackend

    class FailedGraph:
        def wmg_reset(self, handle):
            return 0

        def wmg_decode(self, *args):
            return 1

        def wmg_needs_reopen(self, handle):
            return 1

        def wmg_error(self):
            return b'internal graph details'

        def wmg_close(self, handle):
            pass

    engine = WayraMuse.__new__(WayraMuse)
    engine.lib, engine.handle = FailedGraph(), 1
    engine.n_ctx = engine.prefill_batch = 128
    backend = MuseChatBackend(engine, MuseVocab(), direct=True)
    srv = create_server(port=0, model_instance=backend)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{srv.server_port}/v1/'
    data = {'messages': [{'role': 'user', 'content': 'Hi'}], 'stream': stream}
    try:
        assert json.loads(_http_request(url + 'models')[2])['data']
        status, _, body = _http_request(url + 'chat/completions', data=data)
        assert status == (200 if stream else 503)
        assert 'model_unavailable' in body and 'internal graph details' not in body
        assert ('[DONE]' in body) == stream
        assert engine.needs_reopen and not backend.available
        assert 'restart the server' in caplog.text
        assert not json.loads(_http_request(url + 'models')[2])['data']
        assert _http_request(url + 'chat/completions', data=data)[0] == 503
    finally:
        srv.shutdown()
        srv.server_close()
        engine.close()


def test_muse_shared_admission_and_request_types():
    import http.client
    from airllm.server import MuseChatBackend

    backend = MuseChatBackend(MuseReplay(), MuseVocab())
    srv = create_server(port=0, model_instance=backend)
    second = make_handler(backend)
    assert srv.RequestHandlerClass._infer_lock is second._infer_lock
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    endpoint = f'http://127.0.0.1:{srv.server_port}/v1/chat/completions'
    data = {'messages': [{'role': 'user', 'content': 'Hi'}]}
    try:
        for bad in ({'max_tokens': True}, {'max_tokens': 1.9}, {'max_tokens': '2'},
                    {'max_completion_tokens': False}, {'stream': 'false'}, {'stream': 1}):
            assert _http_request(endpoint, data=dict(data, **bad))[0] == 400
        # Do not send the oversized body: the server must reject its header first.
        conn = http.client.HTTPConnection(*srv.server_address, timeout=3)
        conn.request('POST', '/v1/chat/completions', headers={'Content-Length': str(2**20 + 1)})
        assert conn.getresponse().status == 413
        conn.close()
        with second._admission, second._admission:
            status, _, body = _http_request(endpoint, data=data)
            assert status == 503 and json.loads(body)['error']['code'] == 'model_busy'
        assert _http_request(endpoint, data=data)[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_zero_draft_backend_skips_weights(monkeypatch):
    from airllm import muse_chat, muse_native
    from airllm.server import MuseChatBackend

    opened = []

    class Stub:
        def __init__(self, *args, **kwargs):
            opened.append(args)

        def close(self):
            pass

    monkeypatch.setattr(muse_chat, 'MuseTokenizer', Stub)
    monkeypatch.setattr(muse_native, 'WayraMuse', Stub)
    for k, path in [(0, None), (3, 'draft')]:
        backend = MuseChatBackend.from_gguf('target', drafter='draft', n_draft=k)
        assert opened[-1] == ('target', path)
        backend.close()
        assert not backend.available


def test_backend_value_error_before_stream_is_not_a_client_error():
    class Broken:
        def open_chat_session(self, *args, **kwargs):
            raise ValueError('internal tokenizer detail')

    srv = create_server(port=0, model_instance=Broken())
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    endpoint = f'http://127.0.0.1:{srv.server_port}/v1/chat/completions'
    try:
        for stream in (False, True):
            data = {'messages': [{'role': 'user', 'content': 'Hi'}], 'stream': stream}
            status, _, body = _http_request(endpoint, data=data)
            assert status == 500 and 'internal' not in body
            assert json.loads(body)['error']['code'] == 'inference_failed'
    finally:
        srv.shutdown()
        srv.server_close()


def test_shutdown_drains_queued_request_without_interrupting_other_binding():
    """A busy generation on another server must not hold this server open."""
    from airllm.server import MuseChatBackend

    waiting = threading.Event()
    backend = MuseChatBackend(MuseReplay(), MuseVocab())
    other = make_handler(backend)
    srv = create_server(port=0, model_instance=backend)
    original = srv.RequestHandlerClass._stopping

    def check(handler):
        if getattr(handler, 'waiting', False):
            waiting.set()
        handler.waiting = True
        return original(handler)

    srv.RequestHandlerClass._stopping = check
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{srv.server_port}/v1/chat/completions'
    data = {'messages': [{'role': 'user', 'content': 'Hi'}]}
    responses = []
    client = threading.Thread(target=lambda: responses.append(_http_request(url, data=data)))
    try:
        with other._infer_lock:
            client.start()
            assert waiting.wait(2)
            srv.stopping.set()
            client.join(2)
            assert not client.is_alive() and responses[0][0] == 503
    finally:
        srv.shutdown()
        srv.server_close()
        client.join()
