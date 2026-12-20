import inspect
import json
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
