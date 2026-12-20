import json
import threading
import time
import urllib.request

from airllm.server import ThreadingHTTPServer, WayraOpenAIHandler, make_handler


def test_openai_server_endpoints():
    test_port = 18888
    httpd = ThreadingHTTPServer(("127.0.0.1", test_port), WayraOpenAIHandler)
    server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    server_thread.start()
    time.sleep(0.05)

    try:
        # 1. Test /v1/models
        req = urllib.request.Request(f"http://127.0.0.1:{test_port}/v1/models")
        with urllib.request.urlopen(req, timeout=5) as response:
            assert response.status == 200
            data = json.loads(response.read().decode("utf-8"))
            assert data["object"] == "list"
            ids = [m["id"] for m in data["data"]]
            assert "muse-glimmer-1.5" in ids
            assert "qwen4-35b-a3b" in ids

        # 2. Test /v1/chat/completions non-streaming
        chat_req_data = json.dumps({
            "model": "muse-glimmer-1.5",
            "messages": [{"role": "user", "content": "Hello!"}],
            "stream": False,
        }).encode("utf-8")
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{test_port}/v1/chat/completions",
            data=chat_req_data,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req2, timeout=5) as response2:
            assert response2.status == 200
            res = json.loads(response2.read().decode("utf-8"))
            assert res["object"] == "chat.completion"
            assert "choices" in res
            assert len(res["choices"]) == 1
            assert res["choices"][0]["message"]["role"] == "assistant"

        # 3. Test /v1/chat/completions SSE streaming terminates cleanly
        stream_req_data = json.dumps({
            "model": "muse-glimmer-1.5",
            "messages": [{"role": "user", "content": "Stream test"}],
            "stream": True,
        }).encode("utf-8")
        req3 = urllib.request.Request(
            f"http://127.0.0.1:{test_port}/v1/chat/completions",
            data=stream_req_data,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req3, timeout=5) as response3:
            assert response3.status == 200
            assert "text/event-stream" in response3.headers.get("Content-Type", "")
            raw = response3.read().decode("utf-8")
            data_lines = [ln[6:] for ln in raw.splitlines() if ln.startswith("data: ")]
            assert data_lines[-1] == "[DONE]"
            chunks = [json.loads(x) for x in data_lines[:-1]]
            text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
            assert text == "This is WayraLLM local streaming."
            assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_openai_server_bound_streaming_backend():
    class FakeBackend:
        def __init__(self):
            self.seen = []

        def stream_chat(self, prompt: str, max_tokens: int = 128):
            self.seen.append((prompt, max_tokens))
            for tok in ("def ", "fib(n):", "\n    return n"):
                yield tok

    backend = FakeBackend()
    handler = make_handler(model_instance=backend, model_name="muse-glimmer-1.5")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    server_thread.start()

    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({
                "model": "muse-glimmer-1.5",
                "messages": [{"role": "user", "content": "Write fib"}],
                "max_tokens": 32,
                "stream": True,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            raw = resp.read().decode("utf-8")
        data_lines = [ln[6:] for ln in raw.splitlines() if ln.startswith("data: ")]
        assert data_lines[-1] == "[DONE]"
        chunks = [json.loads(x) for x in data_lines[:-1]]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        assert text == "def fib(n):\n    return n"
        assert len(backend.seen) == 1
        assert "Write fib" in backend.seen[0][0]
        assert backend.seen[0][1] == 32
    finally:
        httpd.shutdown()
        httpd.server_close()
