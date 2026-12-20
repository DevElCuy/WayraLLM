"""Zero-dependency OpenAI-compatible HTTP server for WayraLLM local inference."""
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from typing import Any, Callable, Dict, Iterable, List, Optional


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


class WayraOpenAIHandler(BaseHTTPRequestHandler):
    """Handles /v1/models and /v1/chat/completions (streaming & non-streaming)."""

    # Bound model backend: object implementing `stream_chat(prompt, max_tokens=...) -> Iterable[str]`
    # or `generate_stream(prompt, max_tokens=...) -> Iterable[str]` or a callable `(prompt, max_tokens) -> Iterable[str]`.
    model_instance: Any = None
    model_name: str = "muse-glimmer-1.5"
    _infer_lock = threading.Lock()

    def _send_json(self, status: int, data: Dict[str, Any]):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_GET(self):
        if self.path in ("/v1/models", "/models"):
            self._send_json(200, {
                "object": "list",
                "data": [
                    {
                        "id": "muse-glimmer-1.5",
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "wayrallm",
                    },
                    {
                        "id": "qwen4-35b-a3b",
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "wayrallm",
                    },
                ],
            })
        else:
            self._send_json(404, {"error": {"message": f"Endpoint {self.path} not found"}})

    def _iter_generation_chunks(self, prompt: str, max_tokens: int, model_req: str) -> Iterable[str]:
        backend = self.model_instance
        if backend is None:
            return [f"WayraLLM response placeholder for model {model_req}"]
        if hasattr(backend, "stream_chat"):
            return backend.stream_chat(prompt, max_tokens=max_tokens)
        if hasattr(backend, "generate_stream"):
            return backend.generate_stream(prompt, max_tokens=max_tokens)
        if callable(backend):
            out = backend(prompt, max_tokens)
            return [out] if isinstance(out, str) else out
        raise TypeError("Bound model_instance must expose stream_chat, generate_stream, or be callable")

    @staticmethod
    def _format_messages(messages: List[Dict[str, Any]]) -> str:
        prompt_parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            prompt_parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        prompt_parts.append("<|im_start|>assistant\n")
        return "".join(prompt_parts)

    def do_POST(self):
        if self.path not in ("/v1/chat/completions", "/chat/completions"):
            self._send_json(404, {"error": {"message": f"Endpoint {self.path} not found"}})
            return

        content_length = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_length)
        try:
            req = json.loads(post_data.decode("utf-8"))
        except Exception as e:
            self._send_json(400, {"error": {"message": f"Invalid JSON payload: {e}"}})
            return

        messages = req.get("messages", [])
        stream = bool(req.get("stream", False))
        max_tokens = int(req.get("max_tokens", 128))
        model_req = req.get("model", self.model_name)

        prompt = self._format_messages(messages)
        request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if not stream:
            with self._infer_lock:
                pieces = list(self._iter_generation_chunks(prompt, max_tokens, model_req))
            response_text = "".join(pieces)
            prompt_toks = len(prompt.split())
            comp_toks = len(pieces) if self.model_instance is not None else len(response_text.split())
            self._send_json(200, {
                "id": request_id,
                "object": "chat.completion",
                "created": created,
                "model": model_req,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": response_text,
                    },
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_toks + comp_toks,
                },
            })
            return

        # Streaming response via Server-Sent Events (SSE).
        # Explicitly send Connection: close so HTTP/1.0/1.1 clients terminate cleanly on EOF.
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        def _write_sse(payload: Any):
            if isinstance(payload, str):
                line = f"data: {payload}\n\n"
            else:
                line = f"data: {json.dumps(payload)}\n\n"
            self.wfile.write(line.encode("utf-8"))
            self.wfile.flush()

        # Initial role delta per OpenAI SSE convention
        _write_sse({
            "id": request_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_req,
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant"},
                "finish_reason": None,
            }],
        })

        with self._infer_lock:
            chunks = (
                self._iter_generation_chunks(prompt, max_tokens, model_req)
                if self.model_instance is not None
                else ["This ", "is ", "WayraLLM ", "local ", "streaming."]
            )
            for piece in chunks:
                if not piece:
                    continue
                _write_sse({
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_req,
                    "choices": [{
                        "index": 0,
                        "delta": {"content": piece},
                        "finish_reason": None,
                    }],
                })

        _write_sse({
            "id": request_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_req,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "stop",
            }],
        })
        _write_sse("[DONE]")


def make_handler(model_instance: Any = None, model_name: str = "muse-glimmer-1.5"):
    """Create a handler subclass bound to a specific model instance."""
    class BoundHandler(WayraOpenAIHandler):
        pass

    BoundHandler.model_instance = model_instance
    BoundHandler.model_name = model_name
    BoundHandler._infer_lock = threading.Lock()
    return BoundHandler


def run_server(
    port: int = 8080,
    host: str = "0.0.0.0",
    model_instance: Any = None,
    model_name: str = "muse-glimmer-1.5",
):
    handler_cls = make_handler(model_instance=model_instance, model_name=model_name)
    server_address = (host, port)
    httpd = ThreadingHTTPServer(server_address, handler_cls)
    print(f"WayraLLM OpenAI server listening on http://{host}:{port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        httpd.server_close()
