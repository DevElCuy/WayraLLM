"""Zero-dependency OpenAI-compatible HTTP server for WayraLLM local inference."""
import argparse
import codecs
from dataclasses import dataclass
import hmac
import ipaddress
import json
import os
from pathlib import Path
from socketserver import ThreadingMixIn
import threading
import time
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


def _is_loopback_host(host: str) -> bool:
    cleaned = host.strip().lower()
    if cleaned == "localhost":
        return True
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


@dataclass
class ChatStreamSession:
    """Active generation stream carrying exact token counts and finish reason."""
    prompt_tokens: int
    chunks: Iterator[str]
    completion_tokens: int = 0
    finish_reason: str = "stop"


class Qwen4ChatBackend:
    """Bridges `WayraQwen4` + `Qwen4Tokenizer` to OpenAI `/v1/chat/completions`."""

    VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})

    def __init__(
        self,
        engine: Any,
        tokenizer: Any = None,
        *,
        n_draft: int = 1,
        render_special: bool = True,
    ):
        if tokenizer is None:
            from .qwen4_native import Qwen4Tokenizer
            if not getattr(engine, "trunk", None):
                raise ValueError("tokenizer is required when engine has no `trunk` path")
            tokenizer = Qwen4Tokenizer(engine.trunk)
            self._owns_tokenizer = True
        else:
            self._owns_tokenizer = False

        self.engine = engine
        self.tokenizer = tokenizer
        self.n_draft = int(n_draft)
        self.render_special = bool(render_special)
        self.n_ctx = int(getattr(engine, "n_ctx", 2048))
        self.eog_ids: Tuple[int, ...] = tuple(getattr(tokenizer, "eog_ids", ()))
        self._eog_set = frozenset(self.eog_ids)

    @classmethod
    def from_gguf(
        cls,
        trunk: str,
        *,
        ple: Optional[str] = None,
        n_ctx: int = 2048,
        threads: int = 6,
        hot_mib: int = 0,
        hot_counts: Any = None,
        hot_adapt_interval: int = 0,
        n_draft: int = 1,
    ) -> "Qwen4ChatBackend":
        from .qwen4_native import Qwen4Tokenizer, WayraQwen4

        if isinstance(hot_counts, (str, Path)):
            hot_counts = np.load(str(hot_counts))
        # When hot_mib > 0 is requested without a static count table, default to online adaptation.
        if hot_mib > 0 and hot_counts is None and hot_adapt_interval == 0:
            hot_adapt_interval = 32
        tok = Qwen4Tokenizer(trunk)
        try:
            eng = WayraQwen4(
                trunk,
                ple=ple,
                n_ctx=n_ctx,
                threads=threads,
                hot_mib=hot_mib,
                hot_counts=hot_counts,
                hot_adapt_interval=hot_adapt_interval,
            )
        except Exception:
            tok.close()
            raise
        inst = cls(eng, tok, n_draft=n_draft)
        inst._owns_tokenizer = True
        inst._owns_engine = True
        return inst

    @staticmethod
    def _extract_content(raw_content: Any) -> str:
        if isinstance(raw_content, str):
            return raw_content
        if isinstance(raw_content, list):
            parts = []
            for item in raw_content:
                if not isinstance(item, dict):
                    raise ValueError("message content parts must be objects")
                ptype = item.get("type", "")
                if ptype in ("text", "input_text", "output_text"):
                    parts.append(str(item.get("text", "")))
                else:
                    raise ValueError(f"unsupported content modality for text-only Qwen4 backend: {ptype!r}")
            return "".join(parts)
        if raw_content is None:
            return ""
        raise ValueError("message content must be a string or list of text parts")

    def encode_messages(self, messages: List[Dict[str, Any]]) -> List[int]:
        """Encode OpenAI chat messages into Qwen4 ChatML token IDs.

        Framing markers use `parse_special=True`; caller message content uses
        `parse_special=False` so literal `<|im_end|>` text in user messages
        cannot inject control tokens while matching `llama_tokenize` on normal prompts.
        """
        if not isinstance(messages, list) or not messages:
            raise ValueError("`messages` must be a non-empty list")

        ids: List[int] = []
        for msg in messages:
            if not isinstance(msg, dict):
                raise ValueError("each entry in `messages` must be an object")
            role = str(msg.get("role", "")).strip()
            if role not in self.VALID_ROLES:
                raise ValueError(f"unsupported message role: {role!r}")
            content = self._extract_content(msg.get("content", ""))
            ids.extend(self.tokenizer.encode(f"<|im_start|>{role}\n", add_special=False, parse_special=True))
            if content:
                ids.extend(self.tokenizer.encode(content, add_special=False, parse_special=False))
            ids.extend(self.tokenizer.encode("<|im_end|>\n", add_special=False, parse_special=True))

        ids.extend(self.tokenizer.encode("<|im_start|>assistant\n", add_special=False, parse_special=True))
        return ids

    def open_chat_session(self, messages: List[Dict[str, Any]], max_tokens: int = 128) -> ChatStreamSession:
        if int(max_tokens) < 1:
            raise ValueError("`max_tokens` must be >= 1")
        prompt_ids = self.encode_messages(messages)
        avail = self.n_ctx - len(prompt_ids) - self.n_draft
        if avail < 1:
            raise ValueError(
                f"Prompt ({len(prompt_ids)} tokens) leaves no room in {self.n_ctx}-token context window"
            )
        budget = min(int(max_tokens), avail)

        session = ChatStreamSession(prompt_tokens=len(prompt_ids), chunks=iter(()))

        def _gen() -> Iterator[str]:
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            hit_eog = False
            if hasattr(self.engine, "generate_stream"):
                tok_iter = self.engine.generate_stream(
                    prompt_ids, budget, n_draft=self.n_draft, eos_ids=self.eog_ids
                )
            else:
                tok_ids, _ = self.engine.generate(
                    prompt_ids, budget, n_draft=self.n_draft, eos_ids=self.eog_ids
                )
                tok_iter = iter(tok_ids)

            for tid in tok_iter:
                if tid in self._eog_set:
                    hit_eog = True
                    break
                session.completion_tokens += 1
                raw = self.tokenizer.token_bytes(tid, special=self.render_special)
                piece = decoder.decode(raw, final=False)
                if piece:
                    yield piece

            tail = decoder.decode(b"", final=True)
            if tail:
                yield tail
            session.finish_reason = "stop" if hit_eog else (
                "length" if session.completion_tokens >= budget else "stop"
            )

        session.chunks = _gen()
        return session

    def close(self):
        if getattr(self, "_owns_engine", False) and hasattr(self.engine, "close"):
            self.engine.close()
        if getattr(self, "_owns_tokenizer", False) and hasattr(self.tokenizer, "close"):
            self.tokenizer.close()


class WayraOpenAIHandler(BaseHTTPRequestHandler):
    """Handles `/v1/models` and `/v1/chat/completions` (streaming & non-streaming)."""

    # Bound model backend: `Qwen4ChatBackend` (`open_chat_session`), or any object exposing
    # `stream_chat(prompt, max_tokens=...)` / `generate_stream(prompt, max_tokens=...)` / callable.
    model_instance: Any = None
    model_name: str = "qwen4-35b-a3b"
    api_key: Optional[str] = None
    cors_origin: Optional[str] = None
    _infer_lock = threading.Lock()

    def _write_cors_headers(self):
        if self.cors_origin:
            self.send_header("Access-Control-Allow-Origin", self.cors_origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send_json(self, status: int, data: Dict[str, Any], extra_headers: Optional[Dict[str, str]] = None):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._write_cors_headers()
        if extra_headers:
            for hk, hv in extra_headers.items():
                self.send_header(hk, hv)
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(
        self,
        status: int,
        message: str,
        *,
        err_type: str = "invalid_request_error",
        code: Optional[str] = None,
        extra_headers: Optional[Dict[str, str]] = None,
    ):
        self._send_json(
            status,
            {"error": {"message": message, "type": err_type, "code": code}},
            extra_headers=extra_headers,
        )

    def _check_auth(self) -> bool:
        expected = self.api_key
        if not expected:
            return True
        auth = self.headers.get("Authorization", "")
        prefix = "Bearer "
        token = auth[len(prefix):] if auth.startswith(prefix) else ""
        if not token or not hmac.compare_digest(token.encode("utf-8"), expected.encode("utf-8")):
            self._send_error_json(
                401,
                "Invalid or missing Bearer API key.",
                err_type="authentication_error",
                code="invalid_api_key",
                extra_headers={"WWW-Authenticate": "Bearer"},
            )
            return False
        return True

    def do_OPTIONS(self):
        self.send_response(204)
        self._write_cors_headers()
        self.end_headers()

    def do_GET(self):
        if not self._check_auth():
            return
        if self.path in ("/v1/models", "/models"):
            models = []
            if self.model_instance is not None:
                models.append({
                    "id": self.model_name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "wayrallm",
                })
            self._send_json(200, {"object": "list", "data": models})
        else:
            self._send_error_json(404, f"Endpoint {self.path} not found", code="not_found")

    @staticmethod
    def _format_messages(messages: List[Dict[str, Any]]) -> str:
        if not isinstance(messages, list) or not messages:
            raise ValueError("`messages` must be a non-empty list")
        prompt_parts = []
        for msg in messages:
            if not isinstance(msg, dict):
                raise ValueError("each entry in `messages` must be an object")
            role = msg.get("role", "user")
            content = Qwen4ChatBackend._extract_content(msg.get("content", ""))
            prompt_parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        prompt_parts.append("<|im_start|>assistant\n")
        return "".join(prompt_parts)

    def _open_session(self, messages: List[Dict[str, Any]], max_tokens: int) -> ChatStreamSession:
        backend = self.model_instance
        if hasattr(backend, "open_chat_session"):
            return backend.open_chat_session(messages, max_tokens=max_tokens)

        prompt = self._format_messages(messages)
        if hasattr(backend, "stream_chat"):
            raw_iter: Iterable[str] = backend.stream_chat(prompt, max_tokens=max_tokens)
        elif hasattr(backend, "generate_stream"):
            raw_iter = backend.generate_stream(prompt, max_tokens=max_tokens)
        elif callable(backend):
            out = backend(prompt, max_tokens)
            raw_iter = [out] if isinstance(out, str) else out
        else:
            raise TypeError(
                "Bound model_instance must expose open_chat_session, stream_chat, generate_stream, or be callable"
            )

        session = ChatStreamSession(prompt_tokens=len(prompt.split()), chunks=iter(()))

        def _wrap() -> Iterator[str]:
            for piece in raw_iter:
                if piece:
                    session.completion_tokens += 1
                    yield piece

        session.chunks = _wrap()
        return session

    def do_POST(self):
        if not self._check_auth():
            return
        if self.path not in ("/v1/chat/completions", "/chat/completions"):
            self._send_error_json(404, f"Endpoint {self.path} not found", code="not_found")
            return

        if self.model_instance is None:
            self._send_error_json(
                503,
                "No model is loaded on this server.",
                err_type="server_error",
                code="model_not_loaded",
            )
            return

        try:
            content_length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            self._send_error_json(400, "Invalid Content-Length header")
            return
        if content_length <= 0:
            self._send_error_json(400, "Empty request body")
            return

        post_data = self.rfile.read(content_length)
        try:
            req = json.loads(post_data.decode("utf-8"))
        except Exception as e:
            self._send_error_json(400, f"Invalid JSON payload: {e}")
            return
        if not isinstance(req, dict):
            self._send_error_json(400, "JSON payload must be an object")
            return

        model_req = req.get("model") or self.model_name
        if model_req != self.model_name:
            self._send_error_json(
                404,
                f"Model {model_req!r} is not loaded on this server (loaded: {self.model_name!r}).",
                code="model_not_found",
            )
            return

        messages = req.get("messages")
        stream = bool(req.get("stream", False))
        raw_max_tokens = req.get("max_tokens", req.get("max_completion_tokens", 128))
        try:
            max_tokens = int(raw_max_tokens)
        except (TypeError, ValueError):
            self._send_error_json(400, "`max_tokens` must be a positive integer")
            return
        if max_tokens < 1:
            self._send_error_json(400, "`max_tokens` must be >= 1")
            return

        try:
            session = self._open_session(messages, max_tokens=max_tokens)
        except ValueError as e:
            self._send_error_json(400, str(e))
            return

        request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if not stream:
            try:
                with self._infer_lock:
                    pieces = list(session.chunks)
            except ValueError as e:
                self._send_error_json(400, str(e))
                return
            except Exception as e:
                self._send_error_json(500, f"Inference failed: {e}", err_type="server_error")
                return

            response_text = "".join(pieces)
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
                    "finish_reason": session.finish_reason,
                }],
                "usage": {
                    "prompt_tokens": session.prompt_tokens,
                    "completion_tokens": session.completion_tokens,
                    "total_tokens": session.prompt_tokens + session.completion_tokens,
                },
            })
            return

        # Streaming response via Server-Sent Events (SSE).
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self._write_cors_headers()
        self.end_headers()

        def _write_sse(payload: Any):
            line = f"data: {payload}\n\n" if isinstance(payload, str) else f"data: {json.dumps(payload)}\n\n"
            self.wfile.write(line.encode("utf-8"))
            self.wfile.flush()

        try:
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
                for piece in session.chunks:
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
                    "finish_reason": session.finish_reason,
                }],
            })
            _write_sse("[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            # Client disconnected mid-stream; closing `session.chunks` aborts native generation.
            close_fn = getattr(session.chunks, "close", None)
            if callable(close_fn):
                close_fn()


def make_handler(
    model_instance: Any = None,
    model_name: str = "qwen4-35b-a3b",
    *,
    api_key: Optional[str] = None,
    cors_origin: Optional[str] = None,
):
    """Create a handler subclass bound to a specific model instance and security config."""
    class BoundHandler(WayraOpenAIHandler):
        pass

    BoundHandler.model_instance = model_instance
    BoundHandler.model_name = model_name
    BoundHandler.api_key = api_key
    BoundHandler.cors_origin = cors_origin
    BoundHandler._infer_lock = threading.Lock()
    return BoundHandler


def create_server(
    *,
    port: int = 8080,
    host: str = "127.0.0.1",
    model_instance: Any = None,
    model_name: str = "qwen4-35b-a3b",
    api_key: Optional[str] = None,
    cors_origin: Optional[str] = None,
    allow_unauthenticated_remote: bool = False,
) -> ThreadingHTTPServer:
    eff_key = api_key if api_key is not None else (os.environ.get("WAYRA_API_KEY") or None)
    if not _is_loopback_host(host) and not eff_key and not allow_unauthenticated_remote:
        raise ValueError(
            f"Refusing to bind non-loopback host {host!r} without an `api_key` (or WAYRA_API_KEY). "
            "Bind to 127.0.0.1 or configure an API key."
        )
    handler_cls = make_handler(
        model_instance=model_instance,
        model_name=model_name,
        api_key=eff_key,
        cors_origin=cors_origin,
    )
    return ThreadingHTTPServer((host, port), handler_cls)


def run_server(
    port: int = 8080,
    host: str = "127.0.0.1",
    model_instance: Any = None,
    model_name: str = "qwen4-35b-a3b",
    *,
    api_key: Optional[str] = None,
    cors_origin: Optional[str] = None,
    allow_unauthenticated_remote: bool = False,
):
    httpd = create_server(
        port=port,
        host=host,
        model_instance=model_instance,
        model_name=model_name,
        api_key=api_key,
        cors_origin=cors_origin,
        allow_unauthenticated_remote=allow_unauthenticated_remote,
    )
    actual_host, actual_port = httpd.server_address[:2]
    print(f"WayraLLM OpenAI server listening on http://{actual_host}:{actual_port} (model={model_name})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        httpd.server_close()


def _main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="WayraLLM local OpenAI-compatible server for Qwen4-35B-A3B.")
    parser.add_argument("--qwen4-trunk", required=True, help="Path to Qwen4 trunk GGUF (-00001-of-00002.gguf)")
    parser.add_argument("--qwen4-ple", default=None, help="Optional path to Qwen4 PLE shard (-00002-of-00002.gguf)")
    parser.add_argument("--model-name", default="qwen4-35b-a3b", help="Model ID exposed on /v1/models")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    parser.add_argument("--n-ctx", type=int, default=2048, help="Context size 1..2048 (default: 2048)")
    parser.add_argument("--threads", type=int, default=6, help="CPU MoE worker threads (default: 6)")
    parser.add_argument("--hot-mib", type=int, default=0, help="VRAM hot-expert budget in MiB (default: 0)")
    parser.add_argument("--hot-counts", default=None, help="Path to .npy [41, 256] expert count table for --hot-mib")
    parser.add_argument(
        "--hot-adapt-interval",
        type=int,
        default=0,
        help="Decode steps between online GPU hot-expert bank refreshes (0=static, e.g. 32 for long answers)",
    )
    parser.add_argument("--n-draft", type=int, default=1, help="MTP draft tokens 0..3 (default: 1)")
    parser.add_argument("--api-key", default=None, help="Bearer API key (or set WAYRA_API_KEY)")
    args = parser.parse_args(argv)

    backend = Qwen4ChatBackend.from_gguf(
        args.qwen4_trunk,
        ple=args.qwen4_ple,
        n_ctx=args.n_ctx,
        threads=args.threads,
        hot_mib=args.hot_mib,
        hot_counts=args.hot_counts,
        hot_adapt_interval=args.hot_adapt_interval,
        n_draft=args.n_draft,
    )
    try:
        run_server(
            port=args.port,
            host=args.host,
            model_instance=backend,
            model_name=args.model_name,
            api_key=args.api_key,
        )
    finally:
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
