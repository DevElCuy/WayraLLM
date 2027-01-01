"""OpenAI-compatible HTTP server for WayraLLM local inference."""
import argparse
import codecs
from dataclasses import dataclass
from datetime import date
import hmac
import ipaddress
import json
import logging
import os
from pathlib import Path
import signal
from socketserver import ThreadingMixIn
import threading
import time
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np


_LOG = logging.getLogger(__name__)
_MAX_BODY = 1 << 20  # 1 MiB for a text-only request


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    # Drain active requests before the CLI frees native model and vocab handles.
    daemon_threads = False

    def __init__(self, *args, **kwargs):
        self.stopping = threading.Event()
        super().__init__(*args, **kwargs)

    def server_close(self):
        self.stopping.set()
        super().server_close()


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
    on_progress: Optional[Callable[[], None]] = None


class _InvalidRequest(ValueError):
    """Only explicit client validation errors are safe to include in responses."""


@dataclass(frozen=True)
class _ChatRequest:
    model: str
    messages: List[Dict[str, Any]]
    stream: bool
    max_tokens: int

    @classmethod
    def parse(cls, req, default_model):
        if not isinstance(req, dict):
            raise _InvalidRequest("JSON payload must be an object")
        model = req.get("model", default_model)
        if not isinstance(model, str) or not model:
            raise _InvalidRequest("`model` must be a non-empty string")
        messages = req.get("messages")
        if not isinstance(messages, list) or not messages:
            raise _InvalidRequest("`messages` must be a non-empty list")
        stream = req.get("stream", False)
        if not isinstance(stream, bool):
            raise _InvalidRequest("`stream` must be a boolean")
        for key in ("max_tokens", "max_completion_tokens"):
            if key in req and (type(req[key]) is not int or req[key] < 1):
                raise _InvalidRequest(f"`{key}` must be a positive integer")
        limit = req.get("max_tokens", req.get("max_completion_tokens", 128))
        return cls(model, messages, stream, limit)


def _extract_content(raw_content: Any) -> str:
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts = []
        for item in raw_content:
            if not isinstance(item, dict):
                raise _InvalidRequest("message content parts must be objects")
            ptype = item.get("type", "")
            if ptype in ("text", "input_text", "output_text"):
                if not isinstance(item.get("text"), str):
                    raise _InvalidRequest("message text must be a string")
                parts.append(item["text"])
            else:
                raise _InvalidRequest(f"unsupported content modality for text-only backend: {ptype!r}")
        return "".join(parts)
    if raw_content is None:
        return ""
    raise _InvalidRequest("message content must be a string or list of text parts")


class Qwen4ChatBackend:
    """Bridges `WayraQwen4` + `Qwen4Tokenizer` to OpenAI `/v1/chat/completions`."""

    model_name = "qwen4-35b-a3b"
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

        self._infer_lock = threading.Lock()
        self._admission = threading.BoundedSemaphore(2)
        self.engine = engine
        self.tokenizer = tokenizer
        self.n_draft = int(n_draft)
        self.render_special = bool(render_special)
        self.n_ctx = int(getattr(engine, "n_ctx", 2048))
        self.eog_ids: Tuple[int, ...] = tuple(getattr(tokenizer, "eog_ids", ()))
        self._eog_set = frozenset(self.eog_ids)
        self._closed = False

    @property
    def available(self) -> bool:
        return not self._closed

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
        hot_adapt_interval: Optional[int] = None,
        n_draft: int = 1,
    ) -> "Qwen4ChatBackend":
        from .qwen4_native import Qwen4Tokenizer, WayraQwen4

        if isinstance(hot_counts, (str, Path)):
            hot_counts = np.load(str(hot_counts), allow_pickle=False)
        # None = auto (32 steps when hot_mib > 0 without static counts, else 0); explicit 0 stays static.
        if hot_adapt_interval is None:
            hot_adapt_interval = 32 if (hot_mib > 0 and hot_counts is None) else 0
        elif hot_adapt_interval < 0:
            raise ValueError("hot_adapt_interval must be >= 0")
        if hot_mib > 0 and hot_counts is None and hot_adapt_interval == 0:
            raise ValueError("A nonzero static Qwen4 hot bank requires --hot-counts")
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

    def encode_messages(self, messages: List[Dict[str, Any]]) -> List[int]:
        """Encode OpenAI chat messages into Qwen4 ChatML token IDs.

        Framing markers use `parse_special=True`; caller message content uses
        `parse_special=False` so literal `<|im_end|>` text in user messages
        cannot inject control tokens while matching `llama_tokenize` on normal prompts.
        """
        if not isinstance(messages, list) or not messages:
            raise _InvalidRequest("`messages` must be a non-empty list")

        ids: List[int] = []
        for msg in messages:
            if not isinstance(msg, dict):
                raise _InvalidRequest("each entry in `messages` must be an object")
            role = str(msg.get("role", "")).strip()
            if role not in self.VALID_ROLES:
                raise _InvalidRequest(f"unsupported message role: {role!r}")
            content = _extract_content(msg.get("content", ""))
            ids.extend(self.tokenizer.encode(f"<|im_start|>{role}\n", add_special=False, parse_special=True))
            if content:
                ids.extend(self.tokenizer.encode(content, add_special=False, parse_special=False))
            ids.extend(self.tokenizer.encode("<|im_end|>\n", add_special=False, parse_special=True))

        ids.extend(self.tokenizer.encode("<|im_start|>assistant\n", add_special=False, parse_special=True))
        return ids

    def open_chat_session(self, messages: List[Dict[str, Any]], max_tokens: int = 128) -> ChatStreamSession:
        if int(max_tokens) < 1:
            raise _InvalidRequest("`max_tokens` must be >= 1")
        prompt_ids = self.encode_messages(messages)
        avail = self.n_ctx - len(prompt_ids) - self.n_draft
        if avail < 1:
            raise _InvalidRequest(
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

            try:
                for tid in tok_iter:
                    if session.on_progress is not None:
                        session.on_progress()
                    if tid in self._eog_set:
                        hit_eog = True
                        break
                    session.completion_tokens += 1
                    raw = self.tokenizer.token_bytes(tid, special=self.render_special)
                    piece = decoder.decode(raw, final=False)
                    if piece:
                        yield piece
                    if session.completion_tokens >= budget:
                        break
            finally:
                close_iter = getattr(tok_iter, "close", None)
                if close_iter is not None:
                    close_iter()

            tail = decoder.decode(b"", final=True)
            if tail:
                yield tail
            session.finish_reason = "stop" if hit_eog else (
                "length" if session.completion_tokens >= budget else "stop"
            )

        session.chunks = _gen()
        return session

    def close(self):
        with self._infer_lock:
            self._closed = True
            if getattr(self, "_owns_engine", False) and hasattr(self.engine, "close"):
                self.engine.close()
                self._owns_engine = False
            if getattr(self, "_owns_tokenizer", False) and hasattr(self.tokenizer, "close"):
                self.tokenizer.close()
                self._owns_tokenizer = False


def _log_muse_stats(tokens, stats, prompt_tokens):
    try:
        yield from tokens
    finally:
        if stats:
            _LOG.debug('Muse request: %d prompt tokens, %d reused, prefill %.2f s, %d steps',
                       prompt_tokens, stats.get('reused', 0), stats.get('prefill_s', 0.0), stats.get('steps', 0))


class MuseChatBackend:
    """One Muse Glimmer 1.5 text session, serialized by the HTTP handler."""

    model_name = 'muse-glimmer-1.5-30b'

    def __init__(self, engine, tokenizer, *, n_draft=15, reasoning_effort='low', direct=False,
                 draft_policy='adaptive', copy_spans=True, reuse_cache=True):
        if type(n_draft) is not int or not 0 <= n_draft <= 15:
            raise ValueError('Muse draft length must be 0..15')
        if reasoning_effort not in ('low', 'medium', 'high', 'xhigh'):
            raise ValueError('Unsupported Muse reasoning effort')
        if draft_policy not in ('adaptive', 'fixed') or type(copy_spans) is not bool:
            raise ValueError("Muse draft_policy must be 'adaptive' or 'fixed' and copy_spans a bool")
        if type(reuse_cache) is not bool:
            raise ValueError('Muse reuse_cache must be a bool')
        # Adaptive: n_draft is the maximum, 3, 7 or 15 drafter tokens per step.
        # Copy spans: long repeats of the prompt verified in one streamed pass.
        self.draft_policy = draft_policy
        self.copy_spans = copy_spans
        # Reuse: keep the KV of the prompt prefix shared with the previous request.
        self.reuse_cache = reuse_cache
        self._infer_lock = threading.Lock()
        self._admission = threading.BoundedSemaphore(2)
        self.engine = engine
        self.tokenizer = tokenizer
        self.n_draft = n_draft
        self.effort = reasoning_effort
        self.direct = direct
        self._owns_resources = False
        self._closed = False

    @property
    def available(self):
        return not self._closed and not getattr(self.engine, "needs_reopen", False)

    @classmethod
    def from_gguf(cls, model, *, drafter=None, n_ctx=2048, threads=0, cpu_layers=48,
                  prefill_batch=224, saved_chats=None, saved_chats_disk_gb=10, saved_chats_ram_gb=0.25,
                  saved_chats_days=30, saved_chats_block=256, **options):
        from .muse_chat import MuseTokenizer
        from .muse_native import RowCodec, WayraMuse
        from .muse_saved import SavedChats, model_key

        if saved_chats is not None and options.get('reuse_cache') is False:
            raise ValueError('Saved chats need the cache reuse')

        # With n_draft 0 the backend never drafts. Do not allocate a drafter
        # or inject its KV on a server that can never consume proposals.
        # (Copy spans need no drafter.)
        if options.get('n_draft') == 0:
            drafter = None
        tok = MuseTokenizer(model)
        engine = None
        try:
            engine = WayraMuse(model, drafter, n_ctx=n_ctx, threads=threads,
                               cpu_layers=cpu_layers, prefill_batch=prefill_batch)
            backend = cls(engine, tok, **options)
            if saved_chats is not None:
                engine.saved_chats = SavedChats(
                    saved_chats, model_key(model, drafter), RowCodec(engine.lib, drafter is not None), draft=drafter is not None,
                    disk_bytes=saved_chats_disk_gb * (1 << 30), ram_bytes=saved_chats_ram_gb * (1 << 30),
                    days=saved_chats_days, block=saved_chats_block)
            backend._owns_resources = True
            return backend
        except Exception:
            if engine is not None:
                engine.close()
            tok.close()
            raise

    def _encode(self, messages):
        """The prompt starts with the date. A chat continued on a later day keeps its date, or nothing could be reused.

        It counts as continued if it has an answer already and all of its first prompt matches a saved one: a new chat
        that only begins alike, for example with the same system prompt, gets today's date.
        """
        saved = getattr(self.engine, 'saved_chats', None)
        if saved is None:
            return self.tokenizer.encode_chat(messages, self.effort, self.direct)
        from .muse_saved import shared
        self.engine.chat_note = today = date.today().isoformat()
        answered = next((i for i, x in enumerate(messages) if x['role'] == 'assistant'), 0)
        if answered:
            cached = self.engine._cached or []
            for day in dict.fromkeys([today, self.engine._note] + saved.notes()[:16]):
                if not day:
                    continue
                first = self.tokenizer.encode_chat(messages[:answered], self.effort, self.direct, today=day)
                if max(shared(cached, first), saved.find(first)[1]) >= len(first) - 1:
                    self.engine.chat_note = day
                    break
        return self.tokenizer.encode_chat(messages, self.effort, self.direct, today=self.engine.chat_note)

    def open_chat_session(self, messages, max_tokens=128):
        from .muse_chat import visible_text

        if not self.available:
            raise RuntimeError("Muse backend unavailable; reopen the engine")
        if type(max_tokens) is not int or max_tokens < 1:
            raise _InvalidRequest("`max_tokens` must be a positive integer")
        if not isinstance(messages, list) or not messages:
            raise _InvalidRequest('`messages` must be a non-empty list')
        clean = []
        for msg in messages:
            if not isinstance(msg, dict) or msg.get('role') not in ('system', 'developer', 'user', 'assistant'):
                raise _InvalidRequest('Muse supports only system, developer, user and assistant text')
            if msg.get('tool_calls') or msg.get('content') is None:
                raise _InvalidRequest('Expected message content without tool calls')
            content = _extract_content(msg['content'])
            clean.append({'role': msg['role'], 'content': content})
        ids = self._encode(clean)
        # Unlike MTP, Muse clamps the final draft to the remaining budget.
        budget = min(max_tokens, self.engine.n_ctx - len(ids))
        if budget < 1:
            raise _InvalidRequest('No room for generation in the Muse context window')
        session = ChatStreamSession(prompt_tokens=len(ids), chunks=iter(()))
        stats = {}
        tokens = self.engine.generate_stream(ids, budget, n_draft=self.n_draft,
                                             eos_ids=self.tokenizer.eog_ids, stats=stats,
                                             draft_policy=self.draft_policy, copy_spans=self.copy_spans,
                                             reuse_cache=self.reuse_cache)
        session.chunks = visible_text(self.tokenizer, _log_muse_stats(tokens, stats, len(ids)), session, self.direct)
        return session

    def close(self):
        with self._infer_lock:
            self._closed = True
            if self._owns_resources:
                saved = getattr(self.engine, 'saved_chats', None)
                if saved is not None:
                    saved.close()
                self.engine.close()
                self.tokenizer.close()
                self._owns_resources = False


class _ClientDisconnected(Exception):
    """The SSE transport is gone; no error event can be sent."""


class WayraOpenAIHandler(BaseHTTPRequestHandler):
    """Handles `/v1/models` and `/v1/chat/completions` (streaming & non-streaming)."""

    # Bound backend: Qwen4ChatBackend, MuseChatBackend, or an object exposing
    # `stream_chat(prompt, max_tokens=...)` / `generate_stream(prompt, max_tokens=...)` / callable.
    model_instance: Any = None
    model_name: str = "qwen4-35b-a3b"
    api_key: Optional[str] = None
    cors_origin: Optional[str] = None
    _infer_lock = threading.Lock()
    _admission = threading.BoundedSemaphore(2)
    timeout = 30  # socket inactivity, not a limit on the duration of inference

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

    def _available(self):
        backend = self.model_instance
        return backend is not None and bool(getattr(backend, "available", True))

    def _inference_error(self):
        # Request validation has finished. Never expose backend exceptions
        # (including ValueError) in either JSON responses or SSE events.
        if not self._available():
            _LOG.error("Model unavailable after native failure; restart the server to reopen it")
            return 503, "Model unavailable", "model_unavailable"
        return 500, "Inference failed", "inference_failed"

    def _send_inference_error(self):
        status, message, code = self._inference_error()
        self._send_error_json(status, message, err_type="server_error", code=code)

    def do_GET(self):
        if not self._check_auth():
            return
        if self.path in ("/v1/models", "/models"):
            models = []
            if self._available():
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
            raise _InvalidRequest("`messages` must be a non-empty list")
        prompt_parts = []
        for msg in messages:
            if not isinstance(msg, dict):
                raise _InvalidRequest("each entry in `messages` must be an object")
            role = msg.get("role", "user")
            content = _extract_content(msg.get("content", ""))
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

    def _stopping(self):
        stopping = getattr(self.server, "stopping", None)
        return stopping is not None and stopping.is_set()

    def _check_stopping(self):
        if self._stopping():
            raise RuntimeError("Server shutting down")

    def _consume(self, session, emit):
        # The caller holds the backend lock through cleanup, including on
        # disconnect. No other binding can reset the engine during close.
        try:
            self._check_stopping()
            for piece in session.chunks:
                self._check_stopping()
                if piece:
                    emit(piece)
        finally:
            close = getattr(session.chunks, "close", None)
            if close is not None:
                close()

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
        if not self._available() or self._stopping():
            self._send_error_json(503, "Model unavailable", err_type="server_error", code="model_unavailable")
            return

        try:
            content_length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            self._send_error_json(400, "Invalid Content-Length header")
            return
        if content_length <= 0:
            self._send_error_json(400, "Empty request body")
            return

        if content_length > _MAX_BODY:
            self._send_error_json(413, "Request exceeds the 1 MiB limit", code="request_too_large")
            return
        # Bound the number of request bodies in memory before reading JSON.
        # One request can wait for the active generation, not an unbounded queue.
        if not self._admission.acquire(blocking=False):
            self._send_error_json(503, "Model busy", err_type="server_error", code="model_busy")
            return
        try:
            self._read_chat_request(content_length)
        finally:
            self._admission.release()

    def _read_chat_request(self, content_length):
        post_data = self.rfile.read(content_length)
        try:
            req = json.loads(post_data.decode("utf-8"))
        except (ValueError, RecursionError):
            self._send_error_json(400, "Invalid JSON payload")
            return
        try:
            request = _ChatRequest.parse(req, self.model_name)
        except _InvalidRequest as exc:
            self._send_error_json(400, str(exc))
            return
        if request.model != self.model_name:
            self._send_error_json(404, "Requested model is not loaded", code="model_not_found")
            return
        if isinstance(self.model_instance, MuseChatBackend) and (req.get("tools") or req.get("functions")):
            self._send_error_json(400, "Muse currently supports text chat without tools")
            return
        # A queued handler must be able to drain even if another binding of
        # the backend is still generating. Never interrupt an active GPU call.
        while not self._stopping():
            if self._infer_lock.acquire(timeout=0.25):
                try:
                    if self._available() and not self._stopping():
                        self._respond(request)
                        return
                finally:
                    self._infer_lock.release()
                break
        self._send_error_json(503, "Model unavailable", err_type="server_error", code="model_unavailable")

    def _respond(self, request):
        try:
            session = self._open_session(request.messages, max_tokens=request.max_tokens)
        except _InvalidRequest as exc:
            self._send_error_json(400, str(exc))
            return
        except Exception:
            self._send_inference_error()
            return

        request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if not request.stream:
            if isinstance(session, ChatStreamSession):
                session.on_progress = self._check_stopping
            pieces = []
            try:
                self._consume(session, pieces.append)
            except Exception:
                self._send_inference_error()
                return

            response_text = "".join(pieces)
            self._send_json(200, {
                "id": request_id,
                "object": "chat.completion",
                "created": created,
                "model": request.model,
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

        write_lock = threading.Lock()
        last_ping = time.monotonic()

        def write(data):
            nonlocal last_ping
            with write_lock:
                try:
                    self.wfile.write(data)
                    self.wfile.flush()
                    last_ping = time.monotonic()
                except OSError as exc:
                    raise _ClientDisconnected from exc

        def event(payload):
            write(f"data: {json.dumps(payload)}\n\n".encode())

        def chunk(delta, finish=None):
            event({
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": request.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            })

        # A hidden-only span or cold-disk prefill may not yield any text for
        # tens of seconds. Periodic SSE comments keep reverse proxies (such as
        # Cloudflare Quick Tunnels) alive and detect disconnects early.
        def progress():
            self._check_stopping()
            if time.monotonic() - last_ping >= 5:
                write(b": keep-alive\n\n")

        ping_stop = threading.Event()
        ping_disconnected = threading.Event()

        def prefill_keepalive():
            while not ping_stop.wait(15.0):
                if time.monotonic() - last_ping >= 14.0:
                    try:
                        write(b": keep-alive\n\n")
                    except _ClientDisconnected:
                        ping_disconnected.set()
                        return

        try:
            chunk({"role": "assistant"})
            if isinstance(session, ChatStreamSession):
                session.on_progress = progress
            ping_thread = threading.Thread(target=prefill_keepalive, daemon=True)
            ping_thread.start()
            try:
                self._consume(session, lambda piece: chunk({"content": piece}))
                if ping_disconnected.is_set():
                    raise _ClientDisconnected
            except _ClientDisconnected:
                raise
            except Exception:
                # HTTP 200 is already on the wire. Never emit a successful
                # finish reason or expose exception details after a failure.
                _, message, code = self._inference_error()
                event({"error": {"message": message, "type": "server_error", "code": code}})
            else:
                chunk({}, session.finish_reason)
            finally:
                ping_stop.set()
                ping_thread.join(timeout=1.0)
            write(b"data: [DONE]\n\n")
        except _ClientDisconnected:
            self.close_connection = True


def make_handler(
    model_instance: Any = None,
    model_name: Optional[str] = None,
    *,
    api_key: Optional[str] = None,
    cors_origin: Optional[str] = None,
):
    """Create a handler subclass bound to a specific model instance and security config."""
    class BoundHandler(WayraOpenAIHandler):
        pass

    BoundHandler.model_instance = model_instance
    BoundHandler.model_name = model_name or getattr(model_instance, "model_name", "qwen4-35b-a3b")
    BoundHandler.api_key = api_key
    BoundHandler.cors_origin = cors_origin
    if isinstance(model_instance, (MuseChatBackend, Qwen4ChatBackend)):
        BoundHandler._infer_lock = model_instance._infer_lock
        BoundHandler._admission = model_instance._admission
    else:
        BoundHandler._infer_lock = threading.Lock()
        BoundHandler._admission = threading.BoundedSemaphore(2)
    return BoundHandler


def create_server(
    *,
    port: int = 8080,
    host: str = "127.0.0.1",
    model_instance: Any = None,
    model_name: Optional[str] = None,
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
    model_name: Optional[str] = None,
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
    print(f"WayraLLM OpenAI server listening on http://{actual_host}:{actual_port} (model={httpd.RequestHandlerClass.model_name})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        httpd.server_close()


def _stop(signum, frame):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


def _main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="WayraLLM local OpenAI-compatible text server.")
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--muse-model", help="Muse Glimmer 1.5 target GGUF")
    parser.add_argument("--muse-drafter", help="Matching Muse 1.5 DFlash-2 GGUF (optional)")
    parser.add_argument("--muse-cpu-layers", type=int, help="Muse layers on the CPU, fixed (default: 48); 0 shares out the free GPU memory automatically")
    parser.add_argument("--muse-prefill-batch", type=int, choices=range(128, 225), metavar="128..224",
                        help="Muse prompt batch (default: 224; smaller batches are slower but use less VRAM)")
    parser.add_argument("--muse-direct", action="store_true", help="Prefill the assistant-to-user header")
    parser.add_argument("--muse-effort", choices=('low', 'medium', 'high', 'xhigh'))
    parser.add_argument("--muse-draft-policy", choices=('adaptive', 'fixed'),
                        help="adaptive (default): 3, 7 or 15 drafter tokens per step, up to --n-draft; "
                             "fixed: always --n-draft")
    parser.add_argument("--muse-copy-spans", action=argparse.BooleanOptionalAction, default=None,
                        help="Verify long repeats of the prompt in one streamed pass (default: on)")
    parser.add_argument("--muse-reuse-cache", action=argparse.BooleanOptionalAction, default=None,
                        help="Reuse the KV of the prompt prefix shared with the previous request (default: on)")
    parser.add_argument("--muse-saved-chats", metavar="DIR",
                        help="Save the KV cache of every conversation in this private folder, in the background, and reuse "
                             "it when the conversation returns, also after a restart (default: off)")
    parser.add_argument("--muse-saved-chats-disk-gb", type=float, metavar="GB", help="Size limit of that folder; the least recently used go first (default: 10)")
    parser.add_argument("--muse-saved-chats-ram-gb", type=float, metavar="GB",
                        help="Memory for blocks waiting to be written; above 0.25 the rest keeps recent blocks (default: 0.25)")
    parser.add_argument("--muse-saved-chats-days", type=float, metavar="DAYS",
                        help="Delete what has not been used for so many days (default: 30; 0: never)")
    parser.add_argument("--muse-saved-chats-block", type=int, metavar="TOKENS",
                        help="Tokens per block, a multiple of 64 up to 2048 (default: 256)")
    model.add_argument("--qwen4-trunk", help="Path to Qwen4 trunk GGUF (-00001-of-00002.gguf)")
    parser.add_argument("--qwen4-ple", default=None, help="Optional path to Qwen4 PLE shard (-00002-of-00002.gguf)")
    parser.add_argument("--model-name", help="Model ID exposed on /v1/models")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    parser.add_argument("--n-ctx", type=int, default=2048, help="Context size (default: 2048)")
    parser.add_argument("--threads", type=int, default=0,
                        help="CPU worker threads (default: one per real core for Muse, 6 for Qwen4)")
    parser.add_argument("--hot-mib", type=int, default=0, help="VRAM hot-expert budget in MiB (default: 0)")
    parser.add_argument("--hot-counts", default=None, help="Path to .npy [41, 256] expert count table for --hot-mib")
    parser.add_argument(
        "--hot-adapt-interval",
        type=int,
        default=None,
        help="Decode steps between online GPU hot-expert bank refreshes (0=static; default: 32 when --hot-mib > 0 without --hot-counts, else 0)",
    )
    parser.add_argument("--n-draft", type=int,
                        help="Qwen4 MTP 0..3 (default 1); Muse DFlash-2 0..15 (default 15 adaptive, 3 fixed)")
    parser.add_argument("--api-key", default=None, help="Bearer API key (or set WAYRA_API_KEY)")
    args = parser.parse_args(argv)

    if args.muse_model is not None:
        if args.n_draft is not None and not 0 <= args.n_draft <= 15:
            parser.error("Muse --n-draft must be 0..15")
        if args.qwen4_ple or args.hot_mib or args.hot_counts or args.hot_adapt_interval is not None:
            parser.error("Qwen4 expert options cannot be used with Muse")
        if args.muse_drafter == "":
            parser.error("--muse-drafter requires a non-empty path")
        if args.muse_saved_chats is not None and (not args.muse_saved_chats or args.muse_reuse_cache is False):
            parser.error("--muse-saved-chats needs a folder and --muse-reuse-cache")
        for name, value, least, most in (("disk-gb", args.muse_saved_chats_disk_gb, 1, 1e6), ("ram-gb", args.muse_saved_chats_ram_gb, 0.125, 1e6),
                                         ("days", args.muse_saved_chats_days, 0, 1e5), ("block", args.muse_saved_chats_block, 64, 2048)):
            if value is not None and (args.muse_saved_chats is None or not least <= value <= most or (name == "block" and value % 64)):
                parser.error(f"--muse-saved-chats-{name} needs --muse-saved-chats and a value from {least} to {most:g}"
                             + (", a multiple of 64" if name == "block" else ""))
        policy = args.muse_draft_policy or 'adaptive'
        backend = MuseChatBackend.from_gguf(
            args.muse_model, drafter=None if args.n_draft == 0 else args.muse_drafter,
            n_ctx=args.n_ctx, threads=args.threads,
            cpu_layers=48 if args.muse_cpu_layers is None else args.muse_cpu_layers,
            n_draft=(15 if policy == 'adaptive' else 3) if args.n_draft is None else args.n_draft,
            prefill_batch=args.muse_prefill_batch or 224, reasoning_effort=args.muse_effort or 'low',
            direct=args.muse_direct, draft_policy=policy,
            copy_spans=True if args.muse_copy_spans is None else args.muse_copy_spans,
            reuse_cache=True if args.muse_reuse_cache is None else args.muse_reuse_cache,
            saved_chats=args.muse_saved_chats, saved_chats_disk_gb=args.muse_saved_chats_disk_gb or 10,
            saved_chats_ram_gb=args.muse_saved_chats_ram_gb or 0.25, saved_chats_block=args.muse_saved_chats_block or 256,
            saved_chats_days=30 if args.muse_saved_chats_days is None else args.muse_saved_chats_days,
        )
    else:
        if (args.muse_drafter or args.muse_cpu_layers is not None or args.muse_prefill_batch
                or args.muse_direct or args.muse_effort or args.muse_draft_policy
                or args.muse_copy_spans is not None or args.muse_reuse_cache is not None
                or args.muse_saved_chats is not None
                or args.muse_saved_chats_disk_gb is not None or args.muse_saved_chats_ram_gb is not None
                or args.muse_saved_chats_days is not None or args.muse_saved_chats_block is not None):
            parser.error("Muse options require --muse-model")
        if not 1 <= args.n_ctx <= 2048:
            parser.error("Qwen4 --n-ctx must be 1..2048")
        if args.n_draft is not None and not 0 <= args.n_draft <= 3:
            parser.error("Qwen4 --n-draft must be 0..3")
        if args.hot_mib < 0 or (args.hot_adapt_interval is not None and args.hot_adapt_interval < 0):
            parser.error("Qwen4 --hot-mib and --hot-adapt-interval must be >= 0")
        backend = Qwen4ChatBackend.from_gguf(
            args.qwen4_trunk, ple=args.qwen4_ple, n_ctx=args.n_ctx, threads=args.threads or 6,
            hot_mib=args.hot_mib, hot_counts=args.hot_counts, hot_adapt_interval=args.hot_adapt_interval,
            n_draft=1 if args.n_draft is None else args.n_draft,
        )
    try:
        signal.signal(signal.SIGTERM, _stop)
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
