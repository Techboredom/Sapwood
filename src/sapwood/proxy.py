"""OpenAI-compatible hysteresis sliding-window + BM25 retrieval proxy for vLLM + Sapwood.

Sits in front of ``vllm serve`` so long conversations that exceed vLLM's
``max_model_len`` never fail with HTTP 400, while preserving KV prefix cache
hits in vLLM and Sapwood:

1. **Pass-through below budget**: conversations under ``input_budget`` are
   forwarded byte-for-byte unchanged.
2. **Hysteresis chunk compaction**: when a conversation exceeds
   ``input_budget``, older atomic turns are dropped in a coarse chunk down to
   ``target_fill_ratio * input_budget`` (default 75%), and the cut point is
   remembered per conversation fingerprint. Subsequent turns grow append-only
   from that same cut point with ~100% KV prefix cache hits until the next
   compaction.
3. **Tool-call-safe grouping**: ``assistant(tool_calls)`` messages and their
   immediately following ``role="tool"`` responses are treated as indivisible
   atomic units so chat templates never see orphaned tool messages.
4. **Prefix-preserving BM25 retrieval**: dropped turns are scored against the
   latest user query using Sapwood's Okapi BM25/IDF scorer
   (``sapwood.retrieval.compute_idf`` / ``bm25_score``), and the top matches
   are injected into the final user message so the entire
   ``[system] + kept_history[:-1]`` prefix stays 100% cacheable.

100% Python stdlib — zero third-party runtime dependencies.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import http.client
import json
import logging
import os
import re
import signal
import ssl
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import urlparse

from .retrieval import bm25_score, compute_idf

log = logging.getLogger("sapwood.proxy")

_WORD_RE = re.compile(r"[a-z0-9_]{2,}", re.IGNORECASE)

_HOP_BY_HOP = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
})


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class ProxyConfig:
    """Runtime settings for :class:`SapwoodProxyServer`."""

    host: str = "0.0.0.0"
    port: int = 8000
    upstream_url: str = "http://vllm-inkling2:8000"
    # 0 = auto-discover per model from upstream GET /v1/models
    max_context_tokens: int = 0
    # Fallback context limit if /v1/models does not report max_model_len
    fallback_context_tokens: int = 32768
    reserve_output_tokens: int = 8192
    safety_margin_tokens: int = 256
    target_fill_ratio: float = 0.75
    min_recent_units: int = 4
    rag_top_k: int = 4
    rag_budget_ratio: float = 0.08
    rag_max_chars_per_turn: int = 2400
    upstream_timeout: float = 600.0
    tokenize_timeout: float = 15.0
    max_tracked_conversations: int = 4096
    model_cache_ttl_seconds: float = 60.0

    def __post_init__(self) -> None:
        if not (0 <= int(self.port) <= 65535):
            raise ValueError(f"port out of range: {self.port!r}")
        if not (0.1 <= float(self.target_fill_ratio) <= 0.98):
            raise ValueError(f"target_fill_ratio must be in [0.1, 0.98], got {self.target_fill_ratio!r}")
        if not (0.0 <= float(self.rag_budget_ratio) <= 0.5):
            raise ValueError(f"rag_budget_ratio must be in [0.0, 0.5], got {self.rag_budget_ratio!r}")
        if int(self.min_recent_units) < 1:
            raise ValueError("min_recent_units must be >= 1")
        if float(self.upstream_timeout) <= 0:
            raise ValueError("upstream_timeout must be > 0")


# ---------------------------------------------------------------------------
# Message inspection, grouping & token estimation
# ---------------------------------------------------------------------------


def extract_message_text(msg: dict[str, Any]) -> str:
    """Extract plain searchable text from an OpenAI chat message."""
    parts: list[str] = []
    content = msg.get("content")
    if isinstance(content, str) and content:
        parts.append(content)
    elif isinstance(content, list):
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
    reasoning = msg.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        parts.append(reasoning)
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                name = fn.get("name", "")
                args = fn.get("arguments", "")
                parts.append(f"{name}({args})")
    return "\n".join(parts)


def estimate_message_tokens(msg: dict[str, Any]) -> int:
    """Conservative local token estimate (~3.2 chars/token + chat framing)."""
    text = extract_message_text(msg)
    # Count non-text content parts (e.g. image_url) conservatively
    extra = 0
    content = msg.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") not in ("text", None):
                extra += 256
    return max(4, int(len(text) / 3.2) + 8 + extra)


def estimate_tools_tokens(tools: Any) -> int:
    if not tools:
        return 0
    try:
        raw = json.dumps(tools, separators=(",", ":"))
        return max(16, int(len(raw) / 3.2) + 32)
    except Exception:
        return 0


def split_pinned_and_units(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    """Split *messages* into leading pinned system/developer messages and
    indivisible conversation units (keeping assistant tool_calls paired with
    their following ``role="tool"`` messages).
    """
    pinned: list[dict[str, Any]] = []
    idx = 0
    while idx < len(messages) and messages[idx].get("role") in ("system", "developer"):
        pinned.append(messages[idx])
        idx += 1

    units: list[list[dict[str, Any]]] = []
    while idx < len(messages):
        msg = messages[idx]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            group = [msg]
            idx += 1
            while idx < len(messages) and messages[idx].get("role") == "tool":
                group.append(messages[idx])
                idx += 1
            units.append(group)
        else:
            units.append([msg])
            idx += 1
    return pinned, units


def _word_tokens(text: str) -> list[str]:
    return [m.group(0).lower() for m in _WORD_RE.finditer(text)]


def _unit_text(unit: list[dict[str, Any]], *, max_chars: int = 0) -> str:
    lines: list[str] = []
    for m in unit:
        role = str(m.get("role", "unknown"))
        txt = extract_message_text(m).strip()
        if not txt:
            continue
        lines.append(f"{role}: {txt}")
    joined = "\n".join(lines)
    if max_chars > 0 and len(joined) > max_chars:
        return joined[: max_chars - 3].rstrip() + "..."
    return joined


def _conversation_fingerprint(
    model: str,
    pinned: list[dict[str, Any]],
    units: list[list[dict[str, Any]]],
) -> str:
    h = hashlib.sha256()
    h.update(model.encode("utf-8"))
    h.update(b"\x00")
    for m in pinned:
        h.update(str(m.get("role", "")).encode("utf-8"))
        h.update(b":")
        h.update(extract_message_text(m).encode("utf-8"))
        h.update(b"\x00")
    if units:
        h.update(_unit_text(units[0], max_chars=2048).encode("utf-8"))
    return h.hexdigest()[:32]


# ---------------------------------------------------------------------------
# BM25 retrieval over dropped turns (reusing sapwood.retrieval)
# ---------------------------------------------------------------------------


def retrieve_dropped_units(
    dropped_units: list[list[dict[str, Any]]],
    query_text: str,
    *,
    top_k: int = 4,
    token_budget: int = 2048,
    max_chars_per_turn: int = 2400,
) -> list[tuple[int, str]]:
    """Score *dropped_units* with Okapi BM25/IDF and return up to *top_k*
    relevant snippets within *token_budget*, ordered chronologically.
    """
    if not dropped_units or top_k <= 0 or token_budget <= 32:
        return []
    query_words = _word_tokens(query_text)
    if not query_words:
        return []

    docs: list[dict[str, Any]] = []
    snippets: list[str] = []
    for idx, unit in enumerate(dropped_units):
        snippet = _unit_text(unit, max_chars=max_chars_per_turn)
        snippets.append(snippet)
        docs.append({"idx": idx, "tokens": _word_tokens(snippet)})

    lengths = [len(d["tokens"]) for d in docs]
    avg_dl = (sum(lengths) / len(lengths)) if lengths else 0.0
    if avg_dl <= 0:
        return []

    idf = compute_idf(docs)
    scored: list[tuple[float, int]] = []
    for d in docs:
        toks = d["tokens"]
        if not toks:
            continue
        score = bm25_score(toks, query_words, idf, avg_dl)
        if score > 0.0:
            scored.append((score, d["idx"]))

    if not scored:
        return []

    scored.sort(key=lambda pair: (-pair[0], -pair[1]))
    chosen_indices: list[int] = []
    used_tokens = 24  # wrapper framing
    for _, idx in scored:
        if len(chosen_indices) >= top_k:
            break
        snip = snippets[idx]
        if not snip:
            continue
        est = max(8, int(len(snip) / 3.2) + 6)
        if used_tokens + est > token_budget:
            if not chosen_indices:
                # Trim the top hit to fit budget if nothing selected yet
                avail_chars = max(80, int((token_budget - used_tokens - 16) * 3.0))
                snippets[idx] = snip[:avail_chars].rstrip() + "..."
                chosen_indices.append(idx)
            continue
        used_tokens += est
        chosen_indices.append(idx)

    chosen_indices.sort()
    return [(idx, snippets[idx]) for idx in chosen_indices]


def _inject_rag_into_last_user(
    messages: list[dict[str, Any]],
    retrieved: list[tuple[int, str]],
    dropped_count: int,
) -> list[dict[str, Any]]:
    """Inject BM25-retrieved dropped turns into the final ``user`` message.

    Placing retrieved context inside the final user message preserves 100% of
    the preceding ``[system] + kept_history[:-1]`` KV prefix cache and stays
    compatible with strict chat templates that forbid mid-conversation system
    messages or consecutive user messages.
    """
    if not retrieved or not messages:
        return messages
    if messages[-1].get("role") != "user":
        return messages

    lines = [
        f"[Earlier conversation context retrieved by Sapwood ({len(retrieved)} of {dropped_count} omitted turns)]"
    ]
    for orig_idx, snippet in retrieved:
        lines.append(f"--- Turn #{orig_idx + 1} ---\n{snippet}")
    lines.append("[End earlier conversation context]\n")
    prefix_block = "\n".join(lines)

    out = list(messages)
    last = copy.deepcopy(out[-1])
    content = last.get("content")
    if isinstance(content, str):
        last["content"] = f"{prefix_block}\n{content}"
    elif isinstance(content, list):
        last["content"] = [{"type": "text", "text": prefix_block}] + list(content)
    else:
        last["content"] = prefix_block
    out[-1] = last
    return out


# ---------------------------------------------------------------------------
# Hysteresis Window Manager
# ---------------------------------------------------------------------------


@dataclass
class WindowResult:
    messages: list[dict[str, Any]]
    window_applied: bool
    dropped_units: int
    retrieved_units: int
    input_tokens: int
    context_limit: int
    input_budget: int
    cut_index: int


class ConversationWindowManager:
    """Thread-safe hysteresis sliding-window + BM25 retrieval planner."""

    def __init__(self, config: ProxyConfig):
        self.config = config
        self._lock = threading.Lock()
        # conversation_fingerprint -> cut_index (number of leading units dropped)
        self._cuts: OrderedDict[str, int] = OrderedDict()

    def _get_cut(self, key: str) -> int:
        with self._lock:
            val = self._cuts.get(key, 0)
            if key in self._cuts:
                self._cuts.move_to_end(key)
            return val

    def _set_cut(self, key: str, cut: int) -> None:
        with self._lock:
            if cut <= 0:
                self._cuts.pop(key, None)
                return
            self._cuts[key] = cut
            self._cuts.move_to_end(key)
            while len(self._cuts) > self.config.max_tracked_conversations:
                self._cuts.popitem(last=False)

    def apply(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        context_limit: int,
        tools: Any = None,
        requested_max_tokens: int | None = None,
        tokenize_fn: Callable[[list[dict[str, Any]]], int | None] | None = None,
    ) -> WindowResult:
        """Fit *messages* within *context_limit* using hysteresis + BM25 RAG."""
        if not messages or context_limit <= 0:
            return WindowResult(
                messages=messages,
                window_applied=False,
                dropped_units=0,
                retrieved_units=0,
                input_tokens=0,
                context_limit=context_limit,
                input_budget=context_limit,
                cut_index=0,
            )

        reserve = max(
            int(self.config.reserve_output_tokens),
            int(requested_max_tokens or 0),
        )
        # Never let output reserve starve input below 25% of context_limit
        max_reserve = max(64, int(context_limit * 0.75))
        reserve = min(reserve, max_reserve)
        input_budget = max(128, context_limit - reserve - int(self.config.safety_margin_tokens))

        pinned, units = split_pinned_and_units(messages)
        if not units:
            return WindowResult(
                messages=messages,
                window_applied=False,
                dropped_units=0,
                retrieved_units=0,
                input_tokens=sum(estimate_message_tokens(m) for m in pinned),
                context_limit=context_limit,
                input_budget=input_budget,
                cut_index=0,
            )

        conv_key = _conversation_fingerprint(model, pinned, units)
        saved_cut = self._get_cut(conv_key)
        # If client shortened/rewound history past saved_cut, reset
        if saved_cut >= len(units):
            saved_cut = 0
            self._set_cut(conv_key, 0)

        tools_est = estimate_tools_tokens(tools)
        pinned_est = sum(estimate_message_tokens(m) for m in pinned)
        unit_ests = [sum(estimate_message_tokens(m) for m in u) for u in units]
        full_est = tools_est + pinned_est + sum(unit_ests)

        # Fast path: no prior compaction and well under budget -> skip /tokenize
        if saved_cut == 0 and full_est < int(input_budget * 0.65):
            return WindowResult(
                messages=messages,
                window_applied=False,
                dropped_units=0,
                retrieved_units=0,
                input_tokens=full_est,
                context_limit=context_limit,
                input_budget=input_budget,
                cut_index=0,
            )

        def flatten(start_cut: int) -> list[dict[str, Any]]:
            out = list(pinned)
            for u in units[start_cut:]:
                out.extend(u)
            return out

        def measure(msgs: list[dict[str, Any]], est: int) -> tuple[int, float]:
            if tokenize_fn is not None:
                exact = tokenize_fn(msgs)
                if exact is not None and exact > 0:
                    scale = exact / max(1, est)
                    return exact, scale
            return est, 1.0

        # Check current window starting at saved_cut
        current_msgs = flatten(saved_cut)
        current_est = tools_est + pinned_est + sum(unit_ests[saved_cut:])
        current_tokens, scale = measure(current_msgs, current_est)

        cut = saved_cut
        rag_budget = (
            int(input_budget * self.config.rag_budget_ratio)
            if self.config.rag_top_k > 0
            else 0
        )
        # Keep headroom for BM25 retrieved context when already compacted
        effective_high_water = input_budget - (rag_budget if cut > 0 else 0)

        if current_tokens > effective_high_water:
            # Compact in a coarse chunk down to target_fill_ratio
            target_tokens = max(
                128,
                int(input_budget * self.config.target_fill_ratio) - rag_budget,
            )
            max_cut = max(0, len(units) - self.config.min_recent_units)
            # Ensure we drop at least 1 unit when possible
            kept_est = sum(unit_ests[cut:])
            base_tokens = (tools_est + pinned_est) * scale
            new_cut = cut
            while new_cut < max_cut and (base_tokens + kept_est * scale) > target_tokens:
                kept_est -= unit_ests[new_cut]
                new_cut += 1

            # If still above hard input_budget even at min_recent_units, allow
            # shrinking down to keeping just the final unit.
            while new_cut < len(units) - 1 and (base_tokens + kept_est * scale) > effective_high_water:
                kept_est -= unit_ests[new_cut]
                new_cut += 1

            cut = new_cut
            self._set_cut(conv_key, cut)
            current_msgs = flatten(cut)
            current_est = tools_est + pinned_est + sum(unit_ests[cut:])
            current_tokens, scale = measure(current_msgs, current_est)

            # Final exact guard: if /tokenize says we're still over input_budget,
            # trim additional units one at a time until we fit.
            while cut < len(units) - 1 and current_tokens > input_budget:
                cut += 1
                self._set_cut(conv_key, cut)
                current_msgs = flatten(cut)
                current_est = tools_est + pinned_est + sum(unit_ests[cut:])
                current_tokens, scale = measure(current_msgs, current_est)

        if cut == 0:
            return WindowResult(
                messages=messages,
                window_applied=False,
                dropped_units=0,
                retrieved_units=0,
                input_tokens=current_tokens,
                context_limit=context_limit,
                input_budget=input_budget,
                cut_index=0,
            )

        # BM25 retrieval over dropped units[0:cut], injected into the final user
        # message so [pinned] + units[cut:-1] stays 100% KV-prefix-cacheable.
        retrieved: list[tuple[int, str]] = []
        final_msgs = current_msgs
        if self.config.rag_top_k > 0 and final_msgs and final_msgs[-1].get("role") == "user":
            avail_for_rag = min(rag_budget, max(0, input_budget - current_tokens))
            if avail_for_rag > 48:
                query_text = extract_message_text(final_msgs[-1])
                retrieved = retrieve_dropped_units(
                    units[:cut],
                    query_text,
                    top_k=self.config.rag_top_k,
                    token_budget=avail_for_rag,
                    max_chars_per_turn=self.config.rag_max_chars_per_turn,
                )
                if retrieved:
                    candidate_msgs = _inject_rag_into_last_user(final_msgs, retrieved, cut)
                    rag_est = sum(estimate_message_tokens(m) for m in candidate_msgs) + tools_est
                    cand_tokens, _ = measure(candidate_msgs, rag_est)
                    if cand_tokens <= input_budget:
                        final_msgs = candidate_msgs
                        current_tokens = cand_tokens
                    else:
                        retrieved = []

        return WindowResult(
            messages=final_msgs,
            window_applied=True,
            dropped_units=cut,
            retrieved_units=len(retrieved),
            input_tokens=current_tokens,
            context_limit=context_limit,
            input_budget=input_budget,
            cut_index=cut,
        )


# ---------------------------------------------------------------------------
# Upstream vLLM HTTP client helpers
# ---------------------------------------------------------------------------


class UpstreamClient:
    """Thin stdlib HTTP(S) helper for vLLM ``/v1/models``, ``/tokenize``, and
    streaming pass-through requests."""

    def __init__(self, config: ProxyConfig):
        self.config = config
        parsed = urlparse(config.upstream_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid upstream_url: {config.upstream_url!r}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self._model_lock = threading.Lock()
        self._model_limits: dict[str, int] = {}
        self._model_fetched_at: float = 0.0

    def open_connection(self, timeout: float | None = None) -> http.client.HTTPConnection:
        t = timeout if timeout is not None else self.config.upstream_timeout
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host,
                self.port,
                timeout=t,
                context=ssl.create_default_context(),
            )
        return http.client.HTTPConnection(self.host, self.port, timeout=t)

    def _full_path(self, path: str) -> str:
        if not path.startswith("/"):
            path = "/" + path
        return f"{self.base_path}{path}" if self.base_path else path

    def get_context_limit(self, model: str) -> int:
        if self.config.max_context_tokens > 0:
            return int(self.config.max_context_tokens)
        now = time.monotonic()
        with self._model_lock:
            if (now - self._model_fetched_at) < self.config.model_cache_ttl_seconds:
                if model in self._model_limits:
                    return self._model_limits[model]
                if self._model_limits:
                    return next(iter(self._model_limits.values()))

        # Refresh from upstream GET /v1/models
        conn = None
        try:
            conn = self.open_connection(timeout=self.config.tokenize_timeout)
            conn.request("GET", self._full_path("/v1/models"))
            resp = conn.getresponse()
            body = resp.read()
            if resp.status == 200:
                data = json.loads(body.decode("utf-8"))
                limits: dict[str, int] = {}
                for item in data.get("data", []) or []:
                    mid = item.get("id")
                    mlen = item.get("max_model_len")
                    if mid and isinstance(mlen, int) and mlen > 0:
                        limits[str(mid)] = mlen
                if limits:
                    with self._model_lock:
                        self._model_limits = limits
                        self._model_fetched_at = time.monotonic()
                    if model in limits:
                        return limits[model]
                    return next(iter(limits.values()))
        except Exception as e:
            log.debug("failed to query upstream /v1/models: %s", e)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        return int(self.config.fallback_context_tokens)

    def tokenize_messages(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: Any = None,
    ) -> int | None:
        """Query vLLM's ``POST /tokenize`` endpoint for an exact token count."""
        payload: dict[str, Any] = {"model": model, "messages": messages}
        if tools:
            payload["tools"] = tools
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        conn = None
        try:
            conn = self.open_connection(timeout=self.config.tokenize_timeout)
            conn.request(
                "POST",
                self._full_path("/tokenize"),
                body=raw,
                headers={
                    "Content-Type": "application/json",
                    "Content-Length": str(len(raw)),
                },
            )
            resp = conn.getresponse()
            body = resp.read()
            if resp.status != 200:
                return None
            data = json.loads(body.decode("utf-8"))
            count = data.get("count")
            if isinstance(count, int) and count > 0:
                return count
            tokens = data.get("tokens")
            if isinstance(tokens, list):
                return len(tokens)
            return None
        except Exception as e:
            log.debug("upstream /tokenize unavailable, using local estimate: %s", e)
            return None
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Threading HTTP Proxy Server
# ---------------------------------------------------------------------------


class SapwoodProxyServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, config: ProxyConfig):
        self.config = config
        self.upstream = UpstreamClient(config)
        self.window_manager = ConversationWindowManager(config)
        super().__init__((config.host, config.port), _ProxyRequestHandler)

    def server_bind(self) -> None:
        # Skip HTTPServer's socket.getfqdn(host) reverse-DNS lookup which can
        # stall startup on macOS and inside Kubernetes pods.
        import socketserver

        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)

    @property
    def port(self) -> int:
        return int(self.server_address[1])


class _ProxyRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: SapwoodProxyServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        log.debug("%s - %s", self.address_string(), format % args)

    def _send_json(self, status: int, obj: dict[str, Any]) -> None:
        body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_request_body(self) -> bytes:
        cl = self.headers.get("Content-Length")
        if cl is not None:
            try:
                length = int(cl)
            except ValueError:
                return b""
            return self.rfile.read(max(0, length))
        if (self.headers.get("Transfer-Encoding") or "").lower() == "chunked":
            chunks: list[bytes] = []
            while True:
                line = self.rfile.readline()
                if not line:
                    break
                size_str = line.split(b";", 1)[0].strip()
                if not size_str:
                    break
                size = int(size_str, 16)
                if size == 0:
                    self.rfile.readline()
                    break
                chunks.append(self.rfile.read(size))
                self.rfile.readline()
            return b"".join(chunks)
        return b""

    def _handle_proxy(self, method: str) -> None:
        # Local proxy liveness probe
        if method == "GET" and self.path == "/healthz":
            self._send_json(200, {"status": "ok", "upstream": self.server.config.upstream_url})
            return

        body = self._read_request_body() if method in ("POST", "PUT", "PATCH") else b""
        extra_resp_headers: dict[str, str] = {}

        # Intercept /v1/chat/completions to apply hysteresis sliding window + BM25 RAG
        path_only = self.path.split("?", 1)[0]
        if method == "POST" and path_only == "/v1/chat/completions" and body:
            body, extra_resp_headers = self._maybe_window_chat_request(body)

        # Forward to upstream vLLM
        fwd_headers: dict[str, str] = {}
        for k, v in self.headers.items():
            kl = k.lower()
            if kl in _HOP_BY_HOP or kl in ("host", "content-length"):
                continue
            fwd_headers[k] = v
        if body or method in ("POST", "PUT", "PATCH"):
            fwd_headers["Content-Length"] = str(len(body))

        conn = None
        try:
            conn = self.server.upstream.open_connection()
            conn.request(
                method,
                self.server.upstream._full_path(self.path),
                body=body if body else None,
                headers=fwd_headers,
            )
            resp = conn.getresponse()

            content_type = resp.getheader("Content-Type") or ""
            content_length = resp.getheader("Content-Length")
            no_body = method == "HEAD" or resp.status in (204, 304)
            is_streaming = (not no_body) and (
                "text/event-stream" in content_type.lower()
                or content_length is None
            )

            self.send_response(resp.status, resp.reason)
            for k, v in resp.getheaders():
                kl = k.lower()
                if kl in _HOP_BY_HOP:
                    continue
                if is_streaming and kl == "content-length":
                    continue
                self.send_header(k, v)
            for k, v in extra_resp_headers.items():
                self.send_header(k, v)

            if is_streaming:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while True:
                    chunk = resp.read1(8192) if hasattr(resp, "read1") else resp.read(4096)
                    if not chunk:
                        break
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            elif no_body:
                resp.read()
                self.end_headers()
            else:
                data = resp.read()
                self.end_headers()
                if data:
                    self.wfile.write(data)
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            # Client disconnected mid-stream
            pass
        except Exception as e:
            log.warning("upstream request %s %s failed: %s", method, self.path, e)
            try:
                self._send_json(502, {"error": {"message": f"upstream vLLM error: {e}", "type": "bad_gateway"}})
            except Exception:
                pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def _maybe_window_chat_request(self, body: bytes) -> tuple[bytes, dict[str, str]]:
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception:
            return body, {}
        if not isinstance(payload, dict):
            return body, {}
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            return body, {}

        model = str(payload.get("model") or "")
        tools = payload.get("tools")
        req_max_tokens = payload.get("max_completion_tokens")
        if req_max_tokens is None:
            req_max_tokens = payload.get("max_tokens")
        try:
            req_max_tokens_int = int(req_max_tokens) if req_max_tokens is not None else None
        except (TypeError, ValueError):
            req_max_tokens_int = None

        context_limit = self.server.upstream.get_context_limit(model)

        def _tok(msgs: list[dict[str, Any]]) -> int | None:
            return self.server.upstream.tokenize_messages(model, msgs, tools=tools)

        result = self.server.window_manager.apply(
            model=model,
            messages=messages,
            context_limit=context_limit,
            tools=tools,
            requested_max_tokens=req_max_tokens_int,
            tokenize_fn=_tok,
        )

        headers = {
            "X-Sapwood-Window-Applied": "true" if result.window_applied else "false",
            "X-Sapwood-Messages-Dropped": str(result.dropped_units),
            "X-Sapwood-Retrieved-Turns": str(result.retrieved_units),
            "X-Sapwood-Input-Tokens": str(result.input_tokens),
            "X-Sapwood-Context-Limit": str(result.context_limit),
        }

        if not result.window_applied:
            return body, headers

        payload["messages"] = result.messages
        # Clamp max_tokens / max_completion_tokens if needed so prompt + max_tokens <= context_limit
        avail_out = max(16, result.context_limit - result.input_tokens - 16)
        if req_max_tokens_int is not None and req_max_tokens_int > avail_out:
            if "max_completion_tokens" in payload and payload["max_completion_tokens"] is not None:
                payload["max_completion_tokens"] = avail_out
            if "max_tokens" in payload and payload["max_tokens"] is not None:
                payload["max_tokens"] = avail_out

        log.info(
            "windowed chat request model=%s cut=%d retrieved=%d tokens=%d/%d",
            model, result.dropped_units, result.retrieved_units,
            result.input_tokens, result.context_limit,
        )
        return json.dumps(payload, separators=(",", ":")).encode("utf-8"), headers

    def do_GET(self) -> None:
        self._handle_proxy("GET")

    def do_POST(self) -> None:
        self._handle_proxy("POST")

    def do_PUT(self) -> None:
        self._handle_proxy("PUT")

    def do_DELETE(self) -> None:
        self._handle_proxy("DELETE")

    def do_OPTIONS(self) -> None:
        self._handle_proxy("OPTIONS")

    def do_HEAD(self) -> None:
        self._handle_proxy("HEAD")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name, "").strip()
    return int(val) if val else default


def _env_float(name: str, default: float) -> float:
    val = os.environ.get(name, "").strip()
    return float(val) if val else default


def _run_healthcheck(port: int) -> int:
    conn = None
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3.0)
        conn.request("GET", "/healthz")
        resp = conn.getresponse()
        resp.read()
        return 0 if resp.status == 200 else 1
    except Exception:
        return 1
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="sapwood-proxy",
        description="Hysteresis sliding-window + BM25 retrieval OpenAI proxy for vLLM + Sapwood",
    )
    p.add_argument("--host", default=os.environ.get("SAPWOOD_PROXY_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=_env_int("SAPWOOD_PROXY_PORT", 8000))
    p.add_argument(
        "--upstream",
        default=os.environ.get("SAPWOOD_PROXY_UPSTREAM", "http://vllm-inkling2:8000"),
        help="Upstream vLLM OpenAI base URL",
    )
    p.add_argument(
        "--max-context-tokens",
        type=int,
        default=_env_int("SAPWOOD_PROXY_MAX_CONTEXT_TOKENS", 0),
        help="Override upstream model max_model_len (0 = auto-discover from /v1/models)",
    )
    p.add_argument(
        "--reserve-output-tokens",
        type=int,
        default=_env_int("SAPWOOD_PROXY_RESERVE_OUTPUT_TOKENS", 8192),
        help="Minimum output token headroom reserved below max_model_len",
    )
    p.add_argument(
        "--target-fill-ratio",
        type=float,
        default=_env_float("SAPWOOD_PROXY_TARGET_FILL_RATIO", 0.75),
        help="Low-water fill ratio after compaction (default 0.75 for prefix cache hysteresis)",
    )
    p.add_argument(
        "--min-recent-units",
        type=int,
        default=_env_int("SAPWOOD_PROXY_MIN_RECENT_UNITS", 4),
        help="Minimum recent conversation units kept during compaction",
    )
    p.add_argument(
        "--rag-top-k",
        type=int,
        default=_env_int("SAPWOOD_PROXY_RAG_TOP_K", 4),
        help="Max dropped turns retrieved via BM25 (0 disables retrieval)",
    )
    p.add_argument(
        "--rag-budget-ratio",
        type=float,
        default=_env_float("SAPWOOD_PROXY_RAG_BUDGET_RATIO", 0.08),
        help="Fraction of input budget reserved for BM25 retrieved context",
    )
    p.add_argument(
        "--upstream-timeout",
        type=float,
        default=_env_float("SAPWOOD_PROXY_UPSTREAM_TIMEOUT", 600.0),
    )
    p.add_argument(
        "--log-level",
        default=os.environ.get("SAPWOOD_PROXY_LOG_LEVEL", "INFO"),
    )
    p.add_argument(
        "--healthcheck",
        action="store_true",
        help="Probe local /healthz endpoint and exit 0/1",
    )
    args = p.parse_args(argv)

    if args.healthcheck:
        raise SystemExit(_run_healthcheck(args.port))

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    cfg = ProxyConfig(
        host=args.host,
        port=args.port,
        upstream_url=args.upstream,
        max_context_tokens=args.max_context_tokens,
        reserve_output_tokens=args.reserve_output_tokens,
        target_fill_ratio=args.target_fill_ratio,
        min_recent_units=args.min_recent_units,
        rag_top_k=args.rag_top_k,
        rag_budget_ratio=args.rag_budget_ratio,
        upstream_timeout=args.upstream_timeout,
    )
    server = SapwoodProxyServer(cfg)

    def _handle_signal(signum: int, _frame: Any) -> None:
        log.info("received signal %s, shutting down sapwood-proxy", signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    log.info(
        "sapwood-proxy listening on %s:%d -> upstream %s (target_fill=%.2f, rag_top_k=%d)",
        cfg.host, cfg.port, cfg.upstream_url, cfg.target_fill_ratio, cfg.rag_top_k,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
