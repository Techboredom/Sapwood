"""Tests for sapwood.proxy (hysteresis sliding window + BM25 retrieval + HTTP proxy)."""

from __future__ import annotations

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from sapwood.proxy import (
    ConversationWindowManager,
    ProxyConfig,
    SapwoodProxyServer,
    extract_message_text,
    middle_truncate_message,
    middle_truncate_text,
    retrieve_dropped_units,
    split_pinned_and_units,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_turn(idx: int, body: str = "") -> list[dict[str, Any]]:
    filler = body or (f"turn_{idx}_payload " + ("alpha beta gamma delta " * 25))
    return [
        {"role": "user", "content": f"User question {idx}: {filler}"},
        {"role": "assistant", "content": f"Assistant answer {idx}: {filler}"},
    ]


# ---------------------------------------------------------------------------
# Message grouping & text extraction
# ---------------------------------------------------------------------------


def test_split_pinned_and_atomic_tool_units():
    messages = [
        {"role": "system", "content": "You are Inkling."},
        {"role": "developer", "content": "Be concise."},
        {"role": "user", "content": "Check disk space."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "df", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "/dev/nvme0 42%"},
        {"role": "tool", "tool_call_id": "call_2", "content": "/dev/nvme1 11%"},
        {"role": "assistant", "content": "Disk usage looks healthy."},
    ]
    pinned, units = split_pinned_and_units(messages)
    assert len(pinned) == 2
    assert [m["role"] for m in pinned] == ["system", "developer"]
    assert len(units) == 3
    assert [m["role"] for m in units[0]] == ["user"]
    assert [m["role"] for m in units[1]] == ["assistant", "tool", "tool"]
    assert [m["role"] for m in units[2]] == ["assistant"]


def test_extract_message_text_multimodal_and_tools():
    msg = {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Inspecting image"},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
        ],
        "reasoning_content": "checking metadata",
        "tool_calls": [
            {"function": {"name": "lookup", "arguments": '{"id": 7}'}}
        ],
    }
    text = extract_message_text(msg)
    assert "Inspecting image" in text
    assert "checking metadata" in text
    assert 'lookup({"id": 7})' in text


# ---------------------------------------------------------------------------
# Hysteresis sliding-window & BM25 retrieval
# ---------------------------------------------------------------------------


def test_window_passthrough_below_budget_skips_tokenize():
    cfg = ProxyConfig(reserve_output_tokens=256, safety_margin_tokens=64)
    mgr = ConversationWindowManager(cfg)
    tok_calls = 0

    def _tok(msgs: list[dict[str, Any]]) -> int:
        nonlocal tok_calls
        tok_calls += 1
        return 100

    messages = [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "Hello"},
    ]
    res = mgr.apply(
        model="inkling-2-mini",
        messages=messages,
        context_limit=4096,
        tokenize_fn=_tok,
    )
    assert res.window_applied is False
    assert res.dropped_units == 0
    assert res.retrieved_units == 0
    assert res.messages == messages
    assert tok_calls == 0  # fast path skips /tokenize well below budget


def test_window_hysteresis_preserves_prefix_across_turns():
    cfg = ProxyConfig(
        reserve_output_tokens=200,
        safety_margin_tokens=50,
        target_fill_ratio=0.65,
        min_recent_units=4,
        rag_top_k=0,  # isolate pure hysteresis prefix stability first
    )
    mgr = ConversationWindowManager(cfg)
    context_limit = 1600  # input_budget = 1350

    # Build conversation that exceeds input_budget
    history: list[dict[str, Any]] = [{"role": "system", "content": "System instructions."}]
    for i in range(1, 7):
        history.extend(_make_turn(i))
    history.append({"role": "user", "content": "Short follow-up A"})

    res1 = mgr.apply(model="m", messages=history, context_limit=context_limit)
    assert res1.window_applied is True
    assert res1.cut_index > 0
    assert res1.input_tokens <= res1.input_budget
    first_cut = res1.cut_index
    kept_prefix_1 = res1.messages[:-1]

    # Turn N+1: append assistant reply + new short user prompt.
    # Because compaction dropped down to 65% fill, cut_index MUST NOT move!
    history.append({"role": "assistant", "content": "Short reply A"})
    history.append({"role": "user", "content": "Short follow-up B"})

    res2 = mgr.apply(model="m", messages=history, context_limit=context_limit)
    assert res2.window_applied is True
    assert res2.cut_index == first_cut
    # Every message up through Turn N's user prompt is byte-identical -> 100% KV prefix hit
    assert res2.messages[: len(kept_prefix_1)] == kept_prefix_1


def test_window_rewind_resets_saved_cut():
    cfg = ProxyConfig(
        reserve_output_tokens=128,
        safety_margin_tokens=32,
        target_fill_ratio=0.60,
        min_recent_units=2,
        rag_top_k=0,
    )
    mgr = ConversationWindowManager(cfg)

    history: list[dict[str, Any]] = [{"role": "system", "content": "Sys"}]
    for i in range(1, 8):
        history.extend(_make_turn(i))
    res1 = mgr.apply(model="m", messages=history, context_limit=1200)
    assert res1.cut_index >= 4

    # Client rewinds conversation back to just Turn 1
    rewound = history[:3]
    res2 = mgr.apply(model="m", messages=rewound, context_limit=1200)
    assert res2.window_applied is False
    assert res2.cut_index == 0
    assert res2.messages == rewound


def test_window_never_splits_tool_call_units():
    cfg = ProxyConfig(
        reserve_output_tokens=128,
        safety_margin_tokens=32,
        target_fill_ratio=0.60,
        min_recent_units=2,
        rag_top_k=0,
    )
    mgr = ConversationWindowManager(cfg)

    messages: list[dict[str, Any]] = [{"role": "system", "content": "Sys"}]
    for i in range(1, 6):
        messages.append({"role": "user", "content": f"Run check {i} " + ("padding " * 40)})
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{i}",
                        "type": "function",
                        "function": {"name": "check", "arguments": json.dumps({"n": i})},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": f"call_{i}",
                "content": f"result {i} " + ("output " * 40),
            }
        )
    messages.append({"role": "user", "content": "Summarize all checks."})

    res = mgr.apply(model="m", messages=messages, context_limit=1200)
    assert res.window_applied is True
    # First non-system message must NEVER be an orphaned role="tool"
    non_sys = [m for m in res.messages if m["role"] != "system"]
    assert non_sys
    assert non_sys[0]["role"] != "tool"
    # Every tool message must be preceded by either assistant(tool_calls) or another tool message
    for idx, m in enumerate(res.messages):
        if m["role"] == "tool":
            prev = res.messages[idx - 1]
            assert prev["role"] == "tool" or (
                prev["role"] == "assistant" and prev.get("tool_calls")
            )


def test_bm25_retrieval_injects_relevant_dropped_turn_into_final_user():
    cfg = ProxyConfig(
        reserve_output_tokens=200,
        safety_margin_tokens=50,
        target_fill_ratio=0.65,
        min_recent_units=2,
        rag_top_k=2,
        rag_budget_ratio=0.20,
    )
    mgr = ConversationWindowManager(cfg)

    messages: list[dict[str, Any]] = [{"role": "system", "content": "You are a helpful ops assistant."}]
    # Turn 1 has a distinctive fact that will be dropped from the active window
    messages.extend(
        _make_turn(
            1,
            "The Ceph RBD pool rbd-nvme-retain uses ErasureCodeProfile zstd_k4m2 on cluster quasar-prod. "
            + ("background context " * 25),
        )
    )
    for i in range(2, 8):
        messages.extend(_make_turn(i))
    messages.append(
        {
            "role": "user",
            "content": "Which ErasureCodeProfile did we configure on rbd-nvme-retain for quasar-prod?",
        }
    )

    res = mgr.apply(model="m", messages=messages, context_limit=1800)
    assert res.window_applied is True
    assert res.dropped_units >= 2
    assert res.retrieved_units >= 1

    # Retrieved context is injected ONLY into the final user message; earlier kept messages untouched
    assert res.messages[0] == messages[0]
    for m in res.messages[1:-1]:
        assert "[Earlier conversation context retrieved by Sapwood" not in str(m.get("content", ""))
    final_content = res.messages[-1]["content"]
    assert "[Earlier conversation context retrieved by Sapwood" in final_content
    assert "zstd_k4m2" in final_content
    assert "Which ErasureCodeProfile did we configure" in final_content


def test_bm25_retrieval_skipped_when_final_message_is_tool():
    cfg = ProxyConfig(
        reserve_output_tokens=200,
        safety_margin_tokens=50,
        target_fill_ratio=0.65,
        min_recent_units=2,
        rag_top_k=2,
        rag_budget_ratio=0.20,
    )
    mgr = ConversationWindowManager(cfg)

    messages: list[dict[str, Any]] = [{"role": "system", "content": "Sys"}]
    messages.extend(_make_turn(1, "secret_keyword_omega " * 20))
    for i in range(2, 8):
        messages.extend(_make_turn(i))
    messages.append(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get", "arguments": "{}"}}],
        }
    )
    messages.append({"role": "tool", "tool_call_id": "c1", "content": "secret_keyword_omega"})

    res = mgr.apply(model="m", messages=messages, context_limit=1600)
    assert res.window_applied is True
    assert res.retrieved_units == 0
    assert res.messages[-1]["role"] == "tool"
    assert res.messages[-1]["content"] == "secret_keyword_omega"


def test_bm25_retrieval_multimodal_final_user():
    cfg = ProxyConfig(
        reserve_output_tokens=200,
        safety_margin_tokens=50,
        target_fill_ratio=0.60,
        min_recent_units=2,
        rag_top_k=2,
        rag_budget_ratio=0.20,
    )
    mgr = ConversationWindowManager(cfg)
    messages: list[dict[str, Any]] = [{"role": "system", "content": "Sys"}]
    messages.extend(_make_turn(1, "nebula_codec_42 hardware spec " + ("filler " * 30)))
    for i in range(2, 8):
        messages.extend(_make_turn(i))
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Does this diagram match nebula_codec_42?"},
                {"type": "image_url", "image_url": {"url": "https://example.com/spec.png"}},
            ],
        }
    )

    res = mgr.apply(model="m", messages=messages, context_limit=1800)
    assert res.window_applied is True
    assert res.retrieved_units >= 1
    assert isinstance(res.messages[-1]["content"], list)
    assert res.messages[-1]["content"][0]["type"] == "text"
    assert "nebula_codec_42" in res.messages[-1]["content"][0]["text"]
    assert res.messages[-1]["content"][-1]["type"] == "image_url"


def test_exact_tokenize_guard_trims_when_estimator_underestimates():
    cfg = ProxyConfig(
        reserve_output_tokens=100,
        safety_margin_tokens=50,
        target_fill_ratio=0.75,
        min_recent_units=2,
        rag_top_k=0,
    )
    mgr = ConversationWindowManager(cfg)

    # Mock tokenizer that counts 3x more tokens than chars/3.2
    def heavy_tokenizer(msgs: list[dict[str, Any]]) -> int:
        return sum(len(str(m.get("content") or "")) for m in msgs)

    messages: list[dict[str, Any]] = [{"role": "system", "content": "S" * 30}]
    for i in range(1, 10):
        messages.append({"role": "user", "content": f"U{i} " + ("x" * 120)})
        messages.append({"role": "assistant", "content": f"A{i} " + ("y" * 120)})

    # context_limit=1000, reserve=100, margin=50 -> input_budget=850
    res = mgr.apply(
        model="m",
        messages=messages,
        context_limit=1000,
        tokenize_fn=heavy_tokenizer,
    )
    assert res.window_applied is True
    assert res.input_tokens <= res.input_budget
    assert heavy_tokenizer(res.messages) <= res.input_budget


def test_retrieve_dropped_units_chronological_and_budgeted():
    dropped = [
        [{"role": "user", "content": "metallb address pool 10.20.30.0/24"}],
        [{"role": "user", "content": "unrelated weather report sunny clouds"}],
        [{"role": "user", "content": "metallb bgp peer 64512 configured"}],
    ]
    hits = retrieve_dropped_units(dropped, "metallb pool bgp", top_k=2, token_budget=500)
    assert [idx for idx, _ in hits] == [0, 2]


# ---------------------------------------------------------------------------
# End-to-end HTTP Proxy Tests against an in-process mock vLLM upstream
# ---------------------------------------------------------------------------


class _MockVLLMServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, max_model_len: int = 1600, model_id: str = "inkling-2-mini"):
        self.max_model_len = max_model_len
        self.model_id = model_id
        self.received_chats: list[dict[str, Any]] = []
        self.tokenize_calls: int = 0
        self.models_calls: int = 0
        super().__init__(("127.0.0.1", 0), _MockVLLMHandler)

    def server_bind(self) -> None:
        import socketserver

        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)

    @property
    def port(self) -> int:
        return int(self.server_address[1])


class _MockVLLMHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _MockVLLMServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def _read_body(self) -> bytes:
        cl = int(self.headers.get("Content-Length") or "0")
        return self.rfile.read(cl) if cl > 0 else b""

    def _send_json(self, status: int, obj: dict[str, Any]) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            self.server.models_calls += 1
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.server.model_id,
                            "object": "model",
                            "max_model_len": self.server.max_model_len,
                        }
                    ],
                },
            )
            return
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path == "/no-content":
            self.send_response(204)
            self.end_headers()
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        body = self._read_body()
        payload = json.loads(body.decode("utf-8"))

        if self.path == "/tokenize":
            self.server.tokenize_calls += 1
            msgs = payload.get("messages") or []
            # Deterministic exact count: 1 token per 3 chars + 6 per msg
            count = sum(max(6, len(str(m.get("content") or "")) // 3 + 6) for m in msgs)
            self._send_json(200, {"count": count, "max_model_len": self.server.max_model_len})
            return

        if self.path == "/v1/chat/completions":
            self.server.received_chats.append(payload)
            if payload.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                events = [
                    'data: {"id":"cmpl-1","choices":[{"delta":{"content":"Hello "}}]}\n\n',
                    'data: {"id":"cmpl-1","choices":[{"delta":{"content":"world!"}}]}\n\n',
                    "data: [DONE]\n\n",
                ]
                for ev in events:
                    b = ev.encode("utf-8")
                    self.wfile.write(f"{len(b):x}\r\n".encode("ascii"))
                    self.wfile.write(b)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                return

            self._send_json(
                200,
                {
                    "id": "cmpl-1",
                    "object": "chat.completion",
                    "model": payload.get("model"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": f"received {len(payload['messages'])} messages",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
            return

        self._send_json(404, {"error": "not found"})


@pytest.fixture()
def proxy_stack():
    upstream = _MockVLLMServer(max_model_len=1600)
    up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    up_thread.start()

    cfg = ProxyConfig(
        host="127.0.0.1",
        port=0,
        upstream_url=f"http://127.0.0.1:{upstream.port}",
        max_context_tokens=0,  # auto-discover from /v1/models
        reserve_output_tokens=256,
        safety_margin_tokens=64,
        target_fill_ratio=0.65,
        min_recent_units=2,
        rag_top_k=2,
        rag_budget_ratio=0.15,
    )
    proxy = SapwoodProxyServer(cfg)
    px_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    px_thread.start()
    try:
        yield upstream, proxy
    finally:
        proxy.shutdown()
        proxy.server_close()
        upstream.shutdown()
        upstream.server_close()


def _http_req(
    port: int,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
    try:
        raw = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if raw is not None else {}
        conn.request(method, path, body=raw, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, data
    finally:
        conn.close()


def test_proxy_healthz_and_passthrough_endpoints(proxy_stack):
    upstream, proxy = proxy_stack

    st, _, body = _http_req(proxy.port, "GET", "/healthz")
    assert st == 200
    assert json.loads(body)["status"] == "ok"

    st, _, body = _http_req(proxy.port, "GET", "/v1/models")
    assert st == 200
    assert json.loads(body)["data"][0]["id"] == "inkling-2-mini"

    st, _, body = _http_req(proxy.port, "GET", "/health")
    assert st == 200
    assert body == b""

    st, _, body = _http_req(proxy.port, "GET", "/no-content")
    assert st == 204
    assert body == b""


def test_proxy_chat_passthrough_and_windowing_and_max_tokens_clamp(proxy_stack):
    upstream, proxy = proxy_stack

    # 1) Short request -> pass-through unchanged
    short_req = {
        "model": "inkling-2-mini",
        "messages": [
            {"role": "system", "content": "Sys"},
            {"role": "user", "content": "Hi"},
        ],
    }
    st, hdrs, body = _http_req(proxy.port, "POST", "/v1/chat/completions", short_req)
    assert st == 200
    assert hdrs["x-sapwood-window-applied"] == "false"
    assert hdrs["x-sapwood-context-limit"] == "1600"
    assert upstream.models_calls == 1  # auto-discovered from /v1/models
    assert len(upstream.received_chats[-1]["messages"]) == 2

    # 2) Long request -> windowed, BM25 retrieved, max_tokens clamped
    long_msgs: list[dict[str, Any]] = [{"role": "system", "content": "Sys prompt."}]
    long_msgs.extend(_make_turn(1, "unique_marker_quartz_991 details " + ("filler " * 30)))
    for i in range(2, 9):
        long_msgs.extend(_make_turn(i))
    long_msgs.append({"role": "user", "content": "Tell me about unique_marker_quartz_991 again."})

    long_req = {
        "model": "inkling-2-mini",
        "messages": long_msgs,
        "max_tokens": 5000,  # exceeds remaining context -> must be clamped
    }
    st, hdrs, body = _http_req(proxy.port, "POST", "/v1/chat/completions", long_req)
    assert st == 200
    assert hdrs["x-sapwood-window-applied"] == "true"
    assert int(hdrs["x-sapwood-messages-dropped"]) > 0
    assert int(hdrs["x-sapwood-retrieved-turns"]) >= 1
    assert upstream.tokenize_calls >= 1

    forwarded = upstream.received_chats[-1]
    assert len(forwarded["messages"]) < len(long_msgs)
    assert "unique_marker_quartz_991" in forwarded["messages"][-1]["content"]
    assert forwarded["max_tokens"] < 1600


def test_proxy_sse_streaming_with_windowing(proxy_stack):
    upstream, proxy = proxy_stack

    long_msgs: list[dict[str, Any]] = [{"role": "system", "content": "Sys"}]
    for i in range(1, 9):
        long_msgs.extend(_make_turn(i))
    long_msgs.append({"role": "user", "content": "Stream a response."})

    st, hdrs, raw = _http_req(
        proxy.port,
        "POST",
        "/v1/chat/completions",
        {"model": "inkling-2-mini", "messages": long_msgs, "stream": True},
    )
    assert st == 200
    assert "text/event-stream" in hdrs["content-type"]
    assert hdrs["x-sapwood-window-applied"] == "true"
    text = raw.decode("utf-8")
    assert "Hello " in text
    assert "world!" in text
    assert "[DONE]" in text


def test_proxy_cli_healthcheck_and_sigterm():
    port = _free_port()
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.abspath("src")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "sapwood.proxy",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--upstream",
            "http://127.0.0.1:19999",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        ready = False
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            res = subprocess.run(
                [sys.executable, "-m", "sapwood.proxy", "--port", str(port), "--healthcheck"],
                env=env,
                capture_output=True,
                timeout=5.0,
            )
            if res.returncode == 0:
                ready = True
                break
            time.sleep(0.1)
        assert ready, "sapwood-proxy --healthcheck never succeeded"

        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=5.0)
        assert rc == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


# ---------------------------------------------------------------------------
# Middle-truncation tests (proactive tool cap + emergency single-unit guard)
# ---------------------------------------------------------------------------


def test_middle_truncate_text_preserves_head_tail_and_newlines():
    short = "hello world"
    out, changed = middle_truncate_text(short, 100)
    assert out == short
    assert changed is False

    lines = [f"LINE_{i:04d}: payload content here" for i in range(200)]
    big = "\n".join(lines)
    out, changed = middle_truncate_text(big, 600)
    assert changed is True
    assert len(out) <= 600
    assert out.startswith("LINE_0000:")
    assert out.endswith("LINE_0199: payload content here")
    assert "Sapwood truncated" in out

    # Compact & tiny cap edge cases
    tiny, changed_tiny = middle_truncate_text("a" * 500, 100)
    assert changed_tiny is True
    assert len(tiny) <= 100
    assert "...[truncated]..." in tiny

    micro, changed_micro = middle_truncate_text("a" * 500, 20)
    assert changed_micro is True
    assert len(micro) == 20


def test_middle_truncate_message_multimodal_and_non_mutating():
    orig = {
        "role": "tool",
        "tool_call_id": "c1",
        "content": [
            {"type": "text", "text": "START_HEADER\n" + ("middle line\n" * 300) + "END_FOOTER"},
            {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}},
        ],
    }
    orig_snapshot = json.dumps(orig)
    trunc, changed = middle_truncate_message(orig, 500)
    assert changed is True
    assert json.dumps(orig) == orig_snapshot  # caller dict never mutated
    assert isinstance(trunc["content"], list)
    assert trunc["content"][1]["type"] == "image_url"
    assert len(trunc["content"][0]["text"]) <= 500
    assert "START_HEADER" in trunc["content"][0]["text"]
    assert "END_FOOTER" in trunc["content"][0]["text"]


def test_proactive_tool_truncation_is_deterministic_across_turns():
    cfg = ProxyConfig(
        reserve_output_tokens=200,
        safety_margin_tokens=50,
        max_tool_output_ratio=0.35,  # base_input_budget=1750 -> cap ~612 tokens (~1958 chars)
        rag_top_k=0,
    )
    mgr = ConversationWindowManager(cfg)

    huge_tool = (
        "TOOL_START_LINE\n"
        + ("log entry alpha beta gamma delta\n" * 200)
        + "TOOL_END_SUMMARY_OK"
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "Run build"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": huge_tool},
    ]

    # Turn 1: fast path (total well under 65% after proactive cap), yet tool output truncated
    res1 = mgr.apply(model="m", messages=messages, context_limit=2000, requested_max_tokens=100)
    assert res1.window_applied is True
    assert res1.dropped_units == 0
    assert res1.truncated_messages == 1
    tool_content_1 = res1.messages[-1]["content"]
    assert "TOOL_START_LINE" in tool_content_1
    assert "TOOL_END_SUMMARY_OK" in tool_content_1
    assert "Sapwood truncated" in tool_content_1

    # Turn 2: append reply + follow-up with DIFFERENT requested_max_tokens ->
    # truncated tool message MUST remain byte-identical (100% KV prefix cache safe)
    messages2 = messages + [
        {"role": "assistant", "content": "Build passed."},
        {"role": "user", "content": "Now run lint."},
    ]
    res2 = mgr.apply(model="m", messages=messages2, context_limit=2000, requested_max_tokens=400)
    assert res2.window_applied is True
    assert res2.truncated_messages == 1
    assert res2.messages[3]["content"] == tool_content_1


def test_emergency_single_unit_overflow_parallel_tools_and_giant_user():
    cfg = ProxyConfig(
        reserve_output_tokens=200,
        safety_margin_tokens=50,
        max_tool_output_ratio=0.35,
        rag_top_k=0,
    )
    mgr = ConversationWindowManager(cfg)
    # context_limit=1600 -> input_budget=1350; each tool cap ~472 tokens (~1510 chars)
    # 5 parallel tool outputs each ~1400 chars (below individual cap!) sum to >2100 tokens > 1350!
    parallel_unit: list[dict[str, Any]] = [
        {"role": "system", "content": "Sys"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": "cat", "arguments": "{}"}}
                for i in range(5)
            ],
        },
    ]
    for i in range(5):
        parallel_unit.append(
            {
                "role": "tool",
                "tool_call_id": f"c{i}",
                "content": f"FILE_{i}_HEAD\n" + (f"body_{i}_row\n" * 100) + f"FILE_{i}_TAIL",
            }
        )

    res = mgr.apply(model="m", messages=parallel_unit, context_limit=1600)
    assert res.window_applied is True
    assert res.truncated_messages >= 1
    assert res.input_tokens <= res.input_budget
    for i in range(5):
        txt = res.messages[2 + i]["content"]
        assert f"FILE_{i}_HEAD" in txt
        assert f"FILE_{i}_TAIL" in txt

    # Giant single user paste on Turn 1 exceeding entire input_budget, verified with heavy tokenizer
    def dense_tokenizer(msgs: list[dict[str, Any]]) -> int:
        # 1 token per 2 chars (denser than 3.2 chars/tok heuristic)
        return sum(max(4, len(str(m.get("content") or "")) // 2 + 6) for m in msgs)

    giant_user = [
        {"role": "system", "content": "Sys"},
        {
            "role": "user",
            "content": "PASTE_BEGIN\n" + ("dense code line 1234567890\n" * 400) + "PASTE_END",
        },
    ]
    res_user = mgr.apply(
        model="m",
        messages=giant_user,
        context_limit=1600,
        tokenize_fn=dense_tokenizer,
    )
    assert res_user.window_applied is True
    assert res_user.dropped_units == 0
    assert res_user.truncated_messages == 1
    assert res_user.input_tokens <= res_user.input_budget
    assert dense_tokenizer(res_user.messages) <= res_user.input_budget
    assert "PASTE_BEGIN" in res_user.messages[-1]["content"]
    assert "PASTE_END" in res_user.messages[-1]["content"]


def test_bm25_still_searches_untruncated_middle_of_dropped_tool():
    cfg = ProxyConfig(
        reserve_output_tokens=200,
        safety_margin_tokens=50,
        target_fill_ratio=0.65,
        min_recent_units=2,
        max_tool_output_ratio=0.20,
        rag_top_k=2,
        rag_budget_ratio=0.20,
    )
    mgr = ConversationWindowManager(cfg)

    # Put a unique keyword right in the MIDDLE of an oversized tool output
    middle_tool = (
        "HEAD_PART\n"
        + ("padding text alpha beta\n" * 120)
        + "CRITICAL_MIDDLE_SECRET_XENON_7741\n"
        + ("padding text gamma delta\n" * 120)
        + "TAIL_PART"
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Sys"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c0", "content": middle_tool},
    ]
    for i in range(1, 9):
        messages.extend(_make_turn(i))
    messages.append({"role": "user", "content": "What was CRITICAL_MIDDLE_SECRET_XENON_7741?"})

    res = mgr.apply(model="m", messages=messages, context_limit=1800)
    assert res.window_applied is True
    assert res.dropped_units >= 1
    assert res.retrieved_units >= 1
    # BM25 matched the original untruncated unit #0 even though its middle would have been clipped
    assert "Turn #1" in res.messages[-1]["content"]
    assert "CRITICAL_MIDDLE_SECRET_XENON_7741" in res.messages[-1]["content"]


def test_proxy_http_middle_truncates_oversized_single_tool_and_sets_header(proxy_stack):
    upstream, proxy = proxy_stack

    giant_tool = (
        "LOG_HEADER_START\n"
        + ("verbose compiler trace output line\n" * 400)
        + "LOG_FOOTER_EXIT_0"
    )
    req = {
        "model": "inkling-2-mini",
        "messages": [
            {"role": "system", "content": "Sys"},
            {"role": "user", "content": "Check logs"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "logs", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "t1", "content": giant_tool},
        ],
    }
    st, hdrs, _ = _http_req(proxy.port, "POST", "/v1/chat/completions", req)
    assert st == 200
    assert hdrs["x-sapwood-window-applied"] == "true"
    assert int(hdrs["x-sapwood-messages-truncated"]) == 1
    forwarded_tool = upstream.received_chats[-1]["messages"][-1]["content"]
    assert "LOG_HEADER_START" in forwarded_tool
    assert "LOG_FOOTER_EXIT_0" in forwarded_tool
    assert "Sapwood truncated" in forwarded_tool
    assert len(forwarded_tool) < len(giant_tool)


def test_parse_model_upstreams_formats():
    from sapwood.proxy import parse_model_upstreams

    assert parse_model_upstreams("") == {}
    assert parse_model_upstreams(
        "inkling-2-mini=http://vllm-inkling2:8000/, qwen4-35b-a3b=http://qwen4-35b-a3b.vllm.svc:8000"
    ) == {
        "inkling-2-mini": "http://vllm-inkling2:8000",
        "qwen4-35b-a3b": "http://qwen4-35b-a3b.vllm.svc:8000",
    }
    assert parse_model_upstreams('{"a": "http://h1:8000/", "b": "http://h2:8000"}') == {
        "a": "http://h1:8000",
        "b": "http://h2:8000",
    }
    with pytest.raises(ValueError):
        parse_model_upstreams("missing-equals")


def test_multi_upstream_routing_and_models_aggregation():
    up_inkling = _MockVLLMServer(max_model_len=292736, model_id="inkling-2-mini")
    up_qwen = _MockVLLMServer(max_model_len=32768, model_id="qwen4-35b-a3b")
    t1 = threading.Thread(target=up_inkling.serve_forever, daemon=True)
    t2 = threading.Thread(target=up_qwen.serve_forever, daemon=True)
    t1.start()
    t2.start()

    cfg = ProxyConfig(
        host="127.0.0.1",
        port=0,
        upstream_url=f"http://127.0.0.1:{up_inkling.port}",
        model_upstreams={
            "inkling-2-mini": f"http://127.0.0.1:{up_inkling.port}",
            "qwen4-35b-a3b": f"http://127.0.0.1:{up_qwen.port}",
        },
        max_context_tokens=0,
        reserve_output_tokens=256,
        safety_margin_tokens=64,
    )
    proxy = SapwoodProxyServer(cfg)
    pt = threading.Thread(target=proxy.serve_forever, daemon=True)
    pt.start()
    try:
        # 1. Aggregated /v1/models lists both models with their respective limits
        st, _, raw = _http_req(proxy.port, "GET", "/v1/models")
        assert st == 200
        models_data = json.loads(raw.decode("utf-8"))
        ids = {m["id"]: m["max_model_len"] for m in models_data["data"]}
        assert ids == {"inkling-2-mini": 292736, "qwen4-35b-a3b": 32768}

        # 2. Chat requests route to the right upstream and discover the right context limit
        st1, h1, _ = _http_req(
            proxy.port,
            "POST",
            "/v1/chat/completions",
            {"model": "inkling-2-mini", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert st1 == 200
        assert h1["x-sapwood-context-limit"] == "292736"
        assert len(up_inkling.received_chats) == 1
        assert len(up_qwen.received_chats) == 0

        st2, h2, _ = _http_req(
            proxy.port,
            "POST",
            "/v1/chat/completions",
            {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi qwen"}]},
        )
        assert st2 == 200
        assert h2["x-sapwood-context-limit"] == "32768"
        assert len(up_inkling.received_chats) == 1
        assert len(up_qwen.received_chats) == 1

        # 3. /healthz reports configured routes
        st_h, _, raw_h = _http_req(proxy.port, "GET", "/healthz")
        assert st_h == 200
        health = json.loads(raw_h.decode("utf-8"))
        assert set(health["upstreams"].keys()) == {"inkling-2-mini", "qwen4-35b-a3b"}
    finally:
        proxy.shutdown()
        proxy.server_close()
        up_inkling.shutdown()
        up_inkling.server_close()
        up_qwen.shutdown()
        up_qwen.server_close()


def test_tokenize_mistral_tool_calls_400_fallback():
    """When upstream /tokenize rejects tool_calls with HTTP 400 (vLLM Mistral
    ValidatorIterator bug), UpstreamClient retries with flattened messages."""
    from sapwood.proxy import (
        UpstreamClient,
        _sanitize_messages_for_tokenize,
        estimate_tools_tokens,
    )

    plain = [{"role": "user", "content": "hello"}]
    assert _sanitize_messages_for_tokenize(plain) is None

    messages = [
        {"role": "system", "content": "You are NemoChonk."},
        {"role": "user", "content": "Check status."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_123456789",
                    "type": "function",
                    "function": {"name": "status", "arguments": '{"host":"a"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_123456789", "content": "all green"},
        {"role": "user", "content": "Great, summarize."},
    ]
    sanitized = _sanitize_messages_for_tokenize(messages)
    assert sanitized is not None
    assert all("tool_calls" not in m and m["role"] != "tool" for m in sanitized)
    # Consecutive user messages (tool->user + user) are merged cleanly
    assert [m["role"] for m in sanitized] == ["system", "user", "assistant", "user"]
    assert 'status({"host":"a"})' in sanitized[2]["content"]
    assert "all green" in sanitized[3]["content"]
    assert "Great, summarize." in sanitized[3]["content"]

    seen_payloads: list[dict[str, Any]] = []

    class _MistralTokenizeHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_payloads.append(body)
            has_tc = any(m.get("tool_calls") for m in body.get("messages", []))
            if has_tc:
                err = json.dumps({
                    "error": {
                        "message": "tool_calls must be a list, got <class 'pydantic_core._pydantic_core.ValidatorIterator'>",
                        "type": "BadRequestError",
                        "code": 400,
                    }
                }).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            if body.get("tools"):
                # Simulate endpoint also rejecting tools on retry -> forces 3rd retry without tools
                self.send_response(400)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            out = json.dumps({"count": 42}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", _free_port()), _MistralTokenizeHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        cfg = ProxyConfig(upstream_url=f"http://127.0.0.1:{srv.server_address[1]}")
        client = UpstreamClient(cfg)

        # Case 1: no tools -> succeeds on 2nd attempt (flattened messages)
        count1 = client.tokenize_messages("nemochonk-nano-95b-a7b", messages)
        assert count1 == 42
        assert len(seen_payloads) == 2

        # Case 2: with tools rejected too -> 3rd attempt without tools + local tools estimate
        seen_payloads.clear()
        tools = [{"type": "function", "function": {"name": "status", "parameters": {}}}]
        count2 = client.tokenize_messages("nemochonk-nano-95b-a7b", messages, tools=tools)
        assert count2 == 42 + estimate_tools_tokens(tools)
        assert len(seen_payloads) == 3
    finally:
        srv.shutdown()
        srv.server_close()


def test_aggregate_models_concurrent_tolerates_unreachable_upstreams():
    """Concurrent /v1/models aggregation returns healthy models quickly even
    when other configured upstreams are down or slow."""
    up_nemo = _MockVLLMServer(model_id="nemochonk-nano-95b-a7b", max_model_len=131072)
    t_nemo = threading.Thread(target=up_nemo.serve_forever, daemon=True)
    t_nemo.start()
    dead_port_1 = _free_port()
    dead_port_2 = _free_port()

    cfg = ProxyConfig(
        host="127.0.0.1",
        port=_free_port(),
        upstream_url=f"http://127.0.0.1:{dead_port_1}",
        model_upstreams={
            "inkling-2-mini": f"http://127.0.0.1:{dead_port_1}",
            "qwen4-35b-a3b": f"http://127.0.0.1:{dead_port_2}",
            "nemochonk-nano-95b-a7b": f"http://127.0.0.1:{up_nemo.port}",
        },
        tokenize_timeout=1.5,
    )
    proxy = SapwoodProxyServer(cfg)
    pt = threading.Thread(target=proxy.serve_forever, daemon=True)
    pt.start()
    try:
        t0 = time.monotonic()
        st, _, raw = _http_req(proxy.port, "GET", "/v1/models")
        elapsed = time.monotonic() - t0
        assert st == 200
        data = json.loads(raw.decode("utf-8"))
        assert [m["id"] for m in data["data"]] == ["nemochonk-nano-95b-a7b"]
        assert data["data"][0]["max_model_len"] == 131072
        assert elapsed < 2.0
    finally:
        proxy.shutdown()
        proxy.server_close()
        up_nemo.shutdown()
        up_nemo.server_close()


