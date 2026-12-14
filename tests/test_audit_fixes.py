"""Regression tests for audit fixes (LRU index, batch store_blocks, TP session
fallback, HMA prefix short-circuit, URL redaction, Valkey GC, and proxy hardening).
"""

from __future__ import annotations

import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from sapwood.config import ServerConfig
from sapwood.protocol import KVCacheClient
from sapwood.proxy import ConversationWindowManager, ProxyConfig, SapwoodProxyServer
from sapwood.server import CacheServer, CacheService, _redact_url
from sapwood.storage import BlockStore, SessionIndex, block_id_for, gc_orphans
from sapwood.valkey_backend import ValkeyBlockStore, ValkeySessionIndex
from sapwood.vllm_adapter import (
    SapwoodLoadPlan,
    SapwoodScheduler,
    SapwoodStorePlan,
    SapwoodWorker,
    _shard_kind,
)


MODEL = "test/audit-model"


def _start_server(tmp_path, *, max_cache_bytes=None, block_ttl_seconds=None):
    store = BlockStore(tmp_path)
    sessions = SessionIndex(tmp_path)
    service = CacheService(
        store,
        sessions,
        max_cache_bytes=max_cache_bytes,
        block_ttl_seconds=block_ttl_seconds,
    )
    server = CacheServer(service, host="127.0.0.1", port=0)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, store, sessions


# ---------------------------------------------------------------------------
# 1. BlockStore in-memory LRU index & striped concurrency
# ---------------------------------------------------------------------------


def test_blockstore_lru_index_and_total_bytes(tmp_path):
    store = BlockStore(tmp_path)
    assert store.total_bytes == 0

    b1 = block_id_for(MODEL, 0, "h1", "prefix")
    b2 = block_id_for(MODEL, 16, "h2", "prefix")
    b3 = block_id_for(MODEL, 32, "h3", "prefix")

    store.store(block_id=b1, model_id=MODEL, start_pos=0, kind="prefix",
                token_hash="h1", token_count=16, payload=b"A" * 100)
    store.store(block_id=b2, model_id=MODEL, start_pos=16, kind="prefix",
                token_hash="h2", token_count=16, payload=b"B" * 200)
    store.store(block_id=b3, model_id=MODEL, start_pos=32, kind="prefix",
                token_hash="h3", token_count=16, payload=b"C" * 300)
    assert store.total_bytes == 600

    # Promote b1 via load -> order is b2, b3, b1
    store.load(b1, MODEL)
    ev = store.evict(max_bytes=400)
    assert ev["deleted_blocks"] == 1
    assert ev["freed_bytes"] == 200
    assert ev["remaining_bytes"] == 400
    assert store.total_bytes == 400
    assert store.exists(b2, MODEL) is False
    assert store.exists(b1, MODEL) is True
    assert store.exists(b3, MODEL) is True

    # Reload from disk into a fresh BlockStore instance -> rebuilds index accurately
    store2 = BlockStore(tmp_path)
    assert store2.total_bytes == 400
    assert len(store2.list_blocks(MODEL)) == 2


def test_blockstore_ttl_eviction_from_index(tmp_path):
    store = BlockStore(tmp_path)
    b1 = block_id_for(MODEL, 0, "t1", "prefix")
    b2 = block_id_for(MODEL, 16, "t2", "prefix")
    store.store(block_id=b1, model_id=MODEL, start_pos=0, kind="prefix",
                token_hash="t1", token_count=16, payload=b"X" * 50)
    store.store(block_id=b2, model_id=MODEL, start_pos=16, kind="prefix",
                token_hash="t2", token_count=16, payload=b"Y" * 50)
    # Age b1 in index
    now = time.time()
    for key, entry in store._index.items():
        if entry["block_id"] == b1:
            entry["mtime"] = now - 120.0
    ev = store.evict(max_age_seconds=60.0, now=now)
    assert ev["deleted_blocks"] == 1
    assert store.exists(b1, MODEL) is False
    assert store.exists(b2, MODEL) is True


def test_service_skips_evict_when_under_quota(tmp_path, monkeypatch):
    store = BlockStore(tmp_path)
    sessions = SessionIndex(tmp_path)
    service = CacheService(store, sessions, max_cache_bytes=10_000)

    evict_calls = 0
    orig_evict = store.evict

    def counting_evict(**kwargs):
        nonlocal evict_calls
        evict_calls += 1
        return orig_evict(**kwargs)

    monkeypatch.setattr(store, "evict", counting_evict)
    bid = block_id_for(MODEL, 0, "small", "prefix")
    resp, _ = service.store_block(
        {
            "block_id": bid,
            "model_id": MODEL,
            "start_pos": 0,
            "kind": "prefix",
            "token_hash": "small",
            "token_count": 16,
        },
        b"Z" * 100,
    )
    assert resp["status"] == "ok"
    assert evict_calls == 0


# ---------------------------------------------------------------------------
# 2. Batch store_blocks RPC
# ---------------------------------------------------------------------------


def test_store_blocks_batch_rpc_roundtrip(tmp_path):
    server, _, _ = _start_server(tmp_path)
    try:
        with KVCacheClient("127.0.0.1", server.port, timeout=5.0) as client:
            sid = client.create_session(MODEL, session_id="batch-s1")["session_id"]
            items = []
            for i in range(5):
                th = f"hash_{i}"
                bid = block_id_for(MODEL, i * 16, th, "prefix")
                items.append({
                    "block_id": bid,
                    "model_id": MODEL,
                    "start_pos": i * 16,
                    "kind": "prefix",
                    "token_hash": th,
                    "token_count": 16,
                    "session_id": sid,
                    "payload": bytes([i]) * 64,
                })
            results = client.store_blocks(items)
            assert len(results) == 5
            assert all(r["status"] == "ok" for r in results)

            loaded = client.load_blocks([it["block_id"] for it in items], MODEL)
            assert len(loaded) == 5
            for it in items:
                meta, payload = loaded[it["block_id"]]
                assert payload == it["payload"]
                assert meta["start_pos"] == it["start_pos"]

            sess = client.get_session(sid)
            assert len(sess["blocks"]) == 5
            assert sess["blocks"][0]["token_hash"] == "hash_0"
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# 3. URL credential redaction
# ---------------------------------------------------------------------------


def test_redact_url_hides_credentials():
    assert _redact_url("redis://127.0.0.1:6379/0") == "redis://127.0.0.1:6379/0"
    assert _redact_url("rediss://user:supersecret@valkey.internal:6380/2") == "rediss://***@valkey.internal:6380/2"
    assert _redact_url("valkey://:onlypass@10.0.0.5:6379/0") == "valkey://***@10.0.0.5:6379/0"


# ---------------------------------------------------------------------------
# 4. TP > 1 session token_hash persistence & total_tokens deduplication
# ---------------------------------------------------------------------------


def test_session_deduplicates_tp_shard_tokens_and_persists_token_hash(tmp_path):
    sessions = SessionIndex(tmp_path)
    sid = sessions.create(MODEL, session_id="tp-sess")["session_id"]
    for rank in range(4):
        kind = _shard_kind("kv", rank, 4)
        bid = block_id_for(MODEL, 0, "th0", kind)
        sessions.append_block(sid, {
            "block_id": bid,
            "start_pos": 0,
            "token_count": 16,
            "kind": kind,
            "token_hash": "th0",
        })
    s = sessions.get(sid)
    assert s["total_tokens"] == 16  # not 64
    assert all(b["token_hash"] == "th0" for b in s["blocks"])


def test_worker_tp_shard_resolution_with_session_token_hash(tmp_path):
    """When token_hash is persisted in session metadata, TP worker rank 1
    resolves its own :tp1of2 block_id rather than loading rank 0's block."""
    class _FakeKVCacheConfig:
        kv_cache_groups = []
        num_blocks = 8

    class _FakeVLLMConfig:
        kv_transfer_config = None
        parallel_config = None

    worker_r1 = SapwoodWorker(
        _FakeVLLMConfig(),
        _FakeKVCacheConfig(),
        {
            "host": "127.0.0.1",
            "port": 7676,
            "timeout": 5.0,
            "model_id": MODEL,
            "kind": "kv:tp1of2",
            "base_kind": "kv",
            "tp_rank": 1,
            "tp_size": 2,
        },
    )
    bid_r0 = block_id_for(MODEL, 0, "th0", "kv:tp0of2")
    bid_r1 = block_id_for(MODEL, 0, "th0", "kv:tp1of2")
    plan = SapwoodLoadPlan(
        req_id="req1",
        logical_block_id=bid_r0,
        start_pos=0,
        token_count=16,
        gpu_block_ids={0: 1},
        token_hash="th0",
        kind="kv",
    )
    resolved_id, resolved_kind = worker_r1._worker_block_id_and_kind(plan)
    assert resolved_id == bid_r1
    assert resolved_kind == "kv:tp1of2"


# ---------------------------------------------------------------------------
# 5. HMA prefix lookup short-circuits on cold miss
# ---------------------------------------------------------------------------


def test_hma_prefix_lookup_short_circuits_on_cold_miss():
    class _Spec:
        def __init__(self, bs):
            self.block_size = bs

    class _Group:
        def __init__(self, bs, layers):
            self.kv_cache_spec = _Spec(bs)
            self.layer_names = layers

    class _KVCfg:
        kv_cache_groups = [_Group(16, ["l0"]), _Group(32, ["l1"])]

    class _VLLMCfg:
        kv_transfer_config = None
        parallel_config = None

    sched = SapwoodScheduler(
        _VLLMCfg(),
        _KVCfg(),
        {
            "host": "127.0.0.1",
            "port": 7676,
            "timeout": 5.0,
            "model_id": MODEL,
            "base_kind": "kv",
            "kind": "kv",
            "tp_size": 1,
            "tp_rank": 0,
        },
    )
    checked_batches: list[list[str]] = []

    def fake_exists_blocks(ids, model_id=None):
        checked_batches.append(list(ids))
        return {bid: False for bid in ids}

    sched._client.exists_blocks = fake_exists_blocks  # type: ignore[assignment]

    # 32,768 tokens -> >1,000 blocks across both groups; cold miss must stop
    # after the very first window instead of querying all blocks.
    tokens = list(range(32768))
    matched = sched._match_by_prefix_hashes(tokens, 0)
    assert matched == 0
    assert len(checked_batches) == 1
    assert len(checked_batches[0]) <= 512


# ---------------------------------------------------------------------------
# 6. ValkeyBlockStore gc_orphans uses batched delete_keys (no per-orphan SCAN)
# ---------------------------------------------------------------------------


class _FakeValkey:
    def __init__(self):
        self.data: dict[str, bytes | str] = {}
        self.scan_calls = 0
        self.delete_calls = 0

    def set(self, key, value, nx=False, ex=None):
        if nx and key in self.data:
            return False
        self.data[key] = value
        return True

    def get(self, key):
        v = self.data.get(key)
        return v.decode("utf-8") if isinstance(v, bytes) else v

    def get_bytes(self, key):
        v = self.data.get(key)
        return v.encode("utf-8") if isinstance(v, str) else v

    def exists(self, *keys):
        return sum(1 for k in keys if k in self.data)

    def delete(self, *keys):
        self.delete_calls += 1
        n = 0
        for k in keys:
            if k in self.data:
                del self.data[k]
                n += 1
        return n

    def scan(self, pattern, count=1000):
        import fnmatch
        self.scan_calls += 1
        return [k for k in list(self.data) if fnmatch.fnmatch(k, pattern)]


def test_valkey_gc_orphans_batches_deletes_without_per_orphan_scan():
    vk = _FakeValkey()
    store = ValkeyBlockStore(vk)
    sessions = ValkeySessionIndex(vk)
    sid = sessions.create(MODEL, session_id="vk-s1")["session_id"]

    keep_id = block_id_for(MODEL, 0, "keep", "prefix")
    store.store(block_id=keep_id, model_id=MODEL, start_pos=0, kind="prefix",
                token_hash="keep", token_count=16, payload=b"K" * 16)
    sessions.append_block(sid, {
        "block_id": keep_id, "start_pos": 0, "token_count": 16, "kind": "prefix", "token_hash": "keep"
    })

    for i in range(10):
        oid = block_id_for(MODEL, (i + 1) * 16, f"orph{i}", "prefix")
        store.store(block_id=oid, model_id=MODEL, start_pos=(i + 1) * 16, kind="prefix",
                    token_hash=f"orph{i}", token_count=16, payload=b"O" * 16)

    vk.scan_calls = 0
    vk.delete_calls = 0
    stats = gc_orphans(store, sessions)
    assert stats["deleted_blocks"] == 10
    assert stats["retained_blocks"] == 1
    # Only 2 scans total (1 for sessions, 1 for blocks) and 1 batched DEL!
    assert vk.scan_calls == 2
    assert vk.delete_calls == 1


# ---------------------------------------------------------------------------
# 7. Proxy hardening: fingerprint collision, 413 body limit, 503 concurrency,
#    and upstream Authorization forwarding
# ---------------------------------------------------------------------------


def test_proxy_fingerprint_collision_does_not_corrupt_second_conversation():
    cfg = ProxyConfig(
        max_context_tokens=500,
        reserve_output_tokens=100,
        safety_margin_tokens=20,
        target_fill_ratio=0.70,
        min_recent_units=2,
        rag_top_k=0,
    )
    mgr = ConversationWindowManager(cfg)

    sys_msg = {"role": "system", "content": "You are helpful."}
    # Conversation A: starts with "Hi", grows long enough to compact (cut > 0)
    conv_a = [sys_msg, {"role": "user", "content": "Hi"}]
    for i in range(8):
        conv_a.append({"role": "assistant", "content": f"ConvA response {i} " + ("alpha " * 30)})
        conv_a.append({"role": "user", "content": f"ConvA followup {i} " + ("beta " * 20)})
    res_a = mgr.apply(model="m", messages=conv_a, context_limit=500)
    assert res_a.window_applied is True
    assert res_a.cut_index > 0

    # Conversation B: SAME system prompt and SAME first user message "Hi",
    # completely different subsequent turns -> must NOT blindly reuse ConvA's cut_index!
    conv_b = [sys_msg, {"role": "user", "content": "Hi"}]
    for i in range(res_a.cut_index + 1):
        conv_b.append({"role": "assistant", "content": f"ConvB short {i}"})
        conv_b.append({"role": "user", "content": f"ConvB ask {i}"})
    res_b = mgr.apply(model="m", messages=conv_b, context_limit=500)
    assert res_b.cut_index == 0
    assert res_b.dropped_units == 0


def test_proxy_rejects_oversized_body_413_and_forwards_auth():
    seen_auth: dict[str, str | None] = {}

    class _MockUpstream(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/v1/models":
                seen_auth["models"] = self.headers.get("Authorization")
                body = json.dumps({
                    "object": "list",
                    "data": [{"id": "m1", "max_model_len": 4096}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self):
            cl = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(cl)
            if self.path == "/tokenize":
                seen_auth["tokenize"] = self.headers.get("Authorization")
                body = json.dumps({"count": 50}).encode("utf-8")
            else:
                seen_auth["chat"] = self.headers.get("Authorization")
                body = json.dumps({"id": "ok", "choices": []}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    upstream_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstream)
    up_port = upstream_srv.server_address[1]
    threading.Thread(target=upstream_srv.serve_forever, daemon=True).start()

    proxy_cfg = ProxyConfig(
        host="127.0.0.1",
        port=0,
        upstream_url=f"http://127.0.0.1:{up_port}",
        max_request_body_bytes=512,
    )
    proxy_srv = SapwoodProxyServer(proxy_cfg)
    threading.Thread(target=proxy_srv.serve_forever, daemon=True).start()
    try:
        # 1) Oversized body -> 413 Payload Too Large
        conn = http.client.HTTPConnection("127.0.0.1", proxy_srv.port, timeout=5.0)
        big_body = json.dumps({"model": "m1", "messages": [{"role": "user", "content": "x" * 1024}]}).encode("utf-8")
        conn.request("POST", "/v1/chat/completions", body=big_body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 413

        # 2) Valid small request with Authorization header -> forwarded to /v1/models and chat
        conn = http.client.HTTPConnection("127.0.0.1", proxy_srv.port, timeout=5.0)
        small_body = json.dumps({"model": "m1", "messages": [{"role": "user", "content": "hello"}]}).encode("utf-8")
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=small_body,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer secret-key-123",
            },
        )
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status == 200
        assert seen_auth.get("models") == "Bearer secret-key-123"
        assert seen_auth.get("chat") == "Bearer secret-key-123"
    finally:
        proxy_srv.shutdown()
        proxy_srv.server_close()
        upstream_srv.shutdown()
        upstream_srv.server_close()
