"""Tests for the Sapwood control plane: Web UI, dynamic endpoints + state
persistence, stats RPC, Prometheus /metrics, async worker store queue,
prefix-sticky multi-replica routing + failover, and sapwood-ctl CLI.
"""

from __future__ import annotations

import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from sapwood.cli import main as cli_main
from sapwood.protocol import KVCacheClient
from sapwood.proxy import ProxyConfig, SapwoodProxyServer, parse_model_upstreams
from sapwood.server import CacheServer, CacheService
from sapwood.storage import BlockStore, SessionIndex, block_id_for
from sapwood.vllm_adapter import (
    SapwoodConnectorMetadata,
    SapwoodStorePlan,
    SapwoodWorker,
)

MODEL = "test/control-plane-model"


def _start_kv_server(tmp_path, *, max_cache_bytes=None):
    store = BlockStore(tmp_path)
    sessions = SessionIndex(tmp_path)
    service = CacheService(store, sessions, max_cache_bytes=max_cache_bytes)
    server = CacheServer(service, host="127.0.0.1", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, store, sessions


def _start_mock_vllm(model_id: str, tag: str):
    hits: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps({
                    "object": "list",
                    "data": [{"id": model_id, "max_model_len": 8192}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self):
            cl = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(cl)
            hits.append(self.path)
            if self.path == "/tokenize":
                body = json.dumps({"count": 32}).encode("utf-8")
            else:
                body = json.dumps({"id": f"resp-{tag}", "replica": tag, "choices": []}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1], hits


def _http_req(port: int, method: str, path: str, body: dict | None = None, headers: dict | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    hdrs = dict(headers or {})
    raw = None
    if body is not None:
        raw = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    conn.request(method, path, body=raw, headers=hdrs)
    resp = conn.getresponse()
    data = resp.read()
    status = resp.status
    resp_headers = dict(resp.getheaders())
    conn.close()
    return status, resp_headers, data


# ---------------------------------------------------------------------------
# 1 & 2. Web UI, Dynamic Endpoints, State Persistence, KV Stats & /metrics
# ---------------------------------------------------------------------------


def test_web_ui_admin_api_dynamic_endpoints_and_metrics(tmp_path):
    kv_srv, _, _ = _start_kv_server(tmp_path / "kv", max_cache_bytes=1024 * 1024)
    up1, up1_port, _ = _start_mock_vllm("model-a", "a")
    up2, up2_port, _ = _start_mock_vllm("model-b", "b")
    state_file = tmp_path / "proxy-state.json"

    # Seed one block in sapwood-kv-server so stats / metrics / GC are non-zero
    with KVCacheClient("127.0.0.1", kv_srv.port, timeout=5.0) as c:
        bid = block_id_for(MODEL, 0, "h0", "prefix")
        c.store_block(
            block_id=bid, model_id=MODEL, start_pos=0, kind="prefix",
            token_hash="h0", token_count=16, session_id=None, payload=b"A" * 128,
        )
        st = c.stats()
        assert st["total_blocks"] == 1
        assert st["total_bytes"] == 128
        assert st["stores_total"] == 1

    cfg = ProxyConfig(
        host="127.0.0.1",
        port=0,
        upstream_url=f"http://127.0.0.1:{up1_port}",
        state_file=str(state_file),
        admin_token="secret-admin",
        kv_server=f"127.0.0.1:{kv_srv.port}",
    )
    proxy = SapwoodProxyServer(cfg)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    try:
        # 1) Root redirects to /ui and /ui serves HTML dashboard
        status, hdrs, _ = _http_req(proxy.port, "GET", "/")
        assert status == 302
        assert hdrs.get("Location") == "/ui"

        status, _, body = _http_req(proxy.port, "GET", "/ui")
        assert status == 200
        assert b"Sapwood Control Plane" in body

        # 2) Unauthenticated mutation -> 401
        status, _, _ = _http_req(
            proxy.port, "POST", "/admin/api/endpoints",
            {"model": "model-b", "url": f"http://127.0.0.1:{up2_port}"},
        )
        assert status == 401

        auth = {"Authorization": "Bearer secret-admin"}

        # 3) Probe upstream
        status, _, body = _http_req(
            proxy.port, "POST", "/admin/api/endpoints/probe",
            {"url": f"http://127.0.0.1:{up2_port}"},
            headers=auth,
        )
        assert status == 200
        probe = json.loads(body)
        assert probe["healthy"] is True
        assert probe["models"][0]["id"] == "model-b"

        # 4) Dynamically add endpoint -> persisted to state_file
        status, _, body = _http_req(
            proxy.port, "POST", "/admin/api/endpoints",
            {"model": "model-b", "url": f"http://127.0.0.1:{up2_port}"},
            headers=auth,
        )
        assert status == 200
        assert state_file.is_file()

        # Route a chat request to the dynamically added model-b
        status, _, body = _http_req(
            proxy.port, "POST", "/v1/chat/completions",
            {"model": "model-b", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert status == 200
        assert json.loads(body)["replica"] == "b"

        # 5) Admin status includes proxy stats, endpoints, recent requests & KV stats
        status, _, body = _http_req(proxy.port, "GET", "/admin/api/status")
        assert status == 200
        st_json = json.loads(body)
        assert st_json["proxy"]["chat_requests_total"] == 1
        assert st_json["kv_server"]["healthy"] is True
        assert st_json["kv_server"]["stats"]["total_blocks"] == 1
        assert len(st_json["recent_requests"]) == 1

        # 6) Prometheus /metrics includes both proxy and KV server metrics
        status, _, body = _http_req(proxy.port, "GET", "/metrics")
        assert status == 200
        metrics_txt = body.decode("utf-8")
        assert "sapwood_proxy_chat_requests_total 1" in metrics_txt
        assert "sapwood_kv_up 1" in metrics_txt
        assert "sapwood_kv_blocks 1" in metrics_txt

        # 7) Run KV orphan GC via Admin API (deletes the 1 unreferenced block)
        status, _, body = _http_req(proxy.port, "POST", "/admin/api/kv/gc", {}, headers=auth)
        assert status == 200
        assert json.loads(body)["deleted_blocks"] == 1

        # 8) Delete dynamic endpoint
        status, _, _ = _http_req(
            proxy.port, "DELETE", "/admin/api/endpoints",
            {"model": "model-b"}, headers=auth,
        )
        assert status == 200
    finally:
        proxy.shutdown()
        proxy.server_close()
        up1.shutdown()
        up1.server_close()
        up2.shutdown()
        up2.server_close()
        kv_srv.stop()


def test_proxy_reloads_persisted_state_file(tmp_path):
    state_file = tmp_path / "state.json"
    state_file.write_text(
        json.dumps({"version": 1, "model_upstreams": {"persisted-m": "http://127.0.0.1:9999"}}),
        encoding="utf-8",
    )
    proxy = SapwoodProxyServer(ProxyConfig(
        host="127.0.0.1", port=0, upstream_url="http://127.0.0.1:8888", state_file=str(state_file)
    ))
    try:
        assert "persisted-m" in proxy.upstreams_by_model
        assert proxy.resolve_upstream("persisted-m").upstream_url == "http://127.0.0.1:9999"
    finally:
        proxy.server_close()


# ---------------------------------------------------------------------------
# 3. Background Async Store Queue in SapwoodWorker
# ---------------------------------------------------------------------------


def test_worker_async_store_queue_persists_blocks(tmp_path):
    kv_srv, store, _ = _start_kv_server(tmp_path)

    class _FakeKVCacheConfig:
        kv_cache_groups = []
        num_blocks = 8

    class _FakeVLLMConfig:
        kv_transfer_config = None
        parallel_config = None

    worker = SapwoodWorker(
        _FakeVLLMConfig(),
        _FakeKVCacheConfig(),
        {
            "host": "127.0.0.1",
            "port": kv_srv.port,
            "timeout": 5.0,
            "model_id": MODEL,
            "kind": "kv",
            "base_kind": "kv",
            "tp_rank": 0,
            "tp_size": 1,
            "async_store": True,
            "async_store_queue_size": 4,
        },
    )
    try:
        bid = block_id_for(MODEL, 0, "async_h0", "kv")
        plan = SapwoodStorePlan(
            req_id="req1",
            logical_block_id=bid,
            start_pos=0,
            token_hash="async_h0",
            token_count=16,
            kind="kv",
            gpu_block_ids={0: 1},
        )
        worker.set_metadata(SapwoodConnectorMetadata(store_plan=[plan], load_plan=[]))
        worker._store_buffers[bid] = {"layer0": b"kv-bytes-payload"}
        worker.wait_for_save()
        # Drain background queue via shutdown
        worker.shutdown()
        assert store.exists(bid, MODEL) is True
    finally:
        kv_srv.stop()


# ---------------------------------------------------------------------------
# 4. Prefix-Sticky Multi-Replica Routing & Automatic Failover
# ---------------------------------------------------------------------------


def test_parse_multi_replica_and_prefix_sticky_failover():
    parsed = parse_model_upstreams("m1=http://a:8000|http://b:8000,m2=http://c:8000")
    assert parsed == {"m1": ["http://a:8000", "http://b:8000"], "m2": "http://c:8000"}

    up_good, good_port, _ = _start_mock_vllm("m-rep", "good")
    # Allocate and immediately close a socket to get a guaranteed-down port
    up_dead, dead_port, _ = _start_mock_vllm("m-rep", "dead")
    up_dead.shutdown()
    up_dead.server_close()

    proxy = SapwoodProxyServer(ProxyConfig(
        host="127.0.0.1",
        port=0,
        upstream_url=f"http://127.0.0.1:{good_port}",
        model_upstreams={"m-rep": [f"http://127.0.0.1:{dead_port}", f"http://127.0.0.1:{good_port}"]},
    ))
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    try:
        # Prefix-sticky selection is deterministic for the same sticky_key
        c1 = proxy.resolve_upstreams("m-rep", sticky_key="conv-123")
        c2 = proxy.resolve_upstreams("m-rep", sticky_key="conv-123")
        assert [c.upstream_url for c in c1] == [c.upstream_url for c in c2]

        # Even if the sticky primary is the dead replica, failover transparently
        # routes to the healthy replica and returns 200!
        status, _, body = _http_req(
            proxy.port, "POST", "/v1/chat/completions",
            {"model": "m-rep", "messages": [{"role": "user", "content": "hello failover"}]},
        )
        assert status == 200
        assert json.loads(body)["replica"] == "good"
    finally:
        proxy.shutdown()
        proxy.server_close()
        up_good.shutdown()
        up_good.server_close()


# ---------------------------------------------------------------------------
# 5. sapwood-ctl CLI
# ---------------------------------------------------------------------------


def test_sapwood_ctl_cli_commands(tmp_path, capsys):
    kv_srv, _, _ = _start_kv_server(tmp_path)
    try:
        base = ["--host", "127.0.0.1", "--port", str(kv_srv.port)]

        assert cli_main(base + ["ping"]) == 0
        assert json.loads(capsys.readouterr().out)["ok"] is True

        assert cli_main(base + ["stats"]) == 0
        st = json.loads(capsys.readouterr().out)
        assert st["backend"] == "disk"
        assert st["total_blocks"] == 0

        assert cli_main(base + ["sessions", "list"]) == 0
        assert json.loads(capsys.readouterr().out) == []

        assert cli_main(base + ["gc"]) == 0
        assert json.loads(capsys.readouterr().out)["deleted_blocks"] == 0

        assert cli_main(base + ["evict", "--max-bytes", "1024"]) == 0
        assert json.loads(capsys.readouterr().out)["deleted_blocks"] == 0
    finally:
        kv_srv.stop()
