"""Regression tests for concurrency, security, protocol, Valkey, retrieval,
CacheBlend, and vLLM adapter fixes.
"""

from __future__ import annotations

import base64
import json
import socket
import threading
import types
from pathlib import Path

import pytest

from sapwood.cacheblend import compute_reuse_plan
from sapwood.config import ClientConfig, ServerConfig
from sapwood.connector import KVResumeManager
from sapwood.protocol import KVCacheClient, recv_message, send_message
from sapwood.retrieval import assemble_window, recency_scorer
from sapwood.server import CacheServer, CacheService
from sapwood.storage import (
    BlockNotFoundError,
    BlockStore,
    SessionIndex,
    SessionNotFoundError,
    block_id_for,
    validate_block_id,
    validate_session_id,
)
from sapwood.valkey_backend import (
    KEY_PREFIX,
    ValkeyBlockStore,
    ValkeySessionIndex,
    _client_from_url,
)
from sapwood.valkey_client import ValkeyClient, ValkeyError
from sapwood.vllm_adapter import (
    SapwoodConnectorMetadata,
    SapwoodScheduler,
    SapwoodWorker,
    _compute_prefix_hashes,
    _read_server_config,
    _resolve_block_dim,
)

MODEL = "test-model"


def _start_server(tmp_path, *, max_connections: int = 256):
    store = BlockStore(tmp_path)
    sessions = SessionIndex(tmp_path)
    svc = CacheService(store, sessions)
    server = CacheServer(svc, host="127.0.0.1", port=0, max_connections=max_connections)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, store, sessions


# ---------------------------------------------------------------------------
# 1. Storage validation, concurrency & fast exists/size
# ---------------------------------------------------------------------------


class TestStorageSecurityAndConcurrency:
    @pytest.mark.parametrize("bad_id", ["", "../evil", "a/b", "a\\b", "*", "blk*", "blk?", "a..b"])
    def test_validate_block_id_rejects_unsafe_values(self, bad_id):
        with pytest.raises(BlockNotFoundError):
            validate_block_id(bad_id)

    @pytest.mark.parametrize("bad_sid", ["", "../evil", "foo/bar", "foo:bar", "a b", "a..b"])
    def test_validate_session_id_rejects_rather_than_stripping(self, bad_sid):
        with pytest.raises(SessionNotFoundError):
            validate_session_id(bad_sid)

    def test_exists_and_size_bytes_do_not_read_payload(self, tmp_path, monkeypatch):
        store = BlockStore(tmp_path)
        payload = b"X" * 4096
        store.store(
            block_id="blk_fast", model_id=MODEL, start_pos=0, kind="prefix",
            token_hash="h", token_count=16, payload=payload,
        )

        def fail_read_bytes(self):
            raise AssertionError("exists()/size_bytes() must not read .bin payload")

        monkeypatch.setattr(Path, "read_bytes", fail_read_bytes)
        assert store.exists("blk_fast", model_id=MODEL) is True
        assert store.exists("missing_blk", model_id=MODEL) is False
        assert store.size_bytes("blk_fast", model_id=MODEL) == len(payload)

    def test_load_missing_meta_raises_block_not_found(self, tmp_path):
        store = BlockStore(tmp_path)
        store.store(
            block_id="blk_half", model_id=MODEL, start_pos=0, kind="prefix",
            token_hash="h", token_count=16, payload=b"abc",
        )
        _, meta_path = store._block_paths(MODEL, "blk_half")
        meta_path.unlink()
        assert store.exists("blk_half", model_id=MODEL) is False
        with pytest.raises(BlockNotFoundError):
            store.load("blk_half", model_id=MODEL)

    def test_concurrent_session_append_no_lost_updates(self, tmp_path):
        idx = SessionIndex(tmp_path)
        s = idx.create(MODEL, session_id="concurrent-sess")
        sid = s["session_id"]
        n_threads = 20
        errors: list[Exception] = []

        def worker(i: int):
            try:
                idx.append_block(sid, {
                    "block_id": f"blk_{i:02d}",
                    "start_pos": i * 16,
                    "token_count": 16,
                    "kind": "prefix",
                })
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        final = idx.get(sid)
        assert len(final["blocks"]) == n_threads
        assert final["total_tokens"] == n_threads * 16

    def test_concurrent_block_store_same_id_no_tmp_collision(self, tmp_path):
        store = BlockStore(tmp_path)
        errors: list[Exception] = []

        def writer(i: int):
            try:
                for _ in range(10):
                    store.store(
                        block_id="shared_blk", model_id=MODEL, start_pos=0, kind="prefix",
                        token_hash="h", token_count=16, payload=f"data-{i}".encode(),
                    )
                    store.load("shared_blk", model_id=MODEL)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        assert list((tmp_path / "blocks").rglob("*.tmp.*")) == []


# ---------------------------------------------------------------------------
# 2. Protocol, Server & Connector fixes
# ---------------------------------------------------------------------------


class TestProtocolServerAndConnector:
    def test_recv_message_rejects_non_dict_header(self):
        a, b = socket.socketpair()
        try:
            body = b"[1, 2, 3]"
            a.sendall(len(body).to_bytes(4, "big") + body + (0).to_bytes(4, "big"))
            with pytest.raises(ValueError, match="JSON object"):
                recv_message(b)
        finally:
            a.close()
            b.close()

    def test_client_resets_socket_on_error_and_recovers(self, tmp_path):
        server, _, _ = _start_server(tmp_path)
        try:
            client = KVCacheClient("127.0.0.1", server.port, timeout=2.0)
            assert client.ping() is True
            # Force a mid-flight failure by closing the underlying socket silently
            client._sock.close()
            with pytest.raises(OSError):
                client.ping()
            # Client must have dropped the broken socket so next call reconnects
            assert client._sock is None
            assert client.ping() is True
            client.close()
        finally:
            server.stop()

    def test_ensure_session_creates_missing_and_returns_existing(self, tmp_path):
        server, _, _ = _start_server(tmp_path)
        try:
            with KVCacheClient("127.0.0.1", server.port, timeout=5.0) as client:
                mgr = KVResumeManager(client)
                created = mgr.ensure_session("my-session-1", MODEL, title="first")
                assert created["session_id"] == "my-session-1"
                assert created["title"] == "first"

                fetched = mgr.ensure_session("my-session-1", MODEL, title="second")
                assert fetched["session_id"] == "my-session-1"
                assert fetched["title"] == "first"

                assert mgr.session_summary("does-not-exist") == {}
        finally:
            server.stop()

    def test_create_session_duplicate_raises(self, tmp_path):
        server, _, _ = _start_server(tmp_path)
        try:
            with KVCacheClient("127.0.0.1", server.port, timeout=5.0) as client:
                client.create_session(MODEL, session_id="dup-1")
                with pytest.raises(RuntimeError, match="already exists"):
                    client.create_session(MODEL, session_id="dup-1")
        finally:
            server.stop()

    def test_connector_avoids_duplicate_get_session_rpcs(self, tmp_path):
        server, _, _ = _start_server(tmp_path)
        try:
            with KVCacheClient("127.0.0.1", server.port, timeout=5.0) as client:
                sid = client.create_session(MODEL)["session_id"]
                bid = block_id_for(MODEL, 0, "h0", "prefix")
                client.store_block(
                    block_id=bid, model_id=MODEL, start_pos=0, kind="prefix",
                    token_hash="h0", token_count=4, session_id=sid,
                    payload=b"kv", tokens=[1, 2, 3, 4],
                )
                calls = 0
                orig_get = client.get_session

                def counting_get(s):
                    nonlocal calls
                    calls += 1
                    return orig_get(s)

                client.get_session = counting_get
                mgr = KVResumeManager(client)

                mgr.assemble_window_with_reuse(sid, query_tokens=[1, 2])
                assert calls == 1

                calls = 0
                mgr.resume_session(sid, query_tokens=[1, 2])
                assert calls == 1

                calls = 0
                mgr.missing_blocks(sid, query_tokens=[1, 2])
                assert calls == 1
        finally:
            server.stop()

    def test_server_reaps_threads_and_blocks_path_traversal(self, tmp_path):
        server, _, _ = _start_server(tmp_path)
        try:
            for _ in range(5):
                with KVCacheClient("127.0.0.1", server.port, timeout=5.0) as client:
                    assert client.ping() is True
                    assert client.exists_block("../../etc/passwd", MODEL) is False
                    assert client.delete_block("../../etc/passwd", MODEL) is False
                    meta, payload = client.load_block("../../etc/passwd", MODEL)
                    assert meta == {} and payload == b""
                    # Missing model_id / start_pos returns clean error status
                    resp, _ = client._request({"type": "store_block", "block_id": "abc"})
                    assert resp["status"] == "error"
            # Give daemon threads a brief moment to finish their finally blocks
            import time
            deadline = time.monotonic() + 2.0
            while server._threads and time.monotonic() < deadline:
                time.sleep(0.01)
            assert len(server._threads) == 0
            assert server._connections == 0
        finally:
            server.stop()


# ---------------------------------------------------------------------------
# 3. Valkey backend & client fixes
# ---------------------------------------------------------------------------


class BinaryFakeValkeyClient:
    """Fake Valkey client supporting scan() and binary get_bytes()."""

    def __init__(self):
        self._data: dict[str, str | bytes] = {}
        self.scan_calls = 0
        self.keys_calls = 0
        self.get_calls = 0

    def _match(self, pattern: str) -> list[str]:
        import re
        parts = pattern.split("*")
        regex = "^" + ".*".join(re.escape(p) for p in parts) + "$"
        return [k for k in self._data if re.fullmatch(regex, k)]

    def set(self, key: str, value: str | bytes, nx: bool = False) -> bool:
        if nx and key in self._data:
            return False
        self._data[key] = value
        return True

    def get(self, key: str) -> str | None:
        self.get_calls += 1
        v = self._data.get(key)
        return v.decode("utf-8") if isinstance(v, bytes) else v

    def get_bytes(self, key: str) -> bytes | None:
        self.get_calls += 1
        v = self._data.get(key)
        if v is None:
            return None
        return v if isinstance(v, bytes) else v.encode("utf-8")

    def delete(self, *keys: str) -> int:
        n = 0
        for k in keys:
            if k in self._data:
                del self._data[k]
                n += 1
        return n

    def exists(self, *keys: str) -> int:
        return sum(1 for k in keys if k in self._data)

    def keys(self, pattern: str) -> list[str]:
        self.keys_calls += 1
        return self._match(pattern)

    def scan(self, pattern: str, count: int = 1000) -> list[str]:
        self.scan_calls += 1
        return self._match(pattern)


class TestValkeyFixes:
    def test_valkey_blocks_glob_injection_on_delete(self):
        fake = BinaryFakeValkeyClient()
        store = ValkeyBlockStore(fake)
        store.store(
            block_id="blk1", model_id=MODEL, start_pos=0, kind="prefix",
            token_hash="h", token_count=16, payload=b"\x00\xff\x01\xfe",
        )
        assert store.delete("*", model_id=None) is False
        assert store.exists("blk1", model_id=MODEL) is True

    def test_valkey_binary_v2_and_legacy_v1_roundtrip_and_fast_exists(self):
        fake = BinaryFakeValkeyClient()
        store = ValkeyBlockStore(fake)
        raw_bytes = bytes(range(256))
        store.store(
            block_id="binblk", model_id=MODEL, start_pos=0, kind="prefix",
            token_hash="h", token_count=16, payload=raw_bytes, tokens=[1, 2],
        )
        # Stored as compact SWB2 binary frame (not base64)
        stored_val = fake._data[f"{KEY_PREFIX}blk:{MODEL}:binblk"]
        assert isinstance(stored_val, bytes) and stored_val.startswith(b"SWB2")

        # exists() must NOT call get / get_bytes
        fake.get_calls = 0
        assert store.exists("binblk", model_id=MODEL) is True
        assert fake.get_calls == 0

        # load() decodes binary v2 cleanly
        meta, payload = store.load("binblk", model_id=MODEL)
        assert payload == raw_bytes
        assert meta["tokens"] == [1, 2]

        # Legacy v1 JSON+base64 key is still decoded transparently
        legacy_doc = json.dumps({
            "v": 1,
            "meta": {"block_id": "oldblk", "model_id": MODEL, "size_bytes": 3},
            "payload": base64.b64encode(b"abc").decode("ascii"),
        })
        fake._data[f"{KEY_PREFIX}blk:{MODEL}:oldblk"] = legacy_doc
        meta_old, payload_old = store.load("oldblk", model_id=MODEL)
        assert payload_old == b"abc"
        assert meta_old["block_id"] == "oldblk"

    def test_valkey_prefers_scan_over_keys(self):
        fake = BinaryFakeValkeyClient()
        idx = ValkeySessionIndex(fake)
        idx.create(MODEL, session_id="s1")
        sessions = idx.list(MODEL)
        assert len(sessions) == 1
        assert fake.scan_calls == 1
        assert fake.keys_calls == 0

    def test_valkey_url_parsing(self):
        c = _client_from_url("rediss://alice:secret@valkey.internal:6380/2")
        assert c.host == "valkey.internal"
        assert c.port == 6380
        assert c.username == "alice"
        assert c.password == "secret"
        assert c.db == 2
        assert c.use_tls is True

        with pytest.raises(ValueError, match="scheme"):
            _client_from_url("http://127.0.0.1:6379/0")
        with pytest.raises(ValueError, match="db index"):
            _client_from_url("redis://127.0.0.1:6379/notanint")

    def test_valkey_client_closes_socket_on_timeout_mid_bulk(self):
        s1, s2 = socket.socketpair()
        try:
            client = ValkeyClient.__new__(ValkeyClient)
            client.host = "127.0.0.1"
            client.port = 0
            client.timeout = 0.05
            client._sock = s1
            client._buf = bytearray()
            s1.settimeout(0.05)
            # Send header promising 100 bytes, but never send the body -> timeout
            s2.sendall(b"$100\r\nhello")
            with pytest.raises(ValkeyError, match="read failed"):
                client._read_reply()
            assert client._sock is None
            assert client._buf == bytearray()
        finally:
            s1.close()
            s2.close()


# ---------------------------------------------------------------------------
# 4. Retrieval, CacheBlend & Config fixes
# ---------------------------------------------------------------------------


class TestRetrievalCacheBlendAndConfig:
    def test_assemble_window_handles_generator_query_tokens(self):
        session = {
            "blocks": [
                {"block_id": "b0", "start_pos": 0, "token_count": 4, "tokens": [10, 11]},
                {"block_id": "b1", "start_pos": 4, "token_count": 4, "tokens": [1, 2, 3]},
                {"block_id": "b2", "start_pos": 8, "token_count": 4, "tokens": [99, 98]},
            ]
        }
        gen = (t for t in [1, 2, 3])
        selected = assemble_window(session, gen, max_blocks=1, weights=(1.0, 0.0))
        assert [b["block_id"] for b in selected] == ["b1"]

    def test_recency_scorer_uses_anchor_pos(self):
        s = recency_scorer(anchor_pos=100)
        assert s({"start_pos": 100}) == 0.0
        assert s({"start_pos": 150}) == 50.0

    def test_cacheblend_continues_past_oversized_block_and_supports_cumulative(self):
        # Variable-size blocks: b1 (gap 100, 32 tok), b2 (gap 50, 32 tok), b3 (gap 20, 8 tok)
        # Total = 88 tok, budget 0.5 -> 44 tok. b1 (32 tok) chosen; b2 (32+32=64>44) skipped;
        # b3 (32+8=40<=44) MUST still be included!
        blocks = [
            {"block_id": "b0", "start_pos": 0, "token_count": 16},
            {"block_id": "b1", "start_pos": 116, "token_count": 32},
            {"block_id": "b2", "start_pos": 198, "token_count": 32},
            {"block_id": "b3", "start_pos": 250, "token_count": 8},
        ]
        plan = compute_reuse_plan(blocks, recompute_fraction=0.5)
        assert {b["block_id"] for b in plan.recompute} == {"b1", "b3"}

        # Cumulative staleness: gap before b1 propagates to contiguous b2
        contig_after_gap = [
            {"block_id": "b0", "start_pos": 0, "token_count": 16},
            {"block_id": "b1", "start_pos": 64, "token_count": 16},
            {"block_id": "b2", "start_pos": 80, "token_count": 16},
        ]
        cum_plan = compute_reuse_plan(contig_after_gap, recompute_fraction=0.9, cumulative=True)
        assert cum_plan.staleness["b1"] == 48.0
        assert cum_plan.staleness["b2"] == 48.0
        assert {b["block_id"] for b in cum_plan.recompute} == {"b1", "b2"}

    def test_config_validation(self):
        with pytest.raises(ValueError):
            ServerConfig(port=70000)
        with pytest.raises(ValueError):
            ServerConfig(backend="unknown")
        with pytest.raises(ValueError):
            ClientConfig(recompute_fraction=1.5)
        with pytest.raises(ValueError):
            ClientConfig(timeout=0)


# ---------------------------------------------------------------------------
# 5. vLLM Adapter fixes
# ---------------------------------------------------------------------------


class TestVllmAdapterFixes:
    def test_resolve_block_dim_supports_flashattn_5d_and_single_axis(self):
        # 5D FlashAttention layout: (2, num_blocks, block_size, num_kv_heads, head_size)
        assert _resolve_block_dim((2, 128, 16, 8, 128)) == (1, 128)
        assert _resolve_block_dim((2, 128, 16, 8, 128), expected_num_blocks=128) == (1, 128)
        # Single-axis / MLA / 3D test layout: (num_blocks, ...)
        assert _resolve_block_dim((2, 4, 8)) == (0, 2)
        assert _resolve_block_dim((64, 2, 16, 8, 128), expected_num_blocks=64) == (0, 64)

    def test_read_server_config_encodes_tp_shard_only_when_tp_gt_1(self):
        cfg_tp1 = types.SimpleNamespace(
            kv_transfer_config=types.SimpleNamespace(
                kv_connector_extra_config={"model_id": MODEL, "kind": "kv"}
            ),
            parallel_config=types.SimpleNamespace(tensor_parallel_size=1, rank=0),
        )
        assert _read_server_config(cfg_tp1)["kind"] == "kv"

        cfg_tp4 = types.SimpleNamespace(
            kv_transfer_config=types.SimpleNamespace(
                kv_connector_extra_config={"model_id": MODEL, "kind": "kv"}
            ),
            parallel_config=types.SimpleNamespace(tensor_parallel_size=4, rank=2),
        )
        assert _read_server_config(cfg_tp4)["kind"] == "kv:tp2of4"

    def test_scheduler_verifies_existence_tokens_and_cleans_up(self, tmp_path):
        server, store, _ = _start_server(tmp_path)
        try:
            server_config = {
                "host": "127.0.0.1", "port": server.port,
                "timeout": 5.0, "model_id": MODEL, "kind": "kv",
            }
            kv_cfg = types.SimpleNamespace(
                kv_cache_groups=[
                    types.SimpleNamespace(
                        kv_cache_spec=types.SimpleNamespace(block_size=4),
                        layer_names=["layer.0"],
                    )
                ]
            )
            sched = SapwoodScheduler(types.SimpleNamespace(), kv_cfg, server_config)
            req = types.SimpleNamespace(
                request_id="req-v",
                num_computed_tokens=0,
                num_tokens=8,
                prompt_token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
                kv_transfer_params={"session_id": "sess-v"},
                skip_reading_external_kv=False,
            )
            sched.on_new_request(req)

            # Store blocks out of order with token IDs
            b1 = block_id_for(MODEL, 4, "h1", "kv")
            b0 = block_id_for(MODEL, 0, "h0", "kv")
            sched._client.store_block(
                block_id=b1, model_id=MODEL, start_pos=4, kind="kv",
                token_hash="h1", token_count=4, session_id="sess-v",
                payload=b"p1", tokens=[5, 6, 7, 8],
            )
            sched._client.store_block(
                block_id=b0, model_id=MODEL, start_pos=0, kind="kv",
                token_hash="h0", token_count=4, session_id="sess-v",
                payload=b"p0", tokens=[1, 2, 3, 4],
            )

            # Out-of-order session blocks still match full 8-token prefix
            assert sched.get_num_new_matched_tokens(req, 0) == (8, False)

            # Token mismatch on block 1 -> only block 0 (4 tokens) matches
            req_diff = types.SimpleNamespace(
                request_id="req-v2",
                num_computed_tokens=0,
                num_tokens=8,
                prompt_token_ids=[1, 2, 3, 4, 99, 99, 99, 99],
                kv_transfer_params={"session_id": "sess-v"},
                skip_reading_external_kv=False,
            )
            assert sched.get_num_new_matched_tokens(req_diff, 0) == (4, False)

            # Evicting block 0 from the store stops matching immediately
            store.delete(b0, MODEL)
            assert sched.get_num_new_matched_tokens(req, 0) == (0, False)

            # update_state_after_alloc skips re-storing blocks planned for load
            sched._client.store_block(
                block_id=b0, model_id=MODEL, start_pos=0, kind="kv",
                token_hash="h0", token_count=4, session_id="sess-v",
                payload=b"p0", tokens=[1, 2, 3, 4],
            )
            fake_blocks = types.SimpleNamespace(
                blocks=([
                    types.SimpleNamespace(block_id=1, block_hash="h0", is_null=False),
                    types.SimpleNamespace(block_id=2, block_hash="h1", is_null=False),
                ],)
            )
            sched.update_state_after_alloc(req, fake_blocks, num_external_tokens=4)
            meta = sched.build_connector_meta(None)
            assert [p.logical_block_id for p in meta.load_plan] == [b0]
            expected_b1 = block_id_for(
                MODEL, 4, _compute_prefix_hashes([1, 2, 3, 4, 5, 6, 7, 8], 4)[1], "kv"
            )
            assert [p.logical_block_id for p in meta.store_plan] == [expected_b1]
            assert meta.store_plan[0].session_id == "sess-v"
            assert meta.store_plan[0].tokens == [5, 6, 7, 8]

            # request_finished cleans up per-request state
            sched.request_finished(req, [])
            assert "req-v" not in sched._sessions
            assert "req-v" not in sched._stored_ids
            sched.shutdown()
        finally:
            server.stop()

    def test_worker_survives_unreachable_server(self):
        # Connect to a closed port: worker must log and continue, never crash vLLM
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        closed_port = s.getsockname()[1]
        s.close()

        server_config = {
            "host": "127.0.0.1", "port": closed_port,
            "timeout": 0.5, "model_id": MODEL, "kind": "kv",
        }
        kv_cfg = types.SimpleNamespace(kv_cache_groups=[])
        worker = SapwoodWorker(types.SimpleNamespace(), kv_cfg, server_config)
        worker.kv_caches = {}
        worker.set_metadata(SapwoodConnectorMetadata(
            store_plan=[
                types.SimpleNamespace(
                    req_id="r", logical_block_id=block_id_for(MODEL, 0, "h", "kv"),
                    start_pos=0, token_hash="h", token_count=16, kind="kv",
                    gpu_block_ids={0: 1}, session_id=None, tokens=None,
                )
            ],
            load_plan=[
                types.SimpleNamespace(
                    req_id="r", logical_block_id=block_id_for(MODEL, 0, "h", "kv"),
                    start_pos=0, token_count=16, gpu_block_ids={0: 1},
                )
            ],
        ))
        worker._store_buffers[block_id_for(MODEL, 0, "h", "kv")] = {"layer.0": b"abc"}
        # Neither load nor save should raise
        worker.start_load_kv(None)
        worker.wait_for_save()
        worker.shutdown()
