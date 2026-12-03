"""Tests for batch protocol verbs, CRC32 integrity, orphan GC, LRU/TTL eviction,
and stdlib BM25/IDF lexical retrieval.
"""

from __future__ import annotations

import os
import socket
import threading
import time
import types

import pytest

import sapwood.protocol as protocol_mod
import sapwood.server as server_mod
from sapwood.config import ClientConfig, ServerConfig
from sapwood.connector import KVResumeManager
from sapwood.protocol import KVCacheClient
from sapwood.retrieval import assemble_window, bm25_score, bm25_scorer, compute_idf
from sapwood.server import CacheServer, CacheService
from sapwood.storage import (
    BlockCorruptedError,
    BlockStore,
    SessionIndex,
    block_id_for,
    gc_orphans,
)
from sapwood.valkey_backend import KEY_PREFIX, ValkeyBlockStore, ValkeySessionIndex
from sapwood.valkey_client import ValkeyClient
from sapwood.vllm_adapter import SapwoodScheduler

MODEL = "test-model"


def _start_server(tmp_path, *, max_cache_bytes=None, block_ttl_seconds=None):
    store = BlockStore(tmp_path)
    sessions = SessionIndex(tmp_path)
    svc = CacheService(
        store,
        sessions,
        max_cache_bytes=max_cache_bytes,
        block_ttl_seconds=block_ttl_seconds,
    )
    server = CacheServer(svc, host="127.0.0.1", port=0)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, store, sessions


# ---------------------------------------------------------------------------
# 1. Batch protocol verbs (exists_blocks, load_blocks)
# ---------------------------------------------------------------------------


class TestBatchProtocol:
    def test_exists_blocks_and_load_blocks_single_rtt(self, tmp_path):
        server, _, _ = _start_server(tmp_path)
        try:
            with KVCacheClient("127.0.0.1", server.port, timeout=5.0) as client:
                sid = client.create_session(MODEL)["session_id"]
                ids = []
                for i in range(4):
                    bid = block_id_for(MODEL, i * 16, f"h{i}", "prefix")
                    ids.append(bid)
                    client.store_block(
                        block_id=bid, model_id=MODEL, start_pos=i * 16, kind="prefix",
                        token_hash=f"h{i}", token_count=16, session_id=sid,
                        payload=f"kv-block-{i}".encode(), tokens=[i, i + 10],
                    )

                missing_id = block_id_for(MODEL, 999, "missing", "prefix")
                presence = client.exists_blocks(ids + [missing_id, "../bad"], MODEL)
                for bid in ids:
                    assert presence[bid] is True
                assert presence[missing_id] is False
                assert presence["../bad"] is False

                loaded = client.load_blocks([ids[2], missing_id, ids[0]], MODEL)
                assert list(loaded.keys()) == [ids[2], ids[0]]
                assert loaded[ids[2]][1] == b"kv-block-2"
                assert loaded[ids[2]][0]["tokens"] == [2, 12]
                assert loaded[ids[0]][1] == b"kv-block-0"
        finally:
            server.stop()

    def test_load_blocks_auto_chunks_on_payload_limit(self, tmp_path, monkeypatch):
        # Force a tiny MAX_PAYLOAD_BYTES on the server so a 3-block batch must
        # transparently split across multiple frames via deferred entries.
        monkeypatch.setattr(server_mod, "MAX_PAYLOAD_BYTES", 25)
        server, _, _ = _start_server(tmp_path)
        try:
            with KVCacheClient("127.0.0.1", server.port, timeout=5.0) as client:
                ids = []
                for i in range(3):
                    bid = block_id_for(MODEL, i * 16, f"chunk{i}", "prefix")
                    ids.append(bid)
                    client.store_block(
                        block_id=bid, model_id=MODEL, start_pos=i * 16, kind="prefix",
                        token_hash=f"chunk{i}", token_count=16, session_id=None,
                        payload=bytes([65 + i]) * 12,  # 12 bytes each; 2 fit (24<=25), 3rd deferred
                    )

                loaded = client.load_blocks(ids, MODEL)
                assert len(loaded) == 3
                assert loaded[ids[0]][1] == b"A" * 12
                assert loaded[ids[1]][1] == b"B" * 12
                assert loaded[ids[2]][1] == b"C" * 12
        finally:
            server.stop()

    def test_resume_manager_and_scheduler_use_batch_rpcs(self, tmp_path):
        server, store, _ = _start_server(tmp_path)
        try:
            with KVCacheClient("127.0.0.1", server.port, timeout=5.0) as client:
                sid = client.create_session(MODEL)["session_id"]
                ids = []
                for i in range(4):
                    bid = block_id_for(MODEL, i * 16, f"b{i}", "kv")
                    ids.append(bid)
                    client.store_block(
                        block_id=bid, model_id=MODEL, start_pos=i * 16, kind="kv",
                        token_hash=f"b{i}", token_count=16, session_id=sid,
                        payload=f"payload-{i}".encode(), tokens=[i * 10 + 1, i * 10 + 2],
                    )

                # Count raw client._request calls during resume_session and missing_blocks
                req_types: list[str] = []
                orig_req = client._request

                def spy_req(header, payload=b""):
                    req_types.append(header["type"])
                    return orig_req(header, payload)

                client._request = spy_req
                mgr = KVResumeManager(client, ClientConfig(model_id=MODEL, max_hot_blocks=4))

                resumed = mgr.resume_session(sid)
                assert len(resumed) == 4
                assert req_types == ["session_get", "load_blocks"]

                # Delete one block and check missing_blocks uses single exists_blocks
                store.delete(ids[1], MODEL)
                req_types.clear()
                missing = mgr.missing_blocks(sid)
                assert [b["block_id"] for b in missing] == [ids[1]]
                assert req_types == ["session_get", "exists_blocks"]

            # Verify SapwoodScheduler.get_num_new_matched_tokens uses single exists_blocks
            kv_cfg = types.SimpleNamespace(
                kv_cache_groups=[
                    types.SimpleNamespace(
                        kv_cache_spec=types.SimpleNamespace(block_size=16),
                        layer_names=["layer.0"],
                    )
                ]
            )
            sched = SapwoodScheduler(
                types.SimpleNamespace(),
                kv_cfg,
                {"host": "127.0.0.1", "port": server.port, "timeout": 5.0, "model_id": MODEL, "kind": "kv"},
            )
            sched_reqs: list[str] = []
            orig_sched_req = sched._client._request

            def spy_sched_req(header, payload=b""):
                sched_reqs.append(header["type"])
                return orig_sched_req(header, payload)

            sched._client._request = spy_sched_req
            req = types.SimpleNamespace(
                request_id="r1",
                kv_transfer_params={"session_id": sid},
                skip_reading_external_kv=False,
            )
            # ids[1] was deleted, so contiguous prefix stops after ids[0] (16 tokens)
            matched, is_async = sched.get_num_new_matched_tokens(req, 0)
            assert matched == 16 and is_async is False
            assert sched_reqs == ["session_get", "exists_blocks"]
            sched.shutdown()
        finally:
            server.stop()

    def test_exists_blocks_auto_chunks_on_header_limit(self, tmp_path):
        # 1,500 SHA-256 block IDs exceed the 64 KiB MAX_HEADER_BYTES limit in a
        # single JSON frame (~100 KiB request / ~110 KiB response).
        server, _, _ = _start_server(tmp_path)
        try:
            with KVCacheClient("127.0.0.1", server.port, timeout=10.0) as client:
                ids = [block_id_for(MODEL, i * 16, f"hdr-{i}", "prefix") for i in range(1500)]
                present_indices = {0, 450, 900, 1499}
                for idx in present_indices:
                    client.store_block(
                        block_id=ids[idx],
                        model_id=MODEL,
                        start_pos=idx * 16,
                        kind="prefix",
                        token_hash=f"hdr-{idx}",
                        token_count=16,
                        session_id=None,
                        payload=b"ok",
                    )

                calls = 0
                orig_req = client._request

                def spy_req(header, payload=b""):
                    nonlocal calls
                    if header.get("type") == "exists_blocks":
                        calls += 1
                    return orig_req(header, payload)

                client._request = spy_req
                presence = client.exists_blocks(ids, MODEL)
                assert calls >= 2
                assert len(presence) == len(ids)
                for idx, bid in enumerate(ids):
                    assert presence[bid] is (idx in present_indices)
        finally:
            server.stop()

    def test_load_blocks_auto_chunks_on_header_limit(self, tmp_path, monkeypatch):
        # Force a small MAX_HEADER_BYTES on both client and server so that both
        # the request batching and the server's loaded_blocks response metadata
        # (including tokens) must auto-chunk across multiple frames.
        monkeypatch.setattr(protocol_mod, "MAX_HEADER_BYTES", 1024)
        monkeypatch.setattr(server_mod, "MAX_HEADER_BYTES", 1024)
        server, _, _ = _start_server(tmp_path)
        try:
            with KVCacheClient("127.0.0.1", server.port, timeout=10.0) as client:
                ids = []
                for i in range(20):
                    bid = block_id_for(MODEL, i * 16, f"lhdr-{i}", "prefix")
                    ids.append(bid)
                    client.store_block(
                        block_id=bid,
                        model_id=MODEL,
                        start_pos=i * 16,
                        kind="prefix",
                        token_hash=f"lhdr-{i}",
                        token_count=16,
                        session_id=None,
                        payload=f"payload-{i:02d}".encode(),
                        tokens=list(range(i * 16, (i + 1) * 16)),
                    )

                calls = 0
                orig_req = client._request

                def spy_req(header, payload=b""):
                    nonlocal calls
                    if header.get("type") == "load_blocks":
                        calls += 1
                    return orig_req(header, payload)

                client._request = spy_req
                loaded = client.load_blocks(ids, MODEL)
                assert calls >= 4
                assert list(loaded.keys()) == ids
                for i, bid in enumerate(ids):
                    meta, blob = loaded[bid]
                    assert blob == f"payload-{i:02d}".encode()
                    assert meta["tokens"] == list(range(i * 16, (i + 1) * 16))
        finally:
            server.stop()

    def test_scheduler_long_prompt_tp4_no_header_overflow_and_short_circuits(self, tmp_path):
        # Regression for EngineCore ValueError("header too large"):
        # TP=4 with a 5,000-token prompt (312 blocks * 4 shards = 1,248 IDs > 64 KiB).
        from sapwood.vllm_adapter import _compute_prefix_hashes

        server, _, _ = _start_server(tmp_path)
        try:
            kv_cfg = types.SimpleNamespace(
                kv_cache_groups=[
                    types.SimpleNamespace(
                        kv_cache_spec=types.SimpleNamespace(block_size=16),
                        layer_names=["layer.0"],
                    )
                ]
            )
            sched = SapwoodScheduler(
                types.SimpleNamespace(parallel_config=types.SimpleNamespace(tensor_parallel_size=4)),
                kv_cfg,
                {
                    "host": "127.0.0.1",
                    "port": server.port,
                    "timeout": 10.0,
                    "model_id": MODEL,
                    "kind": "kv",
                    "tp_size": 4,
                },
            )
            try:
                prompt_tokens = list(range(5000))
                req = types.SimpleNamespace(
                    request_id="long-pi-req",
                    prompt_token_ids=prompt_tokens,
                    kv_transfer_params=None,
                    skip_reading_external_kv=False,
                )

                exists_calls = 0
                orig_req = sched._client._request

                def spy_req(header, payload=b""):
                    nonlocal exists_calls
                    if header.get("type") == "exists_blocks":
                        exists_calls += 1
                    return orig_req(header, payload)

                sched._client._request = spy_req

                # 1) Cache miss must not overflow header and should short-circuit on window 1.
                matched, is_async = sched.get_num_new_matched_tokens(req, 0)
                assert matched == 0 and is_async is False
                assert exists_calls == 1

                # 2) Store 200 blocks (3,200 tokens) across all 4 TP shards (>1 window).
                hashes = _compute_prefix_hashes(prompt_tokens, 16)
                with KVCacheClient("127.0.0.1", server.port, timeout=10.0) as writer:
                    for ordinal in range(200):
                        th = hashes[ordinal]
                        for r in range(4):
                            kind = f"kv:tp{r}of4"
                            bid = block_id_for(MODEL, ordinal * 16, th, kind)
                            writer.store_block(
                                block_id=bid,
                                model_id=MODEL,
                                start_pos=ordinal * 16,
                                kind=kind,
                                token_hash=th,
                                token_count=16,
                                session_id=None,
                                payload=b"x",
                            )

                exists_calls = 0
                matched, is_async = sched.get_num_new_matched_tokens(req, 0)
                assert matched == 200 * 16 and is_async is False
                assert exists_calls == 2

                # 3) Even if the client raises ValueError, _batch_exists degrades to a miss.
                def boom(ids, model_id=None):
                    raise ValueError("header too large")

                sched._client.exists_blocks = boom
                assert sched._batch_exists(["a", "b"]) is None
            finally:
                sched.shutdown()
        finally:
            server.stop()


# ---------------------------------------------------------------------------
# 2. CRC32 Integrity, Orphan GC & LRU/TTL Eviction
# ---------------------------------------------------------------------------


class TestIntegrityGCAndEviction:
    def test_disk_crc32_detects_bitrot_and_server_fails_safe(self, tmp_path):
        server, store, _ = _start_server(tmp_path)
        try:
            bid = block_id_for(MODEL, 0, "crc", "prefix")
            with KVCacheClient("127.0.0.1", server.port, timeout=5.0) as client:
                resp = client.store_block(
                    block_id=bid, model_id=MODEL, start_pos=0, kind="prefix",
                    token_hash="crc", token_count=16, session_id=None,
                    payload=b"hello-kv-cache",
                )
                assert resp["status"] == "ok"
                assert "crc32" in resp

                # Corrupt one byte on disk
                bin_path, _ = store._block_paths(MODEL, bid)
                raw = bytearray(bin_path.read_bytes())
                raw[0] ^= 0xFF
                bin_path.write_bytes(bytes(raw))

                # Direct store.load raises BlockCorruptedError
                with pytest.raises(BlockCorruptedError):
                    store.load(bid, MODEL)

                # Over the network, server treats corrupted block as unavailable
                meta, payload = client.load_block(bid, MODEL)
                assert meta == {} and payload == b""

                batch = client.load_blocks([bid], MODEL)
                assert batch == {}
        finally:
            server.stop()

    def test_valkey_crc32_and_ttl_and_gc_orphans(self):
        class FakeTTLClient:
            def __init__(self):
                self._data = {}
                self.ttls = {}

            def set(self, key, value, nx=False, ex=None):
                if nx and key in self._data:
                    return False
                self._data[key] = value
                if ex is not None:
                    self.ttls[key] = ex
                return True

            def get(self, key):
                v = self._data.get(key)
                return v.decode("utf-8") if isinstance(v, bytes) else v

            def get_bytes(self, key):
                v = self._data.get(key)
                if v is None:
                    return None
                return v if isinstance(v, bytes) else v.encode("utf-8")

            def delete(self, *keys):
                n = 0
                for k in keys:
                    if k in self._data:
                        del self._data[k]
                        n += 1
                return n

            def exists(self, *keys):
                return sum(1 for k in keys if k in self._data)

            def scan(self, pattern, count=1000):
                import re
                regex = "^" + ".*".join(re.escape(p) for p in pattern.split("*")) + "$"
                return [k for k in self._data if re.fullmatch(regex, k)]

        fake = FakeTTLClient()
        store = ValkeyBlockStore(fake, ttl_seconds=300)
        sessions = ValkeySessionIndex(fake)

        s1 = sessions.create(MODEL, session_id="s1")
        store.store(
            block_id="live_blk", model_id=MODEL, start_pos=0, kind="prefix",
            token_hash="h1", token_count=16, payload=b"good-bytes",
        )
        store.store(
            block_id="orphan_blk", model_id=MODEL, start_pos=16, kind="prefix",
            token_hash="h2", token_count=16, payload=b"orphan-bytes",
        )
        sessions.append_block(s1["session_id"], {
            "block_id": "live_blk", "start_pos": 0, "token_count": 16, "kind": "prefix",
        })

        # TTL passed to Valkey set(..., ex=300)
        key_live = f"{KEY_PREFIX}blk:{MODEL}:live_blk"
        assert fake.ttls[key_live] == 300

        # Orphan GC removes orphan_blk and keeps live_blk
        stats = gc_orphans(store, sessions)
        assert stats["deleted_blocks"] == 1
        assert stats["retained_blocks"] == 1
        assert store.exists("live_blk", MODEL) is True
        assert store.exists("orphan_blk", MODEL) is False

        # Corrupting the stored binary payload raises BlockCorruptedError
        corrupt = bytearray(fake._data[key_live])
        corrupt[-1] ^= 0xFF
        fake._data[key_live] = bytes(corrupt)
        with pytest.raises(BlockCorruptedError):
            store.load("live_blk", MODEL)

    def test_valkey_client_set_ex_wire_format(self):
        s1, s2 = socket.socketpair()
        try:
            client = ValkeyClient.__new__(ValkeyClient)
            client.host = "127.0.0.1"
            client.port = 0
            client.timeout = 2.0
            client._sock = s1
            client._buf = bytearray()
            client._send(["SET", "k", "v", "EX", "60"])
            raw = s2.recv(4096)
            assert raw == b"*5\r\n$3\r\nSET\r\n$1\r\nk\r\n$1\r\nv\r\n$2\r\nEX\r\n$2\r\n60\r\n"
        finally:
            s1.close()
            s2.close()

    def test_disk_gc_orphans_and_lru_ttl_eviction(self, tmp_path):
        server, store, sessions = _start_server(tmp_path)
        try:
            with KVCacheClient("127.0.0.1", server.port, timeout=5.0) as client:
                s1 = client.create_session(MODEL, session_id="s1")["session_id"]
                s2 = client.create_session(MODEL, session_id="s2")["session_id"]

                b_shared = block_id_for(MODEL, 0, "shared", "prefix")
                b_s1_only = block_id_for(MODEL, 16, "s1only", "prefix")
                client.store_block(
                    block_id=b_shared, model_id=MODEL, start_pos=0, kind="prefix",
                    token_hash="shared", token_count=16, session_id=s1,
                    payload=b"A" * 100,
                )
                # Also attach b_shared to s2
                client.store_block(
                    block_id=b_shared, model_id=MODEL, start_pos=0, kind="prefix",
                    token_hash="shared", token_count=16, session_id=s2,
                    payload=b"A" * 100,
                )
                client.store_block(
                    block_id=b_s1_only, model_id=MODEL, start_pos=16, kind="prefix",
                    token_hash="s1only", token_count=16, session_id=s1,
                    payload=b"B" * 100,
                )

                # Delete s1 -> b_s1_only becomes orphaned; b_shared stays referenced by s2
                assert client.delete_session(s1) is True
                gc_stats = client.gc_orphans()
                assert gc_stats["deleted_blocks"] == 1
                assert gc_stats["freed_bytes"] == 100
                assert gc_stats["retained_blocks"] == 1
                assert client.exists_block(b_s1_only, MODEL) is False
                assert client.exists_block(b_shared, MODEL) is True

                # LRU eviction test: store 3 blocks, make b1 oldest, b2 middle, b3 newest,
                # then load b1 so b1 becomes most-recently-used -> b2 must be evicted first!
                b1 = block_id_for(MODEL, 100, "lru1", "prefix")
                b2 = block_id_for(MODEL, 116, "lru2", "prefix")
                b3 = block_id_for(MODEL, 132, "lru3", "prefix")
                for idx, bid in enumerate((b1, b2, b3)):
                    client.store_block(
                        block_id=bid, model_id=MODEL, start_pos=100 + idx * 16,
                        kind="prefix", token_hash=f"lru{idx + 1}", token_count=16,
                        session_id=None, payload=bytes([idx]) * 100,
                    )
                now = time.time()
                for bid, age in ((b_shared, 500), (b1, 300), (b2, 200), (b3, 100)):
                    p, _ = store._block_paths(MODEL, bid)
                    os.utime(p, (now - age, now - age))
                # Touch b1 by loading it (promotes its mtime to ~now)
                meta, _ = client.load_block(b1, MODEL)
                assert meta["block_id"] == b1

                # Evict down to 200 bytes while protecting b_shared (100B):
                # Remaining 200B budget can hold b_shared (protected, 100B) + b1 (newest, 100B).
                # b2 (age 200) and b3 (age 100) should be evicted.
                ev = client.evict(max_bytes=200, protected_ids=[b_shared])
                assert ev["deleted_blocks"] == 2
                assert ev["remaining_bytes"] == 200
                assert client.exists_block(b_shared, MODEL) is True
                assert client.exists_block(b1, MODEL) is True
                assert client.exists_block(b2, MODEL) is False
                assert client.exists_block(b3, MODEL) is False
        finally:
            server.stop()

    def test_server_auto_evicts_on_store_when_quota_configured(self, tmp_path):
        server, store, _ = _start_server(tmp_path, max_cache_bytes=150)
        try:
            with KVCacheClient("127.0.0.1", server.port, timeout=5.0) as client:
                b0 = block_id_for(MODEL, 0, "q0", "prefix")
                b1 = block_id_for(MODEL, 16, "q1", "prefix")
                client.store_block(
                    block_id=b0, model_id=MODEL, start_pos=0, kind="prefix",
                    token_hash="q0", token_count=16, session_id=None,
                    payload=b"X" * 100,
                )
                # Ensure b0 has an older mtime than b1
                p0, _ = store._block_paths(MODEL, b0)
                os.utime(p0, (time.time() - 10, time.time() - 10))
                client.store_block(
                    block_id=b1, model_id=MODEL, start_pos=16, kind="prefix",
                    token_hash="q1", token_count=16, session_id=None,
                    payload=b"Y" * 100,
                )
                # Quota is 150B, so b0 was auto-evicted while newly stored b1 survives
                assert client.exists_block(b0, MODEL) is False
                assert client.exists_block(b1, MODEL) is True
        finally:
            server.stop()


# ---------------------------------------------------------------------------
# 3. BM25 / IDF lexical retrieval
# ---------------------------------------------------------------------------


class TestBM25Retrieval:
    def test_idf_downweights_ubiquitous_stopwords(self):
        blocks = [
            {"block_id": f"b{i}", "tokens": [1, 2, 3, 100 + i]}
            for i in range(10)
        ]
        idf = compute_idf(blocks)
        # Tokens 1, 2, 3 appear in all 10 blocks -> very low IDF
        # Token 100 appears in only 1 block -> much higher IDF
        assert idf[100] > idf[1] * 5

    def test_bm25_beats_jaccard_under_stopword_noise(self):
        # Stopwords [1, 2, 3] appear in every block.
        # Query asks about rare token 777 alongside stopwords [1, 2, 3, 777].
        # Block "rare_match" has [1, 2, 3, 777, 500, 501, 502, 503] (longer, older, matches 777).
        # Block "stopword_only" has [1, 2, 3] (short, recent, high Jaccard 3/4=0.75, ZERO rare match!).
        session = {
            "blocks": [
                {"block_id": "rare_match", "start_pos": 0, "token_count": 8,
                 "tokens": [1, 2, 3, 777, 500, 501, 502, 503]},
                {"block_id": "filler_1", "start_pos": 16, "token_count": 4,
                 "tokens": [1, 2, 3, 201]},
                {"block_id": "filler_2", "start_pos": 32, "token_count": 4,
                 "tokens": [1, 2, 3, 202]},
                {"block_id": "filler_3", "start_pos": 48, "token_count": 4,
                 "tokens": [1, 2, 3, 203]},
                {"block_id": "stopword_only", "start_pos": 64, "token_count": 3,
                 "tokens": [1, 2, 3]},
            ]
        }
        query = [1, 2, 3, 777]

        # Raw Jaccard gets fooled by the short stopword-only block (3/4 > 4/8)
        jaccard_pick = assemble_window(
            session, query, max_blocks=1, weights=(1.0, 0.0), relevance_mode="jaccard"
        )
        assert jaccard_pick[0]["block_id"] == "stopword_only"

        # BM25/IDF downweights ubiquitous tokens 1,2,3 and selects rare_match
        bm25_pick = assemble_window(
            session, query, max_blocks=1, weights=(1.0, 0.0), relevance_mode="bm25"
        )
        assert bm25_pick[0]["block_id"] == "rare_match"

        # Explicit bm25_scorer plug-in produces the exact same pick
        scorer = bm25_scorer(session, query, weights=(1.0, 0.0))
        assert scorer(session["blocks"][0]) > scorer(session["blocks"][-1])

    def test_connector_respects_client_config_bm25_mode(self, tmp_path):
        server, _, _ = _start_server(tmp_path)
        try:
            with KVCacheClient("127.0.0.1", server.port, timeout=5.0) as client:
                sid = client.create_session(MODEL)["session_id"]
                specs = [
                    (0, "rare", [1, 2, 3, 777, 500, 501, 502, 503], b"rare-kv"),
                    (16, "f1", [1, 2, 3, 201], b"f1-kv"),
                    (32, "f2", [1, 2, 3, 202], b"f2-kv"),
                    (48, "sw", [1, 2, 3], b"sw-kv"),
                ]
                for pos, tag, toks, payload in specs:
                    bid = block_id_for(MODEL, pos, tag, "prefix")
                    client.store_block(
                        block_id=bid, model_id=MODEL, start_pos=pos, kind="prefix",
                        token_hash=tag, token_count=len(toks), session_id=sid,
                        payload=payload, tokens=toks,
                    )
                cfg = ClientConfig(
                    model_id=MODEL,
                    max_hot_blocks=1,
                    relevance_weight=1.0,
                    recency_weight=0.0,
                    relevance_mode="bm25",
                )
                mgr = KVResumeManager(client, cfg)
                resumed = mgr.resume_session(sid, query_tokens=[1, 2, 3, 777])
                assert len(resumed) == 1
                assert resumed[0][1] == b"rare-kv"
        finally:
            server.stop()
