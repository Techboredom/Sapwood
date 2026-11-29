"""Tests for TP-sharded KV storage/loading and sessionless OpenAI prefix matching."""

from __future__ import annotations

import sys
import threading
import types

from sapwood.protocol import KVCacheClient
from sapwood.server import CacheServer, CacheService
from sapwood.storage import BlockStore, SessionIndex
from sapwood.vllm_adapter import (
    SapwoodScheduler,
    SapwoodWorker,
    _read_server_config,
)

MODEL = "Inkling-2-Mini"


def _start_server(tmp_path):
    store = BlockStore(tmp_path)
    sessions = SessionIndex(tmp_path)
    svc = CacheService(store, sessions)
    server = CacheServer(svc, host="127.0.0.1", port=0)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, store, sessions


class FakeBlock:
    def __init__(self, block_id, block_hash=None, is_null=False):
        self.block_id = block_id
        self.block_hash = block_hash
        self.is_null = is_null


class FakeHMAKVCacheConfig:
    def __init__(self, group_specs):
        self.kv_cache_groups = [
            types.SimpleNamespace(
                kv_cache_spec=types.SimpleNamespace(block_size=bs),
                layer_names=layers,
            )
            for bs, layers in group_specs
        ]


class FakeHMABlocks:
    def __init__(self, *group_lists):
        self.blocks = tuple(list(g) for g in group_lists)


def _req(req_id, tokens, session_id=None, num_computed=0):
    params = {"session_id": session_id} if session_id else {}
    return types.SimpleNamespace(
        request_id=req_id,
        num_computed_tokens=num_computed,
        num_tokens=len(tokens),
        prompt_token_ids=list(tokens),
        kv_transfer_params=params,
        skip_reading_external_kv=False,
    )


def test_tp4_shards_do_not_collide_and_require_all_ranks(tmp_path):
    """Under TP=4, each worker writes its own shard ID; scheduler requires all 4."""
    server, store, sessions = _start_server(tmp_path)
    try:
        kv_cfg = FakeHMAKVCacheConfig([(16, ["layer.0"])])
        sched_cfg = {
            "host": "127.0.0.1",
            "port": server.port,
            "timeout": 5.0,
            "model_id": MODEL,
            "base_kind": "kv",
            "kind": "kv:tp0of4",
            "tp_rank": 0,
            "tp_size": 4,
        }
        sched = SapwoodScheduler(types.SimpleNamespace(), kv_cfg, sched_cfg)

        workers = []
        for r in range(4):
            wcfg = dict(sched_cfg, tp_rank=r, kind=f"kv:tp{r}of4")
            workers.append(SapwoodWorker(types.SimpleNamespace(), kv_cfg, wcfg))

        # Turn 1: anonymous OpenAI request (no session_id), 33 tokens -> 2 full blocks
        prompt1 = list(range(33))
        r1 = _req("openai-turn-1", prompt1)
        sched.on_new_request(r1)
        # Must NOT spam throwaway sessions on the server
        assert sessions.list(MODEL) == []

        blocks1 = FakeHMABlocks([FakeBlock(1, "vllm-h0"), FakeBlock(2, "vllm-h1")])
        sched.update_state_after_alloc(r1, blocks1, num_external_tokens=0)
        meta1 = sched.build_connector_meta(None)
        assert len(meta1.store_plan) == 2

        # Each TP worker stores its own distinct KV shard payload
        shard_ids_by_rank: dict[int, list[str]] = {}
        for r, w in enumerate(workers):
            w.set_metadata(meta1)
            for entry in meta1.store_plan:
                w._store_buffers[entry.logical_block_id] = {
                    "layer.0": f"rank-{r}-pos-{entry.start_pos}".encode()
                }
            w.wait_for_save()
            shard_ids_by_rank[r] = [
                w._worker_block_id_and_kind(e)[0] for e in meta1.store_plan
            ]

        # All 4 ranks wrote to 8 completely distinct block IDs (4 ranks x 2 blocks)
        all_ids = [bid for ids in shard_ids_by_rank.values() for bid in ids]
        assert len(set(all_ids)) == 8

        # Verify each rank's payload was NOT overwritten by another rank
        with KVCacheClient("127.0.0.1", server.port, timeout=5.0) as client:
            for r in range(4):
                bid0 = shard_ids_by_rank[r][0]
                meta_b, payload_b = client.load_block(bid0, MODEL)
                assert meta_b["kind"] == f"kv:tp{r}of4"
                assert f"rank-{r}-pos-0".encode() in payload_b

        # Turn 2: brand-new random request_id, NO session_id, extended prompt
        prompt2 = prompt1 + list(range(100, 130))
        r2 = _req("openai-turn-2-random-uuid", prompt2)
        matched, is_async = sched.get_num_new_matched_tokens(r2, 0)
        assert matched == 32
        assert is_async is False

        # If ONE TP shard (rank 2, block 1) is evicted, block 1 cannot be reused
        store.delete(shard_ids_by_rank[2][1], MODEL)
        assert sched.get_num_new_matched_tokens(r2, 0) == (16, False)

        # If rank 2, block 0 is also evicted, match drops to 0
        store.delete(shard_ids_by_rank[2][0], MODEL)
        assert sched.get_num_new_matched_tokens(r2, 0) == (0, False)

        for w in workers:
            w.shutdown()
        sched.shutdown()
    finally:
        server.stop()


def test_sessionless_prefix_match_caps_at_last_token_and_stops_on_divergence(tmp_path):
    """Plain OpenAI requests match shared prefixes and leave >=1 token for logits."""
    server, _, _ = _start_server(tmp_path)
    try:
        kv_cfg = FakeHMAKVCacheConfig([(16, ["layer.global.0"]), (32, ["layer.local.0"])])
        cfg = {
            "host": "127.0.0.1",
            "port": server.port,
            "timeout": 5.0,
            "model_id": MODEL,
            "base_kind": "kv",
            "kind": "kv",
            "tp_rank": 0,
            "tp_size": 1,
        }
        sched = SapwoodScheduler(types.SimpleNamespace(), kv_cfg, cfg)
        worker = SapwoodWorker(types.SimpleNamespace(), kv_cfg, cfg)

        # Store 64 tokens across heterogeneous HMA groups (g0: 4x16, g1: 2x32)
        r1 = _req("req-a", list(range(65)))
        blocks1 = FakeHMABlocks(
            [FakeBlock(1), FakeBlock(2), FakeBlock(3), FakeBlock(4)],
            [FakeBlock(10), FakeBlock(11)],
        )
        sched.update_state_after_alloc(r1, blocks1, num_external_tokens=0)
        meta1 = sched.build_connector_meta(None)
        worker.set_metadata(meta1)
        for entry in meta1.store_plan:
            worker._store_buffers[entry.logical_block_id] = {"layer.global.0": b"data"}
        worker.wait_for_save()

        # 1) Longer prompt (80 tokens sharing first 64) -> matches all 64 tokens
        r_longer = _req("req-b", list(range(64)) + [999] * 16)
        assert sched.get_num_new_matched_tokens(r_longer, 0) == (64, False)

        # 2) Exact 64-token prompt -> must leave >=1 token uncomputed (lcm=32 -> 32)
        r_exact = _req("req-c", list(range(64)))
        assert sched.get_num_new_matched_tokens(r_exact, 0) == (32, False)

        # 3) Prompt diverging at token 40 -> only first 32 tokens (lcm=32) match
        r_div = _req("req-d", list(range(40)) + [888] * 30)
        assert sched.get_num_new_matched_tokens(r_div, 0) == (32, False)

        # 4) Completely different system prompt -> 0 tokens match
        r_other = _req("req-e", [500] * 65)
        assert sched.get_num_new_matched_tokens(r_other, 0) == (0, False)

        worker.shutdown()
        sched.shutdown()
    finally:
        server.stop()


def test_read_server_config_prefers_vllm_distributed_tp_rank():
    """Verify worker TP rank is read from vllm.distributed even when parallel_config.rank==0."""
    saved_vllm = sys.modules.get("vllm")
    saved_dist = sys.modules.get("vllm.distributed")
    try:
        sys.modules["vllm"] = types.ModuleType("vllm")
        dist_mod = types.ModuleType("vllm.distributed")
        dist_mod.get_tensor_model_parallel_rank = lambda: 3
        dist_mod.get_tensor_model_parallel_world_size = lambda: 4
        sys.modules["vllm.distributed"] = dist_mod

        vllm_cfg = types.SimpleNamespace(
            kv_transfer_config=types.SimpleNamespace(
                kv_connector_extra_config={"model_id": MODEL, "kind": "kv"}
            ),
            # Simulate vLLM V1 worker where parallel_config.rank is left at 0
            parallel_config=types.SimpleNamespace(tensor_parallel_size=4, rank=0),
        )
        cfg = _read_server_config(vllm_cfg)
        assert cfg["tp_rank"] == 3
        assert cfg["tp_size"] == 4
        assert cfg["base_kind"] == "kv"
        assert cfg["kind"] == "kv:tp3of4"
    finally:
        if saved_vllm is None:
            sys.modules.pop("vllm", None)
        else:
            sys.modules["vllm"] = saved_vllm
        if saved_dist is None:
            sys.modules.pop("vllm.distributed", None)
        else:
            sys.modules["vllm.distributed"] = saved_dist
