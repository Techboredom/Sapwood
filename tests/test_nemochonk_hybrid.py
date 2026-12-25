"""Tests for NemoChonk / Mistral 5 hybrid KV cache support in Sapwood.

Covers:
1. Multi-tensor tuple/list serialization (e.g. MambaSpec.split_states returning
   ``(conv_state, ssm_state)`` with mixed dtypes).
2. Atomic rejection on malformed / mismatched multi-tensor payloads.
3. ``SapwoodWorker.wait_for_save()`` fallback capturing layers that do not call
   ``save_kv_layer()`` (e.g. ``MistralGDPAttention`` and ``MistralIndexerCache``)
   directly from ``register_kv_caches()`` alongside layers that do.
4. ``SapwoodScheduler`` disabling external KV reuse when a ``MambaSpec`` group
   runs with ``mamba_cache_mode="none"`` while allowing ``"align"``.
"""

from __future__ import annotations

import struct
import threading
import types

import pytest

from sapwood.server import CacheServer, CacheService
from sapwood.storage import BlockStore, SessionIndex
from sapwood.vllm_adapter import (
    _MULTI_TENSOR_MAGIC,
    SapwoodScheduler,
    SapwoodWorker,
    _page_bytes,
    _write_page,
)


def _start_server(tmp_path):
    store = BlockStore(tmp_path)
    sessions = SessionIndex(tmp_path)
    svc = CacheService(store, sessions)
    server = CacheServer(svc, host="127.0.0.1", port=0)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server


class FakeBlock:
    def __init__(self, block_id, block_hash=None, is_null=False):
        self.block_id = block_id
        self.block_hash = block_hash
        self.is_null = is_null


class MambaSpec:
    """Minimal stand-in matching vLLM's MambaSpec name & split_states attr."""

    def __init__(self, block_size: int):
        self.block_size = block_size

    def split_states(self, cache):
        return cache


class _FakeKVCacheConfig:
    def __init__(self, groups, num_blocks=16):
        self.kv_cache_groups = groups
        self.num_blocks = num_blocks


class _FakeBlocks:
    def __init__(self, *group_lists):
        self.blocks = tuple(list(g) for g in group_lists)


def _req(req_id, tokens, num_computed=0):
    return types.SimpleNamespace(
        request_id=req_id,
        num_computed_tokens=num_computed,
        num_tokens=len(tokens),
        prompt_token_ids=list(tokens),
        kv_transfer_params={},
        skip_reading_external_kv=False,
    )


def _make_torch():
    return pytest.importorskip("torch")


def test_single_tensor_page_bytes_unchanged():
    torch = _make_torch()
    layer = torch.arange(32, dtype=torch.bfloat16).reshape(4, 8)
    raw = _page_bytes(layer, 2, expected_num_blocks=4)
    assert raw is not None
    assert not raw.startswith(_MULTI_TENSOR_MAGIC)
    assert len(raw) == 8 * 2  # raw bfloat16 bytes, no header

    dst = torch.zeros_like(layer)
    _write_page(dst, 2, raw, expected_num_blocks=4)
    assert torch.equal(dst[2], layer[2])


def test_multi_tensor_round_trip_mixed_dtypes():
    torch = _make_torch()
    conv = torch.arange(24, dtype=torch.bfloat16).reshape(4, 2, 3)
    ssm = torch.linspace(-1.0, 1.0, 48, dtype=torch.float32).reshape(4, 3, 4)

    payload = _page_bytes((conv, ssm), 3, expected_num_blocks=4)
    assert payload is not None
    assert payload.startswith(_MULTI_TENSOR_MAGIC)

    conv_dst = torch.zeros_like(conv)
    ssm_dst = torch.zeros_like(ssm)
    _write_page((conv_dst, ssm_dst), 3, payload, expected_num_blocks=4)
    assert torch.equal(conv_dst[3], conv[3])
    assert torch.equal(ssm_dst[3], ssm[3])
    assert conv_dst[:3].abs().sum() == 0
    assert ssm_dst[:3].abs().sum() == 0


def test_multi_tensor_rejects_bad_payloads_atomically():
    torch = _make_torch()
    conv = torch.ones((4, 2, 3), dtype=torch.bfloat16)
    ssm = torch.ones((4, 3, 4), dtype=torch.float32)
    good = _page_bytes((conv, ssm), 1, expected_num_blocks=4)
    assert good is not None

    # Bad magic
    cd, sd = torch.zeros_like(conv), torch.zeros_like(ssm)
    _write_page((cd, sd), 1, b"NOPE" + good[4:], expected_num_blocks=4)
    assert cd.sum() == 0 and sd.sum() == 0

    # Wrong count
    bad_count = _MULTI_TENSOR_MAGIC + struct.pack(">I", 1) + good[len(_MULTI_TENSOR_MAGIC) + 4:]
    _write_page((cd, sd), 1, bad_count, expected_num_blocks=4)
    assert cd.sum() == 0 and sd.sum() == 0

    # Truncated
    _write_page((cd, sd), 1, good[:-1], expected_num_blocks=4)
    assert cd.sum() == 0 and sd.sum() == 0

    # Trailing bytes
    _write_page((cd, sd), 1, good + b"\x00", expected_num_blocks=4)
    assert cd.sum() == 0 and sd.sum() == 0

    # Second part wrong length (first part MUST NOT be written!)
    other_ssm = torch.ones((4, 2, 2), dtype=torch.float32)
    bad_second = _page_bytes((conv, other_ssm), 1, expected_num_blocks=4)
    assert bad_second is not None
    _write_page((cd, sd), 1, bad_second, expected_num_blocks=4)
    assert cd.sum() == 0 and sd.sum() == 0


def test_worker_wait_for_save_captures_unregistered_callbacks_and_reloads(tmp_path):
    """Simulate Mistral 5: SparseMQA calls save_kv_layer(), while GDP (tuple)
    and Indexer (single tensor) do NOT call save_kv_layer()."""
    torch = _make_torch()
    server = _start_server(tmp_path)
    try:
        kv_cfg = _FakeKVCacheConfig(
            [
                types.SimpleNamespace(
                    kv_cache_spec=types.SimpleNamespace(block_size=16),
                    layer_names=["attn.sparse_mqa.0"],
                ),
                types.SimpleNamespace(
                    kv_cache_spec=types.SimpleNamespace(block_size=16),
                    layer_names=["attn.indexer.0.k_cache"],
                ),
                types.SimpleNamespace(
                    kv_cache_spec=MambaSpec(block_size=16),
                    layer_names=["attn.gdp.0"],
                ),
            ],
            num_blocks=8,
        )
        vllm_cfg = types.SimpleNamespace(
            cache_config=types.SimpleNamespace(mamba_cache_mode="align")
        )
        cfg = {
            "host": "127.0.0.1",
            "port": server.port,
            "timeout": 5.0,
            "model_id": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "base_kind": "kv",
            "kind": "kv",
            "tp_rank": 0,
            "tp_size": 1,
        }
        sched = SapwoodScheduler(vllm_cfg, kv_cfg, cfg)
        worker = SapwoodWorker(vllm_cfg, kv_cfg, cfg)

        mqa_src = torch.arange(64, dtype=torch.bfloat16).reshape(8, 2, 4)
        idx_src = torch.arange(32, dtype=torch.bfloat16).reshape(8, 2, 2)
        gdp_conv_src = torch.arange(48, dtype=torch.bfloat16).reshape(8, 2, 3)
        gdp_ssm_src = torch.linspace(-2.0, 2.0, 64, dtype=torch.float32).reshape(8, 2, 4)

        worker.register_kv_caches({
            "attn.sparse_mqa.0": mqa_src,
            "attn.indexer.0.k_cache": idx_src,
            "attn.gdp.0": (gdp_conv_src, gdp_ssm_src),
        })

        prompt = list(range(33))  # 2 full blocks (0..15, 16..31)
        r1 = _req("req-1", prompt)
        blocks = _FakeBlocks(
            [FakeBlock(1), FakeBlock(2)],
            [FakeBlock(1), FakeBlock(2)],
            [FakeBlock(1), FakeBlock(2)],
        )
        sched.update_state_after_alloc(r1, blocks, 0)
        meta1 = sched.build_connector_meta(None)
        assert len(meta1.store_plan) == 6  # 3 groups x 2 full blocks (per-group storage for Mamba)

        # Only SparseMQA invokes save_kv_layer(); GDP and Indexer do NOT.
        worker.set_metadata(meta1)
        worker.save_kv_layer("attn.sparse_mqa.0", mqa_src, None)
        worker.wait_for_save()

        # Reload into fresh zeroed buffers on a new request matching the prefix
        mqa_dst = torch.zeros_like(mqa_src)
        idx_dst = torch.zeros_like(idx_src)
        gdp_conv_dst = torch.zeros_like(gdp_conv_src)
        gdp_ssm_dst = torch.zeros_like(gdp_ssm_src)
        worker.register_kv_caches({
            "attn.sparse_mqa.0": mqa_dst,
            "attn.indexer.0.k_cache": idx_dst,
            "attn.gdp.0": (gdp_conv_dst, gdp_ssm_dst),
        })

        r2 = _req("req-2", prompt)
        matched, is_async = sched.get_num_new_matched_tokens(r2, 0)
        assert matched == 32
        assert is_async is False
        blocks2 = _FakeBlocks(
            [FakeBlock(4), FakeBlock(5)],
            [FakeBlock(4), FakeBlock(5)],
            [FakeBlock(4), FakeBlock(5)],
        )
        sched.update_state_after_alloc(r2, blocks2, matched)
        meta2 = sched.build_connector_meta(None)
        worker.set_metadata(meta2)
        worker.start_load_kv(None)

        assert torch.equal(mqa_dst[4], mqa_src[1])
        assert torch.equal(mqa_dst[5], mqa_src[2])
        assert torch.equal(idx_dst[4], idx_src[1])
        assert torch.equal(idx_dst[5], idx_src[2])
        assert torch.equal(gdp_conv_dst[4], gdp_conv_src[1])
        assert torch.equal(gdp_conv_dst[5], gdp_conv_src[2])
        assert torch.equal(gdp_ssm_dst[4], gdp_ssm_src[1])
        assert torch.equal(gdp_ssm_dst[5], gdp_ssm_src[2])
    finally:
        server.stop()


def test_scheduler_disables_reuse_when_mamba_cache_mode_is_none(tmp_path):
    server = _start_server(tmp_path)
    try:
        kv_cfg = _FakeKVCacheConfig(
            [
                types.SimpleNamespace(
                    kv_cache_spec=MambaSpec(block_size=16),
                    layer_names=["attn.gdp.0"],
                ),
            ],
            num_blocks=8,
        )
        vllm_cfg = types.SimpleNamespace(
            cache_config=types.SimpleNamespace(mamba_cache_mode="none")
        )
        cfg = {
            "host": "127.0.0.1",
            "port": server.port,
            "timeout": 5.0,
            "model_id": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "base_kind": "kv",
            "kind": "kv",
            "tp_rank": 0,
            "tp_size": 1,
        }
        sched = SapwoodScheduler(vllm_cfg, kv_cfg, cfg)
        assert sched._mamba_cache_disabled is True

        r1 = _req("req-none", list(range(33)))
        sched.update_state_after_alloc(r1, _FakeBlocks([FakeBlock(1), FakeBlock(2)]), 0)
        meta = sched.build_connector_meta(None)
        assert meta.store_plan == []
        matched, is_async = sched.get_num_new_matched_tokens(r1, 0)
        assert matched == 0 and is_async is False
    finally:
        server.stop()


def _hybrid_kv_cfg(block_size=16, mamba_block_size=16):
    return _FakeKVCacheConfig(
        [
            types.SimpleNamespace(
                kv_cache_spec=types.SimpleNamespace(block_size=block_size),
                layer_names=["attn.sparse_mqa.0"],
            ),
            types.SimpleNamespace(
                kv_cache_spec=types.SimpleNamespace(block_size=block_size),
                layer_names=["attn.indexer.0.k_cache"],
            ),
            types.SimpleNamespace(
                kv_cache_spec=MambaSpec(block_size=mamba_block_size),
                layer_names=["attn.gdp.0"],
            ),
        ],
        num_blocks=64,
    )


def _store_plan_to_server(worker: SapwoodWorker, meta) -> None:
    """Persist planned blocks into the in-process server without requiring torch."""
    worker.set_metadata(meta)
    for entry in meta.store_plan:
        g_idx = next(iter(entry.gpu_block_ids))
        worker._store_buffers[entry.logical_block_id] = {
            f"g{g_idx}": f"tp{worker.tp_rank}-g{g_idx}-pos{entry.start_pos}".encode()
        }
    worker.wait_for_save()


def test_modern_vllm_cache_config_mamba_retention_modes(tmp_path):
    """Detect none / sparse / dense from CacheConfig.enable_prefix_caching + prefix_cache_retention_interval."""
    server = _start_server(tmp_path)
    try:
        kv_cfg = _hybrid_kv_cfg()
        base_cfg = {
            "host": "127.0.0.1",
            "port": server.port,
            "timeout": 5.0,
            "model_id": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "base_kind": "kv",
            "kind": "kv",
            "tp_rank": 0,
            "tp_size": 1,
        }

        # Prefix caching disabled -> none (external reuse disabled)
        s_off = SapwoodScheduler(
            types.SimpleNamespace(
                cache_config=types.SimpleNamespace(
                    enable_prefix_caching=False,
                    prefix_cache_retention_interval=0,
                )
            ),
            kv_cfg,
            base_cfg,
        )
        assert s_off._mamba_retention_mode == "none"
        assert s_off._mamba_cache_disabled is True

        # NemoChonk default: enable_prefix_caching=True, prefix_cache_retention_interval=0 -> sparse
        s_sparse = SapwoodScheduler(
            types.SimpleNamespace(
                cache_config=types.SimpleNamespace(
                    enable_prefix_caching=True,
                    prefix_cache_retention_interval=0,
                )
            ),
            kv_cfg,
            base_cfg,
        )
        assert s_sparse._mamba_retention_mode == "sparse"
        assert s_sparse._mamba_cache_disabled is False
        assert s_sparse._has_per_group_storage() is True

        # Dense retention: prefix_cache_retention_interval=None -> dense
        s_dense = SapwoodScheduler(
            types.SimpleNamespace(
                cache_config=types.SimpleNamespace(
                    enable_prefix_caching=True,
                    prefix_cache_retention_interval=None,
                )
            ),
            kv_cfg,
            base_cfg,
        )
        assert s_dense._mamba_retention_mode == "dense"
        assert s_dense._mamba_cache_disabled is False
    finally:
        server.stop()


def test_sparse_mamba_chunked_prefill_and_boundary_matching(tmp_path):
    """Chunked prefill saves incrementally across steps and sparse Mamba
    right-to-left matching trims hits to verified recurrent checkpoints."""
    server = _start_server(tmp_path)
    try:
        kv_cfg = _hybrid_kv_cfg(block_size=16, mamba_block_size=16)
        vllm_cfg = types.SimpleNamespace(
            cache_config=types.SimpleNamespace(
                enable_prefix_caching=True,
                prefix_cache_retention_interval=0,
            )
        )
        cfg = {
            "host": "127.0.0.1",
            "port": server.port,
            "timeout": 5.0,
            "model_id": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "base_kind": "kv",
            "kind": "kv",
            "tp_rank": 0,
            "tp_size": 1,
        }
        sched = SapwoodScheduler(vllm_cfg, kv_cfg, cfg)
        worker = SapwoodWorker(vllm_cfg, kv_cfg, cfg)

        # Prompt has 65 tokens (4 full blocks: 0..15, 16..31, 32..47, 48..63 + 1 tail).
        prompt = list(range(65))
        r1 = _req("req-chunked", prompt)
        sched.on_new_request(r1)

        # Step 1: chunked prefill computes tokens 0..24 (block 0 full, block 1 partial!).
        # Mamba hasn't written a full checkpoint at block 1 yet; block 0 is null.
        step1_blocks = _FakeBlocks(
            [FakeBlock(1), FakeBlock(2)],
            [FakeBlock(11), FakeBlock(12)],
            [FakeBlock(0, is_null=True), FakeBlock(21)],
        )
        sched.update_state_after_alloc(r1, step1_blocks, 0)
        out1 = types.SimpleNamespace(
            scheduled_new_reqs=[
                types.SimpleNamespace(
                    req_id="req-chunked",
                    prompt_token_ids=prompt,
                    prefill_token_ids=prompt,
                    block_ids=([1, 2], [11, 12], [0, 21]),
                    num_computed_tokens=0,
                )
            ],
            scheduled_cached_reqs=types.SimpleNamespace(
                req_ids=[], new_block_ids=[], num_computed_tokens=[], new_token_ids=[]
            ),
            num_scheduled_tokens={"req-chunked": 24},
            scheduled_spec_decode_tokens={},
            kv_connector_block_state=None,
            finished_req_ids=set(),
            preempted_req_ids=None,
        )
        meta1 = sched.build_connector_meta(out1)
        # Only block ordinal 0 (0..15) is fully computed; ordinal 1 (16..31) is partial (only up to 24)!
        assert {(p.kind, p.start_pos) for p in meta1.store_plan} == {
            ("kv:g0", 0),
            ("kv:g1", 0),
        }
        _store_plan_to_server(worker, meta1)

        # Step 2: chunked prefill computes tokens 24..32 (block 1 completes; Mamba checkpoint at ordinal 1!).
        out2 = types.SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=types.SimpleNamespace(
                req_ids=["req-chunked"],
                new_block_ids=[None],
                num_computed_tokens=[24],
                new_token_ids=[[]],
            ),
            num_scheduled_tokens={"req-chunked": 8},
            scheduled_spec_decode_tokens={},
            kv_connector_block_state=types.SimpleNamespace(
                get_block_ids=lambda rid: ([1, 2], [11, 12], [0, 21]) if rid == "req-chunked" else None
            ),
            finished_req_ids=set(),
            preempted_req_ids=None,
        )
        meta2 = sched.build_connector_meta(out2)
        assert {(p.kind, p.start_pos) for p in meta2.store_plan} == {
            ("kv:g0", 16),
            ("kv:g1", 16),
            ("kv:g2", 16),  # Mamba checkpoint at token 32!
        }
        _store_plan_to_server(worker, meta2)

        # Step 3: chunked prefill computes tokens 32..64 (blocks 2 & 3 complete;
        # Mamba nulls ordinal 2 and writes checkpoint at ordinal 3).
        out3 = types.SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=types.SimpleNamespace(
                req_ids=["req-chunked"],
                new_block_ids=[([3, 4], [13, 14], [0, 22])],
                num_computed_tokens=[32],
                new_token_ids=[[]],
            ),
            num_scheduled_tokens={"req-chunked": 32},
            scheduled_spec_decode_tokens={},
            kv_connector_block_state=types.SimpleNamespace(
                get_block_ids=lambda rid: ([1, 2, 3, 4], [11, 12, 13, 14], [0, 21, 0, 22])
                if rid == "req-chunked"
                else None
            ),
            finished_req_ids=set(),
            preempted_req_ids=None,
        )
        meta3 = sched.build_connector_meta(out3)
        assert {(p.kind, p.start_pos) for p in meta3.store_plan} == {
            ("kv:g0", 32),
            ("kv:g0", 48),
            ("kv:g1", 32),
            ("kv:g1", 48),
            ("kv:g2", 48),  # Mamba checkpoint at token 64 (ordinal 2 was null)
        }
        _store_plan_to_server(worker, meta3)

        # Verify matching behavior on follow-up requests:
        # 1) Full 64-token prefix match -> hits checkpoint at 64
        r_full = _req("req-full", prompt + [999])
        assert sched.get_num_new_matched_tokens(r_full, 0) == (64, False)

        # Load plan for r_full with sparse Mamba (only ordinal 3 non-null) loads g0[0..3], g1[0..3], g2[3]
        full_blocks = _FakeBlocks(
            [FakeBlock(31), FakeBlock(32), FakeBlock(33), FakeBlock(34)],
            [FakeBlock(41), FakeBlock(42), FakeBlock(43), FakeBlock(44)],
            [
                FakeBlock(0, is_null=True),
                FakeBlock(0, is_null=True),
                FakeBlock(0, is_null=True),
                FakeBlock(54),
            ],
        )
        sched.update_state_after_alloc(r_full, full_blocks, 64)
        meta_load = sched.build_connector_meta(None)
        assert {(p.kind, p.start_pos) for p in meta_load.load_plan} == {
            ("kv:g0", 0), ("kv:g0", 16), ("kv:g0", 32), ("kv:g0", 48),
            ("kv:g1", 0), ("kv:g1", 16), ("kv:g1", 32), ("kv:g1", 48),
            ("kv:g2", 48),
        }
        assert meta_load.store_plan == []

        # 2) Prompt diverging at token 50 (attention matches 48, no Mamba checkpoint at 48)
        #    -> right-to-left search trims back to Mamba checkpoint at 32!
        r_mid = _req("req-mid", prompt[:50] + [777] * 20)
        assert sched.get_num_new_matched_tokens(r_mid, 0) == (32, False)

        # 3) Prompt diverging at token 20 (attention matches 16, no Mamba checkpoint at 16)
        #    -> returns 0 so attention KV is never restored without matching Mamba state!
        r_short = _req("req-short", prompt[:20] + [666] * 20)
        assert sched.get_num_new_matched_tokens(r_short, 0) == (0, False)

        worker.shutdown()
        sched.shutdown()
    finally:
        server.stop()


def test_mtp_speculative_decode_gates_unverified_blocks_and_cleans_finished(tmp_path):
    """During MTP speculative decode, unverified blocks are not committed until
    verified on a later step; finished_req_ids cleans up per-request tracking."""
    server = _start_server(tmp_path)
    try:
        kv_cfg = _hybrid_kv_cfg(block_size=16, mamba_block_size=16)
        vllm_cfg = types.SimpleNamespace(
            cache_config=types.SimpleNamespace(
                enable_prefix_caching=True,
                prefix_cache_retention_interval=0,
            )
        )
        cfg = {
            "host": "127.0.0.1",
            "port": server.port,
            "timeout": 5.0,
            "model_id": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "base_kind": "kv",
            "kind": "kv",
            "tp_rank": 0,
            "tp_size": 1,
        }
        sched = SapwoodScheduler(vllm_cfg, kv_cfg, cfg)

        tokens = list(range(32))
        req = types.SimpleNamespace(
            request_id="req-mtp",
            num_computed_tokens=0,
            num_tokens=32,
            all_token_ids=list(tokens),
            prompt_token_ids=list(tokens),
            kv_transfer_params={},
            skip_reading_external_kv=False,
        )
        sched.on_new_request(req)
        sched.update_state_after_alloc(
            req,
            _FakeBlocks(
                [FakeBlock(1), FakeBlock(2)],
                [FakeBlock(11), FakeBlock(12)],
                [FakeBlock(0, is_null=True), FakeBlock(22)],
            ),
            0,
        )
        # Prefill step completes tokens 0..32 (no spec tokens)
        meta_prefill = sched.build_connector_meta(
            types.SimpleNamespace(
                scheduled_new_reqs=[
                    types.SimpleNamespace(
                        req_id="req-mtp",
                        prompt_token_ids=tokens,
                        prefill_token_ids=tokens,
                        block_ids=([1, 2], [11, 12], [0, 22]),
                        num_computed_tokens=0,
                    )
                ],
                scheduled_cached_reqs=types.SimpleNamespace(
                    req_ids=[], new_block_ids=[], num_computed_tokens=[], new_token_ids=[]
                ),
                num_scheduled_tokens={"req-mtp": 32},
                scheduled_spec_decode_tokens={},
                kv_connector_block_state=None,
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        )
        assert len(meta_prefill.store_plan) == 5  # g0(0,16), g1(0,16), g2(16)

        # Decode step with MTP (num_computed=46, 1 target + 3 draft tokens crossing 48!):
        # Block ordinal 2 (32..47) is NOT verified yet during this speculative step.
        req.all_token_ids = list(range(50))
        meta_spec = sched.build_connector_meta(
            types.SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=types.SimpleNamespace(
                    req_ids=["req-mtp"],
                    new_block_ids=[([3], [13], [23])],
                    num_computed_tokens=[46],
                    new_token_ids=[[]],
                ),
                num_scheduled_tokens={"req-mtp": 4},
                scheduled_spec_decode_tokens={"req-mtp": [47, 48, 49]},
                kv_connector_block_state=types.SimpleNamespace(
                    get_block_ids=lambda rid: ([1, 2, 3], [11, 12, 13], [0, 22, 23])
                ),
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        )
        assert meta_spec.store_plan == []

        # Next step: 2 draft tokens were accepted -> num_computed_tokens is now 48 (verified!).
        # Block ordinal 2 (32..47) is now safely committed.
        meta_verified = sched.build_connector_meta(
            types.SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=types.SimpleNamespace(
                    req_ids=["req-mtp"],
                    new_block_ids=[([4], [14], [24])],
                    num_computed_tokens=[48],
                    new_token_ids=[[]],
                ),
                num_scheduled_tokens={"req-mtp": 4},
                scheduled_spec_decode_tokens={"req-mtp": [49, 50, 51]},
                kv_connector_block_state=types.SimpleNamespace(
                    get_block_ids=lambda rid: ([1, 2, 3, 4], [11, 12, 13, 14], [0, 0, 23, 24])
                ),
                finished_req_ids=set(),
                preempted_req_ids=None,
            )
        )
        assert {(p.kind, p.start_pos) for p in meta_verified.store_plan} == {
            ("kv:g0", 32),
            ("kv:g1", 32),
            ("kv:g2", 32),
        }

        # Finished request cleanup via scheduler_output.finished_req_ids
        sched.build_connector_meta(
            types.SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=types.SimpleNamespace(
                    req_ids=[], new_block_ids=[], num_computed_tokens=[], new_token_ids=[]
                ),
                num_scheduled_tokens={},
                finished_req_ids={"req-mtp"},
                preempted_req_ids=None,
            )
        )
        assert "req-mtp" not in sched._active_requests
        assert "req-mtp" not in sched._req_block_ids
        assert "req-mtp" not in sched._stored_ids
        sched.shutdown()
    finally:
        server.stop()
