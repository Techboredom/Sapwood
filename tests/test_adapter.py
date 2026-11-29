"""Tests for the vLLM connector adapter (sapwood.vllm_adapter).

The connector is UNVERIFIED against a real vLLM engine — these tests
exercise the scheduler/worker logic against a real in-process sapwood server,
with mocked vLLM objects (vllm_config, kv_cache_config, blocks) so no GPU or
vLLM install is required.
"""

import abc
import importlib
import sys
import threading
import types

import pytest

from sapwood.server import CacheService, CacheServer
from sapwood.storage import BlockStore, SessionIndex, block_id_for
from sapwood.vllm_adapter import (
    SapwoodScheduler,
    SapwoodWorker,
    SapwoodConnectorMetadata,
    _bundle_pages,
    _unbundle_pages,
    _page_bytes,
    _write_page,
    _ordinal_in_group,
    _group_blocks,
    _all_groups_blocks,
)

MODEL = "test-model"


def _start_server(tmp_path):
    store = BlockStore(tmp_path)
    sessions = SessionIndex(tmp_path)
    svc = CacheService(store, sessions)
    server = CacheServer(svc, host="127.0.0.1", port=0)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, t


def _stop_server(server):
    server.stop()


@pytest.fixture
def server(tmp_path):
    srv, _ = _start_server(tmp_path)
    yield srv
    _stop_server(srv)


# -- mock objects ------------------------------------------------------------

class FakeBlock:
    """Stand-in for vLLM's KVCacheBlock."""

    def __init__(self, block_id, block_hash=None, is_null=False):
        self.block_id = block_id
        self.block_hash = block_hash
        self.is_null = is_null


class FakeKVCacheConfig:
    """Stand-in for vLLM's KVCacheConfig (single group, uniform block_size)."""

    def __init__(self, block_size=16, layer_names=None):
        self.kv_cache_groups = [
            types.SimpleNamespace(
                kv_cache_spec=types.SimpleNamespace(block_size=block_size),
                layer_names=layer_names if layer_names is not None else ["layer.0"],
            )
        ]


class FakeBlocks:
    """Stand-in for vLLM's KVCacheBlocks (one group)."""

    def __init__(self, blocks):
        self.blocks = (list(blocks),) if blocks else ()


class FakeConfig:
    """Stand-in for vLLM's vllm_config."""

    def __init__(self, host="127.0.0.1", port=7676, model_id=MODEL):
        self.kv_transfer_config = types.SimpleNamespace(
            kv_connector_extra_config={
                "server_host": host,
                "server_port": port,
                "timeout": 60.0,
                "model_id": model_id,
            }
        )


def _fake_request(req_id="req-1", num_computed_tokens=0):
    r = types.SimpleNamespace()
    r.request_id = req_id
    r.num_computed_tokens = num_computed_tokens
    r.num_tokens = num_computed_tokens + 16
    r.num_prompt_tokens = 16
    r.kv_transfer_params = {}
    r.resumable = False
    r.skip_reading_external_kv = False
    return r


# -- scheduler -------------------------------------------------------------

def test_scheduler_builds_store_plan(tmp_path):
    server, t = _start_server(tmp_path)
    try:
        server_config = {"host": "127.0.0.1", "port": server.port, "timeout": 10.0, "model_id": MODEL, "kind": "kv"}
        sched = SapwoodScheduler(FakeConfig(server.port), FakeKVCacheConfig(block_size=16), server_config)
        req = _fake_request()
        blocks = FakeBlocks([FakeBlock(1, "hash-0"), FakeBlock(2, "hash-1")])
        sched._build_store_plans(req, blocks)
        plans = sched._pending_stores[req.request_id]
        assert len(plans) == 2
        assert plans[0].logical_block_id == block_id_for(MODEL, 0, "hash-0", "kv")
        assert plans[1].logical_block_id == block_id_for(MODEL, 16, "hash-1", "kv")
        assert plans[0].gpu_block_ids == {0: 1}
        assert plans[0].token_count == 16
    finally:
        _stop_server(server)


def test_scheduler_skips_blocks_without_hash_or_id(tmp_path):
    server, t = _start_server(tmp_path)
    try:
        server_config = {"host": "127.0.0.1", "port": server.port, "timeout": 10.0, "model_id": MODEL, "kind": "kv"}
        sched = SapwoodScheduler(FakeConfig(server.port), FakeKVCacheConfig(), server_config)
        req = _fake_request()
        blocks = FakeBlocks([FakeBlock(1, None), FakeBlock(0, "hash-1"), FakeBlock(3, "hash-2", is_null=True)])
        sched._build_store_plans(req, blocks)
        # hashless block, null block, and zero block_id are all skipped
        assert sched._pending_stores[req.request_id] == []
    finally:
        _stop_server(server)


def test_scheduler_store_is_idempotent(tmp_path):
    server, t = _start_server(tmp_path)
    try:
        server_config = {"host": "127.0.0.1", "port": server.port, "timeout": 10.0, "model_id": MODEL, "kind": "kv"}
        sched = SapwoodScheduler(FakeConfig(server.port), FakeKVCacheConfig(), server_config)
        req = _fake_request()
        blocks = FakeBlocks([FakeBlock(1, "hash-0")])
        sched._build_store_plans(req, blocks)
        sched._build_store_plans(req, blocks)  # same blocks again
        plans = sched._pending_stores[req.request_id]
        assert len(plans) == 1  # deduped by logical block id
    finally:
        _stop_server(server)


def test_get_num_new_matched_tokens_counts_contiguous_prefix(tmp_path):
    server, t = _start_server(tmp_path)
    try:
        server_config = {"host": "127.0.0.1", "port": server.port, "timeout": 10.0, "model_id": MODEL, "kind": "kv"}
        sched = SapwoodScheduler(FakeConfig(server.port), FakeKVCacheConfig(), server_config)
        req = _fake_request()
        sid = sched._session_for(req)
        # seed the server session with 3 stored blocks
        sched._client.create_session(model_id=MODEL, session_id=sid)
        for i in range(3):
            sched._client.store_block(
                block_id=block_id_for(MODEL, i * 16, f"hash-{i}", "kv"),
                model_id=MODEL, start_pos=i * 16, kind="kv",
                token_hash=f"hash-{i}", token_count=16,
                session_id=sid, payload=b"x",
            )
            # hmm: store_block with session_id adds the block to the session
        # count the prefix beyond 0 computed tokens
        num, async_flag = sched.get_num_new_matched_tokens(req, 0)
        assert num == 48
        assert async_flag is False
    finally:
        _stop_server(server)


def test_get_num_new_matched_tokens_gap_breaks_count(tmp_path):
    server, t = _start_server(tmp_path)
    try:
        server_config = {"host": "127.0.0.1", "port": server.port, "timeout": 10.0, "model_id": MODEL, "kind": "kv"}
        sched = SapwoodScheduler(FakeConfig(server.port), FakeKVCacheConfig(), server_config)
        req = _fake_request()
        sid = sched._session_for(req)
        sched._client.create_session(model_id=MODEL, session_id=sid)
        sched._client.store_block(
            block_id=block_id_for(MODEL, 0, "hash-0", "kv"),
            model_id=MODEL, start_pos=0, kind="kv",
            token_hash="hash-0", token_count=16,
            session_id=sid, payload=b"x",
        )
        sched._client.store_block(
            block_id=block_id_for(MODEL, 32, "hash-2", "kv"),
            model_id=MODEL, start_pos=32, kind="kv",
            token_hash="hash-2", token_count=16,
            session_id=sid, payload=b"x",
        )
        # gap at start_pos=16: only the first block is contiguous
        num, _ = sched.get_num_new_matched_tokens(req, 0)
        assert num == 16
    finally:
        _stop_server(server)


def test_build_connector_meta_clears_pending(tmp_path):
    server, t = _start_server(tmp_path)
    try:
        server_config = {"host": "127.0.0.1", "port": server.port, "timeout": 10.0, "model_id": MODEL, "kind": "kv"}
        sched = SapwoodScheduler(FakeConfig(server.port), FakeKVCacheConfig(), server_config)
        req = _fake_request()
        blocks = FakeBlocks([FakeBlock(1, "hash-0")])
        sched._build_store_plans(req, blocks)
        meta = sched.build_connector_meta(types.SimpleNamespace(finished_req_ids=None))
        assert isinstance(meta, SapwoodConnectorMetadata)
        assert len(meta.store_plan) == 1
        # the pending plans are consumed by build_connector_meta
        assert sched._pending_stores == {}
        meta2 = sched.build_connector_meta(types.SimpleNamespace(finished_req_ids=None))
        assert meta2.store_plan == []
    finally:
        _stop_server(server)


# -- worker: bundle round-trip ---------------------------------------------

def test_bundle_pages_round_trip():
    pages = {"layer.0": b"\x01\x02\x03", "layer.1": b"\x04\x05" * 100}
    out = _bundle_pages(pages)
    assert _unbundle_pages(out) == pages


def test_unbundle_rejects_trailing_garbage():
    pages = {"layer.0": b"\x01"}
    out = _bundle_pages(pages) + b"junk"
    assert _unbundle_pages(out) == {}


def test_page_bytes_and_write_page_round_trip():
    torch = pytest.importorskip("torch")

    kv = torch.arange(2 * 4 * 8, dtype=torch.bfloat16).reshape(2, 4, 8)  # 2 blocks
    page = _page_bytes(kv, 1)
    assert page is not None
    kv2 = torch.zeros(2, 4, 8, dtype=torch.bfloat16)
    _write_page(kv2, 1, page)
    assert torch.equal(kv2[1], kv[1])


def test_page_bytes_out_of_range_returns_none():
    torch = pytest.importorskip("torch")

    kv = torch.zeros(2, 4, 8, dtype=torch.bfloat16)
    assert _page_bytes(kv, 99) is None


# -- worker: full store/load round trip through a real server ---------------

class FakeKvLayer:
    """A minimal stand-in for a paged KV tensor."""

    def __init__(self, num_blocks, numel):
        torch = pytest.importorskip("torch")

        self.t = torch.zeros(num_blocks, numel, dtype=torch.bfloat16)

    def view(self, *shape):
        return self.t.view(*shape)

    def copy_(self, other):
        self.t.copy_(other)


def test_worker_store_then_load_round_trip(tmp_path):
    server, t = _start_server(tmp_path)
    try:
        server_config = {"host": "127.0.0.1", "port": server.port, "timeout": 10.0, "model_id": MODEL, "kind": "kv"}
        # worker registers the paged cache
        worker = SapwoodWorker(FakeConfig(server.port), FakeKVCacheConfig(), server_config)
        kv_layer = FakeKvLayer(4, 8)
        worker.kv_caches = {"layer.0": kv_layer}
        worker._layer_to_group = {"layer.0": 0}
        # build a store plan (one block, one group)
        logical = block_id_for(MODEL, 0, "hash-0", "kv")
        meta = SapwoodConnectorMetadata(
            store_plan=[
                types.SimpleNamespace(  # type: ignore[attr-defined]
                    req_id="req-1",
                    logical_block_id=logical,
                    start_pos=0,
                    token_hash="hash-0",
                    token_count=16,
                    kind="kv",
                    gpu_block_ids={0: 2},
                )
            ],
            load_plan=[],
        )
        worker.set_metadata(meta)
        # populate the page with known bytes
        torch = pytest.importorskip("torch")

        for i in range(8):
            kv_layer.t[2, i] = torch.tensor(i + 1.0, dtype=torch.bfloat16)
        worker.save_kv_layer("layer.0", kv_layer, None)
        worker.wait_for_save()
        # the server should now hold the block
        from sapwood.protocol import KVCacheClient

        with KVCacheClient("127.0.0.1", server.port, timeout=10) as client:
            assert client.exists_block(logical, MODEL)
        # now load it back and check
        meta2 = SapwoodConnectorMetadata(
            store_plan=[],
            load_plan=[
                types.SimpleNamespace(
                    req_id="req-1",
                    logical_block_id=logical,
                    start_pos=0,
                    token_count=16,
                    gpu_block_ids={0: 3},
                )
            ],
        )
        kv_layer2 = FakeKvLayer(4, 8)
        worker.kv_caches = {"layer.0": kv_layer2}
        worker.set_metadata(meta2)
        worker.start_load_kv(None)
        # block 3 of kv_layer2 should now hold the stored bytes
        torch = pytest.importorskip("torch")

        for i in range(8):
            assert kv_layer2.t[3, i].item() == pytest.approx(i + 1.0, abs=0.5)
    finally:
        _stop_server(server)


# -- group/block helpers -----------------------------------------------------

def test_group_blocks_and_ordinal_in_group():
    blocks = FakeBlocks([FakeBlock(10, "h0"), FakeBlock(11, "h1")])
    group = _group_blocks(blocks, 0)
    assert len(group) == 2
    assert _ordinal_in_group(blocks, 0, group[1]) == 1
    assert _ordinal_in_group(blocks, 0, FakeBlock(12)) is None
    flat = _all_groups_blocks(blocks)
    assert len(flat) == 2


# -- HMA (Hybrid Memory Allocator) multi-group support -----------------------

class FakeHMAKVCacheConfig:
    """Stand-in for a hybrid KVCacheConfig with heterogeneous block sizes."""

    def __init__(self, group_specs):
        self.kv_cache_groups = [
            types.SimpleNamespace(
                kv_cache_spec=types.SimpleNamespace(block_size=bs),
                layer_names=layers,
            )
            for bs, layers in group_specs
        ]


class FakeHMABlocks:
    """Stand-in for KVCacheBlocks across multiple KV cache groups."""

    def __init__(self, *group_lists):
        self.blocks = tuple(list(g) for g in group_lists)


def test_hma_heterogeneous_groups_store_match_and_load(tmp_path):
    server, _ = _start_server(tmp_path)
    try:
        server_config = {
            "host": "127.0.0.1",
            "port": server.port,
            "timeout": 10.0,
            "model_id": MODEL,
            "kind": "kv",
        }
        kv_cfg = FakeHMAKVCacheConfig([
            (16, ["layer.global.0"]),
            (32, ["layer.local.0", "layer.sconv.0"]),
        ])
        sched = SapwoodScheduler(FakeConfig(server.port), kv_cfg, server_config)
        assert sched._has_heterogeneous_groups() is True

        req = _fake_request(req_id="hma-1")
        req.prompt_token_ids = list(range(64))
        sid = sched._ensure_session(req)

        # Group 0 has 3 blocks (48 tokens); Group 1 has 1 block (32 tokens)
        blocks_t1 = FakeHMABlocks(
            [FakeBlock(1, "g0-0"), FakeBlock(2, "g0-1"), FakeBlock(3, "g0-2")],
            [FakeBlock(10, "g1-0")],
        )
        sched.update_state_after_alloc(req, blocks_t1, num_external_tokens=0)
        meta = sched.build_connector_meta(types.SimpleNamespace())
        assert len(meta.store_plan) == 4
        assert [p.kind for p in meta.store_plan] == ["kv:g0", "kv:g0", "kv:g0", "kv:g1"]
        assert [p.start_pos for p in meta.store_plan] == [0, 16, 32, 0]
        assert [p.gpu_block_ids for p in meta.store_plan] == [{0: 1}, {0: 2}, {0: 3}, {1: 10}]

        # Persist those blocks to the real server (simulating worker wait_for_save)
        for p in meta.store_plan:
            sched._client.store_block(
                block_id=p.logical_block_id,
                model_id=MODEL,
                start_pos=p.start_pos,
                kind=p.kind,
                token_hash=p.token_hash,
                token_count=p.token_count,
                session_id=sid,
                payload=b"kv-bytes",
                tokens=p.tokens,
            )

        # Resume: min(48, 32) = 32, aligned to lcm(16, 32) = 32
        req2 = _fake_request(req_id="hma-2")
        req2.kv_transfer_params = {"session_id": sid}
        req2.prompt_token_ids = list(range(64))
        matched, is_async = sched.get_num_new_matched_tokens(req2, 0)
        assert matched == 32
        assert is_async is False

        # Allocate blocks for 64 tokens: first 32 loaded (g0 ord 0,1 + g1 ord 0),
        # remaining blocks (g0 ord 2,3 + g1 ord 1) scheduled for store only
        blocks_t2 = FakeHMABlocks(
            [FakeBlock(11, "g0-0"), FakeBlock(12, "g0-1"), FakeBlock(13, "g0-2"), FakeBlock(14, "g0-3")],
            [FakeBlock(20, "g1-0"), FakeBlock(21, "g1-1")],
        )
        sched.update_state_after_alloc(req2, blocks_t2, num_external_tokens=32)
        meta2 = sched.build_connector_meta(types.SimpleNamespace())
        assert len(meta2.load_plan) == 3  # g0[0], g0[1], g1[0]
        assert [(p.gpu_block_ids, p.start_pos) for p in meta2.load_plan] == [
            ({0: 11}, 0),
            ({0: 12}, 16),
            ({1: 20}, 0),
        ]
        # Loaded blocks must not be re-stored
        assert [(p.kind, p.start_pos) for p in meta2.store_plan] == [
            ("kv:g0", 32),
            ("kv:g0", 48),
            ("kv:g1", 32),
        ]
    finally:
        _stop_server(server)


def test_hma_missing_group_returns_zero_match(tmp_path):
    server, _ = _start_server(tmp_path)
    try:
        server_config = {
            "host": "127.0.0.1",
            "port": server.port,
            "timeout": 10.0,
            "model_id": MODEL,
            "kind": "kv",
        }
        kv_cfg = FakeHMAKVCacheConfig([(16, ["layer.0"]), (32, ["layer.1"])])
        sched = SapwoodScheduler(FakeConfig(server.port), kv_cfg, server_config)
        req = _fake_request(req_id="hma-partial")
        sid = sched._ensure_session(req)
        # Only group 0 stored — group 1 has no blocks
        sched._client.store_block(
            block_id=block_id_for(MODEL, 0, "h0", "kv:g0"),
            model_id=MODEL,
            start_pos=0,
            kind="kv:g0",
            token_hash="h0",
            token_count=16,
            session_id=sid,
            payload=b"x",
        )
        matched, is_async = sched.get_num_new_matched_tokens(req, 0)
        assert matched == 0
        assert is_async is False
    finally:
        _stop_server(server)


def test_request_finished_all_groups_cleans_up_state(tmp_path):
    server, _ = _start_server(tmp_path)
    try:
        server_config = {
            "host": "127.0.0.1",
            "port": server.port,
            "timeout": 10.0,
            "model_id": MODEL,
            "kind": "kv",
        }
        sched = SapwoodScheduler(FakeConfig(server.port), FakeKVCacheConfig(), server_config)
        req = _fake_request(req_id="hma-fin")
        sched.on_new_request(req)
        sched._build_store_plans(req, FakeBlocks([FakeBlock(1, "h0")]))
        assert req.request_id in sched._sessions
        assert req.request_id in sched._pending_stores

        delay_free, params = sched.request_finished_all_groups(req, ([1], [2]))
        assert delay_free is False
        assert params is None
        assert req.request_id not in sched._sessions
        assert req.request_id not in sched._stored_ids
        assert req.request_id not in sched._pending_stores
        assert req.request_id not in sched._pending_loads
    finally:
        _stop_server(server)


def test_connector_subclasses_supports_hma_when_vllm_present(tmp_path):
    """Simulate vLLM's KVConnectorBase_V1 + SupportsHMA and verify SapwoodKVConnector."""
    server, _ = _start_server(tmp_path)
    saved_modules = {}
    fake_pkg_names = [
        "vllm",
        "vllm.distributed",
        "vllm.distributed.kv_transfer",
        "vllm.distributed.kv_transfer.kv_connector",
        "vllm.distributed.kv_transfer.kv_connector.v1",
        "vllm.distributed.kv_transfer.kv_connector.v1.base",
    ]
    for name in fake_pkg_names:
        saved_modules[name] = sys.modules.get(name)

    try:
        class FakeKVConnectorBase_V1:
            def __init__(self, vllm_config, role, kv_cache_config):
                self._vllm_config = vllm_config
                self._role = role
                self._kv_cache_config = kv_cache_config
                self._connector_metadata = None

            def bind_connector_metadata(self, meta):
                self._connector_metadata = meta

        class FakeSupportsHMA(abc.ABC):
            @abc.abstractmethod
            def request_finished_all_groups(self, request, block_ids):
                ...

        class FakeRole:
            SCHEDULER = "scheduler"
            WORKER = "worker"

        for name in fake_pkg_names[:-1]:
            sys.modules[name] = types.ModuleType(name)
        base_mod = types.ModuleType(fake_pkg_names[-1])
        base_mod.KVConnectorBase_V1 = FakeKVConnectorBase_V1
        base_mod.KVConnectorMetadata = object
        base_mod.KVConnectorRole = FakeRole
        base_mod.KVConnectorWorkerMetadata = object
        base_mod.SupportsHMA = FakeSupportsHMA
        sys.modules[fake_pkg_names[-1]] = base_mod

        import sapwood.vllm_adapter as adapter_mod
        importlib.reload(adapter_mod)

        assert issubclass(adapter_mod.SapwoodKVConnector, FakeSupportsHMA)
        conn = adapter_mod.SapwoodKVConnector(
            FakeConfig(port=server.port),
            FakeRole.SCHEDULER,
            FakeKVCacheConfig(),
        )
        req = _fake_request(req_id="hma-conn")
        conn.on_new_request(req)
        assert conn.request_finished_all_groups(req, ([1], [2])) == (False, None)
        conn.shutdown()
    finally:
        for name, mod in saved_modules.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
        import sapwood.vllm_adapter as adapter_mod
        importlib.reload(adapter_mod)
        _stop_server(server)
