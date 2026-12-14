"""vLLM plugin integration (KV connector) — V1 API with HMA & TP sharding.

vLLM 0.34.0rc1+ / 0.35 nightly.

This module subclasses the real ``KVConnectorBase_V1`` and ``SupportsHMA`` and
wires the sapwood disk cache in as the external KV tier for a vLLM worker. It
is deliberately a narrow bridge:

* **Store** (worker): as blocks are computed, the per-layer page bytes for
  the blocks in the current store plan are shipped to the sapwood server.
  Each logical block is a self-contained payload (one page per registered
  layer in the matching group(s)), scoped per TP rank when
  ``tensor_parallel_size > 1`` so TP workers never overwrite each other's
  KV-head shards.
* **Load** (worker): at the start of a forward pass, the blocks in the
  current load plan are fetched from the server in a batch (each TP rank
  fetches its own shard) and written into the paged KV buffer. The scheduler
  drives this through ``get_num_new_matched_tokens``.
* **Content-addressed prefix matching**: when ``prompt_token_ids`` are
  present (all standard OpenAI ``/v1/chat/completions`` requests), blocks are
  keyed by a deterministic cumulative SHA-256 over the token prefix so plain
  OpenAI clients get cross-turn and cross-restart cache hits without needing
  to pass ``kv_transfer_params.session_id``.
* **Hybrid Memory Allocator (HMA)**: implements ``SupportsHMA`` and
  ``request_finished_all_groups`` so hybrid models (e.g. Inkling 2 Mini with
  global attention, sliding-window local attention, and short-conv layers)
  keep vLLM's Hybrid KV Cache Manager enabled. When KV cache groups have
  different ``block_size`` values under HMA, each group is stored/loaded at
  its own block granularity and external prefix hits are aligned to the LCM
  of all group block sizes.

What this does NOT do (and will not claim to do):

* The retrieval-assembly / RAG-window selection that governs *which* blocks
  are GPU-resident is a client-side concept (``connector.py``). This
  connector moves bytes; it does not make hot-window decisions.
* The CacheBlend-style selective-recompute decision is likewise client-side
  (``cacheblend.py``). Only block bytes move through this connector.
* It does not replicate vLLM's full offloading connector (sliding-window /
  recurrent-state draining, EAGLE/MTP groups, partial tails, GPU-block fences,
  async stores). It is single-step, full-prefix, synchronous, best-effort.
* The short-conv state of Inkling-class models is stored as an ordinary
  KV-cache layer (it is registered as a ``SlidingWindowSpec`` in vLLM), so
  nothing about it is special-cased here.

Registration
------------
Register via ``--kv-transfer-config``::

    vllm serve <model> --kv-transfer-config '{
        "kv_connector": "SapwoodKVConnector",
        "kv_role": "kv_both",
        "kv_connector_module_path": "sapwood.vllm_adapter",
        "kv_connector_extra_config": {
            "server_host": "127.0.0.1",
            "server_port": 7676,
            "timeout": 60.0,
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "tls": true,
            "tls_cafile": "/etc/sapwood/ca.pem",
            "auth_token_file": "/etc/sapwood/token"
        }
    }'

The ``sapwood-kv-server`` must be running and reachable at the configured
``server_host``/``server_port``.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import queue
import struct
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .config import resolve_auth_token
from .protocol import KVCacheClient
from .storage import block_id_for

log = logging.getLogger("sapwood.vllm_adapter")

_IO_ERRORS = (RuntimeError, ConnectionError, OSError, TimeoutError, ValueError)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorMetadata as _BaseMetadata,
    )

# ---------------------------------------------------------------------------
# Lazy vLLM import — the package must import without vLLM installed.
# ---------------------------------------------------------------------------

_VLLM_AVAILABLE = False
try:  # pragma: no cover - exercised only under vLLM
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorBase_V1,
        KVConnectorMetadata,
        KVConnectorRole,
        KVConnectorWorkerMetadata,  # kept for API parity; unused here
    )
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA
    except ImportError:
        SupportsHMA = object  # type: ignore[assignment,misc]

    _VLLM_AVAILABLE = True
except ImportError:  # pragma: no cover - vLLM absent
    KVConnectorBase_V1 = object  # type: ignore[assignment,misc]
    KVConnectorMetadata = object  # type: ignore[assignment,misc]
    KVConnectorRole = None  # type: ignore[assignment]
    KVConnectorWorkerMetadata = object  # type: ignore[assignment,misc]
    SupportsHMA = object  # type: ignore[assignment,misc]


# ---------------------------------------------------------------------------
# Configuration & TP sharding helpers
# ---------------------------------------------------------------------------


def _extra_config(vllm_config) -> dict[str, Any]:
    kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    if kv_transfer_config is None:
        return {}
    try:
        value = kv_transfer_config.kv_connector_extra_config
        return dict(value or {})
    except AttributeError:  # pragma: no cover
        return {}


def _resolve_tp_rank_and_size(vllm_config, extra: dict[str, Any]) -> tuple[int, int]:
    """Return ``(tp_rank, tp_size)`` using ``vllm.distributed`` when active."""
    parallel_config = getattr(vllm_config, "parallel_config", None)
    tp_size = int(extra.get("tp_size", getattr(parallel_config, "tensor_parallel_size", 1) or 1))
    if "tp_rank" in extra and extra["tp_rank"] is not None:
        return int(extra["tp_rank"]), tp_size

    # Inside vLLM worker processes, vllm.distributed holds the authoritative
    # TP rank even when parallel_config.rank is left at 0.
    try:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        dist_size = int(get_tensor_model_parallel_world_size())
        dist_rank = int(get_tensor_model_parallel_rank())
        return dist_rank, dist_size
    except Exception:
        tp_rank = int(getattr(parallel_config, "rank", 0) or 0)
        return tp_rank, tp_size


def _shard_kind(base_kind: str, tp_rank: int, tp_size: int) -> str:
    """Append TP shard suffix when ``tp_size > 1``."""
    if tp_size > 1:
        return f"{base_kind}:tp{tp_rank}of{tp_size}"
    return base_kind


def _compute_prefix_hashes(
    tokens: list[int],
    block_size: int,
    *,
    group_idx: int | None = None,
) -> dict[int, str]:
    """Compute deterministic cumulative SHA-256 prefix hashes for full blocks.

    Block ``ordinal`` covers ``tokens[0 : (ordinal + 1) * block_size]``, so two
    requests produce the same hash at ``ordinal`` iff their entire token prefix
    up through that block is identical.
    """
    out: dict[int, str] = {}
    if block_size <= 0 or not tokens:
        return out
    h = hashlib.sha256()
    if group_idx is not None:
        h.update(f"g{group_idx}:bs{block_size}:".encode("ascii"))
    else:
        h.update(f"bs{block_size}:".encode("ascii"))
    num_full = len(tokens) // block_size
    fmt = f">{block_size}q"
    for ordinal in range(num_full):
        chunk = tokens[ordinal * block_size : (ordinal + 1) * block_size]
        h.update(struct.pack(fmt, *chunk))
        out[ordinal] = h.hexdigest()[:32]
    return out


def _read_server_config(vllm_config) -> dict[str, Any]:
    extra = _extra_config(vllm_config)
    tp_rank, tp_size = _resolve_tp_rank_and_size(vllm_config, extra)
    base_kind = str(extra.get("kind", "kv"))
    kind = _shard_kind(base_kind, tp_rank, tp_size)
    raw_token = extra.get("auth_token") or os.environ.get("SAPWOOD_AUTH_TOKEN") or None
    raw_token_file = extra.get("auth_token_file") or os.environ.get("SAPWOOD_AUTH_TOKEN_FILE") or None
    auth_token = resolve_auth_token(raw_token, raw_token_file)
    env_async = os.environ.get("SAPWOOD_ASYNC_STORE", "").strip().lower() in ("1", "true", "yes", "on")
    return {
        "host": str(extra.get("server_host", "127.0.0.1")),
        "port": int(extra.get("server_port", 7676)),
        "timeout": float(extra.get("timeout", 60.0)),
        "model_id": str(extra.get("model_id", "unknown")),
        "base_kind": base_kind,
        "kind": kind,
        "tp_size": tp_size,
        "tp_rank": tp_rank,
        "auth_token": auth_token,
        "tls": bool(extra.get("tls", False)),
        "tls_cafile": extra.get("tls_cafile") or os.environ.get("SAPWOOD_TLS_CAFILE") or None,
        "tls_certfile": extra.get("tls_certfile") or None,
        "tls_keyfile": extra.get("tls_keyfile") or None,
        "tls_server_hostname": extra.get("tls_server_hostname") or None,
        "tls_insecure_skip_verify": bool(extra.get("tls_insecure_skip_verify", False)),
        "async_store": bool(extra.get("async_store", env_async)),
        "async_store_queue_size": max(1, int(extra.get("async_store_queue_size", 16))),
    }


def _make_client(server_config: dict[str, Any]) -> KVCacheClient:
    return KVCacheClient(
        host=server_config["host"],
        port=server_config["port"],
        timeout=server_config["timeout"],
        auth_token=server_config.get("auth_token"),
        tls=bool(server_config.get("tls", False)),
        tls_cafile=server_config.get("tls_cafile"),
        tls_certfile=server_config.get("tls_certfile"),
        tls_keyfile=server_config.get("tls_keyfile"),
        tls_server_hostname=server_config.get("tls_server_hostname"),
        tls_insecure_skip_verify=bool(server_config.get("tls_insecure_skip_verify", False)),
    )


# ---------------------------------------------------------------------------
# Metadata shared scheduler -> worker (in-process, not serialized)
# ---------------------------------------------------------------------------


@dataclass
class SapwoodStorePlan:
    """One logical block the worker should ship to the sapwood server."""

    req_id: str
    logical_block_id: str
    start_pos: int
    token_hash: str
    token_count: int
    kind: str
    # group_idx -> gpu_block_id allocated for this block in that group
    gpu_block_ids: dict[int, int] = field(default_factory=dict)
    session_id: str | None = None
    tokens: list[int] | None = None


@dataclass
class SapwoodLoadPlan:
    """One logical block the worker should fetch from the server and write
    into the paged buffer."""

    req_id: str
    logical_block_id: str
    start_pos: int
    token_count: int
    # group_idx -> gpu_block_id allocated for this block in that group
    gpu_block_ids: dict[int, int] = field(default_factory=dict)
    token_hash: str | None = None
    kind: str | None = None


@dataclass
class SapwoodConnectorMetadata(KVConnectorMetadata):  # type: ignore[misc]
    """Scheduler -> Worker metadata carrying the load and store plans."""

    store_plan: list[SapwoodStorePlan] = field(default_factory=list)
    load_plan: list[SapwoodLoadPlan] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers: per-layer page extraction / serialization
# ---------------------------------------------------------------------------


def _resolve_block_dim(
    shape: tuple[int, ...],
    expected_num_blocks: int | None = None,
    block_dim: int | None = None,
) -> tuple[int, int]:
    """Determine ``(block_dim, num_blocks)`` for a paged KV tensor shape.

    Supports both:
    * ``(num_blocks, ...)`` — e.g. MLA, short-conv, or NHD/HND single-axis caches
    * ``(2, num_blocks, block_size, num_kv_heads, head_size)`` — standard vLLM
      FlashAttention split-K/V layout where dim 0 is K/V and dim 1 is block id.
    """
    if not shape:
        return 0, 0
    if block_dim is not None:
        if 0 <= block_dim < len(shape):
            return block_dim, int(shape[block_dim])
        return 0, 0
    if expected_num_blocks is not None and expected_num_blocks > 0:
        if len(shape) >= 2 and shape[0] == 2 and shape[1] == expected_num_blocks and shape[0] != expected_num_blocks:
            return 1, int(shape[1])
        if shape[0] == expected_num_blocks:
            return 0, int(shape[0])
    # Heuristic for vLLM's 5D FlashAttention layout: (2, num_blocks, block_size, num_kv_heads, head_size)
    if len(shape) == 5 and shape[0] == 2:
        return 1, int(shape[1])
    return 0, int(shape[0])


def _select_block_slice(
    kv_layer: Any,
    block_id: int,
    *,
    expected_num_blocks: int | None = None,
    block_dim: int | None = None,
) -> Any | None:
    """Return a view of the tensor slice belonging to ``block_id``, or None."""
    tensor = getattr(kv_layer, "t", kv_layer)
    shape = tuple(int(d) for d in tensor.shape)
    dim, num_blocks = _resolve_block_dim(shape, expected_num_blocks, block_dim)
    if block_id < 0 or block_id >= num_blocks:
        return None
    if dim == 0:
        return tensor[block_id]
    if dim == 1:
        return tensor[:, block_id]
    return tensor.select(dim, block_id)


def _page_bytes(
    kv_layer,
    block_id: int,
    *,
    expected_num_blocks: int | None = None,
    block_dim: int | None = None,
) -> bytes | None:
    """Flatten one block of a paged KV tensor into raw bytes."""
    try:
        import torch

        slot = _select_block_slice(
            kv_layer,
            block_id,
            expected_num_blocks=expected_num_blocks,
            block_dim=block_dim,
        )
        if slot is None:
            return None
        # bfloat16 tensors cannot go through numpy directly; reinterpret as
        # uint8 first, then serialize.
        return (
            slot.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        )
    except Exception:
        log.warning("failed to serialize KV page for block_id=%s", block_id, exc_info=True)
        return None


def _write_page(
    kv_layer,
    block_id: int,
    page: bytes,
    *,
    expected_num_blocks: int | None = None,
    block_dim: int | None = None,
) -> None:
    """Write raw page bytes into a paged KV tensor slot."""
    try:
        import torch

        slot = _select_block_slice(
            kv_layer,
            block_id,
            expected_num_blocks=expected_num_blocks,
            block_dim=block_dim,
        )
        if slot is None:
            return
        n_bytes = int(slot.numel()) * int(slot.element_size())
        if len(page) != n_bytes:
            log.warning(
                "KV page size mismatch for block_id=%s: got %d bytes, expected %d",
                block_id, len(page), n_bytes,
            )
            return  # size mismatch — leave the block to be recomputed
        raw = torch.frombuffer(bytearray(page), dtype=torch.uint8)
        viewed = raw.view(slot.dtype).view(slot.shape)
        slot.copy_(viewed)
    except Exception:
        log.warning("failed to write KV page for block_id=%s", block_id, exc_info=True)
        return


def _bundle_pages(pages: dict[str, bytes]) -> bytes:
    """[u32 num_layers][per layer: u32 name_len][name][u32 page_len][page]]."""
    out = bytearray()
    out += struct.pack(">I", len(pages))
    for name, page in pages.items():
        enc = name.encode("utf-8")
        out += struct.pack(">I", len(enc)) + enc + struct.pack(">I", len(page)) + page
    return bytes(out)


def _unbundle_pages(payload: bytes) -> dict[str, bytes]:
    pages: dict[str, bytes] = {}
    try:
        offset = 0

        def read_u32() -> int:
            nonlocal offset
            value = struct.unpack(">I", payload[offset:offset + 4])[0]
            offset += 4
            return value

        if len(payload) < 4:
            return {}
        num_layers = read_u32()
        for _ in range(num_layers):
            name_len = read_u32()
            name = payload[offset:offset + name_len].decode("utf-8")
            offset += name_len
            page_len = read_u32()
            page = payload[offset:offset + page_len]
            offset += page_len
            if len(page) != page_len:
                return {}
            pages[name] = page
        if offset != len(payload):
            return {}
        return pages
    except Exception:
        log.warning("failed to unbundle KV pages (payload_len=%d)", len(payload), exc_info=True)
        return {}


# ---------------------------------------------------------------------------
# Worker side
# ---------------------------------------------------------------------------


class SapwoodWorker:
    """Worker-side helper: keeps the paged KV tensors, serializes computed
    blocks to the sapwood server (scoped per TP rank when ``tp_size > 1``),
    and rehydrates cached blocks into the paged buffer on load.
    """

    def __init__(self, vllm_config, kv_cache_config, server_config: dict[str, Any]):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.server_config = server_config
        self.model_id = server_config["model_id"]
        self.kind = server_config["kind"]
        self.tp_rank = int(server_config.get("tp_rank", 0))
        self.tp_size = int(server_config.get("tp_size", 1))
        self._num_blocks: int | None = getattr(kv_cache_config, "num_blocks", None)
        self._client = _make_client(server_config)
        # layer_name -> torch.Tensor (paged KV cache)
        self.kv_caches: dict[str, Any] | None = None
        # layer_name -> group_idx
        self._layer_to_group: dict[str, int] = {}
        _build_layer_to_group(self.kv_cache_config, self._layer_to_group)
        # logical_block_id -> {layer_name: page_bytes}
        self._store_buffers: dict[str, dict[str, bytes]] = {}
        # current-step metadata
        self._pending: SapwoodConnectorMetadata | None = None
        # Optional bounded background store queue (avoids blocking vLLM step loop)
        self.async_store: bool = bool(server_config.get("async_store", False))
        self._store_queue: queue.Queue[list[dict[str, Any]] | None] | None = None
        self._async_client: KVCacheClient | None = None
        self._store_thread: threading.Thread | None = None
        self._async_dropped_batches: int = 0
        if self.async_store:
            qsize = max(1, int(server_config.get("async_store_queue_size", 16)))
            self._store_queue = queue.Queue(maxsize=qsize)
            self._async_client = _make_client(server_config)
            self._store_thread = threading.Thread(
                target=self._async_store_loop,
                name=f"sapwood-store-tp{self.tp_rank}",
                daemon=True,
            )
            self._store_thread.start()

    def _send_batch_items(self, client: Any, batch_items: list[dict[str, Any]]) -> int:
        stored_count = 0
        if batch_items and hasattr(client, "store_blocks"):
            try:
                results = client.store_blocks(batch_items)
                for item, resp in zip(batch_items, results):
                    if resp.get("status") != "ok":
                        log.warning(
                            "sapwood server rejected store_block %s: %s",
                            item["block_id"], resp.get("message"),
                        )
                    else:
                        stored_count += 1
            except _IO_ERRORS as e:
                log.warning("batch store_blocks (%d blocks) failed: %s", len(batch_items), e)
        else:
            for item in batch_items:
                try:
                    resp = client.store_block(
                        block_id=item["block_id"],
                        model_id=item["model_id"],
                        start_pos=item["start_pos"],
                        kind=item["kind"],
                        token_hash=item["token_hash"],
                        token_count=item["token_count"],
                        session_id=item["session_id"],
                        payload=item["payload"],
                        tokens=item["tokens"],
                    )
                    if resp.get("status") != "ok":
                        log.warning(
                            "sapwood server rejected store_block %s: %s",
                            item["block_id"], resp.get("message"),
                        )
                    else:
                        stored_count += 1
                except _IO_ERRORS as e:
                    # Never crash the engine for a cache-store failure; a later
                    # resume simply misses the block and recomputes.
                    log.warning("store_block %s failed: %s", item["block_id"], e)
                    continue
        if stored_count:
            log.info(
                "SapwoodWorker(tp%d/%d): stored %d KV block(s) to sapwood-kv",
                self.tp_rank, self.tp_size, stored_count,
            )
        return stored_count

    def _async_store_loop(self) -> None:
        assert self._store_queue is not None
        assert self._async_client is not None
        while True:
            batch = self._store_queue.get()
            try:
                if batch is None:
                    return
                self._send_batch_items(self._async_client, batch)
            except Exception:
                log.warning("unexpected error in async store worker", exc_info=True)
            finally:
                self._store_queue.task_done()

    def _worker_block_id_and_kind(self, entry) -> tuple[str, str]:
        """Resolve this worker's TP-rank-specific ``(block_id, kind)``."""
        entry_kind = getattr(entry, "kind", None) or self.kind
        entry_hash = getattr(entry, "token_hash", None)
        if self.tp_size > 1 and entry_hash is not None:
            sk = _shard_kind(entry_kind, self.tp_rank, self.tp_size)
            bid = block_id_for(self.model_id, int(entry.start_pos), str(entry_hash), sk)
            return bid, sk
        return str(entry.logical_block_id), str(entry_kind)

    # -- lifecycle ──────────────────────────────────────────────────────────

    def register_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        self.kv_caches = dict(kv_caches)

    def set_metadata(self, meta: SapwoodConnectorMetadata) -> None:
        # Replace any leftover buffers from the previous step.
        self._store_buffers.clear()
        self._pending = meta

    # -- store path ─────────────────────────────────────────────────────────

    def save_kv_layer(self, layer_name: str, kv_layer: Any, attn_metadata: Any, **kwargs: Any) -> None:
        if self._pending is None or not self._pending.store_plan:
            return
        group_idx = self._layer_to_group.get(layer_name)
        if group_idx is None:
            return
        for entry in self._pending.store_plan:
            gpu_block_id = entry.gpu_block_ids.get(group_idx)
            if gpu_block_id is None:
                continue
            page = _page_bytes(
                kv_layer,
                gpu_block_id,
                expected_num_blocks=self._num_blocks,
            )
            if page is None:
                continue
            buf = self._store_buffers.setdefault(entry.logical_block_id, {})
            buf[layer_name] = page

    def wait_for_save(self) -> None:
        if self._pending is None or not self._pending.store_plan:
            self._store_buffers.clear()
            return
        batch_items: list[dict[str, Any]] = []
        for entry in self._pending.store_plan:
            pages = self._store_buffers.pop(entry.logical_block_id, None)
            if not pages:
                continue
            payload = _bundle_pages(pages)
            block_id, shard_kind = self._worker_block_id_and_kind(entry)
            batch_items.append({
                "block_id": block_id,
                "model_id": self.model_id,
                "start_pos": entry.start_pos,
                "kind": shard_kind,
                "token_hash": entry.token_hash,
                "token_count": entry.token_count,
                "session_id": getattr(entry, "session_id", None),
                "payload": payload,
                "tokens": getattr(entry, "tokens", None),
            })

        if batch_items:
            if self._store_queue is not None:
                try:
                    self._store_queue.put_nowait(batch_items)
                except queue.Full:
                    self._async_dropped_batches += 1
                    log.warning(
                        "SapwoodWorker(tp%d/%d): async store queue full; dropping %d block(s)",
                        self.tp_rank, self.tp_size, len(batch_items),
                    )
            else:
                self._send_batch_items(self._client, batch_items)
        self._store_buffers.clear()
        self._pending = None

    # -- load path ──────────────────────────────────────────────────────────

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        if self._pending is None or not self._pending.load_plan:
            return
        if self.kv_caches is None:
            return
        load_plan = self._pending.load_plan
        resolved_ids = [self._worker_block_id_and_kind(entry)[0] for entry in load_plan]
        loaded_map: dict[str, tuple[dict, bytes]] = {}
        try:
            if hasattr(self._client, "load_blocks"):
                loaded_map = self._client.load_blocks(resolved_ids, self.model_id)
            else:
                for bid in resolved_ids:
                    meta, payload = self._client.load_block(bid, self.model_id)
                    if meta and payload:
                        loaded_map[bid] = (meta, payload)
        except _IO_ERRORS as e:
            log.warning("batch load_blocks failed: %s", e)
            return

        loaded_count = 0
        for entry, bid in zip(load_plan, resolved_ids):
            item = loaded_map.get(bid)
            if item is None:
                log.warning("load_block %s returned empty/missing payload", bid)
                continue
            _, payload = item
            if not payload:
                continue
            pages = _unbundle_pages(payload)
            if not pages:
                continue
            for layer_name, page in pages.items():
                group_idx = self._layer_to_group.get(layer_name)
                if group_idx is None:
                    continue
                gpu_block_id = entry.gpu_block_ids.get(group_idx)
                if gpu_block_id is None:
                    continue
                kv_layer = self.kv_caches.get(layer_name)
                if kv_layer is None:
                    continue
                _write_page(
                    kv_layer,
                    gpu_block_id,
                    page,
                    expected_num_blocks=self._num_blocks,
                )
            loaded_count += 1
        if loaded_count:
            log.info(
                "SapwoodWorker(tp%d/%d): loaded %d/%d KV block(s) from sapwood-kv",
                self.tp_rank, self.tp_size, loaded_count, len(load_plan),
            )

    def wait_for_layer_load(self, layer_name: str) -> None:
        # Loads complete synchronously in this connector.
        return

    def shutdown(self) -> None:
        if self._store_queue is not None and self._store_thread is not None:
            try:
                self._store_queue.put(None, timeout=2.0)
            except Exception:
                pass
            self._store_thread.join(timeout=5.0)
        if self._async_client is not None:
            try:
                self._async_client.close()
            except Exception:
                pass
        try:
            self._client.close()
        except Exception:
            pass


def _build_layer_to_group(kv_cache_config, out: dict[str, int]) -> None:
    groups = getattr(kv_cache_config, "kv_cache_groups", None) or []
    for group_idx, group in enumerate(groups):
        layer_names = getattr(group, "layer_names", None) or []
        for name in layer_names:
            out[name] = group_idx


# ---------------------------------------------------------------------------
# Scheduler side
# ---------------------------------------------------------------------------


def _group_blocks(blocks, group_idx: int) -> list:
    """Return the (block-ish) entries for one KV cache group."""
    try:
        groups = getattr(blocks, "blocks", None)
        if groups is None:
            return list(blocks) if isinstance(blocks, (list, tuple)) else []
        if group_idx < len(groups):
            return list(groups[group_idx] or [])
        return []
    except Exception:
        return []


def _all_groups_blocks(blocks) -> list[tuple[int, Any]]:
    try:
        groups = getattr(blocks, "blocks", None)
        if groups is None:
            return list(enumerate(blocks)) if isinstance(blocks, (list, tuple)) else []
        out: list[tuple[int, Any]] = []
        for group_idx, group in enumerate(groups):
            for block in group or []:
                out.append((group_idx, block))
        return out
    except Exception:
        return []


def _iter_group_blocks(blocks):
    """Yield ``(group_idx, ordinal, block)`` in O(N) without linear re-scans."""
    try:
        groups = getattr(blocks, "blocks", None)
        if groups is None:
            if isinstance(blocks, (list, tuple)):
                for ordinal, block in enumerate(blocks):
                    yield 0, ordinal, block
            return
        for group_idx, group in enumerate(groups):
            for ordinal, block in enumerate(group or ()):
                yield group_idx, ordinal, block
    except Exception:
        return


def _request_tokens(request) -> list[int] | None:
    """Extract token IDs from a vLLM Request if available."""
    for attr in ("all_token_ids", "prompt_token_ids"):
        toks = getattr(request, attr, None)
        if toks is not None:
            try:
                return [int(t) for t in toks]
            except (TypeError, ValueError):
                return None
    return None


class SapwoodScheduler:
    """Scheduler-side helper: decides which blocks are stored (computed this
    request touches) and which are loaded (resume / prefix hit)."""

    def __init__(self, vllm_config, kv_cache_config, server_config: dict[str, Any]):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.server_config = server_config
        self.model_id = server_config["model_id"]
        self.tp_size = int(server_config.get("tp_size", 1))
        self.base_kind = str(server_config.get("base_kind") or server_config["kind"])
        self.kind = self.base_kind
        self._client = _make_client(server_config)
        # request_id -> explicit session_id (or None for anonymous OpenAI requests)
        self._sessions: dict[str, str | None] = {}
        # request_id -> set of logical_block_ids already stored
        self._stored_ids: dict[str, set[str]] = {}
        # request_id -> list of newly planned blocks (accumulated per step)
        self._pending_stores: dict[str, list[SapwoodStorePlan]] = {}
        self._pending_loads: dict[str, list[SapwoodLoadPlan]] = {}

    # -- session bookkeeping ────────────────────────────────────────────────

    def _explicit_session_id(self, request) -> str | None:
        params = getattr(request, "kv_transfer_params", None) or {}
        sid = params.get("session_id")
        return str(sid) if sid else None

    def _session_for(self, request) -> str:
        sid = self._explicit_session_id(request) or request.request_id
        self._sessions[request.request_id] = sid
        return sid

    def _session(self, request) -> dict | None:
        sid = self._sessions.get(request.request_id)
        if sid is None:
            sid = self._explicit_session_id(request)
        if not sid:
            return None
        try:
            sess = self._client.get_session(sid)
            return sess or None
        except _IO_ERRORS as e:
            log.warning("get_session(%s) failed: %s", sid, e)
            return None

    def _ensure_session(self, request) -> str | None:
        explicit = self._explicit_session_id(request)
        self._sessions[request.request_id] = explicit
        if not explicit:
            # Plain OpenAI requests don't need a throwaway server session;
            # blocks are content-addressed directly by cumulative prefix hash.
            return None
        try:
            existing = self._client.get_session(explicit)
            if not existing:
                self._client.create_session(model_id=self.model_id, session_id=explicit)
        except _IO_ERRORS as e:
            log.warning("ensure_session(%s) failed: %s", explicit, e)
        return explicit

    # -- block size & shard helpers ─────────────────────────────────────────

    def _block_size_for_group(self, group_idx: int) -> int:
        groups = getattr(self.kv_cache_config, "kv_cache_groups", None) or []
        if 0 <= group_idx < len(groups):
            spec = getattr(groups[group_idx], "kv_cache_spec", None)
            size = getattr(spec, "block_size", None)
            if size:
                try:
                    return int(size)
                except (TypeError, ValueError):
                    pass
        return self._block_size()

    def _block_size(self) -> int:
        groups = getattr(self.kv_cache_config, "kv_cache_groups", None) or []
        for group in groups:
            spec = getattr(group, "kv_cache_spec", None)
            size = getattr(spec, "block_size", None)
            if size:
                try:
                    return int(size)
                except (TypeError, ValueError):
                    continue
        return 16  # best-effort fallback; store still proceeds

    def _group_block_sizes(self) -> list[int]:
        groups = getattr(self.kv_cache_config, "kv_cache_groups", None) or []
        if not groups:
            return [self._block_size()]
        return [self._block_size_for_group(i) for i in range(len(groups))]

    def _has_heterogeneous_groups(self) -> bool:
        sizes = self._group_block_sizes()
        return len(set(sizes)) > 1

    def _group_kind(self, group_idx: int) -> str:
        return f"{self.base_kind}:g{group_idx}"

    def _all_shard_block_ids(self, start_pos: int, token_hash: str, base_kind: str) -> list[str]:
        return [
            block_id_for(self.model_id, start_pos, token_hash, _shard_kind(base_kind, r, self.tp_size))
            for r in range(self.tp_size)
        ]

    def _rank0_block_id(self, start_pos: int, token_hash: str, base_kind: str) -> str:
        return block_id_for(self.model_id, start_pos, token_hash, _shard_kind(base_kind, 0, self.tp_size))

    # -- store bookkeeping ──────────────────────────────────────────────────

    def _build_store_plans(
        self,
        request,
        blocks,
        *,
        skip_ordinals: set[int] | None = None,
        skip_group_ordinals: set[tuple[int, int]] | None = None,
    ) -> None:
        """Accumulate a store plan for the blocks in *blocks* allocated for
        this request. Idempotent: the server content-addresses blocks."""
        stored = self._stored_ids.setdefault(request.request_id, set())
        sid = self._sessions.get(request.request_id)
        if sid is None:
            sid = self._explicit_session_id(request)
        req_tokens = _request_tokens(request)
        skip = skip_ordinals or set()
        skip_pairs = skip_group_ordinals or set()

        if self._has_heterogeneous_groups():
            prefix_hashes_by_group: dict[int, dict[int, str]] = {}
            plans: list[SapwoodStorePlan] = []
            for group_idx, ordinal, block in _iter_group_blocks(blocks):
                if ordinal in skip or (group_idx, ordinal) in skip_pairs:
                    continue
                if getattr(block, "is_null", False):
                    continue
                gpu_id = getattr(block, "block_id", None)
                if gpu_id is None:
                    continue
                gpu_id = int(gpu_id)
                if gpu_id == 0:
                    continue
                group_bs = self._block_size_for_group(group_idx)
                start_pos = ordinal * group_bs
                token_hash: str | None = None
                if req_tokens is not None:
                    ghashes = prefix_hashes_by_group.get(group_idx)
                    if ghashes is None:
                        ghashes = _compute_prefix_hashes(req_tokens, group_bs, group_idx=group_idx)
                        prefix_hashes_by_group[group_idx] = ghashes
                    token_hash = ghashes.get(ordinal)
                if token_hash is None:
                    raw_hash = getattr(block, "block_hash", None)
                    if raw_hash is None:
                        continue
                    token_hash = str(raw_hash)
                kind = self._group_kind(group_idx)
                logical = self._rank0_block_id(start_pos, token_hash, kind)
                if logical in stored:
                    continue
                stored.add(logical)
                blk_tokens: list[int] | None = None
                if req_tokens is not None and start_pos + group_bs <= len(req_tokens):
                    blk_tokens = req_tokens[start_pos:start_pos + group_bs]
                plans.append(
                    SapwoodStorePlan(
                        req_id=request.request_id,
                        logical_block_id=logical,
                        start_pos=start_pos,
                        token_hash=token_hash,
                        token_count=group_bs,
                        kind=kind,
                        gpu_block_ids={group_idx: gpu_id},
                        session_id=sid,
                        tokens=blk_tokens,
                    )
                )
            self._pending_stores.setdefault(request.request_id, []).extend(plans)
            return

        block_size = self._block_size()
        prefix_hashes = (
            _compute_prefix_hashes(req_tokens, block_size)
            if req_tokens is not None
            else {}
        )
        # ordinal -> per-group gpu_block_ids, and token_hash (prefer prefix hash)
        by_ordinal_gpu: dict[int, dict[int, int]] = {}
        by_ordinal_hash: dict[int, str] = {}
        for group_idx, ordinal, block in _iter_group_blocks(blocks):
            if ordinal in skip or (group_idx, ordinal) in skip_pairs:
                continue
            if getattr(block, "is_null", False):
                continue
            gpu_id = getattr(block, "block_id", None)
            if gpu_id is None:
                continue
            gpu_id = int(gpu_id)
            if gpu_id == 0:
                continue
            th = prefix_hashes.get(ordinal)
            if th is None:
                raw_hash = getattr(block, "block_hash", None)
                if raw_hash is None:
                    continue  # cannot compute the logical identity honestly
                th = str(raw_hash)
            by_ordinal_gpu.setdefault(ordinal, {})[group_idx] = gpu_id
            if by_ordinal_hash.get(ordinal) is None:
                by_ordinal_hash[ordinal] = th
        plans = []
        for ordinal in sorted(by_ordinal_gpu):
            token_hash = by_ordinal_hash.get(ordinal)
            if token_hash is None:
                continue
            start_pos = ordinal * block_size
            logical = self._rank0_block_id(start_pos, token_hash, self.base_kind)
            if logical in stored:
                continue
            stored.add(logical)
            blk_tokens = None
            if req_tokens is not None and start_pos + block_size <= len(req_tokens):
                blk_tokens = req_tokens[start_pos:start_pos + block_size]
            plans.append(
                SapwoodStorePlan(
                    req_id=request.request_id,
                    logical_block_id=logical,
                    start_pos=start_pos,
                    token_hash=token_hash,
                    token_count=block_size,
                    kind=self.base_kind,
                    gpu_block_ids=dict(by_ordinal_gpu[ordinal]),
                    session_id=sid,
                    tokens=blk_tokens,
                )
            )
        self._pending_stores.setdefault(request.request_id, []).extend(plans)

    # -- load bookkeeping ───────────────────────────────────────────────────

    def _build_load_plans_hma(
        self,
        request,
        blocks,
        num_external_tokens: int,
    ) -> set[tuple[int, int]]:
        """Plan per-group external KV loads for heterogeneous HMA groups."""
        if num_external_tokens <= 0:
            return set()
        req_tokens = _request_tokens(request)
        computed = int(getattr(request, "num_computed_tokens", 0) or 0)
        external_end = computed + int(num_external_tokens)
        stored_ids = self._stored_ids.setdefault(request.request_id, set())

        # Prefer deterministic content-addressed prefix hashes when tokens exist.
        if req_tokens is not None:
            prefix_hashes_by_group: dict[int, dict[int, str]] = {}
            plans: list[SapwoodLoadPlan] = []
            loaded_pairs: set[tuple[int, int]] = set()
            for group_idx, ordinal, block in _iter_group_blocks(blocks):
                if getattr(block, "is_null", False):
                    continue
                gpu_id = getattr(block, "block_id", None)
                if gpu_id is None:
                    continue
                gpu_id = int(gpu_id)
                if gpu_id == 0:
                    continue
                group_bs = self._block_size_for_group(group_idx)
                start = ordinal * group_bs
                end = start + group_bs
                if end <= computed or start >= external_end:
                    continue
                ghashes = prefix_hashes_by_group.get(group_idx)
                if ghashes is None:
                    ghashes = _compute_prefix_hashes(req_tokens, group_bs, group_idx=group_idx)
                    prefix_hashes_by_group[group_idx] = ghashes
                token_hash = ghashes.get(ordinal)
                if token_hash is None:
                    continue
                kind = self._group_kind(group_idx)
                logical_id = self._rank0_block_id(start, token_hash, kind)
                loaded_pairs.add((group_idx, ordinal))
                stored_ids.add(logical_id)
                plans.append(
                    SapwoodLoadPlan(
                        req_id=request.request_id,
                        logical_block_id=logical_id,
                        start_pos=start,
                        token_count=group_bs,
                        gpu_block_ids={group_idx: gpu_id},
                        token_hash=token_hash,
                        kind=kind,
                    )
                )
            if plans:
                self._pending_loads.setdefault(request.request_id, []).extend(plans)
            return loaded_pairs

        # Fallback: session-indexed lookup when token IDs are unavailable.
        session = self._session(request)
        if not session:
            return set()
        stored_by_key: dict[tuple[str, int], dict] = {}
        for b in session.get("blocks", []) or []:
            try:
                key = (str(b.get("kind", "")), int(b.get("start_pos", 0)))
                if key not in stored_by_key:
                    stored_by_key[key] = b
            except (TypeError, ValueError):
                continue
        if not stored_by_key:
            return set()
        plans = []
        loaded_pairs = set()
        for group_idx, ordinal, block in _iter_group_blocks(blocks):
            if getattr(block, "is_null", False):
                continue
            gpu_id = getattr(block, "block_id", None)
            if gpu_id is None:
                continue
            gpu_id = int(gpu_id)
            if gpu_id == 0:
                continue
            group_bs = self._block_size_for_group(group_idx)
            start = ordinal * group_bs
            end = start + group_bs
            if end <= computed or start >= external_end:
                continue
            kind = self._group_kind(group_idx)
            stored = stored_by_key.get((_shard_kind(kind, 0, self.tp_size), start)) or stored_by_key.get((kind, start))
            if stored is None:
                continue
            logical_id = str(stored.get("block_id", ""))
            if not logical_id:
                continue
            loaded_pairs.add((group_idx, ordinal))
            stored_ids.add(logical_id)
            plans.append(
                SapwoodLoadPlan(
                    req_id=request.request_id,
                    logical_block_id=logical_id,
                    start_pos=start,
                    token_count=int(stored.get("token_count", group_bs)) or group_bs,
                    gpu_block_ids={group_idx: gpu_id},
                    token_hash=stored.get("token_hash"),
                    kind=kind,
                )
            )
        if plans:
            self._pending_loads.setdefault(request.request_id, []).extend(plans)
        return loaded_pairs

    def _build_load_plans(self, request, blocks, num_external_tokens: int) -> set[int]:
        """Plan external KV loads and return the set of loaded block ordinals."""
        if num_external_tokens <= 0:
            return set()
        block_size = self._block_size()
        computed = int(getattr(request, "num_computed_tokens", 0) or 0)
        external_end = computed + int(num_external_tokens)
        req_tokens = _request_tokens(request)
        stored_ids = self._stored_ids.setdefault(request.request_id, set())

        # Collect GPU blocks in [computed, external_end) per ordinal.
        by_ordinal: dict[int, dict[int, int]] = {}
        for group_idx, ordinal, block in _iter_group_blocks(blocks):
            if getattr(block, "is_null", False):
                continue
            gpu_id = getattr(block, "block_id", None)
            if gpu_id is None:
                continue
            gpu_id = int(gpu_id)
            if gpu_id == 0:
                continue
            start = ordinal * block_size
            end = start + block_size
            if end <= computed or start >= external_end:
                continue
            by_ordinal.setdefault(ordinal, {})[group_idx] = gpu_id
        if not by_ordinal:
            return set()

        # Check explicit session entries first if present (supports custom hashes),
        # otherwise derive deterministic prefix-hash block IDs directly.
        stored_by_start: dict[int, dict] = {}
        session = self._session(request)
        if session:
            for b in session.get("blocks", []) or []:
                try:
                    start = int(b.get("start_pos", 0))
                    if start not in stored_by_start:
                        stored_by_start[start] = b
                except (TypeError, ValueError):
                    continue

        prefix_hashes = (
            _compute_prefix_hashes(req_tokens, block_size)
            if req_tokens is not None
            else {}
        )
        plans: list[SapwoodLoadPlan] = []
        loaded_ordinals: set[int] = set()
        for ordinal in sorted(by_ordinal):
            start = ordinal * block_size
            ph = prefix_hashes.get(ordinal)
            stored = stored_by_start.get(start)
            if ph is not None:
                logical_id = self._rank0_block_id(start, ph, self.base_kind)
                token_hash = ph
                token_count = block_size
                # If an explicit session block exists at `start` with a different
                # legacy hash (e.g. seeded directly in tests), check if it was
                # the block matched instead of the prefix-hash block.
                if stored is not None and stored.get("block_id") and stored.get("block_id") != logical_id:
                    presence = self._batch_exists([logical_id])
                    if not (presence and presence.get(logical_id, False)):
                        logical_id = str(stored["block_id"])
                        token_hash = stored.get("token_hash")
                        token_count = int(stored.get("token_count", block_size)) or block_size
            elif stored is not None:
                logical_id = str(stored.get("block_id", ""))
                if not logical_id:
                    continue
                token_hash = stored.get("token_hash")
                token_count = int(stored.get("token_count", block_size)) or block_size
            else:
                continue
            loaded_ordinals.add(ordinal)
            stored_ids.add(logical_id)  # already persisted on server; don't re-store
            plans.append(
                SapwoodLoadPlan(
                    req_id=request.request_id,
                    logical_block_id=logical_id,
                    start_pos=start,
                    token_count=token_count,
                    gpu_block_ids=dict(by_ordinal[ordinal]),
                    token_hash=token_hash,
                    kind=self.base_kind,
                )
            )
        if plans:
            self._pending_loads.setdefault(request.request_id, []).extend(plans)
        return loaded_ordinals

    # -- hooks ──────────────────────────────────────────────────────────────

    def on_new_request(self, request) -> None:
        self._ensure_session(request)

    def _collect_contiguous_candidates(
        self,
        raw_blocks: list[dict],
        computed: int,
        req_tokens: list[int] | None,
    ) -> list[tuple[str, int]]:
        try:
            blocks = sorted(raw_blocks, key=lambda b: int(b.get("start_pos", 0)))
        except (TypeError, ValueError):
            blocks = list(raw_blocks)

        candidates: list[tuple[str, int]] = []
        cursor = computed
        for b in blocks:
            try:
                start = int(b.get("start_pos", 0))
                count = int(b.get("token_count", 0))
            except (TypeError, ValueError):
                continue
            if count <= 0:
                continue
            end = start + count
            if end <= cursor:
                continue  # already locally computed
            if start < cursor:
                continue  # partial overlap — conservatively skip
            if start > cursor:
                break  # gap — non-contiguous; stop

            blk_tokens = b.get("tokens")
            if req_tokens is not None:
                if end > len(req_tokens):
                    break
                if blk_tokens is not None and list(blk_tokens) != req_tokens[start:end]:
                    break

            bid = b.get("block_id")
            if not bid:
                break
            candidates.append((str(bid), count))
            cursor = end
        return candidates

    def _batch_exists(self, candidate_ids: list[str]) -> dict[str, bool] | None:
        if not candidate_ids:
            return {}
        try:
            if hasattr(self._client, "exists_blocks"):
                return self._client.exists_blocks(candidate_ids, self.model_id)
            return {
                bid: bool(self._client.exists_block(bid, self.model_id))
                for bid in candidate_ids
            }
        except _IO_ERRORS as e:
            log.warning("exists_blocks failed: %s", e)
            return None

    def _match_by_prefix_hashes(
        self,
        req_tokens: list[int],
        computed: int,
    ) -> int:
        """Content-addressed prefix lookup across all TP shards and HMA groups.

        Leaves at least 1 token uncomputed (``len(req_tokens) - 1``) as required
        by vLLM's synchronous KV connector path so the engine produces logits.
        """
        max_end = len(req_tokens) - 1
        if max_end <= computed:
            return 0

        if self._has_heterogeneous_groups():
            group_sizes = self._group_block_sizes()
            align = math.lcm(*group_sizes)
            if computed % align != 0:
                # Check per-group alignment; if any group is unaligned, bail out
                if any(computed % bs != 0 for bs in group_sizes):
                    return 0
            # Precompute prefix hashes per group once.
            group_hashes: list[dict[int, str]] = []
            for group_idx, bs in enumerate(group_sizes):
                if computed % bs != 0:
                    return 0
                group_hashes.append(_compute_prefix_hashes(req_tokens, bs, group_idx=group_idx))

            # Query in prefix-order aligned windows so cold HMA prompts
            # short-circuit on the first cache miss instead of checking all blocks.
            blocks_per_align = sum(align // bs for bs in group_sizes) * max(1, self.tp_size)
            window_aligns = max(1, 512 // max(1, blocks_per_align))
            window_tokens = window_aligns * align

            matched_end = computed
            cursor = computed
            while cursor + align <= max_end:
                win_end = min(max_end, cursor + window_tokens)
                # Snap win_end down to a multiple of align (relative to 0)
                win_end = (win_end // align) * align
                if win_end <= cursor:
                    break

                per_group_cands: list[list[tuple[list[str], int]]] = []
                batch_ids: list[str] = []
                for group_idx, bs in enumerate(group_sizes):
                    ghashes = group_hashes[group_idx]
                    kind = self._group_kind(group_idx)
                    cands: list[tuple[list[str], int]] = []
                    ordinal = cursor // bs
                    end_ordinal = win_end // bs
                    while ordinal < end_ordinal:
                        th = ghashes.get(ordinal)
                        if th is None:
                            break
                        shard_ids = self._all_shard_block_ids(ordinal * bs, th, kind)
                        cands.append((shard_ids, bs))
                        batch_ids.extend(shard_ids)
                        ordinal += 1
                    per_group_cands.append(cands)

                if not batch_ids:
                    break
                presence = self._batch_exists(batch_ids)
                if presence is None:
                    break

                group_totals: list[int] = []
                for cands in per_group_cands:
                    gtotal = 0
                    for shard_ids, count in cands:
                        if not all(presence.get(bid, False) for bid in shard_ids):
                            break
                        gtotal += count
                    group_totals.append(gtotal)

                win_matched = min(group_totals) if group_totals else 0
                end_aligned = ((cursor + win_matched) // align) * align
                matched_end = max(matched_end, end_aligned)
                if end_aligned < win_end:
                    break
                cursor = win_end

            return max(0, matched_end - computed)

        bs = self._block_size()
        if bs <= 0 or computed % bs != 0:
            return 0
        hashes = _compute_prefix_hashes(req_tokens, bs)
        cands = []
        ordinal = computed // bs
        while (ordinal + 1) * bs <= max_end:
            th = hashes.get(ordinal)
            if th is None:
                break
            shard_ids = self._all_shard_block_ids(ordinal * bs, th, self.base_kind)
            cands.append((shard_ids, bs))
            ordinal += 1
        if not cands:
            return 0
        # Query in prefix-order windows sized to fit a single protocol frame so
        # long prompts short-circuit on the first cache miss.
        batch_blocks = max(1, 512 // max(1, self.tp_size))
        total = 0
        for start_i in range(0, len(cands), batch_blocks):
            batch = cands[start_i:start_i + batch_blocks]
            batch_ids = [bid for shard_ids, _ in batch for bid in shard_ids]
            presence = self._batch_exists(batch_ids)
            if presence is None:
                return total
            for shard_ids, count in batch:
                if not all(presence.get(bid, False) for bid in shard_ids):
                    return total
                total += count
        return total

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        """Return ``(tokens the server can provide beyond num_computed_tokens,
        load_kv_async=False)``.

        When ``prompt_token_ids`` are available, checks global content-addressed
        prefix hashes across all TP shards (and all HMA groups) in a single
        batched ``exists_blocks`` round-trip — working seamlessly for standard
        OpenAI clients without ``session_id``. Falls back to session-indexed
        lookup when needed.
        """
        if getattr(request, "skip_reading_external_kv", False):
            return 0, False
        computed = int(num_computed_tokens)
        req_tokens = _request_tokens(request)

        # 1) Content-addressed prefix lookup (works for any OpenAI request, no session needed)
        if req_tokens is not None:
            prefix_matched = self._match_by_prefix_hashes(req_tokens, computed)
            if prefix_matched > 0:
                log.info(
                    "SapwoodScheduler: prefix cache hit of %d tokens (after %d local) for req=%s",
                    prefix_matched, computed, getattr(request, "request_id", "?"),
                )
                return int(prefix_matched), False

        # 2) Session-indexed fallback (for explicit session_id / custom block hashes)
        session = self._session(request)
        if not session:
            return 0, False
        raw_blocks = session.get("blocks", []) or []

        if self._has_heterogeneous_groups():
            group_sizes = self._group_block_sizes()
            align = math.lcm(*group_sizes)
            by_kind: dict[str, list[dict]] = {}
            for b in raw_blocks:
                by_kind.setdefault(str(b.get("kind", "")), []).append(b)
            per_group_candidates: list[list[tuple[str, int]]] = []
            all_ids: list[str] = []
            for group_idx in range(len(group_sizes)):
                gkind = self._group_kind(group_idx)
                skind = _shard_kind(gkind, 0, self.tp_size)
                cands = self._collect_contiguous_candidates(
                    by_kind.get(skind) or by_kind.get(gkind, []),
                    computed,
                    req_tokens,
                )
                if not cands:
                    return 0, False
                per_group_candidates.append(cands)
                all_ids.extend(bid for bid, _ in cands)
            presence = self._batch_exists(all_ids)
            if presence is None:
                return 0, False
            group_totals: list[int] = []
            for cands in per_group_candidates:
                gtotal = 0
                for bid, count in cands:
                    if not presence.get(bid, False):
                        break
                    gtotal += count
                group_totals.append(gtotal)
            matched = min(group_totals) if group_totals else 0
            end_aligned = ((computed + matched) // align) * align
            aligned_new = max(0, end_aligned - computed)
            return int(aligned_new), False

        candidates = self._collect_contiguous_candidates(raw_blocks, computed, req_tokens)
        if not candidates:
            return 0, False

        presence = self._batch_exists([bid for bid, _ in candidates])
        if presence is None:
            return 0, False

        total = 0
        for bid, count in candidates:
            if not presence.get(bid, False):
                break
            total += count
        return int(total), False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if self._has_heterogeneous_groups():
            loaded_pairs = self._build_load_plans_hma(request, blocks, num_external_tokens)
            self._build_store_plans(request, blocks, skip_group_ordinals=loaded_pairs)
        else:
            loaded_ordinals = self._build_load_plans(request, blocks, num_external_tokens)
            self._build_store_plans(request, blocks, skip_ordinals=loaded_ordinals)

    def build_connector_meta(self, scheduler_output):
        store_plans: list[SapwoodStorePlan] = []
        load_plans: list[SapwoodLoadPlan] = []
        for plans in self._pending_stores.values():
            store_plans.extend(plans)
        for plans in self._pending_loads.values():
            load_plans.extend(plans)
        self._pending_stores.clear()
        self._pending_loads.clear()
        return SapwoodConnectorMetadata(store_plan=store_plans, load_plan=load_plans)

    def request_finished(self, request, block_ids):
        req_id = getattr(request, "request_id", None)
        if req_id is not None:
            self._sessions.pop(req_id, None)
            self._stored_ids.pop(req_id, None)
            self._pending_stores.pop(req_id, None)
            self._pending_loads.pop(req_id, None)
        # No blocking work here; stores happen worker-side during execution.
        return False, None

    def request_finished_all_groups(
        self,
        request,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        return self.request_finished(request, block_ids)

    def shutdown(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass


def _ordinal_in_group(blocks, group_idx: int, block) -> int | None:
    """Return the ordinal (index) of *block* within its group list."""
    try:
        group = _group_blocks(blocks, group_idx)
        for i, candidate in enumerate(group):
            if candidate is block or (
                getattr(candidate, "block_id", None) == getattr(block, "block_id", None)
                and getattr(candidate, "block_hash", None) == getattr(block, "block_hash", None)
            ):
                return i
        return None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# The connector (vLLM-facing)
# ---------------------------------------------------------------------------


if _VLLM_AVAILABLE:

    class SapwoodKVConnector(KVConnectorBase_V1, SupportsHMA):  # type: ignore[misc]
        """vLLM KV connector (HMA-compatible, TP-sharded, content-addressed) —
        store computed blocks to sapwood; load cached blocks on resume.
        """

        def __init__(self, vllm_config, role, kv_cache_config):
            super().__init__(vllm_config, role, kv_cache_config)
            server_config = _read_server_config(vllm_config)
            if role == KVConnectorRole.SCHEDULER:
                self.connector_scheduler = SapwoodScheduler(vllm_config, kv_cache_config, server_config)
                self.connector_worker = None
            else:
                self.connector_worker = SapwoodWorker(vllm_config, kv_cache_config, server_config)
                self.connector_scheduler = None

        # -- Worker side --

        def register_kv_caches(self, kv_caches: dict[str, Any]) -> None:
            if self.connector_worker is not None:
                self.connector_worker.register_kv_caches(kv_caches)

        def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
            super().bind_connector_metadata(connector_metadata)
            if self.connector_worker is not None and isinstance(
                connector_metadata, SapwoodConnectorMetadata
            ):
                self.connector_worker.set_metadata(connector_metadata)

        def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
            if self.connector_worker is None:
                return
            meta = self._connector_metadata
            if isinstance(meta, SapwoodConnectorMetadata):
                if self.connector_worker._pending is not meta:
                    self.connector_worker.set_metadata(meta)
                self.connector_worker.start_load_kv(forward_context)

        def wait_for_layer_load(self, layer_name: str) -> None:
            if self.connector_worker is not None:
                self.connector_worker.wait_for_layer_load(layer_name)

        def save_kv_layer(self, layer_name: str, kv_layer: Any, attn_metadata: Any, **kwargs: Any) -> None:
            if self.connector_worker is None:
                return
            meta = getattr(self, "_connector_metadata", None)
            if self.connector_worker._pending is None and isinstance(meta, SapwoodConnectorMetadata):
                self.connector_worker.set_metadata(meta)
            self.connector_worker.save_kv_layer(layer_name, kv_layer, attn_metadata)

        def wait_for_save(self) -> None:
            if self.connector_worker is not None:
                self.connector_worker.wait_for_save()

        def shutdown(self) -> None:
            if self.connector_worker is not None:
                self.connector_worker.shutdown()
            if self.connector_scheduler is not None:
                self.connector_scheduler.shutdown()

        # -- Scheduler side --

        def on_new_request(self, request) -> None:
            if self.connector_scheduler is not None:
                self.connector_scheduler.on_new_request(request)

        def get_num_new_matched_tokens(self, request, num_computed_tokens):
            if self.connector_scheduler is not None:
                return self.connector_scheduler.get_num_new_matched_tokens(
                    request, num_computed_tokens
                )
            return 0, False

        def update_state_after_alloc(self, request, blocks, num_external_tokens):
            if self.connector_scheduler is not None:
                self.connector_scheduler.update_state_after_alloc(
                    request, blocks, num_external_tokens
                )

        def build_connector_meta(self, scheduler_output):
            if self.connector_scheduler is not None:
                return self.connector_scheduler.build_connector_meta(scheduler_output)
            return SapwoodConnectorMetadata()

        def request_finished(self, request, block_ids):
            if self.connector_scheduler is not None:
                return self.connector_scheduler.request_finished(request, block_ids)
            return False, None

        def request_finished_all_groups(
            self,
            request,
            block_ids: tuple[list[int], ...],
        ) -> tuple[bool, dict[str, Any] | None]:
            if self.connector_scheduler is not None:
                return self.connector_scheduler.request_finished_all_groups(
                    request, block_ids
                )
            return False, None

else:  # vLLM absent

    class SapwoodKVConnector(object):  # type: ignore[no-redef]
        """Placeholder — see module docstring. vLLM is not installed."""

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "sapwood.vllm_adapter requires vLLM; it is not installed."
            )
