"""vLLM plugin integration (KV connector) — real API, UNVERIFIED.

vLLM 0.34.0rc1+ / 0.35 nightly.

This module subclasses the real ``KVConnectorBase_V1`` and ``SupportsHMA`` and
wires the sapwood disk cache in as the external KV tier for a vLLM worker. It
is deliberately a narrow bridge:

* **Store** (worker): as blocks are computed, the per-layer page bytes for
  the blocks in the current store plan are shipped to the sapwood server.
  Each logical block is a self-contained payload (one page per registered
  layer in the matching group(s)), so a single block carries everything needed
  to resume it.
* **Load** (worker): at the start of a forward pass, the blocks in the
  current load plan are fetched from the server in a batch and written into
  the paged KV buffer. The scheduler drives this through
  ``get_num_new_matched_tokens``.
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

Unavailable / unverified honest status
--------------------------------------
The signatures are taken from ``vllm/distributed/kv_transfer/kv_connector/v1/base.py``
in vLLM 0.34+, but end-to-end KV resume accuracy against a real model is
**NOT YET VERIFIED** in this environment.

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

import logging
import math
import os
import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .config import resolve_auth_token
from .protocol import KVCacheClient
from .storage import block_id_for

log = logging.getLogger("sapwood.vllm_adapter")

_IO_ERRORS = (RuntimeError, ConnectionError, OSError, TimeoutError)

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
# Configuration (read from kv_connector_extra_config)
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


def _read_server_config(vllm_config) -> dict[str, Any]:
    extra = _extra_config(vllm_config)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    tp_size = int(extra.get("tp_size", getattr(parallel_config, "tensor_parallel_size", 1) or 1))
    tp_rank = int(extra.get("tp_rank", getattr(parallel_config, "rank", 0) or 0))
    base_kind = str(extra.get("kind", "kv"))
    kind = f"{base_kind}:tp{tp_rank}of{tp_size}" if tp_size > 1 else base_kind
    raw_token = extra.get("auth_token") or os.environ.get("SAPWOOD_AUTH_TOKEN") or None
    raw_token_file = extra.get("auth_token_file") or os.environ.get("SAPWOOD_AUTH_TOKEN_FILE") or None
    auth_token = resolve_auth_token(raw_token, raw_token_file)
    return {
        "host": str(extra.get("server_host", "127.0.0.1")),
        "port": int(extra.get("server_port", 7676)),
        "timeout": float(extra.get("timeout", 60.0)),
        "model_id": str(extra.get("model_id", "unknown")),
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


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b if b else 0


# ---------------------------------------------------------------------------
# Worker side
# ---------------------------------------------------------------------------


class SapwoodWorker:
    """Worker-side helper: keeps the paged KV tensors, serializes computed
    blocks to the sapwood server, and rehydrates cached blocks into the paged
    buffer on load.

    Unverified: not run against a real engine.
    """

    def __init__(self, vllm_config, kv_cache_config, server_config: dict[str, Any]):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.server_config = server_config
        self.model_id = server_config["model_id"]
        self.kind = server_config["kind"]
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
        for entry in self._pending.store_plan:
            pages = self._store_buffers.pop(entry.logical_block_id, None)
            if not pages:
                continue
            payload = _bundle_pages(pages)
            try:
                resp = self._client.store_block(
                    block_id=entry.logical_block_id,
                    model_id=self.model_id,
                    start_pos=entry.start_pos,
                    kind=entry.kind,
                    token_hash=entry.token_hash,
                    token_count=entry.token_count,
                    session_id=getattr(entry, "session_id", None),
                    payload=payload,
                    tokens=getattr(entry, "tokens", None),
                )
                if resp.get("status") != "ok":
                    log.warning(
                        "sapwood server rejected store_block %s: %s",
                        entry.logical_block_id, resp.get("message"),
                    )
            except _IO_ERRORS as e:
                # Never crash the engine for a cache-store failure; a later
                # resume simply misses the block and recomputes.
                log.warning("store_block %s failed: %s", entry.logical_block_id, e)
                continue
        self._store_buffers.clear()
        self._pending = None

    # -- load path ──────────────────────────────────────────────────────────

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        if self._pending is None or not self._pending.load_plan:
            return
        if self.kv_caches is None:
            return
        load_plan = self._pending.load_plan
        loaded_map: dict[str, tuple[dict, bytes]] = {}
        try:
            if hasattr(self._client, "load_blocks"):
                loaded_map = self._client.load_blocks(
                    [entry.logical_block_id for entry in load_plan],
                    self.model_id,
                )
            else:
                for entry in load_plan:
                    meta, payload = self._client.load_block(entry.logical_block_id, self.model_id)
                    if meta and payload:
                        loaded_map[entry.logical_block_id] = (meta, payload)
        except _IO_ERRORS as e:
            log.warning("batch load_blocks failed: %s", e)
            return

        for entry in load_plan:
            item = loaded_map.get(entry.logical_block_id)
            if item is None:
                log.warning("load_block %s returned empty/missing payload", entry.logical_block_id)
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

    def wait_for_layer_load(self, layer_name: str) -> None:
        # Loads complete synchronously in this connector.
        return

    def shutdown(self) -> None:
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
    request touches) and which are loaded (resume). Unverified."""

    def __init__(self, vllm_config, kv_cache_config, server_config: dict[str, Any]):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.server_config = server_config
        self.model_id = server_config["model_id"]
        self.kind = server_config["kind"]
        self._client = _make_client(server_config)
        # request_id -> session_id
        self._sessions: dict[str, str] = {}
        # request_id -> set of logical_block_ids already stored
        self._stored_ids: dict[str, set[str]] = {}
        # request_id -> list of newly planned blocks (accumulated per step)
        self._pending_stores: dict[str, list[SapwoodStorePlan]] = {}
        self._pending_loads: dict[str, list[SapwoodLoadPlan]] = {}

    # -- session bookkeeping ────────────────────────────────────────────────

    def _session_for(self, request) -> str:
        params = getattr(request, "kv_transfer_params", None) or {}
        sid = params.get("session_id") or request.request_id
        self._sessions[request.request_id] = sid
        return sid

    def _session(self, request) -> dict | None:
        sid = self._sessions.get(request.request_id) or self._session_for(request)
        if not sid:
            return None
        try:
            sess = self._client.get_session(sid)
            return sess or None
        except _IO_ERRORS as e:
            log.warning("get_session(%s) failed: %s", sid, e)
            return None

    def _ensure_session(self, request) -> str:
        sid = self._session_for(request)
        try:
            existing = self._client.get_session(sid)
            if not existing:
                self._client.create_session(model_id=self.model_id, session_id=sid)
        except _IO_ERRORS as e:
            log.warning("ensure_session(%s) failed: %s", sid, e)
        return sid

    # -- block size discovery ───────────────────────────────────────────────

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
        return f"{self.kind}:g{group_idx}"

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
        req_tokens = _request_tokens(request)
        skip = skip_ordinals or set()
        skip_pairs = skip_group_ordinals or set()

        if self._has_heterogeneous_groups():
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
                hash_val = getattr(block, "block_hash", None)
                if hash_val is None:
                    continue
                group_bs = self._block_size_for_group(group_idx)
                start_pos = ordinal * group_bs
                kind = self._group_kind(group_idx)
                token_hash = str(hash_val)
                logical = block_id_for(self.model_id, start_pos, token_hash, kind)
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
        # ordinal -> per-group gpu_block_ids, and token_hash (first-seen).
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
            hash_val = getattr(block, "block_hash", None)
            if hash_val is None:
                continue  # cannot compute the logical identity honestly
            by_ordinal_gpu.setdefault(ordinal, {})[group_idx] = gpu_id
            if by_ordinal_hash.get(ordinal) is None:
                by_ordinal_hash[ordinal] = str(hash_val)
        plans = []
        for ordinal in sorted(by_ordinal_gpu):
            token_hash = by_ordinal_hash.get(ordinal)
            if token_hash is None:
                continue
            start_pos = ordinal * block_size
            logical = block_id_for(self.model_id, start_pos, token_hash, self.kind)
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
                    kind=self.kind,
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
        computed = int(getattr(request, "num_computed_tokens", 0) or 0)
        external_end = computed + int(num_external_tokens)
        plans: list[SapwoodLoadPlan] = []
        loaded_pairs: set[tuple[int, int]] = set()
        stored_ids = self._stored_ids.setdefault(request.request_id, set())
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
            stored = stored_by_key.get((self._group_kind(group_idx), start))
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
        session = self._session(request)
        if not session:
            return set()
        stored_by_start: dict[int, dict] = {}
        for b in session.get("blocks", []) or []:
            try:
                start = int(b.get("start_pos", 0))
                if start not in stored_by_start:
                    stored_by_start[start] = b
            except (TypeError, ValueError):
                continue
        if not stored_by_start:
            return set()
        computed = int(getattr(request, "num_computed_tokens", 0) or 0)
        external_end = computed + int(num_external_tokens)
        # per ordinal -> per-group gpu_block_ids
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
        plans: list[SapwoodLoadPlan] = []
        loaded_ordinals: set[int] = set()
        stored_ids = self._stored_ids.setdefault(request.request_id, set())
        for ordinal in sorted(by_ordinal):
            start = ordinal * block_size
            stored = stored_by_start.get(start)
            if stored is None:
                continue
            logical_id = str(stored.get("block_id", ""))
            if not logical_id:
                continue
            loaded_ordinals.add(ordinal)
            stored_ids.add(logical_id)  # already persisted on server; don't re-store
            plans.append(
                SapwoodLoadPlan(
                    req_id=request.request_id,
                    logical_block_id=logical_id,
                    start_pos=start,
                    token_count=int(stored.get("token_count", block_size)) or block_size,
                    gpu_block_ids=dict(by_ordinal[ordinal]),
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

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        """Return (tokens the server can provide beyond num_computed_tokens,
        load_kv_async=False).

        Verifies contiguous position alignment, token prefix equality (when
        available), and server-side block existence in a single batched
        ``exists_blocks`` round-trip. Under heterogeneous HMA groups, matches
        each group independently and aligns to the LCM of all group block sizes.
        """
        if getattr(request, "skip_reading_external_kv", False):
            return 0, False
        session = self._session(request)
        if not session:
            return 0, False
        computed = int(num_computed_tokens)
        req_tokens = _request_tokens(request)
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
                cands = self._collect_contiguous_candidates(
                    by_kind.get(self._group_kind(group_idx), []),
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
            # Align end position to LCM of all group block sizes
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
        """vLLM KV connector (HMA-compatible) — store computed blocks to
        sapwood; load cached blocks on resume.

        UNVERIFIED: not run against a real engine. See module docstring.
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
