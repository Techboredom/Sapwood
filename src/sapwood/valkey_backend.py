"""Optional Valkey-backed storage backend (remote, network-shared).

The disk backend remains the default, fully-tested path. This module adds a
*second* backend that persists the same logical model — KV block blobs and the
per-session index — in a Valkey server instead of local files. Point vLLM's
connectors at one `sapwood-kv-server` and every instance sees the same store:
that is the "remote storage" option.

The backend talks to a Valkey server over a minimal, stdlib-only RESP2 client
(``valkey_client.py``) — no third-party dependency. When using a binary-capable
client (``get_bytes``), blocks are stored as compact binary frames
(``b"SWB2" + u32(meta_len) + meta_json + raw_payload``) with zero base64
overhead; string-only injected clients fall back to v1 JSON
``{"v": 1, "meta": ..., "payload": "<base64>"}`` and both formats are read
transparently. All stored blocks include a CRC32 checksum verified on load.

Keys:

* ``sb:blk:<model_slug>:<block_id>`` -> binary v2 frame or v1 JSON doc
* ``sb:sess:<session_id>`` -> JSON session descriptor

Session listing uses ``SCAN`` (falling back to ``KEYS`` on minimal test fakes).
Concurrency: within a single ``CacheServer`` process, ``ValkeyClient`` and
``ValkeySessionIndex`` synchronize via locks; across multiple independent
processes ``append_block`` remains read-modify-write while ``create`` uses
atomic ``SET NX``.
"""

from __future__ import annotations

import base64
import json
import secrets
import struct
import threading
from urllib.parse import unquote, urlsplit

from .storage import (
    BlockCorruptedError,
    BlockNotFoundError,
    SessionNotFoundError,
    StorageError,
    _logical_total_tokens,
    model_slug,
    payload_crc32,
    utc_now,
    validate_block_id,
    validate_session_id,
    verify_payload_integrity,
)

KEY_PREFIX = "sb:"
_BINARY_MAGIC = b"SWB2"
_SUPPORTED_SCHEMES = {"redis", "rediss", "valkey", "valkeys"}


def make_backend(config, client=None) -> tuple:
    """Return (ValkeyBlockStore, ValkeySessionIndex) for a ServerConfig.

    ``config.valkey_url`` accepts ``redis://``, ``rediss://``, ``valkey://``,
    or ``valkeys://`` URLs with optional ``user:password`` and ``/db`` index.
    An optional ``client`` can be injected for testing; production callers get
    a real ``ValkeyClient``.
    """
    client = client if client is not None else _client_from_url(
        getattr(config, "valkey_url", "redis://127.0.0.1:6379/0")
    )
    ttl = getattr(config, "block_ttl_seconds", None)
    return ValkeyBlockStore(client, ttl_seconds=ttl), ValkeySessionIndex(client)


def _client_from_url(url: str, timeout: float = 10.0):
    """Build a ValkeyClient from a redis:// / valkey:// URL."""
    from .valkey_client import ValkeyClient

    parts = urlsplit(url)
    scheme = (parts.scheme or "redis").lower()
    if scheme not in _SUPPORTED_SCHEMES:
        raise ValueError(f"unsupported Valkey URL scheme: {scheme!r}")
    host = parts.hostname or "127.0.0.1"
    port = parts.port or 6379
    username = unquote(parts.username) if parts.username is not None else None
    password = unquote(parts.password) if parts.password is not None else None
    db = 0
    path = (parts.path or "").strip("/")
    if path:
        try:
            db = int(path)
        except ValueError as e:
            raise ValueError(f"invalid Valkey db index in URL: {path!r}") from e
        if db < 0:
            raise ValueError(f"invalid Valkey db index in URL: {db!r}")
    use_tls = scheme in ("rediss", "valkeys")
    return ValkeyClient(
        host=host,
        port=port,
        timeout=timeout,
        username=username,
        password=password,
        db=db,
        use_tls=use_tls,
    )


def _iter_keys(client, pattern: str) -> list[str]:
    """Prefer non-blocking SCAN; fall back to KEYS for minimal test fakes."""
    if hasattr(client, "scan"):
        return list(client.scan(pattern))
    return list(client.keys(pattern))


def _block_key(model_id: str, block_id: str) -> str:
    safe_id = validate_block_id(block_id)
    return f"{KEY_PREFIX}blk:{model_slug(model_id)}:{safe_id}"


def _session_key(session_id: str) -> str:
    return f"{KEY_PREFIX}sess:{validate_session_id(session_id)}"


def _encode_binary_block(meta: dict, payload: bytes) -> bytes:
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    return _BINARY_MAGIC + struct.pack(">I", len(meta_bytes)) + meta_bytes + payload


def _decode_block_doc(raw: str | bytes | None, block_id: str = "") -> tuple[dict, bytes] | None:
    if raw is None:
        return None
    try:
        if isinstance(raw, (bytes, bytearray)):
            if raw[:4] == _BINARY_MAGIC and len(raw) >= 8:
                meta_len = struct.unpack(">I", raw[4:8])[0]
                meta_end = 8 + meta_len
                if meta_end > len(raw):
                    raise BlockCorruptedError("corrupted binary block frame")
                meta = json.loads(bytes(raw[8:meta_end]).decode("utf-8"))
                payload = bytes(raw[meta_end:])
                verify_payload_integrity(meta, payload, block_id)
                return meta, payload
            doc = json.loads(bytes(raw).decode("utf-8"))
        else:
            doc = json.loads(raw)
        payload = base64.b64decode(doc["payload"])
        meta = doc["meta"]
    except BlockCorruptedError:
        raise
    except Exception as e:
        raise BlockCorruptedError(f"block {block_id}: decode error: {e}") from e
    verify_payload_integrity(meta, payload, block_id)
    return meta, payload


class ValkeyBlockStore:
    """Valkey-backed store with the same interface as storage.BlockStore."""

    def __init__(self, client, *, ttl_seconds: float | None = None):
        # client is an injected client (tests) — production callers pass a real one.
        self._client = client
        self._ttl_seconds = int(ttl_seconds) if ttl_seconds is not None else None

    def _get_raw(self, key: str) -> str | bytes | None:
        if hasattr(self._client, "get_bytes"):
            return self._client.get_bytes(key)
        return self._client.get(key)

    def _set_value(self, key: str, value: str | bytes) -> None:
        if self._ttl_seconds is not None:
            try:
                self._client.set(key, value, ex=self._ttl_seconds)
                return
            except TypeError:
                pass
        self._client.set(key, value)

    def store(self, *, block_id: str, model_id: str, start_pos: int, kind: str,
              token_hash: str, token_count: int, payload: bytes,
              tokens: list[int] | None = None) -> dict:
        safe_id = validate_block_id(block_id)
        meta: dict = {
            "block_id": safe_id,
            "model_id": model_id,
            "start_pos": int(start_pos),
            "kind": str(kind),
            "token_hash": str(token_hash),
            "token_count": int(token_count),
            "size_bytes": len(payload),
            "crc32": payload_crc32(payload),
            "created_at": utc_now(),
        }
        if tokens is not None:
            meta["tokens"] = [int(t) for t in tokens]
        key = _block_key(model_id, safe_id)
        if hasattr(self._client, "get_bytes"):
            self._set_value(key, _encode_binary_block(meta, payload))
        else:
            doc = {
                "v": 1,
                "meta": meta,
                "payload": base64.b64encode(payload).decode("ascii"),
            }
            self._set_value(key, json.dumps(doc))
        return meta

    def load(self, block_id: str, model_id: str | None = None) -> tuple[dict, bytes]:
        safe_id = validate_block_id(block_id)
        if model_id is not None:
            raw = self._get_raw(_block_key(model_id, safe_id))
            loaded = _decode_block_doc(raw, safe_id)
            if loaded is None:
                raise BlockNotFoundError(safe_id)
            return loaded
        # search all model shards
        pattern = f"{KEY_PREFIX}blk:*:{safe_id}"
        for raw_key in _iter_keys(self._client, pattern):
            raw = self._get_raw(raw_key)
            loaded = _decode_block_doc(raw, safe_id)
            if loaded is not None:
                return loaded
        raise BlockNotFoundError(safe_id)

    def exists(self, block_id: str, model_id: str | None = None) -> bool:
        try:
            safe_id = validate_block_id(block_id)
        except BlockNotFoundError:
            return False
        if model_id is not None:
            return bool(self._client.exists(_block_key(model_id, safe_id)))
        pattern = f"{KEY_PREFIX}blk:*:{safe_id}"
        return bool(_iter_keys(self._client, pattern))

    def delete(self, block_id: str, model_id: str | None = None) -> bool:
        try:
            safe_id = validate_block_id(block_id)
        except BlockNotFoundError:
            return False
        if model_id is not None:
            return bool(self._client.delete(_block_key(model_id, safe_id)))
        pattern = f"{KEY_PREFIX}blk:*:{safe_id}"
        keys = _iter_keys(self._client, pattern)
        if not keys:
            return False
        return bool(self._client.delete(*keys))

    def size_bytes(self, block_id: str, model_id: str | None = None) -> int:
        meta, _ = self.load(block_id, model_id)
        return int(meta["size_bytes"])

    def delete_keys(self, keys: list[str], *, batch_size: int = 512) -> int:
        """Delete raw Valkey keys in batches (used by ``gc_orphans``)."""
        if not keys:
            return 0
        removed = 0
        for i in range(0, len(keys), batch_size):
            batch = keys[i:i + batch_size]
            removed += int(self._client.delete(*batch))
        return removed

    def list_blocks(self, model_id: str | None = None) -> list[dict]:
        """List stored block keys (for GC/inspection)."""
        prefix = f"{KEY_PREFIX}blk:"
        pattern = f"{prefix}{model_slug(model_id)}:*" if model_id is not None else f"{prefix}*"
        entries: list[dict] = []
        for key in _iter_keys(self._client, pattern):
            if not key.startswith(prefix):
                continue
            rest = key[len(prefix):]
            parts = rest.split(":", 1)
            if len(parts) != 2:
                continue
            slug, bid = parts
            entries.append({
                "block_id": bid,
                "model_slug": slug,
                "model_id": model_id,
                "key": key,
                "size_bytes": 0,
            })
        return entries


class ValkeySessionIndex:
    """Valkey-backed session index (same interface as storage.SessionIndex)."""

    def __init__(self, client):
        # client is an injected client (tests) — production callers pass a real one.
        self._client = client
        self._lock = threading.RLock()

    # -- helpers -----------------------------------------------------------
    def _get(self, session_id: str) -> dict | None:
        raw = self._client.get(_session_key(session_id))
        if raw is None:
            return None
        return json.loads(raw)

    def _write(self, session: dict) -> None:
        session["updated_at"] = utc_now()
        self._client.set(_session_key(session["session_id"]), json.dumps(session))

    # -- CRUD --------------------------------------------------------------
    def create(self, model_id: str, session_id: str | None = None,
               title: str | None = None) -> dict:
        session_id = session_id or f"sess_{secrets.token_hex(8)}"
        safe = validate_session_id(session_id)
        key = _session_key(safe)
        now = utc_now()
        session = {
            "session_id": safe,
            "model_id": model_id,
            "title": title or safe,
            "created_at": now,
            "updated_at": now,
            "state": "active",
            "total_tokens": 0,
            "blocks": [],
        }
        written = self._client.set(key, json.dumps(session), nx=True)
        if not written:
            raise StorageError(f"session already exists: {safe}")
        return session

    def get(self, session_id: str) -> dict:
        session = self._get(session_id)
        if session is None:
            raise SessionNotFoundError(session_id)
        return session

    def list(self, model_id: str | None = None, state: str | None = None) -> list[dict]:
        out = []
        for raw_key in _iter_keys(self._client, f"{KEY_PREFIX}sess:*"):
            raw = self._client.get(raw_key)
            if raw is None:
                continue
            try:
                s = json.loads(raw)
            except Exception:
                continue
            if model_id and s.get("model_id") != model_id:
                continue
            if state and s.get("state") != state:
                continue
            out.append(s)
        out.sort(key=lambda s: s.get("updated_at", ""), reverse=True)
        return out

    def append_block(self, session_id: str, block_descriptor: dict) -> dict:
        with self._lock:
            session = self.get(session_id)  # raises if missing
            if any(b["block_id"] == block_descriptor["block_id"] for b in session["blocks"]):
                return session  # idempotent
            descriptor: dict = {
                "block_id": block_descriptor["block_id"],
                "start_pos": int(block_descriptor["start_pos"]),
                "token_count": int(block_descriptor.get("token_count", 0)),
                "kind": str(block_descriptor.get("kind", "prefix")),
                "created_at": utc_now(),
            }
            if block_descriptor.get("token_hash") is not None:
                descriptor["token_hash"] = str(block_descriptor["token_hash"])
            toks = block_descriptor.get("tokens")
            if toks is not None:
                descriptor["tokens"] = [int(t) for t in toks]
            session["blocks"].append(descriptor)
            session["total_tokens"] = _logical_total_tokens(session["blocks"])
            self._write(session)
            return session

    def update(self, session_id: str, **fields) -> dict:
        with self._lock:
            session = self.get(session_id)
            for k, v in fields.items():
                if k in ("session_id", "blocks", "created_at"):
                    continue
                session[k] = v
            self._write(session)
            return session

    def delete(self, session_id: str) -> bool:
        return bool(self._client.delete(_session_key(session_id)))

    def summary(self, session_id: str) -> dict:
        s = self.get(session_id)
        return {
            "session_id": s["session_id"],
            "model_id": s["model_id"],
            "state": s["state"],
            "total_tokens": s["total_tokens"],
            "num_blocks": len(s["blocks"]),
            "created_at": s["created_at"],
            "updated_at": s["updated_at"],
        }
