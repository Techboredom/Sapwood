"""Network cache server.

Owns the disk store and serves the framed protocol to any number of
clients (one thread per connection). Intended to be the single writer/reader
for a given disk directory — run it once, point the vLLM connectors at it, and
all instances share the same blocks and sessions.

Supports optional TLS (including mTLS) and shared-secret token authentication.
"""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
import selectors
import signal
import socket
import ssl
import sys
import threading
import time
from urllib.parse import urlsplit, urlunsplit

from .protocol import (
    MAX_HEADER_BYTES,
    MAX_PAYLOAD_BYTES,
    KVCacheClient,
    build_server_ssl_context,
    recv_message,
    send_message,
)
from .storage import (
    BlockCorruptedError,
    BlockNotFoundError,
    BlockStore,
    SessionIndex,
    SessionNotFoundError,
    StorageError,
    block_id_for,
    gc_orphans,
    validate_block_id,
)
from .config import ServerConfig, resolve_auth_token

log = logging.getLogger("sapwood.server")


def _env_int(name: str, default: int | None) -> int | None:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    return int(val)


def _env_float(name: str, default: float | None) -> float | None:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    return float(val)


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _verify_token(provided: object, expected: str) -> bool:
    if not isinstance(provided, str) or not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _redact_url(url: str) -> str:
    """Strip username/password from a URL before logging."""
    try:
        parts = urlsplit(url)
        if parts.username is None and parts.password is None:
            return url
        host = parts.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        netloc = f"***@{host}" if host else "***"
        if parts.port is not None:
            netloc = f"{netloc}:{parts.port}"
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except Exception:
        return "<redacted-url>"


class CacheService:
    """Request handler logic, decoupled from any transport so it is testable."""

    def __init__(
        self,
        store: BlockStore,
        sessions: SessionIndex,
        *,
        max_cache_bytes: int | None = None,
        block_ttl_seconds: float | None = None,
    ):
        self.store = store
        self.sessions = sessions
        self.max_cache_bytes = max_cache_bytes
        self.block_ttl_seconds = block_ttl_seconds
        self._last_ttl_sweep = time.monotonic()
        self._started_at = time.monotonic()
        self._stats_lock = threading.Lock()
        self._stats: dict[str, int] = {
            "stores_total": 0,
            "loads_hit": 0,
            "loads_miss": 0,
            "loads_corrupted": 0,
            "exists_hit": 0,
            "exists_miss": 0,
            "evictions_total": 0,
            "gc_runs_total": 0,
        }
        self._active_connections_fn = None

    def _inc_stat(self, key: str, delta: int = 1) -> None:
        if delta == 0:
            return
        with self._stats_lock:
            self._stats[key] = self._stats.get(key, 0) + delta

    def stats(self) -> dict:
        """Return a JSON-serializable snapshot of cache server health & counters."""
        with self._stats_lock:
            counters = dict(self._stats)
        blocks = self.store.list_blocks()
        total_blocks = len(blocks)
        total_bytes = getattr(self.store, "total_bytes", None)
        if total_bytes is None:
            total_bytes = sum(int(e.get("size_bytes", 0)) for e in blocks)
        try:
            session_count = len(self.sessions.list())
        except Exception:
            session_count = 0
        active_conns = 0
        if callable(self._active_connections_fn):
            try:
                active_conns = int(self._active_connections_fn())
            except Exception:
                active_conns = 0
        backend_name = "disk" if isinstance(self.store, BlockStore) else type(self.store).__name__.lower()
        return {
            "backend": backend_name,
            "uptime_seconds": round(time.monotonic() - self._started_at, 2),
            "total_blocks": total_blocks,
            "total_bytes": int(total_bytes),
            "max_cache_bytes": self.max_cache_bytes,
            "block_ttl_seconds": self.block_ttl_seconds,
            "session_count": session_count,
            "active_connections": active_conns,
            **counters,
        }

    def _maybe_evict(
        self,
        just_stored: str | None = None,
        *,
        protected_ids: set[str] | None = None,
    ) -> None:
        if self.max_cache_bytes is None and self.block_ttl_seconds is None:
            return
        if not hasattr(self.store, "evict"):
            return

        quota_exceeded = False
        if self.max_cache_bytes is not None:
            cur_bytes = getattr(self.store, "total_bytes", None)
            quota_exceeded = cur_bytes is None or cur_bytes > self.max_cache_bytes

        ttl_due = False
        if self.block_ttl_seconds is not None:
            now_mono = time.monotonic()
            sweep_interval = min(60.0, max(1.0, self.block_ttl_seconds / 2.0))
            if (now_mono - self._last_ttl_sweep) >= sweep_interval:
                ttl_due = True
                self._last_ttl_sweep = now_mono

        if not quota_exceeded and not ttl_due:
            return

        protected = set(protected_ids or ())
        if just_stored:
            protected.add(just_stored)
        ev_stats = self.store.evict(
            max_bytes=self.max_cache_bytes if quota_exceeded else None,
            max_age_seconds=self.block_ttl_seconds if ttl_due else None,
            protected_ids=protected or None,
        )
        self._inc_stat("evictions_total", int(ev_stats.get("deleted_blocks", 0)))

    # -- blocks ------------------------------------------------------------
    def store_block(self, h: dict, payload: bytes) -> tuple[dict, bytes]:
        block_id = h.get("block_id")
        model_id = h.get("model_id")
        start_pos = h.get("start_pos")
        kind = h.get("kind", "prefix")
        token_hash = h.get("token_hash", "")
        session_id = h.get("session_id")
        tokens = h.get("tokens")
        if not block_id or not isinstance(block_id, str):
            return {"type": "stored", "status": "error", "message": "missing block_id"}, b""
        if not model_id or not isinstance(model_id, str):
            return {"type": "stored", "status": "error", "message": "missing model_id"}, b""
        if start_pos is None:
            return {"type": "stored", "status": "error", "message": "missing start_pos"}, b""
        try:
            start_pos_int = int(start_pos)
            token_count = int(h.get("token_count", 0))
        except (TypeError, ValueError):
            return {"type": "stored", "status": "error", "message": "invalid numeric field"}, b""
        # recompute the id from the logical identity to catch caller errors
        expected = block_id_for(model_id, start_pos_int, str(token_hash), str(kind))
        if expected != block_id:
            return {
                "type": "stored",
                "status": "error",
                "message": f"block_id mismatch: expected {expected}, got {block_id}",
            }, b""
        meta = self.store.store(
            block_id=block_id,
            model_id=model_id,
            start_pos=start_pos_int,
            kind=str(kind),
            token_hash=str(token_hash),
            token_count=token_count,
            payload=payload,
            tokens=tokens if tokens is not None else None,
        )
        if session_id:
            try:
                d: dict = {
                    "block_id": block_id,
                    "start_pos": start_pos_int,
                    "token_count": token_count,
                    "kind": str(kind),
                    "token_hash": str(token_hash),
                }
                if tokens is not None:
                    d["tokens"] = tokens
                self.sessions.append_block(session_id, d)
            except SessionNotFoundError:
                pass  # block stored even if the session is unknown/missing
        self._inc_stat("stores_total", 1)
        self._maybe_evict(just_stored=block_id)
        return {"type": "stored", "status": "ok", "block_id": block_id, **meta}, b""

    def store_blocks(self, h: dict, payload: bytes) -> tuple[dict, bytes]:
        raw_blocks = h.get("blocks")
        if not isinstance(raw_blocks, list):
            return {"type": "error", "message": "blocks must be a list"}, b""
        results: list[dict] = []
        stored_ids: set[str] = set()
        payload_len = len(payload)
        for item in raw_blocks:
            if not isinstance(item, dict):
                results.append({"status": "error", "message": "invalid block entry"})
                continue
            try:
                off = int(item.get("offset", 0))
                length = int(item.get("length", 0))
            except (TypeError, ValueError):
                results.append({
                    "block_id": item.get("block_id"),
                    "status": "error",
                    "message": "invalid offset/length",
                })
                continue
            if off < 0 or length < 0 or off + length > payload_len:
                results.append({
                    "block_id": item.get("block_id"),
                    "status": "error",
                    "message": "payload slice out of bounds",
                })
                continue
            block_id = item.get("block_id")
            model_id = item.get("model_id")
            start_pos = item.get("start_pos")
            kind = item.get("kind", "prefix")
            token_hash = item.get("token_hash", "")
            session_id = item.get("session_id")
            tokens = item.get("tokens")
            if not block_id or not isinstance(block_id, str):
                results.append({"status": "error", "message": "missing block_id"})
                continue
            if not model_id or not isinstance(model_id, str):
                results.append({"block_id": block_id, "status": "error", "message": "missing model_id"})
                continue
            if start_pos is None:
                results.append({"block_id": block_id, "status": "error", "message": "missing start_pos"})
                continue
            try:
                start_pos_int = int(start_pos)
                token_count = int(item.get("token_count", 0))
            except (TypeError, ValueError):
                results.append({"block_id": block_id, "status": "error", "message": "invalid numeric field"})
                continue
            expected = block_id_for(model_id, start_pos_int, str(token_hash), str(kind))
            if expected != block_id:
                results.append({
                    "block_id": block_id,
                    "status": "error",
                    "message": f"block_id mismatch: expected {expected}, got {block_id}",
                })
                continue
            blk_payload = payload[off:off + length]
            meta = self.store.store(
                block_id=block_id,
                model_id=model_id,
                start_pos=start_pos_int,
                kind=str(kind),
                token_hash=str(token_hash),
                token_count=token_count,
                payload=blk_payload,
                tokens=tokens if tokens is not None else None,
            )
            if session_id:
                try:
                    d: dict = {
                        "block_id": block_id,
                        "start_pos": start_pos_int,
                        "token_count": token_count,
                        "kind": str(kind),
                        "token_hash": str(token_hash),
                    }
                    if tokens is not None:
                        d["tokens"] = tokens
                    self.sessions.append_block(session_id, d)
                except SessionNotFoundError:
                    pass
            stored_ids.add(block_id)
            results.append({
                "block_id": block_id,
                "status": "ok",
                "size_bytes": meta["size_bytes"],
                "crc32": meta["crc32"],
            })
        if stored_ids:
            self._inc_stat("stores_total", len(stored_ids))
            self._maybe_evict(protected_ids=stored_ids)
        return {"type": "stored_blocks", "results": results}, b""

    def load_block(self, h: dict) -> tuple[dict, bytes]:
        block_id = h.get("block_id")
        model_id = h.get("model_id")
        try:
            safe_id = validate_block_id(block_id)
            meta, payload = self.store.load(safe_id, model_id)
            resp: dict = {
                "type": "loaded",
                "found": True,
                "block_id": safe_id,
                "model_id": meta["model_id"],
                "start_pos": meta["start_pos"],
                "kind": meta["kind"],
                "token_count": meta["token_count"],
                "size_bytes": meta["size_bytes"],
            }
            if "tokens" in meta:
                resp["tokens"] = meta["tokens"]
            if "crc32" in meta:
                resp["crc32"] = meta["crc32"]
            self._inc_stat("loads_hit", 1)
            return resp, payload
        except BlockCorruptedError as e:
            log.error("corrupted block on load (%s): %s", block_id, e)
            self._inc_stat("loads_corrupted", 1)
            return {
                "type": "loaded",
                "found": False,
                "corrupted": True,
                "block_id": block_id,
            }, b""
        except BlockNotFoundError:
            self._inc_stat("loads_miss", 1)
            return {"type": "loaded", "found": False, "block_id": block_id}, b""

    def load_blocks(self, h: dict) -> tuple[dict, bytes]:
        raw_ids = h.get("block_ids")
        if not isinstance(raw_ids, list):
            return {"type": "error", "message": "block_ids must be a list"}, b""
        model_id = h.get("model_id")
        entries: list[dict] = []
        payload_chunks: list[bytes] = []
        offset = 0
        defer_rest = False
        truncated = False
        header_bytes = len(b'{"type":"loaded_blocks","blocks":[],"truncated":true}')

        def _entry_bytes(obj: dict) -> int:
            return len(json.dumps(obj, separators=(",", ":")).encode("utf-8")) + 1

        for bid in raw_ids:
            if defer_rest:
                stub = {"block_id": bid, "found": False, "deferred": True}
                stub_bytes = _entry_bytes(stub)
                if header_bytes + stub_bytes > MAX_HEADER_BYTES:
                    truncated = True
                    break
                entries.append(stub)
                header_bytes += stub_bytes
                continue
            try:
                safe_id = validate_block_id(bid)
                meta, payload = self.store.load(safe_id, model_id)
            except BlockCorruptedError as e:
                log.error("corrupted block in batch load (%s): %s", bid, e)
                self._inc_stat("loads_corrupted", 1)
                err_entry = {"block_id": bid, "found": False, "corrupted": True}
                err_bytes = _entry_bytes(err_entry)
                if header_bytes + err_bytes > MAX_HEADER_BYTES:
                    truncated = True
                    break
                entries.append(err_entry)
                header_bytes += err_bytes
                continue
            except BlockNotFoundError:
                self._inc_stat("loads_miss", 1)
                miss_entry = {"block_id": bid, "found": False}
                miss_bytes = _entry_bytes(miss_entry)
                if header_bytes + miss_bytes > MAX_HEADER_BYTES:
                    truncated = True
                    break
                entries.append(miss_entry)
                header_bytes += miss_bytes
                continue

            entry: dict = {
                "block_id": safe_id,
                "found": True,
                "model_id": meta["model_id"],
                "start_pos": meta["start_pos"],
                "kind": meta["kind"],
                "token_count": meta["token_count"],
                "size_bytes": meta["size_bytes"],
                "offset": offset,
                "length": len(payload),
            }
            if "tokens" in meta:
                entry["tokens"] = meta["tokens"]
            if "crc32" in meta:
                entry["crc32"] = meta["crc32"]
            entry_bytes = _entry_bytes(entry)

            if (offset + len(payload) > MAX_PAYLOAD_BYTES) or (
                header_bytes + entry_bytes > MAX_HEADER_BYTES
            ):
                stub = {"block_id": safe_id, "found": False, "deferred": True}
                stub_bytes = _entry_bytes(stub)
                defer_rest = True
                if header_bytes + stub_bytes > MAX_HEADER_BYTES:
                    truncated = True
                    break
                entries.append(stub)
                header_bytes += stub_bytes
                continue

            entries.append(entry)
            header_bytes += entry_bytes
            payload_chunks.append(payload)
            offset += len(payload)
            self._inc_stat("loads_hit", 1)

        resp: dict = {"type": "loaded_blocks", "blocks": entries}
        if truncated:
            resp["truncated"] = True
        return resp, b"".join(payload_chunks)

    def exists_block(self, h: dict) -> tuple[dict, bytes]:
        block_id = h.get("block_id")
        model_id = h.get("model_id")
        try:
            safe_id = validate_block_id(block_id)
            found = self.store.exists(safe_id, model_id)
        except BlockNotFoundError:
            found = False
        self._inc_stat("exists_hit" if found else "exists_miss", 1)
        return {"type": "exists_resp", "block_id": block_id, "found": found}, b""

    def exists_blocks(self, h: dict) -> tuple[dict, bytes]:
        raw_ids = h.get("block_ids")
        if not isinstance(raw_ids, list):
            return {"type": "error", "message": "block_ids must be a list"}, b""
        model_id = h.get("model_id")
        found: dict[str, bool] = {}
        hits = 0
        misses = 0
        for bid in raw_ids:
            if not isinstance(bid, str):
                continue
            try:
                safe_id = validate_block_id(bid)
                ok = bool(self.store.exists(safe_id, model_id))
                found[bid] = ok
            except BlockNotFoundError:
                ok = False
                found[bid] = False
            if ok:
                hits += 1
            else:
                misses += 1
        self._inc_stat("exists_hit", hits)
        self._inc_stat("exists_miss", misses)
        return {"type": "exists_blocks_resp", "found": found}, b""

    def delete_block(self, h: dict) -> tuple[dict, bytes]:
        block_id = h.get("block_id")
        model_id = h.get("model_id")
        try:
            safe_id = validate_block_id(block_id)
            removed = self.store.delete(safe_id, model_id)
        except BlockNotFoundError:
            removed = False
        return {
            "type": "deleted",
            "block_id": block_id,
            "status": "ok" if removed else "not_found",
        }, b""

    # -- sessions ----------------------------------------------------------
    def create_session(self, h: dict) -> tuple[dict, bytes]:
        try:
            session = self.sessions.create(
                model_id=h.get("model_id", "unknown"),
                session_id=h.get("session_id"),
                title=h.get("title"),
            )
            return {"type": "session_created", "session": session}, b""
        except StorageError as e:
            return {"type": "session_created", "status": "error", "message": str(e)}, b""

    def get_session(self, h: dict) -> tuple[dict, bytes]:
        try:
            s = self.sessions.get(h.get("session_id", ""))
            return {"type": "session_found", "session": s}, b""
        except SessionNotFoundError:
            return {"type": "session_found", "status": "not_found"}, b""

    def list_sessions(self, h: dict) -> tuple[dict, bytes]:
        model_id = h.get("model_id")
        state = h.get("state")
        return {
            "type": "sessions_listed",
            "sessions": self.sessions.list(model_id=model_id, state=state),
        }, b""

    def update_session(self, h: dict) -> tuple[dict, bytes]:
        session_id = h.get("session_id", "")
        fields = {k: v for k, v in h.items() if k not in ("type", "session_id")}
        try:
            s = self.sessions.update(session_id, **fields)
            return {"type": "session_updated", "session": s}, b""
        except SessionNotFoundError:
            return {"type": "session_updated", "status": "not_found"}, b""

    def delete_session(self, h: dict) -> tuple[dict, bytes]:
        try:
            removed = self.sessions.delete(h.get("session_id", ""))
        except SessionNotFoundError:
            removed = False
        return {"type": "session_deleted", "status": "ok" if removed else "not_found"}, b""

    # -- maintenance / GC / eviction ---------------------------------------
    def gc_orphans(self) -> tuple[dict, bytes]:
        stats = gc_orphans(self.store, self.sessions)
        self._inc_stat("gc_runs_total", 1)
        return {"type": "gc_orphans_resp", **stats}, b""

    def evict(self, h: dict) -> tuple[dict, bytes]:
        if not hasattr(self.store, "evict"):
            return {
                "type": "evict_resp",
                "deleted_blocks": 0,
                "freed_bytes": 0,
                "remaining_bytes": 0,
            }, b""
        max_bytes = h.get("max_bytes", self.max_cache_bytes)
        max_age = h.get("max_age_seconds", self.block_ttl_seconds)
        protected = h.get("protected_ids")
        stats = self.store.evict(
            max_bytes=int(max_bytes) if max_bytes is not None else None,
            max_age_seconds=float(max_age) if max_age is not None else None,
            protected_ids=set(protected) if protected else None,
        )
        self._inc_stat("evictions_total", int(stats.get("deleted_blocks", 0)))
        return {"type": "evict_resp", **stats}, b""

    # -- entry point -------------------------------------------------------
    def dispatch(self, header: dict, payload: bytes) -> tuple[dict, bytes]:
        msg_type = header.get("type")
        try:
            if msg_type == "ping":
                return {"type": "pong"}, b""
            if msg_type == "stats":
                return {"type": "stats_resp", **self.stats()}, b""
            if msg_type == "store_block":
                return self.store_block(header, payload)
            if msg_type == "store_blocks":
                return self.store_blocks(header, payload)
            if msg_type == "load_block":
                return self.load_block(header)
            if msg_type == "load_blocks":
                return self.load_blocks(header)
            if msg_type == "exists":
                return self.exists_block(header)
            if msg_type == "exists_blocks":
                return self.exists_blocks(header)
            if msg_type == "delete_block":
                return self.delete_block(header)
            if msg_type == "session_create":
                return self.create_session(header)
            if msg_type == "session_get":
                return self.get_session(header)
            if msg_type == "session_list":
                return self.list_sessions(header)
            if msg_type == "session_update":
                return self.update_session(header)
            if msg_type == "session_delete":
                return self.delete_session(header)
            if msg_type == "gc_orphans":
                return self.gc_orphans()
            if msg_type == "evict":
                return self.evict(header)
            return {"type": "error", "message": f"unknown message type: {msg_type}"}, b""
        except StorageError as e:
            return {"type": "error", "message": str(e)}, b""
        except Exception as e:  # don't leak a stack; keep the connection alive
            log.exception("handler error")
            return {"type": "error", "message": f"handler error: {e}"}, b""


class CacheServer:
    """Threaded TCP/TLS server; one thread per client connection."""

    def __init__(
        self,
        service: CacheService,
        host: str = "127.0.0.1",
        port: int = 7676,
        *,
        max_connections: int = 256,
        auth_token: str | None = None,
        ssl_context: ssl.SSLContext | None = None,
        handshake_timeout: float = 15.0,
        idle_timeout: float = 120.0,
    ):
        if auth_token is not None and auth_token == "":
            raise ValueError("auth_token must not be empty (use None to disable)")
        self.service = service
        self.host = host
        self.requested_port = port
        self.max_connections = max(1, int(max_connections))
        self.auth_token = auth_token
        self.ssl_context = ssl_context
        self.handshake_timeout = float(handshake_timeout)
        self.idle_timeout = max(0.01, float(idle_timeout))
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(128)
        self.port = self._sock.getsockname()[1]
        self._running = True
        self._stop_r, self._stop_w = socket.socketpair()
        self._threads: set[threading.Thread] = set()
        self._active_conns: set[socket.socket] = set()
        self._connections = 0
        self._conns_lock = threading.Lock()
        service._active_connections_fn = lambda: self._connections

    @property
    def address(self) -> tuple[str, int]:
        return self.host, self.port

    def serve_forever(self) -> None:
        if not self._running:
            return
        with selectors.DefaultSelector() as sel:
            try:
                sel.register(self._sock, selectors.EVENT_READ, data="accept")
                sel.register(self._stop_r, selectors.EVENT_READ, data="stop")
            except (OSError, ValueError):
                return
            while self._running:
                try:
                    events = sel.select()
                except (OSError, ValueError):
                    break
                if not self._running or any(key.data == "stop" for key, _ in events):
                    break
                try:
                    conn, addr = self._sock.accept()
                except OSError:
                    break
                try:
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
                try:
                    conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                except OSError:
                    pass
                with self._conns_lock:
                    if not self._running or self._connections >= self.max_connections:
                        log.warning(
                            "rejecting connection from %s:%s (active=%d, max=%d)",
                            addr[0], addr[1], self._connections, self.max_connections,
                        )
                        try:
                            conn.close()
                        except OSError:
                            pass
                        continue
                    t = threading.Thread(
                        target=self._handle_conn,
                        args=(conn, addr),
                        name=f"client-{addr[0]}:{addr[1]}",
                        daemon=True,
                    )
                    self._connections += 1
                    self._threads.add(t)
                    self._active_conns.add(conn)
                t.start()

    def _handle_conn(self, raw_conn: socket.socket, addr) -> None:
        me = threading.current_thread()
        conn: socket.socket = raw_conn
        try:
            if self.ssl_context is not None:
                raw_conn.settimeout(self.handshake_timeout)
                try:
                    tls_conn = self.ssl_context.wrap_socket(raw_conn, server_side=True)
                except (ssl.SSLError, OSError) as e:
                    log.warning("TLS handshake failed from %s:%s: %s", addr[0], addr[1], e)
                    try:
                        raw_conn.close()
                    except OSError:
                        pass
                    return
                with self._conns_lock:
                    self._active_conns.discard(raw_conn)
                    self._active_conns.add(tls_conn)
                conn = tls_conn

            authenticated = self.auth_token is None
            with conn, selectors.DefaultSelector() as sel:
                conn.settimeout(self.idle_timeout)
                try:
                    sel.register(conn, selectors.EVENT_READ, data="conn")
                    sel.register(self._stop_r, selectors.EVENT_READ, data="stop")
                except (OSError, ValueError):
                    return
                while self._running:
                    # SSLSocket may buffer decrypted bytes internally that select() won't see.
                    has_pending = hasattr(conn, "pending") and conn.pending() > 0
                    if not has_pending:
                        events = sel.select(timeout=self.idle_timeout)
                        if not events or any(key.data == "stop" for key, _ in events) or not self._running:
                            break
                    reply = recv_message(conn)
                    if reply is None:
                        break
                    header, payload = reply
                    msg_type = header.get("type")

                    if msg_type == "auth":
                        if self.auth_token is None:
                            authenticated = True
                            send_message(conn, {"type": "auth_ok"}, b"")
                            continue
                        if _verify_token(header.get("token"), self.auth_token):
                            authenticated = True
                            send_message(conn, {"type": "auth_ok"}, b"")
                            continue
                        log.warning("rejected invalid auth token from %s:%s", addr[0], addr[1])
                        send_message(
                            conn,
                            {
                                "type": "error",
                                "code": "unauthorized",
                                "message": "invalid auth token",
                            },
                            b"",
                        )
                        break

                    if not authenticated:
                        log.warning(
                            "rejected unauthenticated %r from %s:%s",
                            msg_type, addr[0], addr[1],
                        )
                        send_message(
                            conn,
                            {
                                "type": "error",
                                "code": "unauthorized",
                                "message": "authentication required",
                            },
                            b"",
                        )
                        break

                    resp_header, resp_payload = self.service.dispatch(header, payload)
                    send_message(conn, resp_header, resp_payload)
        except (socket.timeout, ConnectionError, ssl.SSLError, OSError):
            pass
        except ValueError as e:
            log.warning("protocol error from %s:%s: %s", addr[0], addr[1], e)
        except Exception:
            log.exception("connection handler error")
        finally:
            with self._conns_lock:
                self._connections -= 1
                self._active_conns.discard(raw_conn)
                self._active_conns.discard(conn)
                self._threads.discard(me)

    def request_stop(self) -> None:
        """Signal-safe shutdown nudge that wakes accept() and select()."""
        self._running = False
        try:
            self._stop_w.sendall(b"\x00")
        except OSError:
            pass
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._sock.close()
        except Exception:
            pass

    def stop(self) -> None:
        self.request_stop()
        with self._conns_lock:
            conns = list(self._active_conns)
            threads = list(self._threads)
        for conn in conns:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        for t in threads:
            t.join(timeout=2.0)
        for s in (self._stop_r, self._stop_w):
            try:
                s.close()
            except OSError:
                pass


def _run_healthcheck(config: ServerConfig, auth_token: str | None) -> int:
    """Ping a local server instance (used by container HEALTHCHECK)."""
    target_host = "127.0.0.1" if config.host in ("0.0.0.0", "::", "") else config.host
    use_tls = bool(config.tls_certfile)
    hc_cert = os.environ.get("SAPWOOD_HEALTHCHECK_TLS_CERTFILE")
    hc_key = os.environ.get("SAPWOOD_HEALTHCHECK_TLS_KEYFILE")
    if config.tls_require_client_cert and not hc_cert:
        # Without a dedicated client cert, fall back to a TCP connect probe.
        try:
            with socket.create_connection((target_host, config.port), timeout=5.0):
                return 0
        except OSError as e:
            print(f"healthcheck tcp probe failed: {e}", file=sys.stderr)
            return 1
    try:
        with KVCacheClient(
            host=target_host,
            port=config.port,
            timeout=5.0,
            auth_token=auth_token,
            tls=use_tls,
            tls_certfile=hc_cert,
            tls_keyfile=hc_key,
            tls_insecure_skip_verify=use_tls,
        ) as client:
            return 0 if client.ping() else 1
    except Exception as e:
        print(f"healthcheck failed: {e}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Sapwood KV-cache server")
    parser.add_argument("--host", default=os.environ.get("SAPWOOD_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=_env_int("SAPWOOD_PORT", 7676))
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("SAPWOOD_CACHE_DIR", ".sapwood-cache"),
        help="directory for the disk store (disk backend; default: .sapwood-cache)",
    )
    parser.add_argument(
        "--backend",
        choices=("disk", "valkey"),
        default=os.environ.get("SAPWOOD_BACKEND", "disk"),
        help="storage backend (default: disk)",
    )
    parser.add_argument(
        "--valkey-url",
        default=os.environ.get("SAPWOOD_VALKEY_URL", "redis://127.0.0.1:6379/0"),
        help="Valkey URL when --backend=valkey",
    )
    parser.add_argument(
        "--max-connections",
        type=int,
        default=_env_int("SAPWOOD_MAX_CONNECTIONS", 256),
        help="maximum concurrent client connections (default: 256)",
    )
    parser.add_argument(
        "--max-cache-bytes",
        type=int,
        default=_env_int("SAPWOOD_MAX_CACHE_BYTES", None),
        help="optional disk quota in bytes (LRU eviction when exceeded)",
    )
    parser.add_argument(
        "--block-ttl-seconds",
        type=float,
        default=_env_float("SAPWOOD_BLOCK_TTL_SECONDS", None),
        help="optional block TTL in seconds",
    )
    parser.add_argument(
        "--auth-token",
        default=os.environ.get("SAPWOOD_AUTH_TOKEN") or None,
        help="optional shared-secret bearer token (or set SAPWOOD_AUTH_TOKEN)",
    )
    parser.add_argument(
        "--auth-token-file",
        default=os.environ.get("SAPWOOD_AUTH_TOKEN_FILE") or None,
        help="path to file containing shared-secret auth token (or SAPWOOD_AUTH_TOKEN_FILE)",
    )
    parser.add_argument(
        "--tls-certfile",
        default=os.environ.get("SAPWOOD_TLS_CERTFILE") or None,
        help="path to PEM server certificate for TLS (or SAPWOOD_TLS_CERTFILE)",
    )
    parser.add_argument(
        "--tls-keyfile",
        default=os.environ.get("SAPWOOD_TLS_KEYFILE") or None,
        help="path to PEM private key for TLS (or SAPWOOD_TLS_KEYFILE)",
    )
    parser.add_argument(
        "--tls-cafile",
        default=os.environ.get("SAPWOOD_TLS_CAFILE") or None,
        help="path to PEM CA bundle for client verification / mTLS (or SAPWOOD_TLS_CAFILE)",
    )
    parser.add_argument(
        "--tls-require-client-cert",
        action="store_true",
        default=_env_bool("SAPWOOD_TLS_REQUIRE_CLIENT_CERT", False),
        help="require valid client certificates (mTLS; requires --tls-cafile)",
    )
    parser.add_argument(
        "--healthcheck",
        action="store_true",
        help="probe a running local server and exit 0 if healthy, 1 otherwise",
    )
    parser.add_argument(
        "--log-level",
        default=os.environ.get("SAPWOOD_LOG_LEVEL", "INFO"),
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    config = ServerConfig(
        host=args.host,
        port=args.port,
        cache_dir=args.cache_dir,
        backend=args.backend,
        valkey_url=args.valkey_url,
        max_connections=args.max_connections,
        max_cache_bytes=args.max_cache_bytes,
        block_ttl_seconds=args.block_ttl_seconds,
        auth_token=args.auth_token,
        auth_token_file=args.auth_token_file,
        tls_certfile=args.tls_certfile,
        tls_keyfile=args.tls_keyfile,
        tls_cafile=args.tls_cafile,
        tls_require_client_cert=args.tls_require_client_cert,
    )
    auth_token = resolve_auth_token(config.auth_token, config.auth_token_file)

    if args.healthcheck:
        sys.exit(_run_healthcheck(config, auth_token))

    ssl_context: ssl.SSLContext | None = None
    if config.tls_certfile:
        ssl_context = build_server_ssl_context(
            certfile=config.tls_certfile,
            keyfile=config.tls_keyfile,
            cafile=config.tls_cafile,
            require_client_cert=config.tls_require_client_cert,
        )
    elif auth_token is not None:
        log.warning(
            "auth_token is enabled without TLS; tokens will traverse the network in plaintext"
        )

    if config.backend == "valkey":
        from .valkey_backend import make_backend
        store, sessions = make_backend(config)
        backend_desc = f"valkey={_redact_url(args.valkey_url)}"
    else:
        store = BlockStore(config.cache_dir)
        sessions = SessionIndex(config.cache_dir)
        backend_desc = f"disk={config.cache_dir}"

    service = CacheService(
        store,
        sessions,
        max_cache_bytes=config.max_cache_bytes,
        block_ttl_seconds=config.block_ttl_seconds,
    )
    server = CacheServer(
        service,
        host=config.host,
        port=config.port,
        max_connections=config.max_connections,
        auth_token=auth_token,
        ssl_context=ssl_context,
    )

    def _on_signal(signum, _frame) -> None:
        log.info("received signal %s; shutting down", signum)
        server.request_stop()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _on_signal)
        except (ValueError, OSError):
            pass

    security_bits = []
    if ssl_context is not None:
        security_bits.append("mTLS" if config.tls_require_client_cert else "TLS")
    if auth_token is not None:
        security_bits.append("token-auth")
    security_desc = f", security={'+'.join(security_bits)}" if security_bits else ""
    log.info(
        "listening on %s:%d (%s%s)",
        server.host, server.port, backend_desc, security_desc,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
