"""Length-prefixed framing over TCP (with optional TLS and token auth).

Frame layout (all length prefixes big-endian uint32)::

    [4-byte header_len][header_len bytes][4-byte payload_len][payload]

`header` is a JSON object with a ``type`` field and any control fields.
`payload` is raw block bytes (or empty for control-only messages).

This keeps one connection able to carry both tiny control messages (JSON) and
multi-megabyte block transfers (binary) without any base64 overhead.
"""

from __future__ import annotations

import json
import socket
import ssl
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import ClientConfig

MAX_HEADER_BYTES = 64 * 1024
MAX_PAYLOAD_BYTES = 256 * 1024 * 1024  # 256 MiB guard


class AuthenticationError(RuntimeError):
    """Raised when the cache server rejects missing or invalid credentials."""


def build_server_ssl_context(
    certfile: str,
    keyfile: str | None = None,
    *,
    cafile: str | None = None,
    require_client_cert: bool = False,
) -> ssl.SSLContext:
    """Build a hardened TLS >= 1.2 server SSLContext."""
    if not certfile:
        raise ValueError("certfile is required for server TLS")
    if require_client_cert and not cafile:
        raise ValueError("cafile is required when require_client_cert=True")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(certfile=certfile, keyfile=keyfile)
    if cafile:
        ctx.load_verify_locations(cafile=cafile)
    if require_client_cert:
        ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


def build_client_ssl_context(
    *,
    cafile: str | None = None,
    certfile: str | None = None,
    keyfile: str | None = None,
    insecure_skip_verify: bool = False,
) -> ssl.SSLContext:
    """Build a hardened TLS >= 1.2 client SSLContext."""
    if keyfile and not certfile:
        raise ValueError("keyfile requires certfile")
    ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=cafile)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    if certfile:
        ctx.load_cert_chain(certfile=certfile, keyfile=keyfile)
    if insecure_skip_verify:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    return ctx


def read_exactly(sock: socket.socket, n: int) -> bytes | None:
    """Read exactly n bytes, or return None on EOF (clean or partial)."""
    if n == 0:
        return b""
    buf = bytearray(n)
    view = memoryview(buf)
    pos = 0
    while pos < n:
        chunk_size = min(n - pos, 65536)
        got = sock.recv_into(view[pos:pos + chunk_size])
        if got == 0:
            return None
        pos += got
    return bytes(buf)


def recv_message(sock: socket.socket) -> tuple[dict, bytes] | None:
    """Read one frame. Returns (header, payload) or None on clean EOF."""
    len_bytes = read_exactly(sock, 4)
    if len_bytes is None:
        return None
    header_len = int.from_bytes(len_bytes, "big")
    if header_len > MAX_HEADER_BYTES:
        raise ValueError(f"header too large: {header_len}")
    header_bytes = read_exactly(sock, header_len)
    if header_bytes is None:
        raise ConnectionError("connection closed mid-header")
    header = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("header must be a JSON object")
    payload_len_bytes = read_exactly(sock, 4)
    if payload_len_bytes is None:
        raise ConnectionError("connection closed mid-payload-len")
    payload_len = int.from_bytes(payload_len_bytes, "big")
    if payload_len > MAX_PAYLOAD_BYTES:
        raise ValueError(f"payload too large: {payload_len}")
    payload = read_exactly(sock, payload_len) if payload_len else b""
    if payload is None:
        raise ConnectionError("connection closed mid-payload")
    return header, payload


def send_message(sock: socket.socket, header: dict, payload: bytes = b"") -> None:
    h = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if len(h) > MAX_HEADER_BYTES:
        raise ValueError("header too large")
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError("payload too large")
    # Send header + lengths first, then raw payload without copying multi-MiB buffers.
    sock.sendall(len(h).to_bytes(4, "big") + h + len(payload).to_bytes(4, "big"))
    if payload:
        sock.sendall(payload)


def _chunk_ids_by_header_budget(
    block_ids: list[str],
    *,
    base_overhead: int,
    per_id_overhead: int,
    max_header_bytes: int | None = None,
) -> list[list[str]]:
    """Split *block_ids* into chunks whose JSON headers fit within
    ``MAX_HEADER_BYTES``.

    Always places at least one ID in each chunk so callers make progress even
    if a single ID is unusually long.
    """
    limit = MAX_HEADER_BYTES if max_header_bytes is None else max_header_bytes
    budget = max(1, limit - base_overhead)
    chunks: list[list[str]] = []
    cur: list[str] = []
    cur_bytes = 0
    for bid in block_ids:
        entry_bytes = len(json.dumps(bid, separators=(",", ":")).encode("utf-8")) + per_id_overhead
        if cur and cur_bytes + entry_bytes > budget:
            chunks.append(cur)
            cur = [bid]
            cur_bytes = entry_bytes
        else:
            cur.append(bid)
            cur_bytes += entry_bytes
    if cur:
        chunks.append(cur)
    return chunks


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class KVCacheClient:
    """Thin synchronous, thread-safe client for the cache server.

    One connection carries one request at a time (no pipelining); each call
    sends one frame and blocks for the reply. Batch verbs (``exists_blocks``,
    ``load_blocks``) carry multiple block lookups or payloads in a single
    round-trip. Supports optional TLS (including mTLS) and shared-secret
    ``auth`` handshake on connect. If a reused persistent connection was closed
    by the server (e.g. idle timeout or pod restart), ``_request`` transparently
    reconnects once and retries; on any error over a fresh connection (or on
    timeout) the socket is closed and the error is propagated immediately.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 7676,
        timeout: float = 60.0,
        *,
        auth_token: str | None = None,
        tls: bool = False,
        tls_cafile: str | None = None,
        tls_certfile: str | None = None,
        tls_keyfile: str | None = None,
        tls_server_hostname: str | None = None,
        tls_insecure_skip_verify: bool = False,
        ssl_context: ssl.SSLContext | None = None,
    ):
        if auth_token is not None and auth_token == "":
            raise ValueError("auth_token must not be empty (use None to disable)")
        if tls_keyfile and not tls_certfile:
            raise ValueError("tls_keyfile requires tls_certfile")
        self.host = host
        self.port = port
        self.timeout = timeout
        self.auth_token = auth_token
        self.tls = bool(
            tls
            or ssl_context is not None
            or tls_cafile is not None
            or tls_certfile is not None
            or tls_insecure_skip_verify
        )
        self.tls_cafile = tls_cafile
        self.tls_certfile = tls_certfile
        self.tls_keyfile = tls_keyfile
        self.tls_server_hostname = tls_server_hostname
        self.tls_insecure_skip_verify = bool(tls_insecure_skip_verify)
        self._ssl_context = ssl_context
        self._sock: socket.socket | None = None
        self._lock = threading.RLock()

    @classmethod
    def from_config(cls, config: "ClientConfig") -> "KVCacheClient":
        """Create a client from a :class:`sapwood.config.ClientConfig`."""
        return cls(
            host=config.host,
            port=config.port,
            timeout=config.timeout,
            auth_token=config.auth_token,
            tls=config.tls,
            tls_cafile=config.tls_cafile,
            tls_certfile=config.tls_certfile,
            tls_keyfile=config.tls_keyfile,
            tls_server_hostname=config.tls_server_hostname,
            tls_insecure_skip_verify=config.tls_insecure_skip_verify,
        )

    def _get_ssl_context(self) -> ssl.SSLContext:
        if self._ssl_context is None:
            self._ssl_context = build_client_ssl_context(
                cafile=self.tls_cafile,
                certfile=self.tls_certfile,
                keyfile=self.tls_keyfile,
                insecure_skip_verify=self.tls_insecure_skip_verify,
            )
        return self._ssl_context

    def connect(self) -> None:
        with self._lock:
            self.close()
            raw = socket.create_connection((self.host, self.port), timeout=self.timeout)
            raw.settimeout(self.timeout)
            try:
                raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            try:
                raw.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            except OSError:
                pass
            sock: socket.socket = raw
            if self.tls:
                try:
                    ctx = self._get_ssl_context()
                    server_hostname = self.tls_server_hostname or self.host
                    sock = ctx.wrap_socket(raw, server_hostname=server_hostname)
                except BaseException:
                    try:
                        raw.close()
                    except OSError:
                        pass
                    raise
            self._sock = sock
            if self.auth_token is not None:
                try:
                    send_message(sock, {"type": "auth", "token": self.auth_token})
                    reply = recv_message(sock)
                except BaseException:
                    self.close()
                    raise
                if reply is None:
                    self.close()
                    raise AuthenticationError("server closed connection during authentication")
                resp_header, _ = reply
                if resp_header.get("type") != "auth_ok":
                    self.close()
                    msg = resp_header.get("message", "authentication failed")
                    raise AuthenticationError(msg)

    def close(self) -> None:
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                finally:
                    self._sock = None

    def __enter__(self) -> "KVCacheClient":
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _ensure(self) -> socket.socket:
        if self._sock is None:
            self.connect()
        return self._sock  # type: ignore[return-value]

    def _request(self, header: dict, payload: bytes = b"") -> tuple[dict, bytes]:
        with self._lock:
            for attempt in range(2):
                reused = self._sock is not None
                sock = self._ensure()
                try:
                    send_message(sock, header, payload)
                    reply = recv_message(sock)
                except (ConnectionError, ssl.SSLEOFError, ssl.SSLZeroReturnError):
                    self.close()
                    if reused and attempt == 0:
                        continue
                    raise
                except BaseException:
                    self.close()
                    raise
                if reply is None:
                    self.close()
                    if reused and attempt == 0:
                        continue
                    raise ConnectionError("server closed the connection")
                resp_header, resp_payload = reply
                if resp_header.get("type") == "error":
                    msg = resp_header.get("message", "server error")
                    if resp_header.get("code") == "unauthorized":
                        self.close()
                        raise AuthenticationError(msg)
                    raise RuntimeError(msg)
                return resp_header, resp_payload
            raise ConnectionError("server closed the connection")  # pragma: no cover

    # control / lifecycle
    def ping(self) -> bool:
        resp, _ = self._request({"type": "ping"})
        return resp.get("type") == "pong"

    def stats(self) -> dict:
        """Query server health, block/byte usage, sessions, and hit/miss counters."""
        resp, _ = self._request({"type": "stats"})
        return {k: v for k, v in resp.items() if k != "type"}

    def create_session(self, model_id: str, session_id: str | None = None,
                       title: str | None = None) -> dict:
        h: dict = {"type": "session_create", "model_id": model_id}
        if session_id:
            h["session_id"] = session_id
        if title:
            h["title"] = title
        resp, _ = self._request(h)
        if resp.get("status") == "error":
            raise RuntimeError(resp.get("message", "create_session failed"))
        return resp.get("session") or {}

    def get_session(self, session_id: str) -> dict:
        resp, _ = self._request({"type": "session_get", "session_id": session_id})
        return resp.get("session") or {}

    def list_sessions(self, model_id: str | None = None, state: str | None = None) -> list[dict]:
        h: dict = {"type": "session_list"}
        if model_id:
            h["model_id"] = model_id
        if state:
            h["state"] = state
        resp, _ = self._request(h)
        return resp.get("sessions") or []

    def update_session(self, session_id: str, **fields) -> dict:
        h = {"type": "session_update", "session_id": session_id, **fields}
        resp, _ = self._request(h)
        return resp.get("session") or {}

    def delete_session(self, session_id: str) -> bool:
        resp, _ = self._request({"type": "session_delete", "session_id": session_id})
        return resp.get("status") == "ok"

    # maintenance / lifecycle
    def gc_orphans(self) -> dict:
        resp, _ = self._request({"type": "gc_orphans"})
        return {
            "deleted_blocks": int(resp.get("deleted_blocks", 0)),
            "freed_bytes": int(resp.get("freed_bytes", 0)),
            "retained_blocks": int(resp.get("retained_blocks", 0)),
        }

    def evict(
        self,
        *,
        max_bytes: int | None = None,
        max_age_seconds: float | None = None,
        protected_ids: list[str] | None = None,
    ) -> dict:
        h: dict = {"type": "evict"}
        if max_bytes is not None:
            h["max_bytes"] = int(max_bytes)
        if max_age_seconds is not None:
            h["max_age_seconds"] = float(max_age_seconds)
        if protected_ids:
            h["protected_ids"] = list(protected_ids)
        resp, _ = self._request(h)
        return {
            "deleted_blocks": int(resp.get("deleted_blocks", 0)),
            "freed_bytes": int(resp.get("freed_bytes", 0)),
            "remaining_bytes": int(resp.get("remaining_bytes", 0)),
        }

    # blocks
    def exists_block(self, block_id: str, model_id: str | None = None) -> bool:
        h: dict = {"type": "exists", "block_id": block_id}
        if model_id:
            h["model_id"] = model_id
        resp, _ = self._request(h)
        return bool(resp.get("found"))

    def exists_blocks(self, block_ids: list[str], model_id: str | None = None) -> dict[str, bool]:
        """Batch existence check, auto-chunking to stay within ``MAX_HEADER_BYTES``."""
        if not block_ids:
            return {}
        unique_ids = list(dict.fromkeys(block_ids))
        base_h: dict = {"type": "exists_blocks", "block_ids": []}
        if model_id:
            base_h["model_id"] = model_id
        req_base = len(json.dumps(base_h, separators=(",", ":")).encode("utf-8"))
        resp_base = len(b'{"type":"exists_blocks_resp","found":{}}')
        chunks = _chunk_ids_by_header_budget(
            unique_ids,
            base_overhead=max(req_base, resp_base) + 16,
            per_id_overhead=8,  # covers ':false,' in exists_blocks_resp
        )
        merged: dict[str, bool] = {}
        for chunk in chunks:
            h: dict = {"type": "exists_blocks", "block_ids": chunk}
            if model_id:
                h["model_id"] = model_id
            resp, _ = self._request(h)
            chunk_found = resp.get("found") or {}
            for bid in chunk:
                merged[bid] = bool(chunk_found.get(bid, False))
        return {bid: merged.get(bid, False) for bid in block_ids}

    def store_block(self, *, block_id: str, model_id: str, start_pos: int, kind: str,
                    token_hash: str, token_count: int, session_id: str | None,
                    payload: bytes, tokens: list[int] | None = None) -> dict:
        h: dict = {
            "type": "store_block",
            "block_id": block_id,
            "model_id": model_id,
            "start_pos": int(start_pos),
            "kind": str(kind),
            "token_hash": str(token_hash),
            "token_count": int(token_count),
        }
        if tokens is not None:
            h["tokens"] = [int(t) for t in tokens]
        if session_id:
            h["session_id"] = session_id
        resp, _ = self._request(h, payload)
        return resp

    def store_blocks(self, blocks: list[dict]) -> list[dict]:
        """Batch-store multiple blocks in framed multi-block requests.

        Each item in *blocks* is a dict with keys: ``block_id``, ``model_id``,
        ``start_pos``, ``kind``, ``token_hash``, ``token_count``, ``payload``
        (bytes), plus optional ``session_id`` and ``tokens``.

        Automatically chunks requests to stay within ``MAX_HEADER_BYTES`` and
        ``MAX_PAYLOAD_BYTES``. Returns a list of per-block result dicts in the
        same order as *blocks*.
        """
        if not blocks:
            return []

        results: list[dict] = []
        base_overhead = len(b'{"type":"store_blocks","blocks":[]}') + 16
        cur_entries: list[dict] = []
        cur_payloads: list[bytes] = []
        cur_header_bytes = base_overhead
        cur_payload_bytes = 0

        def _flush() -> None:
            nonlocal cur_entries, cur_payloads, cur_header_bytes, cur_payload_bytes
            if not cur_entries:
                return
            resp, _ = self._request(
                {"type": "store_blocks", "blocks": cur_entries},
                b"".join(cur_payloads),
            )
            results.extend(resp.get("results") or [])
            cur_entries = []
            cur_payloads = []
            cur_header_bytes = base_overhead
            cur_payload_bytes = 0

        for item in blocks:
            payload = item["payload"]
            if len(payload) > MAX_PAYLOAD_BYTES:
                raise ValueError(f"payload too large: {len(payload)}")
            entry: dict = {
                "block_id": item["block_id"],
                "model_id": item["model_id"],
                "start_pos": int(item["start_pos"]),
                "kind": str(item.get("kind", "prefix")),
                "token_hash": str(item.get("token_hash", "")),
                "token_count": int(item.get("token_count", 0)),
                "offset": cur_payload_bytes,
                "length": len(payload),
            }
            if item.get("tokens") is not None:
                entry["tokens"] = [int(t) for t in item["tokens"]]
            if item.get("session_id"):
                entry["session_id"] = item["session_id"]

            entry_bytes = len(json.dumps(entry, separators=(",", ":")).encode("utf-8")) + 1
            if cur_entries and (
                cur_header_bytes + entry_bytes > MAX_HEADER_BYTES
                or cur_payload_bytes + len(payload) > MAX_PAYLOAD_BYTES
            ):
                _flush()
                entry["offset"] = 0
                entry_bytes = len(json.dumps(entry, separators=(",", ":")).encode("utf-8")) + 1

            cur_entries.append(entry)
            cur_payloads.append(payload)
            cur_header_bytes += entry_bytes
            cur_payload_bytes += len(payload)

        _flush()
        return results

    def load_block(self, block_id: str, model_id: str | None = None) -> tuple[dict, bytes]:
        h: dict = {"type": "load_block", "block_id": block_id}
        if model_id:
            h["model_id"] = model_id
        resp, payload = self._request(h)
        found = bool(resp.get("found"))
        if not found:
            return {}, b""
        return resp, payload

    def load_blocks(
        self,
        block_ids: list[str],
        model_id: str | None = None,
    ) -> dict[str, tuple[dict, bytes]]:
        """Batch-load multiple blocks (auto-chunking to stay within both
        ``MAX_HEADER_BYTES`` and ``MAX_PAYLOAD_BYTES``).

        Returns a dict mapping each found ``block_id`` to ``(meta, payload)``
        in the order requested.
        """
        if not block_ids:
            return {}
        unique_ids = list(dict.fromkeys(block_ids))
        base_h: dict = {"type": "load_blocks", "block_ids": []}
        if model_id:
            base_h["model_id"] = model_id
        req_base = len(json.dumps(base_h, separators=(",", ":")).encode("utf-8"))
        resp_base = len(b'{"type":"loaded_blocks","blocks":[],"truncated":true}')
        chunks = _chunk_ids_by_header_budget(
            unique_ids,
            base_overhead=max(req_base, resp_base) + 16,
            per_id_overhead=56,  # covers '{"block_id":...,"found":false,"deferred":true},'
        )
        out: dict[str, tuple[dict, bytes]] = {}
        for chunk in chunks:
            remaining = list(chunk)
            while remaining:
                h: dict = {"type": "load_blocks", "block_ids": remaining}
                if model_id:
                    h["model_id"] = model_id
                resp, blob = self._request(h)
                deferred: list[str] = []
                seen: set[str] = set()
                progressed = False
                for entry in resp.get("blocks") or []:
                    bid = entry.get("block_id")
                    if not bid:
                        continue
                    seen.add(bid)
                    if entry.get("deferred"):
                        deferred.append(bid)
                        continue
                    progressed = True
                    if not entry.get("found"):
                        continue
                    off = int(entry.get("offset", 0))
                    length = int(entry.get("length", 0))
                    meta = {k: v for k, v in entry.items() if k not in ("offset", "length")}
                    out[bid] = (meta, blob[off:off + length])
                if resp.get("truncated"):
                    for bid in remaining:
                        if bid not in seen:
                            deferred.append(bid)
                if not deferred:
                    break
                if not progressed:
                    # Single block exceeded MAX_PAYLOAD_BYTES or MAX_HEADER_BYTES; avoid infinite loop
                    break
                remaining = deferred
        return out

    def delete_block(self, block_id: str, model_id: str | None = None) -> bool:
        h: dict = {"type": "delete_block", "block_id": block_id}
        if model_id:
            h["model_id"] = model_id
        resp, _ = self._request(h)
        return resp.get("status") == "ok"
