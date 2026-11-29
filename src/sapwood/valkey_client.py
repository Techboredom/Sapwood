"""Minimal stdlib RESP2 client for a Valkey server.

Implements what the sapwood Valkey backend needs — ``SET``, ``GET``,
``DEL``, ``EXISTS``, ``KEYS``, ``SCAN``, ``PING``, ``AUTH``, ``SELECT`` —
over a plain (or TLS) TCP socket. Supports both UTF-8 text and binary-safe
bulk strings (``set`` accepts ``str | bytes`` and optional ``ex`` TTL;
``get_bytes`` returns raw ``bytes | None``).

This deliberately has *no* dependencies (no third-party client) so the
project stays stdlib-only. Thread-safe via an internal reentrant lock.
On any failed send/read the connection is dropped and the next call reconnects.
"""

from __future__ import annotations

import socket
import ssl
import threading


class ValkeyError(Exception):
    """Raised when the server replies with an error (or connection fails)."""


class ValkeyClient:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 6379,
        timeout: float = 10.0,
        *,
        username: str | None = None,
        password: str | None = None,
        db: int = 0,
        use_tls: bool = False,
    ):
        self.host = host
        self.port = int(port)
        self.timeout = timeout
        self.username = username
        self.password = password
        self.db = int(db)
        self.use_tls = bool(use_tls)
        self._sock: socket.socket | None = None
        self._buf = bytearray()
        self._lock = threading.RLock()

    def _get_lock(self) -> threading.RLock:
        lock = getattr(self, "_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._lock = lock
        return lock

    # -- connection lifecycle ────────────────────────────────────────────
    def _connect(self) -> None:
        if self._sock is not None:
            return
        try:
            sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
            sock.settimeout(self.timeout)
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            if getattr(self, "use_tls", False):
                ctx = ssl.create_default_context()
                sock = ctx.wrap_socket(sock, server_hostname=self.host)
        except OSError as e:
            raise ValkeyError(f"connect failed: {e}") from e
        self._sock = sock
        self._buf = bytearray()

        password = getattr(self, "password", None)
        username = getattr(self, "username", None)
        db = getattr(self, "db", 0)
        try:
            if password is not None:
                if username:
                    self._call_unlocked("AUTH", username, password)
                else:
                    self._call_unlocked("AUTH", password)
            if db:
                self._call_unlocked("SELECT", str(db))
        except Exception:
            self._close()
            raise

    def _close(self) -> None:
        sock, self._sock = self._sock, None
        self._buf = bytearray()
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass

    def close(self) -> None:
        with self._get_lock():
            self._close()

    def __enter__(self):
        with self._get_lock():
            self._connect()
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # -- RESP codec ───────────────────────────────────────────────────────
    def _send(self, args: list[str | bytes]) -> None:
        self._connect()
        assert self._sock is not None
        try:
            buf = bytearray(f"*{len(args)}\r\n".encode("utf-8"))
            for a in args:
                b = a.encode("utf-8") if isinstance(a, str) else a
                buf += f"${len(b)}\r\n".encode("utf-8")
                if len(b) > 65536:
                    # Flush prefix then send large payload without copying into buf.
                    self._sock.sendall(buf)
                    buf.clear()
                    self._sock.sendall(b)
                    buf += b"\r\n"
                else:
                    buf += b
                    buf += b"\r\n"
            if buf:
                self._sock.sendall(buf)
        except (BrokenPipeError, ConnectionResetError, OSError, socket.timeout) as e:
            self._close()
            raise ValkeyError(f"send failed: {e}") from e

    def _read_exact(self, n: int) -> bytes:
        assert self._sock is not None
        while len(self._buf) < n:
            chunk = self._sock.recv(65536)
            if not chunk:
                self._close()
                raise ValkeyError("connection closed by server")
            self._buf += chunk
        data = bytes(self._buf[:n])
        del self._buf[:n]
        return data

    def _readline(self) -> bytes:
        while True:
            idx = self._buf.find(b"\r\n")
            if idx >= 0:
                line = bytes(self._buf[:idx])
                del self._buf[: idx + 2]
                return line
            chunk = self._sock.recv(65536) if self._sock is not None else b""
            if not chunk:
                self._close()
                raise ValkeyError("connection closed by server")
            self._buf += chunk

    def _read_bulk(self, n: int) -> bytes:
        data = self._read_exact(n)
        tail = self._read_exact(2)
        if tail != b"\r\n":
            self._close()
            raise ValkeyError("malformed bulk string terminator")
        return data

    def _read_reply(self, *, decode_bulk: bool = True):
        try:
            return self._read_reply_inner(decode_bulk=decode_bulk)
        except ValkeyError:
            raise
        except (BrokenPipeError, ConnectionResetError, OSError, socket.timeout) as e:
            self._close()
            raise ValkeyError(f"read failed: {e}") from e

    def _read_reply_inner(self, *, decode_bulk: bool = True):
        head = self._readline()
        if not head:
            self._close()
            raise ValkeyError("empty reply")
        tag = head[0:1]
        rest = head[1:]
        if tag == b"+":
            return rest.decode("utf-8", "strict")
        if tag == b"-":
            raise ValkeyError(rest.decode("utf-8", "replace"))
        if tag == b":":
            return int(rest.decode("utf-8"))
        if tag == b"$":
            n = int(rest.decode("utf-8"))
            if n < 0:
                return None
            raw = self._read_bulk(n)
            return raw.decode("utf-8", "strict") if decode_bulk else raw
        if tag == b"*":
            n = int(rest.decode("utf-8"))
            if n < 0:
                return None
            return [self._read_reply_inner(decode_bulk=decode_bulk) for _ in range(n)]
        self._close()
        raise ValkeyError(f"unknown reply type: {tag!r}")

    def _call_unlocked(self, *args: str | bytes, decode_bulk: bool = True):
        self._send(list(args))
        return self._read_reply(decode_bulk=decode_bulk)

    def _call(self, *args: str | bytes, decode_bulk: bool = True):
        with self._get_lock():
            return self._call_unlocked(*args, decode_bulk=decode_bulk)

    # -- commands ─────────────────────────────────────────────────────────
    def ping(self) -> str:
        return self._call("PING")

    def set(
        self,
        key: str,
        value: str | bytes,
        nx: bool = False,
        ex: int | None = None,
    ) -> bool:
        """SET key value [EX seconds] [NX] — True if written, False if rejected by NX."""
        args: list[str | bytes] = ["SET", key, value]
        if ex is not None:
            args.extend(["EX", str(int(ex))])
        if nx:
            args.append("NX")
        reply = self._call(*args)
        # RESP: +OK on success, $-1 (nil) when NX rejects
        if reply is None:
            return False
        return True

    def get(self, key: str) -> str | None:
        return self._call("GET", key)  # None if missing

    def get_bytes(self, key: str) -> bytes | None:
        """Binary-safe GET returning raw bytes (or None if missing)."""
        return self._call("GET", key, decode_bulk=False)

    def delete(self, *keys: str) -> int:
        if not keys:
            return 0
        return int(self._call("DEL", *keys))

    def exists(self, *keys: str) -> int:
        if not keys:
            return 0
        return int(self._call("EXISTS", *keys))

    def keys(self, pattern: str) -> list[str]:
        reply = self._call("KEYS", pattern)
        return [str(k) for k in (reply or [])]

    def scan(self, pattern: str, count: int = 1000) -> list[str]:
        """Safer than KEYS for large keyspaces: iterates cursor entries."""
        with self._get_lock():
            out: list[str] = []
            cursor = "0"
            while True:
                reply = self._call_unlocked(
                    "SCAN", cursor, "MATCH", pattern, "COUNT", str(count)
                )
                cursor = str(reply[0])
                out.extend(str(k) for k in reply[1])
                if cursor == "0":
                    break
            return out
