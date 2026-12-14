"""Disk-backed, content-addressed KV block store + session index.

Storage model
-------------
A *block* is one KV-cache chunk for a single conversation, produced by vLLM.
Blocks are addressed by a stable logical identity (model + absolute start
position + chained prefix hash of the token IDs up to and including this block
+ kind), not by the raw bytes, so the same logical block computed in two
different runs dedupes to one entry.

Layout under ``<root>/``::

    blocks/<model_slug>/<block_id[:2]>/<block_id>.bin
    blocks/<model_slug>/<block_id[:2]>/<block_id>.meta.json
    sessions/<session_id>.json

Writes are atomic (unique temp file + ``os.replace``), checksummed with CRC32,
and thread-safe within a single process via per-store locks. Multi-process
access should go through a single ``CacheServer`` instance (or use the Valkey
backend).
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import logging
import os
import re
import secrets
import tempfile
import threading
import time
import zlib
from pathlib import Path

log = logging.getLogger("sapwood.storage")

_SESSION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_BLOCK_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_TP_SUFFIX_RE = re.compile(r":tp\d+of\d+$")
_NUM_STRIPE_LOCKS = 64


def _logical_total_tokens(blocks: list[dict]) -> int:
    """Sum token_count once per logical block (deduplicating TP rank shards)."""
    seen: dict[tuple[int, str], int] = {}
    for b in blocks:
        base_kind = _TP_SUFFIX_RE.sub("", str(b.get("kind", "")))
        key = (int(b.get("start_pos", 0)), base_kind)
        tc = int(b.get("token_count", 0))
        if key not in seen or tc > seen[key]:
            seen[key] = tc
    return sum(seen.values())


class StorageError(Exception):
    """Base error for storage failures."""


class BlockNotFoundError(StorageError):
    pass


class BlockCorruptedError(StorageError):
    """Raised when a loaded block fails size or CRC32 integrity verification."""


class SessionNotFoundError(StorageError):
    pass


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def payload_crc32(payload: bytes) -> int:
    """Unsigned 32-bit CRC32 checksum for a block payload."""
    return zlib.crc32(payload) & 0xFFFFFFFF


def verify_payload_integrity(meta: dict, payload: bytes, block_id: str = "") -> None:
    """Verify size_bytes and crc32 when present in metadata."""
    expected_size = meta.get("size_bytes")
    if expected_size is not None and len(payload) != int(expected_size):
        raise BlockCorruptedError(
            f"block {block_id or meta.get('block_id', '?')}: "
            f"size mismatch (expected {expected_size}, got {len(payload)})"
        )
    expected_crc = meta.get("crc32")
    if expected_crc is not None:
        actual_crc = payload_crc32(payload)
        if actual_crc != int(expected_crc):
            raise BlockCorruptedError(
                f"block {block_id or meta.get('block_id', '?')}: "
                f"crc32 mismatch (expected {expected_crc:#010x}, got {actual_crc:#010x})"
            )


def model_slug(model_id: str) -> str:
    """Filesystem-safe slug for a model id."""
    slug = "".join(c if (c.isalnum() or c in "._-") else "_" for c in str(model_id))
    return slug.strip("._") or "unknown"


def validate_session_id(session_id: str) -> str:
    """Validate and return a clean session id, or raise SessionNotFoundError.

    Shared by the disk and Valkey backends: rejects any path separators,
    ``..``, glob metacharacters, or out-of-range characters rather than
    silently stripping them.
    """
    if (
        not isinstance(session_id, str)
        or not session_id
        or ".." in session_id
        or not _SESSION_ID_RE.fullmatch(session_id)
    ):
        raise SessionNotFoundError(f"invalid session id: {session_id!r}")
    return session_id


def validate_block_id(block_id: str) -> str:
    """Validate and return a clean block id, or raise BlockNotFoundError.

    Prevents path traversal on disk (``..``, ``/``, ``\\``) and glob injection
    on Valkey (``*``, ``?``, ``[``).
    """
    if (
        not isinstance(block_id, str)
        or not block_id
        or ".." in block_id
        or not _BLOCK_ID_RE.fullmatch(block_id)
    ):
        raise BlockNotFoundError(f"invalid block id: {block_id!r}")
    return block_id


def block_id_for(model_id: str, start_pos: int, token_hash: str, kind: str) -> str:
    """Stable logical identity for a KV block.

    Note: for causal KV caches, ``token_hash`` MUST be a chained prefix hash
    (covering all tokens from position 0 through the end of this block, as
    vLLM's ``block_hash`` is), not a hash of only the block's local tokens.
    """
    h = hashlib.sha256()
    h.update(model_id.encode("utf-8"))
    h.update(b"\x1f")
    h.update(str(int(start_pos)).encode("utf-8"))
    h.update(b"\x1f")
    h.update(token_hash.encode("utf-8"))
    h.update(b"\x1f")
    h.update(str(kind).encode("utf-8"))
    return h.hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically via a unique same-directory temp file."""
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{path.name}.tmp.",
            dir=str(path.parent),
        )
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


class BlockStore:
    """Stores and loads raw block bytes + their metadata sidecar.

    Maintains an in-memory LRU index (``OrderedDict``) so quota/TTL eviction
    and ``total_bytes`` checks are O(1) on the hot path instead of walking the
    filesystem on every write. File I/O and CRC32 checks use striped per-block
    locks so concurrent TP workers do not serialize on a single global lock.
    """

    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        (self.root / "blocks").mkdir(parents=True, exist_ok=True)
        # Protects the in-memory LRU index and _total_bytes (held briefly, never across I/O)
        self._lock = threading.RLock()
        # Striped locks for per-block disk I/O
        self._stripes = [threading.RLock() for _ in range(_NUM_STRIPE_LOCKS)]
        # (model_slug, block_id) -> {"block_id", "model_slug", "size_bytes", "mtime", "bin_path", "meta_path"}
        # Ordered oldest-access first (LRU at front, MRU at back).
        self._index: OrderedDict[tuple[str, str], dict] = OrderedDict()
        self._total_bytes: int = 0
        self._build_index()

    def _key_lock(self, block_id: str) -> threading.RLock:
        return self._stripes[hash(block_id) % _NUM_STRIPE_LOCKS]

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    def _build_index(self) -> None:
        """Populate the in-memory LRU index once from existing disk files."""
        blocks_root = self.root / "blocks"
        scanned: list[tuple[float, tuple[str, str], dict]] = []
        for slug_dir in blocks_root.iterdir():
            if not slug_dir.is_dir():
                continue
            for shard_dir in slug_dir.iterdir():
                if not shard_dir.is_dir():
                    continue
                for bin_path in shard_dir.glob("*.bin"):
                    bid = bin_path.name[:-4]
                    try:
                        st = bin_path.stat()
                    except OSError:
                        continue
                    entry = {
                        "block_id": bid,
                        "model_slug": slug_dir.name,
                        "size_bytes": int(st.st_size),
                        "mtime": float(st.st_mtime),
                        "bin_path": bin_path,
                        "meta_path": shard_dir / f"{bid}.meta.json",
                    }
                    scanned.append((entry["mtime"], (slug_dir.name, bid), entry))
        scanned.sort(key=lambda item: item[0])
        with self._lock:
            self._index.clear()
            total = 0
            for _, key, entry in scanned:
                self._index[key] = entry
                total += entry["size_bytes"]
            self._total_bytes = total

    def _block_paths(self, model_id: str, block_id: str) -> tuple[Path, Path]:
        safe_id = validate_block_id(block_id)
        slug = model_slug(model_id)
        shard = safe_id[:2]
        folder = self.root / "blocks" / slug / shard
        return folder / f"{safe_id}.bin", folder / f"{safe_id}.meta.json"

    def _find_block_paths(self, block_id: str, model_id: str | None = None) -> tuple[Path, Path]:
        safe_id = validate_block_id(block_id)
        if model_id is not None:
            bin_path, meta_path = self._block_paths(model_id, safe_id)
            if bin_path.is_file() and meta_path.is_file():
                return bin_path, meta_path
            raise BlockNotFoundError(safe_id)
        shard = safe_id[:2]
        for slug_dir in (self.root / "blocks").iterdir():
            if not slug_dir.is_dir():
                continue
            shard_dir = slug_dir / shard
            if not shard_dir.is_dir():
                continue
            bin_path = shard_dir / f"{safe_id}.bin"
            meta_path = shard_dir / f"{safe_id}.meta.json"
            if bin_path.is_file() and meta_path.is_file():
                return bin_path, meta_path
        raise BlockNotFoundError(safe_id)

    def store(self, *, block_id: str, model_id: str, start_pos: int, kind: str,
              token_hash: str, token_count: int, payload: bytes,
              tokens: list[int] | None = None) -> dict:
        safe_id = validate_block_id(block_id)
        slug = model_slug(model_id)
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
        meta_bytes = json.dumps(meta, indent=2).encode("utf-8")
        bin_path, meta_path = self._block_paths(model_id, safe_id)

        with self._key_lock(safe_id):
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write(bin_path, payload)
            _atomic_write(meta_path, meta_bytes)
            now_ts = time.time()
            entry = {
                "block_id": safe_id,
                "model_slug": slug,
                "size_bytes": len(payload),
                "mtime": now_ts,
                "bin_path": bin_path,
                "meta_path": meta_path,
            }
            key = (slug, safe_id)
            with self._lock:
                prev = self._index.get(key)
                if prev is not None:
                    self._total_bytes -= prev["size_bytes"]
                self._index[key] = entry
                self._index.move_to_end(key)
                self._total_bytes += entry["size_bytes"]
        return meta

    def load(self, block_id: str, model_id: str | None = None) -> tuple[dict, bytes]:
        safe_id = validate_block_id(block_id)
        with self._key_lock(safe_id):
            bin_path, meta_path = self._find_block_paths(safe_id, model_id)
            try:
                meta = json.loads(meta_path.read_text("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise BlockCorruptedError(f"block {block_id}: corrupt metadata: {e}") from e
            payload = bin_path.read_bytes()
            verify_payload_integrity(meta, payload, block_id)
            now_ts = time.time()
            # Touch mtime for LRU tracking (best-effort)
            try:
                os.utime(bin_path, (now_ts, now_ts))
            except OSError:
                pass
            slug = bin_path.parent.parent.name
            key = (slug, safe_id)
            with self._lock:
                entry = self._index.get(key)
                if entry is not None:
                    entry["mtime"] = now_ts
                    self._index.move_to_end(key)
            return meta, payload

    def exists(self, block_id: str, model_id: str | None = None) -> bool:
        try:
            safe_id = validate_block_id(block_id)
        except BlockNotFoundError:
            return False
        with self._key_lock(safe_id):
            try:
                self._find_block_paths(safe_id, model_id)
                return True
            except BlockNotFoundError:
                return False

    def delete(self, block_id: str, model_id: str | None = None) -> bool:
        try:
            safe_id = validate_block_id(block_id)
        except BlockNotFoundError:
            return False
        with self._key_lock(safe_id):
            if model_id is not None:
                slug = model_slug(model_id)
                bin_path, meta_path = self._block_paths(model_id, safe_id)
                removed = False
                for p in (bin_path, meta_path):
                    if p.is_file():
                        p.unlink(missing_ok=True)
                        removed = True
                with self._lock:
                    prev = self._index.pop((slug, safe_id), None)
                    if prev is not None:
                        self._total_bytes -= prev["size_bytes"]
                return removed
            removed = False
            removed_slugs: list[str] = []
            shard = safe_id[:2]
            for slug_dir in (self.root / "blocks").iterdir():
                if not slug_dir.is_dir():
                    continue
                shard_dir = slug_dir / shard
                if not shard_dir.is_dir():
                    continue
                slug_removed = False
                for suffix in (".bin", ".meta.json"):
                    p = shard_dir / f"{safe_id}{suffix}"
                    if p.is_file():
                        p.unlink(missing_ok=True)
                        removed = True
                        slug_removed = True
                if slug_removed:
                    removed_slugs.append(slug_dir.name)
            if removed_slugs:
                with self._lock:
                    for slug in removed_slugs:
                        prev = self._index.pop((slug, safe_id), None)
                        if prev is not None:
                            self._total_bytes -= prev["size_bytes"]
            return removed

    def size_bytes(self, block_id: str, model_id: str | None = None) -> int:
        safe_id = validate_block_id(block_id)
        with self._key_lock(safe_id):
            bin_path, _ = self._find_block_paths(safe_id, model_id)
            return int(bin_path.stat().st_size)

    def list_blocks(self, model_id: str | None = None) -> list[dict]:
        """List stored blocks from the in-memory index (no filesystem walk)."""
        target_slug = model_slug(model_id) if model_id is not None else None
        with self._lock:
            if target_slug is None:
                return [dict(e) for e in self._index.values()]
            return [dict(e) for e in self._index.values() if e["model_slug"] == target_slug]

    def evict(
        self,
        *,
        max_bytes: int | None = None,
        max_age_seconds: float | None = None,
        protected_ids: set[str] | None = None,
        now: float | None = None,
    ) -> dict:
        """Evict expired (TTL) and/or least-recently-used blocks to meet ``max_bytes``.

        Operates on the in-memory LRU index in O(evicted) time without walking
        the filesystem. Protected block IDs (if provided) are never evicted.
        Returns ``{deleted_blocks, freed_bytes, remaining_bytes}``.
        """
        protected = set(protected_ids or ())
        now_ts = time.time() if now is None else float(now)
        to_unlink: list[dict] = []

        with self._lock:
            # Phase 1: TTL expiration (index is ordered oldest-access first)
            if max_age_seconds is not None:
                expired_keys: list[tuple[str, str]] = []
                for key, e in self._index.items():
                    if (now_ts - e["mtime"]) <= max_age_seconds:
                        break
                    if e["block_id"] in protected:
                        continue
                    expired_keys.append(key)
                for key in expired_keys:
                    e = self._index.pop(key)
                    self._total_bytes -= e["size_bytes"]
                    to_unlink.append(e)

            # Phase 2: LRU disk-quota eviction (oldest-access first)
            if max_bytes is not None and self._total_bytes > max_bytes:
                lru_keys: list[tuple[str, str]] = []
                projected = self._total_bytes
                for key, e in self._index.items():
                    if projected <= max_bytes:
                        break
                    if e["block_id"] in protected:
                        continue
                    lru_keys.append(key)
                    projected -= e["size_bytes"]
                for key in lru_keys:
                    e = self._index.pop(key)
                    self._total_bytes -= e["size_bytes"]
                    to_unlink.append(e)

            remaining_bytes = self._total_bytes

        # Unlink files outside self._lock so concurrent reads/writes proceed
        deleted = 0
        freed = 0
        for e in to_unlink:
            with self._key_lock(e["block_id"]):
                e["bin_path"].unlink(missing_ok=True)
                e["meta_path"].unlink(missing_ok=True)
            deleted += 1
            freed += e["size_bytes"]

        return {
            "deleted_blocks": deleted,
            "freed_bytes": freed,
            "remaining_bytes": remaining_bytes,
        }


class SessionIndex:
    """Persistent per-session index under ``<root>/sessions/``."""

    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.sessions_dir = self.root / "sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _path(self, session_id: str) -> Path:
        safe = validate_session_id(session_id)
        return self.sessions_dir / f"{safe}.json"

    def _read(self, session_id: str) -> dict:
        path = self._path(session_id)
        if not path.is_file():
            raise SessionNotFoundError(session_id)
        return json.loads(path.read_text("utf-8"))

    def _write(self, session: dict) -> None:
        session["updated_at"] = utc_now()
        _atomic_write(
            self._path(session["session_id"]),
            json.dumps(session, indent=2).encode("utf-8"),
        )

    def create(self, model_id: str, session_id: str | None = None,
               title: str | None = None) -> dict:
        session_id = session_id or f"sess_{secrets.token_hex(8)}"
        safe = validate_session_id(session_id)
        with self._lock:
            path = self._path(safe)
            if path.is_file():
                raise StorageError(f"session already exists: {safe}")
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
            _atomic_write(path, json.dumps(session, indent=2).encode("utf-8"))
            return session

    def get(self, session_id: str) -> dict:
        with self._lock:
            return self._read(session_id)

    def list(self, model_id: str | None = None, state: str | None = None) -> list[dict]:
        out = []
        with self._lock:
            paths = sorted(self.sessions_dir.glob("*.json"))
            for path in paths:
                try:
                    s = json.loads(path.read_text("utf-8"))
                except Exception:
                    log.warning("skipping unreadable session file: %s", path)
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
            s = self._read(session_id)
            if any(b["block_id"] == block_descriptor["block_id"] for b in s["blocks"]):
                return s  # idempotent
            descriptor: dict = {
                "block_id": block_descriptor["block_id"],
                "start_pos": int(block_descriptor["start_pos"]),
                "token_count": int(block_descriptor.get("token_count", 0)),
                "kind": str(block_descriptor.get("kind", "prefix")),
                "created_at": utc_now(),
            }
            if block_descriptor.get("token_hash") is not None:
                descriptor["token_hash"] = str(block_descriptor["token_hash"])
            # carry the token IDs so the retrieval layer can score relevance
            # without loading every block from disk
            toks = block_descriptor.get("tokens")
            if toks is not None:
                descriptor["tokens"] = [int(t) for t in toks]
            s["blocks"].append(descriptor)
            s["total_tokens"] = _logical_total_tokens(s["blocks"])
            self._write(s)
            return s

    def update(self, session_id: str, **fields) -> dict:
        with self._lock:
            s = self._read(session_id)
            for k, v in fields.items():
                if k in ("session_id", "blocks", "created_at"):
                    continue
                s[k] = v
            self._write(s)
            return s

    def delete(self, session_id: str) -> bool:
        with self._lock:
            path = self._path(session_id)
            if path.is_file():
                path.unlink(missing_ok=True)
                return True
            return False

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


def gc_orphans(store, sessions) -> dict:
    """Delete blocks not referenced by any existing session.

    Works with both ``BlockStore``/``SessionIndex`` and the Valkey equivalents.
    Uses batch key deletion when supported by the store (e.g. ``ValkeyBlockStore``)
    to avoid per-orphan keyspace scans.
    Returns ``{deleted_blocks, freed_bytes, retained_blocks}``.
    """
    referenced: set[str] = set()
    for sess in sessions.list():
        for b in sess.get("blocks", []) or []:
            bid = b.get("block_id")
            if bid:
                referenced.add(str(bid))

    deleted = 0
    freed = 0
    retained = 0
    orphan_entries: list[dict] = []
    for entry in store.list_blocks():
        bid = entry["block_id"]
        if bid in referenced:
            retained += 1
            continue
        orphan_entries.append(entry)

    if orphan_entries and hasattr(store, "delete_keys") and all("key" in e for e in orphan_entries):
        keys = [e["key"] for e in orphan_entries]
        deleted = int(store.delete_keys(keys))
        freed = sum(int(e.get("size_bytes", 0)) for e in orphan_entries)
    else:
        for entry in orphan_entries:
            bid = entry["block_id"]
            size = int(entry.get("size_bytes", 0))
            if store.delete(bid, entry.get("model_id")):
                deleted += 1
                freed += size
    return {
        "deleted_blocks": deleted,
        "freed_bytes": freed,
        "retained_blocks": retained,
    }
