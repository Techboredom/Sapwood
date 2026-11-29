"""Configuration for the sapwood KV-cache stack."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


def resolve_auth_token(
    auth_token: str | None = None,
    auth_token_file: str | None = None,
) -> str | None:
    """Resolve an authentication token from a direct string or a secret file.

    Direct ``auth_token`` takes precedence over ``auth_token_file``. Raises
    ``ValueError`` if a configured token or file is empty.
    """
    if auth_token is not None:
        if not isinstance(auth_token, str) or not auth_token:
            raise ValueError("auth_token must be a non-empty string")
        return auth_token
    if auth_token_file is not None:
        raw = Path(auth_token_file).read_text(encoding="utf-8").strip()
        if not raw:
            raise ValueError(f"auth_token_file is empty: {auth_token_file!r}")
        return raw
    return None


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 7676
    cache_dir: str = ".sapwood-cache"
    # "disk" (local, default) or "valkey" (remote, network-shared)
    backend: str = "disk"
    # used when backend == "valkey": redis://host:port/db
    valkey_url: str = "redis://127.0.0.1:6379/0"
    max_connections: int = 256
    # optional disk quota in bytes (LRU eviction when exceeded; None = unbounded)
    max_cache_bytes: int | None = None
    # optional block TTL in seconds (None = no automatic expiration)
    block_ttl_seconds: float | None = None
    # optional shared-secret authentication token (or path to file containing it)
    auth_token: str | None = None
    auth_token_file: str | None = None
    # optional TLS server certificate, private key, and CA bundle (for mTLS)
    tls_certfile: str | None = None
    tls_keyfile: str | None = None
    tls_cafile: str | None = None
    tls_require_client_cert: bool = False

    def __post_init__(self) -> None:
        if not (0 <= int(self.port) <= 65535):
            raise ValueError(f"invalid port: {self.port!r}")
        if self.backend not in ("disk", "valkey"):
            raise ValueError(f"unsupported backend: {self.backend!r}")
        if int(self.max_connections) < 1:
            raise ValueError(f"max_connections must be >= 1, got {self.max_connections!r}")
        if self.max_cache_bytes is not None and int(self.max_cache_bytes) < 0:
            raise ValueError(f"max_cache_bytes must be >= 0, got {self.max_cache_bytes!r}")
        if self.block_ttl_seconds is not None and float(self.block_ttl_seconds) <= 0:
            raise ValueError(f"block_ttl_seconds must be > 0, got {self.block_ttl_seconds!r}")
        if self.auth_token is not None and self.auth_token == "":
            raise ValueError("auth_token must not be empty (use None to disable)")
        if self.tls_keyfile and not self.tls_certfile:
            raise ValueError("tls_keyfile requires tls_certfile")
        if self.tls_require_client_cert:
            if not self.tls_certfile:
                raise ValueError("tls_require_client_cert requires tls_certfile")
            if not self.tls_cafile:
                raise ValueError("tls_require_client_cert requires tls_cafile")


@dataclass
class ClientConfig:
    host: str = "127.0.0.1"
    port: int = 7676
    timeout: float = 60.0
    # key used by the vLLM plugin to identify blocks
    model_id: str = "unknown"
    # how many hot blocks the GPU window keeps
    max_hot_blocks: int = 4
    # hard token budget for the hot window (None = unbounded, use max_hot_blocks)
    window_max_tokens: int | None = None
    # block size in tokens (must match the KV connector's block size)
    block_size: int = 16
    # pinned block ids kept in the window regardless of relevance (anchors / system prompt)
    pinned_blocks: list[str] = field(default_factory=list)
    # weights for the lexical relevance scorer: (relevance, recency)
    relevance_weight: float = 1.0
    recency_weight: float = 0.25
    # lexical scoring algorithm: "jaccard" (default) or "bm25" (IDF-weighted)
    relevance_mode: str = "jaccard"
    # fraction of window tokens allowed to be recomputed by the CacheBlend
    # quality-recovery path (0 disables recompute entirely)
    recompute_fraction: float = 0.15
    # optional authentication token and TLS transport settings
    auth_token: str | None = None
    tls: bool = False
    tls_cafile: str | None = None
    tls_certfile: str | None = None
    tls_keyfile: str | None = None
    tls_server_hostname: str | None = None
    tls_insecure_skip_verify: bool = False

    def __post_init__(self) -> None:
        if not (0 <= int(self.port) <= 65535):
            raise ValueError(f"invalid port: {self.port!r}")
        if self.timeout <= 0:
            raise ValueError(f"timeout must be > 0, got {self.timeout!r}")
        if self.max_hot_blocks < 1:
            raise ValueError(f"max_hot_blocks must be >= 1, got {self.max_hot_blocks!r}")
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size!r}")
        if self.relevance_mode not in ("jaccard", "bm25"):
            raise ValueError(f"unsupported relevance_mode: {self.relevance_mode!r}")
        if not (0.0 <= self.recompute_fraction <= 1.0):
            raise ValueError(
                f"recompute_fraction must be in [0.0, 1.0], got {self.recompute_fraction!r}"
            )
        if self.auth_token is not None and self.auth_token == "":
            raise ValueError("auth_token must not be empty (use None to disable)")
        if self.tls_keyfile and not self.tls_certfile:
            raise ValueError("tls_keyfile requires tls_certfile")
