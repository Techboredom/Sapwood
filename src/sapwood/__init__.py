"""sapwood-kv: network-based disk KV cache for vLLM.

Public API (stable, covered by tests):

* ``storage``  — BlockStore + SessionIndex (disk, content-addressable, CRC32 + LRU/TTL + GC)
* ``protocol`` — framed TCP/TLS protocol (KVCacheClient, auth, batch load/exists)
* ``server``   — CacheServer / CacheService (owns the disk store)
* ``proxy``    — OpenAI-compatible hysteresis sliding-window + BM25 retrieval proxy
* ``retrieval``— BlockSelectionPolicy + assemble_window (Jaccard & BM25/IDF)
* ``valkey_backend`` — optional remote Valkey storage (stdlib-only RESP2 client)
* ``cacheblend`` — CacheBlend-style selective-recompute planning
* ``connector``— KVResumeManager (session resume without recompute)
* ``config``   — ServerConfig / ClientConfig
"""

from . import storage, protocol, retrieval, config, connector, server, proxy
from .storage import (
    BlockStore,
    SessionIndex,
    BlockNotFoundError,
    BlockCorruptedError,
    SessionNotFoundError,
    StorageError,
    block_id_for,
    gc_orphans,
    model_slug,
    validate_block_id,
    validate_session_id,
)
from .protocol import (
    AuthenticationError,
    KVCacheClient,
    build_client_ssl_context,
    build_server_ssl_context,
)
from .server import CacheService, CacheServer
from .proxy import (
    ProxyConfig,
    WindowResult,
    ConversationWindowManager,
    SapwoodProxyServer,
    middle_truncate_text,
    middle_truncate_message,
)
from .retrieval import (
    BlockSelectionPolicy,
    recency_scorer,
    assemble_window,
    window_summary,
    combined_score,
    token_jaccard,
    compute_idf,
    bm25_score,
    bm25_scorer,
)
from .cacheblend import compute_reuse_plan, reuse_plan_summary, ReusePlan
from .connector import KVResumeManager, build_default_manager
from .config import ServerConfig, ClientConfig, resolve_auth_token
from .valkey_backend import make_backend as make_valkey_backend, ValkeyBlockStore, ValkeySessionIndex
from .valkey_client import ValkeyClient, ValkeyError
from . import vllm_adapter

__version__ = "1.0.3"

__all__ = [
    "BlockStore",
    "SessionIndex",
    "BlockNotFoundError",
    "BlockCorruptedError",
    "SessionNotFoundError",
    "StorageError",
    "block_id_for",
    "gc_orphans",
    "model_slug",
    "validate_block_id",
    "validate_session_id",
    "AuthenticationError",
    "KVCacheClient",
    "build_client_ssl_context",
    "build_server_ssl_context",
    "CacheService",
    "CacheServer",
    "ProxyConfig",
    "WindowResult",
    "ConversationWindowManager",
    "SapwoodProxyServer",
    "middle_truncate_text",
    "middle_truncate_message",
    "proxy",
    "BlockSelectionPolicy",
    "recency_scorer",
    "assemble_window",
    "window_summary",
    "combined_score",
    "token_jaccard",
    "compute_idf",
    "bm25_score",
    "bm25_scorer",
    "compute_reuse_plan",
    "reuse_plan_summary",
    "ReusePlan",
    "KVResumeManager",
    "build_default_manager",
    "make_valkey_backend",
    "ValkeyBlockStore",
    "ValkeySessionIndex",
    "ValkeyClient",
    "ValkeyError",
    "ServerConfig",
    "ClientConfig",
    "resolve_auth_token",
    "vllm_adapter",
    "__version__",
]
