# sapwood-kv

A **network-based disk KV cache for vLLM**. Its purpose: keep long conversations
(and their KV blocks) alive across process boundaries so a session can be
**resumed without re-running the whole prefill** — and so several long
conversations can live under one model's limited GPU memory by keeping only a
hot window on-device while the rest lives in a shared disk store.

Built from scratch on vLLM's native KV-connector API.

## Goal

> Extend practical session length on a single model and enable sessions to be
> resumed without having to re-compute all the context.

Two halves, working together:

1. **Networked KV cache & session resume** (`sapwood-kv-server` +
   `SapwoodKVConnector`). KV cache blocks (sharded per tensor-parallel rank) are
   stored in a content-addressed disk or Valkey store behind a framed TCP/TLS
   protocol so prefixes can be reloaded without re-running full prefill.
2. **Long conversations past `max_model_len`** (`sapwood-proxy`). An optional
   OpenAI-compatible proxy that keeps multi-turn sessions running indefinitely
   past vLLM's `max_model_len` via prefix-cache-friendly hysteresis compaction,
   BM25 retrieval of omitted turns, and deterministic middle-truncation for
   oversized tool outputs or single-turn pastes.

## What this is not

- **Not a literal extension of a single forward pass's attention window.** Any
  individual vLLM inference call still attends to at most `max_model_len`
  tokens (no RoPE scaling or attention modification). Instead, `sapwood-proxy`
  keeps long multi-turn conversations within `max_model_len` using hysteresis
  sliding-window compaction, BM25 retrieval over omitted turns, and
  middle-truncation of oversized single messages.
- **Not a session-fork or branching store.** Session indexes are append-only
  (though content-addressed prefix blocks naturally deduplicate shared prefixes
  on disk).
- **Synchronous KV connector (`load_async=False`) with partial live GPU
  coverage.** Live runs on 4× NVIDIA A16 (`vllm/vllm-openai:nightly` +
  `thinkingmachines/Inkling-2-Mini`) have verified `SapwoodKVConnector` booting
  with `SupportsHMA` (11,136 blocks / 5.44 GiB, `max_model_len=292,736`) and
  live `sapwood-proxy` window compaction on multi-turn agent traffic.
  However, `SapwoodKVConnector` currently loads blocks synchronously, and
  formal cross-restart KV-reload numerical-equivalence / latency benchmarks
  across other model families (Llama, Qwen, DeepSeek, etc.) have not yet been
  run.
- **Valkey backend is not verified against a live server.** The backend logic
  and stdlib RESP2 framing are covered by tests (in-process fake / socketpair),
  but no live `valkey-server` has been benchmarked here.

## Reference deployment: Inkling 2 Mini (works with any vLLM V1 model)

Sapwood operates at the **block level** (raw paged KV tensors + deterministic
cumulative prefix hashes + `:tp<r>of<N>` rank sharding) and works with any
vLLM V1 model (standard MHA/GQA, MLA, or hybrid-attention HMA models).

Our primary live reference deployment runs **Inkling 2 Mini**
([model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini)) on
4× NVIDIA A16 GPUs using `vllm/vllm-openai:nightly` (which natively supports
Inkling 2's hybrid attention, short-conv states, looped core, and extensible
auto KV cache sizing):

- **Hybrid attention (HMA)**: 20 sliding-window local layers + 4 full-attention
  global layers + short-conv state layers. Because `SapwoodKVConnector`
  subclasses vLLM's `SupportsHMA` and inspects registered KV cache groups
  dynamically, vLLM keeps HMA enabled — verified live at **11,136 KV blocks
  (5.44 GiB)** and **`max_model_len=292,736`** on 4× A16 (vs. 108 blocks /
  6,911 tokens when HMA is disabled).
- **Sparse MoE**: `n_routed_experts=128`, `num_experts_per_tok=8` — per-token
  routing; irrelevant to block-level KV storage.
- *(Historical note: `docs/looped-architecture.md` documents the earlier
  vLLM 0.34.0rc1 analysis before native Inkling 2 support landed in
  `vllm/vllm-openai:nightly`.)*

## Architecture

```
  Client (Zed / OpenAI SDK / curl)
     │  HTTP/1.1 + SSE (/v1/chat/completions)
     ▼
  ┌────────────────────────────────────────────────────────┐
  │  sapwood-proxy  (optional OpenAI sliding-window proxy) │
  │  • Hysteresis chunk compaction (preserves KV prefix)   │
  │  • BM25 retrieval over dropped turns (focused snippet) │
  │  • Deterministic middle-truncation for giant tool/user │
  └──────────────────────────┬─────────────────────────────┘
                             │  HTTP/1.1 (/v1/models, /tokenize, /v1/chat/completions)
                             ▼
  ┌────────────────────────────────────────────────────────┐
  │  vLLM V1 (any model, TP=1..N, standard or HMA hybrid)  │
  │  └─ SapwoodKVConnector (sapwood.vllm_adapter)          │
  └──────────────────────────┬─────────────────────────────┘
                             │  framed TCP/TLS (JSON control + binary KV bytes)
                             ▼
  ┌────────────────────────────────────────────────────────┐
  │  sapwood-kv-server  (disk or Valkey backend)           │
  │  └─ blocks/ + sessions/  (content-addressed, CRC32)    │
  └────────────────────────────────────────────────────────┘
```

- **Disk store** (`storage.py`) — content-addressed blocks + a per-session
  index with atomic temp+rename writes, ID validation (path-traversal safe),
  striped per-block locking, CRC32 integrity verification, an in-memory O(1)
  LRU/TTL eviction index (`BlockStore.evict`), and orphan garbage collection
  (`gc_orphans`). One server owns it.
- **Network protocol** (`protocol.py`) — length-prefixed frames over TCP or
  TLS 1.2+ (including mTLS): JSON header for control + raw binary payload for
  blocks (no base64 overhead). Supports shared-secret `auth` handshake,
  single-block and batch verbs (`exists_blocks`, `load_blocks`, `store_blocks`
  with single-frame multi-block packing and automatic chunking near the frame
  size limit), plus `gc_orphans` and `evict` RPCs. `KVCacheClient` serializes
  socket access safely across threads.
- **Server** (`server.py`) — `sapwood-kv-server`; bounded thread-per-client
  server (`--max-connections`) using `selectors.DefaultSelector`, optional
  TLS/mTLS and constant-time token auth, optional LRU disk quota
  (`--max-cache-bytes`) and TTL (`--block-ttl-seconds`), graceful corruption
  fallback to recompute, `--healthcheck`, and clean `SIGTERM` shutdown.
- **Resume manager** (`connector.py`) — protocol-backed store/load/resume
  using batch `load_blocks` / `exists_blocks`, retrieval-window assembly,
  CacheBlend selective recompute, and `gc_orphans` / `evict` helpers.
- **RAG-style selection** (`retrieval.py`) — decides which blocks enter the
  hot GPU window using pinned anchors + recency + lexical relevance
  (token-overlap **Jaccard** or IDF-weighted **Okapi BM25**, plus a pluggable
  semantic `scorer=` hook).
- **OpenAI sliding-window proxy & Web UI** (`proxy.py`, `proxy_ui.py`) —
  `sapwood-proxy`; 100% stdlib HTTP/1.1 + SSE proxy with a built-in Web Admin
  Dashboard at `/ui`, Prometheus `/metrics`, dynamic model-endpoint management
  with optional `--state-file` persistence, prefix-sticky multi-replica routing
  and automatic failover, `/v1/models` `max_model_len` auto-discovery,
  `/tokenize` exact counting, hysteresis compaction (`target_fill_ratio=0.75`),
  deterministic middle-truncation, BM25 retrieval over dropped turns, and
  body-size/concurrency guards.
- **CLI Admin Tool** (`cli.py`) — `sapwood-ctl` (`ping`, `stats`, `sessions`,
  `gc`, `evict`) for quick terminal inspection and maintenance of
  `sapwood-kv-server`.
- **vLLM connector** (`vllm_adapter.py`) — a `KVConnectorBase_V1` +
  `SupportsHMA` subclass wired against the vLLM V1 API (scheduler + worker
  sides, TP-sharded `:tp<r>of<N>` block IDs, sessionless cumulative SHA-256
  prefix hashing with prefix-windowed short-circuiting, heterogeneous
  multi-group HMA support, batch `exists_blocks` / `load_blocks` /
  `store_blocks`, TLS/auth config, and safe tensor page
  serialization/rehydration). Verified booting with HMA KV cache expansion on
  4× NVIDIA A16 (`Inkling-2-Mini`, `max_model_len=292736`); end-to-end KV
  reload accuracy across model families is still being exercised live.

## Quick start (this repository)

The repository ships with no dependencies beyond Python 3.10+; the server
uses stdlib only. Dev tooling uses pytest.

```bash
cd sapwood

# create an isolated venv (recommended — the system Python blocks pip writes)
python3 -m venv .venv
source .venv/bin/activate

# install editable + dev extras
python3 -m pip install -e ".[dev]"

# one-shot smoke: start the server, run resume against it
sapwood-kv-server --host 127.0.0.1 --port 7676 --cache-dir .sapwood-cache &
```

Then, from any client (or the vLLM connector), talk to the server:

```python
from sapwood import KVCacheClient, KVResumeManager, BlockSelectionPolicy
from sapwood.connector import build_default_manager

with KVCacheClient("127.0.0.1", 7676) as client:
    session = client.create_session("Inkling-2-Mini", title="long-chat")
    sid = session["session_id"]

    # store a computed block (payload = opaque KV bytes)
    client.store_block(block_id=..., model_id="Inkling-2-Mini", start_pos=0,
                       kind="prefix", token_hash="<hash>", token_count=16,
                       session_id=sid, payload=b"...")

    # batch existence check or batch load in one round-trip
    present = client.exists_blocks(["b1", "b2"], model_id="Inkling-2-Mini")
    loaded = client.load_blocks(["b1", "b2"], model_id="Inkling-2-Mini")

    # resume without recomputing: batch-loads selected blocks from the server
    mgr = KVResumeManager(client)
    hot = mgr.resume_session(sid)   # list of (meta, payload), oldest first
```

See `tests/test_protocol.py`, `tests/test_features.py`, and
`tests/test_security.py` for complete worked examples.

## Plumbing Sapwood into vLLM (any model)

`sapwood-kv` is 100% pure Python stdlib (`dependencies = []`), so installing it
into an existing vLLM environment or container never touches PyTorch, CUDA, or
vLLM dependencies.

### Step 1: Start `sapwood-kv-server`

```bash
# Bare metal / venv
sapwood-kv-server --host 0.0.0.0 --port 7676 \
  --cache-dir /data/sapwood-cache \
  --max-cache-bytes 85899345920 \
  --block-ttl-seconds 86400 \
  --auth-token-file /etc/sapwood/token

# Or via container (GHCR)
docker run -d --name sapwood-kv \
  -p 7676:7676 \
  -v sapwood-cache:/data/cache \
  -v /etc/sapwood:/etc/sapwood:ro \
  -e SAPWOOD_AUTH_TOKEN_FILE=/etc/sapwood/token \
  ghcr.io/<owner>/sapwood-server:latest
```

### Step 2: Install `sapwood-kv` into vLLM and pass `--kv-transfer-config`

Install the wheel (from a GitHub Release or local checkout) into the Python
environment that runs `vllm` using `--no-deps`:

```bash
# Existing venv / host
pip install --no-deps sapwood-kv  # or the .whl URL from GitHub Releases

# Or build the generic, model-free vLLM container included in this repo on top
# of ANY vllm/vllm-openai base tag:
docker build -f Dockerfile.vllm \
  --build-arg VLLM_IMAGE=vllm/vllm-openai:latest \
  -t sapwood-vllm:latest .

# Run with any model + standard vllm serve flags (auto-injects --kv-transfer-config):
docker run --gpus all -p 8000:8000 \
  -e SAPWOOD_SERVER_HOST=sapwood-kv \
  -e SAPWOOD_SERVER_PORT=7676 \
  -e SAPWOOD_AUTH_TOKEN_FILE=/etc/sapwood/token \
  -v /etc/sapwood:/etc/sapwood:ro \
  sapwood-vllm:latest \
  meta-llama/Llama-3.1-8B-Instruct --tensor-parallel-size 2
```

Then launch `vllm serve` for **any model** with `SapwoodKVConnector`:

```bash
export SAPWOOD_AUTH_TOKEN_FILE=/etc/sapwood/token   # optional, matches server

vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --host 0.0.0.0 --port 8000 \
  --kv-transfer-config '{
    "kv_connector": "SapwoodKVConnector",
    "kv_role": "kv_both",
    "kv_connector_module_path": "sapwood.vllm_adapter",
    "kv_connector_extra_config": {
      "server_host": "127.0.0.1",
      "server_port": 7676,
      "timeout": 60.0,
      "model_id": "meta-llama/Llama-3.1-8B-Instruct",
      "tls": false
    }
  }'
```

Key notes for `kv_connector_extra_config`:
- **`model_id`**: namespaces blocks inside `sapwood-kv-server` so one cache server can safely serve multiple different models.
- **Tensor parallelism (`--tensor-parallel-size N`)**: handled automatically — each worker reads its TP rank from vLLM and stores/loads distinct `:tp<rank>of<N>` shards while the scheduler verifies all shards exist before reusing a prefix.
- **Hybrid / HMA models** (e.g. sliding-window + full-attention layers like Inkling 2): supported via `SupportsHMA` without disabling vLLM's Hybrid Memory Allocator.
- **Auth & TLS**: prefer `SAPWOOD_AUTH_TOKEN_FILE` / `SAPWOOD_AUTH_TOKEN` / `SAPWOOD_TLS_CAFILE` env vars (so secrets stay out of `ps` / argv), or pass `auth_token_file` / `tls` / `tls_cafile` in `kv_connector_extra_config`.
- **Container entrypoint helper**: [`docker/vllm-entrypoint.sh`](docker/vllm-entrypoint.sh) automatically builds `--kv-transfer-config` from `SAPWOOD_SERVER_HOST`, `SAPWOOD_SERVER_PORT`, `SAPWOOD_TLS`, and `MODEL_ID` so you don't have to hand-escape JSON in Kubernetes manifests.

### Step 3 (Optional): Put `sapwood-proxy` in front of vLLM

To let conversations grow past vLLM's `max_model_len` without HTTP 400 errors
while keeping KV prefix cache hits hot:

```bash
# Bare metal / venv
sapwood-proxy \
  --host 0.0.0.0 --port 8080 \
  --upstream http://127.0.0.1:8000

# Or reuse the same sapwood-server container image with --entrypoint sapwood-proxy
docker run -d --name sapwood-proxy \
  -p 8080:8000 \
  --entrypoint sapwood-proxy \
  -e SAPWOOD_PROXY_UPSTREAM=http://vllm:8000 \
  ghcr.io/<owner>/sapwood-server:latest
```

Point your OpenAI client (Zed, OpenAI SDK, curl, etc.) at `http://<proxy>:8080/v1`.
Every `/v1/chat/completions` response includes diagnostic headers:
`X-Sapwood-Window-Applied`, `X-Sapwood-Messages-Dropped`,
`X-Sapwood-Retrieved-Turns`, `X-Sapwood-Messages-Truncated`,
`X-Sapwood-Input-Tokens`, and `X-Sapwood-Context-Limit`.

For a complete 3-workload Kubernetes deployment (`sapwood-proxy` + `vllm-inkling2` + `sapwood-kv`), see [`deploy/k8s/README.md`](deploy/k8s/README.md).

## Security (TLS, mTLS, and token auth)

For any non-loopback deployment, enable both TLS and token authentication (or
mutual TLS):

- **TLS 1.2+**: pass `--tls-certfile` and `--tls-keyfile` (or set
  `SAPWOOD_TLS_CERTFILE` / `SAPWOOD_TLS_KEYFILE`). Add `--tls-cafile` and
  `--tls-require-client-cert` to require client certificates (**mTLS**).
- **Token auth**: pass `--auth-token` / `--auth-token-file` (or set
  `SAPWOOD_AUTH_TOKEN` / `SAPWOOD_AUTH_TOKEN_FILE`). Every new connection must
  complete an `{"type": "auth", "token": "..."}` handshake (verified in
  constant time with `hmac.compare_digest`) before any cache operation is
  accepted; invalid or missing credentials raise `AuthenticationError` and
  close the connection.

```bash
# server with TLS + token file
sapwood-kv-server --host 0.0.0.0 --port 7676 \
    --tls-certfile /etc/sapwood/server.pem \
    --tls-keyfile /etc/sapwood/server.key \
    --auth-token-file /etc/sapwood/token
```

```python
from sapwood import KVCacheClient

with KVCacheClient(
    "cache.internal",
    7676,
    auth_token="my-shared-secret",
    tls=True,
    tls_cafile="/etc/sapwood/ca.pem",
    # optional for mTLS:
    # tls_certfile="/etc/sapwood/client.pem",
    # tls_keyfile="/etc/sapwood/client.key",
) as client:
    assert client.ping()
```

In `vllm_adapter.py`, configure `auth_token` / `auth_token_file`, `tls`,
`tls_cafile`, `tls_certfile`, `tls_keyfile`, `tls_server_hostname`, or
`tls_insecure_skip_verify` inside `kv_connector_extra_config` (or set
`SAPWOOD_AUTH_TOKEN` / `SAPWOOD_AUTH_TOKEN_FILE` / `SAPWOOD_TLS_CAFILE` in the
vLLM worker environment).

## Deploying with Docker / Podman

A multi-stage, non-root `Dockerfile` (based on `python:3.12-slim`) is included
at the repo root. All `sapwood-kv-server` flags can be supplied via
`SAPWOOD_*` environment variables or appended as CLI arguments, and the built-in
`HEALTHCHECK` runs `sapwood-kv-server --healthcheck` (automatically honoring
`SAPWOOD_PORT`, TLS, and auth settings).

```bash
# build the image (works with docker or podman)
docker build -t sapwood-kv:latest .

# run with persistent disk cache, 10 GiB LRU quota, TLS, and token auth
docker run -d --name sapwood-kv \
    -p 7676:7676 \
    -v sapwood-cache:/data/cache \
    -v /path/to/certs:/etc/sapwood:ro \
    -e SAPWOOD_MAX_CACHE_BYTES=10737418240 \
    -e SAPWOOD_BLOCK_TTL_SECONDS=86400 \
    -e SAPWOOD_TLS_CERTFILE=/etc/sapwood/server.pem \
    -e SAPWOOD_TLS_KEYFILE=/etc/sapwood/server.key \
    -e SAPWOOD_AUTH_TOKEN_FILE=/etc/sapwood/token \
    sapwood-kv:latest

# or run backed by an external Valkey server
docker run -d --name sapwood-kv \
    -p 7676:7676 \
    -e SAPWOOD_BACKEND=valkey \
    -e SAPWOOD_VALKEY_URL=redis://valkey:6379/0 \
    -e SAPWOOD_BLOCK_TTL_SECONDS=3600 \
    -e SAPWOOD_AUTH_TOKEN="change-me" \
    sapwood-kv:latest
```

### CI & Releases (Forgejo local + GitHub distribution)

- **GitHub Actions (`.github/workflows/`)** — public distribution:
  - `ci.yml`: runs `pytest` across Python 3.10/3.12/3.13, validates `docker/vllm-entrypoint.sh` & package builds, and smoke-tests both `sapwood-kv-server` and `sapwood-proxy` inside the built container.
  - `release.yml`: on `v*` / `[0-9]*.*` tags (or manual `workflow_dispatch`), builds `.whl`/`.tar.gz`/`SHA256SUMS.txt`, pushes multi-arch (`linux/amd64`, `linux/arm64`) `ghcr.io/<owner>/sapwood-server`, and creates a GitHub Release with all assets attached.
- **Forgejo Actions (`.forgejo/workflows/`)** — local cluster builds:
  - `build-container.yml` & `build-vllm-inkling2.yml`: push `sapwood-server` and `sapwood-vllm-inkling2` to the internal registry on `main` (path-filtered) and on tag pushes via `release-tags.yml`. Forgejo ignores `.github/workflows/` automatically whenever `.forgejo/workflows/` exists.

## Storage backends

The server owns the store and exposes one framed TCP interface, so swapping the
backend is invisible to clients. Two are supported:

| Backend | Where | Notes |
| --- | --- | --- |
| `disk` (default) | local files under `--cache-dir` | 100% stdlib, atomic temp+rename writes, LRU/TTL eviction |
| `valkey` | a Valkey server over TCP (`--valkey-url`) | remote / shared across nodes, binary framing + `EX` TTL |

No third-party client is needed for either — the Valkey backend speaks RESP2
through a minimal thread-safe stdlib client (`valkey_client.py`), so the
package stays dependency-free and US-origin. Valkey itself is a Linux
Foundation project (BSD-3-Clause) — not a Chinese-origin dependency.

```bash
# remote, shared across nodes (with 1-hour TTL per block)
sapwood-kv-server --backend valkey --valkey-url redis://127.0.0.1:6379/0 \
    --block-ttl-seconds 3600

# one server, one disk (the default, with a 10 GiB LRU quota)
sapwood-kv-server --cache-dir .sapwood-cache --max-cache-bytes 10737418240
```

Implementation notes / limits:

- **Keys**: `sb:blk:<model_slug>:<block_id>` and `sb:sess:<session_id>`.
- **Binary block encoding**: blocks are stored as a single compact binary
  frame (`SWB2` magic + JSON metadata + raw KV payload bytes) so a block's
  metadata and payload round-trip in one `GET` with zero base64 overhead.
  Legacy v1 JSON+base64 block entries are still decoded seamlessly on read.
- **Key iteration**: uses cursor-based `SCAN` (not blocking `KEYS`) on
  `ValkeyClient` to list blocks/sessions without stalling the server (falling
  back to `KEYS` only for minimal test doubles). Listing sessions still scans
  `sb:sess:*` — fine for small-to-moderate session counts, not designed for
  100k+ sessions.
- **TTL**: setting `--block-ttl-seconds` (`ServerConfig.block_ttl_seconds`)
  passes `EX <seconds>` on `ValkeyBlockStore.store` so Valkey expires block
  keys natively.
- **Concurrency**: `ValkeyClient` serializes socket I/O with an `RLock`, and
  `ValkeySessionIndex` guards session mutations per process (`create` uses
  atomic `SET NX`). Across processes, run one `sapwood-kv-server` per Valkey
  database.
- The optional `valkey`/`redis` PyPI client is *not* used — the RESP2 client is
  stdlib-only. If you'd rather use the official client, pass a `client` object
  (anything with `set`/`get`/`delete`/`exists`/`keys`, plus optional
  `get_bytes`/`scan`) to `sapwood.valkey_backend.make_backend(config, client=...)`.
- Live-server end-to-end (vLLM -> server -> Valkey -> resume) is **not**
  verified in this environment — the backend logic is covered by tests with an
  in-process fake client, but a real Valkey server must be run for an actual
  deploy.

## Integrity, eviction, and garbage collection

- **CRC32 payload integrity**: both `BlockStore` and `ValkeyBlockStore` record
  `size_bytes` and an unsigned `crc32` checksum in block metadata on `store`,
  and verify both on `load` (raising `BlockCorruptedError` on mismatch; legacy
  blocks without `crc32` remain readable). Over the network protocol,
  `CacheService` catches `BlockCorruptedError`, logs the failure, and reports
  `found: False, corrupted: True` so clients safely fall back to recomputing
  the block instead of loading corrupt KV state.
- **LRU & TTL eviction**:
  - On the **disk** backend, `BlockStore.load` updates the `.bin` file's
    `mtime` for LRU tracking. Configure `--max-cache-bytes` and/or
    `--block-ttl-seconds` on `sapwood-kv-server` to auto-evict expired or
    least-recently-used blocks after each `store_block` (protecting the newly
    stored block), or trigger eviction explicitly via `client.evict(...)` /
    `mgr.evict(...)`.
  - On the **Valkey** backend, `--block-ttl-seconds` sets native key expiry
    (`EX`) on every stored block.
- **Orphan garbage collection**: deleting a session leaves its blocks on disk
  so shared blocks referenced by other sessions are not broken. Run
  `client.gc_orphans()` or `mgr.gc_orphans()` (backed by
  `sapwood.gc_orphans(store, sessions)`) to reclaim blocks no longer
  referenced by any session while preserving shared blocks.

```python
# manual maintenance over the framed protocol
gc_stats = mgr.gc_orphans()
# -> {"deleted_blocks": 4, "freed_bytes": 65536, "retained_blocks": 8}

evict_stats = mgr.evict(max_bytes=1024 * 1024 * 1024, max_age_seconds=3600)
# -> {"deleted_blocks": 3, "freed_bytes": 49152, "remaining_bytes": ...}
```

## Retrieval-assembly (hot window)

The RAG-style path decides *which* blocks enter the GPU window each turn:

```python
from sapwood import KVResumeManager, BlockSelectionPolicy, assemble_window
from sapwood.connector import build_default_manager

mgr = build_default_manager(
    "127.0.0.1", 7676, "Inkling-2-Mini",
    max_hot_blocks=4,
    relevance_mode="bm25",   # "jaccard" (default) or "bm25" (IDF-weighted)
)

# 1) assemble the window (e.g. a 256K-token budget, 1M conversation):
selected, summary = mgr.assemble_context(
    session_id, query_tokens=[...],     # token IDs of the current query
    max_blocks=4, max_tokens=65536,      # e.g. ~64K tokens of context
    pinned=["b_anchor_system_prompt"],  # anchors always kept
)

# 2) batch-load the payloads for those blocks in one round-trip
hot = mgr.resume_session(session_id, query_tokens=[...])
for meta, payload in hot:
    ...  # feed to vLLM / restore KV
```

`assemble_context` (and `resume_session(query_tokens=...)`) scores every stored
block by **lexical relevance to the query** plus a **recency bonus**,
force-includes pinned anchors, then greedily fills the budget and returns the
blocks ordered **oldest-first** so the model sees a coherent, ordered context.

- **Two built-in lexical modes**:
  - `relevance_mode="jaccard"` (default): token-overlap Jaccard similarity
    blended with recency.
  - `relevance_mode="bm25"`: Okapi BM25 with IDF weighting computed across all
    blocks in the session (`compute_idf`, `bm25_score`, `bm25_scorer`),
    normalized to `[0, 1]` before blending with recency so rare query tokens
    outweigh high-frequency boilerplate/stopwords.
- **Relevance is lexical, not semantic.** A semantic (embedding-based) scorer
  can be plugged in via the `scorer=` argument to `assemble_window` / the
  `BlockSelectionPolicy` hook — it is not bundled here.
- **Anchors are additive, not capped** — pinned blocks are always kept and do
  not count toward the `max_blocks` budget.
- **Budget** — `max_blocks` (hard block cap) and/or `max_tokens` (hard token
  cap). The whole conversation (even 1M tokens) lives on disk; only the window
  is GPU-resident.

Every block stores its token IDs in the meta sidecar (persisted on `store`),
which is what makes the lexical scoring local and cheap.

## CacheBlend-style selective recompute

When an assembled window is replayed into the model, the cached KV for a block is
computed under a prefix that included the blocks we skipped. The window is not a
perfect contiguous prefix replay, so blocks that follow a gap are stale.

The CacheBlend pattern recovers quality cheaply: recompute only the most-affected
blocks and reuse the rest as-is. `sapwood.cacheblend.compute_reuse_plan` decides
this over the assembled window:

- **Staleness** is a structural proxy (no model, no GPU): a kept block is stale
  when its immediate left neighbor in the window does not end exactly where it
  starts — the gap is the skipped context that block's hidden states were
  computed against. The **first** kept block is the assumed base of the replayed
  context (staleness 0); pinned anchors are trusted (staleness 0) and never recomputed.
- **Budget**: recompute the most-stale blocks until the recompute-token budget
  (`recompute_fraction` × the window's total tokens, default **0.15** in
  `ClientConfig`) is exhausted. At least the single most-stale block is
  recomputed when any are stale (a block is the atomic unit here — the original
  CacheBlend paper sub-selects tokens, which needs attention statistics the
  model must supply). Set `recompute_fraction=0` to disable recompute entirely.
- **Returns** a `ReusePlan` (`reusable` / `recompute` lists + `staleness` +
  token accounting) — the engine does the actual recompute; this layer only decides.

```python
from sapwood import KVResumeManager
from sapwood.cacheblend import reuse_plan_summary

mgr = build_default_manager("127.0.0.1", 7676, "Inkling-2-Mini", max_hot_blocks=4)
selected, summary, plan = mgr.assemble_window_with_reuse(session_id, query_tokens=[...])
print(reuse_plan_summary(plan))

# reusable blocks  -> load payloads via mgr.resume_session / load_block
# recompute blocks -> re-run prefill for them (vLLM-side)
```

`KVResumeManager.recompute_blocks(session_id, ...)` is the one-call convenience
that returns just the blocks needing recompute.

Honestly, what it is not: it is not a token-level quality-recovery algorithm and
it does not compute attention. The engine-level hook for real recompute decisions
(top-K tokens by attention deviation, or a model-supplied staleness fn) is the
`staleness_fn` argument to `compute_reuse_plan` — plug it in where you have the
model; this layer stays model-free and fully testable.

## Running the tests

```bash
. .venv/bin/activate
python3 -m pytest -q
```

196 stdlib tests pass out of the box (storage, integrity/eviction/GC, framed
protocol & batch verbs over real sockets, TLS/mTLS & token auth, CLI
healthcheck/SIGTERM, server end-to-end, retrieval & BM25, CacheBlend planning,
Valkey backend/RESP2, Web UI / dynamic endpoints / Prometheus `/metrics` /
async worker store / multi-replica failover / `sapwood-ctl`, regression suite,
and non-tensor adapter tests). An additional 3 PyTorch-dependent tests in
`tests/test_adapter.py` run when `torch` is installed (and are skipped
otherwise).

## Configuration

| Setting (CLI / Env var) | Where | Notes |
| --- | --- | --- |
| `--host` / `SAPWOOD_HOST` | `sapwood-kv-server` / `ServerConfig` | listen host (default `127.0.0.1`; `0.0.0.0` in container) |
| `--port` / `SAPWOOD_PORT` | `sapwood-kv-server` / `ServerConfig` | listen port (default `7676`) |
| `--cache-dir` / `SAPWOOD_CACHE_DIR` | `sapwood-kv-server` / `ServerConfig` | disk store root (default `.sapwood-cache`; `/data/cache` in container) |
| `--backend` / `SAPWOOD_BACKEND` | `sapwood-kv-server` / `ServerConfig` | `disk` (default) or `valkey` |
| `--valkey-url` / `SAPWOOD_VALKEY_URL` | `sapwood-kv-server` / `ServerConfig` | Valkey URL when `--backend=valkey` (default `redis://127.0.0.1:6379/0`) |
| `--max-connections` / `SAPWOOD_MAX_CONNECTIONS` | `sapwood-kv-server` / `ServerConfig` | max concurrent client connections (default `256`) |
| `--max-cache-bytes` / `SAPWOOD_MAX_CACHE_BYTES` | `sapwood-kv-server` / `ServerConfig` | optional disk quota in bytes; LRU eviction when exceeded (`None` = unbounded) |
| `--block-ttl-seconds` / `SAPWOOD_BLOCK_TTL_SECONDS` | `sapwood-kv-server` / `ServerConfig` | optional block TTL in seconds (disk eviction & Valkey `EX`; `None` = no expiry) |
| `--auth-token` / `SAPWOOD_AUTH_TOKEN` | `sapwood-kv-server` / `ServerConfig` | optional shared-secret bearer token |
| `--auth-token-file` / `SAPWOOD_AUTH_TOKEN_FILE` | `sapwood-kv-server` / `ServerConfig` | path to file containing shared-secret auth token |
| `--tls-certfile` / `SAPWOOD_TLS_CERTFILE` | `sapwood-kv-server` / `ServerConfig` | PEM server certificate path (enables TLS 1.2+) |
| `--tls-keyfile` / `SAPWOOD_TLS_KEYFILE` | `sapwood-kv-server` / `ServerConfig` | PEM private key path |
| `--tls-cafile` / `SAPWOOD_TLS_CAFILE` | `sapwood-kv-server` / `ServerConfig` | PEM CA bundle for client verification (mTLS) |
| `--tls-require-client-cert` / `SAPWOOD_TLS_REQUIRE_CLIENT_CERT` | `sapwood-kv-server` / `ServerConfig` | require valid client certs (mTLS; requires `--tls-cafile`) |
| `--healthcheck` | `sapwood-kv-server` | probe local server (TLS/auth aware) and exit 0/1 |
| `--log-level` / `SAPWOOD_LOG_LEVEL` | `sapwood-kv-server` | server log verbosity (default `INFO`) |
| `block_size` (tokens) | `config.ClientConfig` | must match vLLM's KV block size (default `16`) |
| `max_hot_blocks` | `config.ClientConfig` | hot window size in GPU (default `4`) |
| `window_max_tokens` | `config.ClientConfig` | optional hard token budget for the hot window (`None` = unbounded) |
| `pinned_blocks` | `ClientConfig` / `BlockSelectionPolicy` | block ids kept in the window regardless of recency |
| `relevance_mode` | `config.ClientConfig` | lexical scorer: `"jaccard"` (default) or `"bm25"` (IDF-weighted) |
| `relevance_weight` / `recency_weight` | `config.ClientConfig` | lexical relevance vs. recency weights (defaults `1.0` / `0.25`) |
| `recompute_fraction` | `config.ClientConfig` | CacheBlend selective-recompute budget (default `0.15`) |
| `auth_token` / `tls*` | `config.ClientConfig` / `KVCacheClient` | client bearer token and TLS/mTLS transport settings |
| `--upstream` / `SAPWOOD_PROXY_UPSTREAM` | `sapwood-proxy` | default upstream vLLM base URL (default `http://vllm-inkling2:8000`) |
| `--upstreams` / `SAPWOOD_PROXY_UPSTREAMS` | `sapwood-proxy` | optional per-model upstream routing (`model=url1\|url2,model2=url` or JSON object; supports prefix-sticky multi-replica failover) |
| `--state-file` / `SAPWOOD_PROXY_STATE_FILE` | `sapwood-proxy` | optional JSON file persisting UI-managed upstream endpoints across restarts |
| `--admin-token` / `SAPWOOD_PROXY_ADMIN_TOKEN` | `sapwood-proxy` | optional bearer token protecting `/admin/api/*` mutations & KV maintenance (also `--admin-token-file`) |
| `--kv-server` / `SAPWOOD_PROXY_KV_SERVER` | `sapwood-proxy` | optional `sapwood-kv-server` `host:port` for `/ui` dashboard stats, `/metrics`, GC & eviction |
| `--max-context-tokens` / `SAPWOOD_PROXY_MAX_CONTEXT_TOKENS` | `sapwood-proxy` | override model context limit (`0` = auto-discover from `/v1/models`) |
| `--reserve-output-tokens` / `SAPWOOD_PROXY_RESERVE_OUTPUT_TOKENS` | `sapwood-proxy` | output token headroom reserved below context limit (default `8192`) |
| `--target-fill-ratio` / `SAPWOOD_PROXY_TARGET_FILL_RATIO` | `sapwood-proxy` | hysteresis low-water fill ratio after compaction (default `0.75`) |
| `--rag-top-k` / `SAPWOOD_PROXY_RAG_TOP_K` | `sapwood-proxy` | max dropped turns retrieved via BM25 into final user turn (default `4`, `0` disables) |
| `--max-tool-output-ratio` / `SAPWOOD_PROXY_MAX_TOOL_OUTPUT_RATIO` | `sapwood-proxy` | deterministic per-tool-message middle-truncation cap as fraction of input budget (default `0.35`) |
| `--no-middle-truncation` / `SAPWOOD_PROXY_MIDDLE_TRUNCATION` | `sapwood-proxy` | disable middle-truncation of oversized individual messages (default enabled) |
| `--max-request-body-bytes` / `SAPWOOD_PROXY_MAX_REQUEST_BODY_BYTES` | `sapwood-proxy` | max incoming HTTP request body size in bytes (`0` disables; default `67108864` / 64 MiB) |
| `--max-connections` / `SAPWOOD_PROXY_MAX_CONNECTIONS` | `sapwood-proxy` | max concurrent proxy requests (default `256`; returns HTTP 503 when saturated) |
| `--upstream-api-key` / `SAPWOOD_PROXY_UPSTREAM_API_KEY` | `sapwood-proxy` | optional Bearer API key for upstream `/v1/models` and `/tokenize` (client `Authorization` header takes precedence) |

## Project layout

```
sapwood/
├── .forgejo/workflows/       # Local Forgejo CI: container builds & Forgejo Releases
├── .github/workflows/        # GitHub Actions CI (pytest + container smoke) & GHCR/GitHub Releases
├── deploy/k8s/               # Kubernetes manifests (sapwood-proxy + vllm-inkling2 + sapwood-kv)
├── docker/
│   └── vllm-entrypoint.sh    # Auto-injects --kv-transfer-config for any vLLM model
├── Dockerfile                # Multi-stage, non-root image for sapwood-kv-server & sapwood-proxy
├── Dockerfile.vllm           # Generic, model-free vLLM + SapwoodKVConnector sample Dockerfile
├── Dockerfile.vllm-inkling2  # Reference vLLM nightly image configured for Inkling 2 Mini
├── .dockerignore             # Excludes venv, tests, git, deploy, caches from image context
├── pyproject.toml            # Package metadata (src layout), console scripts
├── LICENSE                   # MIT
├── README.md
├── docs/
│   ├── CONTAINER-RUNBOOK.md  # Target container verification checklist
│   └── looped-architecture.md# Historical Inkling 2 Mini looped-core analysis
├── src/sapwood/
│   ├── __init__.py           # Public API
│   ├── storage.py            # Content-addressed BlockStore, SessionIndex, CRC32, LRU/TTL eviction, orphan GC
│   ├── protocol.py           # Framed TCP/TLS protocol (KVCacheClient, auth, single + batch verbs)
│   ├── server.py             # CacheService + CacheServer (TLS/auth/SIGTERM) + CLI entry
│   ├── proxy.py              # OpenAI hysteresis sliding-window + BM25 + middle-truncation proxy
│   ├── retrieval.py          # BlockSelectionPolicy, Jaccard & Okapi BM25/IDF window assembly
│   ├── cacheblend.py         # Selective-recompute planning (CacheBlend-style)
│   ├── valkey_backend.py     # Remote Valkey storage (SWB2 binary framing + EX TTL)
│   ├── valkey_client.py      # Minimal thread-safe stdlib RESP2 client (with SCAN)
│   ├── connector.py          # KVResumeManager (batch resume/store/lifecycle)
│   ├── config.py             # ServerConfig / ClientConfig (with validation)
│   └── vllm_adapter.py       # vLLM V1 KVConnectorBase_V1 + SupportsHMA + TP-sharded adapter
└── tests/
    ├── test_storage.py       # Store + session index
    ├── test_protocol.py      # Framing + real-socket end-to-end
    ├── test_retrieval.py     # Block selection policy
    ├── test_assembly.py      # Window assembly + lexical scoring
    ├── test_cacheblend.py    # Selective-recompute planning
    ├── test_valkey.py        # Valkey backend + RESP2 framing
    ├── test_adapter.py       # vLLM connector unit/harness tests
    ├── test_hma_tp.py        # Heterogeneous HMA multi-group + TP sharding + prefix hash tests
    ├── test_proxy.py         # Sliding window, BM25 retrieval, middle-truncation, SSE & CLI tests
    ├── test_regressions.py   # Concurrency, validation, protocol & adapter regressions
    ├── test_features.py      # Batch verbs, CRC32, orphan GC, LRU/TTL eviction, BM25
    ├── test_audit_fixes.py   # LRU index, batch store_blocks, HMA short-circuit & proxy hardening
    └── test_security.py      # TLS, mTLS, token auth, CLI healthcheck & SIGTERM
```

## On going beyond the max context window

For multi-turn conversations that grow longer than vLLM's `max_model_len`,
run **`sapwood-proxy`** in front of vLLM: it drops older turns in coarse
hysteresis chunks (keeping the KV prefix cache hot across turns), middle-truncates
oversized tool outputs and emergency single-unit overflows, and uses BM25
focused-snippet retrieval to inject relevant omitted turns into the latest user
message.

At the block-selection layer, `BlockSelectionPolicy.scorer` remains the hook
for plugging a semantic (embedding-based) scorer into `assemble_window`, and
`cacheblend.py` provides the planning hook for selective recompute when reusing
non-contiguous blocks.

## Roadmap / open questions

1. ~~Wire `vllm_adapter.py` with `SupportsHMA`, TP sharding, and `sapwood-proxy`~~ —
   done and running live on 4× A16 (`Inkling-2-Mini`, `max_model_len=292,736`).
2. Benchmark cross-restart KV reload latency and numerical equivalence across
   additional model families (Llama, Qwen, DeepSeek) and evaluate async loading
   (`load_async=True`).
3. Verify the Valkey backend end-to-end against a live `valkey-server`.
4. Plug an optional semantic relevance scorer into `BlockSelectionPolicy.scorer`
   (built-in scorers are lexical `jaccard` and `bm25`).
5. Multi-process / multi-owner safety for the disk store (today: single server
   owns the disk directory; use `--backend valkey` for shared multi-node access).
6. Branching/forking sessions (TTL/LRU eviction, orphan GC, and TLS/auth are
   already implemented).

## License

MIT (see `LICENSE`).
