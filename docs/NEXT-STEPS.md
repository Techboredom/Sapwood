# Sapwood Next Steps & Roadmap

Current baseline: **`v1.0.0`** — `sapwood-kv-server` (disk/Valkey, TLS/mTLS, token auth, CRC32, LRU/TTL, orphan GC), `SapwoodKVConnector` (vLLM V1 + `SupportsHMA` + TP sharding + sessionless prefix hashing), `sapwood-proxy` (hysteresis sliding window + BM25 focused snippets + deterministic middle-truncation), Kubernetes manifests (`deploy/k8s/`), generic `Dockerfile.vllm`, and Forgejo + GitHub CI/Release workflows (172 passing unit/integration tests).

---

## Phase 1 — Immediate Live Verification (Current 4× NVIDIA A16 Cluster)

These validate the remaining unbenchmarked runtime paths on your live cluster.

### 1.1 Roll out `v1.0.0` updates
Once Forgejo finishes building `v1.0.0` / `latest`:

```bash
kubectl apply -k deploy/k8s
kubectl -n sapwood rollout restart deploy/sapwood-proxy deploy/sapwood-kv deploy/vllm-inkling2
kubectl -n sapwood get pods,svc -w
```

### 1.2 Cross-restart KV reload equivalence & speedup test
Confirm that KV blocks stored in `sapwood-kv` survive a full `vllm-inkling2` restart, reload cleanly across all 4 TP ranks + HMA groups, reduce time-to-first-token (TTFT), and produce identical output to a cold prefill:

1. **Cold run**: send a deterministic ~4K–16K token prompt (`"temperature": 0, "seed": 42, "max_tokens": 64`) to `sapwood-proxy` and record wall-clock latency + exact output text.
2. **Verify blocks stored on disk**:
   ```bash
   kubectl -n sapwood logs --tail=50 deploy/sapwood-kv
   kubectl -n sapwood exec deploy/sapwood-kv -- du -sh /data/cache
   ```
3. **Wipe GPU VRAM**:
   ```bash
   kubectl -n sapwood rollout restart deploy/vllm-inkling2
   kubectl -n sapwood rollout status deploy/vllm-inkling2
   ```
4. **Warm-from-disk run**: send the exact same prompt again.
   - **Success criteria:**
     - `sapwood-kv` logs show `exists_blocks` + `load_blocks` hits across all 4 TP shards (`:tp0of4`..`:tp3of4`).
     - No errors or tracebacks in `vllm-inkling2` logs (`kubectl -n sapwood logs deploy/vllm-inkling2 | grep -iE "sapwood|error|traceback"`).
     - TTFT is faster than the cold run, and generated output matches the cold run (no garbled tokens or dtype/layout drift).

### 1.3 Live `sapwood-proxy` checks
- Confirm `X-Sapwood-Messages-Truncated` and `truncated=<N>` in `sapwood-proxy` logs when an agent tool call returns a huge output (>35% of input budget).
- Confirm `retrieved=1..4` appears when a `user` turn references identifiers from omitted earlier turns.
- Monitor `/data/cache` growth over a few days of real Zed usage to confirm the 80 GiB LRU quota (`SAPWOOD_MAX_CACHE_BYTES`) and 24h TTL (`SAPWOOD_BLOCK_TTL_SECONDS`) match your workload.

---

## Phase 2 — Public Distribution (GitHub, GHCR, & PyPI)

### 2.1 Sync to GitHub & verify GHCR release
1. Push/mirror `main` and tag `v1.0.0` to GitHub.
2. Confirm [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) passes across Python `3.10`, `3.12`, `3.13` + container smoke test.
3. Confirm [`.github/workflows/release.yml`](../.github/workflows/release.yml) publishes:
   - Multi-arch (`linux/amd64`, `linux/arm64`) `ghcr.io/<owner>/sapwood-server:1.0.0`, `:1.0`, `:latest`
   - GitHub Release `v1.0.0` with `.whl`, `.tar.gz`, and `SHA256SUMS.txt`
4. Set the GHCR package visibility to **Public** (GitHub defaults new GHCR packages to Private on first push).

### 2.2 Publish `sapwood-kv` to PyPI (OIDC Trusted Publishing)
`sapwood-kv` is available on PyPI (404 as of `v1.0.0`). Zero API tokens needed:
1. On [pypi.org](https://pypi.org) → **Account → Publishing → Add a new pending publisher**:
   - Project name: `sapwood-kv`
   - Owner / Repo: `<your-github-owner>/<your-github-repo>`
   - Workflow: `release.yml`
   - Environment: `pypi`
2. In GitHub repo **Settings → Environments**, create the `pypi` environment (optionally restrict to `v*` tags).
3. Update repo metadata and workflow:
   - Add `[project.urls]` (`Homepage`, `Repository`, `Issues`) and `classifiers` to `pyproject.toml`.
   - Add a `publish-pypi` job using `pypa/gh-action-pypi-publish@release/v1` (with `permissions: id-token: write`, `environment: pypi`) + `twine check dist/*` to `.github/workflows/release.yml`.
4. Bump to `1.0.1` (PyPI versions are immutable) and push tag `v1.0.1`.

---

## Phase 3 — Connector Performance & Multi-Model Validation (`v1.1`)

### 3.1 Asynchronous KV loading (`load_async=True`)
Today [`SapwoodKVConnector`](../src/sapwood/vllm_adapter.py) loads KV blocks synchronously, which can briefly pause active decoding requests during high concurrency.
- Implement non-blocking background fetch + pinned host memory + dedicated CUDA transfer stream in worker-side `start_load_kv` / `get_finished`.
- Add concurrency/throughput regression tests and benchmark multi-request TTFT & inter-token latency (ITL) under load.

### 3.2 Multi-model-family live validation
Test [`Dockerfile.vllm`](../Dockerfile.vllm) + `SapwoodKVConnector` across additional model architectures and record results in `README.md`:
- Standard GQA model (e.g., Llama 3.1 / Qwen 2.5)
- MLA model (e.g., DeepSeek)
- Document verified vLLM release tags, block sizes, and cold vs. warm TTFT numbers.

### 3.3 Live Valkey backend verification
- Deploy a live `valkey-server` instance alongside `sapwood-kv` (`SAPWOOD_BACKEND=valkey`, `SAPWOOD_VALKEY_URL=redis://valkey:6379/0`).
- Verify `store_block` / `load_blocks` / `EX` TTL expiry end-to-end with vLLM and compare latency vs. NVMe disk backend.

---

## Phase 4 — Proxy Observability & Retrieval Improvements (`v1.2`)

### 4.1 Prometheus `/metrics` endpoints
Expose Prometheus text-format metrics (still 100% stdlib) on both services for Grafana dashboards:
- **`sapwood-proxy`**: requests total, window compactions, dropped units, middle-truncated messages, BM25 hits/misses, `/tokenize` latency.
- **`sapwood-kv-server`**: `store`/`load`/`exists` request counts & hit ratios, bytes stored, LRU/TTL evictions, CRC32 corruption fallbacks.

### 4.2 Minor HTTP proxy polish
- Strip upstream `Date` and `Server` headers before forwarding in [`src/sapwood/proxy.py`](../src/sapwood/proxy.py) to avoid duplicate headers alongside `BaseHTTPRequestHandler`'s defaults.
- Support `reasoning` as well as `reasoning_content` in `extract_message_text` (matches vLLM's Inkling response schema if clients replay `reasoning`).

### 4.3 Optional hybrid semantic + BM25 retrieval
- Add an optional `--embedding-url` (OpenAI `/v1/embeddings` compatible) flag to `sapwood-proxy` to blend lexical BM25 with semantic similarity via reciprocal rank fusion (RRF), keeping BM25 as the zero-dependency default.

### 4.4 Shared proxy state for multi-replica HA
- Optionally back `ConversationWindowManager._cuts` with Valkey so multiple `sapwood-proxy` replicas share hysteresis cut points behind a load balancer.

---

## Phase 5 — Longer-Term Storage & KV Reuse (`v2.0`)

- **Session branching / forking**: allow copy-on-write forked sessions in `SessionIndex` (useful for coding-agent undo/retry branches sharing prefix blocks).
- **Engine-integrated CacheBlend**: wire `sapwood.cacheblend.compute_reuse_plan` directly into vLLM non-contiguous block recompute hooks as vLLM V1 exposes selective-prefill APIs.
- **Multi-node disk / tiered storage**: support local NVMe L1 + Valkey/shared-object L2 tiering for multi-host vLLM clusters.
