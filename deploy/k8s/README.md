# Kubernetes Deployment (Sapwood Proxy + vLLM Inkling 2 Mini + Sapwood KV Server)

Deploys `sapwood-kv` and `sapwood-proxy` in the `sapwood` namespace and `vllm-inkling2` in the `vllm` namespace using the `rbd-nvme-retain` StorageClass:

```text
Client -> sapwood-proxy (sapwood, MetalLB:8000) -> vllm-inkling2 (vllm, ClusterIP:8000 + MetalLB:8000) -> sapwood-kv (sapwood, ClusterIP:7676)
                                                -> qwen4-35b-a3b (vllm, ClusterIP:8000 + MetalLB:8000)
```

1. **`sapwood-proxy`** (`ctr.int.techboredom.com:8443/sapwood/sapwood-server:latest`, `command: ["sapwood-proxy"]`, namespace `sapwood`)
   - Multi-upstream OpenAI-compatible hysteresis sliding-window + BM25 retrieval + middle-truncation proxy routing `inkling-2-mini` and `qwen4-35b-a3b` to their respective `vllm` namespace services.
   - Auto-discovers `max_model_len` per model from upstream `/v1/models`, passes short conversations through unchanged, deterministically middle-truncates oversized individual `role="tool"` outputs (and emergency single-unit overflows), compacts long conversations in prefix-cache-friendly chunks (`target_fill_ratio=0.75`), and retrieves relevant dropped turns via BM25 into the final user message.
   - Exposed externally via a MetalLB `LoadBalancer` Service (`sapwood-proxy:8000`).
2. **`vllm-inkling2`** (`ctr.int.techboredom.com:8443/vllm/sapwood-vllm-inkling2:latest`, namespace `vllm`)
   - Requests 4× NVIDIA GPUs (`nvidia.com/gpu: "4"`, e.g. NVIDIA A16), mounts 16 GiB `/dev/shm` for TP=4 NCCL, persists HuggingFace weights on `vllm-hf-cache-pvc` (100 GiB, `rbd-nvme-retain`), and connects to `sapwood-kv.sapwood.svc.cluster.local:7676` using the shared auth token file.
   - Exposed internally via ClusterIP `vllm-inkling2.vllm.svc.cluster.local:8000` (for `sapwood-proxy`) and externally via MetalLB `LoadBalancer` Service `vllm-inkling2-lan:8000`.
3. **`sapwood-kv`** (`ctr.int.techboredom.com:8443/sapwood/sapwood-server:latest`, namespace `sapwood`)
   - Disk-backed KV cache server with a 100 GiB PVC (`sapwood-cache-pvc`, `rbd-nvme-retain`), 80 GiB LRU quota, 24h block TTL, shared-token auth, non-root UID/GID `10001`, and `sapwood-kv-server --healthcheck` probes.
   - Exposed internally via ClusterIP `sapwood-kv:7676`.

## 1. Create the namespace and Secrets

Secrets are intentionally kept out of git. Create them before applying the workloads:

```bash
kubectl apply -f deploy/k8s/namespace.yaml

# 1) Shared bearer token between vLLM (namespace vllm) and sapwood-kv (namespace sapwood)
TOKEN="$(openssl rand -hex 32)"
kubectl -n sapwood create secret generic sapwood-auth --from-literal=token="${TOKEN}"
kubectl -n vllm create secret generic sapwood-auth --from-literal=token="${TOKEN}"

# 2) Image pull secret for the `sapwood` registry project
kubectl -n sapwood create secret docker-registry regcred-sapwood \
  --docker-server=ctr.int.techboredom.com:8443 \
  --docker-username='<sapwood-robot-username>' \
  --docker-password='<sapwood-robot-password>'

# 3) Image pull secret for the `vllm` registry project (in `vllm` namespace)
kubectl -n vllm create secret docker-registry regcred-vllm \
  --docker-server=ctr.int.techboredom.com:8443 \
  --docker-username='<vllm-robot-username>' \
  --docker-password='<vllm-robot-password>'

# 4) Optional: HuggingFace token (for faster pulls / gated models)
kubectl -n vllm create secret generic hf-credentials \
  --from-literal=token='<hf_token>'
```

## 2. Deploy

Uncomment `runtimeClassName: nvidia` in `vllm-inkling2.yaml` or MetalLB pool/IP annotations in `sapwood-proxy.yaml` if needed, then apply:

```bash
kubectl apply -k deploy/k8s
```

## 3. Verify

```bash
# Watch pods and get the MetalLB external IP
kubectl -n sapwood get pods,svc -w

# Check logs
kubectl -n sapwood logs -f deploy/sapwood-proxy
kubectl -n sapwood logs -f deploy/vllm-inkling2
kubectl -n sapwood logs -f deploy/sapwood-kv

# Quick API test against the MetalLB IP (check X-Sapwood-* headers with -i)
LB_IP=$(kubectl -n sapwood get svc sapwood-proxy -o jsonpath='{.status.loadBalancer.ingress[0].ip}')
curl -s "http://${LB_IP}:8000/v1/models"
curl -s "http://${LB_IP}:8000/healthz"
curl -i -s "http://${LB_IP}:8000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Hello"}]}'
```

Every `/v1/chat/completions` response through `sapwood-proxy` includes diagnostic headers:
- `X-Sapwood-Window-Applied`: `true` or `false`
- `X-Sapwood-Messages-Dropped`: number of older atomic conversation units omitted from the active window
- `X-Sapwood-Retrieved-Turns`: number of omitted turns injected into the latest user message via BM25
- `X-Sapwood-Messages-Truncated`: number of oversized messages middle-truncated (preserving head + tail)
- `X-Sapwood-Input-Tokens` / `X-Sapwood-Context-Limit`: measured/estimated prompt tokens vs discovered `max_model_len`

## Notes

- **Debug shell**: set `DEBUG_SHELL: "1"` in `vllm-inkling2.yaml` (and temporarily disable probes or `kubectl exec` during startup grace) if you want an interactive shell inside the GPU pod.
- **Updating `VLLM_ARGS`**: `vllm-inkling2.yaml` uses `--max-model-len=auto` and omits `--gpu-memory-utilization` for vLLM's extensible auto KV cache sizing.
- **Live verification**: HMA KV cache expansion (11,136 blocks / 5.44 GiB on 4× A16, `max_model_len: 292736`) and `sapwood-proxy` windowing have been verified live; watch `vllm-inkling2` and `sapwood-kv` logs to verify TP=4 disk KV store/load behavior as well.
