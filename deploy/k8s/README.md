# Kubernetes Deployment (Sapwood KV Server + vLLM Inkling 2 Mini)

Deploys two separate workloads in the `sapwood` namespace using the `rbd-nvme-retain` StorageClass:

1. **`sapwood-kv`** (`ctr.int.techboredom.com:8443/sapwood/sapwood-server:latest`)
   - Disk-backed KV cache server with a 100 GiB PVC (`sapwood-cache-pvc`, `rbd-nvme-retain`), 80 GiB LRU quota, 24h block TTL, shared-token auth, non-root UID/GID `10001`, and `sapwood-kv-server --healthcheck` probes.
   - Exposed internally via ClusterIP `sapwood-kv:7676`.
2. **`vllm-inkling2`** (`ctr.int.techboredom.com:8443/vllm/sapwood-vllm-inkling2:latest`)
   - Requests 4× NVIDIA GPUs (`nvidia.com/gpu: "4"`, e.g. NVIDIA A16), mounts 16 GiB `/dev/shm` for TP=4 NCCL, persists HuggingFace weights on `vllm-hf-cache-pvc` (100 GiB, `rbd-nvme-retain`), and connects to `sapwood-kv:7676` using the shared auth token file.
   - Exposed externally via a MetalLB `LoadBalancer` Service (`vllm-inkling2:8000`).

## 1. Create the namespace and Secrets

Secrets are intentionally kept out of git. Create them before applying the workloads:

```bash
kubectl apply -f deploy/k8s/namespace.yaml

# 1) Shared bearer token between vLLM and sapwood-kv
kubectl -n sapwood create secret generic sapwood-auth \
  --from-literal=token="$(openssl rand -hex 32)"

# 2) Image pull secret for the `sapwood` registry project
kubectl -n sapwood create secret docker-registry regcred-sapwood \
  --docker-server=ctr.int.techboredom.com:8443 \
  --docker-username='<sapwood-robot-username>' \
  --docker-password='<sapwood-robot-password>'

# 3) Image pull secret for the `vllm` registry project
kubectl -n sapwood create secret docker-registry regcred-vllm \
  --docker-server=ctr.int.techboredom.com:8443 \
  --docker-username='<vllm-robot-username>' \
  --docker-password='<vllm-robot-password>'

# 4) Optional: HuggingFace token (for faster pulls / gated models)
kubectl -n sapwood create secret generic hf-credentials \
  --from-literal=token='<hf_token>'
```

## 2. Deploy

Uncomment `runtimeClassName: nvidia`, node selectors/tolerations, or MetalLB pool/IP annotations in `vllm-inkling2.yaml` if needed, then apply:

```bash
kubectl apply -k deploy/k8s
```

## 3. Verify

```bash
# Watch pods and get the MetalLB external IP
kubectl -n sapwood get pods,svc -w

# Check sapwood-kv and vLLM startup logs
kubectl -n sapwood logs -f deploy/sapwood-kv
kubectl -n sapwood logs -f deploy/vllm-inkling2

# Quick API test against the MetalLB IP
LB_IP=$(kubectl -n sapwood get svc vllm-inkling2 -o jsonpath='{.status.loadBalancer.ingress[0].ip}')
curl -s "http://${LB_IP}:8000/v1/models"
```

## Notes

- **Debug shell**: set `DEBUG_SHELL: "1"` in `vllm-inkling2.yaml` (and temporarily disable probes or `kubectl exec` during startup grace) if you want an interactive shell inside the GPU pod.
- **Updating `VLLM_ARGS`**: `vllm-inkling2.yaml` uses `--max-model-len=auto` and omits `--gpu-memory-utilization` for vLLM's extensible auto KV cache sizing. If you hit upstream prefix-caching issues with Inkling's short-conv cache, append `--no-enable-prefix-caching` to `VLLM_ARGS`.
- **Unverified live connector**: `SapwoodKVConnector` has not yet been tested end-to-end against a live vLLM engine on GPU; watch both pod logs on first inference.
