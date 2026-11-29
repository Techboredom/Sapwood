#!/usr/bin/env bash
set -euo pipefail

if [[ "${DEBUG_SHELL:-0}" == "1" || "${DEBUG_SHELL:-0}" == "true" ]]; then
  echo "DEBUG_SHELL enabled; sleeping indefinitely (use 'docker exec -it <container> bash')."
  exec sleep infinity
fi

# Build the final `vllm serve ...` argv cleanly in Python so:
# - Users can override the launch command directly (e.g. `<model> --tp 2`,
#   `serve <model> ...`, or `vllm serve <model> ...`) OR configure MODEL_ID +
#   VLLM_ARGS environment variables.
# - Quoted flags inside VLLM_ARGS (e.g. --speculative-config '{...}') split
#   safely and --kv-transfer-config is injected automatically unless provided.
# - SAPWOOD_AUTH_TOKEN / SAPWOOD_AUTH_TOKEN_FILE stay in the environment and
#   are read directly by sapwood.vllm_adapter (never leaked into argv).
exec python3 - "$@" <<'PY'
import json
import os
import shlex
import sys


def env_bool(name: str, default: bool = False) -> bool:
    val = os.environ.get(name, "")
    if not val:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


cli_args = list(sys.argv[1:])
model_id = os.environ.get("MODEL_ID", "").strip()

# Accept standard vLLM launch forms when passed via Docker CMD / K8s args:
#   1) vllm serve <model> [flags...]
#   2) serve <model> [flags...]
#   3) <model> [flags...]
if len(cli_args) >= 2 and cli_args[0] == "vllm" and cli_args[1] == "serve":
    cli_args = cli_args[2:]
    if cli_args and not cli_args[0].startswith("-"):
        model_id = cli_args.pop(0)
elif len(cli_args) >= 1 and cli_args[0] == "serve":
    cli_args = cli_args[1:]
    if cli_args and not cli_args[0].startswith("-"):
        model_id = cli_args.pop(0)
elif cli_args and not cli_args[0].startswith("-"):
    model_id = cli_args.pop(0)

if not model_id:
    sys.stderr.write(
        "ERROR: No model specified. Pass a model as the first argument "
        "(e.g. 'meta-llama/Llama-3.1-8B-Instruct --tensor-parallel-size 2') "
        "or set the MODEL_ID environment variable.\n"
    )
    raise SystemExit(2)

host = os.environ.get("VLLM_HOST", "0.0.0.0")
port = os.environ.get("VLLM_PORT", "8000")

user_args = shlex.split(os.environ.get("VLLM_ARGS", ""))
combined = user_args + cli_args


def has_flag(args: list[str], flag: str) -> bool:
    prefix = f"{flag}="
    return any(a == flag or a.startswith(prefix) for a in args)


cmd = ["vllm", "serve", model_id]
if not has_flag(combined, "--host"):
    cmd += ["--host", host]
if not has_flag(combined, "--port"):
    cmd += ["--port", port]

cmd += combined

if not has_flag(combined, "--kv-transfer-config"):
    extra = {
        "server_host": os.environ.get("SAPWOOD_SERVER_HOST", "sapwood-kv"),
        "server_port": int(os.environ.get("SAPWOOD_SERVER_PORT", "7676")),
        "timeout": float(os.environ.get("SAPWOOD_TIMEOUT", "60.0")),
        "model_id": os.environ.get("SAPWOOD_MODEL_ID") or model_id,
        "tls": env_bool("SAPWOOD_TLS", False),
        "tls_insecure_skip_verify": env_bool("SAPWOOD_TLS_INSECURE_SKIP_VERIFY", False),
    }
    for env_key, cfg_key in (
        ("SAPWOOD_TLS_CAFILE", "tls_cafile"),
        ("SAPWOOD_TLS_CERTFILE", "tls_certfile"),
        ("SAPWOOD_TLS_KEYFILE", "tls_keyfile"),
        ("SAPWOOD_TLS_SERVER_HOSTNAME", "tls_server_hostname"),
        ("SAPWOOD_KIND", "kind"),
    ):
        val = os.environ.get(env_key, "")
        if val:
            extra[cfg_key] = val

    kv_cfg = {
        "kv_connector": "SapwoodKVConnector",
        "kv_role": os.environ.get("SAPWOOD_KV_ROLE", "kv_both"),
        "kv_connector_module_path": "sapwood.vllm_adapter",
        "kv_connector_extra_config": extra,
    }
    cmd += ["--kv-transfer-config", json.dumps(kv_cfg, separators=(",", ":"))]

print(
    f"Starting vLLM with SapwoodKVConnector: model={model_id} "
    f"sapwood={os.environ.get('SAPWOOD_SERVER_HOST', 'sapwood-kv')}:"
    f"{os.environ.get('SAPWOOD_SERVER_PORT', '7676')} "
    f"(tls={env_bool('SAPWOOD_TLS', False)})",
    flush=True,
)
os.execvp("vllm", cmd)
PY
