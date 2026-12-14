"""CLI administration tool (``sapwood-ctl``) for ``sapwood-kv-server``.

Supports inspecting server health/stats, listing/deleting sessions, running
orphan garbage collection, and triggering LRU/TTL eviction — 100% stdlib.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .config import resolve_auth_token
from .protocol import KVCacheClient


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.environ.get(name, "").strip().lower()
    if not val:
        return default
    return val in ("1", "true", "yes", "on")


def _build_client(args: argparse.Namespace) -> KVCacheClient:
    token = resolve_auth_token(args.auth_token, args.auth_token_file)
    return KVCacheClient(
        host=args.host,
        port=args.port,
        timeout=args.timeout,
        auth_token=token,
        tls=args.tls,
        tls_cafile=args.tls_cafile,
        tls_certfile=args.tls_certfile,
        tls_keyfile=args.tls_keyfile,
        tls_insecure_skip_verify=args.tls_insecure_skip_verify,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="sapwood-ctl",
        description="Inspect and administer a running sapwood-kv-server",
    )
    p.add_argument("--host", default=os.environ.get("SAPWOOD_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("SAPWOOD_PORT", "7676")))
    p.add_argument("--timeout", type=float, default=15.0)
    p.add_argument("--auth-token", default=os.environ.get("SAPWOOD_AUTH_TOKEN") or None)
    p.add_argument("--auth-token-file", default=os.environ.get("SAPWOOD_AUTH_TOKEN_FILE") or None)
    p.add_argument("--tls", action="store_true", default=_env_bool("SAPWOOD_TLS", False))
    p.add_argument("--tls-cafile", default=os.environ.get("SAPWOOD_TLS_CAFILE") or None)
    p.add_argument("--tls-certfile", default=os.environ.get("SAPWOOD_TLS_CERTFILE") or None)
    p.add_argument("--tls-keyfile", default=os.environ.get("SAPWOOD_TLS_KEYFILE") or None)
    p.add_argument(
        "--tls-insecure-skip-verify",
        action="store_true",
        default=_env_bool("SAPWOOD_TLS_INSECURE_SKIP_VERIFY", False),
    )

    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("ping", help="Check connectivity to sapwood-kv-server")
    sub.add_parser("stats", help="Print JSON server stats (blocks, bytes, hit/miss, sessions)")
    sub.add_parser("gc", help="Run orphan block garbage collection")

    p_evict = sub.add_parser("evict", help="Trigger LRU/TTL block eviction")
    p_evict.add_argument("--max-bytes", type=int, default=None)
    p_evict.add_argument("--max-age-seconds", type=float, default=None)

    p_sess = sub.add_parser("sessions", help="Manage sessions")
    sess_sub = p_sess.add_subparsers(dest="sess_cmd", required=True)
    p_sl = sess_sub.add_parser("list", help="List sessions")
    p_sl.add_argument("--model-id", default=None)
    p_sl.add_argument("--state", default=None)
    p_sg = sess_sub.add_parser("get", help="Get one session by ID")
    p_sg.add_argument("session_id")
    p_sd = sess_sub.add_parser("delete", help="Delete a session by ID")
    p_sd.add_argument("session_id")

    args = p.parse_args(argv)
    try:
        with _build_client(args) as client:
            if args.cmd == "ping":
                ok = client.ping()
                print(json.dumps({"ok": ok}))
                return 0 if ok else 1
            if args.cmd == "stats":
                print(json.dumps(client.stats(), indent=2))
                return 0
            if args.cmd == "gc":
                print(json.dumps(client.gc_orphans(), indent=2))
                return 0
            if args.cmd == "evict":
                res = client.evict(
                    max_bytes=args.max_bytes,
                    max_age_seconds=args.max_age_seconds,
                )
                print(json.dumps(res, indent=2))
                return 0
            if args.cmd == "sessions":
                if args.sess_cmd == "list":
                    print(json.dumps(client.list_sessions(model_id=args.model_id, state=args.state), indent=2))
                    return 0
                if args.sess_cmd == "get":
                    sess = client.get_session(args.session_id)
                    if not sess:
                        print(json.dumps({"error": "not_found", "session_id": args.session_id}), file=sys.stderr)
                        return 1
                    print(json.dumps(sess, indent=2))
                    return 0
                if args.sess_cmd == "delete":
                    ok = client.delete_session(args.session_id)
                    print(json.dumps({"deleted": ok, "session_id": args.session_id}))
                    return 0 if ok else 1
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
