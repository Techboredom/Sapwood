"""Tests for cache protocol TLS, mTLS, token authentication, and healthcheck."""

from __future__ import annotations

import os
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from sapwood import (
    AuthenticationError,
    BlockStore,
    CacheServer,
    CacheService,
    ClientConfig,
    KVCacheClient,
    KVResumeManager,
    ServerConfig,
    SessionIndex,
    block_id_for,
    build_client_ssl_context,
    build_default_manager,
    build_server_ssl_context,
    resolve_auth_token,
)
from sapwood.server import _run_healthcheck
from sapwood.vllm_adapter import _make_client, _read_server_config


def _start_server(tmp_path: Path, **server_kwargs):
    store = BlockStore(tmp_path)
    sessions = SessionIndex(tmp_path)
    service = CacheService(store, sessions)
    server = CacheServer(service, host="127.0.0.1", port=0, **server_kwargs)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, t


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def tls_certs(tmp_path_factory) -> dict[str, Path]:
    """Generate RFC 5280 compliant CA + server cert (SAN=127.0.0.1,localhost) + client cert."""
    openssl = shutil.which("openssl")
    if not openssl:
        pytest.skip("openssl CLI not available")

    d = tmp_path_factory.mktemp("certs")

    def run(*args: str) -> None:
        subprocess.run([openssl, *args], check=True, capture_output=True)

    # CA key + self-signed cert with v3 CA extensions (required by VERIFY_X509_STRICT)
    ca_key = d / "ca.key"
    ca_cert = d / "ca.pem"
    ca_cnf = d / "ca.cnf"
    ca_cnf.write_text(
        "[req]\n"
        "distinguished_name = dn\n"
        "x509_extensions = v3_ca\n"
        "prompt = no\n"
        "[dn]\n"
        "CN = SapwoodTestCA\n"
        "[v3_ca]\n"
        "basicConstraints = critical, CA:TRUE\n"
        "keyUsage = critical, keyCertSign, cRLSign\n"
        "subjectKeyIdentifier = hash\n"
        "authorityKeyIdentifier = keyid:always,issuer\n",
        encoding="utf-8",
    )
    run(
        "req", "-x509", "-newkey", "rsa:2048", "-nodes",
        "-keyout", str(ca_key), "-out", str(ca_cert),
        "-days", "1", "-config", str(ca_cnf),
    )

    # Server key + CSR + cert with SANs & AKI/SKI
    srv_key = d / "server.key"
    srv_csr = d / "server.csr"
    srv_cert = d / "server.pem"
    srv_ext = d / "server.ext"
    srv_ext.write_text(
        "basicConstraints = critical, CA:FALSE\n"
        "keyUsage = critical, digitalSignature, keyEncipherment\n"
        "extendedKeyUsage = serverAuth\n"
        "subjectKeyIdentifier = hash\n"
        "authorityKeyIdentifier = keyid,issuer\n"
        "subjectAltName = IP:127.0.0.1,DNS:localhost\n",
        encoding="utf-8",
    )
    run(
        "req", "-newkey", "rsa:2048", "-nodes",
        "-keyout", str(srv_key), "-out", str(srv_csr),
        "-subj", "/CN=localhost",
    )
    run(
        "x509", "-req", "-in", str(srv_csr),
        "-CA", str(ca_cert), "-CAkey", str(ca_key), "-CAcreateserial",
        "-out", str(srv_cert), "-days", "1", "-extfile", str(srv_ext),
    )

    # Client key + CSR + cert for mTLS
    cli_key = d / "client.key"
    cli_csr = d / "client.csr"
    cli_cert = d / "client.pem"
    cli_ext = d / "client.ext"
    cli_ext.write_text(
        "basicConstraints = critical, CA:FALSE\n"
        "keyUsage = critical, digitalSignature\n"
        "extendedKeyUsage = clientAuth\n"
        "subjectKeyIdentifier = hash\n"
        "authorityKeyIdentifier = keyid,issuer\n",
        encoding="utf-8",
    )
    run(
        "req", "-newkey", "rsa:2048", "-nodes",
        "-keyout", str(cli_key), "-out", str(cli_csr),
        "-subj", "/CN=sapwood-client",
    )
    run(
        "x509", "-req", "-in", str(cli_csr),
        "-CA", str(ca_cert), "-CAkey", str(ca_key), "-CAcreateserial",
        "-out", str(cli_cert), "-days", "1", "-extfile", str(cli_ext),
    )

    return {
        "ca_cert": ca_cert,
        "srv_cert": srv_cert,
        "srv_key": srv_key,
        "cli_cert": cli_cert,
        "cli_key": cli_key,
    }


# ---------------------------------------------------------------------------
# Token authentication tests
# ---------------------------------------------------------------------------


def test_auth_token_required_and_valid(tmp_path):
    server, t = _start_server(tmp_path, auth_token="s3cr3t-token")
    try:
        # Unauthenticated client rejected
        with KVCacheClient("127.0.0.1", server.port, timeout=5.0) as bad_no_tok:
            with pytest.raises(AuthenticationError, match="authentication required"):
                bad_no_tok.ping()

        # Wrong token rejected on connect
        with pytest.raises(AuthenticationError, match="invalid auth token"):
            with KVCacheClient(
                "127.0.0.1", server.port, timeout=5.0, auth_token="wrong-token"
            ):
                pass

        # Valid token succeeds across full store + batch load flow
        with KVCacheClient(
            "127.0.0.1", server.port, timeout=5.0, auth_token="s3cr3t-token"
        ) as cli:
            assert cli.ping() is True
            sess = cli.create_session("m1", session_id="s-auth")
            bid = block_id_for("m1", 0, "h0", "kv")
            cli.store_block(
                block_id=bid, model_id="m1", start_pos=0, kind="kv",
                token_hash="h0", token_count=4, session_id=sess["session_id"],
                payload=b"secret-kv-bytes",
            )
            loaded = cli.load_blocks([bid], "m1")
            assert loaded[bid][1] == b"secret-kv-bytes"
    finally:
        server.stop()
        t.join(timeout=2.0)


def test_auth_token_reconnect_reauthenticates(tmp_path):
    server, t = _start_server(tmp_path, auth_token="tok-reconnect")
    try:
        cli = KVCacheClient("127.0.0.1", server.port, timeout=5.0, auth_token="tok-reconnect")
        assert cli.ping() is True
        # Force drop and ensure transparent reconnect re-authenticates
        cli.close()
        assert cli.ping() is True
        cli.close()
    finally:
        server.stop()
        t.join(timeout=2.0)


def test_auth_handshake_on_unauthenticated_server_is_noop(tmp_path):
    server, t = _start_server(tmp_path)
    try:
        with KVCacheClient("127.0.0.1", server.port, timeout=5.0, auth_token="extra-tok") as cli:
            assert cli.ping() is True
    finally:
        server.stop()
        t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# TLS & mTLS tests
# ---------------------------------------------------------------------------


def test_tls_end_to_end_and_plaintext_rejected(tmp_path, tls_certs):
    srv_ctx = build_server_ssl_context(
        str(tls_certs["srv_cert"]),
        str(tls_certs["srv_key"]),
    )
    server, t = _start_server(tmp_path, ssl_context=srv_ctx, auth_token="tls-secret")
    try:
        # Verified TLS + valid auth token
        with KVCacheClient(
            "127.0.0.1",
            server.port,
            timeout=5.0,
            auth_token="tls-secret",
            tls=True,
            tls_cafile=str(tls_certs["ca_cert"]),
        ) as cli:
            assert cli.ping() is True
            sess = cli.create_session("m-tls", session_id="s-tls")
            bid = block_id_for("m-tls", 0, "htls", "kv")
            payload = b"x" * 131072  # 128 KiB across multiple TLS records
            cli.store_block(
                block_id=bid, model_id="m-tls", start_pos=0, kind="kv",
                token_hash="htls", token_count=16, session_id=sess["session_id"],
                payload=payload,
            )
            mgr = KVResumeManager(cli)
            hot = mgr.resume_session("s-tls")
            assert len(hot) == 1
            assert hot[0][1] == payload

        # Plaintext client cannot talk to TLS server
        with KVCacheClient("127.0.0.1", server.port, timeout=2.0) as plain:
            with pytest.raises((ConnectionError, OSError)):
                plain.ping()

        # TLS client without trusting our self-signed CA fails verification
        with pytest.raises(ssl.SSLError):
            with KVCacheClient("127.0.0.1", server.port, timeout=5.0, tls=True):
                pass

        # TLS client with insecure_skip_verify works for local testing
        with KVCacheClient(
            "127.0.0.1",
            server.port,
            timeout=5.0,
            auth_token="tls-secret",
            tls=True,
            tls_insecure_skip_verify=True,
        ) as insecure_cli:
            assert insecure_cli.ping() is True
    finally:
        server.stop()
        t.join(timeout=2.0)


def test_mtls_requires_valid_client_cert(tmp_path, tls_certs):
    srv_ctx = build_server_ssl_context(
        str(tls_certs["srv_cert"]),
        str(tls_certs["srv_key"]),
        cafile=str(tls_certs["ca_cert"]),
        require_client_cert=True,
    )
    server, t = _start_server(tmp_path, ssl_context=srv_ctx)
    try:
        # Without client cert -> TLS handshake / request fails
        with pytest.raises((ssl.SSLError, ConnectionError, OSError)):
            with KVCacheClient(
                "127.0.0.1",
                server.port,
                timeout=5.0,
                tls=True,
                tls_cafile=str(tls_certs["ca_cert"]),
            ) as no_cert:
                no_cert.ping()

        # With valid client cert + key -> succeeds
        with KVCacheClient(
            "127.0.0.1",
            server.port,
            timeout=5.0,
            tls=True,
            tls_cafile=str(tls_certs["ca_cert"]),
            tls_certfile=str(tls_certs["cli_cert"]),
            tls_keyfile=str(tls_certs["cli_key"]),
        ) as mtls_cli:
            assert mtls_cli.ping() is True
    finally:
        server.stop()
        t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Config, factories, healthcheck, CLI/SIGTERM, and vllm_adapter wiring
# ---------------------------------------------------------------------------


def test_security_config_validation_and_token_file(tmp_path):
    tok_file = tmp_path / "token"
    tok_file.write_text("  file-secret-123 \n", encoding="utf-8")
    assert resolve_auth_token(None, str(tok_file)) == "file-secret-123"
    assert resolve_auth_token("direct", str(tok_file)) == "direct"
    assert resolve_auth_token(None, None) is None

    empty_file = tmp_path / "empty_token"
    empty_file.write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        resolve_auth_token(None, str(empty_file))

    with pytest.raises(ValueError):
        ServerConfig(auth_token="")
    with pytest.raises(ValueError):
        ServerConfig(tls_keyfile="/tmp/k.pem")
    with pytest.raises(ValueError):
        ServerConfig(tls_certfile="/tmp/c.pem", tls_require_client_cert=True)
    with pytest.raises(ValueError):
        ClientConfig(auth_token="")
    with pytest.raises(ValueError):
        ClientConfig(tls_keyfile="/tmp/k.pem")


def test_healthcheck_with_tls_and_auth(tmp_path, tls_certs):
    srv_ctx = build_server_ssl_context(
        str(tls_certs["srv_cert"]),
        str(tls_certs["srv_key"]),
    )
    server, t = _start_server(tmp_path, ssl_context=srv_ctx, auth_token="hc-tok")
    try:
        cfg = ServerConfig(
            host="0.0.0.0",
            port=server.port,
            tls_certfile=str(tls_certs["srv_cert"]),
            tls_keyfile=str(tls_certs["srv_key"]),
            auth_token="hc-tok",
        )
        assert _run_healthcheck(cfg, "hc-tok") == 0
        assert _run_healthcheck(cfg, "wrong-tok") == 1
    finally:
        server.stop()
        t.join(timeout=2.0)


def test_cli_env_tls_auth_healthcheck_and_sigterm(tmp_path, tls_certs):
    """Exercise the container entrypoint behavior: env config, --healthcheck, SIGTERM."""
    port = _free_port()
    env = os.environ.copy()
    env.update(
        {
            "SAPWOOD_HOST": "127.0.0.1",
            "SAPWOOD_PORT": str(port),
            "SAPWOOD_CACHE_DIR": str(tmp_path / "cache"),
            "SAPWOOD_AUTH_TOKEN": "container-secret",
            "SAPWOOD_TLS_CERTFILE": str(tls_certs["srv_cert"]),
            "SAPWOOD_TLS_KEYFILE": str(tls_certs["srv_key"]),
            "SAPWOOD_LOG_LEVEL": "WARNING",
        }
    )
    proc = subprocess.Popen(
        [sys.executable, "-m", "sapwood.server"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        # Poll --healthcheck until ready (max 5s)
        deadline = time.monotonic() + 5.0
        healthy = False
        while time.monotonic() < deadline:
            res = subprocess.run(
                [sys.executable, "-m", "sapwood.server", "--healthcheck"],
                env=env,
                capture_output=True,
                timeout=5.0,
            )
            if res.returncode == 0:
                healthy = True
                break
            time.sleep(0.05)
        assert healthy, "server did not become healthy via --healthcheck"

        # Graceful shutdown via SIGTERM (as sent by docker/podman stop)
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=5.0)
        assert rc == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)


def test_build_default_manager_and_vllm_adapter_security_config(tmp_path, tls_certs):
    srv_ctx = build_server_ssl_context(
        str(tls_certs["srv_cert"]),
        str(tls_certs["srv_key"]),
    )
    server, t = _start_server(tmp_path, ssl_context=srv_ctx, auth_token="mgr-tok")
    try:
        mgr = build_default_manager(
            "127.0.0.1",
            server.port,
            "m1",
            auth_token="mgr-tok",
            tls=True,
            tls_cafile=str(tls_certs["ca_cert"]),
        )
        assert mgr.client.ping() is True
        mgr.client.close()

        # Verify vllm_adapter reads TLS + auth_token_file from extra_config
        tok_file = tmp_path / "vllm_tok"
        tok_file.write_text("mgr-tok\n", encoding="utf-8")
        vllm_cfg = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_connector_extra_config={
                    "server_host": "127.0.0.1",
                    "server_port": server.port,
                    "model_id": "m1",
                    "auth_token_file": str(tok_file),
                    "tls": True,
                    "tls_cafile": str(tls_certs["ca_cert"]),
                }
            ),
            parallel_config=SimpleNamespace(tensor_parallel_size=1, rank=0),
        )
        scfg = _read_server_config(vllm_cfg)
        assert scfg["auth_token"] == "mgr-tok"
        assert scfg["tls"] is True
        with _make_client(scfg) as cli:
            assert cli.ping() is True
    finally:
        server.stop()
        t.join(timeout=2.0)


def test_build_client_ssl_context_validation():
    with pytest.raises(ValueError, match="certfile"):
        build_client_ssl_context(keyfile="/tmp/only-key.pem")
    ctx = build_client_ssl_context(insecure_skip_verify=True)
    assert ctx.check_hostname is False
    assert ctx.verify_mode == ssl.CERT_NONE
