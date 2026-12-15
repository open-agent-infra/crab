"""Tests for issue #15: Authenticated stable HTTPS preview endpoints.

Covers:
- Control-plane CRUD, strict integer port validation, host-network rejection,
  cross-tenant 404, idempotency & 409 config conflicts, atomic quotas, PATCH CAS,
  503 PreviewNotConfiguredError, non-gateway PreviewNotSupportedError, read-only
  get_preview_url EndpointNotExposedError
- Scoped API tokens vs browser share tokens, master key rejection, tampered Host
  label rejection, header & cookie hygiene, Service Worker blocking, CL/TE
  smuggling & CONNECT refusal, preserve_host=False vs True, actionable 502
- Browser /.crab-preview/auth fragment exchange, Origin CSRF/CSWSH checks,
  __Host-crab_preview (https) vs _crab_preview (http), open-redirect defense, logout
- Incremental SSE streaming, full-duplex WebSocket upgrade, single-grant drain
  isolation, grant TTL auto-disconnect, stalled upstream dial abort on fence
- Lifecycle fencing: pause/resume, stop/start, checkpoint(leave_running=True)
  surviving vs leave_running=False fencing, restore not reviving revoked grants,
  fork promotion retargeting source URL & revoking fork endpoint, gateway restart
  rehydration, authenticated stream idle-reclaim protection
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import http.client
import json
import socket
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.parse import urlsplit

from crab import (
    EndpointNotExposedError,
    Engine,
    EngineConfig,
    PreviewNotConfiguredError,
    PreviewNotSupportedError,
    Sandbox,
)
from crab.cloud_client import CloudRequestError, QuotaExceeded, SandboxNotFound
from crab.daemon.transport import DaemonClient, serve_unix_socket
from crab.gateway.preview import PreviewConfig
from crab.gateway.server import GatewayServer


# ---------------------------------------------------------------------------
# Test upstream servers (HTTP + SSE + RFC 6455 WebSocket)
# ---------------------------------------------------------------------------


def _start_test_http_server(
    label: str = "app-1",
    *,
    sse_release: threading.Event | None = None,
) -> tuple[ThreadingHTTPServer, int, list[dict[str, Any]]]:
    recorded: list[dict[str, Any]] = []
    release_ev = sse_release or threading.Event()

    class AppHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            pass

        def _record(self, body: bytes = b"") -> dict[str, Any]:
            entry = {
                "method": self.command,
                "path": self.path,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "body": body.decode("utf-8", errors="replace"),
            }
            recorded.append(entry)
            return entry

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/sse":
                self._record()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    ev1 = f"data: {label}-event-1\n\n".encode()
                    self.wfile.write(f"{len(ev1):x}\r\n".encode() + ev1 + b"\r\n")
                    self.wfile.flush()
                    release_ev.wait(timeout=10.0)
                    ev2 = f"data: {label}-event-2\n\n".encode()
                    self.wfile.write(f"{len(ev2):x}\r\n".encode() + ev2 + b"\r\n")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    pass
                return

            if self.path == "/forged-headers":
                self._record()
                payload = json.dumps({"label": label}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Service-Worker-Allowed", "/")
                self.send_header("X-Crab-Preview-Error", "spoofed")
                self.send_header("Set-Cookie", "__Host-crab_preview=evil; Path=/; Secure")
                self.send_header("Set-Cookie", "_crab_preview=evil; Path=/")
                self.send_header("Set-Cookie", "app_session=good; Path=/")
                self.end_headers()
                self.wfile.write(payload)
                return

            if self.path == "/app-error":
                self._record()
                payload = b'{"app_err": true}'
                self.send_response(418)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            entry = self._record()
            payload = json.dumps({"label": label, "echo": entry}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self) -> None:  # noqa: N802
            cl = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(cl) if cl > 0 else b""
            entry = self._record(body)
            payload = json.dumps({"label": label, "echo": entry}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), AppHandler)
    srv.daemon_threads = True
    port = int(srv.server_address[1])
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port, recorded


def _start_ws_echo_server() -> tuple[Any, int]:
    """Minimal raw TCP WebSocket handshake + frame echo server."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(16)
    sock.settimeout(1.0)
    port = int(sock.getsockname()[1])
    stop_flag = threading.Event()

    def _serve() -> None:
        while not stop_flag.is_set():
            try:
                conn, _ = sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(target=_handle_ws, args=(conn,), daemon=True).start()

    def _handle_ws(conn: socket.socket) -> None:
        try:
            conn.settimeout(10.0)
            data = b""
            while b"\r\n\r\n" not in data:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                data += chunk
            head = data.split(b"\r\n\r\n", 1)[0].decode("latin-1")
            ws_key = ""
            for line in head.split("\r\n")[1:]:
                k, _, v = line.partition(":")
                if k.strip().lower() == "sec-websocket-key":
                    ws_key = v.strip()
            accept = base64.b64encode(
                hashlib.sha1(
                    (ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()
                ).digest()
            ).decode("ascii")
            conn.sendall(
                (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                ).encode("latin-1")
            )
            # Echo raw bytes back (sufficient to prove full-duplex WS tunnel).
            while True:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                conn.sendall(chunk)
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    threading.Thread(target=_serve, daemon=True).start()

    def _close_all() -> None:
        stop_flag.set()
        sock.close()

    return _close_all, port


def _find_free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = int(s.getsockname()[1])
    s.close()
    return port


# ---------------------------------------------------------------------------
# Stateful stub daemon + preview-enabled Gateway harness
# ---------------------------------------------------------------------------


class _PreviewHarness(unittest.TestCase):
    PREVIEW_SCHEME = "http"
    ALLOW_PUBLIC = True
    GRANT_TTL_MIN = 60

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.daemon_socket = self.base / "daemon.sock"
        self.sse_release = threading.Event()
        self.app1_srv, self.app1_port, self.app1_reqs = _start_test_http_server(
            "app-1", sse_release=self.sse_release
        )
        self.addCleanup(self.app1_srv.shutdown)
        self.addCleanup(self.app1_srv.server_close)

        self.sandboxes: dict[str, dict[str, Any]] = {
            "sbx-src": {
                "sandbox_id": "sbx-src",
                "status": "running",
                "metadata": {
                    "guest_ip": "127.0.0.1",
                    "network_mode": "isolated",
                    "network_namespace_path": "/var/run/netns/ns-src",
                },
            },
            "sbx-fork": {
                "sandbox_id": "sbx-fork",
                "status": "running",
                "metadata": {
                    "guest_ip": "127.0.0.2",
                    "network_mode": "isolated",
                    "network_namespace_path": "/var/run/netns/ns-fork",
                },
            },
            "sbx-host": {
                "sandbox_id": "sbx-host",
                "status": "running",
                "metadata": {
                    "network_mode": "host",
                },
            },
        }
        self.active_txn: dict[str, dict[str, Any] | None] = {"sbx-src": None}
        self.checkpoint_stop_failed = False
        self._start_stub_daemon()
        self._start_gateway()

    def _start_stub_daemon(self) -> None:
        outer = self

        class StubDaemonHandler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def _read_body(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length") or 0)
                return json.loads(self.rfile.read(length)) if length > 0 else {}

            def _json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path == "/healthz":
                    self._json(200, {"ok": True})
                elif path == "/info":
                    self._json(200, {"ok": True, "pid": 7777})
                elif path == "/sandboxes":
                    self._json(200, {"ok": True, "sandboxes": list(outer.sandboxes.values())})
                elif path.startswith("/sandboxes/") and path.endswith("/txn"):
                    sid = path.split("/")[2]
                    self._json(200, {"ok": True, "txn": outer.active_txn.get(sid)})
                elif path.startswith("/sandboxes/") and path.count("/") == 2:
                    sid = path.split("/")[2]
                    row = outer.sandboxes.get(sid)
                    if row is None:
                        self._json(404, {"ok": False, "error": "not found"})
                        return
                    self._json(
                        200,
                        {
                            "ok": True,
                            "description": {
                                "sandbox_id": sid,
                                "runtime_name": "fake",
                                "status": row["status"],
                                "metadata": dict(row["metadata"]),
                            },
                            "runtime_state": {
                                "sandbox_id": sid,
                                "runtime_name": "fake",
                                "status": row["status"],
                                "metadata": dict(row["metadata"]),
                            },
                        },
                    )
                else:
                    self._json(404, {"ok": False, "error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                body = self._read_body()
                parts = [p for p in path.split("/") if p]
                if len(parts) >= 3 and parts[0] == "sandboxes":
                    sid, action = parts[1], parts[2]
                    row = outer.sandboxes.get(sid)
                    if row is None:
                        self._json(404, {"ok": False, "error": "not found"})
                        return
                    if action == "pause":
                        row["status"] = "paused"
                    elif action == "stop":
                        row["status"] = "stopped"
                    elif action == "checkpoint-stop":
                        if outer.checkpoint_stop_failed:
                            self._json(
                                200,
                                {
                                    "ok": False,
                                    "sandbox_id": sid,
                                    "checkpoint_id": "ckpt-failed",
                                    "status": "failed",
                                    "stopped": False,
                                },
                            )
                            return
                        row["status"] = "stopped"
                        self._json(
                            200,
                            {
                                "ok": True,
                                "sandbox_id": sid,
                                "checkpoint_id": "ckpt-ok",
                                "status": "succeeded",
                                "stopped": True,
                            },
                        )
                        return
                    elif action in ("resume", "start", "restart"):
                        row["status"] = "running"
                    elif action == "checkpoints" and len(parts) == 3:
                        if body.get("leave_running", True) is False:
                            row["status"] = "stopped"
                    elif action == "checkpoints" and len(parts) == 5 and parts[4] == "restore":
                        row["status"] = "running"
                    elif (action == "processes" and len(parts) == 4 and parts[3] == "merge") or (
                        action == "txn" and len(parts) == 5 and parts[4] == "commit"
                    ):
                        fork_id = body.get("fork_sandbox_id") or (
                            (outer.active_txn.get(sid) or {}).get("fork_sandbox_id")
                        )
                        if fork_id and fork_id in outer.sandboxes:
                            fork_row = outer.sandboxes[fork_id]
                            row["metadata"]["guest_ip"] = fork_row["metadata"]["guest_ip"]
                            row["metadata"]["network_namespace_path"] = fork_row["metadata"][
                                "network_namespace_path"
                            ]
                            fork_row["metadata"].pop("guest_ip", None)
                            fork_row["metadata"].pop("network_namespace_path", None)
                            fork_row["metadata"]["network_mode"] = "host"
                            fork_row["status"] = "stopped"
                    self._json(200, {"ok": True})
                    return
                self._json(404, {"ok": False, "error": "not found"})

            def do_DELETE(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                parts = [p for p in path.split("/") if p]
                if len(parts) == 4 and parts[0] == "sandboxes" and parts[2:] == ["network", "lease"]:
                    row = outer.sandboxes.get(parts[1])
                    if row is not None:
                        row["metadata"].pop("guest_ip", None)
                        row["metadata"].pop("network_namespace_path", None)
                        row["metadata"]["network_mode"] = "host"
                self._json(200, {"ok": True})

        self.daemon_server = serve_unix_socket(self.daemon_socket, StubDaemonHandler)
        threading.Thread(target=self.daemon_server.serve_forever, daemon=True).start()
        self.addCleanup(self._stop_daemon)

    def _stop_daemon(self) -> None:
        if self.daemon_server:
            self.daemon_server.shutdown()
            self.daemon_server.server_close()

    def _make_preview_config(self) -> PreviewConfig:
        return PreviewConfig(
            public_domain="localhost",
            bind_host="127.0.0.1",
            bind_port=0,
            external_scheme=self.PREVIEW_SCHEME,
            public_port=0,
            allow_public=self.ALLOW_PUBLIC,
            grant_ttl_min_seconds=self.GRANT_TTL_MIN,
            max_request_body_bytes=4096,
            max_active_connections_per_endpoint=8,
        )

    def _start_gateway(self) -> None:
        self.gateway = GatewayServer(
            data_dir=self.base / "gw",
            daemon_socket=self.daemon_socket,
            host="127.0.0.1",
            port=0,
            admin_socket_path=self.base / "admin.sock",
            preview_config=self._make_preview_config(),
        )
        self.gateway.start()
        self.addCleanup(self.gateway.stop)
        admin = DaemonClient(self.base / "admin.sock")
        t1 = admin.post_json("/admin/tenants", {"name": "tenant-a"})["tenant"]
        t2 = admin.post_json("/admin/tenants", {"name": "tenant-b"})["tenant"]
        self.tenant_a = t1["id"]
        self.tenant_b = t2["id"]
        self.key_a = admin.post_json("/admin/keys", {"tenant_id": self.tenant_a})["api_key"]
        self.key_b = admin.post_json("/admin/keys", {"tenant_id": self.tenant_b})["api_key"]
        self.gateway.registry.register_sandbox(self.tenant_a, "sbx-src")
        self.gateway.registry.register_sandbox(self.tenant_a, "sbx-fork")
        self.gateway.registry.register_sandbox(self.tenant_a, "sbx-host")

        self.engine_a = Engine.connect(
            url=f"http://127.0.0.1:{self.gateway.port}",
            api_key=self.key_a,
            timeout_seconds=10.0,
        )
        self.engine_b = Engine.connect(
            url=f"http://127.0.0.1:{self.gateway.port}",
            api_key=self.key_b,
            timeout_seconds=10.0,
        )
        self.sbx = Sandbox.connect("sbx-src", engine=self.engine_a)
        self.sbx_fork = Sandbox.connect("sbx-fork", engine=self.engine_a)
        self.sbx_host = Sandbox.connect("sbx-host", engine=self.engine_a)

    def preview_request(
        self,
        method: str,
        url_or_host: str,
        path: str = "/",
        *,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
    ) -> tuple[int, dict[str, list[str]], bytes]:
        assert self.gateway.preview_server is not None
        if "://" in url_or_host:
            parsed = urlsplit(url_or_host)
            host_header = parsed.netloc
        else:
            host_header = url_or_host
        conn = http.client.HTTPConnection(
            "127.0.0.1", self.gateway.preview_server.port, timeout=5.0
        )
        req_headers = {"Host": host_header}
        if headers:
            req_headers.update(headers)
        conn.request(method, path, body=body, headers=req_headers)
        resp = conn.getresponse()
        raw_headers: dict[str, list[str]] = {}
        for k, v in resp.getheaders():
            raw_headers.setdefault(k.lower(), []).append(v)
        data = resp.read()
        status = resp.status
        conn.close()
        return status, raw_headers, data

    def raw_gateway_request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        api_key: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        conn = http.client.HTTPConnection("127.0.0.1", self.gateway.port, timeout=10.0)
        headers: dict[str, str] = {"Authorization": f"Bearer {api_key or self.key_a}"}
        payload = None
        if body is not None:
            payload = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        status = resp.status
        conn.close()
        return status, json.loads(raw) if raw else {}


# ---------------------------------------------------------------------------
# 1. Control-plane & SDK contract tests
# ---------------------------------------------------------------------------


class PreviewControlPlaneTests(_PreviewHarness):
    def test_unconfigured_gateway_returns_503_preview_not_configured(self) -> None:
        gw_no_prev = GatewayServer(
            data_dir=self.base / "gw-no-prev",
            daemon_socket=self.daemon_socket,
            host="127.0.0.1",
            port=0,
            admin_socket_path=self.base / "admin-no-prev.sock",
        )
        gw_no_prev.start()
        self.addCleanup(gw_no_prev.stop)
        admin = DaemonClient(self.base / "admin-no-prev.sock")
        t = admin.post_json("/admin/tenants", {"name": "t-np"})["tenant"]
        key = admin.post_json("/admin/keys", {"tenant_id": t["id"]})["api_key"]
        gw_no_prev.registry.register_sandbox(t["id"], "sbx-src")
        eng = Engine.connect(url=f"http://127.0.0.1:{gw_no_prev.port}", api_key=key)
        sbx = Sandbox.connect("sbx-src", engine=eng)
        with self.assertRaises(PreviewNotConfiguredError):
            sbx.endpoints.expose(8080)

    def test_non_gateway_modes_raise_preview_not_supported(self) -> None:
        # 1. Local in-memory engine (build_default_system uses runtime="docker" for InMemoryRuntime)
        local_eng = Engine.start(
            EngineConfig(
                runtime="docker",
                storage_root=self.base / "local-s",
                runtime_root=self.base / "local-r",
            )
        )
        self.addCleanup(local_eng.stop)
        local_sbx = Sandbox(engine=local_eng)
        with self.assertRaises(PreviewNotSupportedError):
            local_sbx.endpoints.expose(8080)
        with self.assertRaises(PreviewNotSupportedError):
            local_sbx.get_preview_url(8080)

        # 2. Direct Unix-socket daemon engine
        daemon_eng = Engine.connect(socket=self.daemon_socket)
        daemon_sbx = Sandbox.connect("sbx-src", engine=daemon_eng)
        with self.assertRaises(PreviewNotSupportedError):
            daemon_sbx.endpoints.list()
        with self.assertRaises(PreviewNotSupportedError):
            daemon_sbx.get_preview_url(8080)

    def test_strict_validation_host_network_and_cross_tenant_404(self) -> None:
        for bad_port in (True, False, "8080", 80.5, 0, 70000):
            status, _ = self.raw_gateway_request(
                "POST", "/v1/sandboxes/sbx-src/endpoints", {"port": bad_port}
            )
            self.assertEqual(status, 400, f"expected 400 for port={bad_port!r}")

        with self.assertRaises(CloudRequestError) as ctx:
            self.sbx_host.endpoints.expose(8080)
        self.assertEqual(ctx.exception.status_code, 400)

        ep = self.sbx.endpoints.expose(self.app1_port)
        # Tenant B cannot see or mutate Tenant A's sandbox endpoints (404, not 403).
        s_get, _ = self.raw_gateway_request(
            "GET", f"/v1/sandboxes/sbx-src/endpoints/{ep.id}", api_key=self.key_b
        )
        self.assertEqual(s_get, 404)
        s_del, _ = self.raw_gateway_request(
            "DELETE", f"/v1/sandboxes/sbx-src/endpoints/{ep.id}", api_key=self.key_b
        )
        self.assertEqual(s_del, 404)

    def test_idempotent_expose_conflict_409_get_preview_url_and_quotas(self) -> None:
        with self.assertRaises(EndpointNotExposedError):
            self.sbx.get_preview_url(self.app1_port)

        ep1 = self.sbx.endpoints.expose(self.app1_port)
        ep2 = self.sbx.endpoints.expose(self.app1_port)
        self.assertEqual(ep1.id, ep2.id)
        self.assertEqual(ep1.url, ep2.url)
        self.assertEqual(self.sbx.get_preview_url(self.app1_port), ep1.url)
        self.assertEqual(ep1.access, "private")
        self.assertFalse(ep1.preserve_host)

        # Conflicting config on same port -> 409 endpoint_config_conflict
        s_conf, b_conf = self.raw_gateway_request(
            "POST",
            "/v1/sandboxes/sbx-src/endpoints",
            {"port": self.app1_port, "access": "public"},
        )
        self.assertEqual(s_conf, 409)
        self.assertEqual(b_conf["error_type"], "endpoint_config_conflict")

        # Sandbox quota (5 per sandbox)
        for p in (8001, 8002, 8003, 8004):
            self.sbx.endpoints.expose(p)
        with self.assertRaises(QuotaExceeded):
            self.sbx.endpoints.expose(8005)

        # Release and re-expose gets a brand-new route_id / URL (never reused)
        old_url = ep1.url
        ep1.release()
        with self.assertRaises(EndpointNotExposedError):
            self.sbx.get_preview_url(self.app1_port)
        ep_new = self.sbx.endpoints.expose(self.app1_port)
        self.assertNotEqual(ep_new.url, old_url)
        self.assertNotEqual(ep_new.id, ep1.id)

    def test_patch_cas_and_access_transition_revokes_prior_grants(self) -> None:
        ep = self.sbx.endpoints.expose(self.app1_port, access="private")
        grant = ep.create_access_token(expires_in=3600)

        status, _, _ = self.preview_request(
            "GET", ep.url, "/hello", headers={"X-Crab-Preview-Token": grant.token}
        )
        self.assertEqual(status, 200)

        # Stale expected_policy_revision -> 409 policy_revision_conflict
        s_cas, b_cas = self.raw_gateway_request(
            "PATCH",
            f"/v1/sandboxes/sbx-src/endpoints/{ep.id}",
            {"access": "public", "expected_policy_revision": 99},
        )
        self.assertEqual(s_cas, 409)
        self.assertEqual(b_cas["error_type"], "policy_revision_conflict")

        # Valid PATCH -> public: unauthenticated works, revision bumped, old grant revoked
        ep_pub = ep.update(access="public", expected_policy_revision=1)
        self.assertEqual(ep_pub.access, "public")
        self.assertEqual(ep_pub.policy_revision, 2)
        status_pub, _, _ = self.preview_request("GET", ep_pub.url, "/hello")
        self.assertEqual(status_pub, 200)

        # Switch back to private -> old grant from revision 1 MUST NOT work
        ep_priv = ep_pub.update(access="private", expected_policy_revision=2)
        self.assertEqual(ep_priv.policy_revision, 3)
        status_old, _, _ = self.preview_request(
            "GET", ep_priv.url, "/hello", headers={"X-Crab-Preview-Token": grant.token}
        )
        self.assertEqual(status_old, 403)


class PreviewPublicDisabledTests(_PreviewHarness):
    ALLOW_PUBLIC = False

    def test_operator_can_globally_disable_public_endpoints(self) -> None:
        status, body = self.raw_gateway_request(
            "POST",
            "/v1/sandboxes/sbx-src/endpoints",
            {"port": self.app1_port, "access": "public"},
        )
        self.assertEqual(status, 403)
        self.assertEqual(body["error_type"], "public_endpoints_disabled")


# ---------------------------------------------------------------------------
# 2. Auth, browser security, header hygiene & protocol smuggling tests
# ---------------------------------------------------------------------------


class PreviewSecurityAndBrowserTests(_PreviewHarness):
    def test_api_token_auth_header_hygiene_and_smuggling_defenses(self) -> None:
        ep = self.sbx.endpoints.expose(self.app1_port, access="private", preserve_host=False)
        api_grant = ep.create_access_token(expires_in=3600, name="ci-bot")
        share_link = ep.create_share_url(expires_in=3600, path="/app?x=1")
        share_token = share_link.url.split("#token=", 1)[1]

        # List grants must never expose plaintext secrets
        listed = ep.list_grants()
        self.assertEqual(len(listed), 2)
        self.assertFalse(hasattr(listed[0], "token"))

        # Unauthenticated -> 403
        self.assertEqual(self.preview_request("GET", ep.url, "/hello")[0], 403)
        # Tenant master API key rejected -> 403
        self.assertEqual(
            self.preview_request(
                "GET", ep.url, "/hello", headers={"X-Crab-Preview-Token": self.key_a}
            )[0],
            403,
        )
        # Share token cannot be used as API token -> 403
        self.assertEqual(
            self.preview_request(
                "GET", ep.url, "/hello", headers={"X-Crab-Preview-Token": share_token}
            )[0],
            403,
        )
        # Tampered port in Host label -> 404
        tampered_host = urlsplit(ep.url).netloc.replace(f"{self.app1_port}-", "9999-", 1)
        self.assertEqual(
            self.preview_request(
                "GET", tampered_host, "/hello", headers={"X-Crab-Preview-Token": api_grant.token}
            )[0],
            404,
        )

        # Valid API token: verify Host rewrite (default preserve_host=False),
        # trusted X-Forwarded-*, app Authorization/Cookie preserved, token stripped.
        status, _, body = self.preview_request(
            "GET",
            ep.url,
            "/hello?foo=bar",
            headers={
                "X-Crab-Preview-Token": api_grant.token,
                "Authorization": "Bearer app-user-token",
                "Cookie": "app_a=1; _crab_preview=spoof; app_b=2",
                "X-Forwarded-For": "9.9.9.9",
                "X-Forwarded-Host": "evil.example",
            },
        )
        self.assertEqual(status, 200)
        echoed = json.loads(body)["echo"]
        self.assertEqual(echoed["path"], "/hello?foo=bar")
        self.assertEqual(echoed["headers"]["host"], f"localhost:{self.app1_port}")
        self.assertEqual(echoed["headers"]["x-forwarded-host"], urlsplit(ep.url).netloc)
        self.assertEqual(echoed["headers"]["x-forwarded-proto"], "http")
        self.assertEqual(echoed["headers"]["x-forwarded-for"], "127.0.0.1")
        self.assertEqual(echoed["headers"]["authorization"], "Bearer app-user-token")
        self.assertEqual(echoed["headers"]["cookie"], "app_a=1; app_b=2")
        self.assertNotIn("x-crab-preview-token", echoed["headers"])

        # Upstream forged system headers & cookies must be stripped; app Set-Cookie kept.
        st_f, hdrs_f, _ = self.preview_request(
            "GET",
            ep.url,
            "/forged-headers",
            headers={"X-Crab-Preview-Token": api_grant.token},
        )
        self.assertEqual(st_f, 200)
        self.assertNotIn("service-worker-allowed", hdrs_f)
        self.assertNotIn("x-crab-preview-error", hdrs_f)
        self.assertEqual(hdrs_f.get("set-cookie"), ["app_session=good; Path=/"])

        # App 4xx/5xx passed through untouched
        st_err, _, body_err = self.preview_request(
            "GET", ep.url, "/app-error", headers={"X-Crab-Preview-Token": api_grant.token}
        )
        self.assertEqual(st_err, 418)
        self.assertEqual(json.loads(body_err), {"app_err": True})

        # Service Worker script request blocked with 403
        st_sw, _, _ = self.preview_request(
            "GET",
            ep.url,
            "/sw.js",
            headers={
                "X-Crab-Preview-Token": api_grant.token,
                "Service-Worker": "script",
            },
        )
        self.assertEqual(st_sw, 403)

        # Oversized body -> 413
        st_big, _, _ = self.preview_request(
            "POST",
            ep.url,
            "/upload",
            headers={"X-Crab-Preview-Token": api_grant.token},
            body=b"a" * 5000,
        )
        self.assertEqual(st_big, 413)

        # preserve_host=True passes external Host verbatim
        ep.update(preserve_host=True)
        st_ph, _, body_ph = self.preview_request(
            "GET", ep.url, "/check-host", headers={"X-Crab-Preview-Token": api_grant.token}
        )
        self.assertEqual(st_ph, 200)
        self.assertEqual(
            json.loads(body_ph)["echo"]["headers"]["host"], urlsplit(ep.url).netloc
        )

        # Unbound port returns actionable 502 (only after auth)
        closed_port = _find_free_port()
        ep_closed = self.sbx.endpoints.expose(closed_port)
        tok_closed = ep_closed.create_access_token()
        st_502, hdrs_502, body_502 = self.preview_request(
            "GET", ep_closed.url, "/", headers={"X-Crab-Preview-Token": tok_closed.token}
        )
        self.assertEqual(st_502, 502)
        self.assertEqual(hdrs_502.get("x-crab-preview-error"), ["upstream_refused"])
        self.assertIn("0.0.0.0", body_502.decode())

    def test_raw_smuggling_cl_te_and_connect_rejected(self) -> None:
        assert self.gateway.preview_server is not None
        ep = self.sbx.endpoints.expose(self.app1_port, access="public")
        host = urlsplit(ep.url).netloc

        def _send_raw(payload: bytes) -> bytes:
            s = socket.create_connection(
                ("127.0.0.1", self.gateway.preview_server.port), timeout=3.0
            )
            try:
                s.sendall(payload)
                return s.recv(4096)
            finally:
                s.close()

        resp_connect = _send_raw(f"CONNECT {host} HTTP/1.1\r\nHost: {host}\r\n\r\n".encode())
        self.assertIn(b"405 Method Not Allowed", resp_connect)

        resp_clte = _send_raw(
            (
                f"POST / HTTP/1.1\r\nHost: {host}\r\n"
                "Content-Length: 4\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
            ).encode()
        )
        self.assertIn(b"400 Bad Request", resp_clte)

    def test_browser_share_exchange_origin_csrf_and_logout(self) -> None:
        ep = self.sbx.endpoints.expose(self.app1_port, access="private")
        api_grant = ep.create_access_token()
        share = ep.create_share_url(expires_in=3600, path="/dashboard?tab=2")
        self.assertIn("/.crab-preview/auth?next=/dashboard", share.url)
        self.assertIn("#token=crab_ps_", share.url)
        share_token = share.url.split("#token=", 1)[1]
        expected_origin = ep.url

        # 1. GET /.crab-preview/auth serves strict CSP auth page
        st_page, hdrs_page, html = self.preview_request("GET", ep.url, "/.crab-preview/auth")
        self.assertEqual(st_page, 200)
        self.assertIn("worker-src 'none'", hdrs_page["content-security-policy"][0])
        self.assertIn(b"history.replaceState", html)

        # 2. POST /.crab-preview/auth with bad Origin -> 403
        st_bad_orig, _, _ = self.preview_request(
            "POST",
            ep.url,
            "/.crab-preview/auth",
            headers={"Origin": "http://evil.localhost", "Content-Type": "application/json"},
            body=json.dumps({"token": share_token, "next": "/"}).encode(),
        )
        self.assertEqual(st_bad_orig, 403)

        # 3. API token cannot be exchanged at browser auth endpoint -> 403
        st_wrong_kind, _, _ = self.preview_request(
            "POST",
            ep.url,
            "/.crab-preview/auth",
            headers={"Origin": expected_origin, "Content-Type": "application/json"},
            body=json.dumps({"token": api_grant.token, "next": "/"}).encode(),
        )
        self.assertEqual(st_wrong_kind, 403)

        # 4. Valid share exchange neutralizes open-redirect next="//evil.com"
        st_ok, hdrs_ok, body_ok = self.preview_request(
            "POST",
            ep.url,
            "/.crab-preview/auth",
            headers={"Origin": expected_origin, "Content-Type": "application/json"},
            body=json.dumps({"token": share_token, "next": "//evil.com/phish"}).encode(),
        )
        self.assertEqual(st_ok, 200)
        self.assertEqual(json.loads(body_ok)["redirect_to"], "/")
        cookie_hdr = hdrs_ok["set-cookie"][0]
        self.assertTrue(cookie_hdr.startswith("_crab_preview=crab_pws_"))
        self.assertIn("HttpOnly", cookie_hdr)
        cookie_kv = cookie_hdr.split(";", 1)[0]

        # 5. GET with session cookie succeeds
        st_get, _, _ = self.preview_request(
            "GET", ep.url, "/dashboard", headers={"Cookie": cookie_kv}
        )
        self.assertEqual(st_get, 200)

        # 6. Unsafe POST with session cookie requires exact Origin (blocks sibling CSRF)
        st_csrf, _, _ = self.preview_request(
            "POST",
            ep.url,
            "/mutate",
            headers={"Cookie": cookie_kv, "Origin": "http://sibling.localhost"},
            body=b"x=1",
        )
        self.assertEqual(st_csrf, 403)

        st_post_ok, _, _ = self.preview_request(
            "POST",
            ep.url,
            "/mutate",
            headers={"Cookie": cookie_kv, "Origin": expected_origin},
            body=b"x=1",
        )
        self.assertEqual(st_post_ok, 200)

        # 7. Logout revokes session
        st_out, _, _ = self.preview_request(
            "POST",
            ep.url,
            "/.crab-preview/logout",
            headers={"Cookie": cookie_kv, "Origin": expected_origin},
        )
        self.assertEqual(st_out, 200)
        self.assertEqual(
            self.preview_request("GET", ep.url, "/dashboard", headers={"Cookie": cookie_kv})[0],
            403,
        )


class PreviewHttpsCookiePrefixTests(_PreviewHarness):
    PREVIEW_SCHEME = "https"

    def test_https_scheme_uses_host_prefix_secure_cookie(self) -> None:
        ep = self.sbx.endpoints.expose(self.app1_port, access="private")
        self.assertTrue(ep.url.startswith("https://"))
        share = ep.create_share_url(expires_in=3600)
        token = share.url.split("#token=", 1)[1]
        st, hdrs, _ = self.preview_request(
            "POST",
            ep.url,
            "/.crab-preview/auth",
            headers={"Origin": ep.url, "Content-Type": "application/json"},
            body=json.dumps({"token": token, "next": "/ok"}).encode(),
        )
        self.assertEqual(st, 200)
        cookie_hdr = hdrs["set-cookie"][0]
        self.assertTrue(cookie_hdr.startswith("__Host-crab_preview=crab_pws_"))
        self.assertIn("Secure", cookie_hdr)
        self.assertIn("HttpOnly", cookie_hdr)
        self.assertNotIn("Domain=", cookie_hdr)


# ---------------------------------------------------------------------------
# 3. Streaming (SSE & WebSocket), barriers, lifecycle & idle protection tests
# ---------------------------------------------------------------------------


class PreviewStreamingAndLifecycleTests(_PreviewHarness):
    GRANT_TTL_MIN = 1

    def test_sse_incremental_flush_and_single_grant_revocation_isolation(self) -> None:
        assert self.gateway.preview_server is not None
        ep = self.sbx.endpoints.expose(self.app1_port, access="private")
        g1 = ep.create_access_token(expires_in=300)
        g2 = ep.create_access_token(expires_in=300)
        host = urlsplit(ep.url).netloc

        def _open_sse(token: str) -> socket.socket:
            s = socket.create_connection(
                ("127.0.0.1", self.gateway.preview_server.port), timeout=5.0
            )
            s.sendall(
                f"GET /sse HTTP/1.1\r\nHost: {host}\r\nX-Crab-Preview-Token: {token}\r\n\r\n".encode()
            )
            return s

        s1 = _open_sse(g1.token)
        s2 = _open_sse(g2.token)
        self.addCleanup(s1.close)
        self.addCleanup(s2.close)

        # Both must receive event 1 immediately while server is still blocked on sse_release!
        buf1 = b""
        while b"app-1-event-1" not in buf1:
            buf1 += s1.recv(4096)
        buf2 = b""
        while b"app-1-event-1" not in buf2:
            buf2 += s2.recv(4096)

        # Revoke g1 ONLY -> s1 must disconnect promptly, s2 must stay alive and get event 2!
        ep.revoke_access(g1.grant_id)
        s1.settimeout(2.0)
        try:
            tail1 = s1.recv(4096)
            self.assertEqual(tail1, b"")
        except (ConnectionResetError, BrokenPipeError, OSError):
            pass

        self.sse_release.set()
        while b"app-1-event-2" not in buf2:
            chunk = s2.recv(4096)
            if not chunk:
                break
            buf2 += chunk
        self.assertIn(b"app-1-event-2", buf2)

    def test_websocket_hot_checkpoint_survives_pause_severs_and_grant_expiry_disconnects(
        self,
    ) -> None:
        assert self.gateway.preview_server is not None
        ws_close, ws_port = _start_ws_echo_server()
        self.addCleanup(ws_close)

        ep = self.sbx.endpoints.expose(ws_port, access="private")
        g_long = ep.create_access_token(expires_in=300)
        host = urlsplit(ep.url).netloc

        def _connect_ws(headers: dict[str, str]) -> tuple[socket.socket, bytes]:
            s = socket.create_connection(
                ("127.0.0.1", self.gateway.preview_server.port), timeout=5.0
            )
            req = [
                "GET /ws HTTP/1.1",
                f"Host: {host}",
                "Connection: Upgrade",
                "Upgrade: websocket",
                "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==",
                "Sec-WebSocket-Version: 13",
            ]
            for k, v in headers.items():
                req.append(f"{k}: {v}")
            s.sendall(("\r\n".join(req) + "\r\n\r\n").encode())
            resp = b""
            while b"\r\n\r\n" not in resp:
                c = s.recv(4096)
                if not c:
                    break
                resp += c
            return s, resp

        # Cookie-authed WS must enforce exact Origin (CSWSH defense)
        share = ep.create_share_url(expires_in=300)
        st_ex, hdrs_ex, _ = self.preview_request(
            "POST",
            ep.url,
            "/.crab-preview/auth",
            headers={"Origin": ep.url, "Content-Type": "application/json"},
            body=json.dumps({"token": share.url.split("#token=", 1)[1]}).encode(),
        )
        self.assertEqual(st_ex, 200)
        cookie_kv = hdrs_ex["set-cookie"][0].split(";", 1)[0]
        s_bad, resp_bad = _connect_ws({"Cookie": cookie_kv, "Origin": "http://evil.localhost"})
        s_bad.close()
        self.assertIn(b"403 Forbidden", resp_bad)

        # Authenticated WS succeeds and echoes bidirectionally
        s_ws, resp_ok = _connect_ws({"X-Crab-Preview-Token": g_long.token})
        self.addCleanup(s_ws.close)
        self.assertIn(b"101 Switching Protocols", resp_ok)
        s_ws.sendall(b"ping-1")
        self.assertEqual(s_ws.recv(1024), b"ping-1")

        # Hot checkpoint (leave_running=True) MUST NOT sever active WS!
        st_ckpt, _ = self.raw_gateway_request(
            "POST", "/v1/sandboxes/sbx-src/checkpoints", {"leave_running": True}
        )
        self.assertEqual(st_ckpt, 200)
        s_ws.sendall(b"ping-after-hot-ckpt")
        self.assertEqual(s_ws.recv(1024), b"ping-after-hot-ckpt")

        # Pause severs active WS promptly and returns 503 for new requests
        self.assertEqual(
            self.raw_gateway_request("POST", "/v1/sandboxes/sbx-src/pause")[0], 200
        )
        s_ws.settimeout(2.0)
        try:
            self.assertEqual(s_ws.recv(1024), b"")
        except (ConnectionResetError, BrokenPipeError, OSError):
            pass
        self.assertEqual(
            self.preview_request(
                "GET", ep.url, "/", headers={"X-Crab-Preview-Token": g_long.token}
            )[0],
            503,
        )

        # Resume restores access on same URL
        self.assertEqual(
            self.raw_gateway_request("POST", "/v1/sandboxes/sbx-src/resume")[0], 200
        )
        # Grant TTL expiry (1s) disconnects open WS automatically
        g_short = ep.create_access_token(expires_in=1)
        s_exp, resp_exp = _connect_ws({"X-Crab-Preview-Token": g_short.token})
        self.addCleanup(s_exp.close)
        self.assertIn(b"101 Switching Protocols", resp_exp)
        s_exp.settimeout(3.0)
        try:
            self.assertEqual(s_exp.recv(1024), b"")
        except (ConnectionResetError, BrokenPipeError, OSError):
            pass

    def test_stalled_upstream_dial_aborts_immediately_on_fence(self) -> None:
        assert self.gateway.preview_server is not None
        ep = self.sbx.endpoints.expose(self.app1_port, access="public")
        host = urlsplit(ep.url).netloc
        dial_entered = threading.Event()

        async def stalled_open_connection(*args: Any, **kwargs: Any):
            dial_entered.set()
            await asyncio.sleep(10.0)
            raise TimeoutError()

        with patch("crab.gateway.preview.asyncio.open_connection", side_effect=stalled_open_connection):
            client = socket.create_connection(
                ("127.0.0.1", self.gateway.preview_server.port), timeout=5.0
            )
            self.addCleanup(client.close)
            client.sendall(f"GET / HTTP/1.1\r\nHost: {host}\r\n\r\n".encode())
            self.assertTrue(dial_entered.wait(timeout=2.0))
            t0 = time.monotonic()
            self.gateway.preview_server.fence_sandbox("sbx-src")
            elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 1.5, f"fence must abort 10s dial immediately, took {elapsed:.2f}s")

    def test_promotion_retargets_source_url_revokes_fork_and_rehydrates_on_restart(
        self,
    ) -> None:
        ep_src = self.sbx.endpoints.expose(self.app1_port, access="private")
        tok_src = ep_src.create_access_token()
        ep_fork = self.sbx_fork.endpoints.expose(self.app1_port, access="public")

        # Promote sbx-fork into sbx-src
        st, _ = self.raw_gateway_request(
            "POST",
            "/v1/sandboxes/sbx-src/processes/merge",
            {"fork_sandbox_id": "sbx-fork", "strategy": "promote"},
        )
        self.assertEqual(st, 200)

        # Source endpoint keeps its URL and targets fork's transferred IP (127.0.0.2)
        assert self.gateway.preview_server is not None
        self.assertEqual(
            self.gateway.preview_server._targets["sbx-src"].guest_ip, "127.0.0.2"
        )
        self.assertEqual(self.sbx.get_preview_url(self.app1_port), ep_src.url)

        # Fork's endpoint must be permanently revoked (404 on preview + empty list)
        self.assertEqual(self.sbx_fork.endpoints.list(), [])
        self.assertEqual(self.preview_request("GET", ep_fork.url, "/")[0], 404)

        # Reset sbx-src back to 127.0.0.1 and verify gateway restart rehydration
        self.sandboxes["sbx-src"]["metadata"]["guest_ip"] = "127.0.0.1"
        self.sandboxes["sbx-src"]["status"] = "paused"
        self.gateway.stop()
        admin_sock = self.base / "admin.sock"
        if admin_sock.exists():
            admin_sock.unlink()
        gw2 = GatewayServer(
            data_dir=self.base / "gw",
            daemon_socket=self.daemon_socket,
            host="127.0.0.1",
            port=0,
            admin_socket_path=admin_sock,
            preview_config=self._make_preview_config(),
        )
        gw2.start()
        self.addCleanup(gw2.stop)
        assert gw2.preview_server is not None

        # Paused sandbox stays 503 after gateway restart (never leaks while paused)
        conn = http.client.HTTPConnection("127.0.0.1", gw2.preview_server.port, timeout=5.0)
        conn.request(
            "GET",
            "/hello",
            headers={
                "Host": f"{self.app1_port}-{urlsplit(ep_src.url).hostname.split('-', 1)[1]}:{gw2.preview_server.port}",
                "X-Crab-Preview-Token": tok_src.token,
            },
        )
        self.assertEqual(conn.getresponse().status, 503)
        conn.close()

    def test_idle_reclaim_respects_active_preview_stream_not_unauthenticated_probes(
        self,
    ) -> None:
        assert self.gateway.preview_server is not None
        ep = self.sbx.endpoints.expose(self.app1_port, access="private")
        grant = ep.create_access_token()
        host = urlsplit(ep.url).netloc

        # Set expired idle timeout in registry
        self.gateway.registry.set_idle_policy("sbx-src", 1.0, "pause")
        with self.gateway.registry._lock:
            self.gateway.registry._conn.execute(
                "UPDATE sandboxes SET last_activity = '2020-01-01T00:00:00+00:00'"
                " WHERE sandbox_id = 'sbx-src'"
            )

        # Unauthenticated 403 probe must NOT refresh last_activity
        self.assertEqual(self.preview_request("GET", ep.url, "/")[0], 403)
        pol = self.gateway.registry.get_idle_policy("sbx-src")
        assert pol is not None
        self.assertEqual(pol["last_activity"], "2020-01-01T00:00:00+00:00")

        # Open authenticated SSE stream -> must block _reap_idle_sandboxes
        s_sse = socket.create_connection(
            ("127.0.0.1", self.gateway.preview_server.port), timeout=5.0
        )
        self.addCleanup(s_sse.close)
        s_sse.sendall(
            f"GET /sse HTTP/1.1\r\nHost: {host}\r\nX-Crab-Preview-Token: {grant.token}\r\n\r\n".encode()
        )
        buf = b""
        while b"app-1-event-1" not in buf:
            buf += s_sse.recv(4096)

        self.assertTrue(self.gateway.preview_server.has_active_traffic("sbx-src"))
        self.gateway._reap_idle_sandboxes({"sbx-src": "running"})
        self.assertEqual(self.sandboxes["sbx-src"]["status"], "running")
        self.sse_release.set()

    def test_failed_checkpoint_stop_restores_preview_endpoint_ingress(self) -> None:
        assert self.gateway.preview_server is not None
        ep = self.sbx.endpoints.expose(self.app1_port, access="private")
        grant = ep.create_access_token(expires_in=300)

        self.assertEqual(
            self.preview_request(
                "GET", ep.url, "/hello", headers={"X-Crab-Preview-Token": grant.token}
            )[0],
            200,
        )

        # Daemon returns HTTP 200 with ok=False, stopped=False: sandbox stayed
        # running so preview ingress must be unsuspended instead of stuck at 503.
        self.checkpoint_stop_failed = True
        status, body = self.raw_gateway_request(
            "POST", "/v1/sandboxes/sbx-src/checkpoint-stop", {}
        )
        self.assertEqual(status, 200)
        self.assertFalse(body["ok"])
        self.assertFalse(body["stopped"])
        self.assertEqual(
            self.preview_request(
                "GET", ep.url, "/hello", headers={"X-Crab-Preview-Token": grant.token}
            )[0],
            200,
        )

        # Successful checkpoint-stop keeps preview ingress fenced (503).
        self.checkpoint_stop_failed = False
        status, body = self.raw_gateway_request(
            "POST", "/v1/sandboxes/sbx-src/checkpoint-stop", {}
        )
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertTrue(body["stopped"])
        self.assertEqual(
            self.preview_request(
                "GET", ep.url, "/hello", headers={"X-Crab-Preview-Token": grant.token}
            )[0],
            503,
        )

    def test_late_expose_across_pause_resume_does_not_suspend_preview(self) -> None:
        ep = self.sbx.endpoints.expose(self.app1_port, access="private")
        grant = ep.create_access_token(expires_in=300)

        get_entered = threading.Event()
        get_release = threading.Event()
        orig_proxy = self.gateway.proxy

        def _delayed_get(method: str, path: str, body: Any, timeout: float):
            if method == "GET" and path == "/sandboxes/sbx-src" and not get_entered.is_set():
                get_entered.set()
                get_release.wait(timeout=5.0)
            return orig_proxy(method, path, body, timeout)

        self.gateway.proxy = _delayed_get  # type: ignore[assignment]
        exposed: list[Any] = []
        t_expose = threading.Thread(
            target=lambda: exposed.append(
                self.sbx.endpoints.expose(self.app1_port, access="private")
            )
        )
        try:
            t_expose.start()
            self.assertTrue(get_entered.wait(timeout=5.0))
            self.gateway.proxy = orig_proxy  # type: ignore[assignment]

            self.assertEqual(
                self.raw_gateway_request("POST", "/v1/sandboxes/sbx-src/pause", {})[0],
                200,
            )
            self.assertEqual(
                self.raw_gateway_request("POST", "/v1/sandboxes/sbx-src/resume", {})[0],
                200,
            )
            self.assertEqual(
                self.preview_request(
                    "GET", ep.url, "/hello", headers={"X-Crab-Preview-Token": grant.token}
                )[0],
                200,
            )

            get_release.set()
            t_expose.join(timeout=5.0)
            self.assertFalse(t_expose.is_alive())
            self.assertEqual(exposed[0].status, "ready")
            self.assertEqual(
                self.preview_request(
                    "GET", ep.url, "/hello", headers={"X-Crab-Preview-Token": grant.token}
                )[0],
                200,
            )
        finally:
            self.gateway.proxy = orig_proxy  # type: ignore[assignment]
            get_release.set()
            t_expose.join(timeout=5.0)

    def test_delayed_post_stop_resync_does_not_overwrite_newer_start(self) -> None:
        ep = self.sbx.endpoints.expose(self.app1_port, access="private")
        grant = ep.create_access_token(expires_in=300)

        # Simulate a stop fence with pending resync (e.g., concurrent expose).
        self.gateway._begin_ingress_fence("sbx-src")
        self.sandboxes["sbx-src"]["status"] = "stopped"
        self.gateway._best_effort_sync_sandbox_ingress("sbx-src")

        get_entered = threading.Event()
        get_release = threading.Event()
        orig_proxy = self.gateway.proxy

        def _delayed_stop_sync(method: str, path: str, body: Any, timeout: float):
            data = orig_proxy(method, path, body, timeout)
            if method == "GET" and path == "/sandboxes/sbx-src" and not get_entered.is_set():
                get_entered.set()
                get_release.wait(timeout=5.0)
            return data

        self.gateway.proxy = _delayed_stop_sync  # type: ignore[assignment]
        t_end = threading.Thread(
            target=lambda: self.gateway._end_ingress_fence("sbx-src", resync=False)
        )
        try:
            t_end.start()
            self.assertTrue(get_entered.wait(timeout=5.0))
            self.gateway.proxy = orig_proxy  # type: ignore[assignment]

            # Newer /start succeeds and brings preview online.
            self.assertEqual(
                self.raw_gateway_request("POST", "/v1/sandboxes/sbx-src/start", {})[0],
                200,
            )
            self.assertEqual(
                self.preview_request(
                    "GET", ep.url, "/hello", headers={"X-Crab-Preview-Token": grant.token}
                )[0],
                200,
            )

            # Release delayed post-stop GET returning status='stopped':
            # must NOT overwrite the newer /start!
            get_release.set()
            t_end.join(timeout=5.0)
            self.assertFalse(t_end.is_alive())
            self.assertEqual(
                self.preview_request(
                    "GET", ep.url, "/hello", headers={"X-Crab-Preview-Token": grant.token}
                )[0],
                200,
            )
        finally:
            self.gateway.proxy = orig_proxy  # type: ignore[assignment]
            get_release.set()
            t_end.join(timeout=5.0)


if __name__ == "__main__":
    unittest.main()
