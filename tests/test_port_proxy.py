"""Tests for S4 port exposure: PortForwarder, PortManager, gateway routes.

Validates:
- PortForwarder bidirectional TCP relay via a local echo server
- PortManager allocation, release, and port-range exhaustion
- Gateway HTTP routes: POST/GET/DELETE /v1/sandboxes/{id}/ports
- Kill cascade releases ports
- Tenant quota enforcement (max 10 ports)
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from crab.daemon.transport import DaemonClient, serve_unix_socket
from crab.gateway.ports import PortForwarder, PortManager
from crab.gateway.server import GatewayServer
from crab.models import PortAllocation


# ---------------------------------------------------------------------------
# Echo server — simulates a service running inside the sandbox.
# ---------------------------------------------------------------------------


def _start_echo_server(host: str = "127.0.0.1", port: int = 0) -> tuple[socket.socket, int]:
    """Start a TCP echo server; returns (server_socket, bound_port)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(5)
    sock.settimeout(5.0)
    bound_port = sock.getsockname()[1]

    def _serve():
        while True:
            try:
                client, _ = sock.accept()
            except (socket.timeout, OSError):
                break
            threading.Thread(target=_echo_client, args=(client,), daemon=True).start()

    def _echo_client(client: socket.socket):
        try:
            while True:
                data = client.recv(4096)
                if not data:
                    break
                client.sendall(data)
        except OSError:
            pass
        finally:
            client.close()

    threading.Thread(target=_serve, daemon=True).start()
    return sock, bound_port


# ---------------------------------------------------------------------------
# PortForwarder tests
# ---------------------------------------------------------------------------


class PortForwarderTests(unittest.TestCase):
    def test_bidirectional_relay(self) -> None:
        echo_sock, echo_port = _start_echo_server()
        self.addCleanup(echo_sock.close)

        fwd = PortForwarder(0, "127.0.0.1", echo_port)
        # Bind to a random port
        fwd.host_port = _find_free_port()
        fwd.start()
        self.addCleanup(fwd.stop)
        time.sleep(0.1)

        # Connect through the forwarder
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client.settimeout(5.0)
        client.connect(("127.0.0.1", fwd.host_port))
        client.sendall(b"hello world")
        reply = client.recv(1024)
        client.close()
        self.assertEqual(reply, b"hello world")

    def test_multiple_connections(self) -> None:
        echo_sock, echo_port = _start_echo_server()
        self.addCleanup(echo_sock.close)

        fwd = PortForwarder(_find_free_port(), "127.0.0.1", echo_port)
        fwd.start()
        self.addCleanup(fwd.stop)
        time.sleep(0.1)

        results = []
        for i in range(3):
            client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            client.settimeout(5.0)
            client.connect(("127.0.0.1", fwd.host_port))
            msg = f"msg-{i}".encode()
            client.sendall(msg)
            results.append(client.recv(1024))
            client.close()

        for i, r in enumerate(results):
            self.assertEqual(r, f"msg-{i}".encode())

    def test_stop_closes_connections(self) -> None:
        echo_sock, echo_port = _start_echo_server()
        self.addCleanup(echo_sock.close)

        fwd = PortForwarder(_find_free_port(), "127.0.0.1", echo_port)
        fwd.start()
        time.sleep(0.1)
        fwd.stop()

        # After stop, connecting should fail
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client.settimeout(1.0)
        with self.assertRaises(OSError):
            client.connect(("127.0.0.1", fwd.host_port))
        client.close()

    def test_suspend_retains_listener_severs_active_connections_and_retargets(self) -> None:
        echo1, echo1_port = _start_echo_server()
        self.addCleanup(echo1.close)

        fwd = PortForwarder(_find_free_port(), "127.0.0.1", echo1_port, bind_host="127.0.0.1")
        fwd.start()
        self.addCleanup(fwd.stop)

        # Open an active connection and confirm relay works.
        active = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        active.settimeout(2.0)
        active.connect(("127.0.0.1", fwd.host_port))
        active.sendall(b"before-suspend")
        self.assertEqual(active.recv(1024), b"before-suspend")

        # Suspend: existing connection is severed promptly, listener remains bound.
        fwd.suspend()
        self.assertTrue(fwd.suspended)
        try:
            data = active.recv(1024)
            self.assertEqual(data, b"")
        except (ConnectionResetError, BrokenPipeError, OSError):
            pass
        finally:
            active.close()

        # Listener must still hold host_port (preventing port theft).
        probe_bind = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with self.assertRaises(OSError):
                probe_bind.bind(("127.0.0.1", fwd.host_port))
        finally:
            probe_bind.close()

        # New client connection during suspend is immediately closed (no forwarding).
        blocked = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        blocked.settimeout(2.0)
        try:
            blocked.connect(("127.0.0.1", fwd.host_port))
            blocked.sendall(b"should-not-echo")
            reply = blocked.recv(1024)
            self.assertEqual(reply, b"")
        except (ConnectionResetError, BrokenPipeError, OSError):
            pass
        finally:
            blocked.close()

        # Activate restores forwarding on the exact same host_port.
        fwd.activate("127.0.0.1")
        self.assertFalse(fwd.suspended)
        resumed = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        resumed.settimeout(2.0)
        resumed.connect(("127.0.0.1", fwd.host_port))
        resumed.sendall(b"after-activate")
        self.assertEqual(resumed.recv(1024), b"after-activate")
        resumed.close()

    def test_hard_revocation_barrier_interrupts_stalled_connect_immediately(self) -> None:
        import errno
        from unittest.mock import patch

        # Create a socketpair whose write end has a full kernel buffer so
        # select([], [w], []) never becomes writable until cancelled.
        sp_r, sp_w = socket.socketpair()
        self.addCleanup(sp_r.close)
        self.addCleanup(sp_w.close)
        sp_w.setblocking(False)
        try:
            while True:
                sp_w.send(b"x" * 65536)
        except BlockingIOError:
            pass

        dial_started = threading.Event()

        class _StalledSocket:
            def setblocking(self, flag: bool) -> None:
                pass

            def connect_ex(self, addr: Any) -> int:
                dial_started.set()
                return errno.EINPROGRESS

            def fileno(self) -> int:
                return sp_w.fileno()

            def close(self) -> None:
                pass

        fwd = PortForwarder(
            _find_free_port(),
            "10.250.0.99",
            8080,
            bind_host="127.0.0.1",
            connect_timeout=10.0,
        )
        fwd.start()
        self.addCleanup(fwd.stop)

        real_socket = socket.socket

        def fake_socket(family=socket.AF_INET, type=socket.SOCK_STREAM, *args, **kwargs):
            if family == socket.AF_INET and type == socket.SOCK_STREAM:
                return _StalledSocket()
            return real_socket(family, type, *args, **kwargs)

        client = real_socket(socket.AF_INET, socket.SOCK_STREAM)
        client.settimeout(2.0)
        self.addCleanup(client.close)

        with patch("crab.gateway.ports.socket.socket", side_effect=fake_socket):
            client.connect(("127.0.0.1", fwd.host_port))
            self.assertTrue(dial_started.wait(timeout=2.0), "upstream dial did not start")
            t0 = time.monotonic()
            fwd.stop()
            elapsed = time.monotonic() - t0

        self.assertLess(
            elapsed,
            1.5,
            f"stop() must abort stalled 10s upstream dial immediately, took {elapsed:.2f}s",
        )


# ---------------------------------------------------------------------------
# PortManager tests
# ---------------------------------------------------------------------------


class PortManagerTests(unittest.TestCase):
    def test_allocate_and_release(self) -> None:
        echo_sock, echo_port = _start_echo_server()
        self.addCleanup(echo_sock.close)

        mgr = PortManager(port_range=(31000, 31020))
        self.addCleanup(mgr.shutdown)

        host_port = mgr.allocate("sbx-1", "127.0.0.1", echo_port)
        self.assertGreaterEqual(host_port, 31000)
        self.assertLessEqual(host_port, 31020)

        # Verify forwarding works
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client.settimeout(5.0)
        client.connect(("127.0.0.1", host_port))
        client.sendall(b"test")
        self.assertEqual(client.recv(1024), b"test")
        client.close()

        mgr.release(host_port)

    def test_port_range_exhaustion(self) -> None:
        echo_sock, echo_port = _start_echo_server()
        self.addCleanup(echo_sock.close)

        # Very small range
        mgr = PortManager(port_range=(31050, 31052))
        self.addCleanup(mgr.shutdown)

        ports = []
        for _ in range(3):
            ports.append(mgr.allocate("sbx-1", "127.0.0.1", echo_port))

        with self.assertRaises(RuntimeError):
            mgr.allocate("sbx-1", "127.0.0.1", echo_port)

        # Release one and allocate again
        mgr.release(ports[0])
        new_port = mgr.allocate("sbx-1", "127.0.0.1", echo_port)
        self.assertEqual(new_port, ports[0])


# ---------------------------------------------------------------------------
# Stub daemon for gateway tests
# ---------------------------------------------------------------------------


def _build_port_test_handler(state: dict[str, Any]):
    """Minimal daemon stub supporting sandbox describe (with guest_ip)."""

    class Handler:
        pass

    from http.server import BaseHTTPRequestHandler

    class StubHandler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/healthz":
                self._json(200, {"ok": True})
            elif path == "/info":
                self._json(200, {"ok": True, "pid": state.get("pid", 9999)})
            elif path == "/sandboxes":
                self._json(200, {"ok": True, "sandboxes": state.get("sandboxes", [])})
            elif path.startswith("/sandboxes/") and path.count("/") == 2:
                sid = path.split("/")[2]
                self._json(200, {
                    "ok": True,
                    "description": {
                        "sandbox_id": sid,
                        "runtime_name": "fake",
                        "status": "running",
                        "metadata": {
                            "guest_ip": state.get("guest_ip", "10.250.0.2"),
                            "network_mode": state.get("network_mode", "isolated"),
                            "network_namespace_path": state.get(
                                "network_namespace_path", "/var/run/netns/ts-test"
                            ),
                        },
                    },
                    "runtime_state": None,
                })
            else:
                self._json(404, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:
            self._json(200, {"ok": True})

        def do_DELETE(self) -> None:
            path = self.path.split("?", 1)[0]
            if "/sandboxes/" in path:
                self._json(200, {"ok": True})
            else:
                self._json(404, {"ok": False})

        def _json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return StubHandler


class GatewayPortTestBase(unittest.TestCase):
    """Base: stub daemon + gateway with port management."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.daemon_socket = self.base / "daemon.sock"
        self.state: dict[str, Any] = {
            "pid": 1000,
            "guest_ip": "127.0.0.1",
            "network_mode": "isolated",
            "network_namespace_path": "/var/run/netns/ts-test",
            "sandboxes": [
                {
                    "sandbox_id": "sbx-1",
                    "metadata": {
                        "guest_ip": "127.0.0.1",
                        "network_mode": "isolated",
                        "network_namespace_path": "/var/run/netns/ts-test",
                    },
                }
            ],
        }
        self._start_stub_daemon()
        self._start_gateway()

    def _start_stub_daemon(self) -> None:
        handler = _build_port_test_handler(self.state)
        self.daemon_server = serve_unix_socket(self.daemon_socket, handler)
        thread = threading.Thread(target=self.daemon_server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self._stop_daemon)

    def _stop_daemon(self) -> None:
        if self.daemon_server:
            self.daemon_server.shutdown()
            self.daemon_server.server_close()

    def _start_gateway(self) -> None:
        self.gateway = GatewayServer(
            data_dir=self.base / "gw",
            daemon_socket=self.daemon_socket,
            host="127.0.0.1",
            port=0,
            admin_socket_path=self.base / "admin.sock",
        )
        self.gateway.start()
        self.addCleanup(self.gateway.stop)
        # Register the sandbox in the registry
        self.admin = DaemonClient(self.base / "admin.sock")
        tenant = self.admin.post_json("/admin/tenants", {"name": "test"})["tenant"]
        self.tenant_id = tenant["id"]
        key_resp = self.admin.post_json("/admin/keys", {"tenant_id": self.tenant_id})
        self.api_key = key_resp["api_key"]
        # Register sandbox sbx-1
        self.gateway.registry.register_sandbox(self.tenant_id, "sbx-1")

    def _start_echo_for_guest(self) -> int:
        """Start echo server to act as guest service; returns port."""
        sock, port = _start_echo_server()
        self.addCleanup(sock.close)
        self.state["guest_ip"] = "127.0.0.1"
        return port

    def request(
        self, method: str, path: str, body: dict | None = None
    ) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", self.gateway.port, timeout=10)
        headers: dict[str, str] = {"Authorization": f"Bearer {self.api_key}"}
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
# Gateway route tests
# ---------------------------------------------------------------------------


class GatewayPortRouteTests(GatewayPortTestBase):
    def test_expose_port_uses_guest_ip_from_daemon_description(self) -> None:
        self.state["guest_ip"] = "10.250.99.7"
        captured: dict[str, object] = {}
        original_allocate = self.gateway.port_manager.allocate

        def capture_allocate(
            sandbox_id: str, guest_ip: str, guest_port: int, **_: Any
        ) -> int:
            captured.update(
                sandbox_id=sandbox_id,
                guest_ip=guest_ip,
                guest_port=guest_port,
            )
            return _find_free_port()

        self.gateway.port_manager.allocate = capture_allocate
        self.addCleanup(
            setattr, self.gateway.port_manager, "allocate", original_allocate
        )

        status, _ = self.request(
            "POST", "/v1/sandboxes/sbx-1/ports", {"port": 8080}
        )

        self.assertEqual(status, 200)
        self.assertEqual(captured["sandbox_id"], "sbx-1")
        self.assertEqual(captured["guest_ip"], "10.250.99.7")
        self.assertEqual(captured["guest_port"], 8080)

    def test_expose_port_rejects_host_network_without_allocating(self) -> None:
        self.state["network_mode"] = "host"
        self.state["network_namespace_path"] = None
        original_allocate = self.gateway.port_manager.allocate
        called = False

        def capture_allocate(*args: Any, **kwargs: Any) -> int:
            nonlocal called
            called = True
            return original_allocate(*args, **kwargs)

        self.gateway.port_manager.allocate = capture_allocate
        self.addCleanup(
            setattr, self.gateway.port_manager, "allocate", original_allocate
        )

        status, body = self.request(
            "POST", "/v1/sandboxes/sbx-1/ports", {"port": 8080}
        )

        self.assertEqual(status, 400)
        self.assertIn("isolated network namespace", body["error"])
        self.assertFalse(called)
        self.assertEqual(self.gateway.registry.list_ports("sbx-1"), [])

    def test_expose_port_rejects_isolated_metadata_without_guest_ip(self) -> None:
        self.state["guest_ip"] = None

        status, body = self.request(
            "POST", "/v1/sandboxes/sbx-1/ports", {"port": 8080}
        )

        self.assertEqual(status, 400)
        self.assertIn("has no guest_ip", body["error"])
        self.assertEqual(self.gateway.registry.list_ports("sbx-1"), [])

    def test_expose_port(self) -> None:
        guest_port = self._start_echo_for_guest()
        status, body = self.request("POST", "/v1/sandboxes/sbx-1/ports", {"port": guest_port})
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertIn("host_port", body)
        self.assertEqual(body["guest_port"], guest_port)
        self.assertIn("tcp://", body["url"])

        # Verify actual forwarding works
        hp = body["host_port"]
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client.settimeout(5.0)
        client.connect(("127.0.0.1", hp))
        client.sendall(b"via gateway")
        reply = client.recv(1024)
        client.close()
        self.assertEqual(reply, b"via gateway")

    def test_list_ports(self) -> None:
        guest_port = self._start_echo_for_guest()
        self.request("POST", "/v1/sandboxes/sbx-1/ports", {"port": guest_port})
        status, body = self.request("GET", "/v1/sandboxes/sbx-1/ports")
        self.assertEqual(status, 200)
        self.assertEqual(len(body["ports"]), 1)
        self.assertEqual(body["ports"][0]["guest_port"], guest_port)

    def test_release_port(self) -> None:
        guest_port = self._start_echo_for_guest()
        _, alloc = self.request("POST", "/v1/sandboxes/sbx-1/ports", {"port": guest_port})
        host_port = alloc["host_port"]

        status, body = self.request("DELETE", f"/v1/sandboxes/sbx-1/ports/{guest_port}")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])

        # Port should be freed — connection should fail
        time.sleep(0.2)
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client.settimeout(1.0)
        with self.assertRaises(OSError):
            client.connect(("127.0.0.1", host_port))
        client.close()

    def test_kill_cascade_releases_ports(self) -> None:
        guest_port = self._start_echo_for_guest()
        _, alloc = self.request("POST", "/v1/sandboxes/sbx-1/ports", {"port": guest_port})
        host_port = alloc["host_port"]

        # Kill the sandbox
        status, _ = self.request("DELETE", "/v1/sandboxes/sbx-1")
        self.assertEqual(status, 200)

        # Port should be released
        time.sleep(0.2)
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client.settimeout(1.0)
        with self.assertRaises(OSError):
            client.connect(("127.0.0.1", host_port))
        client.close()

    def test_unknown_sandbox_404(self) -> None:
        status, body = self.request("POST", "/v1/sandboxes/sbx-unknown/ports", {"port": 8080})
        self.assertEqual(status, 404)

    def test_no_auth_401(self) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", self.gateway.port, timeout=5)
        conn.request("POST", "/v1/sandboxes/sbx-1/ports",
                     json.dumps({"port": 8080}).encode(),
                     {"Content-Type": "application/json"})
        resp = conn.getresponse()
        self.assertEqual(resp.status, 401)
        conn.close()

    def test_quota_exceeded(self) -> None:
        guest_port = self._start_echo_for_guest()
        # Allocate 10 ports (the max)
        for i in range(10):
            status, _ = self.request("POST", "/v1/sandboxes/sbx-1/ports", {"port": guest_port + i})
            self.assertEqual(status, 200, f"allocation {i} failed")
        # 11th should fail
        status, body = self.request("POST", "/v1/sandboxes/sbx-1/ports", {"port": guest_port + 10})
        self.assertEqual(status, 409)
        self.assertEqual(body["error_type"], "quota_exceeded")

    def test_missing_port_field_400(self) -> None:
        status, body = self.request("POST", "/v1/sandboxes/sbx-1/ports", {})
        self.assertEqual(status, 400)

    def test_expose_port_is_idempotent_no_duplicate_forwarder_or_quota(self) -> None:
        guest_port = self._start_echo_for_guest()
        s1, b1 = self.request("POST", "/v1/sandboxes/sbx-1/ports", {"port": guest_port})
        s2, b2 = self.request("POST", "/v1/sandboxes/sbx-1/ports", {"port": guest_port})
        self.assertEqual(s1, 200)
        self.assertEqual(s2, 200)
        self.assertEqual(b1["host_port"], b2["host_port"])
        self.assertEqual(b1["url"], b2["url"])
        self.assertEqual(self.gateway.registry.count_tenant_ports(self.tenant_id), 1)
        self.assertEqual(len(self.gateway.port_manager._forwarders), 1)

    def test_list_ports_includes_url(self) -> None:
        guest_port = self._start_echo_for_guest()
        _, alloc = self.request("POST", "/v1/sandboxes/sbx-1/ports", {"port": guest_port})
        status, body = self.request("GET", "/v1/sandboxes/sbx-1/ports")
        self.assertEqual(status, 200)
        self.assertEqual(len(body["ports"]), 1)
        self.assertEqual(body["ports"][0]["url"], alloc["url"])
        self.assertNotIn("unknown", body["ports"][0]["url"])

    def test_public_port_url_prefers_advertise_host_then_host_header_never_wildcard(self) -> None:
        gw_wild = GatewayServer(
            data_dir=self.base / "gw_wild",
            daemon_socket=self.daemon_socket,
            host="0.0.0.0",
            port=0,
            admin_socket_path=self.base / "admin_wild.sock",
        )
        gw_wild.start()
        self.addCleanup(gw_wild.stop)
        self.assertEqual(
            gw_wild.public_port_url(30123, "198.51.100.10:8900"),
            "tcp://198.51.100.10:30123",
        )
        self.assertEqual(
            gw_wild.public_port_url(30123, "0.0.0.0:8900"),
            "tcp://127.0.0.1:30123",
        )
        self.assertEqual(
            gw_wild.public_port_url(30123, None),
            "tcp://127.0.0.1:30123",
        )

        gw_adv = GatewayServer(
            data_dir=self.base / "gw_adv",
            daemon_socket=self.daemon_socket,
            host="0.0.0.0",
            port=0,
            admin_socket_path=self.base / "admin_adv.sock",
            advertise_host="gw.example.com",
        )
        gw_adv.start()
        self.addCleanup(gw_adv.stop)
        self.assertEqual(
            gw_adv.public_port_url(30123, "198.51.100.10:8900"),
            "tcp://gw.example.com:30123",
        )

    def test_cloud_sandbox_get_host_and_ports_list_contract(self) -> None:
        from crab.engine import Engine
        from crab.sandbox import Sandbox

        guest_port = self._start_echo_for_guest()
        engine = Engine.connect(
            url=f"http://127.0.0.1:{self.gateway.port}",
            api_key=self.api_key,
            timeout_seconds=10.0,
        )
        sbx = Sandbox.connect("sbx-1", engine=engine)

        # Unexposed port must raise RuntimeError explicitly (never silently return 127.0.0.1).
        with self.assertRaisesRegex(RuntimeError, "sandbox.ports.expose"):
            sbx.get_host(guest_port)

        alloc = sbx.ports.expose(guest_port)
        self.assertEqual(alloc.url, f"tcp://127.0.0.1:{alloc.host_port}")

        listed = sbx.ports.list()
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0].url, alloc.url)
        self.assertEqual(sbx.get_host(guest_port), f"http://127.0.0.1:{alloc.host_port}")


class GatewayPortLifecycleFencingTests(unittest.TestCase):
    """Lifecycle fencing across pause/resume, stop/start, idle reclaim,
    restore, fork promotion, and network lease release."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.daemon_socket = self.base / "daemon.sock"
        self.echo_sock, self.echo_port = _start_echo_server()
        self.addCleanup(self.echo_sock.close)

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
        }
        self.active_txn: dict[str, dict[str, Any] | None] = {"sbx-src": None}
        self.lease_delete_conflict = False
        self.checkpoint_stop_failed = False
        self.checkpoint_failed = False
        self.ckpt_stop_entered: threading.Event | None = None
        self.ckpt_stop_release: threading.Event | None = None
        self.stop_entered: threading.Event | None = None
        self.stop_release: threading.Event | None = None
        self._start_stub_daemon()
        self._start_gateway()

    def _start_stub_daemon(self) -> None:
        from http.server import BaseHTTPRequestHandler

        outer = self

        class StatefulDaemonHandler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def _read_body(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0:
                    return {}
                return json.loads(self.rfile.read(length))

            def _json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path == "/healthz":
                    self._json(200, {"ok": True})
                elif path == "/info":
                    self._json(200, {"ok": True, "pid": 4242})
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

            def do_POST(self) -> None:
                path = self.path.split("?", 1)[0]
                body = self._read_body()
                parts = [p for p in path.split("/") if p]
                if len(parts) >= 3 and parts[0] == "sandboxes":
                    sid = parts[1]
                    action = parts[2]
                    row = outer.sandboxes.get(sid)
                    if row is None:
                        self._json(404, {"ok": False, "error": "not found"})
                        return
                    if action == "pause":
                        row["status"] = "paused"
                    elif action == "stop":
                        if outer.stop_entered is not None:
                            outer.stop_entered.set()
                        if outer.stop_release is not None:
                            outer.stop_release.wait(timeout=5.0)
                        row["status"] = "stopped"
                    elif action == "checkpoint-stop":
                        if outer.ckpt_stop_entered is not None:
                            outer.ckpt_stop_entered.set()
                        if outer.ckpt_stop_release is not None:
                            outer.ckpt_stop_release.wait(timeout=5.0)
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
                        if outer.checkpoint_failed:
                            self._json(
                                200,
                                {
                                    "ok": False,
                                    "sandbox_id": sid,
                                    "checkpoint_id": "ckpt-failed",
                                    "status": "failed",
                                },
                            )
                            return
                        if body.get("leave_running", True) is False:
                            row["status"] = "stopped"
                    elif action == "checkpoints" and len(parts) == 5 and parts[4] == "restore":
                        row["status"] = "running"
                        row["metadata"]["guest_ip"] = "127.0.0.1"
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

            def do_DELETE(self) -> None:
                path = self.path.split("?", 1)[0]
                parts = [p for p in path.split("/") if p]
                if len(parts) == 4 and parts[0] == "sandboxes" and parts[2:] == ["network", "lease"]:
                    sid = parts[1]
                    if outer.lease_delete_conflict:
                        self._json(
                            409,
                            {
                                "ok": False,
                                "error": "cannot release active lease",
                                "error_type": "lease_in_use",
                            },
                        )
                        return
                    row = outer.sandboxes.get(sid)
                    if row is not None:
                        row["metadata"].pop("guest_ip", None)
                        row["metadata"].pop("network_namespace_path", None)
                        row["metadata"]["network_mode"] = "host"
                    self._json(200, {"ok": True, "released": True})
                    return
                self._json(200, {"ok": True})

        self.daemon_server = serve_unix_socket(self.daemon_socket, StatefulDaemonHandler)
        thread = threading.Thread(target=self.daemon_server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self._stop_daemon)

    def _stop_daemon(self) -> None:
        if self.daemon_server:
            self.daemon_server.shutdown()
            self.daemon_server.server_close()

    def _start_gateway(self) -> None:
        self.gateway = GatewayServer(
            data_dir=self.base / "gw",
            daemon_socket=self.daemon_socket,
            host="127.0.0.1",
            port=0,
            admin_socket_path=self.base / "admin.sock",
        )
        self.gateway.start()
        self.addCleanup(self.gateway.stop)
        admin = DaemonClient(self.base / "admin.sock")
        tenant = admin.post_json("/admin/tenants", {"name": "fence-tenant"})["tenant"]
        self.tenant_id = tenant["id"]
        self.api_key = admin.post_json("/admin/keys", {"tenant_id": self.tenant_id})["api_key"]
        self.gateway.registry.register_sandbox(self.tenant_id, "sbx-src")
        self.gateway.registry.register_sandbox(self.tenant_id, "sbx-fork")

    def request(
        self, method: str, path: str, body: dict | None = None
    ) -> tuple[int, dict[str, Any]]:
        conn = http.client.HTTPConnection("127.0.0.1", self.gateway.port, timeout=10)
        headers: dict[str, str] = {"Authorization": f"Bearer {self.api_key}"}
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

    def _assert_echo_works(self, host_port: int, payload: bytes = b"ping") -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(2.0)
        try:
            sock.connect(("127.0.0.1", host_port))
            sock.sendall(payload)
            self.assertEqual(sock.recv(1024), payload)
        finally:
            sock.close()

    def _assert_port_fenced_closed(self, host_port: int) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(2.0)
        try:
            sock.connect(("127.0.0.1", host_port))
            sock.sendall(b"blocked")
            data = sock.recv(1024)
            self.assertEqual(data, b"")
        except (ConnectionResetError, BrokenPipeError, OSError):
            pass
        finally:
            sock.close()

    def test_pause_resume_stop_start_and_idle_reclaim_fence_ports(self) -> None:
        status, alloc = self.request(
            "POST", "/v1/sandboxes/sbx-src/ports", {"port": self.echo_port}
        )
        self.assertEqual(status, 200)
        hp = alloc["host_port"]
        self._assert_echo_works(hp, b"live-1")

        # Pause suspends forwarding while retaining host_port
        self.assertEqual(self.request("POST", "/v1/sandboxes/sbx-src/pause")[0], 200)
        fwd = self.gateway.port_manager.get_forwarder(hp)
        self.assertIsNotNone(fwd)
        assert fwd is not None
        self.assertTrue(fwd.suspended)
        self._assert_port_fenced_closed(hp)

        # Resume reactivates forwarding on the exact same host_port
        self.assertEqual(self.request("POST", "/v1/sandboxes/sbx-src/resume")[0], 200)
        self.assertFalse(fwd.suspended)
        self._assert_echo_works(hp, b"live-2")

        # Stop suspends; Start reactivates
        self.assertEqual(self.request("POST", "/v1/sandboxes/sbx-src/stop")[0], 200)
        self.assertTrue(fwd.suspended)
        self.assertEqual(self.request("POST", "/v1/sandboxes/sbx-src/start")[0], 200)
        self.assertFalse(fwd.suspended)

        # Checkpoint with leave_running=False suspends
        self.assertEqual(
            self.request(
                "POST", "/v1/sandboxes/sbx-src/checkpoints", {"leave_running": False}
            )[0],
            200,
        )
        self.assertTrue(fwd.suspended)

        # Restore reactivates
        self.assertEqual(
            self.request("POST", "/v1/sandboxes/sbx-src/checkpoints/ckpt-1/restore")[0],
            200,
        )
        self.assertFalse(fwd.suspended)

        # Idle reclaim pause fences forwarder too
        self.gateway._apply_idle_action("sbx-src", "pause")
        self.assertTrue(fwd.suspended)

    def test_promotion_retargets_source_and_revokes_fork_ports(self) -> None:
        _, src_alloc = self.request(
            "POST", "/v1/sandboxes/sbx-src/ports", {"port": self.echo_port}
        )
        _, fork_alloc = self.request(
            "POST", "/v1/sandboxes/sbx-fork/ports", {"port": self.echo_port}
        )
        src_hp = src_alloc["host_port"]
        fork_hp = fork_alloc["host_port"]

        # Promote sbx-fork into sbx-src via processes/merge
        status, _ = self.request(
            "POST",
            "/v1/sandboxes/sbx-src/processes/merge",
            {"fork_sandbox_id": "sbx-fork", "strategy": "promote"},
        )
        self.assertEqual(status, 200)

        # Source forwarder keeps its host_port and retargets to fork's transferred guest_ip
        src_fwd = self.gateway.port_manager.get_forwarder(src_hp)
        self.assertIsNotNone(src_fwd)
        assert src_fwd is not None
        self.assertEqual(src_fwd.guest_ip, "127.0.0.2")
        self.assertFalse(src_fwd.suspended)

        # Fork's port allocation & forwarder must be completely revoked
        self.assertEqual(self.gateway.registry.list_ports("sbx-fork"), [])
        self.assertIsNone(self.gateway.port_manager.get_forwarder(fork_hp))

    def test_txn_commit_promotion_retargets_source_and_revokes_fork_ports(self) -> None:
        self.active_txn["sbx-src"] = {
            "txn_id": "txn-1",
            "sandbox_id": "sbx-src",
            "fork_sandbox_id": "sbx-fork",
        }
        _, src_alloc = self.request(
            "POST", "/v1/sandboxes/sbx-src/ports", {"port": self.echo_port}
        )
        _, fork_alloc = self.request(
            "POST", "/v1/sandboxes/sbx-fork/ports", {"port": self.echo_port}
        )

        status, _ = self.request("POST", "/v1/sandboxes/sbx-src/txn/txn-1/commit", {})
        self.assertEqual(status, 200)

        src_fwd = self.gateway.port_manager.get_forwarder(src_alloc["host_port"])
        self.assertIsNotNone(src_fwd)
        assert src_fwd is not None
        self.assertEqual(src_fwd.guest_ip, "127.0.0.2")
        self.assertEqual(self.gateway.registry.list_ports("sbx-fork"), [])
        self.assertIsNone(self.gateway.port_manager.get_forwarder(fork_alloc["host_port"]))

    def test_delete_network_lease_conflict_recovers_and_success_releases_ports(self) -> None:
        _, alloc = self.request(
            "POST", "/v1/sandboxes/sbx-src/ports", {"port": self.echo_port}
        )
        hp = alloc["host_port"]
        fwd = self.gateway.port_manager.get_forwarder(hp)
        self.assertIsNotNone(fwd)
        assert fwd is not None

        # Daemon refuses with 409 (running container): forwarder recovers to active
        self.lease_delete_conflict = True
        status, _ = self.request("DELETE", "/v1/sandboxes/sbx-src/network/lease")
        self.assertEqual(status, 409)
        self.assertFalse(fwd.suspended)
        self._assert_echo_works(hp, b"still-alive")

        # Daemon accepts lease release (stopped container): ports completely revoked
        self.lease_delete_conflict = False
        status, _ = self.request("DELETE", "/v1/sandboxes/sbx-src/network/lease")
        self.assertEqual(status, 200)
        self.assertEqual(self.gateway.registry.list_ports("sbx-src"), [])
        self.assertIsNone(self.gateway.port_manager.get_forwarder(hp))

    def test_failed_checkpoint_stop_and_stop_checkpoint_restore_l4_ingress(self) -> None:
        _, alloc = self.request(
            "POST", "/v1/sandboxes/sbx-src/ports", {"port": self.echo_port}
        )
        hp = alloc["host_port"]
        fwd = self.gateway.port_manager.get_forwarder(hp)
        self.assertIsNotNone(fwd)
        assert fwd is not None
        self.assertFalse(fwd.suspended)

        # Failed /checkpoint-stop returns HTTP 200 with ok=False, stopped=False:
        # sandbox stayed running so gateway must unsuspend the L4 forwarder.
        self.checkpoint_stop_failed = True
        status, body = self.request("POST", "/v1/sandboxes/sbx-src/checkpoint-stop", {})
        self.assertEqual(status, 200)
        self.assertFalse(body["ok"])
        self.assertFalse(body["stopped"])
        self.assertFalse(fwd.suspended)
        self._assert_echo_works(hp, b"alive-after-failed-ckpt-stop")

        # Failed /checkpoints with leave_running=False returning HTTP 200 ok=False
        # must also resync and unsuspend when the sandbox is still running.
        self.checkpoint_failed = True
        status, body = self.request(
            "POST", "/v1/sandboxes/sbx-src/checkpoints", {"leave_running": False}
        )
        self.assertEqual(status, 200)
        self.assertFalse(body["ok"])
        self.assertFalse(fwd.suspended)
        self._assert_echo_works(hp, b"alive-after-failed-stop-ckpt")

        # Successful /checkpoint-stop keeps the L4 forwarder suspended.
        self.checkpoint_stop_failed = False
        status, body = self.request("POST", "/v1/sandboxes/sbx-src/checkpoint-stop", {})
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertTrue(body["stopped"])
        self.assertTrue(fwd.suspended)

    def test_failed_checkpoint_stop_does_not_undo_concurrent_stop_fence(self) -> None:
        _, alloc = self.request(
            "POST", "/v1/sandboxes/sbx-src/ports", {"port": self.echo_port}
        )
        hp = alloc["host_port"]
        fwd = self.gateway.port_manager.get_forwarder(hp)
        self.assertIsNotNone(fwd)
        assert fwd is not None
        self.assertFalse(fwd.suspended)

        self.checkpoint_stop_failed = True
        self.ckpt_stop_entered = threading.Event()
        self.ckpt_stop_release = threading.Event()
        self.stop_entered = threading.Event()
        self.stop_release = threading.Event()

        ckpt_result: list[tuple[int, dict[str, Any]]] = []
        stop_result: list[tuple[int, dict[str, Any]]] = []

        t_ckpt = threading.Thread(
            target=lambda: ckpt_result.append(
                self.request("POST", "/v1/sandboxes/sbx-src/checkpoint-stop", {})
            )
        )
        t_stop = threading.Thread(
            target=lambda: stop_result.append(
                self.request("POST", "/v1/sandboxes/sbx-src/stop", {})
            )
        )
        try:
            t_ckpt.start()
            self.assertTrue(self.ckpt_stop_entered.wait(timeout=5.0))

            # Concurrent /stop begins fencing while daemon still reports running.
            t_stop.start()
            self.assertTrue(self.stop_entered.wait(timeout=5.0))
            self.assertTrue(fwd.suspended)

            # Release failed /checkpoint-stop while /stop still owns its fence:
            # its recovery path must NOT reactivate the suspended forwarder.
            self.ckpt_stop_release.set()
            t_ckpt.join(timeout=5.0)
            self.assertFalse(t_ckpt.is_alive())
            self.assertEqual(ckpt_result[0][0], 200)
            self.assertFalse(ckpt_result[0][1]["stopped"])
            self.assertTrue(fwd.suspended)

            # Complete /stop: forwarder must remain suspended.
            self.stop_release.set()
            t_stop.join(timeout=5.0)
            self.assertFalse(t_stop.is_alive())
            self.assertEqual(stop_result[0][0], 200)
            self.assertEqual(self.sandboxes["sbx-src"]["status"], "stopped")
            self.assertTrue(fwd.suspended)
        finally:
            self.ckpt_stop_release.set()
            self.stop_release.set()
            t_ckpt.join(timeout=5.0)
            t_stop.join(timeout=5.0)

    def test_delayed_stop_retains_pending_resync_from_concurrent_start(self) -> None:
        _, alloc = self.request(
            "POST", "/v1/sandboxes/sbx-src/ports", {"port": self.echo_port}
        )
        hp = alloc["host_port"]
        fwd = self.gateway.port_manager.get_forwarder(hp)
        self.assertIsNotNone(fwd)
        assert fwd is not None

        self.stop_entered = threading.Event()
        self.stop_release = threading.Event()
        stop_result: list[tuple[int, dict[str, Any]]] = []

        t_stop = threading.Thread(
            target=lambda: stop_result.append(
                self.request("POST", "/v1/sandboxes/sbx-src/stop", {})
            )
        )
        try:
            t_stop.start()
            self.assertTrue(self.stop_entered.wait(timeout=5.0))
            self.assertTrue(fwd.suspended)

            # While /stop is still holding its fence, /start completes and marks
            # the sandbox running; its sync must queue pending_resync rather than
            # activating prematurely or getting dropped.
            self.sandboxes["sbx-src"]["status"] = "stopped"
            start_status, _ = self.request("POST", "/v1/sandboxes/sbx-src/start", {})
            self.assertEqual(start_status, 200)
            self.assertEqual(self.sandboxes["sbx-src"]["status"], "running")
            self.assertTrue(fwd.suspended)

            # Even if /stop's stub finishes after /start, simulate /stop response
            # returning while daemon state is running (delayed HTTP reply).
            orig_stop = self.sandboxes["sbx-src"]
            self.stop_release.set()
            t_stop.join(timeout=5.0)
            self.assertFalse(t_stop.is_alive())
            self.assertEqual(stop_result[0][0], 200)
            # Re-test with daemon already running when fence exits (delayed reply):
            self.gateway._begin_ingress_fence("sbx-src")
            orig_stop["status"] = "running"
            self.gateway._best_effort_sync_sandbox_ingress("sbx-src")
            self.assertTrue(fwd.suspended)
            self.gateway._end_ingress_fence("sbx-src", resync=False)
            self.assertFalse(fwd.suspended)
            self._assert_echo_works(hp, b"resynced-after-fence")
        finally:
            self.stop_release.set()
            t_stop.join(timeout=5.0)

    def test_periodic_reconcile_and_expose_respect_active_fence(self) -> None:
        _, alloc = self.request(
            "POST", "/v1/sandboxes/sbx-src/ports", {"port": self.echo_port}
        )
        hp = alloc["host_port"]
        fwd = self.gateway.port_manager.get_forwarder(hp)
        self.assertIsNotNone(fwd)
        assert fwd is not None

        self.gateway._begin_ingress_fence("sbx-src")
        try:
            self.assertTrue(fwd.suspended)
            # Periodic reconcile seeing daemon status='running' must not undo fence.
            self.gateway._periodic_reconcile()
            self.assertTrue(fwd.suspended)

            # Re-exposing the port during an active fence must keep it suspended.
            status, _ = self.request(
                "POST", "/v1/sandboxes/sbx-src/ports", {"port": self.echo_port}
            )
            self.assertEqual(status, 200)
            self.assertTrue(fwd.suspended)
        finally:
            self.gateway._end_ingress_fence("sbx-src", resync=False)

    def test_stale_sync_after_release_does_not_clobber_or_delete_new_port(self) -> None:
        _, alloc = self.request(
            "POST", "/v1/sandboxes/sbx-src/ports", {"port": self.echo_port}
        )
        old_hp = alloc["host_port"]
        self.assertIsNotNone(self.gateway.port_manager.get_forwarder(old_hp))

        get_entered = threading.Event()
        get_release = threading.Event()
        orig_proxy = self.gateway.proxy

        def _delayed_get(method: str, path: str, body: Any, timeout: float):
            if method == "GET" and path == "/sandboxes/sbx-src" and not get_entered.is_set():
                get_entered.set()
                get_release.wait(timeout=5.0)
                return {
                    "ok": True,
                    "description": {
                        "sandbox_id": "sbx-src",
                        "runtime_name": "fake",
                        "status": "running",
                        "metadata": {"network_mode": "host"},
                    },
                    "runtime_state": {
                        "sandbox_id": "sbx-src",
                        "runtime_name": "fake",
                        "status": "running",
                        "metadata": {"network_mode": "host"},
                    },
                }
            return orig_proxy(method, path, body, timeout)

        self.gateway.proxy = _delayed_get  # type: ignore[assignment]
        t_sync = threading.Thread(
            target=lambda: self.gateway.sync_sandbox_ingress("sbx-src")
        )
        try:
            t_sync.start()
            self.assertTrue(get_entered.wait(timeout=5.0))

            # Release old ingress, change guest_ip, and allocate a brand-new port.
            self.gateway.release_sandbox_ingress("sbx-src")
            self.sandboxes["sbx-src"]["metadata"]["guest_ip"] = "127.0.0.2"
            status, new_alloc = self.request(
                "POST", "/v1/sandboxes/sbx-src/ports", {"port": self.echo_port}
            )
            self.assertEqual(status, 200)
            new_hp = new_alloc["host_port"]

            # Release the stale sync returning invalid host-network metadata:
            # it must NOT delete the newly exposed port.
            get_release.set()
            t_sync.join(timeout=5.0)
            self.assertFalse(t_sync.is_alive())
            ports = self.gateway.registry.list_ports("sbx-src")
            self.assertEqual(len(ports), 1)
            self.assertEqual(ports[0]["host_port"], new_hp)
            alloc_row = self.gateway.registry.get_port_allocation("sbx-src", self.echo_port)
            self.assertIsNotNone(alloc_row)
            assert alloc_row is not None
            self.assertEqual(alloc_row["guest_ip"], "127.0.0.2")
            fwd = self.gateway.port_manager.get_forwarder(new_hp)
            self.assertIsNotNone(fwd)
            assert fwd is not None
            self.assertEqual(fwd.guest_ip, "127.0.0.2")
        finally:
            self.gateway.proxy = orig_proxy  # type: ignore[assignment]
            get_release.set()
            t_sync.join(timeout=5.0)

    def test_first_port_expose_during_stop_fence_stays_suspended(self) -> None:
        self.stop_entered = threading.Event()
        self.stop_release = threading.Event()
        stop_result: list[tuple[int, dict[str, Any]]] = []

        t_stop = threading.Thread(
            target=lambda: stop_result.append(
                self.request("POST", "/v1/sandboxes/sbx-src/stop", {})
            )
        )
        try:
            t_stop.start()
            self.assertTrue(self.stop_entered.wait(timeout=5.0))

            # First port ever exposed on sbx-src arrives while /stop is in flight.
            status, alloc = self.request(
                "POST", "/v1/sandboxes/sbx-src/ports", {"port": self.echo_port}
            )
            self.assertEqual(status, 200)
            fwd = self.gateway.port_manager.get_forwarder(alloc["host_port"])
            self.assertIsNotNone(fwd)
            assert fwd is not None
            self.assertTrue(fwd.suspended)

            self.stop_release.set()
            t_stop.join(timeout=5.0)
            self.assertFalse(t_stop.is_alive())
            self.assertEqual(stop_result[0][0], 200)
            self.assertEqual(self.sandboxes["sbx-src"]["status"], "stopped")
            self.assertTrue(fwd.suspended)
        finally:
            self.stop_release.set()
            t_stop.join(timeout=5.0)

    def test_releasing_other_port_during_resume_does_not_suppress_recovery(self) -> None:
        _, alloc1 = self.request(
            "POST", "/v1/sandboxes/sbx-src/ports", {"port": self.echo_port}
        )
        other_port = self.echo_port + 1 if self.echo_port < 65535 else self.echo_port - 1
        _, _alloc2 = self.request(
            "POST", "/v1/sandboxes/sbx-src/ports", {"port": other_port}
        )
        hp1 = alloc1["host_port"]
        fwd1 = self.gateway.port_manager.get_forwarder(hp1)
        self.assertIsNotNone(fwd1)
        assert fwd1 is not None

        self.assertEqual(
            self.request("POST", "/v1/sandboxes/sbx-src/pause", {})[0], 200
        )
        self.assertTrue(fwd1.suspended)

        get_entered = threading.Event()
        get_release = threading.Event()
        orig_proxy = self.gateway.proxy

        def _delayed_resume_get(method: str, path: str, body: Any, timeout: float):
            data = orig_proxy(method, path, body, timeout)
            if (
                method == "GET"
                and path == "/sandboxes/sbx-src"
                and not get_entered.is_set()
            ):
                get_entered.set()
                get_release.wait(timeout=5.0)
            return data

        self.gateway.proxy = _delayed_resume_get  # type: ignore[assignment]
        resume_res: list[tuple[int, dict[str, Any]]] = []
        t_resume = threading.Thread(
            target=lambda: resume_res.append(
                self.request("POST", "/v1/sandboxes/sbx-src/resume", {})
            )
        )
        try:
            t_resume.start()
            self.assertTrue(get_entered.wait(timeout=5.0))
            self.gateway.proxy = orig_proxy  # type: ignore[assignment]

            # Deleting an unrelated port mid-resume bumps the epoch; resume's
            # sync must retry cleanly and still activate the remaining port.
            del_status, _ = self.request(
                "DELETE", f"/v1/sandboxes/sbx-src/ports/{other_port}"
            )
            self.assertEqual(del_status, 200)

            get_release.set()
            t_resume.join(timeout=5.0)
            self.assertFalse(t_resume.is_alive())
            self.assertEqual(resume_res[0][0], 200)
            self.assertFalse(fwd1.suspended)
            self._assert_echo_works(hp1, b"recovered-after-other-port-delete")
        finally:
            self.gateway.proxy = orig_proxy  # type: ignore[assignment]
            get_release.set()
            t_resume.join(timeout=5.0)

    def test_stale_expose_port_across_pause_resume_resyncs_cleanly(self) -> None:
        get_entered = threading.Event()
        get_release = threading.Event()
        orig_proxy = self.gateway.proxy

        def _delayed_get(method: str, path: str, body: Any, timeout: float):
            data = orig_proxy(method, path, body, timeout)
            if (
                method == "GET"
                and path == "/sandboxes/sbx-src"
                and not get_entered.is_set()
            ):
                get_entered.set()
                get_release.wait(timeout=5.0)
            return data

        self.gateway.proxy = _delayed_get  # type: ignore[assignment]
        expose_res: list[tuple[int, dict[str, Any]]] = []
        t_expose = threading.Thread(
            target=lambda: expose_res.append(
                self.request(
                    "POST", "/v1/sandboxes/sbx-src/ports", {"port": self.echo_port}
                )
            )
        )
        try:
            t_expose.start()
            self.assertTrue(get_entered.wait(timeout=5.0))
            self.gateway.proxy = orig_proxy  # type: ignore[assignment]

            self.assertEqual(
                self.request("POST", "/v1/sandboxes/sbx-src/pause", {})[0], 200
            )
            self.assertEqual(
                self.request("POST", "/v1/sandboxes/sbx-src/resume", {})[0], 200
            )

            get_release.set()
            t_expose.join(timeout=5.0)
            self.assertFalse(t_expose.is_alive())
            self.assertEqual(expose_res[0][0], 200)
            hp = expose_res[0][1]["host_port"]
            self.assertEqual(
                self.gateway.port_manager.get_port_owner(hp), "sbx-src"
            )
            fwd = self.gateway.port_manager.get_forwarder(hp)
            self.assertIsNotNone(fwd)
            assert fwd is not None
            self.assertFalse(fwd.suspended)
            self._assert_echo_works(hp, b"stale-expose-resynced")
        finally:
            self.gateway.proxy = orig_proxy  # type: ignore[assignment]
            get_release.set()
            t_expose.join(timeout=5.0)


# ---------------------------------------------------------------------------
# Port rehydration tests (S5)
# ---------------------------------------------------------------------------


class PortRehydrationTests(unittest.TestCase):
    """Tests for S5 port rehydration at gateway restart."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.daemon_socket = self.base / "daemon.sock"
        self.state: dict[str, Any] = {
            "pid": 1000,
            "guest_ip": "127.0.0.1",
            "network_mode": "isolated",
            "network_namespace_path": "/var/run/netns/ts-test",
            "sandboxes": [
                {
                    "sandbox_id": "sbx-1",
                    "metadata": {
                        "guest_ip": "127.0.0.1",
                        "network_mode": "isolated",
                        "network_namespace_path": "/var/run/netns/ts-test",
                    },
                }
            ],
        }
        self._start_stub_daemon()
        # Start echo server that persists across gateway restarts
        self.echo_sock, self.echo_port = _start_echo_server()
        self.addCleanup(self.echo_sock.close)

    def _start_stub_daemon(self) -> None:
        handler = _build_port_test_handler(self.state)
        self.daemon_server = serve_unix_socket(self.daemon_socket, handler)
        thread = threading.Thread(target=self.daemon_server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self._stop_daemon)

    def _stop_daemon(self) -> None:
        if self.daemon_server:
            self.daemon_server.shutdown()
            self.daemon_server.server_close()

    def _make_gateway(self) -> GatewayServer:
        gw = GatewayServer(
            data_dir=self.base / "gw",
            daemon_socket=self.daemon_socket,
            host="127.0.0.1",
            port=0,
            admin_socket_path=self.base / "admin.sock",
        )
        gw.start()
        return gw

    def test_rehydrate_rebuilds_forwarder_after_restart(self) -> None:
        # First gateway: allocate a port
        gw1 = self._make_gateway()
        admin = DaemonClient(self.base / "admin.sock")
        tenant = admin.post_json("/admin/tenants", {"name": "t1"})["tenant"]
        gw1.registry.register_sandbox(tenant["id"], "sbx-1")
        host_port = gw1.port_manager.allocate("sbx-1", "127.0.0.1", self.echo_port)
        gw1.registry.allocate_port(
            "sbx-1", tenant["id"], self.echo_port, host_port, guest_ip="127.0.0.1"
        )
        # Verify forwarding works
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client.settimeout(5.0)
        client.connect(("127.0.0.1", host_port))
        client.sendall(b"before-restart")
        self.assertEqual(client.recv(1024), b"before-restart")
        client.close()
        # Stop gateway (simulates restart)
        gw1.stop()
        time.sleep(0.3)

        # Verify port is dead after stop
        dead = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        dead.settimeout(1.0)
        with self.assertRaises(OSError):
            dead.connect(("127.0.0.1", host_port))
        dead.close()

        # Second gateway: should rehydrate
        # Need to remove old admin socket
        admin_sock_path = self.base / "admin.sock"
        if admin_sock_path.exists():
            admin_sock_path.unlink()
        gw2 = self._make_gateway()
        self.addCleanup(gw2.stop)
        # Forwarder should be rebuilt — TCP should work
        time.sleep(0.2)
        client2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client2.settimeout(5.0)
        client2.connect(("127.0.0.1", host_port))
        client2.sendall(b"after-restart")
        self.assertEqual(client2.recv(1024), b"after-restart")
        client2.close()

    def test_lost_sandbox_allocation_cleaned_not_rebuilt(self) -> None:
        # First gateway: allocate a port, then mark sandbox lost
        gw1 = self._make_gateway()
        admin = DaemonClient(self.base / "admin.sock")
        tenant = admin.post_json("/admin/tenants", {"name": "t1"})["tenant"]
        gw1.registry.register_sandbox(tenant["id"], "sbx-1")
        host_port = gw1.port_manager.allocate("sbx-1", "127.0.0.1", self.echo_port)
        gw1.registry.allocate_port(
            "sbx-1", tenant["id"], self.echo_port, host_port, guest_ip="127.0.0.1"
        )
        # Mark sandbox lost (simulates daemon restart)
        gw1.registry.mark_missing_lost(set())  # all become lost
        gw1.stop()

        # Second gateway: should clean the DB row, not rebuild
        admin_sock_path = self.base / "admin.sock"
        if admin_sock_path.exists():
            admin_sock_path.unlink()
        # Remove sbx-1 from daemon listing so reconcile marks it lost again
        self.state["sandboxes"] = []
        gw2 = self._make_gateway()
        self.addCleanup(gw2.stop)
        # No port allocations should remain
        self.assertEqual(gw2.registry.list_ports("sbx-1"), [])
        # Forwarder should NOT be running
        dead = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        dead.settimeout(1.0)
        with self.assertRaises(OSError):
            dead.connect(("127.0.0.1", host_port))
        dead.close()

    def test_host_network_allocation_cleaned_not_rebuilt(self) -> None:
        gw1 = self._make_gateway()
        admin = DaemonClient(self.base / "admin.sock")
        tenant = admin.post_json("/admin/tenants", {"name": "t1"})["tenant"]
        gw1.registry.register_sandbox(tenant["id"], "sbx-1")
        host_port = gw1.port_manager.allocate(
            "sbx-1", "127.0.0.1", self.echo_port
        )
        gw1.registry.allocate_port(
            "sbx-1",
            tenant["id"],
            self.echo_port,
            host_port,
            guest_ip="127.0.0.1",
        )
        gw1.stop()
        self.state["network_mode"] = "host"
        self.state["network_namespace_path"] = None
        self.state["sandboxes"][0]["metadata"].update(
            {"network_mode": "host", "network_namespace_path": None}
        )

        admin_sock_path = self.base / "admin.sock"
        if admin_sock_path.exists():
            admin_sock_path.unlink()
        gw2 = self._make_gateway()
        self.addCleanup(gw2.stop)

        self.assertEqual(gw2.registry.list_ports("sbx-1"), [])
        self.assertNotIn(host_port, gw2.port_manager._forwarders)

    def test_rehydrate_refreshes_guest_ip_from_daemon(self) -> None:
        gw1 = self._make_gateway()
        admin = DaemonClient(self.base / "admin.sock")
        tenant = admin.post_json("/admin/tenants", {"name": "t1"})["tenant"]
        gw1.registry.register_sandbox(tenant["id"], "sbx-1")
        host_port = _find_free_port()
        gw1.registry.allocate_port(
            "sbx-1",
            tenant["id"],
            self.echo_port,
            host_port,
            guest_ip="10.250.0.2",
        )
        gw1.stop()
        self.state["sandboxes"][0]["metadata"]["guest_ip"] = "10.250.0.9"

        admin_sock_path = self.base / "admin.sock"
        if admin_sock_path.exists():
            admin_sock_path.unlink()
        gw2 = self._make_gateway()
        self.addCleanup(gw2.stop)

        self.assertEqual(
            gw2.port_manager._forwarders[host_port].guest_ip, "10.250.0.9"
        )
        allocations = gw2.registry.list_all_port_allocations()
        self.assertEqual(allocations[0]["guest_ip"], "10.250.0.9")

    def test_occupied_port_releases_db_row(self) -> None:
        # First gateway: allocate a port
        gw1 = self._make_gateway()
        admin = DaemonClient(self.base / "admin.sock")
        tenant = admin.post_json("/admin/tenants", {"name": "t1"})["tenant"]
        gw1.registry.register_sandbox(tenant["id"], "sbx-1")
        host_port = gw1.port_manager.allocate("sbx-1", "127.0.0.1", self.echo_port)
        gw1.registry.allocate_port(
            "sbx-1", tenant["id"], self.echo_port, host_port, guest_ip="127.0.0.1"
        )
        gw1.stop()

        # Occupy the port so rehydration fails
        blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        blocker.bind(("0.0.0.0", host_port))
        blocker.listen(1)
        self.addCleanup(blocker.close)

        # Second gateway: rehydration should fail and clean DB row
        admin_sock_path = self.base / "admin.sock"
        if admin_sock_path.exists():
            admin_sock_path.unlink()
        gw2 = self._make_gateway()
        self.addCleanup(gw2.stop)
        # DB row should be gone
        self.assertEqual(gw2.registry.list_ports("sbx-1"), [])

    def test_guest_ip_migration_idempotent(self) -> None:
        from crab.gateway.registry import GatewayRegistry
        # Create a registry without guest_ip column (simulate pre-S5)
        db_path = self.base / "gw" / "gateway.sqlite3"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        reg1 = GatewayRegistry(db_path)
        # Check guest_ip column exists after first init
        import sqlite3
        conn = sqlite3.connect(str(db_path))
        cols = {row[1] for row in conn.execute("PRAGMA table_info(port_allocations)").fetchall()}
        self.assertIn("guest_ip", cols)
        conn.close()
        reg1.close()
        # Open again — migration should be idempotent
        reg2 = GatewayRegistry(db_path)
        conn2 = sqlite3.connect(str(db_path))
        cols2 = {row[1] for row in conn2.execute("PRAGMA table_info(port_allocations)").fetchall()}
        self.assertIn("guest_ip", cols2)
        conn2.close()
        reg2.close()

    def test_rehydrate_preserves_suspended_state_for_paused_sandbox(self) -> None:
        gw1 = self._make_gateway()
        admin = DaemonClient(self.base / "admin.sock")
        tenant = admin.post_json("/admin/tenants", {"name": "t-paused"})["tenant"]
        gw1.registry.register_sandbox(tenant["id"], "sbx-1")
        host_port = gw1.port_manager.allocate("sbx-1", "127.0.0.1", self.echo_port)
        gw1.registry.allocate_port(
            "sbx-1", tenant["id"], self.echo_port, host_port, guest_ip="127.0.0.1"
        )
        gw1.stop()

        # Mark sandbox paused before gateway restarts
        self.state["sandboxes"][0]["status"] = "paused"
        admin_sock_path = self.base / "admin.sock"
        if admin_sock_path.exists():
            admin_sock_path.unlink()
        gw2 = self._make_gateway()
        self.addCleanup(gw2.stop)

        fwd = gw2.port_manager.get_forwarder(host_port)
        self.assertIsNotNone(fwd)
        assert fwd is not None
        self.assertTrue(fwd.suspended)
        # TCP connection must be closed while paused
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(2.0)
        try:
            sock.connect(("127.0.0.1", host_port))
            sock.sendall(b"paused-probe")
            self.assertEqual(sock.recv(1024), b"")
        except (ConnectionResetError, BrokenPipeError, OSError):
            pass
        finally:
            sock.close()


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _find_free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


if __name__ == "__main__":
    unittest.main()
