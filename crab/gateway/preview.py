"""In-process isolated asyncio L7 preview proxy for authenticated HTTPS endpoints.

Serves stable, per-endpoint preview URLs of the form::

    https://<guest_port>-<route_id>.<preview_domain>/...

Design highlights:
- Runs on a dedicated daemon thread with its own ``asyncio`` event loop and
  listener socket (``--preview-bind``), isolated from the gateway's control-plane
  ``ThreadingHTTPServer`` thread pool.
- Synchronous, deterministic drain barriers (``fence_sandbox``, ``drain_endpoint``,
  ``drain_grant``, ``note_endpoint_policy_updated``) cancel in-flight upstream
  dials and active HTTP/SSE/WebSocket streams and wait for full cleanup before
  returning to the caller.
- Non-pooled per-request upstream TCP connections (zero keep-alive pool leakage
  across generations, zero automatic POST/upgrade replay).
- Explicit-publish, default-private authorization supporting scoped per-endpoint
  API tokens (``X-Crab-Preview-Token``), fragment-exchanged browser share URLs
  (``/.crab-preview/auth#token=...`` -> HttpOnly Cookie), optional ``public``
  endpoints, Service Worker blocking, and exact-Origin CSRF/CSWSH checks.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import ssl
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, quote, urlsplit

from .registry import API_KEY_PREFIX, GatewayRegistry

logger = logging.getLogger(__name__)

_ROUTE_ID_RE = re.compile(r"^[a-z2-7]{26}$")
_MAX_HEAD_BYTES = 64 * 1024
_HEADER_READ_TIMEOUT_S = 15.0
_AUTH_BODY_LIMIT_BYTES = 8 * 1024
_RELAY_CHUNK_BYTES = 64 * 1024
_TOUCH_THROTTLE_S = 5.0

_COOKIE_NAME_HTTPS = "__Host-crab_preview"
_COOKIE_NAME_HTTP = "_crab_preview"
_ALL_PREVIEW_COOKIE_NAMES = frozenset({_COOKIE_NAME_HTTPS, _COOKIE_NAME_HTTP})

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)
_STRIPPED_CLIENT_HEADERS = frozenset(
    {
        "x-crab-preview-token",
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-proto",
        "x-forwarded-port",
        "forwarded",
    }
)
_SAFE_COOKIE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


@dataclass(frozen=True)
class PreviewConfig:
    """Configuration for the gateway's L7 preview data plane."""

    public_domain: str
    bind_host: str = "127.0.0.1"
    bind_port: int = 8701
    external_scheme: str = "https"
    public_port: int | None = None
    allow_public: bool = True
    tls_cert: Path | None = None
    tls_key: Path | None = None
    endpoint_quota_per_tenant: int = 10
    endpoint_quota_per_sandbox: int = 5
    grant_ttl_default_seconds: int = 3600
    grant_ttl_min_seconds: int = 60
    grant_ttl_max_seconds: int = 86400
    max_request_body_bytes: int = 64 * 1024 * 1024
    connect_timeout_seconds: float = 5.0
    response_header_timeout_seconds: float = 30.0
    stream_idle_timeout_seconds: float = 300.0
    max_connection_age_seconds: float = 3600.0
    max_active_connections_per_endpoint: int = 100

    def __post_init__(self) -> None:
        domain = self.public_domain.strip().lower().strip(".")
        if not domain:
            raise ValueError("preview public_domain must be non-empty")
        if self.external_scheme not in ("https", "http"):
            raise ValueError(
                f"preview external_scheme must be 'https' or 'http', got {self.external_scheme!r}"
            )
        if bool(self.tls_cert) != bool(self.tls_key):
            raise ValueError("tls_cert and tls_key must either both be set or both omitted")


@dataclass
class _SandboxPreviewTarget:
    guest_ip: str | None
    running: bool
    generation: int = 1


@dataclass
class _ActivePreviewStream:
    stream_id: int
    sandbox_id: str
    endpoint_id: str
    policy_revision: int
    generation: int
    grant_id: str | None
    session_id: str | None
    task: asyncio.Task[Any]
    done_event: asyncio.Event
    cancelled: bool = False


def sanitize_next_path(raw: Any) -> str:
    """Allow only safe, site-relative absolute paths for post-auth redirects."""
    if not isinstance(raw, str):
        return "/"
    path = raw.strip()
    if not path or not path.startswith("/"):
        return "/"
    if path.startswith("//") or path.startswith("/\\"):
        return "/"
    if any(ch in path for ch in ("\r", "\n", "\x00")):
        return "/"
    return path


def _parse_cookie_pairs(headers: list[tuple[str, str]]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for name, value in headers:
        if name.lower() != "cookie":
            continue
        for part in value.split(";"):
            part = part.strip()
            if not part or "=" not in part:
                continue
            k, _, v = part.partition("=")
            pairs.append((k.strip(), v.strip()))
    return pairs


def _strip_preview_cookies(headers: list[tuple[str, str]]) -> str | None:
    kept: list[str] = []
    for k, v in _parse_cookie_pairs(headers):
        if k.lower() in {n.lower() for n in _ALL_PREVIEW_COOKIE_NAMES}:
            continue
        kept.append(f"{k}={v}")
    return "; ".join(kept) if kept else None


def _set_cookie_targets_preview(value: str) -> bool:
    head = value.split(";", 1)[0]
    name, sep, _ = head.partition("=")
    if not sep:
        return False
    return name.strip().lower() in {n.lower() for n in _ALL_PREVIEW_COOKIE_NAMES}


def _http_reason(status: int) -> str:
    return {
        101: "Switching Protocols",
        200: "OK",
        204: "No Content",
        302: "Found",
        303: "See Other",
        400: "Bad Request",
        403: "Forbidden",
        404: "Not Found",
        405: "Method Not Allowed",
        413: "Payload Too Large",
        429: "Too Many Requests",
        500: "Internal Server Error",
        501: "Not Implemented",
        502: "Bad Gateway",
        503: "Service Unavailable",
        504: "Gateway Timeout",
    }.get(status, "Error")


_AUTH_PAGE_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Crab Preview Authentication</title>
<style>
body{font-family:system-ui,-apple-system,sans-serif;max-width:480px;margin:10vh auto;padding:0 16px;color:#111}
#status{padding:12px 16px;border-radius:8px;background:#f4f4f5}
</style>
</head>
<body>
<div id="status">Authenticating preview access...</div>
<script>
(async function(){
  const el = document.getElementById("status");
  const hash = window.location.hash ? window.location.hash.slice(1) : "";
  const hashParams = new URLSearchParams(hash);
  const token = hashParams.get("token") || "";
  if (window.location.hash) {
    history.replaceState(null, "", window.location.pathname + window.location.search);
  }
  const queryParams = new URLSearchParams(window.location.search);
  const next = queryParams.get("next") || "/";
  if (!token) {
    el.textContent = "Missing preview share token in URL fragment.";
    return;
  }
  try {
    const resp = await fetch("/.crab-preview/auth", {
      method: "POST",
      credentials: "same-origin",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({token: token, next: next})
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok || !data.ok) {
      el.textContent = data.error || ("Preview authentication failed (" + resp.status + ")");
      return;
    }
    window.location.replace(data.redirect_to || "/");
  } catch (err) {
    el.textContent = "Preview authentication request failed.";
  }
})();
</script>
</body>
</html>
"""


class PreviewServer:
    """Isolated asyncio HTTP/SSE/WebSocket reverse proxy for sandbox previews."""

    def __init__(
        self,
        config: PreviewConfig,
        registry: GatewayRegistry,
        *,
        on_sandbox_activity: Callable[[str], None] | None = None,
    ) -> None:
        self._config = config
        self._domain = config.public_domain.strip().lower().strip(".")
        self._registry = registry
        self._on_sandbox_activity = on_sandbox_activity

        self._cookie_name = (
            _COOKIE_NAME_HTTPS if config.external_scheme == "https" else _COOKIE_NAME_HTTP
        )
        self._state_lock = threading.Lock()
        self._targets: dict[str, _SandboxPreviewTarget] = {}
        self._revoked_endpoints: set[str] = set()
        self._endpoint_revisions: dict[str, int] = {}
        self._revoked_grants: set[str] = set()
        self._revoked_sessions: set[str] = set()
        self._streams: dict[int, _ActivePreviewStream] = {}
        self._next_stream_id = 0
        self._endpoint_conn_counts: dict[str, int] = {}
        self._sandbox_active_counts: dict[str, int] = {}
        self._last_touch_monotonic: dict[str, float] = {}

        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: asyncio.AbstractServer | None = None
        self._thread: threading.Thread | None = None
        self._bound_port: int = int(config.bind_port)
        self._started = False

    @property
    def config(self) -> PreviewConfig:
        return self._config

    @property
    def port(self) -> int:
        return self._bound_port

    @property
    def cookie_name(self) -> str:
        return self._cookie_name

    # ----- URL construction -----------------------------------------------

    def endpoint_host(self, guest_port: int, route_id: str) -> str:
        return f"{int(guest_port)}-{route_id}.{self._domain}"

    def _effective_public_port(self) -> int:
        if self._config.public_port == 0:
            return self._bound_port
        if self._config.public_port is not None:
            return int(self._config.public_port)
        return 443 if self._config.external_scheme == "https" else 80

    def endpoint_origin(self, guest_port: int, route_id: str) -> str:
        host = self.endpoint_host(guest_port, route_id)
        ext_port = self._effective_public_port()
        default_port = 443 if self._config.external_scheme == "https" else 80
        if ext_port == default_port:
            return f"{self._config.external_scheme}://{host}"
        return f"{self._config.external_scheme}://{host}:{ext_port}"

    def endpoint_url(self, guest_port: int, route_id: str) -> str:
        return self.endpoint_origin(guest_port, route_id)

    def share_url(
        self,
        guest_port: int,
        route_id: str,
        share_token: str,
        *,
        path: str = "/",
    ) -> str:
        origin = self.endpoint_origin(guest_port, route_id)
        safe_path = sanitize_next_path(path)
        query = f"?next={quote(safe_path, safe='/')}" if safe_path != "/" else ""
        return f"{origin}/.crab-preview/auth{query}#token={share_token}"

    # ----- lifecycle ------------------------------------------------------

    def _build_ssl_context(self) -> ssl.SSLContext | None:
        if not self._config.tls_cert or not self._config.tls_key:
            return None
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(
            certfile=str(self._config.tls_cert),
            keyfile=str(self._config.tls_key),
        )
        return ctx

    def start(self) -> None:
        if self._started:
            return
        ready = threading.Event()
        startup_error: list[BaseException] = []
        ssl_ctx = self._build_ssl_context()

        def _run_loop() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop

            async def _boot() -> None:
                server = await asyncio.start_server(
                    self._handle_client,
                    host=self._config.bind_host,
                    port=self._config.bind_port,
                    ssl=ssl_ctx,
                    backlog=512,
                    limit=_MAX_HEAD_BYTES,
                )
                self._server = server
                if server.sockets:
                    self._bound_port = int(server.sockets[0].getsockname()[1])

            try:
                loop.run_until_complete(_boot())
            except BaseException as exc:
                startup_error.append(exc)
                ready.set()
                loop.close()
                self._loop = None
                return
            self._started = True
            ready.set()
            try:
                loop.run_forever()
            finally:
                try:
                    pending = asyncio.all_tasks(loop)
                    for task in pending:
                        task.cancel()
                    if pending:
                        loop.run_until_complete(
                            asyncio.gather(*pending, return_exceptions=True)
                        )
                finally:
                    loop.close()

        self._thread = threading.Thread(
            target=_run_loop, name="crab-gateway-preview", daemon=True
        )
        self._thread.start()
        ready.wait(timeout=10.0)
        if startup_error:
            raise startup_error[0]
        if not self._started:
            raise RuntimeError("preview server failed to start within timeout")
        logger.info(
            "crab-gateway preview ready: bind=%s:%d domain=%s scheme=%s tls=%s",
            self._config.bind_host,
            self._bound_port,
            self._domain,
            self._config.external_scheme,
            bool(ssl_ctx),
        )

    def stop(self) -> None:
        loop = self._loop
        if loop is None:
            return
        with self._state_lock:
            all_streams = list(self._streams.values())
            for st in all_streams:
                st.cancelled = True

        async def _shutdown() -> None:
            if self._server is not None:
                self._server.close()
                try:
                    await self._server.wait_closed()
                except Exception:
                    pass
                self._server = None
            for st in all_streams:
                st.task.cancel()
            if all_streams:
                await asyncio.gather(
                    *(st.done_event.wait() for st in all_streams),
                    return_exceptions=True,
                )

        if loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(_shutdown(), loop)
            try:
                fut.result(timeout=5.0)
            except Exception:
                logger.debug("preview server shutdown wait timed out", exc_info=True)
            loop.call_soon_threadsafe(loop.stop)
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)
        self._thread = None
        self._loop = None
        self._started = False

    # ----- synchronous fencing & drain barriers (called by GatewayServer) -

    def _drain_streams_sync(self, streams: list[_ActivePreviewStream]) -> None:
        if not streams:
            return
        loop = self._loop
        if loop is None or not loop.is_running():
            return

        async def _cancel_and_wait() -> None:
            for st in streams:
                st.task.cancel()
            await asyncio.gather(
                *(st.done_event.wait() for st in streams),
                return_exceptions=True,
            )

        fut = asyncio.run_coroutine_threadsafe(_cancel_and_wait(), loop)
        try:
            fut.result(timeout=10.0)
        except Exception:
            logger.warning(
                "preview drain barrier timed out waiting for %d stream(s)",
                len(streams),
            )

    def register_or_update_sandbox(
        self,
        sandbox_id: str,
        guest_ip: str | None,
        *,
        running: bool,
    ) -> None:
        """Update sandbox target state. If switching guest_ip while active,
        synchronously fences old generation streams first."""
        streams_to_drain: list[_ActivePreviewStream] = []
        with self._state_lock:
            current = self._targets.get(sandbox_id)
            if current is None:
                self._targets[sandbox_id] = _SandboxPreviewTarget(
                    guest_ip=guest_ip, running=running, generation=1
                )
                return
            ip_changed = guest_ip != current.guest_ip
            if not running or ip_changed:
                current.running = False
                current.generation += 1
                streams_to_drain = [
                    st
                    for st in self._streams.values()
                    if st.sandbox_id == sandbox_id
                ]
                for st in streams_to_drain:
                    st.cancelled = True
            else:
                current.guest_ip = guest_ip
                current.running = True
                return
        self._drain_streams_sync(streams_to_drain)
        with self._state_lock:
            target = self._targets.get(sandbox_id)
            if target is not None:
                target.guest_ip = guest_ip
                target.running = running

    def fence_sandbox(self, sandbox_id: str) -> None:
        """Hard drain barrier for a sandbox: blocks new admission, bumps
        generation, interrupts all in-flight dials and active streams."""
        with self._state_lock:
            current = self._targets.get(sandbox_id)
            if current is None:
                self._targets[sandbox_id] = _SandboxPreviewTarget(
                    guest_ip=None, running=False, generation=1
                )
            else:
                current.running = False
                current.generation += 1
            streams = [
                st
                for st in self._streams.values()
                if st.sandbox_id == sandbox_id
            ]
            for st in streams:
                st.cancelled = True
        self._drain_streams_sync(streams)

    def remove_sandbox(self, sandbox_id: str) -> None:
        """Fence and drop runtime state for a killed/lost sandbox."""
        self.fence_sandbox(sandbox_id)
        with self._state_lock:
            self._targets.pop(sandbox_id, None)
            self._last_touch_monotonic.pop(sandbox_id, None)

    def note_endpoint_policy_updated(
        self, endpoint_id: str, new_policy_revision: int
    ) -> None:
        """Bump observed policy revision and synchronously drain old streams."""
        with self._state_lock:
            self._endpoint_revisions[endpoint_id] = int(new_policy_revision)
            streams = [
                st
                for st in self._streams.values()
                if st.endpoint_id == endpoint_id
                and st.policy_revision != int(new_policy_revision)
            ]
            for st in streams:
                st.cancelled = True
        self._drain_streams_sync(streams)

    def drain_endpoint(self, endpoint_id: str) -> None:
        """Permanently revoke an endpoint in memory and synchronously drain
        every active stream belonging to it."""
        with self._state_lock:
            self._revoked_endpoints.add(endpoint_id)
            streams = [
                st
                for st in self._streams.values()
                if st.endpoint_id == endpoint_id
            ]
            for st in streams:
                st.cancelled = True
        self._drain_streams_sync(streams)

    def drain_grant(self, grant_id: str) -> None:
        """Revoke a single grant (and all sessions derived from it) and drain
        ONLY streams authenticated by that grant."""
        with self._state_lock:
            self._revoked_grants.add(grant_id)
            streams = [
                st
                for st in self._streams.values()
                if st.grant_id == grant_id
            ]
            for st in streams:
                st.cancelled = True
        self._drain_streams_sync(streams)

    def drain_session(self, session_id: str) -> None:
        """Revoke a single browser session and drain its active streams."""
        with self._state_lock:
            self._revoked_sessions.add(session_id)
            streams = [
                st
                for st in self._streams.values()
                if st.session_id == session_id
            ]
            for st in streams:
                st.cancelled = True
        self._drain_streams_sync(streams)

    def has_active_traffic(self, sandbox_id: str) -> bool:
        """True while at least one authenticated preview stream is active."""
        with self._state_lock:
            return self._sandbox_active_counts.get(sandbox_id, 0) > 0

    def _maybe_touch_sandbox(self, sandbox_id: str) -> None:
        cb = self._on_sandbox_activity
        if cb is None:
            return
        now = time.monotonic()
        with self._state_lock:
            last = self._last_touch_monotonic.get(sandbox_id, 0.0)
            if now - last < _TOUCH_THROTTLE_S:
                return
            self._last_touch_monotonic[sandbox_id] = now
        try:
            cb(sandbox_id)
        except Exception:
            logger.debug("preview activity touch failed for %s", sandbox_id, exc_info=True)

    # ----- HTTP parsing & response helpers --------------------------------

    async def _read_http_head(
        self, reader: asyncio.StreamReader, *, timeout: float
    ) -> tuple[str, list[tuple[str, str]]] | None:
        total = 0
        lines: list[bytes] = []
        async with asyncio.timeout(timeout):
            while True:
                line = await reader.readline()
                if not line:
                    return None
                total += len(line)
                if total > _MAX_HEAD_BYTES:
                    raise ValueError("HTTP header block exceeds maximum allowed size")
                if line in (b"\r\n", b"\n"):
                    break
                lines.append(line.rstrip(b"\r\n"))
        if not lines:
            return None
        start_line = lines[0].decode("latin-1")
        headers: list[tuple[str, str]] = []
        for raw_line in lines[1:]:
            decoded = raw_line.decode("latin-1")
            name, sep, value = decoded.partition(":")
            if not sep or not name or any(ch.isspace() for ch in name):
                raise ValueError("malformed HTTP header")
            headers.append((name, value.strip()))
        return start_line, headers

    async def _send_json(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        payload: dict[str, Any],
        *,
        extra_headers: list[tuple[str, str]] | None = None,
    ) -> None:
        body = json.dumps(payload).encode("utf-8")
        headers = [
            ("Content-Type", "application/json"),
            ("Content-Length", str(len(body))),
            ("Cache-Control", "no-store"),
            ("Connection", "close"),
        ]
        if extra_headers:
            headers.extend(extra_headers)
        await self._send_raw(writer, status, headers, body)

    async def _send_raw(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        headers: list[tuple[str, str]],
        body: bytes,
    ) -> None:
        lines = [f"HTTP/1.1 {int(status)} {_http_reason(int(status))}"]
        for k, v in headers:
            lines.append(f"{k}: {v}")
        head = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")
        writer.write(head)
        if body:
            writer.write(body)
        await writer.drain()

    # ----- routing & auth -------------------------------------------------

    def _resolve_host_endpoint(
        self, raw_host: str
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        try:
            parsed = urlsplit(f"//{raw_host.strip()}")
            hostname = (parsed.hostname or "").lower().rstrip(".")
        except ValueError:
            return None
        suffix = f".{self._domain}"
        if not hostname.endswith(suffix):
            return None
        prefix = hostname[: -len(suffix)]
        if not prefix or "." in prefix:
            return None
        port_str, sep, route_id = prefix.partition("-")
        if sep != "-" or not port_str.isdigit() or not _ROUTE_ID_RE.fullmatch(route_id):
            return None
        port_num = int(port_str)
        if not (1 <= port_num <= 65535):
            return None

        endpoint = self._registry.get_active_preview_endpoint_by_route(route_id)
        if endpoint is None or int(endpoint["guest_port"]) != port_num:
            return None
        with self._state_lock:
            if endpoint["endpoint_id"] in self._revoked_endpoints:
                return None
        sbx = self._registry.get_sandbox(endpoint["sandbox_id"])
        if (
            sbx is None
            or sbx.get("status") != "active"
            or sbx.get("incarnation_id") != endpoint["incarnation_id"]
        ):
            return None
        return endpoint, sbx

    async def _handle_reserved_path(
        self,
        *,
        method: str,
        path: str,
        query: str,
        headers: list[tuple[str, str]],
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        endpoint: dict[str, Any],
        content_length: int | None,
    ) -> None:
        expected_origin = self.endpoint_origin(
            endpoint["guest_port"], endpoint["route_id"]
        ).lower()

        if path == "/.crab-preview/auth" and method == "GET":
            body = _AUTH_PAGE_HTML.encode("utf-8")
            resp_headers = [
                ("Content-Type", "text/html; charset=utf-8"),
                ("Content-Length", str(len(body))),
                ("Cache-Control", "no-store"),
                ("Referrer-Policy", "no-referrer"),
                ("X-Content-Type-Options", "nosniff"),
                (
                    "Content-Security-Policy",
                    "default-src 'none'; script-src 'unsafe-inline'; "
                    "style-src 'unsafe-inline'; connect-src 'self'; "
                    "worker-src 'none'; frame-ancestors 'none'; "
                    "base-uri 'none'; form-action 'none'",
                ),
                ("Connection", "close"),
            ]
            await self._send_raw(writer, 200, resp_headers, body)
            return

        if path == "/.crab-preview/auth" and method == "POST":
            origin = self._first_header(headers, "origin")
            if not origin or origin.strip().lower() != expected_origin:
                await self._send_json(
                    writer,
                    403,
                    {
                        "ok": False,
                        "error": "origin mismatch on preview auth exchange",
                        "error_type": "origin_mismatch",
                    },
                    extra_headers=[("X-Crab-Preview-Error", "origin_mismatch")],
                )
                return
            if content_length is None or content_length <= 0 or content_length > _AUTH_BODY_LIMIT_BYTES:
                await self._send_json(
                    writer,
                    400,
                    {"ok": False, "error": "invalid auth exchange body"},
                )
                return
            raw_body = await asyncio.wait_for(
                reader.readexactly(content_length), timeout=10.0
            )
            try:
                decoded = json.loads(raw_body)
            except json.JSONDecodeError:
                await self._send_json(
                    writer, 400, {"ok": False, "error": "invalid JSON body"}
                )
                return
            if not isinstance(decoded, dict):
                await self._send_json(
                    writer, 400, {"ok": False, "error": "body must be JSON object"}
                )
                return
            token = decoded.get("token")
            if not isinstance(token, str) or not token:
                await self._send_json(
                    writer,
                    403,
                    {"ok": False, "error": "missing share token", "error_type": "invalid_preview_token"},
                    extra_headers=[("X-Crab-Preview-Error", "invalid_preview_token")],
                )
                return
            exchanged = self._registry.exchange_preview_share_token(
                endpoint_id=endpoint["endpoint_id"],
                incarnation_id=endpoint["incarnation_id"],
                policy_revision=endpoint["policy_revision"],
                plaintext_token=token,
            )
            if exchanged is None:
                await self._send_json(
                    writer,
                    403,
                    {
                        "ok": False,
                        "error": "invalid, expired, or revoked preview share token",
                        "error_type": "invalid_preview_token",
                    },
                    extra_headers=[("X-Crab-Preview-Error", "invalid_preview_token")],
                )
                return
            session, session_plaintext = exchanged
            exp_dt = datetime.fromisoformat(session["expires_at"])
            max_age = max(1, int((exp_dt - datetime.now(timezone.utc)).total_seconds()))
            cookie_parts = [
                f"{self._cookie_name}={session_plaintext}",
                "Path=/",
                "HttpOnly",
                "SameSite=Lax",
                f"Max-Age={max_age}",
            ]
            if self._config.external_scheme == "https":
                cookie_parts.append("Secure")
            safe_next = sanitize_next_path(
                decoded.get("next") or (parse_qs(query).get("next") or ["/"])[0]
            )
            await self._send_json(
                writer,
                200,
                {
                    "ok": True,
                    "redirect_to": safe_next,
                    "expires_at": session["expires_at"],
                },
                extra_headers=[("Set-Cookie", "; ".join(cookie_parts))],
            )
            return

        if path == "/.crab-preview/logout" and method == "POST":
            origin = self._first_header(headers, "origin")
            if not origin or origin.strip().lower() != expected_origin:
                await self._send_json(
                    writer,
                    403,
                    {"ok": False, "error": "origin mismatch", "error_type": "origin_mismatch"},
                )
                return
            cookie_val = self._get_preview_cookie(headers)
            if cookie_val:
                revoked_sid = self._registry.revoke_preview_session_by_token(
                    endpoint["endpoint_id"], cookie_val
                )
                if revoked_sid is not None:
                    with self._state_lock:
                        self._revoked_sessions.add(revoked_sid)
            clear_parts = [f"{self._cookie_name}=", "Path=/", "HttpOnly", "SameSite=Lax", "Max-Age=0"]
            if self._config.external_scheme == "https":
                clear_parts.append("Secure")
            await self._send_json(
                writer,
                200,
                {"ok": True},
                extra_headers=[("Set-Cookie", "; ".join(clear_parts))],
            )
            return

        await self._send_json(
            writer, 404, {"ok": False, "error": "not found", "error_type": "not_found"}
        )

    @staticmethod
    def _first_header(headers: list[tuple[str, str]], target: str) -> str | None:
        low = target.lower()
        for k, v in headers:
            if k.lower() == low:
                return v
        return None

    def _get_preview_cookie(self, headers: list[tuple[str, str]]) -> str | None:
        want = self._cookie_name.lower()
        for k, v in _parse_cookie_pairs(headers):
            if k.lower() == want:
                return v
        return None

    def _authorize_request(
        self,
        *,
        method: str,
        headers: list[tuple[str, str]],
        is_upgrade: bool,
        endpoint: dict[str, Any],
    ) -> tuple[bool, int, str, str | None, str | None, float | None]:
        """Returns `(allowed, err_status, err_code, grant_id, session_id, expires_at_ts)`."""
        expected_origin = self.endpoint_origin(
            endpoint["guest_port"], endpoint["route_id"]
        ).lower()

        # 1. Scoped API token header (never accepts tenant master crab_sk_ keys).
        api_token = self._first_header(headers, "x-crab-preview-token")
        if api_token is not None:
            api_token = api_token.strip()
            if api_token.startswith(API_KEY_PREFIX):
                return False, 403, "master_key_forbidden", None, None, None
            grant = self._registry.verify_preview_api_token(
                endpoint_id=endpoint["endpoint_id"],
                incarnation_id=endpoint["incarnation_id"],
                policy_revision=endpoint["policy_revision"],
                plaintext_token=api_token,
            )
            if grant is None:
                return False, 403, "invalid_preview_token", None, None, None
            exp_ts = datetime.fromisoformat(grant["expires_at"]).timestamp()
            return True, 200, "", grant["grant_id"], None, exp_ts

        # 2. Browser share session cookie (enforces exact Origin on unsafe methods & upgrades).
        session_cookie = self._get_preview_cookie(headers)
        if session_cookie is not None:
            session = self._registry.verify_preview_session(
                endpoint_id=endpoint["endpoint_id"],
                incarnation_id=endpoint["incarnation_id"],
                policy_revision=endpoint["policy_revision"],
                session_plaintext=session_cookie,
            )
            if session is not None:
                if method.upper() not in _SAFE_COOKIE_METHODS or is_upgrade:
                    origin = self._first_header(headers, "origin")
                    if not origin or origin.strip().lower() != expected_origin:
                        return False, 403, "csrf_origin_mismatch", None, None, None
                exp_ts = datetime.fromisoformat(session["expires_at"]).timestamp()
                return True, 200, "", session["grant_id"], session["session_id"], exp_ts
            if endpoint["access"] == "public" and self._config.allow_public:
                return True, 200, "", None, None, None
            return False, 403, "invalid_preview_session", None, None, None

        # 3. Explicit public endpoint (if operator policy permits public endpoints).
        if endpoint["access"] == "public" and self._config.allow_public:
            return True, 200, "", None, None, None

        return False, 403, "preview_auth_required", None, None, None

    # ----- main client connection handler ---------------------------------

    async def _handle_client(
        self,
        client_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        stream_record: _ActivePreviewStream | None = None
        up_writer: asyncio.StreamWriter | None = None
        try:
            try:
                head = await self._read_http_head(
                    client_reader, timeout=_HEADER_READ_TIMEOUT_S
                )
            except (asyncio.TimeoutError, TimeoutError, ValueError):
                await self._send_json(
                    client_writer,
                    400,
                    {"ok": False, "error": "malformed or timed out HTTP request"},
                )
                return
            if head is None:
                return
            start_line, headers = head
            parts = start_line.split(" ")
            if len(parts) != 3 or not parts[2].upper().startswith("HTTP/1."):
                await self._send_json(
                    client_writer, 400, {"ok": False, "error": "invalid HTTP request line"}
                )
                return
            method, target, http_version = parts[0].upper(), parts[1], parts[2]
            if method == "CONNECT":
                await self._send_json(
                    client_writer,
                    405,
                    {"ok": False, "error": "CONNECT is not allowed on preview endpoints"},
                )
                return

            # Reject duplicate Host headers & ambiguous CL/TE framing (request smuggling defense).
            host_values = [v for k, v in headers if k.lower() == "host"]
            if len(host_values) != 1 or not host_values[0]:
                await self._send_json(
                    client_writer, 400, {"ok": False, "error": "exactly one Host header is required"}
                )
                return
            raw_host = host_values[0]

            cl_values = [v for k, v in headers if k.lower() == "content-length"]
            te_values = [v for k, v in headers if k.lower() == "transfer-encoding"]
            if cl_values and te_values:
                await self._send_json(
                    client_writer,
                    400,
                    {"ok": False, "error": "conflicting Content-Length and Transfer-Encoding"},
                )
                return
            content_length: int | None = None
            if cl_values:
                try:
                    parsed_cls = [int(v.strip()) for v in cl_values]
                except ValueError:
                    await self._send_json(
                        client_writer, 400, {"ok": False, "error": "invalid Content-Length"}
                    )
                    return
                if any(v < 0 for v in parsed_cls) or len(set(parsed_cls)) > 1:
                    await self._send_json(
                        client_writer, 400, {"ok": False, "error": "invalid Content-Length"}
                    )
                    return
                content_length = parsed_cls[0]
            is_chunked = False
            if te_values:
                joined_te = ",".join(te_values).lower()
                if "chunked" not in joined_te:
                    await self._send_json(
                        client_writer, 501, {"ok": False, "error": "unsupported Transfer-Encoding"}
                    )
                    return
                is_chunked = True

            # Block Service Worker registration scripts on preview origins.
            if (
                self._first_header(headers, "service-worker") is not None
                or (self._first_header(headers, "sec-fetch-dest") or "").lower()
                == "serviceworker"
            ):
                await self._send_json(
                    client_writer,
                    403,
                    {
                        "ok": False,
                        "error": "Service Workers are disabled on preview origins",
                        "error_type": "service_worker_forbidden",
                    },
                    extra_headers=[("X-Crab-Preview-Error", "service_worker_forbidden")],
                )
                return

            resolved = self._resolve_host_endpoint(raw_host)
            if resolved is None:
                await self._send_json(
                    client_writer,
                    404,
                    {
                        "ok": False,
                        "error": "preview endpoint not found",
                        "error_type": "endpoint_not_found",
                    },
                    extra_headers=[("X-Crab-Preview-Error", "endpoint_not_found")],
                )
                return
            endpoint, _sbx = resolved

            path, _, query = target.partition("?")
            if path == "/.crab-preview" or path.startswith("/.crab-preview/"):
                await self._handle_reserved_path(
                    method=method,
                    path=path,
                    query=query,
                    headers=headers,
                    reader=client_reader,
                    writer=client_writer,
                    endpoint=endpoint,
                    content_length=content_length,
                )
                return

            upgrade_val = self._first_header(headers, "upgrade")
            conn_val = (self._first_header(headers, "connection") or "").lower()
            is_upgrade = upgrade_val is not None
            if is_upgrade:
                if upgrade_val.strip().lower() != "websocket" or "upgrade" not in conn_val:
                    await self._send_json(
                        client_writer,
                        400,
                        {
                            "ok": False,
                            "error": "only WebSocket upgrades are supported on preview endpoints",
                            "error_type": "unsupported_upgrade",
                        },
                    )
                    return

            allowed, err_status, err_code, grant_id, session_id, expires_at_ts = (
                self._authorize_request(
                    method=method,
                    headers=headers,
                    is_upgrade=is_upgrade,
                    endpoint=endpoint,
                )
            )
            if not allowed:
                await self._send_json(
                    client_writer,
                    err_status,
                    {
                        "ok": False,
                        "error": f"preview access denied ({err_code})",
                        "error_type": err_code,
                    },
                    extra_headers=[("X-Crab-Preview-Error", err_code)],
                )
                return

            if (
                content_length is not None
                and content_length > self._config.max_request_body_bytes
            ):
                await self._send_json(
                    client_writer,
                    413,
                    {
                        "ok": False,
                        "error": "request body exceeds preview limit",
                        "error_type": "payload_too_large",
                    },
                    extra_headers=[("X-Crab-Preview-Error", "payload_too_large")],
                )
                return

            # Linearized admission point: verify policy + runtime generation and
            # register stream BEFORE dialing upstream.
            sandbox_id = str(endpoint["sandbox_id"])
            endpoint_id = str(endpoint["endpoint_id"])
            policy_rev = int(endpoint["policy_revision"])
            guest_port = int(endpoint["guest_port"])
            task = asyncio.current_task()
            assert task is not None
            done_event = asyncio.Event()

            reject_admission: tuple[int, str, str, list[tuple[str, str]] | None] | None = None
            captured_ip = ""
            captured_gen = 0

            with self._state_lock:
                if endpoint_id in self._revoked_endpoints:
                    reject_admission = (404, "preview endpoint revoked", "endpoint_not_found", None)
                elif (
                    endpoint_id in self._endpoint_revisions
                    and self._endpoint_revisions[endpoint_id] != policy_rev
                ):
                    reject_admission = (403, "preview policy changed", "policy_changed", None)
                elif grant_id is not None and grant_id in self._revoked_grants:
                    reject_admission = (403, "preview grant revoked", "grant_revoked", None)
                elif session_id is not None and session_id in self._revoked_sessions:
                    reject_admission = (403, "preview session revoked", "session_revoked", None)
                elif expires_at_ts is not None and expires_at_ts <= time.time():
                    reject_admission = (403, "preview grant expired", "grant_expired", None)
                else:
                    target_state = self._targets.get(sandbox_id)
                    if (
                        target_state is None
                        or not target_state.running
                        or not target_state.guest_ip
                    ):
                        reject_admission = (
                            503,
                            "sandbox preview is unavailable (paused, stopped, or in transition)",
                            "sandbox_unavailable",
                            [("X-Crab-Preview-Error", "sandbox_unavailable")],
                        )
                    else:
                        active_for_ep = self._endpoint_conn_counts.get(endpoint_id, 0)
                        if active_for_ep >= self._config.max_active_connections_per_endpoint:
                            reject_admission = (
                                429,
                                "too many concurrent preview connections on this endpoint",
                                "endpoint_connection_limit",
                                [("X-Crab-Preview-Error", "endpoint_connection_limit")],
                            )
                        else:
                            captured_ip = target_state.guest_ip
                            captured_gen = target_state.generation
                            self._next_stream_id += 1
                            sid_num = self._next_stream_id
                            stream_record = _ActivePreviewStream(
                                stream_id=sid_num,
                                sandbox_id=sandbox_id,
                                endpoint_id=endpoint_id,
                                policy_revision=policy_rev,
                                generation=captured_gen,
                                grant_id=grant_id,
                                session_id=session_id,
                                task=task,
                                done_event=done_event,
                            )
                            self._streams[sid_num] = stream_record
                            self._endpoint_conn_counts[endpoint_id] = active_for_ep + 1
                            self._sandbox_active_counts[sandbox_id] = (
                                self._sandbox_active_counts.get(sandbox_id, 0) + 1
                            )

            if reject_admission is not None:
                r_status, r_msg, r_code, r_hdrs = reject_admission
                await self._send_json(
                    client_writer,
                    r_status,
                    {"ok": False, "error": r_msg, "error_type": r_code},
                    extra_headers=r_hdrs,
                )
                return

            self._maybe_touch_sandbox(sandbox_id)

            # Non-pooled upstream TCP dial (interruptible in <1ms via task.cancel()).
            try:
                up_reader, up_writer = await asyncio.wait_for(
                    asyncio.open_connection(captured_ip, guest_port),
                    timeout=self._config.connect_timeout_seconds,
                )
            except ConnectionRefusedError:
                await self._send_json(
                    client_writer,
                    502,
                    {
                        "ok": False,
                        "error": (
                            f"upstream connection refused on port {guest_port}; "
                            f"ensure the service inside the sandbox is running and "
                            f"bound to 0.0.0.0:{guest_port} (not 127.0.0.1)"
                        ),
                        "error_type": "upstream_refused",
                    },
                    extra_headers=[("X-Crab-Preview-Error", "upstream_refused")],
                )
                return
            except (asyncio.TimeoutError, TimeoutError):
                await self._send_json(
                    client_writer,
                    504,
                    {
                        "ok": False,
                        "error": f"timed out connecting to sandbox port {guest_port}",
                        "error_type": "upstream_connect_timeout",
                    },
                    extra_headers=[("X-Crab-Preview-Error", "upstream_connect_timeout")],
                )
                return
            except OSError as exc:
                await self._send_json(
                    client_writer,
                    502,
                    {
                        "ok": False,
                        "error": f"failed to connect to sandbox port {guest_port}: {exc}",
                        "error_type": "upstream_connect_error",
                    },
                    extra_headers=[("X-Crab-Preview-Error", "upstream_connect_error")],
                )
                return

            # Post-dial generation re-check before sending a single application byte.
            with self._state_lock:
                cur = self._targets.get(sandbox_id)
                still_valid = (
                    not stream_record.cancelled
                    and cur is not None
                    and cur.running
                    and cur.generation == captured_gen
                    and cur.guest_ip == captured_ip
                )
            if not still_valid:
                await self._send_json(
                    client_writer,
                    503,
                    {
                        "ok": False,
                        "error": "sandbox preview fenced during connection setup",
                        "error_type": "sandbox_unavailable",
                    },
                    extra_headers=[("X-Crab-Preview-Error", "sandbox_unavailable")],
                )
                return

            # Hard lifetime deadline capped by grant expiry and max_connection_age.
            hard_deadline_s = float(self._config.max_connection_age_seconds)
            if expires_at_ts is not None:
                hard_deadline_s = min(
                    hard_deadline_s, max(0.05, expires_at_ts - time.time())
                )

            peername = client_writer.get_extra_info("peername")
            client_ip = str(peername[0]) if isinstance(peername, tuple) and peername else "127.0.0.1"
            upstream_host = (
                raw_host if endpoint["preserve_host"] else f"localhost:{guest_port}"
            )
            forwarded_headers = self._build_upstream_headers(
                headers=headers,
                upstream_host=upstream_host,
                external_host=raw_host,
                client_ip=client_ip,
                is_upgrade=is_upgrade,
                is_chunked=is_chunked,
                content_length=content_length,
            )

            async with asyncio.timeout(hard_deadline_s):
                head_lines = [f"{method} {target} {http_version}"]
                for k, v in forwarded_headers:
                    head_lines.append(f"{k}: {v}")
                up_writer.write(("\r\n".join(head_lines) + "\r\n\r\n").encode("latin-1"))
                await up_writer.drain()

                if is_upgrade:
                    await self._handle_websocket_upgrade(
                        sandbox_id=sandbox_id,
                        client_reader=client_reader,
                        client_writer=client_writer,
                        up_reader=up_reader,
                        up_writer=up_writer,
                    )
                else:
                    if content_length is not None and content_length > 0:
                        await self._forward_fixed_body(
                            client_reader, up_writer, content_length
                        )
                    elif is_chunked:
                        ok_body = await self._forward_chunked_body(
                            client_reader,
                            up_writer,
                            max_bytes=self._config.max_request_body_bytes,
                        )
                        if not ok_body:
                            await self._send_json(
                                client_writer,
                                413,
                                {
                                    "ok": False,
                                    "error": "chunked request body exceeds preview limit",
                                    "error_type": "payload_too_large",
                                },
                            )
                            return
                    await self._forward_http_response(
                        sandbox_id=sandbox_id,
                        method=method,
                        up_reader=up_reader,
                        client_writer=client_writer,
                    )
        except asyncio.CancelledError:
            # Cancelled by fence/drain barrier: close sockets immediately.
            return
        except (asyncio.TimeoutError, TimeoutError):
            # Grant expired, idle timeout, or max connection age elapsed.
            return
        except (ConnectionResetError, BrokenPipeError, OSError):
            return
        except Exception:
            logger.debug("preview proxy request failed", exc_info=True)
            return
        finally:
            if up_writer is not None:
                try:
                    up_writer.close()
                except Exception:
                    pass
            try:
                client_writer.close()
            except Exception:
                pass
            if stream_record is not None:
                with self._state_lock:
                    self._streams.pop(stream_record.stream_id, None)
                    ep_cnt = self._endpoint_conn_counts.get(stream_record.endpoint_id, 1) - 1
                    if ep_cnt <= 0:
                        self._endpoint_conn_counts.pop(stream_record.endpoint_id, None)
                    else:
                        self._endpoint_conn_counts[stream_record.endpoint_id] = ep_cnt
                    sbx_cnt = self._sandbox_active_counts.get(stream_record.sandbox_id, 1) - 1
                    if sbx_cnt <= 0:
                        self._sandbox_active_counts.pop(stream_record.sandbox_id, None)
                    else:
                        self._sandbox_active_counts[stream_record.sandbox_id] = sbx_cnt
                stream_record.done_event.set()

    def _build_upstream_headers(
        self,
        *,
        headers: list[tuple[str, str]],
        upstream_host: str,
        external_host: str,
        client_ip: str,
        is_upgrade: bool,
        is_chunked: bool,
        content_length: int | None,
    ) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = [("Host", upstream_host)]
        for k, v in headers:
            low = k.lower()
            if low in ("host", "cookie"):
                continue
            if low in _HOP_BY_HOP_HEADERS:
                continue
            if low in _STRIPPED_CLIENT_HEADERS or low.startswith("x-crab-preview-"):
                continue
            if low == "content-length":
                continue
            out.append((k, v))

        cleaned_cookie = _strip_preview_cookies(headers)
        if cleaned_cookie:
            out.append(("Cookie", cleaned_cookie))
        if content_length is not None:
            out.append(("Content-Length", str(content_length)))
        elif is_chunked:
            out.append(("Transfer-Encoding", "chunked"))

        out.append(("X-Forwarded-Host", external_host))
        out.append(("X-Forwarded-Proto", self._config.external_scheme))
        out.append(("X-Forwarded-For", client_ip))

        if is_upgrade:
            out.append(("Connection", "Upgrade"))
            out.append(("Upgrade", "websocket"))
        else:
            out.append(("Connection", "close"))
        return out

    def _scrub_response_headers(
        self,
        headers: list[tuple[str, str]],
        *,
        is_upgrade_101: bool,
    ) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for k, v in headers:
            low = k.lower()
            if low == "service-worker-allowed":
                continue
            if low.startswith("x-crab-preview-"):
                continue
            if low == "set-cookie" and _set_cookie_targets_preview(v):
                continue
            if is_upgrade_101:
                if low in ("keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers"):
                    continue
                out.append((k, v))
            else:
                if low in _HOP_BY_HOP_HEADERS and low != "transfer-encoding":
                    continue
                out.append((k, v))
        if not is_upgrade_101:
            out.append(("Connection", "close"))
        return out

    async def _forward_fixed_body(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        remaining: int,
    ) -> None:
        while remaining > 0:
            chunk = await asyncio.wait_for(
                reader.read(min(_RELAY_CHUNK_BYTES, remaining)),
                timeout=self._config.stream_idle_timeout_seconds,
            )
            if not chunk:
                raise ConnectionResetError("unexpected EOF reading request body")
            writer.write(chunk)
            await writer.drain()
            remaining -= len(chunk)

    async def _forward_chunked_body(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        max_bytes: int,
    ) -> bool:
        total = 0
        while True:
            size_line = await asyncio.wait_for(
                reader.readline(),
                timeout=self._config.stream_idle_timeout_seconds,
            )
            if not size_line:
                return False
            size_token = size_line.split(b";", 1)[0].strip()
            size = int(size_token, 16)
            total += size
            if total > max_bytes:
                return False
            writer.write(size_line)
            if size == 0:
                # Forward optional trailers up to blank CRLF.
                while True:
                    trailer = await asyncio.wait_for(
                        reader.readline(),
                        timeout=self._config.stream_idle_timeout_seconds,
                    )
                    writer.write(trailer)
                    if trailer in (b"\r\n", b"\n", b""):
                        break
                await writer.drain()
                return True
            data = await asyncio.wait_for(
                reader.readexactly(size + 2),
                timeout=self._config.stream_idle_timeout_seconds,
            )
            writer.write(data)
            await writer.drain()

    async def _forward_http_response(
        self,
        *,
        sandbox_id: str,
        method: str,
        up_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        try:
            resp_head = await self._read_http_head(
                up_reader, timeout=self._config.response_header_timeout_seconds
            )
        except (asyncio.TimeoutError, TimeoutError):
            await self._send_json(
                client_writer,
                504,
                {
                    "ok": False,
                    "error": "upstream response header timed out",
                    "error_type": "upstream_header_timeout",
                },
                extra_headers=[("X-Crab-Preview-Error", "upstream_header_timeout")],
            )
            return
        except ValueError:
            await self._send_json(
                client_writer,
                502,
                {"ok": False, "error": "malformed upstream response headers"},
                extra_headers=[("X-Crab-Preview-Error", "bad_upstream_response")],
            )
            return
        if resp_head is None:
            await self._send_json(
                client_writer,
                502,
                {"ok": False, "error": "upstream closed connection before response headers"},
                extra_headers=[("X-Crab-Preview-Error", "upstream_eof")],
            )
            return

        status_line, raw_headers = resp_head
        parts = status_line.split(" ", 2)
        if len(parts) < 2 or not parts[1].isdigit():
            await self._send_json(
                client_writer,
                502,
                {"ok": False, "error": "malformed upstream status line"},
            )
            return
        status_code = int(parts[1])
        scrubbed = self._scrub_response_headers(raw_headers, is_upgrade_101=False)
        out_lines = [status_line] + [f"{k}: {v}" for k, v in scrubbed]
        client_writer.write(("\r\n".join(out_lines) + "\r\n\r\n").encode("latin-1"))
        await client_writer.drain()

        if method == "HEAD" or (100 <= status_code < 200) or status_code in (204, 304):
            return

        is_chunked = any(
            k.lower() == "transfer-encoding" and "chunked" in v.lower()
            for k, v in raw_headers
        )
        resp_cl: int | None = None
        if not is_chunked:
            cl_raw = self._first_header(raw_headers, "content-length")
            if cl_raw is not None and cl_raw.strip().isdigit():
                resp_cl = int(cl_raw.strip())

        if is_chunked:
            while True:
                size_line = await asyncio.wait_for(
                    up_reader.readline(),
                    timeout=self._config.stream_idle_timeout_seconds,
                )
                if not size_line:
                    return
                client_writer.write(size_line)
                size_token = size_line.split(b";", 1)[0].strip()
                try:
                    size = int(size_token, 16)
                except ValueError:
                    await client_writer.drain()
                    return
                if size == 0:
                    while True:
                        trailer = await asyncio.wait_for(
                            up_reader.readline(),
                            timeout=self._config.stream_idle_timeout_seconds,
                        )
                        client_writer.write(trailer)
                        if trailer in (b"\r\n", b"\n", b""):
                            break
                    await client_writer.drain()
                    return
                data = await asyncio.wait_for(
                    up_reader.readexactly(size + 2),
                    timeout=self._config.stream_idle_timeout_seconds,
                )
                client_writer.write(data)
                await client_writer.drain()
                self._maybe_touch_sandbox(sandbox_id)
        elif resp_cl is not None:
            remaining = resp_cl
            while remaining > 0:
                chunk = await asyncio.wait_for(
                    up_reader.read(min(_RELAY_CHUNK_BYTES, remaining)),
                    timeout=self._config.stream_idle_timeout_seconds,
                )
                if not chunk:
                    return
                client_writer.write(chunk)
                await client_writer.drain()
                remaining -= len(chunk)
                self._maybe_touch_sandbox(sandbox_id)
        else:
            while True:
                chunk = await asyncio.wait_for(
                    up_reader.read(_RELAY_CHUNK_BYTES),
                    timeout=self._config.stream_idle_timeout_seconds,
                )
                if not chunk:
                    return
                client_writer.write(chunk)
                await client_writer.drain()
                self._maybe_touch_sandbox(sandbox_id)

    async def _handle_websocket_upgrade(
        self,
        *,
        sandbox_id: str,
        client_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
        up_reader: asyncio.StreamReader,
        up_writer: asyncio.StreamWriter,
    ) -> None:
        resp_head = await self._read_http_head(
            up_reader, timeout=self._config.response_header_timeout_seconds
        )
        if resp_head is None:
            await self._send_json(
                client_writer,
                502,
                {"ok": False, "error": "upstream closed connection during WebSocket handshake"},
            )
            return
        status_line, raw_headers = resp_head
        parts = status_line.split(" ", 2)
        status_code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 502
        is_101 = status_code == 101
        scrubbed = self._scrub_response_headers(raw_headers, is_upgrade_101=is_101)
        out_lines = [status_line] + [f"{k}: {v}" for k, v in scrubbed]
        client_writer.write(("\r\n".join(out_lines) + "\r\n\r\n").encode("latin-1"))
        await client_writer.drain()
        if not is_101:
            # Stream rejection body and close.
            while True:
                chunk = await asyncio.wait_for(
                    up_reader.read(_RELAY_CHUNK_BYTES),
                    timeout=self._config.stream_idle_timeout_seconds,
                )
                if not chunk:
                    return
                client_writer.write(chunk)
                await client_writer.drain()
            return

        async def _pump(
            src: asyncio.StreamReader, dst: asyncio.StreamWriter
        ) -> None:
            while True:
                data = await asyncio.wait_for(
                    src.read(_RELAY_CHUNK_BYTES),
                    timeout=self._config.stream_idle_timeout_seconds,
                )
                if not data:
                    return
                dst.write(data)
                await dst.drain()
                self._maybe_touch_sandbox(sandbox_id)

        t1 = asyncio.create_task(_pump(client_reader, up_writer))
        t2 = asyncio.create_task(_pump(up_reader, client_writer))
        try:
            _, pending = await asyncio.wait(
                {t1, t2}, return_when=asyncio.FIRST_COMPLETED
            )
            for p in pending:
                p.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        except asyncio.CancelledError:
            t1.cancel()
            t2.cancel()
            await asyncio.gather(t1, t2, return_exceptions=True)
            raise
