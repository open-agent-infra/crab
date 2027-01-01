"""crab-gateway — the service layer in front of a local crab daemon (S1).

The daemon stays the single-user root runtime; this process is the only
component meant to face a network. It authenticates bearer API keys,
resolves tenancy/ownership against its SQLite registry
(`crab.gateway.registry`), enforces per-tenant quotas, and translates
each authorized `/v1/...` request into a `DaemonClient` call — a 1:1
JSON facade over the daemon dispatch table, minus operator and
host-internal routes (`/shutdown` and `/runtime/write_bundle_spec`).

Running model:
  - Threaded HTTP server on loopback plaintext HTTP by default; TLS
    termination is a reverse proxy's job in v0. Internet exposure
    without a proxy is unsupported.
  - Per-call daemon timeouts: slow routes (checkpoint, fork, txn,
    merge, exec, create, kill) get a long budget so a CRIU dump cannot
    be killed mid-flight; fast routes fail fast.
  - Admin plane (tenants/keys/quotas) is local-only, served over the
    gateway's own Unix socket — never over the TCP listener.
  - Startup reconciliation: the daemon's boot identity (`/info` pid —
    the daemon exposes no dedicated boot id in v0) is compared against
    the last seen value; a mismatch marks every active row `lost`
    (410 SandboxLost, the pre-S5 honesty route). Pending rows are
    matched against daemon sandboxes by the `gateway_intent_id`
    metadata the gateway injects at create; unmatched pending rows are
    reaped. There is no periodic loop in v0 (design doc §10).

Auth semantics: missing/unknown/revoked key -> 401; authenticated but
not the owner -> 404, never 403 (don't leak existence). `/healthz` is
open.
"""
from __future__ import annotations

import ipaddress
import json
import logging
import os
import signal
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit

from ..daemon.transport import (
    FORBIDDEN_CLIENT_LAUNCH_METADATA_KEYS,
    DaemonClient,
    DaemonRequestError,
    serve_unix_socket,
)
from ..ids import CheckpointId, JobId, SandboxId
from ..resources import validate_claim
from .ports import PortManager
from .preview import PreviewConfig, PreviewServer, sanitize_next_path
from .registry import (
    EndpointConfigConflict,
    GatewayRegistry,
    PolicyRevisionConflict,
    QuotaExceeded,
)

logger = logging.getLogger(__name__)

API_PREFIX = "/v1"
"""Public API version prefix. `/v1` freezes when S2 ships; breaking
changes open `/v2` (design doc §5.1)."""

GATEWAY_INTENT_METADATA_KEY = "gateway_intent_id"
"""Metadata key the gateway injects into daemon create bodies so the
startup reconciliation pass can match pending registry rows to
daemon-side sandboxes (the daemon assigns sandbox ids, so the id itself
cannot be recorded before the create call)."""

DEFAULT_BIND_HOST = "127.0.0.1"
DEFAULT_BIND_PORT = 8700

ADMIN_SOCKET_NAME = "crab-gateway.sock"

_FAST_TIMEOUT_S = 30.0
"""Budget for control-plane reads and quick lifecycle calls."""

_SLOW_TIMEOUT_S = 900.0
"""Budget for daemon calls that legitimately block: CRIU dump/restore
(checkpoint, fork, txn begin/commit/abort), merges, exec with long task
timeouts, create (first image fetch), kill (chain materialization)."""

_CREATE_TIMEOUT_S = 1200.0
"""Cold-image create includes a bounded 600s pull plus export/rootfs setup."""

_RECLAIM_TIMEOUT_S = 1200.0
"""Budget for an idle lifecycle transition: it may first wait for a long
command/background checkpoint and then take another checkpoint itself."""

# Idle auto-reclaim. A sandbox that carries an idle_timeout and sees no
# activity on an _ACTIVITY_SUBPATH for that many seconds has idle_action
# applied. PAUSED vs STOPPED are distinct outcomes (see SandboxState):
# `pause` freezes the cgroup (resume() continues); `stop` terminates the
# processes (start()/restore() to bring back); `checkpoint_stop` snapshots
# process state first; `kill` destroys the sandbox.
IDLE_ACTIONS = ("pause", "stop", "checkpoint_stop", "kill")
DEFAULT_IDLE_ACTION = "stop"
_ACTIVITY_SUBPATHS = {
    "/exec",
    "/guest-op",
    "/action",
    "/checkpoints",
    "/checkpoints/{checkpoint_id}/restore",
    "/start",
    "/resume",
}


class _GatewayActivityGate:
    """Coordinate tenant activity with automatic idle reclaim.

    Activity-bearing requests may overlap one another, but an idle reclaim is
    exclusive. The reaper never waits for activity: a busy sandbox is skipped
    until the next pass. Once reclaim owns the gate, new activity waits for
    the lifecycle transition to finish, matching the daemon's lifecycle gate.

    This gate is intentionally process-local. ``GatewayServer`` is a single
    process with threaded listeners; the SQLite registry remains the durable
    source of activity timestamps across restarts.
    """

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._states: dict[str, dict[str, int | bool]] = {}

    def _state_locked(self, sandbox_id: str) -> dict[str, int | bool]:
        state = self._states.get(sandbox_id)
        if state is None:
            state = {"activities": 0, "reclaim": False}
            self._states[sandbox_id] = state
        return state

    @contextmanager
    def activity(self, sandbox_id: str) -> Iterator[None]:
        with self._condition:
            state = self._state_locked(sandbox_id)
            while bool(state["reclaim"]):
                self._condition.wait()
            state["activities"] = int(state["activities"]) + 1
        try:
            yield
        finally:
            with self._condition:
                state = self._state_locked(sandbox_id)
                state["activities"] = max(0, int(state["activities"]) - 1)
                self._condition.notify_all()

    @contextmanager
    def reclaim_if_available(self, sandbox_id: str) -> Iterator[bool]:
        """Try to claim reclaim ownership without waiting for activity."""
        acquired = False
        with self._condition:
            state = self._state_locked(sandbox_id)
            if not bool(state["reclaim"]) and int(state["activities"]) == 0:
                state["reclaim"] = True
                acquired = True
        try:
            yield acquired
        finally:
            if acquired:
                with self._condition:
                    state = self._state_locked(sandbox_id)
                    state["reclaim"] = False
                    self._condition.notify_all()


def _idle_timeout_expired(row: dict[str, Any], now_ts: float) -> bool:
    timeout = row.get("idle_timeout")
    if timeout is None:
        return False
    baseline = row.get("last_activity") or row.get("created_at")
    try:
        baseline_ts = datetime.fromisoformat(str(baseline)).timestamp()
        timeout_s = float(timeout)
    except (ValueError, TypeError):
        return False
    return now_ts - baseline_ts >= timeout_s


def _parse_idle_timeout(raw: Any) -> float | None:
    """Parse an idle timeout (seconds). Returns None to disable idle reclaim
    for absent or non-positive values; malformed non-numeric input is a 400."""
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise _BadRequest(f"idle_timeout must be a number of seconds, got {raw!r}")
    return value if value > 0 else None


def _parse_idle_action(raw: Any) -> str | None:
    """Validate an optional idle action at every public entry point."""
    if raw is None:
        return None
    if not isinstance(raw, str) or raw not in IDLE_ACTIONS:
        raise _BadRequest(
            f"idle_action must be one of {', '.join(IDLE_ACTIONS)}; got {raw!r}"
        )
    return raw


def _idle_reclaim_checkpoint_id(row: dict[str, Any], action: str) -> str | None:
    """Return the durable checkpoint id for one idle reclaim episode.

    A gateway crash or an uncertain daemon response must not mint a second
    checkpoint on the retry. Reuse the prior id while no newer activity has
    started a fresh idle episode; otherwise allocate a new one.
    """
    if action != "checkpoint_stop":
        return None
    prior_id = row.get("last_idle_checkpoint_id")
    if (
        prior_id
        and row.get("last_idle_action") == action
        and row.get("last_idle_status") in {"in_progress", "failed"}
    ):
        last_activity = row.get("last_activity")
        last_reclaim = row.get("last_idle_reclaim_at")
        activity_after_reclaim = False
        if last_activity and last_reclaim:
            try:
                activity_after_reclaim = datetime.fromisoformat(
                    str(last_activity)
                ) > datetime.fromisoformat(str(last_reclaim))
            except (TypeError, ValueError):
                # Malformed legacy timestamps should favor idempotency: keep
                # the durable id instead of risking a duplicate checkpoint.
                activity_after_reclaim = False
        if not activity_after_reclaim:
            return str(prior_id)
    return str(CheckpointId.new())


def default_data_dir() -> Path:
    """Registry/state directory: `$CRAB_GATEWAY_DATA_DIR` first, then
    `/var/lib/crab/gateway` for root and the XDG data dir otherwise."""
    explicit = os.environ.get("CRAB_GATEWAY_DATA_DIR")
    if explicit:
        return Path(explicit).expanduser().resolve()
    if os.geteuid() == 0:
        return Path("/var/lib/crab/gateway")
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
    return (base / "crab" / "gateway").resolve()


def default_admin_socket_path() -> Path:
    """Admin-plane Unix socket path; mirrors the daemon's
    `default_socket_path()` convention with the gateway's own name."""
    explicit = os.environ.get("CRAB_GATEWAY_SOCKET")
    if explicit:
        return Path(explicit).expanduser().resolve()
    if os.geteuid() == 0:
        base = Path("/run/crab")
    else:
        xdg = os.environ.get("XDG_RUNTIME_DIR")
        base = Path(xdg).expanduser() if xdg else Path.home() / ".cache" / "crab"
        base = base / "crab"
    return (base / ADMIN_SOCKET_NAME).resolve()


# ---------------------------------------------------------------------------
# Error taxonomy — one exception per HTTP outcome, mirroring the daemon's
# handler style.
# ---------------------------------------------------------------------------


class _BadRequest(Exception):
    pass


class _Forbidden(Exception):
    def __init__(self, message: str, *, error_type: str = "forbidden") -> None:
        super().__init__(message)
        self.error_type = error_type


class _ServiceUnavailable(Exception):
    def __init__(self, message: str, *, error_type: str = "service_unavailable") -> None:
        super().__init__(message)
        self.error_type = error_type


class _Unauthorized(Exception):
    pass


class _NotFound(Exception):
    pass


class _SandboxLost(Exception):
    """The row is `lost`: the daemon restarted (pre-S5) and the sandbox
    is gone. 410, `error_type: sandbox_lost` — never a phantom 200."""


class _DaemonUnreachable(Exception):
    """The daemon socket is missing or refusing — 502 per request."""


class _GatewayTimeout(Exception):
    """A daemon call outlived its per-route budget — 504. The daemon may
    still complete the operation; the client must reconcile via reads."""


class _DaemonError(Exception):
    """The daemon answered >= 400. Relayed verbatim (status + body) so
    the facade stays a provable passthrough — error shapes reaching the
    SDK are the daemon's own."""

    def __init__(self, cause: DaemonRequestError) -> None:
        super().__init__(str(cause))
        self.status_code = cause.status_code
        self.body = cause.body


def _port_forward_guest_ip(
    sandbox_id: str, metadata: dict[str, Any]
) -> str:
    """Return the daemon-owned guest address for a safe port-forward target.

    A host-network sandbox has no address that identifies only that sandbox.
    Falling back to 127.0.0.1 would target the gateway host and could expose a
    service owned by another sandbox or the host itself.
    """

    network_mode = str(metadata.get("network_mode") or "").strip().lower()
    namespace_path = metadata.get("network_namespace_path")
    if (
        network_mode != "isolated"
        or not isinstance(namespace_path, str)
        or not namespace_path
    ):
        raise _BadRequest(
            f"port exposure requires an isolated network namespace; "
            f"sandbox {sandbox_id} uses network_mode={network_mode or 'unknown'}"
        )
    raw_guest_ip = metadata.get("guest_ip")
    if not isinstance(raw_guest_ip, str) or not raw_guest_ip.strip():
        raise _BadRequest(
            f"isolated sandbox {sandbox_id} has no guest_ip for port exposure"
        )
    try:
        guest_ip = ipaddress.ip_address(raw_guest_ip.strip())
    except ValueError as exc:
        raise _BadRequest(
            f"isolated sandbox {sandbox_id} has invalid guest_ip={raw_guest_ip!r}"
        ) from exc
    return str(guest_ip)


def _extract_daemon_sandbox_view(
    raw: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    """Extract normalized ``(status, metadata)`` from a daemon sandbox payload.

    Accepts both ``GET /sandboxes/{id}`` responses (which carry ``description``
    and optional ``runtime_state``) and ``GET /sandboxes`` listing rows.
    """
    status = ""
    runtime_state = raw.get("runtime_state")
    if isinstance(runtime_state, dict):
        rs_status = str(runtime_state.get("status") or "").strip().lower()
        if rs_status and rs_status != "unknown":
            status = rs_status
    description = raw.get("description")
    if not status and isinstance(description, dict):
        desc_status = str(description.get("status") or "").strip().lower()
        if desc_status and desc_status != "unknown":
            status = desc_status
    if not status:
        raw_status = str(raw.get("status") or "").strip().lower()
        if raw_status and raw_status != "unknown":
            status = raw_status
    if not status:
        status = "running"

    if isinstance(description, dict):
        metadata = description.get("metadata") or {}
    else:
        metadata = raw.get("metadata") or {}
    if not isinstance(metadata, dict):
        metadata = {}
    return status, metadata


# ---------------------------------------------------------------------------
# Tenant-facing routes.
# ---------------------------------------------------------------------------


def _parse_sandbox_id(value: object, *, field: str = "sandbox_id") -> SandboxId:
    if not isinstance(value, str):
        raise _BadRequest(f"{field} must be a string")
    try:
        return SandboxId(value)
    except ValueError as exc:
        raise _BadRequest(str(exc)) from exc


def _parse_checkpoint_id(value: object, *, field: str = "checkpoint_id") -> CheckpointId:
    if not isinstance(value, str):
        raise _BadRequest(f"{field} must be a string")
    try:
        return CheckpointId(value)
    except ValueError as exc:
        raise _BadRequest(str(exc)) from exc


def _parse_job_id(value: object, *, field: str = "job_id") -> JobId:
    if not isinstance(value, str):
        raise _BadRequest(f"{field} must be a string")
    try:
        return JobId(value)
    except ValueError as exc:
        raise _BadRequest(str(exc)) from exc


def _validate_path_ids(variables: dict[str, str] | None) -> None:
    if not variables:
        return
    if "sandbox_id" in variables:
        _parse_sandbox_id(variables["sandbox_id"])
    if "checkpoint_id" in variables:
        _parse_checkpoint_id(variables["checkpoint_id"])
    if "job_id" in variables:
        _parse_job_id(variables["job_id"])


class _GatewayRoutes:
    """Handlers for the `/v1` facade. Uniform signature
    `fn(tenant_id, body, *, path, **variables)`; open routes receive
    `tenant_id=None`."""

    def __init__(self, gateway: "GatewayServer") -> None:
        self._gateway = gateway

    # ----- open -----------------------------------------------------------

    def healthz(self, tenant_id: str | None, body: dict[str, Any], **_: Any) -> dict[str, Any]:
        return self._gateway.proxy("GET", "/healthz", None, _FAST_TIMEOUT_S)

    # ----- control plane ----------------------------------------------------

    def info(self, tenant_id: str | None, body: dict[str, Any], **_: Any) -> dict[str, Any]:
        assert tenant_id is not None
        raw = self._gateway.proxy("GET", "/info", None, _FAST_TIMEOUT_S)
        # Redaction is a whitelist: host paths, pids, bridge IPs and
        # internal service URLs never cross the tenant boundary.
        return {
            "ok": bool(raw.get("ok", True)),
            "version": raw.get("version"),
            "runtime": raw.get("runtime"),
            "default_image": raw.get("default_image"),
            "sandbox_network_default": raw.get("sandbox_network_default"),
            "sandbox_count": self._gateway.registry.live_count(tenant_id),
        }

    def list_sandboxes(
        self, tenant_id: str | None, body: dict[str, Any], **_: Any
    ) -> dict[str, Any]:
        assert tenant_id is not None
        owned = {
            row["sandbox_id"]
            for row in self._gateway.registry.list_sandboxes(tenant_id, statuses=("active",))
        }
        raw = self._gateway.proxy("GET", "/sandboxes", None, _FAST_TIMEOUT_S)
        rows = [row for row in raw.get("sandboxes") or [] if row.get("sandbox_id") in owned]
        return {"ok": True, "sandboxes": rows}

    # ----- create / kill / fork — the routes that touch ownership ----------

    def launch_sandbox(
        self, tenant_id: str | None, body: dict[str, Any], **_: Any
    ) -> dict[str, Any]:
        assert tenant_id is not None
        name_raw = body.get("name")
        name = name_raw if isinstance(name_raw, str) else None
        raw_metadata = body.get("metadata")
        if raw_metadata is not None and not isinstance(raw_metadata, dict):
            raise _BadRequest("metadata must be a JSON object")
        metadata = dict(raw_metadata or {})
        forbidden = sorted(FORBIDDEN_CLIENT_LAUNCH_METADATA_KEYS.intersection(metadata))
        if forbidden:
            raise _BadRequest(
                "client launch metadata must not specify internal runtime keys: "
                + ", ".join(forbidden)
            )
        if "sandbox_id" in metadata and metadata["sandbox_id"] is not None:
            metadata["sandbox_id"] = str(
                _parse_sandbox_id(metadata["sandbox_id"], field="metadata.sandbox_id")
            )
        # S3: the SDK ships the normalized resources claim in the launch
        # metadata; re-validate at the trust boundary (malformed -> 400).
        try:
            claim = validate_claim(metadata.get("resources"))
        except ValueError as exc:
            raise _BadRequest(f"invalid resources: {exc}") from exc
        idle_timeout = _parse_idle_timeout(metadata.get("idle_timeout"))
        idle_action = _parse_idle_action(metadata.get("idle_action"))
        # Phase one: durable intent + quota gate (409 on exhaustion),
        # including the per-tenant aggregate resource caps.
        intent_id = self._gateway.registry.begin_create(tenant_id, name=name, resources=claim)
        daemon_body = dict(body)
        metadata[GATEWAY_INTENT_METADATA_KEY] = intent_id
        daemon_body["metadata"] = metadata
        try:
            result = self._gateway.proxy(
                "POST", "/sandboxes", daemon_body, _CREATE_TIMEOUT_S
            )
        except (_DaemonError, _DaemonUnreachable):
            # The daemon answered with an error or was never reached —
            # no sandbox exists, so the intent row can be reaped now.
            self._gateway.registry.abort_create(intent_id)
            raise
        except _GatewayTimeout:
            # The create may still land daemon-side. Keep the pending row;
            # the next startup reconciliation pass resolves it either way.
            raise
        sandbox_id = str(result.get("sandbox_id") or "")
        if not sandbox_id:
            self._gateway.registry.abort_create(intent_id)
            raise _BadRequest("daemon create returned no sandbox_id")
        # Phase two: flip pending -> active under the daemon-assigned id.
        self._gateway.registry.complete_create(intent_id, sandbox_id)
        if idle_timeout is not None:
            self._gateway.registry.set_idle_policy(
                sandbox_id, idle_timeout, idle_action or DEFAULT_IDLE_ACTION
            )
        return result

    def kill_sandbox(
        self, tenant_id: str | None, body: dict[str, Any], *, sandbox_id: str, **_: Any
    ) -> dict[str, Any]:
        assert tenant_id is not None
        self._gateway.require_owned(tenant_id, sandbox_id)
        # S4 / #15: release port allocations and preview endpoints before killing
        self._gateway.release_sandbox_ingress(sandbox_id)
        result = self._gateway.proxy(
            "DELETE", f"/sandboxes/{sandbox_id}", None, _SLOW_TIMEOUT_S
        )
        self._gateway.registry.set_status(sandbox_id, "killed")
        return result

    def set_idle(
        self, tenant_id: str | None, body: dict[str, Any], *, sandbox_id: str, **_: Any
    ) -> dict[str, Any]:
        """Set/replace a sandbox's idle-reclaim policy and reset its activity
        clock (E2B-style ``set_timeout`` / Daytona keep-alive)."""
        assert tenant_id is not None
        self._gateway.require_owned(tenant_id, sandbox_id)
        with self._gateway._activity_gate.activity(sandbox_id):
            idle_timeout = _parse_idle_timeout((body or {}).get("idle_timeout"))
            idle_action = _parse_idle_action((body or {}).get("idle_action"))
            self._gateway.registry.set_idle_policy(sandbox_id, idle_timeout, idle_action)
            return self._idle_response(sandbox_id)

    def get_idle(
        self, tenant_id: str | None, body: dict[str, Any], *, sandbox_id: str, **_: Any
    ) -> dict[str, Any]:
        """Return the current idle policy and latest automatic reclaim result."""
        assert tenant_id is not None
        self._gateway.require_owned(tenant_id, sandbox_id)
        return self._idle_response(sandbox_id)

    def _idle_response(self, sandbox_id: str) -> dict[str, Any]:
        row = self._gateway.registry.get_idle_policy(sandbox_id)
        if row is None:
            raise _NotFound(f"unknown sandbox: {sandbox_id}")
        last_reclaim = None
        if row.get("last_idle_status") is not None:
            last_reclaim = {
                "action": row.get("last_idle_action"),
                "status": row.get("last_idle_status"),
                "checkpoint_id": row.get("last_idle_checkpoint_id"),
                "at": row.get("last_idle_reclaim_at"),
                "error": row.get("last_idle_error"),
            }
        return {
            "ok": True,
            "sandbox_id": sandbox_id,
            "idle_timeout": row.get("idle_timeout"),
            "idle_action": row.get("idle_action"),
            "last_activity": row.get("last_activity"),
            "last_reclaim": last_reclaim,
        }

    def fork_sandbox(
        self, tenant_id: str | None, body: dict[str, Any], *, sandbox_id: str, **_: Any
    ) -> dict[str, Any]:
        assert tenant_id is not None
        _parse_sandbox_id(sandbox_id)
        if body.get("checkpoint_id") is not None:
            _parse_checkpoint_id(body.get("checkpoint_id"))
        source_row = self._gateway.require_owned(tenant_id, sandbox_id)
        with self._gateway._activity_gate.activity(sandbox_id):
            # Fork is source activity. Touch before the long daemon call so a
            # concurrent reaper sees it, and again before releasing the
            # activity gate so a long fork gets a full idle window.
            self._gateway.registry.touch(sandbox_id)
            try:
                count = int(body.get("count", 1))
            except (TypeError, ValueError):
                count = 1  # malformed counts are the daemon's 400 to give
            # Forks create sandboxes, so they hit the same quota gate as
            # create. Children inherit the source's resource claim (§4 S3 —
            # forks copy the source's limits), so each child counts it against
            # the aggregate caps. Children are registered post-hoc (their ids
            # are daemon-assigned), not two-phase — see the design doc.
            claim = dict(source_row.get("resources") or {})
            idle_timeout = source_row.get("idle_timeout")
            idle_action = source_row.get("idle_action")
            self._gateway.registry.ensure_capacity(
                tenant_id, additional=max(count, 0), resources=claim
            )
            try:
                result = self._gateway.proxy(
                    "POST", f"/sandboxes/{sandbox_id}/fork", body, _SLOW_TIMEOUT_S
                )
            finally:
                self._gateway.registry.touch(sandbox_id)
            for fork in result.get("forks") or []:
                fork_id = fork.get("sandbox_id")
                if fork_id:
                    self._gateway.registry.register_sandbox(
                        tenant_id,
                        str(fork_id),
                        resources=claim,
                        idle_timeout=idle_timeout,
                        idle_action=idle_action,
                    )
        return result

    # ----- port exposure (S4) -----------------------------------------------

    _MAX_PORTS_PER_TENANT = 10

    def expose_port(
        self,
        tenant_id: str | None,
        body: dict[str, Any],
        *,
        sandbox_id: str,
        request_host: str | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        assert tenant_id is not None
        self._gateway.require_owned(tenant_id, sandbox_id)
        guest_port = body.get("port")
        if guest_port is None:
            raise _BadRequest("missing 'port' in body")
        try:
            guest_port = int(guest_port)
        except (TypeError, ValueError):
            raise _BadRequest("'port' must be an integer")
        if not (1 <= guest_port <= 65535):
            raise _BadRequest("'port' must be between 1 and 65535")
        # Resolve and validate the daemon-owned network identity before
        # allocating any host resource. Host-network sandboxes share the
        # gateway host's address space and therefore have no safe per-sandbox
        # forwarding target.
        state, snap_epoch, _ = self._gateway._begin_ingress_observer(
            sandbox_id, exposer=True
        )
        need_resync = False
        result: dict[str, Any] | None = None
        try:
            raw = self._gateway.proxy(
                "GET", f"/sandboxes/{sandbox_id}", None, _FAST_TIMEOUT_S
            )
            status, metadata = _extract_daemon_sandbox_view(raw)
            guest_ip = _port_forward_guest_ip(sandbox_id, metadata)

            with state.lock:
                actively_fenced, stale = self._gateway._check_ingress_observer(
                    state, snap_epoch, mark_pending_if_fenced=True
                )
                with self._gateway._ingress_fence_lock:
                    has_active_fence = state.active_fences > 0
                suspended = (status != "running") or actively_fenced

                # Idempotent contract: repeating expose(port) for an already exposed
                # (sandbox_id, guest_port) refreshes its target & running/suspended
                # state and returns the existing host_port without consuming quota or
                # spawning a duplicate forwarder.
                existing = self._gateway.registry.get_port_allocation(sandbox_id, guest_port)
                if existing is not None:
                    existing_host_port = int(existing["host_port"])
                    fwd = self._gateway.port_manager.get_forwarder(existing_host_port)
                    if not stale:
                        if existing.get("guest_ip") != guest_ip:
                            self._gateway.registry.update_port_guest_ip(
                                sandbox_id, guest_port, guest_ip
                            )
                        if fwd is None:
                            self._gateway.port_manager.rehydrate(
                                existing_host_port,
                                guest_ip,
                                guest_port,
                                sandbox_id=sandbox_id,
                                suspended=suspended,
                            )
                        elif suspended:
                            fwd.suspend()
                        else:
                            fwd.activate(guest_ip)
                    else:
                        if fwd is None:
                            self._gateway.port_manager.rehydrate(
                                existing_host_port,
                                str(existing.get("guest_ip") or guest_ip),
                                guest_port,
                                sandbox_id=sandbox_id,
                                suspended=True,
                            )
                        elif actively_fenced:
                            fwd.suspend()
                        if not has_active_fence:
                            need_resync = True
                    result = {
                        "ok": True,
                        "host_port": existing_host_port,
                        "guest_port": guest_port,
                        "url": self._gateway.public_port_url(existing_host_port, request_host),
                    }
                else:
                    # Quota check
                    count = self._gateway.registry.count_tenant_ports(tenant_id)
                    if count >= self._MAX_PORTS_PER_TENANT:
                        raise QuotaExceeded(
                            f"port quota exceeded for tenant {tenant_id}",
                            {"max_ports": self._MAX_PORTS_PER_TENANT, "current_ports": count},
                        )
                    # Allocate host port and start forwarder. If our daemon
                    # snapshot went stale while a transition occurred, start
                    # suspended and immediately resync once unlocked.
                    alloc_suspended = suspended or stale
                    if stale and not has_active_fence:
                        need_resync = True
                    host_port = self._gateway.port_manager.allocate(
                        sandbox_id, guest_ip, guest_port, suspended=alloc_suspended
                    )
                    try:
                        self._gateway.registry.allocate_port(
                            sandbox_id, tenant_id, guest_port, host_port, guest_ip=guest_ip
                        )
                    except sqlite3.IntegrityError:
                        # Concurrent expose_port raced and won the UNIQUE constraint:
                        # stop our duplicate forwarder and return the winner idempotently.
                        self._gateway.port_manager.release(host_port)
                        winner = self._gateway.registry.get_port_allocation(sandbox_id, guest_port)
                        if winner is None:
                            raise
                        winner_host_port = int(winner["host_port"])
                        result = {
                            "ok": True,
                            "host_port": winner_host_port,
                            "guest_port": guest_port,
                            "url": self._gateway.public_port_url(winner_host_port, request_host),
                        }
                    except Exception:
                        self._gateway.port_manager.release(host_port)
                        raise
                    else:
                        result = {
                            "ok": True,
                            "host_port": host_port,
                            "guest_port": guest_port,
                            "url": self._gateway.public_port_url(host_port, request_host),
                        }
        finally:
            self._gateway._end_ingress_observer(sandbox_id, state, exposer=True)
        if need_resync:
            self._gateway._best_effort_sync_sandbox_ingress(sandbox_id)
            assert result is not None
            expected_hp = int(result["host_port"])
            with state.lock:
                current_alloc = self._gateway.registry.get_port_allocation(
                    sandbox_id, guest_port
                )
                fwd = self._gateway.port_manager.get_forwarder(expected_hp)
                owner = self._gateway.port_manager.get_port_owner(expected_hp)
                valid = (
                    current_alloc is not None
                    and int(current_alloc["host_port"]) == expected_hp
                    and fwd is not None
                    and owner == sandbox_id
                )
            if not valid:
                raise _BadRequest(
                    f"sandbox {sandbox_id} ingress was revoked during port exposure"
                )
        assert result is not None
        return result

    def list_ports(
        self,
        tenant_id: str | None,
        body: dict[str, Any],
        *,
        sandbox_id: str,
        request_host: str | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        assert tenant_id is not None
        self._gateway.require_owned(tenant_id, sandbox_id)
        ports = self._gateway.registry.list_ports(sandbox_id)
        enriched = [
            {
                **p,
                "url": self._gateway.public_port_url(int(p["host_port"]), request_host),
            }
            for p in ports
        ]
        return {"ok": True, "ports": enriched}

    def release_port(
        self, tenant_id: str | None, body: dict[str, Any], *, sandbox_id: str, guest_port: str, **_: Any
    ) -> dict[str, Any]:
        assert tenant_id is not None
        self._gateway.require_owned(tenant_id, sandbox_id)
        try:
            gp = int(guest_port)
        except (TypeError, ValueError):
            raise _BadRequest("invalid guest_port")
        state, _, _ = self._gateway._begin_ingress_observer(sandbox_id)
        try:
            with state.lock:
                host_port = self._gateway.registry.release_port(sandbox_id, gp)
                if host_port is None:
                    raise _NotFound(f"no allocation for port {gp}")
                self._gateway.port_manager.release(host_port)
            return {"ok": True, "released_host_port": host_port}
        finally:
            self._gateway._end_ingress_observer(sandbox_id, state)

    # ----- authenticated HTTPS preview endpoints (issue #15) ---------------

    def _require_preview_server(self) -> PreviewServer:
        srv = self._gateway.preview_server
        if srv is None:
            raise _ServiceUnavailable(
                "authenticated HTTPS preview endpoints are not configured on this gateway "
                "(start crab-gateway with --preview-domain / $CRAB_PREVIEW_DOMAIN)",
                error_type="preview_not_configured",
            )
        return srv

    @staticmethod
    def _parse_strict_port(raw_port: Any) -> int:
        if raw_port is None:
            raise _BadRequest("missing 'port' in body")
        if isinstance(raw_port, bool) or not isinstance(raw_port, int):
            raise _BadRequest("'port' must be an integer between 1 and 65535")
        if not (1 <= raw_port <= 65535):
            raise _BadRequest("'port' must be between 1 and 65535")
        return raw_port

    @staticmethod
    def _parse_access(raw_access: Any, *, preview: PreviewServer) -> str:
        if raw_access is None:
            return "private"
        if not isinstance(raw_access, str) or raw_access not in ("private", "public"):
            raise _BadRequest("'access' must be 'private' or 'public'")
        if raw_access == "public" and not preview.config.allow_public:
            raise _Forbidden(
                "public preview endpoints are disabled by gateway policy",
                error_type="public_endpoints_disabled",
            )
        return raw_access

    @staticmethod
    def _parse_preserve_host(raw: Any, *, default: bool = False) -> bool:
        if raw is None:
            return default
        if not isinstance(raw, bool):
            raise _BadRequest("'preserve_host' must be a boolean")
        return raw

    def _format_endpoint(
        self,
        row: dict[str, Any],
        preview: PreviewServer,
        *,
        daemon_status: str,
    ) -> dict[str, Any]:
        is_running = daemon_status == "running"
        unavailable_reason = None
        if not is_running:
            if daemon_status == "paused":
                unavailable_reason = "sandbox_paused"
            elif daemon_status in ("stopped", "exited"):
                unavailable_reason = "sandbox_stopped"
            else:
                unavailable_reason = "runtime_transition"
        return {
            "id": row["endpoint_id"],
            "port": int(row["guest_port"]),
            "url": preview.endpoint_url(int(row["guest_port"]), row["route_id"]),
            "access": row["access"],
            "status": "ready" if is_running else "unavailable",
            "unavailable_reason": unavailable_reason,
            "policy_revision": int(row["policy_revision"]),
            "preserve_host": bool(row["preserve_host"]),
            "created_at": row["created_at"],
        }

    def expose_endpoint(
        self, tenant_id: str | None, body: dict[str, Any], *, sandbox_id: str, **_: Any
    ) -> dict[str, Any]:
        assert tenant_id is not None
        preview = self._require_preview_server()
        sbx_row = self._gateway.require_owned(tenant_id, sandbox_id)
        incarnation_id = str(sbx_row.get("incarnation_id") or "")
        guest_port = self._parse_strict_port(body.get("port"))
        upstream_protocol = body.get("upstream_protocol", "http")
        if upstream_protocol != "http":
            raise _BadRequest("only upstream_protocol='http' is supported")
        access = self._parse_access(body.get("access"), preview=preview)
        preserve_host = self._parse_preserve_host(body.get("preserve_host"), default=False)

        state, snap_epoch, _ = self._gateway._begin_ingress_observer(
            sandbox_id, exposer=True
        )
        need_resync = False
        try:
            raw = self._gateway.proxy(
                "GET", f"/sandboxes/{sandbox_id}", None, _FAST_TIMEOUT_S
            )
            daemon_status, metadata = _extract_daemon_sandbox_view(raw)
            guest_ip = _port_forward_guest_ip(sandbox_id, metadata)

            with state.lock:
                actively_fenced, stale = self._gateway._check_ingress_observer(
                    state, snap_epoch, mark_pending_if_fenced=True
                )
                with self._gateway._ingress_fence_lock:
                    has_active_fence = state.active_fences > 0
                row, created = self._gateway.registry.create_or_get_preview_endpoint(
                    tenant_id=tenant_id,
                    sandbox_id=sandbox_id,
                    incarnation_id=incarnation_id,
                    guest_port=guest_port,
                    access=access,
                    preserve_host=preserve_host,
                    guest_ip=guest_ip,
                    max_per_tenant=preview.config.endpoint_quota_per_tenant,
                    max_per_sandbox=preview.config.endpoint_quota_per_sandbox,
                )
                if not stale:
                    preview.register_or_update_sandbox(
                        sandbox_id,
                        guest_ip,
                        running=(daemon_status == "running") and not actively_fenced,
                    )
                elif has_active_fence:
                    preview.register_or_update_sandbox(
                        sandbox_id, guest_ip, running=False
                    )
                    daemon_status = "transitioning"
                else:
                    # Stale snapshot after a concurrent transition completed, or
                    # pending promotion reconciliation still unresolved: do not
                    # activate prematurely; resync below.
                    if actively_fenced:
                        preview.register_or_update_sandbox(
                            sandbox_id, guest_ip, running=False
                        )
                    need_resync = True
        finally:
            self._gateway._end_ingress_observer(sandbox_id, state, exposer=True)
        if need_resync:
            synced_status, _ = self._gateway._best_effort_sync_sandbox_ingress(sandbox_id)
            active_row = self._gateway.registry.resolve_preview_endpoint(
                sandbox_id, incarnation_id, row["endpoint_id"]
            )
            if active_row is None:
                raise _BadRequest(
                    f"sandbox {sandbox_id} ingress was revoked during endpoint exposure"
                )
            row = active_row
            daemon_status = synced_status if synced_status is not None else "transitioning"
        return {
            "ok": True,
            "endpoint": self._format_endpoint(row, preview, daemon_status=daemon_status),
        }

    def list_endpoints(
        self, tenant_id: str | None, body: dict[str, Any], *, sandbox_id: str, **_: Any
    ) -> dict[str, Any]:
        assert tenant_id is not None
        preview = self._require_preview_server()
        sbx_row = self._gateway.require_owned(tenant_id, sandbox_id)
        incarnation_id = str(sbx_row.get("incarnation_id") or "")
        rows = self._gateway.registry.list_preview_endpoints(
            sandbox_id, incarnation_id=incarnation_id
        )
        daemon_status = "running"
        if rows:
            try:
                raw = self._gateway.proxy(
                    "GET", f"/sandboxes/{sandbox_id}", None, _FAST_TIMEOUT_S
                )
                daemon_status, _ = _extract_daemon_sandbox_view(raw)
            except Exception:
                daemon_status = "unknown"
        return {
            "ok": True,
            "endpoints": [
                self._format_endpoint(r, preview, daemon_status=daemon_status)
                for r in rows
            ],
        }

    def get_endpoint(
        self,
        tenant_id: str | None,
        body: dict[str, Any],
        *,
        sandbox_id: str,
        endpoint_ref: str,
        **_: Any,
    ) -> dict[str, Any]:
        assert tenant_id is not None
        preview = self._require_preview_server()
        sbx_row = self._gateway.require_owned(tenant_id, sandbox_id)
        incarnation_id = str(sbx_row.get("incarnation_id") or "")
        row = self._gateway.registry.resolve_preview_endpoint(
            sandbox_id, incarnation_id, endpoint_ref
        )
        if row is None:
            raise _NotFound(f"unknown preview endpoint: {endpoint_ref}")
        daemon_status = "running"
        try:
            raw = self._gateway.proxy(
                "GET", f"/sandboxes/{sandbox_id}", None, _FAST_TIMEOUT_S
            )
            daemon_status, _ = _extract_daemon_sandbox_view(raw)
        except Exception:
            daemon_status = "unknown"
        return {
            "ok": True,
            "endpoint": self._format_endpoint(row, preview, daemon_status=daemon_status),
        }

    def update_endpoint(
        self,
        tenant_id: str | None,
        body: dict[str, Any],
        *,
        sandbox_id: str,
        endpoint_ref: str,
        **_: Any,
    ) -> dict[str, Any]:
        assert tenant_id is not None
        preview = self._require_preview_server()
        sbx_row = self._gateway.require_owned(tenant_id, sandbox_id)
        incarnation_id = str(sbx_row.get("incarnation_id") or "")

        access = None
        if "access" in body and body["access"] is not None:
            access = self._parse_access(body["access"], preview=preview)
        preserve_host = None
        if "preserve_host" in body and body["preserve_host"] is not None:
            preserve_host = self._parse_preserve_host(body["preserve_host"])
        expected_rev = body.get("expected_policy_revision")
        if expected_rev is not None:
            if isinstance(expected_rev, bool) or not isinstance(expected_rev, int):
                raise _BadRequest("'expected_policy_revision' must be an integer")

        updated, access_changed = self._gateway.registry.update_preview_endpoint(
            sandbox_id=sandbox_id,
            incarnation_id=incarnation_id,
            endpoint_ref=endpoint_ref,
            access=access,
            preserve_host=preserve_host,
            expected_policy_revision=expected_rev,
        )
        if updated is None:
            raise _NotFound(f"unknown preview endpoint: {endpoint_ref}")
        if access_changed:
            preview.note_endpoint_policy_updated(
                updated["endpoint_id"], int(updated["policy_revision"])
            )
        daemon_status = "running"
        try:
            raw = self._gateway.proxy(
                "GET", f"/sandboxes/{sandbox_id}", None, _FAST_TIMEOUT_S
            )
            daemon_status, _ = _extract_daemon_sandbox_view(raw)
        except Exception:
            daemon_status = "unknown"
        return {
            "ok": True,
            "endpoint": self._format_endpoint(updated, preview, daemon_status=daemon_status),
        }

    def release_endpoint(
        self,
        tenant_id: str | None,
        body: dict[str, Any],
        *,
        sandbox_id: str,
        endpoint_ref: str,
        **_: Any,
    ) -> dict[str, Any]:
        assert tenant_id is not None
        preview = self._require_preview_server()
        sbx_row = self._gateway.require_owned(tenant_id, sandbox_id)
        incarnation_id = str(sbx_row.get("incarnation_id") or "")
        revoked = self._gateway.registry.revoke_preview_endpoint(
            sandbox_id, incarnation_id, endpoint_ref
        )
        if revoked is None:
            raise _NotFound(f"unknown preview endpoint: {endpoint_ref}")
        preview.drain_endpoint(revoked["endpoint_id"])
        return {"ok": True, "revoked_endpoint_id": revoked["endpoint_id"]}

    def create_endpoint_grant(
        self,
        tenant_id: str | None,
        body: dict[str, Any],
        *,
        sandbox_id: str,
        endpoint_ref: str,
        **_: Any,
    ) -> dict[str, Any]:
        assert tenant_id is not None
        preview = self._require_preview_server()
        sbx_row = self._gateway.require_owned(tenant_id, sandbox_id)
        incarnation_id = str(sbx_row.get("incarnation_id") or "")
        endpoint = self._gateway.registry.resolve_preview_endpoint(
            sandbox_id, incarnation_id, endpoint_ref
        )
        if endpoint is None:
            raise _NotFound(f"unknown preview endpoint: {endpoint_ref}")

        kind = body.get("kind")
        if kind not in ("api", "share"):
            raise _BadRequest("'kind' must be 'api' or 'share'")

        raw_ttl = body.get("expires_in", preview.config.grant_ttl_default_seconds)
        if isinstance(raw_ttl, bool) or not isinstance(raw_ttl, int):
            raise _BadRequest("'expires_in' must be an integer number of seconds")
        if not (
            preview.config.grant_ttl_min_seconds
            <= raw_ttl
            <= preview.config.grant_ttl_max_seconds
        ):
            raise _BadRequest(
                f"'expires_in' must be between {preview.config.grant_ttl_min_seconds} "
                f"and {preview.config.grant_ttl_max_seconds} seconds"
            )
        name = body.get("name")
        if name is not None and not isinstance(name, str):
            raise _BadRequest("'name' must be a string or null")

        grant, plaintext = self._gateway.registry.create_preview_grant(
            endpoint=endpoint,
            kind=kind,
            expires_in_seconds=raw_ttl,
            name=name,
        )
        if kind == "api":
            return {
                "ok": True,
                "grant": {
                    **grant,
                    "token": plaintext,
                },
            }
        raw_path = body.get("path", "/")
        if raw_path is not None and not isinstance(raw_path, str):
            raise _BadRequest("'path' must be a string")
        share_link = preview.share_url(
            endpoint["guest_port"],
            endpoint["route_id"],
            plaintext,
            path=sanitize_next_path(raw_path),
        )
        return {
            "ok": True,
            "grant": {
                **grant,
                "url": share_link,
            },
        }

    def list_endpoint_grants(
        self,
        tenant_id: str | None,
        body: dict[str, Any],
        *,
        sandbox_id: str,
        endpoint_ref: str,
        **_: Any,
    ) -> dict[str, Any]:
        assert tenant_id is not None
        self._require_preview_server()
        sbx_row = self._gateway.require_owned(tenant_id, sandbox_id)
        incarnation_id = str(sbx_row.get("incarnation_id") or "")
        endpoint = self._gateway.registry.resolve_preview_endpoint(
            sandbox_id, incarnation_id, endpoint_ref
        )
        if endpoint is None:
            raise _NotFound(f"unknown preview endpoint: {endpoint_ref}")
        grants = self._gateway.registry.list_preview_grants(endpoint["endpoint_id"])
        return {"ok": True, "grants": grants}

    def revoke_endpoint_grant(
        self,
        tenant_id: str | None,
        body: dict[str, Any],
        *,
        sandbox_id: str,
        endpoint_ref: str,
        grant_id: str,
        **_: Any,
    ) -> dict[str, Any]:
        assert tenant_id is not None
        preview = self._require_preview_server()
        sbx_row = self._gateway.require_owned(tenant_id, sandbox_id)
        incarnation_id = str(sbx_row.get("incarnation_id") or "")
        endpoint = self._gateway.registry.resolve_preview_endpoint(
            sandbox_id, incarnation_id, endpoint_ref
        )
        if endpoint is None:
            raise _NotFound(f"unknown preview endpoint: {endpoint_ref}")
        existed = self._gateway.registry.revoke_preview_grant(
            endpoint["endpoint_id"], grant_id
        )
        if not existed:
            raise _NotFound(f"unknown preview grant: {grant_id}")
        preview.drain_grant(grant_id)
        return {"ok": True, "revoked_grant_id": grant_id}


_PRE_SUSPEND_SUBPATHS = {"/pause", "/stop", "/checkpoint-stop"}
_POST_SYNC_SUBPATHS = {"/resume", "/start", "/restart", "/network/lease"}
_PROMOTION_SUBPATHS = {"/txn/{txn_id}/commit", "/processes/merge"}


def _make_passthrough(gateway: "GatewayServer", method: str, timeout: float, subpath: str = ""):
    """Ownership-checked 1:1 proxy: the daemon path is the request path
    minus the `/v1` prefix, the body rides verbatim. Activity-bearing POST
    routes reset the sandbox's idle timer before entering the daemon.
    Lifecycle and network-lease transitions fence any exposed port forwarders
    without adding extra daemon RPCs when no ports are exposed."""
    activity = method == "POST" and subpath in _ACTIVITY_SUBPATHS
    pre_suspend = method == "POST" and subpath in _PRE_SUSPEND_SUBPATHS
    checkpoint_may_stop = method == "POST" and subpath == "/checkpoints"
    post_sync = method == "POST" and subpath in _POST_SYNC_SUBPATHS
    restore_fence = method == "POST" and subpath == "/checkpoints/{checkpoint_id}/restore"
    promotion_fence = method == "POST" and subpath in _PROMOTION_SUBPATHS
    release_lease_fence = method == "DELETE" and subpath == "/network/lease"

    def _invoke(
        tenant_id: str,
        sandbox_id: str,
        daemon_path: str,
        payload: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if pre_suspend or (
            checkpoint_may_stop
            and isinstance(payload, dict)
            and payload.get("leave_running", True) is False
        ):
            gateway._begin_ingress_fence(sandbox_id)
            resync = False
            try:
                result = gateway.proxy(method, daemon_path, payload, timeout)
            except Exception:
                resync = True
                raise
            else:
                resync = (
                    not isinstance(result, dict)
                    or not bool(result.get("ok", True))
                    or result.get("stopped") is False
                )
                return result
            finally:
                gateway._end_ingress_fence(sandbox_id, resync=resync)

        if restore_fence:
            gateway._begin_ingress_fence(sandbox_id)
            try:
                return gateway.proxy(method, daemon_path, payload, timeout)
            finally:
                gateway._end_ingress_fence(sandbox_id, resync=True)

        if release_lease_fence:
            gateway._begin_ingress_fence(sandbox_id)
            try:
                result = gateway.proxy(method, daemon_path, payload, timeout)
            except Exception:
                gateway._end_ingress_fence(sandbox_id, resync=True)
                raise
            try:
                if gateway.registry.has_ingress(sandbox_id):
                    gateway.release_sandbox_ingress(sandbox_id)
            finally:
                gateway._end_ingress_fence(sandbox_id, resync=False)
            return result

        if promotion_fence:
            return gateway._proxy_with_promotion_port_fencing(
                tenant_id=tenant_id,
                sandbox_id=sandbox_id,
                subpath=subpath,
                daemon_path=daemon_path,
                payload=payload,
                timeout=timeout,
            )

        result = gateway.proxy(method, daemon_path, payload, timeout)
        if post_sync:
            gateway._bump_ingress_epoch(sandbox_id)
            gateway._best_effort_sync_sandbox_ingress(sandbox_id)
        return result

    def handler(
        tenant_id: str | None, body: dict[str, Any], *, path: str, sandbox_id: str, **_: Any
    ) -> dict[str, Any]:
        assert tenant_id is not None
        _parse_sandbox_id(sandbox_id)
        if method == "POST" and isinstance(body, dict):
            if subpath in {"/checkpoints", "/checkpoint-stop", "/action"}:
                if body.get("checkpoint_id") is not None:
                    _parse_checkpoint_id(body.get("checkpoint_id"))
            if subpath == "/action":
                cs_since = body.get("changeset_since")
                if cs_since is not None:
                    _parse_checkpoint_id(cs_since, field="changeset_since")
            if subpath == "/changeset":
                since_val = body.get("since")
                if since_val is not None:
                    _parse_checkpoint_id(since_val, field="since")
            if subpath in {"/merge", "/observations/consolidate", "/processes/merge"}:
                if body.get("fork_sandbox_id") is not None:
                    _parse_sandbox_id(
                        body.get("fork_sandbox_id"), field="fork_sandbox_id"
                    )
        gateway.require_owned(tenant_id, sandbox_id)
        # POST and DELETE both forward their body verbatim (the daemon's
        # checkpoint DELETE accepts a `{"cascade": true}` body).
        payload = body if method in ("POST", "DELETE") else None
        daemon_path = path[len(API_PREFIX):]
        if activity:
            with gateway._activity_gate.activity(sandbox_id):
                # Mark activity before the potentially long daemon call so the
                # periodic reaper does not classify an in-flight command as idle.
                gateway.registry.touch(sandbox_id)
                return _invoke(tenant_id, sandbox_id, daemon_path, payload)
        return _invoke(tenant_id, sandbox_id, daemon_path, payload)

    return handler


# Per-sandbox passthrough routes: (method, subpath, per-call timeout).
# All per-sandbox daemon routes are proxied (S5 full-access unlock).
_PASSTHROUGH_SANDBOX_ROUTES: list[tuple[str, str, float]] = [
    ("GET", "", _FAST_TIMEOUT_S),  # describe
    ("GET", "/inspector", _FAST_TIMEOUT_S),  # read-only inspector peek
    ("POST", "/exec", _SLOW_TIMEOUT_S),
    ("POST", "/guest-op", _SLOW_TIMEOUT_S),
    ("POST", "/stop", _SLOW_TIMEOUT_S),
    ("POST", "/pause", _SLOW_TIMEOUT_S),
    ("POST", "/resume", _FAST_TIMEOUT_S),
    ("POST", "/start", _FAST_TIMEOUT_S),
    ("POST", "/restart", _FAST_TIMEOUT_S),
    ("GET", "/checkpoints", _FAST_TIMEOUT_S),
    ("POST", "/checkpoints", _SLOW_TIMEOUT_S),
    ("POST", "/checkpoint-stop", _RECLAIM_TIMEOUT_S),
    ("DELETE", "/checkpoints/{checkpoint_id}", _FAST_TIMEOUT_S),
    ("POST", "/checkpoints/{checkpoint_id}/restore", _SLOW_TIMEOUT_S),
    ("GET", "/txn", _FAST_TIMEOUT_S),
    ("POST", "/txn", _SLOW_TIMEOUT_S),
    ("POST", "/txn/{txn_id}/commit", _SLOW_TIMEOUT_S),
    ("POST", "/txn/{txn_id}/abort", _SLOW_TIMEOUT_S),
    ("POST", "/merge", _SLOW_TIMEOUT_S),
    ("POST", "/changeset", _SLOW_TIMEOUT_S),
    ("POST", "/observations/consolidate", _SLOW_TIMEOUT_S),
    ("POST", "/actions", _FAST_TIMEOUT_S),
    ("POST", "/egress", _FAST_TIMEOUT_S),
    ("POST", "/egress/replay", _SLOW_TIMEOUT_S),
    # S5 full-access: previously host-coupled routes now proxied
    ("POST", "/upstream", _FAST_TIMEOUT_S),
    ("DELETE", "/upstream", _FAST_TIMEOUT_S),
    ("POST", "/network/lease", _FAST_TIMEOUT_S),
    ("DELETE", "/network/lease", _FAST_TIMEOUT_S),
    ("POST", "/host_inspector/filters", _FAST_TIMEOUT_S),
    ("POST", "/processes/merge", _SLOW_TIMEOUT_S),
    # Batch action (exec + observe + checkpoint + changeset in one round-trip)
    ("POST", "/action", _SLOW_TIMEOUT_S),
    # Background job polling
    ("GET", "/jobs/{job_id}", _FAST_TIMEOUT_S),
]


def _try_match(pattern: str, path: str) -> dict[str, str] | None:
    pat_parts = [p for p in pattern.strip("/").split("/") if p]
    path_parts = [p for p in path.strip("/").split("/") if p]
    if len(pat_parts) != len(path_parts):
        return None
    variables: dict[str, str] = {}
    for pat, real in zip(pat_parts, path_parts, strict=True):
        if pat.startswith("{") and pat.endswith("}"):
            variables[pat[1:-1]] = real
            continue
        if pat != real:
            return None
    return variables


class _JsonHandler(BaseHTTPRequestHandler):
    """Shared JSON plumbing for the public and admin handlers — the same
    read-body/send-json shapes the daemon handler uses."""

    server_version = "crab-gateway/1"
    sys_version = ""

    def log_message(self, fmt: str, *args: Any) -> None:
        logger.debug("crab-gateway: " + fmt, *args)

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def do_PATCH(self) -> None:  # noqa: N802
        self._dispatch("PATCH")

    def do_DELETE(self) -> None:  # noqa: N802
        self._dispatch("DELETE")

    def _dispatch(self, method: str) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def _read_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length")
        if not length_header:
            return {}
        try:
            length = int(length_header)
        except ValueError:
            raise _BadRequest("invalid Content-Length") from None
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        if not raw:
            return {}
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise _BadRequest(f"invalid JSON body: {exc}") from exc
        if not isinstance(decoded, dict):
            raise _BadRequest("request body must be a JSON object")
        return decoded

    def _send_json(self, status: HTTPStatus | int, payload: dict[str, Any]) -> None:
        self._send_raw(status, json.dumps(payload).encode("utf-8"))

    def _send_raw(self, status: HTTPStatus | int, body: bytes) -> None:
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass


def _build_handler(gateway: "GatewayServer"):
    routes = _GatewayRoutes(gateway)

    # (method, pattern, requires_auth, handler) — flat and auditable,
    # like the daemon's table.
    table: list[tuple[str, str, bool, Callable[..., dict[str, Any]]]] = [
        ("GET", "/healthz", False, routes.healthz),
        ("GET", f"{API_PREFIX}/healthz", False, routes.healthz),
        ("GET", f"{API_PREFIX}/info", True, routes.info),
        ("GET", f"{API_PREFIX}/sandboxes", True, routes.list_sandboxes),
        ("POST", f"{API_PREFIX}/sandboxes", True, routes.launch_sandbox),
        ("DELETE", f"{API_PREFIX}/sandboxes/{{sandbox_id}}", True, routes.kill_sandbox),
        ("POST", f"{API_PREFIX}/sandboxes/{{sandbox_id}}/fork", True, routes.fork_sandbox),
        ("GET", f"{API_PREFIX}/sandboxes/{{sandbox_id}}/idle", True, routes.get_idle),
        ("POST", f"{API_PREFIX}/sandboxes/{{sandbox_id}}/idle", True, routes.set_idle),
        # S4: port exposure routes
        ("POST", f"{API_PREFIX}/sandboxes/{{sandbox_id}}/ports", True, routes.expose_port),
        ("GET", f"{API_PREFIX}/sandboxes/{{sandbox_id}}/ports", True, routes.list_ports),
        ("DELETE", f"{API_PREFIX}/sandboxes/{{sandbox_id}}/ports/{{guest_port}}", True, routes.release_port),
        # Issue #15: authenticated HTTPS preview endpoint routes
        ("POST", f"{API_PREFIX}/sandboxes/{{sandbox_id}}/endpoints", True, routes.expose_endpoint),
        ("GET", f"{API_PREFIX}/sandboxes/{{sandbox_id}}/endpoints", True, routes.list_endpoints),
        ("GET", f"{API_PREFIX}/sandboxes/{{sandbox_id}}/endpoints/{{endpoint_ref}}", True, routes.get_endpoint),
        ("PATCH", f"{API_PREFIX}/sandboxes/{{sandbox_id}}/endpoints/{{endpoint_ref}}", True, routes.update_endpoint),
        ("DELETE", f"{API_PREFIX}/sandboxes/{{sandbox_id}}/endpoints/{{endpoint_ref}}", True, routes.release_endpoint),
        ("POST", f"{API_PREFIX}/sandboxes/{{sandbox_id}}/endpoints/{{endpoint_ref}}/grants", True, routes.create_endpoint_grant),
        ("GET", f"{API_PREFIX}/sandboxes/{{sandbox_id}}/endpoints/{{endpoint_ref}}/grants", True, routes.list_endpoint_grants),
        ("DELETE", f"{API_PREFIX}/sandboxes/{{sandbox_id}}/endpoints/{{endpoint_ref}}/grants/{{grant_id}}", True, routes.revoke_endpoint_grant),
    ]
    for method, subpath, timeout in _PASSTHROUGH_SANDBOX_ROUTES:
        pattern = f"{API_PREFIX}/sandboxes/{{sandbox_id}}{subpath}"
        table.append((method, pattern, True, _make_passthrough(gateway, method, timeout, subpath)))

    def _match(method: str, path: str):
        for route_method, pattern, requires_auth, fn in table:
            if route_method != method:
                continue
            variables = _try_match(pattern, path)
            if variables is not None:
                return fn, variables, requires_auth
        return None, None, False

    class Handler(_JsonHandler):
        def _dispatch(self, method: str) -> None:
            raw_path = self.path
            path = raw_path.split("?", 1)[0]
            query_string = raw_path.split("?", 1)[1] if "?" in raw_path else ""
            try:
                fn, variables, requires_auth = _match(method, path)
                if fn is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})
                    return
                tenant_id = self._authenticate() if requires_auth else None
                _validate_path_ids(variables)
                body = self._read_body()
                # Streaming exec fork: if exec route + stream=1, relay chunked
                if (
                    "stream=1" in query_string
                    and method == "POST"
                    and variables
                    and "sandbox_id" in variables
                    and path.endswith("/exec")
                ):
                    assert tenant_id is not None
                    self._handle_stream_exec(
                        tenant_id, body, variables["sandbox_id"]
                    )
                    return
                result = fn(
                    tenant_id,
                    body,
                    path=path,
                    request_host=self.headers.get("Host"),
                    **(variables or {}),
                )
                self._send_json(HTTPStatus.OK, result)
            except _Unauthorized as exc:
                self._send_json(
                    HTTPStatus.UNAUTHORIZED,
                    {"ok": False, "error": str(exc), "error_type": "unauthorized"},
                )
            except _BadRequest as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            except _Forbidden as exc:
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"ok": False, "error": str(exc), "error_type": exc.error_type},
                )
            except _ServiceUnavailable as exc:
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {"ok": False, "error": str(exc), "error_type": exc.error_type},
                )
            except EndpointConfigConflict as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {
                        "ok": False,
                        "error": str(exc),
                        "error_type": "endpoint_config_conflict",
                    },
                )
            except PolicyRevisionConflict as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {
                        "ok": False,
                        "error": str(exc),
                        "error_type": "policy_revision_conflict",
                        "expected_policy_revision": exc.expected,
                        "actual_policy_revision": exc.actual,
                    },
                )
            except _NotFound as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
            except _SandboxLost as exc:
                self._send_json(
                    HTTPStatus.GONE,
                    {"ok": False, "error": str(exc), "error_type": "sandbox_lost"},
                )
            except QuotaExceeded as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {
                        "ok": False,
                        "error": str(exc),
                        "error_type": "quota_exceeded",
                        "quota": exc.quota,
                    },
                )
            except _DaemonError as exc:
                # Verbatim relay: the daemon's status and body are the
                # contract the SDK shims already understand.
                self._send_raw(exc.status_code, exc.body)
            except _DaemonUnreachable as exc:
                self._send_json(
                    HTTPStatus.BAD_GATEWAY,
                    {"ok": False, "error": str(exc), "error_type": "daemon_unreachable"},
                )
            except _GatewayTimeout as exc:
                self._send_json(
                    HTTPStatus.GATEWAY_TIMEOUT,
                    {"ok": False, "error": str(exc), "error_type": "daemon_timeout"},
                )
            except Exception as exc:
                logger.exception("gateway request failed: %s %s", method, path)
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                )

        def _authenticate(self) -> str:
            header = self.headers.get("Authorization")
            if not header or not header.startswith("Bearer "):
                raise _Unauthorized("missing bearer API key")
            plaintext = header[len("Bearer "):].strip()
            tenant_id = gateway.registry.resolve_api_key(plaintext)
            if tenant_id is None:
                raise _Unauthorized("invalid or revoked API key")
            return tenant_id

        def _handle_stream_exec(
            self, tenant_id: str, body: dict[str, Any], sandbox_id: str
        ) -> None:
            """Relay chunked NDJSON from daemon's streaming exec to client."""
            try:
                gateway.require_owned(tenant_id, sandbox_id)
            except (_NotFound, _SandboxLost) as exc:
                self._send_json(
                    HTTPStatus.NOT_FOUND if isinstance(exc, _NotFound) else HTTPStatus.GONE,
                    {"ok": False, "error": str(exc)},
                )
                return
            with gateway._activity_gate.activity(sandbox_id):
                gateway.registry.touch(sandbox_id)
                # Open streaming connection to daemon
                daemon_path = f"/sandboxes/{sandbox_id}/exec?stream=1"
                try:
                    stream = gateway._client.stream_post(daemon_path, body)
                except FileNotFoundError as exc:
                    self._send_json(
                        HTTPStatus.BAD_GATEWAY,
                        {"ok": False, "error": str(exc), "error_type": "daemon_unreachable"},
                    )
                    return
                except Exception as exc:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                    )
                    return
                # Send chunked response headers
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    for event in stream:
                        line = (json.dumps(event) + "\n").encode("utf-8")
                        self.wfile.write(f"{len(line):x}\r\n".encode("ascii"))
                        self.wfile.write(line)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    stream.close()
                    gateway.registry.touch(sandbox_id)
                    try:
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass

    return Handler


# ---------------------------------------------------------------------------
# Admin plane — tenants/keys/quotas over the gateway's own Unix socket.
# Local-only in v0: file permissions (0600 default) are the auth.
# ---------------------------------------------------------------------------


class _AdminRoutes:
    def __init__(self, gateway: "GatewayServer") -> None:
        self._gateway = gateway

    def create_tenant(self, body: dict[str, Any], **_: Any) -> dict[str, Any]:
        name = body.get("name")
        if not isinstance(name, str) or not name:
            raise _BadRequest("tenant create requires name")
        quotas_raw = body.get("quotas")
        if quotas_raw is not None and not isinstance(quotas_raw, dict):
            raise _BadRequest("quotas must be a JSON object")
        tenant = self._gateway.registry.create_tenant(name, quotas_raw)
        return {"ok": True, "tenant": tenant}

    def list_tenants(self, body: dict[str, Any], **_: Any) -> dict[str, Any]:
        return {"ok": True, "tenants": self._gateway.registry.list_tenants()}

    def create_key(self, body: dict[str, Any], **_: Any) -> dict[str, Any]:
        tenant_id = body.get("tenant_id")
        if not isinstance(tenant_id, str) or not tenant_id:
            raise _BadRequest("key create requires tenant_id")
        try:
            created = self._gateway.registry.create_api_key(tenant_id)
        except KeyError as exc:
            raise _NotFound(str(exc.args[0] if exc.args else exc)) from exc
        # Plaintext appears in this response only; the registry stores the hash.
        return {"ok": True, **created}

    def revoke_key(self, body: dict[str, Any], **_: Any) -> dict[str, Any]:
        key = body.get("key")
        if not isinstance(key, str) or not key:
            raise _BadRequest("key revoke requires key (plaintext or sha256)")
        revoked = self._gateway.registry.revoke_api_key(key)
        if not revoked:
            raise _NotFound("unknown API key")
        return {"ok": True, "revoked": True}

    def set_quotas(self, body: dict[str, Any], **_: Any) -> dict[str, Any]:
        tenant_id = body.get("tenant_id")
        quotas = body.get("quotas")
        if not isinstance(tenant_id, str) or not tenant_id:
            raise _BadRequest("quotas set requires tenant_id")
        if not isinstance(quotas, dict):
            raise _BadRequest("quotas set requires a quotas JSON object")
        try:
            tenant = self._gateway.registry.set_quotas(tenant_id, quotas)
        except KeyError as exc:
            raise _NotFound(str(exc.args[0] if exc.args else exc)) from exc
        return {"ok": True, "tenant": tenant}

    def adopt_sandboxes(self, body: dict[str, Any], **_: Any) -> dict[str, Any]:
        """Adopt daemon-side sandboxes into a tenant's registry."""
        tenant_ref = body.get("tenant")
        if not isinstance(tenant_ref, str) or not tenant_ref:
            raise _BadRequest("sandboxes adopt requires 'tenant' (name or id)")
        sandbox_ids = body.get("sandbox_ids")
        if not isinstance(sandbox_ids, list) or not sandbox_ids:
            raise _BadRequest("sandboxes adopt requires non-empty 'sandbox_ids' list")
        resources = body.get("resources")  # optional per-sandbox claim
        if resources is not None and not isinstance(resources, dict):
            raise _BadRequest("resources must be a JSON object or null")

        tenant = self._gateway.registry.resolve_tenant(tenant_ref)
        if tenant is None:
            raise _NotFound(f"unknown tenant: {tenant_ref}")
        tenant_id = tenant["id"]

        validated_sids = [
            str(_parse_sandbox_id(sid, field="sandbox_ids")) for sid in sandbox_ids
        ]
        adopted = []
        skipped = []
        for sid in validated_sids:
            ok = self._gateway.registry.adopt_sandbox(tenant_id, sid, resources)
            if ok:
                adopted.append(sid)
            else:
                skipped.append(sid)
        return {"ok": True, "adopted": adopted, "skipped": skipped}


def _build_admin_handler(gateway: "GatewayServer"):
    routes = _AdminRoutes(gateway)
    table: list[tuple[str, str, Callable[..., dict[str, Any]]]] = [
        ("POST", "/admin/tenants", routes.create_tenant),
        ("GET", "/admin/tenants", routes.list_tenants),
        ("POST", "/admin/keys", routes.create_key),
        ("POST", "/admin/keys/revoke", routes.revoke_key),
        ("POST", "/admin/quotas", routes.set_quotas),
        ("POST", "/admin/sandboxes/adopt", routes.adopt_sandboxes),
    ]

    class AdminHandler(_JsonHandler):
        def _dispatch(self, method: str) -> None:
            path = self.path.split("?", 1)[0]
            try:
                for route_method, pattern, fn in table:
                    if route_method == method and _try_match(pattern, path) is not None:
                        result = fn(self._read_body())
                        self._send_json(HTTPStatus.OK, result)
                        return
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})
            except _BadRequest as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            except _Forbidden as exc:
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"ok": False, "error": str(exc), "error_type": exc.error_type},
                )
            except _ServiceUnavailable as exc:
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {"ok": False, "error": str(exc), "error_type": exc.error_type},
                )
            except EndpointConfigConflict as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {
                        "ok": False,
                        "error": str(exc),
                        "error_type": "endpoint_config_conflict",
                    },
                )
            except PolicyRevisionConflict as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {
                        "ok": False,
                        "error": str(exc),
                        "error_type": "policy_revision_conflict",
                        "expected_policy_revision": exc.expected,
                        "actual_policy_revision": exc.actual,
                    },
                )
            except _NotFound as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
            except Exception as exc:
                logger.exception("gateway admin request failed: %s %s", method, path)
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                )

    return AdminHandler


# ---------------------------------------------------------------------------
# GatewayServer — owns the registry, the daemon client, and both listeners.
# ---------------------------------------------------------------------------


def _preview_config_from_env() -> PreviewConfig | None:
    """Build PreviewConfig from CRAB_PREVIEW_* env vars when CRAB_PREVIEW_DOMAIN is set."""
    domain = os.environ.get("CRAB_PREVIEW_DOMAIN", "").strip()
    if not domain:
        return None
    bind = os.environ.get("CRAB_PREVIEW_BIND", "127.0.0.1:8701").strip()
    b_host, _, b_port_raw = bind.rpartition(":")
    if not b_host or not b_port_raw.isdigit():
        raise ValueError(f"invalid CRAB_PREVIEW_BIND (expected HOST:PORT): {bind!r}")
    scheme = os.environ.get("CRAB_PREVIEW_SCHEME", "https").strip().lower()
    raw_pub_port = os.environ.get("CRAB_PREVIEW_PUBLIC_PORT", "").strip()
    public_port = int(raw_pub_port) if raw_pub_port.isdigit() else None
    allow_public = os.environ.get("CRAB_PREVIEW_ALLOW_PUBLIC", "true").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    cert_raw = os.environ.get("CRAB_PREVIEW_TLS_CERT", "").strip()
    key_raw = os.environ.get("CRAB_PREVIEW_TLS_KEY", "").strip()
    return PreviewConfig(
        public_domain=domain,
        bind_host=b_host,
        bind_port=int(b_port_raw),
        external_scheme=scheme,
        public_port=public_port,
        allow_public=allow_public,
        tls_cert=Path(cert_raw) if cert_raw else None,
        tls_key=Path(key_raw) if key_raw else None,
    )


@dataclass
class _IngressFenceState:
    """Per-sandbox synchronization state for ingress fencing and reconciliation.

    Lock ordering (strictly enforced to prevent deadlocks):
      1. ``sync_lock`` (outermost; serializes daemon-GET reconciliation per sandbox)
      2. ``lock`` (serializes local registry/port/preview mutations per sandbox)
      3. ``GatewayServer._ingress_fence_lock`` (innermost leaf; protects counters/epochs)
    """

    sync_lock: threading.Lock = field(default_factory=threading.Lock)
    lock: threading.Lock = field(default_factory=threading.Lock)
    active_fences: int = 0
    active_observers: int = 0
    active_exposers: int = 0
    epoch: int = 0
    pending_resync: bool = False
    pending_promotion_source: str | None = None
    deferred_sync_running: bool = False


class GatewayServer:
    """The crab-gateway process."""

    _RECONCILE_INTERVAL_S: float = 60.0

    def __init__(
        self,
        *,
        data_dir: Path | None = None,
        daemon_socket: Path | os.PathLike[str] | str | None = None,
        daemon_client: DaemonClient | None = None,
        host: str = DEFAULT_BIND_HOST,
        port: int = DEFAULT_BIND_PORT,
        admin_socket_path: Path | None = None,
        advertise_host: str | None = None,
        preview_config: PreviewConfig | None = None,
    ) -> None:
        self._data_dir = (data_dir or default_data_dir()).expanduser().resolve()
        self._client = daemon_client or DaemonClient(daemon_socket)
        self._host = host
        self._port = int(port)
        raw_advertise = (
            advertise_host
            if advertise_host is not None
            else os.environ.get("CRAB_GATEWAY_ADVERTISE_HOST", "")
        )
        self._advertise_host: str | None = raw_advertise.strip() or None
        self._admin_socket_path = (
            (admin_socket_path or default_admin_socket_path()).expanduser().resolve()
        )
        self._preview_config: PreviewConfig | None = (
            preview_config if preview_config is not None else _preview_config_from_env()
        )
        self._preview_server: PreviewServer | None = None
        self._registry: GatewayRegistry | None = None
        self._http_server: ThreadingHTTPServer | None = None
        self._admin_server = None
        self._threads: list[threading.Thread] = []
        self._stop_event = threading.Event()
        self._activity_gate = _GatewayActivityGate()
        self._port_manager = PortManager(bind_host=self._host)
        self._ingress_fence_lock = threading.Lock()
        self._ingress_fence_seq = 0
        self._ingress_states: dict[str, _IngressFenceState] = {}
        self._reconcile_interval: float = float(
            os.environ.get("CRAB_GATEWAY_RECONCILE_S", self._RECONCILE_INTERVAL_S)
        )

    @property
    def preview_server(self) -> PreviewServer | None:
        return self._preview_server

    def public_port_url(
        self, host_port: int, request_host: str | None = None
    ) -> str:
        """Compute the client-reachable ``tcp://<host>:<port>`` URL.

        Precedence:
        1. Explicit ``--advertise-host`` / ``$CRAB_GATEWAY_ADVERTISE_HOST``.
        2. Hostname from the incoming HTTP ``Host`` header (excluding wildcards).
        3. Non-wildcard gateway bind host.
        4. Fallback ``127.0.0.1``.
        """
        host = self._advertise_host
        if not host and request_host:
            try:
                parsed = urlsplit(f"//{request_host.strip()}")
                candidate = parsed.hostname
            except ValueError:
                candidate = None
            if candidate and candidate not in ("0.0.0.0", "::", ""):
                host = candidate
        if not host and self._host not in ("0.0.0.0", "::", ""):
            host = self._host
        if not host:
            host = "127.0.0.1"
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"tcp://{host}:{int(host_port)}"

    def _get_or_create_ingress_state_locked(
        self, sandbox_id: str
    ) -> _IngressFenceState:
        """Return per-sandbox ingress fence state (caller holds _ingress_fence_lock)."""
        state = self._ingress_states.get(sandbox_id)
        if state is None:
            self._ingress_fence_seq += 1
            state = _IngressFenceState(epoch=self._ingress_fence_seq)
            self._ingress_states[sandbox_id] = state
        return state

    def _begin_ingress_observer(
        self, sandbox_id: str, *, exposer: bool = False
    ) -> tuple[_IngressFenceState, int, bool]:
        """Pin ``sandbox_id``'s fence state for the duration of a daemon snapshot
        and return ``(state, snapshot_epoch, currently_fenced)``."""
        with self._ingress_fence_lock:
            state = self._get_or_create_ingress_state_locked(sandbox_id)
            state.active_observers += 1
            if exposer:
                state.active_exposers += 1
            return state, state.epoch, state.active_fences > 0

    def _end_ingress_observer(
        self, sandbox_id: str, state: _IngressFenceState, *, exposer: bool = False
    ) -> None:
        """Release an observer pin and prune state once unused and unexposed."""
        has_ingress = False
        with self._ingress_fence_lock:
            state.active_observers = max(0, state.active_observers - 1)
            if exposer:
                state.active_exposers = max(0, state.active_exposers - 1)
            can_check_prune = (
                state.active_fences == 0
                and state.active_observers == 0
                and state.active_exposers == 0
                and not state.pending_resync
                and not state.deferred_sync_running
                and self._ingress_states.get(sandbox_id) is state
            )
        if can_check_prune:
            try:
                has_ingress = self.registry.has_ingress(sandbox_id)
            except (RuntimeError, sqlite3.ProgrammingError):
                has_ingress = False
            except sqlite3.Error:
                # Transient SQLite error: skip pruning without failing cleanup.
                has_ingress = True
            if not has_ingress:
                with self._ingress_fence_lock:
                    if (
                        self._ingress_states.get(sandbox_id) is state
                        and state.active_fences == 0
                        and state.active_observers == 0
                        and state.active_exposers == 0
                        and not state.pending_resync
                        and not state.deferred_sync_running
                    ):
                        state.pending_promotion_source = None
                        self._ingress_states.pop(sandbox_id, None)

    def _bump_ingress_epoch_locked(self, state: _IngressFenceState) -> None:
        """Advance ``state``'s epoch (caller already holds ``state.lock``)."""
        with self._ingress_fence_lock:
            self._ingress_fence_seq += 1
            state.epoch = self._ingress_fence_seq

    def _bump_ingress_epoch(self, sandbox_id: str) -> None:
        """Advance ``sandbox_id``'s ingress epoch serialized with ``state.lock``
        so any earlier in-flight daemon snapshot is recognized as stale."""
        with self._ingress_fence_lock:
            state = self._ingress_states.get(sandbox_id)
            if state is None:
                return
            state.active_observers += 1
        try:
            with state.lock:
                self._bump_ingress_epoch_locked(state)
        finally:
            self._end_ingress_observer(sandbox_id, state)

    def _check_ingress_observer(
        self,
        state: _IngressFenceState,
        snapshot_epoch: int,
        *,
        mark_pending_if_fenced: bool = False,
        include_pending_promotion: bool = True,
    ) -> tuple[bool, bool]:
        """Return ``(actively_fenced, stale)`` for an observer holding ``snapshot_epoch``."""
        with self._ingress_fence_lock:
            fence_active = state.active_fences > 0
            if fence_active and mark_pending_if_fenced:
                state.pending_resync = True
            pending_promo = (
                include_pending_promotion
                and state.pending_promotion_source is not None
            )
            actively_fenced = fence_active or pending_promo
            stale = actively_fenced or (state.epoch != snapshot_epoch)
            return actively_fenced, stale

    def _is_ingress_observer_stale(
        self,
        state: _IngressFenceState,
        snapshot_epoch: int,
        *,
        mark_pending_if_fenced: bool = False,
    ) -> bool:
        """Check whether a fence or state transition invalidated ``snapshot_epoch``."""
        _, stale = self._check_ingress_observer(
            state, snapshot_epoch, mark_pending_if_fenced=mark_pending_if_fenced
        )
        return stale

    def _begin_ingress_fence(self, sandbox_id: str) -> None:
        """Increment the active ingress fence count and suspend sandbox ingress.

        Always tracks the fence even if ``sandbox_id`` currently has no exposed
        ingress so concurrent first-time exposure observes the active fence and
        starts suspended. Performs zero daemon RPCs.
        """
        state, _, _ = self._begin_ingress_observer(sandbox_id)
        try:
            with state.lock:
                with self._ingress_fence_lock:
                    state.active_fences += 1
                    self._ingress_fence_seq += 1
                    state.epoch = self._ingress_fence_seq
                try:
                    try:
                        has_ingress = self.registry.has_ingress(sandbox_id)
                    except (RuntimeError, sqlite3.ProgrammingError):
                        # Gateway shutting down; registry already closed.
                        has_ingress = False
                    if has_ingress:
                        self.suspend_sandbox_ingress(sandbox_id)
                except BaseException:
                    with self._ingress_fence_lock:
                        state.active_fences = max(0, state.active_fences - 1)
                        self._ingress_fence_seq += 1
                        state.epoch = self._ingress_fence_seq
                    raise
        finally:
            self._end_ingress_observer(sandbox_id, state)

    def _end_ingress_fence(
        self,
        sandbox_id: str,
        *,
        resync: bool,
        promotion_source: str | None = None,
        promotion_source_guest_ip: str | None = None,
    ) -> tuple[str | None, str | None]:
        """Release one active ingress fence, advance epoch (invalidating any
        snapshot captured during the fence), and reconcile against live daemon
        state once the final fence exits if any overlapping caller requested
        resynchronization."""
        with self._ingress_fence_lock:
            state = self._ingress_states.get(sandbox_id)
            if state is None:
                return None, None
            state.active_observers += 1
        should_sync = False
        try:
            with state.lock:
                has_ingress: bool | None
                try:
                    has_ingress = self.registry.has_ingress(sandbox_id)
                except (RuntimeError, sqlite3.ProgrammingError):
                    has_ingress = False
                except sqlite3.Error:
                    # Transient SQLite error: still decrement active_fences so
                    # ingress is never wedged permanently.
                    has_ingress = None
                with self._ingress_fence_lock:
                    if promotion_source is not None and (
                        has_ingress is not False or state.active_exposers > 0
                    ):
                        state.pending_promotion_source = promotion_source
                        if has_ingress is not False:
                            state.pending_resync = True
                    elif resync:
                        state.pending_resync = True
                    self._ingress_fence_seq += 1
                    state.epoch = self._ingress_fence_seq
                    state.active_fences = max(0, state.active_fences - 1)
                    if state.active_fences == 0:
                        should_sync = state.pending_resync and (has_ingress is not False)
                        if has_ingress is False:
                            state.pending_resync = False
                            if state.active_exposers == 0:
                                state.pending_promotion_source = None
                        elif should_sync:
                            state.pending_resync = False
        finally:
            self._end_ingress_observer(sandbox_id, state)
        if should_sync:
            return self._best_effort_sync_sandbox_ingress(
                sandbox_id,
                promotion_source_guest_ip=promotion_source_guest_ip,
            )
        return None, None

    def suspend_sandbox_ingress(self, sandbox_id: str) -> None:
        """Fence both L4 PortForwarders and L7 preview streams for sandbox_id."""
        self._port_manager.suspend_sandbox(sandbox_id)
        if self._preview_server is not None:
            self._preview_server.fence_sandbox(sandbox_id)

    def release_sandbox_ports(self, sandbox_id: str) -> list[int]:
        """Revoke all persisted and live port forwarders for sandbox_id."""
        host_ports = self.registry.release_all_ports(sandbox_id)
        self._port_manager.release_all(sandbox_id, host_ports)
        return host_ports

    def _release_sandbox_ingress_locked(self, sandbox_id: str) -> None:
        """Revoke all L4 ports and L7 preview endpoints/grants (caller holds state.lock)."""
        self.release_sandbox_ports(sandbox_id)
        revoked_eids = self.registry.revoke_sandbox_preview_endpoints(sandbox_id)
        if self._preview_server is not None:
            for eid in revoked_eids:
                self._preview_server.drain_endpoint(eid)
            self._preview_server.remove_sandbox(sandbox_id)

    def release_sandbox_ingress(self, sandbox_id: str) -> None:
        """Revoke all L4 ports and L7 preview endpoints/grants for sandbox_id."""
        state, _, _ = self._begin_ingress_observer(sandbox_id)
        try:
            with state.lock:
                with self._ingress_fence_lock:
                    self._ingress_fence_seq += 1
                    state.epoch = self._ingress_fence_seq
                    state.pending_resync = False
                    state.pending_promotion_source = None
                self._release_sandbox_ingress_locked(sandbox_id)
        finally:
            self._end_ingress_observer(sandbox_id, state)

    def _schedule_deferred_ingress_sync(
        self, sandbox_id: str, state: _IngressFenceState
    ) -> None:
        """Ensure at most one background reconciliation worker per sandbox."""
        with self._ingress_fence_lock:
            if state.active_fences > 0:
                state.pending_resync = True
                return
            if state.deferred_sync_running or self._stop_event.is_set():
                state.pending_resync = True
                return
            state.deferred_sync_running = True
            state.active_observers += 1

        def _worker() -> None:
            cleared = False
            try:
                while not self._stop_event.is_set():
                    self._best_effort_sync_sandbox_ingress(
                        sandbox_id, allow_defer=False
                    )
                    with self._ingress_fence_lock:
                        if state.pending_resync and state.active_fences == 0:
                            state.pending_resync = False
                            continue
                        state.deferred_sync_running = False
                        cleared = True
                        return
            finally:
                if not cleared:
                    with self._ingress_fence_lock:
                        state.deferred_sync_running = False
                self._end_ingress_observer(sandbox_id, state)

        threading.Thread(
            target=_worker,
            daemon=True,
            name=f"ingress-resync-{sandbox_id}",
        ).start()

    def sync_sandbox_ingress(
        self,
        sandbox_id: str,
        *,
        promotion_source_guest_ip: str | None = None,
        allow_defer: bool = True,
    ) -> tuple[str | None, str | None]:
        """Reconcile a sandbox's L4 port forwarders and L7 preview targets with
        live daemon state. Performs zero daemon RPCs when no ingress is exposed."""
        if not self.registry.has_ingress(sandbox_id):
            return None, None
        state, _, _ = self._begin_ingress_observer(sandbox_id)
        try:
            with state.sync_lock:
                for _ in range(8):
                    if not self.registry.has_ingress(sandbox_id):
                        with self._ingress_fence_lock:
                            if state.active_exposers == 0:
                                state.pending_promotion_source = None
                        return None, None
                    with self._ingress_fence_lock:
                        if state.active_fences > 0:
                            state.pending_resync = True
                            return None, None
                        sync_epoch = state.epoch
                        promo_source = state.pending_promotion_source
                    try:
                        raw = self.proxy(
                            "GET", f"/sandboxes/{sandbox_id}", None, _FAST_TIMEOUT_S
                        )
                    except _NotFound:
                        with state.lock:
                            actively_fenced, stale = self._check_ingress_observer(
                                state,
                                sync_epoch,
                                mark_pending_if_fenced=True,
                                include_pending_promotion=False,
                            )
                            if actively_fenced:
                                return None, None
                            if stale:
                                continue
                            self._release_sandbox_ingress_locked(sandbox_id)
                            with self._ingress_fence_lock:
                                if state.active_exposers == 0:
                                    state.pending_promotion_source = None
                            self._bump_ingress_epoch_locked(state)
                        return None, None
                    except _DaemonError as exc:
                        if exc.status_code == 404:
                            with state.lock:
                                actively_fenced, stale = self._check_ingress_observer(
                                    state,
                                    sync_epoch,
                                    mark_pending_if_fenced=True,
                                    include_pending_promotion=False,
                                )
                                if actively_fenced:
                                    return None, None
                                if stale:
                                    continue
                                self._release_sandbox_ingress_locked(sandbox_id)
                                with self._ingress_fence_lock:
                                    if state.active_exposers == 0:
                                        state.pending_promotion_source = None
                                self._bump_ingress_epoch_locked(state)
                            return None, None
                        raise
                    status, metadata = _extract_daemon_sandbox_view(raw)
                    try:
                        guest_ip = _port_forward_guest_ip(sandbox_id, metadata)
                    except _BadRequest:
                        with state.lock:
                            actively_fenced, stale = self._check_ingress_observer(
                                state,
                                sync_epoch,
                                mark_pending_if_fenced=True,
                                include_pending_promotion=False,
                            )
                            if actively_fenced:
                                return None, None
                            if stale:
                                continue
                            self._release_sandbox_ingress_locked(sandbox_id)
                            with self._ingress_fence_lock:
                                if state.active_exposers == 0:
                                    state.pending_promotion_source = None
                            self._bump_ingress_epoch_locked(state)
                        return status, None

                    source_ip = promotion_source_guest_ip
                    if promo_source is not None and source_ip is None:
                        try:
                            raw_source = self.proxy(
                                "GET",
                                f"/sandboxes/{promo_source}",
                                None,
                                _FAST_TIMEOUT_S,
                            )
                            _, src_meta = _extract_daemon_sandbox_view(raw_source)
                            source_ip = _port_forward_guest_ip(promo_source, src_meta)
                        except Exception:
                            source_ip = None

                    with state.lock:
                        actively_fenced, stale = self._check_ingress_observer(
                            state,
                            sync_epoch,
                            mark_pending_if_fenced=True,
                            include_pending_promotion=False,
                        )
                        if actively_fenced:
                            return None, None
                        if stale:
                            continue
                        if promo_source is not None and source_ip is None:
                            # Source lease ownership could not be confirmed (e.g.
                            # transient timeout); keep ingress suspended and
                            # preserve pending_promotion_source for retry.
                            self.suspend_sandbox_ingress(sandbox_id)
                            self._bump_ingress_epoch_locked(state)
                            return None, None
                        if (
                            promo_source is not None
                            and source_ip is not None
                            and guest_ip == source_ip
                        ):
                            # The fork's IP lease was transferred to the promoted source.
                            self._release_sandbox_ingress_locked(sandbox_id)
                            with self._ingress_fence_lock:
                                if (
                                    state.pending_promotion_source == promo_source
                                    and state.active_exposers == 0
                                ):
                                    state.pending_promotion_source = None
                            self._bump_ingress_epoch_locked(state)
                            return status, None
                        if self.registry.has_ports(sandbox_id):
                            self.registry.update_sandbox_ports_guest_ip(
                                sandbox_id, guest_ip
                            )
                            if status == "running":
                                self._port_manager.activate_sandbox(
                                    sandbox_id, guest_ip
                                )
                            else:
                                self._port_manager.suspend_sandbox(sandbox_id)
                        if self.registry.has_preview_endpoints(sandbox_id):
                            self.registry.update_sandbox_preview_guest_ip(
                                sandbox_id, guest_ip
                            )
                            if self._preview_server is not None:
                                self._preview_server.register_or_update_sandbox(
                                    sandbox_id,
                                    guest_ip,
                                    running=(status == "running"),
                                )
                        with self._ingress_fence_lock:
                            if (
                                promo_source is not None
                                and source_ip is not None
                                and state.pending_promotion_source == promo_source
                                and state.active_exposers == 0
                            ):
                                state.pending_promotion_source = None
                        self._bump_ingress_epoch_locked(state)
                    return status, guest_ip
                if allow_defer:
                    self._schedule_deferred_ingress_sync(sandbox_id, state)
                return None, None
        finally:
            self._end_ingress_observer(sandbox_id, state)

    def sync_sandbox_ports(
        self, sandbox_id: str
    ) -> tuple[str | None, str | None]:
        return self.sync_sandbox_ingress(sandbox_id)

    def _best_effort_sync_sandbox_ingress(
        self,
        sandbox_id: str,
        *,
        promotion_source_guest_ip: str | None = None,
        allow_defer: bool = True,
    ) -> tuple[str | None, str | None]:
        try:
            return self.sync_sandbox_ingress(
                sandbox_id,
                promotion_source_guest_ip=promotion_source_guest_ip,
                allow_defer=allow_defer,
            )
        except Exception as exc:
            logger.warning(
                "ingress state sync failed for %s (keeping fenced state): %s",
                sandbox_id,
                exc,
            )
            return None, None

    def _best_effort_sync_sandbox_ports(
        self, sandbox_id: str
    ) -> tuple[str | None, str | None]:
        return self._best_effort_sync_sandbox_ingress(sandbox_id)

    def _proxy_with_promotion_port_fencing(
        self,
        *,
        tenant_id: str,
        sandbox_id: str,
        subpath: str,
        daemon_path: str,
        payload: dict[str, Any] | None,
        timeout: float,
    ) -> dict[str, Any]:
        """Fence exposed L4 ports and L7 preview endpoints around fork promotion
        / txn commit. Zero extra daemon RPCs when the tenant has no ingress."""
        fork_id: str | None = None
        if subpath == "/processes/merge":
            raw_fork = (payload or {}).get("fork_sandbox_id")
            if isinstance(raw_fork, str) and raw_fork:
                fork_id = raw_fork
        else:
            try:
                txn_resp = self.proxy(
                    "GET", f"/sandboxes/{sandbox_id}/txn", None, _FAST_TIMEOUT_S
                )
                txn_obj = txn_resp.get("txn") if isinstance(txn_resp, dict) else None
                if isinstance(txn_obj, dict):
                    raw_fork = txn_obj.get("fork_sandbox_id")
                    if isinstance(raw_fork, str) and raw_fork:
                        fork_id = raw_fork
            except _NotFound:
                pass
            except _DaemonError as exc:
                if exc.status_code != 404:
                    raise

        if fork_id == sandbox_id:
            fork_id = None
        fork_owned = False
        if fork_id is not None:
            fork_row = self.registry.get_sandbox(fork_id)
            fork_owned = fork_row is not None and fork_row["tenant_id"] == tenant_id

        source_fenced = False
        fork_fenced = False
        try:
            self._begin_ingress_fence(sandbox_id)
            source_fenced = True
            if fork_owned and fork_id is not None:
                self._begin_ingress_fence(fork_id)
                fork_fenced = True
            return self.proxy("POST", daemon_path, payload, timeout)
        finally:
            source_guest_ip: str | None = None
            try:
                if source_fenced:
                    _, source_guest_ip = self._end_ingress_fence(sandbox_id, resync=True)
            finally:
                if fork_fenced and fork_id is not None:
                    self._end_ingress_fence(
                        fork_id,
                        resync=False,
                        promotion_source=sandbox_id,
                        promotion_source_guest_ip=source_guest_ip,
                    )

    def _reconcile_promoted_fork_ports(
        self,
        *,
        sandbox_id: str,
        fork_id: str,
        source_guest_ip: str | None,
    ) -> None:
        """After promotion, revoke fork ingress if the fork lost its lease to
        the source sandbox; otherwise reconcile normally."""
        state, _, _ = self._begin_ingress_observer(fork_id)
        try:
            with state.lock:
                if self.registry.has_ingress(fork_id):
                    with self._ingress_fence_lock:
                        state.pending_promotion_source = sandbox_id
        finally:
            self._end_ingress_observer(fork_id, state)
        self._best_effort_sync_sandbox_ingress(
            fork_id, promotion_source_guest_ip=source_guest_ip
        )

    @property
    def registry(self) -> GatewayRegistry:
        registry = self._registry
        if registry is None:
            raise RuntimeError("gateway is not started")
        return registry

    @property
    def port_manager(self) -> PortManager:
        return self._port_manager

    @property
    def port(self) -> int:
        """The bound TCP port (useful with port=0 in tests)."""
        return self._port

    @property
    def admin_socket_path(self) -> Path:
        return self._admin_socket_path

    # ----- daemon access ----------------------------------------------------

    def proxy(
        self,
        method: str,
        daemon_path: str,
        body: dict[str, Any] | None,
        timeout: float,
    ) -> dict[str, Any]:
        """One `DaemonClient` call with the route's timeout, translating
        transport failures into the gateway's error taxonomy."""
        try:
            if method == "GET":
                return self._client.get_json(daemon_path, timeout_seconds=timeout)
            if method == "DELETE":
                if body:
                    # `DaemonClient.delete` is body-less; the daemon's
                    # checkpoint DELETE takes an optional JSON body
                    # (cascade), so drop to the private request seam.
                    return self._client._request_json(
                        "DELETE",
                        daemon_path,
                        body=json.dumps(body).encode("utf-8"),
                        timeout_seconds=timeout,
                    )
                return self._client.delete(daemon_path, timeout_seconds=timeout)
            return self._client.post_json(daemon_path, body or None, timeout_seconds=timeout)
        except DaemonRequestError as exc:
            raise _DaemonError(exc) from exc
        except FileNotFoundError as exc:
            raise _DaemonUnreachable(str(exc)) from exc
        except TimeoutError as exc:
            raise _GatewayTimeout(
                f"daemon call timed out after {timeout:.0f}s: {method} {daemon_path}"
            ) from exc

    def require_owned(self, tenant_id: str, sandbox_id: str) -> dict[str, Any]:
        """Ownership gate for every per-sandbox route. Unknown, other
        tenant's, pending, or killed -> 404 (never 403 — don't leak
        existence); lost -> 410."""
        row = self.registry.get_sandbox(sandbox_id)
        if row is None or row["tenant_id"] != tenant_id or row["status"] in ("pending", "killed"):
            raise _NotFound(f"unknown sandbox: {sandbox_id}")
        if row["status"] == "lost":
            raise _SandboxLost(
                f"sandbox {sandbox_id} was lost to a daemon restart (pre-S5 semantics)"
            )
        return row

    # ----- reconciliation -----------------------------------------------------

    def reconcile(self) -> None:
        """Startup pass (the only one in v0 — no periodic loop, §10):

        1. `/info` boot identity (pid) vs the last stored value; on
           mismatch every active row flips `lost`.
        2. Pending rows are matched against daemon sandboxes via the
           injected `gateway_intent_id` metadata: match -> `active`
           under the real id; no match -> reaped.
        3. Active rows whose sandbox the daemon no longer lists flip
           `lost`; daemon sandboxes with no row are logged as orphans
           and stay invisible to every tenant."""
        registry = self.registry
        info = self.proxy("GET", "/info", None, _FAST_TIMEOUT_S)
        boot_id = str(info.get("pid"))
        stored = registry.get_meta("daemon_boot_id")
        if stored is not None and stored != boot_id:
            lost = registry.mark_all_active_lost()
            logger.warning(
                "daemon boot identity changed (%s -> %s); marked %d sandbox rows lost",
                stored,
                boot_id,
                lost,
            )
        listing = self.proxy("GET", "/sandboxes", None, _FAST_TIMEOUT_S)
        present: set[str] = set()
        intents: dict[str, str] = {}
        for row in listing.get("sandboxes") or []:
            sandbox_id = str(row.get("sandbox_id") or "")
            if not sandbox_id:
                continue
            present.add(sandbox_id)
            metadata = row.get("metadata") or {}
            intent = metadata.get(GATEWAY_INTENT_METADATA_KEY)
            if intent:
                intents[str(intent)] = sandbox_id
        for pending in registry.pending_rows():
            intent_id = pending["sandbox_id"]
            matched = intents.get(intent_id)
            if matched and registry.get_sandbox(matched) is None:
                registry.complete_create(intent_id, matched)
                logger.info(
                    "reconciled pending create %s -> active sandbox %s", intent_id, matched
                )
            else:
                registry.abort_create(intent_id)
                logger.info("reaped pending create %s (no matching daemon sandbox)", intent_id)
        missing = registry.mark_missing_lost(present)
        if missing:
            logger.warning(
                "marked %d sandbox rows lost (daemon no longer lists them): %s",
                len(missing),
                ", ".join(missing),
            )
        orphans = present - registry.all_tracked_ids()
        if orphans:
            logger.warning(
                "daemon has %d sandbox(es) with no registry row (invisible to tenants; "
                "operator cleanup, see S5): %s",
                len(orphans),
                ", ".join(sorted(orphans)),
            )
        registry.set_meta("daemon_boot_id", boot_id)

    def _periodic_reconcile(self) -> None:
        """Lightweight periodic reconciliation: compare daemon listing against
        the registry and mark vanished sandboxes as lost. Runs every
        `_reconcile_interval` seconds inside `serve_forever`."""
        known_before = self.registry.all_tracked_ids()
        tracked_sids: set[str] = {
            str(a["sandbox_id"]) for a in self.registry.list_all_port_allocations()
        }
        tracked_sids.update(
            str(e["sandbox_id"])
            for e in self.registry.list_all_active_preview_endpoints()
        )
        observers: dict[str, tuple[_IngressFenceState, int]] = {}
        pending_promos: list[str] = []
        try:
            for sid in tracked_sids:
                state, snap_epoch, _ = self._begin_ingress_observer(sid)
                observers[sid] = (state, snap_epoch)
            try:
                listing = self.proxy("GET", "/sandboxes", None, _FAST_TIMEOUT_S)
            except (_DaemonUnreachable, _GatewayTimeout, FileNotFoundError):
                logger.debug("periodic reconcile skipped: daemon unreachable")
                return
            except Exception as exc:
                logger.warning("periodic reconcile failed: %s", exc)
                return
            present: set[str] = set()
            daemon_status: dict[str, str] = {}
            daemon_rows: dict[str, dict[str, Any]] = {}
            for row in listing.get("sandboxes") or []:
                sid = str(row.get("sandbox_id") or "")
                if sid:
                    present.add(sid)
                    daemon_status[sid] = str(row.get("status") or "")
                    daemon_rows[sid] = row
            lost_ids = self.registry.mark_missing_lost(
                present, candidate_ids=known_before
            )
            if lost_ids:
                for sid in lost_ids:
                    self.release_sandbox_ingress(sid)
                logger.warning(
                    "periodic reconcile: marked %d sandboxes lost", len(lost_ids)
                )
            self._reconcile_ports(daemon_rows, observers=observers)
            self._reconcile_preview_endpoints(daemon_rows, observers=observers)
            # Retry any unresolved promotion reconciliations (e.g. after a
            # transient source-lookup timeout) outside observer pinning.
            with self._ingress_fence_lock:
                for sid, (state, _) in observers.items():
                    if (
                        state.pending_promotion_source is not None
                        and state.active_fences == 0
                    ):
                        pending_promos.append(sid)
            orphans = present - self.registry.all_tracked_ids()
            if orphans:
                logger.info(
                    "periodic reconcile: %d daemon orphans (not in registry)",
                    len(orphans),
                )
            self._reap_idle_sandboxes(daemon_status)
        finally:
            for sid, (state, _) in observers.items():
                self._end_ingress_observer(sid, state)
        for sid in pending_promos:
            self._best_effort_sync_sandbox_ingress(sid)

    def _reconcile_preview_endpoints(
        self,
        daemon_rows: dict[str, dict[str, Any]],
        *,
        observers: dict[str, tuple[_IngressFenceState, int]] | None = None,
    ) -> None:
        if self._preview_server is None:
            return
        endpoints = self.registry.list_all_active_preview_endpoints()
        if not endpoints:
            return
        by_sandbox: dict[str, list[dict[str, Any]]] = {}
        for ep in endpoints:
            by_sandbox.setdefault(str(ep["sandbox_id"]), []).append(ep)
        for sid, eps in by_sandbox.items():
            obs = observers.get(sid) if observers is not None else None
            if observers is not None and obs is None:
                continue
            row = daemon_rows.get(sid)
            if obs is not None:
                state, snap_epoch = obs
            else:
                state, snap_epoch, _ = self._begin_ingress_observer(sid)
            try:
                with state.lock:
                    if self._is_ingress_observer_stale(state, snap_epoch):
                        continue
                    if row is None:
                        self._release_sandbox_ingress_locked(sid)
                        continue
                    status, metadata = _extract_daemon_sandbox_view(row)
                    try:
                        guest_ip = _port_forward_guest_ip(sid, metadata)
                    except _BadRequest:
                        self._release_sandbox_ingress_locked(sid)
                        continue
                    if any(e.get("guest_ip") != guest_ip for e in eps):
                        self.registry.update_sandbox_preview_guest_ip(sid, guest_ip)
                    self._preview_server.register_or_update_sandbox(
                        sid, guest_ip, running=(status == "running")
                    )
            finally:
                if obs is None:
                    self._end_ingress_observer(sid, state)

    def _reconcile_ports(
        self,
        daemon_rows: dict[str, dict[str, Any]],
        *,
        observers: dict[str, tuple[_IngressFenceState, int]] | None = None,
    ) -> None:
        """Ensure persisted port forwarders match live daemon status & guest_ip."""
        allocations = self.registry.list_all_port_allocations()
        if not allocations:
            return
        by_sandbox: dict[str, list[dict[str, Any]]] = {}
        for alloc in allocations:
            by_sandbox.setdefault(str(alloc["sandbox_id"]), []).append(alloc)
        for sid, allocs in by_sandbox.items():
            obs = observers.get(sid) if observers is not None else None
            if observers is not None and obs is None:
                continue
            row = daemon_rows.get(sid)
            if obs is not None:
                state, snap_epoch = obs
            else:
                state, snap_epoch, _ = self._begin_ingress_observer(sid)
            try:
                with state.lock:
                    if self._is_ingress_observer_stale(state, snap_epoch):
                        continue
                    if row is None:
                        self.release_sandbox_ports(sid)
                        continue
                    status, metadata = _extract_daemon_sandbox_view(row)
                    try:
                        guest_ip = _port_forward_guest_ip(sid, metadata)
                    except _BadRequest:
                        self.release_sandbox_ports(sid)
                        continue
                    if any(a.get("guest_ip") != guest_ip for a in allocs):
                        self.registry.update_sandbox_ports_guest_ip(sid, guest_ip)
                    if status == "running":
                        self._port_manager.activate_sandbox(sid, guest_ip)
                    else:
                        self._port_manager.suspend_sandbox(sid)
            finally:
                if obs is None:
                    self._end_ingress_observer(sid, state)

    def _reap_idle_sandboxes(self, daemon_status: dict[str, str]) -> None:
        """Apply ``idle_action`` to active sandboxes past their ``idle_timeout``.

        Only sandboxes the daemon reports as running are eligible — one that
        is already paused/stopped has already been reclaimed and is left alone
        until the user resumes/starts it (which resets its activity clock)."""
        now_ts = time.time()
        for row in self.registry.list_active_with_idle():
            sid = str(row["sandbox_id"])
            if daemon_status.get(sid, "").lower() != "running":
                continue
            if (
                self._preview_server is not None
                and self._preview_server.has_active_traffic(sid)
            ):
                continue
            if not _idle_timeout_expired(row, now_ts):
                continue

            # The listing above is only a candidate snapshot. Activity may
            # have refreshed the row after it was read. Coordinate with all
            # activity-bearing routes and re-read under exclusive reclaim
            # ownership before making a lifecycle decision.
            with self._activity_gate.reclaim_if_available(sid) as acquired:
                if not acquired:
                    continue
                fresh_row = self.registry.get_sandbox(sid)
                if (
                    fresh_row is None
                    or fresh_row.get("status") != "active"
                    or not _idle_timeout_expired(fresh_row, time.time())
                ):
                    continue

                action = fresh_row.get("idle_action") or DEFAULT_IDLE_ACTION
                checkpoint_id = _idle_reclaim_checkpoint_id(fresh_row, action)
                self.registry.record_idle_reclaim(
                    sid,
                    action=action,
                    status="in_progress",
                    checkpoint_id=checkpoint_id,
                )
                try:
                    result = self._apply_idle_action(
                        sid, action, checkpoint_id=checkpoint_id
                    )
                except Exception as exc:
                    self.registry.record_idle_reclaim(
                        sid,
                        action=action,
                        status="failed",
                        checkpoint_id=checkpoint_id,
                        error=str(exc),
                    )
                    # Leave the row active so a later pass retries.
                    logger.warning(
                        "idle reclaim failed for %s (action=%s): %s",
                        sid,
                        action,
                        exc,
                    )
                    continue

                # checkpoint_stop always keeps the id allocated and persisted
                # before the RPC. Never replace it with an unexpected daemon id.
                if checkpoint_id is None:
                    checkpoint_id_raw = result.get("checkpoint_id")
                    checkpoint_id = (
                        None
                        if checkpoint_id_raw is None
                        else str(checkpoint_id_raw)
                    )
                status = "succeeded" if result.get("ok") else "failed"
                error = None if status == "succeeded" else str(
                    result.get("message") or result.get("error") or "idle action failed"
                )
                self.registry.record_idle_reclaim(
                    sid,
                    action=action,
                    status=status,
                    checkpoint_id=checkpoint_id,
                    error=error,
                )
                if status != "succeeded":
                    logger.warning(
                        "idle reclaim did not complete for %s (action=%s): %s",
                        sid,
                        action,
                        error,
                    )

    def _apply_idle_action(
        self,
        sandbox_id: str,
        action: str,
        *,
        checkpoint_id: str | None = None,
    ) -> dict[str, Any]:
        result: dict[str, Any]
        if action == "pause":
            self._begin_ingress_fence(sandbox_id)
            resync = False
            try:
                result = self.proxy(
                    "POST",
                    f"/sandboxes/{sandbox_id}/pause",
                    None,
                    _RECLAIM_TIMEOUT_S,
                )
            except Exception:
                resync = True
                raise
            finally:
                self._end_ingress_fence(sandbox_id, resync=resync)
            logger.info("idle reclaim: paused %s", sandbox_id)
        elif action == "stop":
            self._begin_ingress_fence(sandbox_id)
            resync = False
            try:
                result = self.proxy(
                    "POST",
                    f"/sandboxes/{sandbox_id}/stop",
                    None,
                    _RECLAIM_TIMEOUT_S,
                )
            except Exception:
                resync = True
                raise
            finally:
                self._end_ingress_fence(sandbox_id, resync=resync)
            logger.info("idle reclaim: stopped %s", sandbox_id)
        elif action == "checkpoint_stop":
            if checkpoint_id is None:
                raise ValueError("checkpoint_stop requires a preallocated checkpoint id")
            self._begin_ingress_fence(sandbox_id)
            resync = False
            failed = False
            try:
                result = self.proxy(
                    "POST",
                    f"/sandboxes/{sandbox_id}/checkpoint-stop",
                    {"checkpoint_id": checkpoint_id},
                    _RECLAIM_TIMEOUT_S,
                )
            except Exception:
                resync = True
                raise
            else:
                failed = (
                    not result.get("ok")
                    or result.get("status") != "succeeded"
                    or not result.get("checkpoint_id")
                    or str(result.get("checkpoint_id")) != checkpoint_id
                    or not result.get("stopped")
                )
                resync = failed
            finally:
                self._end_ingress_fence(sandbox_id, resync=resync)
            if failed:
                return {**result, "ok": False}
            logger.info(
                "idle reclaim: checkpoint=%s + stopped %s",
                result["checkpoint_id"],
                sandbox_id,
            )
        elif action == "kill":
            self.release_sandbox_ingress(sandbox_id)
            result = self.proxy(
                "DELETE", f"/sandboxes/{sandbox_id}", None, _RECLAIM_TIMEOUT_S
            )
            self.registry.set_status(sandbox_id, "killed")
            logger.info("idle reclaim: killed %s", sandbox_id)
        else:
            raise ValueError(f"unknown idle action {action!r}")
        return result

    def _rehydrate_ports(self) -> None:
        """Restart forwarders for persisted port allocations (S5).

        Called once at startup after reconcile(). Skips allocations whose
        sandbox is no longer active or no longer has a safe isolated-network
        target; removes DB rows for ports that cannot be re-bound; preserves
        suspended fencing for paused/stopped sandboxes."""
        allocations = self.registry.list_all_port_allocations()
        if not allocations:
            return
        # Only rehydrate for sandboxes that are still active
        active_ids = self.registry.active_sandbox_ids()
        listing = self.proxy("GET", "/sandboxes", None, _FAST_TIMEOUT_S)
        daemon_rows = {
            str(row.get("sandbox_id")): row
            for row in listing.get("sandboxes") or []
            if row.get("sandbox_id")
        }
        rebuilt = 0
        cleaned = 0
        for alloc in allocations:
            sid = alloc["sandbox_id"]
            if sid not in active_ids:
                # Sandbox is lost/killed — clean up stale DB row
                self.registry.release_port(sid, alloc["guest_port"])
                cleaned += 1
                continue
            row = daemon_rows.get(sid)
            if row is None:
                self.registry.release_port(sid, alloc["guest_port"])
                cleaned += 1
                continue
            status, metadata = _extract_daemon_sandbox_view(row)
            try:
                guest_ip = _port_forward_guest_ip(sid, metadata)
            except _BadRequest as exc:
                self.registry.release_port(sid, alloc["guest_port"])
                cleaned += 1
                logger.warning(
                    "port rehydration: unsafe target for %s:%d — released: %s",
                    sid,
                    alloc["guest_port"],
                    exc,
                )
                continue
            if guest_ip != alloc["guest_ip"]:
                self.registry.update_port_guest_ip(
                    sid, alloc["guest_port"], guest_ip
                )
            try:
                self._port_manager.rehydrate(
                    alloc["host_port"],
                    guest_ip,
                    alloc["guest_port"],
                    sandbox_id=sid,
                    suspended=(status != "running"),
                )
                rebuilt += 1
            except OSError:
                # Port occupied — release the DB row
                self.registry.release_port(sid, alloc["guest_port"])
                cleaned += 1
                logger.warning(
                    "port rehydration: cannot bind host_port %d for %s:%d — released",
                    alloc["host_port"], sid, alloc["guest_port"],
                )
        if rebuilt or cleaned:
            logger.info(
                "port rehydration: rebuilt %d forwarders, cleaned %d stale rows",
                rebuilt, cleaned,
            )

    def _rehydrate_preview_endpoints(self) -> None:
        """Seed PreviewServer targets for persisted active preview endpoints."""
        endpoints = self.registry.list_all_active_preview_endpoints()
        if not endpoints:
            return
        active_ids = self.registry.active_sandbox_ids()
        listing = self.proxy("GET", "/sandboxes", None, _FAST_TIMEOUT_S)
        daemon_rows = {
            str(row.get("sandbox_id")): row
            for row in listing.get("sandboxes") or []
            if row.get("sandbox_id")
        }
        seen_sids: set[str] = set()
        for ep in endpoints:
            sid = str(ep["sandbox_id"])
            if sid in seen_sids:
                continue
            seen_sids.add(sid)
            sbx_row = self.registry.get_sandbox(sid)
            if (
                sid not in active_ids
                or sbx_row is None
                or sbx_row.get("incarnation_id") != ep["incarnation_id"]
            ):
                self.registry.revoke_sandbox_preview_endpoints(sid)
                continue
            row = daemon_rows.get(sid)
            if row is None:
                self.registry.revoke_sandbox_preview_endpoints(sid)
                continue
            status, metadata = _extract_daemon_sandbox_view(row)
            try:
                guest_ip = _port_forward_guest_ip(sid, metadata)
            except _BadRequest:
                self.registry.revoke_sandbox_preview_endpoints(sid)
                continue
            self.registry.update_sandbox_preview_guest_ip(sid, guest_ip)
            if self._preview_server is not None:
                self._preview_server.register_or_update_sandbox(
                    sid, guest_ip, running=(status == "running")
                )

    # ----- lifecycle ------------------------------------------------------

    def start(self) -> None:
        if self._registry is not None:
            raise RuntimeError("gateway is already started")
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._registry = GatewayRegistry(self._data_dir / "gateway.sqlite3")
        try:
            # Fail fast when the daemon is unreachable at boot — a gateway
            # that cannot see its daemon has nothing truthful to serve.
            self.reconcile()
            if self._preview_config is not None:
                self._preview_server = PreviewServer(
                    self._preview_config,
                    self._registry,
                    on_sandbox_activity=self._registry.touch,
                )
                self._preview_server.start()
            self._rehydrate_ports()
            self._rehydrate_preview_endpoints()
            handler = _build_handler(self)

            class _HighBacklogHTTPServer(ThreadingHTTPServer):
                request_queue_size = 1024
                daemon_threads = True

            self._http_server = _HighBacklogHTTPServer((self._host, self._port), handler)
            self._port = int(self._http_server.server_address[1])
            admin_handler = _build_admin_handler(self)
            self._admin_server = serve_unix_socket(self._admin_socket_path, admin_handler)
        except Exception:
            self.stop()
            raise
        for name, server in (
            ("crab-gateway-http", self._http_server),
            ("crab-gateway-admin", self._admin_server),
        ):
            thread = threading.Thread(target=server.serve_forever, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)
        logger.info(
            "crab-gateway ready: http=%s:%d admin=%s registry=%s daemon=%s",
            self._host,
            self._port,
            self._admin_socket_path,
            self.registry.path,
            self._client.socket_path,
        )

    def stop(self) -> None:
        for server in (self._http_server, self._admin_server):
            if server is not None:
                try:
                    server.shutdown()
                    server.server_close()
                except Exception:
                    logger.exception("gateway server shutdown failed")
        self._http_server = None
        self._admin_server = None
        for thread in self._threads:
            thread.join(timeout=5.0)
        self._threads = []
        try:
            if self._admin_socket_path.exists():
                self._admin_socket_path.unlink()
        except OSError:
            pass
        if self._preview_server is not None:
            try:
                self._preview_server.stop()
            except Exception:
                logger.exception("preview server shutdown failed")
            self._preview_server = None
        if self._registry is not None:
            self._registry.close()
            self._registry = None
        self._port_manager.shutdown()

    def request_shutdown(self) -> None:
        self._stop_event.set()

    def serve_forever(self) -> None:
        """Block until SIGTERM/SIGINT or `request_shutdown()`."""
        self._install_signal_handlers()
        last_reconcile = time.monotonic()
        try:
            while not self._stop_event.wait(timeout=1.0):
                now = time.monotonic()
                if now - last_reconcile >= self._reconcile_interval:
                    last_reconcile = now
                    self._periodic_reconcile()
        finally:
            self.stop()

    def _install_signal_handlers(self) -> None:
        def _on_signal(signum: int, _frame: Any) -> None:
            logger.info("gateway received signal %d; shutting down", signum)
            self._stop_event.set()

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, _on_signal)
            except ValueError:
                # Not on the main thread; skipped in test embedding.
                pass
