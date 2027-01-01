"""Crab daemon process — the long-running host service.

The daemon owns exactly one in-process Engine (`crab.engine.Engine`)
and exposes it over a Unix-socket HTTP API. Clients (the SDK proxy in
`crab.remote_engine.RemoteEngine` and the `crab` CLI) translate
each user-facing call into one of these endpoints.

Running model:
  - One daemon per host. The daemon is the sole owner of runc state,
    ZFS datasets, the host inspector subprocess, the LLM interceptor,
    the LLM forwarder, and the sandbox network bridge.
  - The daemon's lifecycle is independent of any client. `Sandbox(...)`
    and `sbx.kill()` only affect sandbox lifecycles — they never stop
    the daemon. The daemon stops only on SIGTERM/SIGINT or an explicit
    `POST /shutdown`.
  - State persistence across daemon restarts is deferred. A v1 restart
    starts with an empty sandbox registry; cleanup of leftover runc
    state is the operator's responsibility (`crab sandbox rm` is
    available once the daemon is back up).

Auth: file-permission gating on the Unix socket only (0600 to the
daemon user). Richer schemes are a follow-up.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import signal
import sys
import threading
import time as _time
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Callable

from ..engine import Engine, EngineConfig, resolve_sandbox_network_mode
from ..errors import (
    ImageAuthenticationError,
    ImageCompatibilityError,
    ImageInsufficientDiskError,
    ImageNotFoundError,
    ImagePlatformError,
    ImagePolicyError,
    ImagePullError,
    ImagePullTimeoutError,
    ImageRateLimitError,
    ImageReferenceError,
    ImageTooLargeError,
    SandboxCreateCleanupError,
    SandboxExecCleanupError,
    SandboxExecTimeout,
    SandboxImageError,
)
from ..ids import CheckpointId, JobId, SandboxId
from ..merging import MergeError
from ..process_merge import ProcessMergeConflict
from ..models import SandboxSnapshot, utc_now
from ..runtime.guest_agent import (
    DEFAULT_GUEST_AGENT_BIN,
    GuestAgentRejectedError,
    GuestAgentUnsupportedError,
    validate_guest_agent_bin,
)
from ..txn import TxnAbortError, TxnActiveError, TxnCommitConflict, TxnError, TxnMismatchError, TxnNotAbortable
from .transport import (
    DEFAULT_SOCKET_PERMS,
    FORBIDDEN_CLIENT_LAUNCH_METADATA_KEYS,
    default_socket_path,
    serve_unix_socket,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Background job tracking — stores checkpoint/changeset results so the SDK
# can poll for completion via GET /sandboxes/{id}/jobs/{job_id}.
# ---------------------------------------------------------------------------

_JOB_TTL_SECONDS: float = 300.0  # 5 minutes


class _JobStore:
    """Thread-safe in-memory store for async job results."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # job_id → {"status": "pending"|"completed"|"failed", "result": ..., "ts": float}
        self._jobs: dict[str, dict[str, Any]] = {}
        # Monotonic completion timestamps + FIFO queue for O(1) amortized TTL eviction
        # unaffected by wall-clock adjustments.
        self._terminal_mono: dict[str, float] = {}
        self._expiry_queue: deque[tuple[float, str]] = deque()

    def register(self, job_id: str) -> None:
        with self._lock:
            now_mono = _time.monotonic()
            self._gc(now_mono)
            self._terminal_mono.pop(job_id, None)
            self._jobs[job_id] = {"status": "pending", "result": None, "ts": _time.time()}

    def complete(self, job_id: str, result: dict[str, Any]) -> None:
        with self._lock:
            now_mono = _time.monotonic()
            self._gc(now_mono)
            self._jobs[job_id] = {"status": "completed", "result": result, "ts": _time.time()}
            self._terminal_mono[job_id] = now_mono
            self._expiry_queue.append((now_mono, job_id))

    def fail(self, job_id: str, error: str) -> None:
        with self._lock:
            now_mono = _time.monotonic()
            self._gc(now_mono)
            self._jobs[job_id] = {"status": "failed", "error": error, "ts": _time.time()}
            self._terminal_mono[job_id] = now_mono
            self._expiry_queue.append((now_mono, job_id))

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._gc(_time.monotonic())
            return self._jobs.get(job_id)

    def _gc(self, now_mono: float | None = None) -> None:
        """Remove expired terminal entries in amortized O(1) (caller holds lock)."""
        if now_mono is None:
            now_mono = _time.monotonic()
        cutoff = now_mono - _JOB_TTL_SECONDS
        while self._expiry_queue and self._expiry_queue[0][0] < cutoff:
            mono_ts, job_id = self._expiry_queue.popleft()
            if self._terminal_mono.get(job_id) == mono_ts:
                del self._terminal_mono[job_id]
                entry = self._jobs.get(job_id)
                if entry is not None and entry["status"] != "pending":
                    del self._jobs[job_id]


# Module-level singleton (lives for daemon process lifetime).
_job_store = _JobStore()


# ---------------------------------------------------------------------------
# Per-sandbox checkpoint backpressure — a new /action must wait for that
# sandbox's in-flight background checkpoint (if any) to finish before it
# starts exec, so a slow checkpoint delays (never drops) the next request.
# ---------------------------------------------------------------------------

_BACKPRESSURE_TIMEOUT_SECONDS: float = 600.0
_QUIESCE_TIMEOUT_SECONDS: float = 540.0


class _CheckpointBackpressure:
    """Per-sandbox gate around background checkpoint work.

    Each sandbox owns a ``threading.Event``:
      * ``is_set()`` (idle)  -> no background checkpoint is in flight
      * cleared     (busy)   -> a background checkpoint is running

    A request calls :meth:`wait_idle` before exec; if a prior checkpoint is
    still running it blocks until that checkpoint's thread sets the event
    again (bounded by *timeout*). The background thread must call
    :meth:`begin` before starting and ``event.set()`` in a ``finally``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: dict[str, threading.Event] = {}

    def _event_for(self, sandbox_id: str) -> threading.Event:
        with self._lock:
            ev = self._events.get(sandbox_id)
            if ev is None:
                ev = threading.Event()
                ev.set()  # a freshly-seen sandbox starts idle
                self._events[sandbox_id] = ev
            return ev

    def wait_idle(self, sandbox_id: str, timeout: float) -> bool:
        """Block until no background checkpoint is in flight for *sandbox_id*.
        Returns True if idle (or became idle), False if *timeout* elapsed."""
        ev = self._event_for(sandbox_id)
        if ev.is_set():
            return True
        return ev.wait(timeout=timeout)

    def begin(self, sandbox_id: str) -> threading.Event:
        """Mark a background checkpoint as starting; returns the event so the
        background thread can ``set()`` it on completion."""
        ev = self._event_for(sandbox_id)
        ev.clear()
        return ev


# Module-level singleton (lives for daemon process lifetime).
_ckpt_backpressure = _CheckpointBackpressure()


class _SandboxActivityGate:
    """Per-sandbox coordination between commands, background work and
    lifecycle transitions.

    Commands may run concurrently, but they wait while a lifecycle transition
    is active or an asynchronous checkpoint/changeset is still running. A
    lifecycle transition claims the sandbox first (blocking new commands), then
    waits for existing commands and background work to drain. If the bounded
    wait expires, the caller must *not* pause/stop the sandbox.

    ``begin_background`` is intentionally allowed after a lifecycle waiter has
    claimed the sandbox: ``action_sandbox`` reserves its background work while
    it still owns an active command slot, so the lifecycle waiter will observe
    both counts and cannot slip between exec completion and checkpoint start.
    """

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._states: dict[str, dict[str, int | bool]] = {}

    def _state_locked(self, sandbox_id: str) -> dict[str, int | bool]:
        state = self._states.get(sandbox_id)
        if state is None:
            state = {"commands": 0, "background": 0, "lifecycle": False}
            self._states[sandbox_id] = state
        return state

    @staticmethod
    def _remaining(deadline: float) -> float:
        return max(0.0, deadline - _time.monotonic())

    def begin_command(self, sandbox_id: str, *, timeout: float) -> bool:
        deadline = _time.monotonic() + max(0.0, float(timeout))
        with self._condition:
            state = self._state_locked(sandbox_id)
            while bool(state["lifecycle"]) or int(state["background"]) > 0:
                remaining = self._remaining(deadline)
                if remaining <= 0:
                    return False
                self._condition.wait(timeout=remaining)
            state["commands"] = int(state["commands"]) + 1
            return True

    def end_command(self, sandbox_id: str) -> None:
        with self._condition:
            state = self._state_locked(sandbox_id)
            state["commands"] = max(0, int(state["commands"]) - 1)
            self._condition.notify_all()

    def begin_background(self, sandbox_id: str) -> None:
        with self._condition:
            state = self._state_locked(sandbox_id)
            state["background"] = int(state["background"]) + 1
            self._condition.notify_all()

    def end_background(self, sandbox_id: str) -> None:
        with self._condition:
            state = self._state_locked(sandbox_id)
            state["background"] = max(0, int(state["background"]) - 1)
            self._condition.notify_all()

    def begin_lifecycle(self, sandbox_id: str, *, timeout: float) -> bool:
        deadline = _time.monotonic() + max(0.0, float(timeout))
        with self._condition:
            state = self._state_locked(sandbox_id)
            while bool(state["lifecycle"]):
                remaining = self._remaining(deadline)
                if remaining <= 0:
                    return False
                self._condition.wait(timeout=remaining)

            # Claim first so no new command can enter while existing work
            # drains. This closes the check-then-stop race.
            state["lifecycle"] = True
            while int(state["commands"]) > 0 or int(state["background"]) > 0:
                remaining = self._remaining(deadline)
                if remaining <= 0:
                    state["lifecycle"] = False
                    self._condition.notify_all()
                    return False
                self._condition.wait(timeout=remaining)
            return True

    def end_lifecycle(self, sandbox_id: str) -> None:
        with self._condition:
            state = self._state_locked(sandbox_id)
            state["lifecycle"] = False
            self._condition.notify_all()

    def snapshot(self, sandbox_id: str) -> dict[str, int | bool]:
        """Testing/diagnostic snapshot of the current counters."""
        with self._condition:
            return dict(self._state_locked(sandbox_id))


_sandbox_activity = _SandboxActivityGate()


# ---------------------------------------------------------------------------
# Route table — each handler runs in a worker thread and is given the
# parsed request body + path variables. Keeping routes small and explicit
# is preferable to a framework dependency.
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


class _Routes:
    """Routes the daemon serves. The handlers close over a `DaemonServer`
    instance and dispatch into the wrapped Engine."""

    def __init__(self, daemon: "DaemonServer") -> None:
        self._daemon = daemon

    @staticmethod
    def _begin_command(sandbox_id: str) -> None:
        if not _sandbox_activity.begin_command(
            sandbox_id, timeout=_BACKPRESSURE_TIMEOUT_SECONDS
        ):
            raise _BadRequest(
                f"sandbox {sandbox_id} stayed busy during a lifecycle transition"
            )

    @staticmethod
    def _begin_lifecycle(sandbox_id: str, operation: str) -> None:
        if not _sandbox_activity.begin_lifecycle(
            sandbox_id, timeout=_QUIESCE_TIMEOUT_SECONDS
        ):
            raise _BadRequest(
                f"{operation} deferred: sandbox {sandbox_id} still has active "
                "commands or background checkpoint work"
            )

    def healthz(self, body: dict[str, Any], **_: str) -> dict[str, Any]:
        return {"ok": True, "started": self._daemon.engine is not None}

    def info(self, body: dict[str, Any], **_: str) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        cfg = eng.config
        return {
            "ok": True,
            "version": 1,
            "pid": os.getpid(),
            "runtime": cfg.runtime,
            "default_image": cfg.default_image,
            "storage_root": str(eng.storage_root),
            "runtime_root": str(eng.runtime_root),
            "image_cache_root": str(eng.image_cache_root),
            "work_dir_host_root": str(eng.work_dir_host_root),
            "agent_state_root": str(eng.agent_state_root),
            "interceptor_base_url": eng.interceptor_base_url,
            "forwarder_base_url": eng.forwarder_base_url,
            "network_bridge_ip": eng.network_bridge_ip,
            "sandbox_network_default": resolve_sandbox_network_mode(
                cfg,
                runtime_name=eng.runtime.name,
                requested=None,
            ),
            "sandbox_count": len(self._daemon.sandbox_ids()),
        }

    def shutdown(self, body: dict[str, Any], **_: str) -> dict[str, Any]:
        # Schedule the shutdown for after the response has been sent so
        # the caller observes a clean 200. The daemon's own signal-driven
        # shutdown path takes care of stopping the Engine.
        self._daemon.request_shutdown()
        return {"ok": True, "scheduled": True}

    def _attach_lease_generation(
        self, eng: Any, sandbox_id: SandboxId, serialized: dict[str, Any]
    ) -> dict[str, Any]:
        net_mgr = getattr(eng, "_network_manager", None)
        lease_for = getattr(net_mgr, "lease_for", None)
        if callable(lease_for):
            try:
                lease = lease_for(sandbox_id)
            except Exception:
                lease = None
            if lease is not None:
                gen = getattr(lease, "lease_generation", None)
                if isinstance(gen, int):
                    meta = dict(serialized.get("metadata") or {})
                    meta["lease_generation"] = gen
                    serialized = {**serialized, "metadata": meta}
        return serialized

    def list_sandboxes(self, body: dict[str, Any], **_: str) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        rows: list[dict[str, Any]] = []
        for sandbox_id in self._daemon.sandbox_ids():
            try:
                description = eng.runtime.describe(sandbox_id)
            except KeyError:
                continue
            rows.append(
                self._attach_lease_generation(
                    eng, sandbox_id, _serialize_description(description)
                )
            )
        return {"ok": True, "sandboxes": rows}

    def describe_sandbox(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        try:
            description = eng.runtime.describe(sid)
        except KeyError as exc:
            raise _NotFound(f"unknown sandbox: {sandbox_id}") from exc
        runtime_state = None
        try:
            runtime_state = eng.runtime.inspect_runtime(sid)
        except Exception:
            logger.debug("inspect_runtime failed for %s", sandbox_id, exc_info=True)
        return {
            "ok": True,
            "description": self._attach_lease_generation(
                eng, sid, _serialize_description(description)
            ),
            "runtime_state": _serialize_runtime_state(runtime_state) if runtime_state else None,
        }

    def launch_sandbox(self, body: dict[str, Any], **_: str) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        runtime_name = str(body.get("runtime_name") or eng.runtime.name)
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
        raw_sandbox_id = metadata.get("sandbox_id")
        if raw_sandbox_id is None:
            sandbox_id = SandboxId.new()
        else:
            sandbox_id = _parse_sandbox_id(raw_sandbox_id, field="metadata.sandbox_id")
        metadata["sandbox_id"] = str(sandbox_id)
        if runtime_name == "runc":
            raw_image = metadata.get("image")
            if not isinstance(raw_image, str) or not raw_image.strip():
                raise _BadRequest("runc launch requires a non-empty string 'image'")
            metadata["image"] = raw_image.strip()
        # Server-derived launch resources only; never forward client-supplied
        # paths or dataset names into cleanup_failed_launch.
        prepared_state: dict[str, Any] = {}
        try:
            if runtime_name == "runc" or "image" in metadata:
                metadata = self._prepare_image_launch(
                    eng, metadata, prepared_state=prepared_state
                )
            sandbox_id = eng.runtime.launch(runtime_name, metadata)
        except Exception as exc:
            prepared_bundle_path: Path | None = prepared_state.get("bundle_path")
            prepared_dataset: str | None = prepared_state.get("dataset")
            cleanup_errors: list[str] = []
            cleanup = getattr(eng.runtime, "cleanup_failed_launch", None)
            if callable(cleanup):
                try:
                    cleanup_errors.extend(
                        cleanup(
                            sandbox_id,
                            bundle_path=prepared_bundle_path,
                            dataset=prepared_dataset,
                        )
                    )
                except Exception as cleanup_exc:
                    cleanup_errors.append(f"runtime cleanup: {cleanup_exc}")
            try:
                eng.release_network_lease(sandbox_id, strict=True)
            except Exception as cleanup_exc:
                cleanup_errors.append(f"network lease: {cleanup_exc}")
            self._daemon.unregister_sandbox(sandbox_id)
            if cleanup_errors:
                resources = (
                    str(prepared_bundle_path or "bundle"),
                    str(prepared_dataset or "dataset"),
                    "network lease",
                )
                if isinstance(exc, SandboxCreateCleanupError):
                    raise SandboxCreateCleanupError(
                        exc.sandbox_id,
                        exc.cause,
                        (*exc.cleanup_errors, *cleanup_errors),
                        resources=(*exc.resources, *resources),
                    ) from exc
                raise SandboxCreateCleanupError(
                    str(sandbox_id),
                    exc,
                    cleanup_errors,
                    resources=resources,
                ) from exc
            raise
        # Track in the daemon-side registry so /sandboxes lists it and
        # /shutdown can tear it down. The SDK Sandbox is the lifecycle
        # owner; this registry is a cheap mirror.
        self._daemon.register_sandbox(sandbox_id)
        _seed_inspector_running(eng, sandbox_id)
        return {"ok": True, "sandbox_id": str(sandbox_id)}

    def _prepare_image_launch(
        self,
        eng: Any,
        metadata: dict[str, Any],
        *,
        prepared_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Server-side bundle prep for remote creates (S5 full-access).

        Performs the same work as Sandbox._prepare_runc_launch() but runs
        entirely on the daemon host which has docker + ZFS + root.

        The sequence is: (1) image export, (2) build metadata with
        rootfs_copy_paths/shared_rootfs_key, (3) call runtime.prepare_launch
        which does the ZFS dataset + rootfs materialization, (4) write
        config.json AFTER the ZFS work is complete.  This ordering ensures
        config.json is never disturbed by ZFS mount operations."""
        from integrations.sandboxes.runtime import bundle as sandbox_bundle
        from integrations.sandboxes.runtime import image as sandbox_image
        from integrations.sandboxes.runtime.baseline import (
            SANDBOX_ROOTFS_PREPARATION_SCHEMA,
            add_dns_materialization,
        )

        raw_image = metadata.get("image")
        if not isinstance(raw_image, str) or not raw_image.strip():
            raise _BadRequest("runc launch requires a non-empty string 'image'")
        requested_image = raw_image.strip()
        raw_sid = metadata.get("sandbox_id")
        if raw_sid is None:
            sandbox_id = SandboxId.new()
        else:
            sandbox_id = _parse_sandbox_id(raw_sid, field="metadata.sandbox_id")
        sandbox_id_str = str(sandbox_id)

        # Resolve paths strictly as a direct child of the canonical bundle root.
        rt = eng.runtime
        bundle_root = rt._paths.bundle_root.resolve()
        bundle_dir = bundle_root / sandbox_id_str
        if bundle_dir.parent != bundle_root or bundle_dir == bundle_root:
            raise _BadRequest(
                f"sandbox bundle path escapes bundle root: {sandbox_id_str!r}"
            )
        if bundle_dir.is_symlink():
            bundle_dir.unlink()
        elif bundle_dir.is_dir():
            import shutil

            shutil.rmtree(bundle_dir, ignore_errors=True)
        elif bundle_dir.exists():
            bundle_dir.unlink()
        bundle_dir.mkdir(parents=True, exist_ok=True)
        if prepared_state is not None:
            prepared_state["bundle_path"] = bundle_dir

        # 1. Image export (creates cached rootfs tarball → directory)
        resolved_image = sandbox_image.resolve_image(
            reference=requested_image,
            cache_root=eng.image_cache_root,
            pull_policy=eng.config.image_pull_policy,
            allowed_registries=eng.config.image_allowed_registries,
            allowed_references=eng.config.image_allowed_references,
            pull_timeout_seconds=eng.config.image_pull_timeout_seconds,
            max_image_bytes=eng.config.image_max_bytes,
            min_free_bytes=eng.config.image_min_free_bytes,
            telemetry=eng.system.telemetry,
        )
        image_tag = resolved_image.normalized_reference
        image_id = resolved_image.image_id
        image_defaults = sandbox_image.inspect_image_runtime_defaults(
            tag=image_tag,
            cache_root=eng.image_cache_root,
            telemetry=eng.system.telemetry,
            image_id=image_id,
        )
        exported_rootfs = sandbox_image.export_image_rootfs(
            tag=image_tag,
            output_dir=eng.image_cache_root / image_id,
            cache_root=eng.image_cache_root,
            telemetry=eng.system.telemetry,
            image_id=image_id,
            image_size_bytes=resolved_image.size_bytes,
            max_image_bytes=eng.config.image_max_bytes,
            cache_max_bytes=eng.config.image_cache_max_bytes,
            min_free_bytes=eng.config.image_min_free_bytes,
            cache_retention_seconds=eng.config.image_cache_retention_seconds,
        )

        # 2. Resource limits
        resource_limits = None
        resources = metadata.get("resources")
        if resources and isinstance(resources, dict):
            resource_limits = sandbox_bundle.SandboxResourceLimits(
                cpus=resources.get("cpus"),
                memory_bytes=resources.get("memory_bytes"),
                pids_limit=resources.get("pids"),
            )

        # 3. Network lease (tri-state: explicit true/false, omitted=daemon
        #    auto default). An explicit/selected isolated mode is required,
        #    never silently downgraded when allocation fails.
        network_namespace_path = None
        network_raw = metadata.get("network") if "network" in metadata else None
        if network_raw is not None and not isinstance(network_raw, bool):
            raise _BadRequest("network must be true, false, or null")
        effective_network = resolve_sandbox_network_mode(
            eng.config,
            runtime_name=eng.runtime.name,
            requested=network_raw,
        )
        if effective_network:
            lease = eng.allocate_network_lease(SandboxId(sandbox_id_str))
            network_namespace_path = lease.namespace_path
            metadata["guest_ip"] = str(lease.guest_ip)
            metadata["bridge_ip"] = eng.network_bridge_ip
            metadata["network_namespace_path"] = str(lease.namespace_path)
        metadata["network_mode"] = "isolated" if effective_network else "host"
        metadata["network_requested"] = network_raw

        # 4. Build launch metadata with rootfs directives & init ignore rules
        from ..runtime.init_binary import (
            CRAB_INIT_ARGS,
            CRAB_INIT_CONTAINER_PATH,
            crab_init_binary_digest,
            crab_init_ignore_rules,
            ensure_crab_init_binary,
            sleep_infinity_ignore_rules,
        )

        init_bin = ensure_crab_init_binary()
        init_digest = crab_init_binary_digest(init_bin) if init_bin is not None else None
        if init_bin is not None and init_digest is None:
            init_bin = None
        rootfs_copy_paths = [{"source": str(exported_rootfs), "destination": "/"}]
        shared_rootfs_key = image_id[:32]
        if init_bin is not None and init_digest is not None:
            rootfs_copy_paths.append(
                {
                    "source": str(init_bin),
                    "destination": CRAB_INIT_CONTAINER_PATH,
                    "replace": True,
                }
            )
            shared_rootfs_key = f"{shared_rootfs_key}-init{init_digest}"

        init_ignore_rules = (
            crab_init_ignore_rules()
            if init_bin is not None
            else sleep_infinity_ignore_rules()
        )
        merged_ignore_rules: list[dict[str, object]] = [
            dict(rule) for rule in init_ignore_rules
        ]
        client_ignore_rules = metadata.get("host_inspector_ignore_process_rules")
        if isinstance(client_ignore_rules, list):
            for rule in client_ignore_rules:
                if isinstance(rule, dict):
                    rule_copy = dict(rule)
                    if rule_copy not in merged_ignore_rules:
                        merged_ignore_rules.append(rule_copy)

        metadata.update({
            "sandbox_id": sandbox_id_str,
            "bundle_path": str(bundle_dir),
            "work_dir_host_path": None,
            "rootfs_init_dirs": ["work", "tmp"],
            "rootfs_copy_paths": rootfs_copy_paths,
            "shared_rootfs_key": shared_rootfs_key,
            "shared_rootfs_persist": True,
            "sdk_image": requested_image,
            "image_reference": image_tag,
            "image_id": image_id,
            "image_digest": resolved_image.digest,
            "sdk_process_cwd": "/work",
            "rootfs_preparation_schema": SANDBOX_ROOTFS_PREPARATION_SCHEMA,
            "host_inspector_ignore_process_rules": merged_ignore_rules,
            "_daemon_init_ignore_process_rules": [
                dict(rule) for rule in init_ignore_rules
            ],
        })
        add_dns_materialization(
            metadata,
            bundle_dir=bundle_dir,
            isolated=effective_network,
        )

        # 5. Let the runtime handle ZFS dataset creation + rootfs
        #    materialization (shared-clone or fresh copy).  This runs
        #    prepare_launch which may mount a ZFS dataset at bundle/rootfs.
        try:
            rt.prepare_launch(rt.name, metadata)
        except ValueError as exc:
            raise ImageCompatibilityError(
                requested_image,
                f"image {requested_image!r} failed rootfs preparation: {exc}",
            ) from exc
        if prepared_state is not None and metadata.get("zfs_dataset") is not None:
            prepared_state["dataset"] = str(metadata["zfs_dataset"])

        # 6. Write config.json AFTER ZFS work is done (prepare_launch marks
        #    _crab_runtime_prepared=True, so the second call inside
        #    runtime.launch() will be a no-op).
        rt.write_bundle_spec(bundle_dir)
        try:
            sandbox_bundle.write_bundle_config(
                bundle_dir=bundle_dir,
                llm_base_url="",
                provider="openai",
                sandbox_name=sandbox_id_str,
                status_port=0,
                cgroup_path=f"crab-sdk/{sandbox_id_str}",
                work_dir_host_path=None,
                network_namespace_path=network_namespace_path,
                image_defaults=image_defaults,
                image_rootfs_dir=exported_rootfs,
                resource_limits=resource_limits,
            )
        except ValueError as exc:
            raise ImageCompatibilityError(
                requested_image,
                f"image {requested_image!r} has unsupported runtime metadata: {exc}",
            ) from exc

        # 7. Write process section (static crab-init subreaper or sleep infinity fallback)
        self._write_daemon_bundle_process(
            bundle_dir,
            image_defaults,
            sandbox_id_str,
            metadata.get("env"),
            init_args=list(CRAB_INIT_ARGS) if init_bin is not None else None,
        )
        return metadata

    @staticmethod
    def _write_daemon_bundle_process(
        bundle_dir: "Path",
        image_defaults: Any,
        sandbox_id_str: str,
        user_env: dict[str, str] | None,
        *,
        init_args: list[str] | None = None,
    ) -> None:
        """Write process section into config.json for daemon-side creates."""
        import json as _json
        config_path = bundle_dir / "config.json"
        cfg = _json.loads(config_path.read_text(encoding="utf-8"))
        process = dict(cfg.get("process") or {})
        process["terminal"] = False
        process["cwd"] = "/work"
        process["args"] = (
            list(init_args)
            if init_args
            else ["/bin/sh", "-lc", "exec sleep infinity"]
        )
        # Merge environment: image defaults + SDK basics + user env
        defaults_env = (
            getattr(image_defaults, "environment", ()) if image_defaults else ()
        )
        env_map: dict[str, str] = {}
        for item in defaults_env:
            key, sep, value = str(item).partition("=")
            if sep:
                env_map[key] = value
        base_env = {
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "HOME": "/root",
            "PYTHONUNBUFFERED": "1",
            "CRAB_SANDBOX_ID": sandbox_id_str,
        }
        env_map.update(base_env)
        if user_env:
            env_map.update(user_env)
        process["env"] = [f"{k}={v}" for k, v in env_map.items()]
        cfg["process"] = process
        cfg["root"] = {"path": "rootfs", "readonly": False}
        config_path.write_text(_json.dumps(cfg, indent=2), encoding="utf-8")

    def exec_sandbox(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        argv = list(body.get("argv") or [])
        if not argv:
            raise _BadRequest("exec requires non-empty argv")
        env_raw = body.get("env")
        env = {str(k): str(v) for k, v in env_raw.items()} if isinstance(env_raw, dict) else None
        cwd = body.get("cwd")
        user = body.get("user")
        timeout_s = body.get("timeout_s")
        capture_output = bool(body.get("capture_output", True))
        track_write_keys = bool(body.get("track_write_keys", False))
        track_rw_sets = bool(body.get("track_rw_sets", False))
        verify_writes_with_zfs = bool(body.get("verify_writes_with_zfs", False))
        include_tmp_writes = bool(body.get("include_tmp_writes", False))
        force_rw_backend = str(body.get("force_rw_backend") or "auto").strip().lower()
        if force_rw_backend not in {"auto", "btf_vfs", "tracepoint_fallback"}:
            raise _BadRequest(
                "force_rw_backend must be 'auto', 'btf_vfs', or 'tracepoint_fallback'"
            )
        from ..runtime.rw_sets import normalize_workspace_root, parse_max_rw_keys

        workspace_dir = normalize_workspace_root(body.get("workspace_dir") or cwd or "/work")

        try:
            max_write_keys = parse_max_rw_keys(body.get("max_write_keys", 1024))
        except ValueError as exc:
            raise _BadRequest(str(exc).replace("max_rw_keys", "max_write_keys")) from exc
        if "max_rw_keys" in body:
            try:
                max_rw_keys = parse_max_rw_keys(body.get("max_rw_keys"))
            except ValueError as exc:
                raise _BadRequest(str(exc)) from exc
        else:
            max_rw_keys = max_write_keys
        self._begin_command(sandbox_id)
        snap_id = None
        write_keys: list[str] = []
        write_keys_truncated = False
        try:
            if track_rw_sets:
                result = eng.runtime.exec(
                    sid,
                    list(argv),
                    cwd=cwd,
                    env=env,
                    user=user,
                    timeout_s=timeout_s,
                    capture_output=capture_output,
                    track_rw_sets=True,
                    track_write_keys=track_write_keys,
                    workspace_dir=workspace_dir,
                    max_rw_keys=max_rw_keys,
                    verify_writes_with_zfs=verify_writes_with_zfs,
                    force_rw_backend=force_rw_backend,
                    include_tmp_writes=include_tmp_writes,
                )
            else:
                if track_write_keys and hasattr(eng.runtime, "begin_exec_write_tracking"):
                    snap_id = eng.runtime.begin_exec_write_tracking(sid)
                try:
                    result = eng.runtime.exec(
                        sid,
                        list(argv),
                        cwd=cwd,
                        env=env,
                        user=user,
                        timeout_s=timeout_s,
                        capture_output=capture_output,
                    )
                except BaseException:
                    if snap_id is not None and hasattr(eng.runtime, "finish_exec_write_tracking"):
                        eng.runtime.finish_exec_write_tracking(
                            sid, snap_id, workspace_dir=workspace_dir, max_keys=max_write_keys, collect_diff=False
                        )
                        snap_id = None
                    raise
                if track_write_keys:
                    if hasattr(eng.runtime, "finish_exec_write_tracking"):
                        finish_kwargs: dict[str, Any] = {
                            "workspace_dir": workspace_dir,
                            "max_keys": max_write_keys,
                            "collect_diff": True,
                        }
                        if include_tmp_writes:
                            finish_kwargs["include_tmp_writes"] = True
                        write_keys, write_keys_truncated = eng.runtime.finish_exec_write_tracking(
                            sid,
                            snap_id,
                            **finish_kwargs,
                        )
                        snap_id = None
                    else:
                        write_keys_truncated = True
        finally:
            if snap_id is not None and hasattr(eng.runtime, "finish_exec_write_tracking"):
                eng.runtime.finish_exec_write_tracking(
                    sid, snap_id, workspace_dir=workspace_dir, max_keys=max_write_keys, collect_diff=False
                )
            _sandbox_activity.end_command(sandbox_id)
        payload: dict[str, Any] = {
            "args": list(result.args),
            "returncode": int(result.returncode),
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
        if track_rw_sets:
            payload["net_read_keys"] = list(result.net_read_keys or ())
            payload["net_write_keys"] = list(result.net_write_keys or ())
            payload["dir_scan_keys"] = list(result.dir_scan_keys or ())
            payload["neg_read_keys"] = list(result.neg_read_keys or ())
            payload["rw_sets_truncated"] = bool(result.rw_sets_truncated)
            payload["rw_sets_backend"] = result.rw_sets_backend or "unavailable"
            payload["rw_sets_exact"] = bool(result.rw_sets_exact)
            payload["ringbuf_drops"] = int(result.ringbuf_drops)
            if result.rw_sets_metrics is not None:
                payload["rw_sets_metrics"] = dict(result.rw_sets_metrics)
            if verify_writes_with_zfs:
                payload["zfs_verified_write_keys"] = list(result.zfs_verified_write_keys or ())
                payload["zfs_write_keys_match"] = result.zfs_write_keys_match
            if track_write_keys:
                wk = (
                    list(result.write_keys)
                    if result.write_keys is not None
                    else list(result.net_write_keys or ())
                )
                payload["write_keys"] = wk
                payload["write_keys_truncated"] = bool(
                    result.write_keys_truncated or result.rw_sets_truncated
                )
        elif track_write_keys:
            payload["write_keys"] = write_keys
            payload["write_keys_truncated"] = write_keys_truncated
        return {
            "ok": True,
            "result": payload,
        }

    def guest_op_sandbox(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        """Run one structured guest operation over the sandbox's persistent ``guest-serve`` worker."""
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        request = body.get("request")
        if not isinstance(request, dict):
            raise _BadRequest("guest-op requires a JSON object 'request'")
        try:
            json.dumps(request, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise _BadRequest(f"guest-op 'request' contains invalid JSON values: {exc}") from None
        raw_agent = body.get("agent")
        if raw_agent is None:
            agent = DEFAULT_GUEST_AGENT_BIN
        else:
            try:
                agent = validate_guest_agent_bin(raw_agent)
            except ValueError as exc:
                raise _BadRequest(str(exc)) from None
        raw_timeout = body.get("timeout_s")
        timeout_s: float | None = None
        if raw_timeout is not None:
            if isinstance(raw_timeout, bool):
                raise _BadRequest("guest-op 'timeout_s' must be a finite positive number")
            try:
                timeout_s = float(raw_timeout)
            except (TypeError, ValueError):
                raise _BadRequest("guest-op 'timeout_s' must be a finite positive number") from None
            if not math.isfinite(timeout_s) or timeout_s <= 0:
                raise _BadRequest("guest-op 'timeout_s' must be a finite positive number")
        guest_op_fn = getattr(eng.runtime, "guest_op", None)
        if not callable(guest_op_fn):
            raise _NotImplemented(
                "guest_serve_unsupported",
                "runtime does not support persistent guest-op",
            )
        self._begin_command(sandbox_id)
        try:
            reply = guest_op_fn(sid, request, agent=agent, timeout_s=timeout_s)
        except GuestAgentUnsupportedError as exc:
            if exc.cacheable or exc.disabled:
                raise _NotImplemented("guest_serve_unsupported", str(exc)) from exc
            raise _ServiceUnavailable("sandbox_unavailable", str(exc)) from exc
        except GuestAgentRejectedError as exc:
            if exc.error_code == "concurrency_limit_exceeded":
                raise _ServiceUnavailable("concurrency_limit_exceeded", str(exc)) from exc
            raise _BadRequest(str(exc)) from exc
        except KeyError as exc:
            raise _NotFound(f"unknown sandbox: {sandbox_id}") from exc
        finally:
            _sandbox_activity.end_command(sandbox_id)
        return {
            "ok": True,
            "result": {
                "returncode": 0,
                "reply": reply,
            },
        }

    def exec_sandbox_stream(self, body: dict[str, Any], *, sandbox_id: str, wfile: Any) -> None:
        """Streaming exec: writes chunked NDJSON to wfile."""
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        argv = list(body.get("argv") or [])
        if not argv:
            raise _BadRequest("exec requires non-empty argv")
        env_raw = body.get("env")
        env = {str(k): str(v) for k, v in env_raw.items()} if isinstance(env_raw, dict) else None
        cwd = body.get("cwd")
        user = body.get("user")
        timeout_s = body.get("timeout_s")
        capture_output = bool(body.get("capture_output", True))
        rc = -1
        self._begin_command(sandbox_id)
        stream = None
        try:
            stream = eng.runtime.stream_exec(
                sid, list(argv), cwd=cwd, env=env, user=user, timeout_s=timeout_s,
                capture_output=capture_output,
            )
            for channel, text in stream:
                if channel == "exit":
                    rc = int(text)
                else:
                    line = json.dumps({"ch": channel, "t": text}) + "\n"
                    _write_chunk(wfile, line.encode("utf-8"))
            done_line = json.dumps({"done": True, "rc": rc}) + "\n"
            _write_chunk(wfile, done_line.encode("utf-8"))
        except BrokenPipeError:
            return
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()
            _sandbox_activity.end_command(sandbox_id)

    def kill_sandbox(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        _parse_sandbox_id(sandbox_id)
        self._begin_lifecycle(sandbox_id, "kill")
        try:
            return self._kill_sandbox_unlocked(body, sandbox_id=sandbox_id)
        finally:
            _sandbox_activity.end_lifecycle(sandbox_id)

    def _kill_sandbox_unlocked(
        self, body: dict[str, Any], *, sandbox_id: str
    ) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        # Fork/txn bookkeeping mirrors Sandbox.kill(): release an open txn
        # (discard staged observations, no restore), materialize chain-shared
        # bytes for live forks of this sandbox, and release its own chain
        # pin if it is a fork. In daemon mode the SDK's kill path runs
        # against the _SystemShim (no-op hooks), so the daemon must do it.
        # Each step is independently best-effort: a failure in one must
        # not skip the others.
        try:
            eng.system.release_txn(sid)
        except Exception:
            logger.exception("txn bookkeeping failed for %s during kill", sid)
        try:
            eng.system.prepare_source_destroy(sid)
        except Exception:
            logger.exception("fork source bookkeeping failed for %s during kill", sid)
        try:
            eng.system.release_fork(sid)
        except Exception:
            logger.exception("fork release bookkeeping failed for %s during kill", sid)
        # Skip graceful runtime.stop() (2s SIGTERM poll) on destructive kill:
        # runtime.delete() unconditionally executes `runc delete --force`,
        # matching Sandbox.kill() and Engine._destroy_txn_fork().
        try:
            eng.runtime.delete(sid)
        except Exception:
            logger.exception("runtime.delete failed for %s during kill", sid)
            raise
        self._daemon.unregister_sandbox(sid)
        eng.unregister_upstream(sid)
        try:
            eng.release_network_lease(sid)
        except Exception:
            logger.debug("release_network_lease failed for %s", sid, exc_info=True)
        return {"ok": True, "sandbox_id": str(sid)}

    def write_bundle_spec(self, body: dict[str, Any], **_: str) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        bundle_dir = body.get("bundle_dir")
        if (
            not isinstance(bundle_dir, str)
            or not bundle_dir.strip()
            or "\x00" in bundle_dir
        ):
            raise _BadRequest("write_bundle_spec requires a valid bundle_dir string")

        raw_bundle_root: str | os.PathLike[str] | None = None
        for attr in ("paths", "_paths"):
            candidate_paths = getattr(eng.runtime, attr, None)
            candidate_root = getattr(candidate_paths, "bundle_root", None)
            if isinstance(candidate_root, (str, os.PathLike)) and str(candidate_root).strip():
                raw_bundle_root = candidate_root
                break
        if raw_bundle_root is None:
            raise _BadRequest("runtime does not support host bundle spec generation")

        raw_path = Path(bundle_dir)
        if not raw_path.is_absolute() or ".." in raw_path.parts:
            raise _BadRequest("bundle_dir must be a canonical path under bundle_root")

        canonical_root = Path(raw_bundle_root).resolve()
        sid = _parse_sandbox_id(raw_path.name, field="bundle_dir")
        expected = canonical_root / str(sid)
        try:
            if raw_path.is_symlink() or expected.is_symlink():
                raise _BadRequest(
                    "bundle_dir must be a non-symlink direct child under bundle_root"
                )
            resolved_raw = raw_path.resolve()
        except (OSError, RuntimeError) as exc:
            raise _BadRequest(f"invalid bundle_dir: {exc}") from exc

        if resolved_raw != expected or expected.parent != canonical_root:
            raise _BadRequest(
                "bundle_dir must be a non-symlink direct child under bundle_root"
            )
        if not expected.is_dir():
            raise _BadRequest("bundle_dir must be an existing directory under bundle_root")

        config_path = expected / "config.json"
        if (
            self._daemon.has_sandbox(sid)
            or config_path.exists()
            or config_path.is_symlink()
        ):
            raise _BadRequest(
                f"refusing to overwrite bundle spec for active or already-initialized bundle: {sid}"
            )

        try:
            eng.runtime.write_bundle_spec(expected)
        except (ValueError, NotImplementedError) as exc:
            raise _BadRequest(str(exc)) from exc
        return {"ok": True}

    def register_upstream(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        url = body.get("url")
        if not isinstance(url, str) or not url:
            raise _BadRequest("register_upstream requires url")
        eng.register_upstream(sid, url)
        return {"ok": True}

    def unregister_upstream(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        eng.unregister_upstream(_parse_sandbox_id(sandbox_id))
        return {"ok": True}

    def allocate_network_lease(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        lease = eng.allocate_network_lease(sid)
        update_metadata = getattr(eng.runtime, "update_network_metadata", None)
        if callable(update_metadata):
            try:
                update_metadata(
                    sid,
                    guest_ip=str(lease.guest_ip),
                    network_namespace_path=str(lease.namespace_path),
                )
            except Exception:
                logger.debug(
                    "update_network_metadata failed after allocate_network_lease for %s",
                    sandbox_id,
                    exc_info=True,
                )
        return {
            "ok": True,
            "lease": {
                "namespace_path": str(lease.namespace_path),
                "guest_ip": str(lease.guest_ip),
                "bridge_ip": eng.network_bridge_ip,
            },
        }

    def release_network_lease(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        state = None
        inspect_runtime = getattr(eng.runtime, "inspect_runtime", None)
        if callable(inspect_runtime):
            try:
                state = inspect_runtime(sid)
            except Exception:
                state = None
        if state is not None:
            status = str(getattr(state, "status", "") or "").strip().lower()
            if status in {"running", "paused", "created"}:
                raise _TxnConflict(
                    "lease_in_use",
                    f"cannot release network lease for active sandbox {sandbox_id} (status={status}); "
                    "stop or delete the sandbox first",
                )
        eng.release_network_lease(sid)
        clear_metadata = getattr(eng.runtime, "clear_network_metadata", None)
        if callable(clear_metadata):
            try:
                clear_metadata(sid)
            except Exception:
                logger.debug(
                    "clear_network_metadata failed after release_network_lease for %s",
                    sandbox_id,
                    exc_info=True,
                )
        return {"ok": True}

    # ----- sandbox lifecycle (stop/pause/resume) --------------------------

    def stop_sandbox(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        """Graceful stop: signal the runc container to terminate but leave
        bundle/ZFS state in place so the sandbox can be restarted via
        restore or destroyed later with DELETE /sandboxes/{id}."""
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        self._begin_lifecycle(sandbox_id, "stop")
        try:
            eng.runtime.stop(sid)
            return {"ok": True, "sandbox_id": sandbox_id}
        finally:
            _sandbox_activity.end_lifecycle(sandbox_id)

    def pause_sandbox(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        self._begin_lifecycle(sandbox_id, "pause")
        try:
            eng.runtime.pause(sid)
            return {"ok": True, "sandbox_id": sandbox_id}
        finally:
            _sandbox_activity.end_lifecycle(sandbox_id)

    def resume_sandbox(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        eng.runtime.resume(_parse_sandbox_id(sandbox_id))
        return {"ok": True, "sandbox_id": sandbox_id}

    def start_sandbox(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        """Re-launch a stopped sandbox from its existing bundle/filesystem
        (fresh process tree, same rootfs)."""
        eng = self._daemon.require_engine()
        eng.runtime.start(_parse_sandbox_id(sandbox_id))
        return {"ok": True, "sandbox_id": sandbox_id}

    def restart_sandbox(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        eng.runtime.restart(_parse_sandbox_id(sandbox_id))
        return {"ok": True, "sandbox_id": sandbox_id}

    # ----- checkpoints ----------------------------------------------------

    def list_checkpoints(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        try:
            checkpoint_ids = eng.system.storage.list_checkpoints(sid)
        except Exception as exc:
            raise _BadRequest(str(exc)) from exc
        out: list[dict[str, Any]] = []
        for ckpt_id in checkpoint_ids:
            entry: dict[str, Any] = {"checkpoint_id": str(ckpt_id)}
            try:
                manifest = eng.system.storage.get_manifest(sid, ckpt_id)
            except Exception:
                manifest = None
            if manifest is not None:
                metadata = dict(manifest.metadata or {})
                try:
                    resolved_manifest = eng.system._resolve_restore_manifest(
                        sid, ckpt_id
                    )
                except Exception:
                    resolved_manifest = manifest
                entry["created_at"] = (
                    manifest.created_at.isoformat() if manifest.created_at else None
                )
                entry["label"] = metadata.get("label")
                entry["has_process"] = bool(
                    getattr(resolved_manifest, "process_artifacts", None)
                )
                entry["has_filesystem"] = bool(
                    getattr(resolved_manifest, "filesystem_artifacts", None)
                )
                entry["materialized_process"] = bool(manifest.process_artifacts)
                entry["materialized_filesystem"] = bool(
                    manifest.filesystem_artifacts
                )
                entry["logical"] = bool(metadata.get("logical_checkpoint", False))
                entry["materialization"] = metadata.get(
                    "checkpoint_materialization"
                )
                entry["process_checkpoint_id"] = metadata.get(
                    "process_restore_checkpoint_id"
                )
                entry["filesystem_checkpoint_id"] = metadata.get(
                    "filesystem_restore_checkpoint_id"
                )
                raw_mode = metadata.get("mode")
                if isinstance(raw_mode, str) and raw_mode:
                    entry["mode"] = raw_mode
                else:
                    entry["mode"] = "full" if entry["has_process"] else "filesystem"
                user_meta = metadata.get("user_metadata")
                if isinstance(user_meta, dict):
                    entry["metadata"] = dict(user_meta)
            out.append(entry)
        return {"ok": True, "checkpoints": out}

    def _create_checkpoint_unlocked(
        self, body: dict[str, Any], *, sandbox_id: str
    ) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        leave_running = bool(body.get("leave_running", True))
        client_checkpoint_id_raw = body.get("checkpoint_id")  # client pre-allocated id
        client_checkpoint_id = (
            None
            if client_checkpoint_id_raw is None
            else str(_parse_checkpoint_id(client_checkpoint_id_raw))
        )
        mode_raw = body.get("mode")
        if mode_raw is not None and not isinstance(mode_raw, str):
            raise _BadRequest("checkpoint mode must be a string")
        label_raw = body.get("label")
        if label_raw is not None and not isinstance(label_raw, str):
            raise _BadRequest("checkpoint label must be a string")
        metadata_raw = body.get("metadata")
        if metadata_raw is not None and not isinstance(metadata_raw, dict):
            raise _BadRequest("checkpoint metadata must be an object")
        ckpt_kwargs: dict[str, Any] = {
            "leave_running": leave_running,
            "checkpoint_id": client_checkpoint_id,
        }
        if mode_raw is not None:
            ckpt_kwargs["mode"] = mode_raw
        if label_raw is not None:
            ckpt_kwargs["label"] = label_raw
        if metadata_raw is not None:
            ckpt_kwargs["user_metadata"] = metadata_raw
        try:
            result = eng.system.checkpoint_once(sid, **ckpt_kwargs)
        except Exception as exc:
            raise _BadRequest(f"checkpoint failed: {exc}") from exc
        status = getattr(result.status, "value", str(result.status))
        failure_code_raw = getattr(result, "failure_code", None)
        failure_code = getattr(failure_code_raw, "value", failure_code_raw)
        manifest_meta = dict(getattr(getattr(result, "manifest", None), "metadata", None) or {})
        return {
            "ok": status == "succeeded",
            "sandbox_id": sandbox_id,
            "checkpoint_id": str(result.checkpoint_id) if result.checkpoint_id else None,
            "status": status,
            "failure_code": failure_code,
            "message": getattr(result, "message", None) or "",
            "metadata": manifest_meta,
        }

    def create_checkpoint(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        _parse_sandbox_id(sandbox_id)
        if body.get("checkpoint_id") is not None:
            _parse_checkpoint_id(body.get("checkpoint_id"))
        mode_raw = body.get("mode")
        if mode_raw is not None and not isinstance(mode_raw, str):
            raise _BadRequest("checkpoint mode must be a string")
        label_raw = body.get("label")
        if label_raw is not None and not isinstance(label_raw, str):
            raise _BadRequest("checkpoint label must be a string")
        metadata_raw = body.get("metadata")
        if metadata_raw is not None and not isinstance(metadata_raw, dict):
            raise _BadRequest("checkpoint metadata must be an object")
        self._begin_lifecycle(sandbox_id, "checkpoint")
        try:
            return self._create_checkpoint_unlocked(body, sandbox_id=sandbox_id)
        finally:
            _sandbox_activity.end_lifecycle(sandbox_id)

    def checkpoint_stop_sandbox(
        self, body: dict[str, Any], *, sandbox_id: str
    ) -> dict[str, Any]:
        """Atomically checkpoint a quiescent sandbox and stop it.

        The lifecycle claim blocks new commands across both operations. A
        failed checkpoint is returned to the caller, including its allocated
        id, but the runtime is left running.
        """
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        requested_id_raw = body.get("checkpoint_id")
        requested_id = (
            None
            if requested_id_raw is None
            else _parse_checkpoint_id(requested_id_raw)
        )
        self._begin_lifecycle(sandbox_id, "checkpoint_stop")
        try:
            checkpoint_body = dict(body)
            checkpoint_body["leave_running"] = True
            result = None
            storage = getattr(eng.system, "storage", None)
            if requested_id is not None and storage is not None:
                try:
                    storage.get_manifest(sid, requested_id)
                except (FileNotFoundError, KeyError):
                    pass
                else:
                    # Idempotent retry after an uncertain gateway response:
                    # the durable checkpoint already succeeded, so do not
                    # create a second dump. Retry only the stop half.
                    result = {
                        "ok": True,
                        "sandbox_id": sandbox_id,
                        "checkpoint_id": str(requested_id),
                        "status": "succeeded",
                        "failure_code": None,
                        "message": "",
                    }
            if result is None:
                result = self._create_checkpoint_unlocked(
                    checkpoint_body, sandbox_id=sandbox_id
                )
            if (
                not result.get("ok")
                or result.get("status") != "succeeded"
                or not result.get("checkpoint_id")
            ):
                return {**result, "stopped": False}
            eng.runtime.stop(sid)
            return {**result, "ok": True, "stopped": True}
        finally:
            _sandbox_activity.end_lifecycle(sandbox_id)

    def delete_checkpoint(
        self, body: dict[str, Any], *, sandbox_id: str, checkpoint_id: str
    ) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        cid = _parse_checkpoint_id(checkpoint_id)
        cascade = bool(body.get("cascade", False))
        try:
            eng.system.storage.delete_checkpoint(
                sid, cid, cascade=cascade
            )
        except KeyError as exc:
            raise _NotFound(f"checkpoint not found: {checkpoint_id}") from exc
        return {"ok": True, "sandbox_id": sandbox_id, "checkpoint_id": checkpoint_id}

    def restore_checkpoint(
        self, body: dict[str, Any], *, sandbox_id: str, checkpoint_id: str
    ) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        cid = _parse_checkpoint_id(checkpoint_id)

        mode_raw = body.get("mode")
        if mode_raw is not None and not isinstance(mode_raw, str):
            raise _BadRequest("restore mode must be a string")
        restore_kwargs: dict[str, Any] = {}
        if mode_raw is not None:
            restore_kwargs["mode"] = mode_raw
        try:
            result = eng.system.restore_once(
                sid, cid, **restore_kwargs
            )
        except Exception as exc:
            raise _BadRequest(f"restore failed: {exc}") from exc
        status_str = getattr(getattr(result, "status", None), "value", getattr(result, "status", "succeeded"))
        if status_str == "failed":
            raise _BadRequest(f"restore failed: {getattr(result, 'message', None) or status_str}")
        try:
            eng.repair_network_lease(sid)
        except Exception:
            logger.debug("repair_network_lease failed after restore", exc_info=True)
        _seed_inspector_running(eng, sid)
        return {
            "ok": True,
            "sandbox_id": sandbox_id,
            "checkpoint_id": checkpoint_id,
            "status": getattr(result, "status", "succeeded"),
            "message": getattr(result, "message", None) or "",
        }

    def fork_sandbox(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        _parse_sandbox_id(sandbox_id)
        try:
            count = int(body.get("count", 1))
        except (TypeError, ValueError):
            raise _BadRequest("fork count must be an integer") from None
        if count < 1:
            raise _BadRequest("fork count must be >= 1")
        effects = body.get("effects")
        if effects is not None and not isinstance(effects, str):
            raise _BadRequest("fork effects must be a string")
        checkpoint_raw = body.get("checkpoint_id")
        if checkpoint_raw is not None:
            _parse_checkpoint_id(checkpoint_raw)
        mode_raw = body.get("mode")
        if mode_raw is not None and not isinstance(mode_raw, str):
            raise _BadRequest("fork mode must be a string")
        self._begin_lifecycle(sandbox_id, "fork")
        try:
            return self._fork_sandbox_unlocked(body, sandbox_id=sandbox_id)
        finally:
            _sandbox_activity.end_lifecycle(sandbox_id)

    def _fork_sandbox_unlocked(
        self, body: dict[str, Any], *, sandbox_id: str
    ) -> dict[str, Any]:
        """Fork a running sandbox N times (checkpoint + per-fork restore).

        Runs the same local path the in-process Engine exposes; forks are
        registered in the daemon registry so /sandboxes lists them and
        shutdown tears them down."""
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        try:
            count = int(body.get("count", 1))
        except (TypeError, ValueError):
            raise _BadRequest("fork count must be an integer") from None
        if count < 1:
            raise _BadRequest("fork count must be >= 1")
        lazy = bool(body.get("lazy", False))
        effects = body.get("effects")
        if effects is not None and not isinstance(effects, str):
            raise _BadRequest("fork effects must be a string")
        checkpoint_raw = body.get("checkpoint_id")
        if checkpoint_raw is not None and not isinstance(checkpoint_raw, str):
            raise _BadRequest("fork checkpoint_id must be a string")
        checkpoint_id = (
            None
            if checkpoint_raw is None
            else _parse_checkpoint_id(checkpoint_raw)
        )
        mode_raw = body.get("mode")
        if mode_raw is not None and not isinstance(mode_raw, str):
            raise _BadRequest("fork mode must be a string")
        fork_kwargs: dict[str, Any] = {
            "count": count,
            "lazy": lazy,
            "effects": effects,
            "checkpoint_id": checkpoint_id,
        }
        if mode_raw is not None:
            fork_kwargs["mode"] = mode_raw
        try:
            fork_ids = eng.fork_sandbox(sid, **fork_kwargs)
        except SandboxCreateCleanupError:
            raise
        except (ValueError, RuntimeError) as exc:
            raise _BadRequest(f"fork failed: {exc}") from exc
        forks: list[dict[str, Any]] = []
        for fork_id in fork_ids:
            self._daemon.register_sandbox(fork_id)
            _seed_inspector_running(eng, fork_id)
            forks.append({"sandbox_id": str(fork_id)})
        return {"ok": True, "sandbox_id": sandbox_id, "forks": forks}

    # ----- transactions ----------------------------------------------

    def begin_txn(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        label_raw = body.get("label")
        label = None if label_raw is None else str(label_raw)
        isolation = str(body.get("isolation") or "snapshot")
        try:
            begin_kwargs: dict[str, Any] = {"label": label, "isolation": isolation}
            if body.get("effects") is not None:
                begin_kwargs["effects"] = str(body["effects"])
            description = eng.system.begin_txn(sid, **begin_kwargs)
        except TxnActiveError as exc:
            raise _TxnConflict("txn_active", str(exc)) from exc
        except (TxnError, ValueError) as exc:
            raise _BadRequest(f"txn begin failed: {exc}") from exc
        return {"ok": True, "txn": _serialize_txn(description)}

    def commit_txn(
        self, body: dict[str, Any], *, sandbox_id: str, txn_id: str
    ) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        force = bool(body.get("force", False))
        commit_kwargs: dict[str, Any] = {"force": force}
        observations_raw = body.get("observations")
        if observations_raw is not None:
            commit_kwargs["observations"] = str(observations_raw)
        try:
            result = eng.system.commit_txn(sid, txn_id, **commit_kwargs)
        except TxnMismatchError as exc:
            raise _TxnConflict("txn_mismatch", str(exc)) from exc
        except TxnCommitConflict as exc:
            raise _TxnConflict("txn_commit_conflict", str(exc)) from exc
        except TxnError as exc:
            raise _BadRequest(f"txn commit failed: {exc}") from exc
        return {
            "ok": True,
            "result": {
                "txn_id": result.txn_id,
                "released_observations": result.released_observations,
                "base_dropped": result.base_dropped,
                "promoted_checkpoint_id": result.promoted_checkpoint_id,
                "observations_consolidated": result.observations_consolidated,
                # Deferred-write flush outcome (D3); absent on pre-D3 results.
                "effects": (
                    None
                    if getattr(result, "effects", None) is None
                    else result.effects.to_json()
                ),
            },
        }

    def abort_txn(
        self, body: dict[str, Any], *, sandbox_id: str, txn_id: str
    ) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        try:
            abort_kwargs: dict[str, Any] = {}
            if body.get("force"):
                abort_kwargs["force"] = True
            result = eng.system.abort_txn(sid, txn_id, **abort_kwargs)
        except TxnNotAbortable as exc:
            # `seal` traded abortability for letting the write out.
            raise _TxnConflict("txn_not_abortable", str(exc)) from exc
        except TxnMismatchError as exc:
            raise _TxnConflict("txn_mismatch", str(exc)) from exc
        except TxnAbortError as exc:
            # Restore failed; the txn stays open and abort is retryable.
            raise _TxnConflict("txn_abort_failed", str(exc)) from exc
        except TxnError as exc:
            raise _BadRequest(f"txn abort failed: {exc}") from exc
        return {
            "ok": True,
            "result": {
                "txn_id": result.txn_id,
                "discarded_observations": result.discarded_observations,
                "restored_checkpoint_id": result.restored_checkpoint_id,
                # Mutating egress the abort could not undo (D1); omitting it
                # would make remote aborts silently report zero.
                "mutating_egress": getattr(result, "mutating_egress", 0),
                # Deferred writes this abort discarded (D3).
                "deferred_dropped": getattr(result, "deferred_dropped", 0),
            },
        }

    def current_txn(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        description = eng.system.current_txn(_parse_sandbox_id(sandbox_id))
        return {
            "ok": True,
            "txn": None if description is None else _serialize_txn(description),
        }

    # ----- filesystem merge / changesets (C2) -------------------------

    def merge_sandbox(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        """Three-way merge a fork's filesystem changes back into its
        source. Refusals/failures surface as 409 with error_type
        ``merge_error`` and the serialized report when one exists, so
        the SDK shim can rehydrate an identical ``MergeError``."""
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        fork_raw = body.get("fork_sandbox_id")
        if not fork_raw:
            raise _BadRequest("merge requires fork_sandbox_id")
        fork_sid = _parse_sandbox_id(fork_raw, field="fork_sandbox_id")
        kwargs: dict[str, Any] = {"policy": str(body.get("policy") or "fail_fast")}
        observations_raw = body.get("observations")
        if observations_raw is not None:
            kwargs["observations"] = str(observations_raw)
        prefixes_raw = body.get("ignore_prefixes")
        if prefixes_raw is not None:
            if not isinstance(prefixes_raw, list) or not all(
                isinstance(prefix, str) for prefix in prefixes_raw
            ):
                raise _BadRequest("ignore_prefixes must be a list of strings")
            kwargs["ignore_prefixes"] = tuple(prefixes_raw)
        try:
            report = eng.system.merge_from_fork(sid, fork_sid, **kwargs)
        except MergeError as exc:
            raise _MergeConflict(
                str(exc),
                report=None if exc.report is None else exc.report.to_json(),
            ) from exc
        except ValueError as exc:
            raise _BadRequest(f"merge failed: {exc}") from exc
        return {"ok": True, "report": report.to_json()}

    def changeset_sandbox(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        """Changed rootfs paths relative to a base checkpoint; without
        ``since`` the sandbox's fork point is resolved (C1 semantics).
        ``force=true`` skips the inspector gate optimization."""
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)

        since_raw = body.get("since")
        since_id = (
            None
            if since_raw is None
            else _parse_checkpoint_id(since_raw, field="since")
        )
        force = bool(body.get("force", False))
        try:
            if since_id is not None:
                result = eng.system.changeset_since(
                    sid,
                    since_id,
                    use_inspector_gate=not force,
                )
            else:
                result = eng.system.fork_changeset(sid, force=force)
        except (FileNotFoundError, ValueError) as exc:
            raise _BadRequest(f"changeset failed: {exc}") from exc
        return {"ok": True, "changeset": result.to_json()}

    def consolidate_observations_sandbox(
        self, body: dict[str, Any], *, sandbox_id: str
    ) -> dict[str, Any]:
        """Adopt a fork's journal history into this sandbox's journal
        (C3). Summarizer hooks never cross the RPC boundary."""
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        fork_raw = body.get("fork_sandbox_id")
        if not fork_raw:
            raise _BadRequest("consolidate requires fork_sandbox_id")
        fork_sid = _parse_sandbox_id(fork_raw, field="fork_sandbox_id")
        policy = str(body.get("policy") or "append")
        try:
            report = eng.system.consolidate_observations(
                sid,
                fork_sid,
                policy=policy,
                reason=str(body.get("reason") or "manual"),
            )
        except (ValueError, RuntimeError) as exc:
            raise _BadRequest(f"consolidate failed: {exc}") from exc
        return {"ok": True, "report": report.to_json()}

    def sandbox_actions(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        """Read the sandbox's action journal (exec/lifecycle/observation
        records). env values ride verbatim — same trust domain as the
        daemon socket."""
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        journal = getattr(eng.system, "journal", None)
        if journal is None:
            raise _BadRequest("action journal is not enabled on this daemon")
        kind_raw = body.get("kind")
        since_raw = body.get("since_seq")
        records = journal.entries(
            sid,
            kind=None if not kind_raw else str(kind_raw),
            since_seq=None if since_raw is None else int(since_raw),
        )
        limit_raw = body.get("limit")
        if limit_raw is not None and int(limit_raw) >= 0:
            records = records[-int(limit_raw):]
        return {"ok": True, "records": [record.to_json() for record in records]}

    def sandbox_egress(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        """Effect ledger view (D1): recorded egress flows, optionally
        scoped to one transaction."""
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        txn_raw = body.get("txn_id")
        since_raw = body.get("since_seq")
        try:
            ledger = eng.system.egress_ledger(
                sid,
                txn_id=None if not txn_raw else str(txn_raw),
                since_seq=None if since_raw is None else int(since_raw),
            )
        except RuntimeError as exc:
            raise _BadRequest(f"egress ledger unavailable: {exc}") from exc
        return {"ok": True, "ledger": ledger.to_json()}

    def sandbox_egress_replay(
        self, body: dict[str, Any], *, sandbox_id: str
    ) -> dict[str, Any]:
        """Arm or close a replay window (D2). ``mode="end"`` returns the
        report; ``cassette_source`` reads another sandbox's bucket (the
        fork whose reads are being re-run)."""
        eng = self._daemon.require_engine()
        mode = str(body.get("mode") or "begin")
        sid = _parse_sandbox_id(sandbox_id)
        if mode == "end":
            report = eng.system.end_egress_replay(sid)
            return {
                "ok": True,
                "report": None if report is None else report.to_json(),
            }
        if mode != "begin":
            raise _BadRequest(f"unknown replay mode: {mode!r} (expected begin or end)")
        source = body.get("cassette_source")
        try:
            eng.system.begin_egress_replay(
                sid,
                policy=str(body.get("policy") or "cassette_first"),
                cassette_source=None if not source else str(source),
            )
        except (ValueError, RuntimeError) as exc:
            raise _BadRequest(f"egress replay failed: {exc}") from exc
        return {"ok": True}

    def merge_processes_sandbox(
        self, body: dict[str, Any], *, sandbox_id: str
    ) -> dict[str, Any]:
        """Process-half of consolidation (C4): replay the fork's execs
        on the source, or (PR-C4.2) promote the fork wholesale.
        Refusals surface as 409 error_type=process_merge_conflict."""
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        fork_raw = body.get("fork_sandbox_id")
        if not fork_raw:
            raise _BadRequest("merge-processes requires fork_sandbox_id")
        fork_sid = _parse_sandbox_id(fork_raw, field="fork_sandbox_id")
        kwargs: dict[str, Any] = {
            "strategy": str(body.get("strategy") or "auto"),
            "stop_on_deviation": bool(body.get("stop_on_deviation", False)),
            "force": bool(body.get("force", False)),
        }
        if body.get("policy") is not None:
            kwargs["policy"] = str(body["policy"])
        if body.get("observations") is not None:
            kwargs["observations"] = str(body["observations"])
        if body.get("lazy_pages") is not None:
            kwargs["lazy_pages"] = bool(body["lazy_pages"])
        if body.get("egress_replay") is not None:
            kwargs["egress_replay"] = str(body["egress_replay"])
        if body.get("replay_effects") is not None:
            kwargs["replay_effects"] = str(body["replay_effects"])
        try:
            report = eng.system.merge_processes(
                sid, fork_sid, **kwargs
            )
        except ProcessMergeConflict as exc:
            raise _TxnConflict("process_merge_conflict", str(exc)) from exc
        except (ValueError, RuntimeError, NotImplementedError) as exc:
            raise _BadRequest(f"merge-processes failed: {exc}") from exc
        return {"ok": True, "report": report.to_json()}

    def update_host_inspector_filters(
        self, body: dict[str, Any], *, sandbox_id: str
    ) -> dict[str, Any]:
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        runtime = eng.runtime
        if not hasattr(runtime, "update_host_inspector_filters"):
            return {"ok": True, "applied": False}
        ignore_process_rules = body.get("ignore_process_rules")
        ignored_path_prefixes = body.get("ignored_path_prefixes")
        if ignore_process_rules is not None and isinstance(ignore_process_rules, list):
            try:
                description = runtime.describe(sid)
            except KeyError:
                description = None
            if description is not None:
                daemon_init_rules = description.metadata.get(
                    "_daemon_init_ignore_process_rules"
                )
                if isinstance(daemon_init_rules, list) and daemon_init_rules:
                    merged_rules = [
                        dict(rule)
                        for rule in daemon_init_rules
                        if isinstance(rule, dict)
                    ]
                    for rule in ignore_process_rules:
                        if isinstance(rule, dict):
                            rule_copy = dict(rule)
                            if rule_copy not in merged_rules:
                                merged_rules.append(rule_copy)
                    ignore_process_rules = merged_rules
        runtime.update_host_inspector_filters(
            sid,
            ignore_process_rules=ignore_process_rules,
            ignored_path_prefixes=ignored_path_prefixes,
        )
        return {"ok": True, "applied": True}

    def inspect_sandbox(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        """Read-only peek at inspector state. Does NOT reset flags.

        Self-heals on KeyError: if the sandbox exists in the runtime but
        the inspector never got seeded (crash / race between launch and
        the seed call), lazily register a clean baseline snapshot and
        retry once. Only if the runtime itself doesn't know the sandbox
        do we return 404."""
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        try:
            snapshot = eng.system.inspector.inspect(sid)
        except KeyError:
            try:
                eng.runtime.describe(sid)
            except KeyError as exc:
                raise _NotFound(f"unknown sandbox: {sandbox_id}") from exc
            _seed_inspector_running(eng, sid)
            try:
                snapshot = eng.system.inspector.inspect(sid)
            except KeyError as exc:
                raise _NotFound(
                    f"inspector snapshot could not be seeded for {sandbox_id}"
                ) from exc
        return {
            "ok": True,
            "sandbox_id": sandbox_id,
            "runtime_name": eng.runtime.name,
            "is_running": bool(getattr(snapshot, "is_running", True)),
            "filesystem_changed": bool(snapshot.filesystem_changed),
            "process_changed": bool(snapshot.process_changed),
        }

    def action_sandbox(self, body: dict[str, Any], *, sandbox_id: str) -> dict[str, Any]:
        """Batch action: exec + optional observe/checkpoint/changeset in
        one round-trip.  Execution order:
          1. exec (required) — synchronous
          2. observe / inspector peek — synchronous (before checkpoint)
          3. checkpoint + changeset — asynchronous (daemon background thread)
        The response returns immediately after exec + observe; checkpoint
        and changeset run in the background. The SDK polls
        GET /sandboxes/{id}/jobs/{job_id} for completion.
        """
        eng = self._daemon.require_engine()
        sid = _parse_sandbox_id(sandbox_id)
        client_ckpt_id_raw = body.get("checkpoint_id")
        validated_client_ckpt_id = (
            None
            if client_ckpt_id_raw is None
            else str(_parse_checkpoint_id(client_ckpt_id_raw))
        )
        changeset_since_raw = body.get("changeset_since")
        validated_changeset_since = (
            None
            if changeset_since_raw is None
            else _parse_checkpoint_id(changeset_since_raw, field="changeset_since")
        )

        # --- 0. checkpoint backpressure ---
        # If a previous background checkpoint for this sandbox is still
        # running, wait for it to finish before starting exec. This delays
        # (but never drops) the request; a slow checkpoint just makes the
        # next run a little slower. Bounded so a stuck checkpoint can't wedge
        # the sandbox forever.
        if not _ckpt_backpressure.wait_idle(
            sandbox_id, timeout=_BACKPRESSURE_TIMEOUT_SECONDS
        ):
            raise _BadRequest(
                f"sandbox {sandbox_id} background checkpoint did not finish "
                f"within {_BACKPRESSURE_TIMEOUT_SECONDS:.0f}s"
            )

        # --- 1. exec (required) ---
        exec_spec = body.get("exec")
        if not isinstance(exec_spec, dict):
            raise _BadRequest("action requires 'exec' object")
        argv = list(exec_spec.get("argv") or [])
        if not argv:
            raise _BadRequest("action exec requires non-empty argv")
        env_raw = exec_spec.get("env")
        env = {str(k): str(v) for k, v in env_raw.items()} if isinstance(env_raw, dict) else None
        cwd = exec_spec.get("cwd")
        user = exec_spec.get("user")
        timeout_s = exec_spec.get("timeout_s")
        capture_output = bool(exec_spec.get("capture_output", True))
        track_rw_sets = bool(exec_spec.get("track_rw_sets", False))
        verify_writes_with_zfs = bool(exec_spec.get("verify_writes_with_zfs", False))
        include_tmp_writes = bool(exec_spec.get("include_tmp_writes", False))
        force_rw_backend = str(exec_spec.get("force_rw_backend") or "auto").strip().lower()
        if force_rw_backend not in {"auto", "btf_vfs", "tracepoint_fallback"}:
            raise _BadRequest(
                "force_rw_backend must be 'auto', 'btf_vfs', or 'tracepoint_fallback'"
            )
        from ..runtime.rw_sets import normalize_workspace_root, parse_max_rw_keys

        workspace_dir = normalize_workspace_root(exec_spec.get("workspace_dir") or cwd or "/work")
        max_rw_keys: int | None = 1024
        if track_rw_sets:
            try:
                max_rw_keys = parse_max_rw_keys(exec_spec.get("max_rw_keys", 1024))
            except ValueError as exc:
                raise _BadRequest(str(exc)) from exc
        do_checkpoint = bool(body.get("checkpoint"))
        do_changeset = bool(body.get("changeset"))

        # Hold a command slot until any requested background work has been
        # reserved. A lifecycle waiter claims the sandbox before waiting, so
        # it cannot slip between exec completion and async checkpoint start.
        self._begin_command(sandbox_id)
        try:
            exec_kwargs: dict[str, Any] = {
                "cwd": cwd,
                "env": env,
                "user": user,
                "timeout_s": timeout_s,
                "capture_output": capture_output,
            }
            if track_rw_sets:
                exec_kwargs.update(
                    track_rw_sets=True,
                    workspace_dir=workspace_dir,
                    max_rw_keys=max_rw_keys,
                    verify_writes_with_zfs=verify_writes_with_zfs,
                    force_rw_backend=force_rw_backend,
                    include_tmp_writes=include_tmp_writes,
                )
            exec_result = eng.runtime.exec(
                sid,
                argv,
                **exec_kwargs,
            )
            exec_payload: dict[str, Any] = {
                "returncode": int(exec_result.returncode),
                "stdout": exec_result.stdout,
                "stderr": exec_result.stderr,
            }
            if track_rw_sets:
                exec_payload["net_read_keys"] = list(exec_result.net_read_keys or ())
                exec_payload["net_write_keys"] = list(exec_result.net_write_keys or ())
                exec_payload["dir_scan_keys"] = list(exec_result.dir_scan_keys or ())
                exec_payload["neg_read_keys"] = list(exec_result.neg_read_keys or ())
                exec_payload["rw_sets_truncated"] = bool(exec_result.rw_sets_truncated)
                exec_payload["rw_sets_backend"] = exec_result.rw_sets_backend or "unavailable"
                exec_payload["rw_sets_exact"] = bool(exec_result.rw_sets_exact)
                exec_payload["ringbuf_drops"] = int(exec_result.ringbuf_drops)
                if exec_result.rw_sets_metrics is not None:
                    exec_payload["rw_sets_metrics"] = dict(exec_result.rw_sets_metrics)
                if verify_writes_with_zfs:
                    exec_payload["zfs_verified_write_keys"] = list(exec_result.zfs_verified_write_keys or ())
                    exec_payload["zfs_write_keys_match"] = exec_result.zfs_write_keys_match
            response: dict[str, Any] = {
                "ok": True,
                "exec": exec_payload,
            }
            if int(exec_result.returncode) != 0:
                # A non-zero action is complete as an exec result, but it is
                # not a successful state transition to checkpoint.  In
                # particular, never hand back a receipt that looks like a
                # successful post-action checkpoint.
                if do_checkpoint:
                    response["checkpoint_status"] = "skipped"
                    response["checkpoint_error"] = (
                        f"exec returned {int(exec_result.returncode)}"
                    )
                if do_changeset:
                    response["changeset_status"] = "skipped"
                return response

            # --- 2. observe (before checkpoint to avoid reset race) ---
            if body.get("observe"):
                try:
                    snapshot = eng.system.inspector.inspect(sid)
                    response["filesystem_changed"] = bool(snapshot.filesystem_changed)
                    response["process_changed"] = bool(snapshot.process_changed)
                except KeyError:
                    _seed_inspector_running(eng, sid)
                    try:
                        snapshot = eng.system.inspector.inspect(sid)
                        response["filesystem_changed"] = bool(
                            snapshot.filesystem_changed
                        )
                        response["process_changed"] = bool(snapshot.process_changed)
                    except KeyError:
                        response["filesystem_changed"] = None
                        response["process_changed"] = None

            # --- 3. checkpoint + changeset (async background) ---
            if do_checkpoint or do_changeset:
                # Determine the job_id: use client-supplied checkpoint_id or
                # generate a fresh unique identifier.
                if validated_client_ckpt_id is not None:
                    job_id = validated_client_ckpt_id
                elif do_checkpoint:
                    job_id = f"ckpt-daemon-{id(eng)}-{_time.time_ns()}"
                else:
                    job_id = str(JobId.new())

                _job_store.register(job_id)
                response["job_id"] = job_id

                if do_checkpoint:
                    response["checkpoint_status"] = "pending"
                    response["checkpoint_id"] = job_id  # provisional
                if do_changeset:
                    response["changeset_status"] = "pending"

                # Reserve both gates before releasing the active command slot.
                ckpt_event = _ckpt_backpressure.begin(sandbox_id)
                _sandbox_activity.begin_background(sandbox_id)

                def _background() -> None:
                    result: dict[str, Any] = {}
                    try:
                        # 3a. checkpoint
                        if do_checkpoint:
                            ckpt_result = eng.system.checkpoint_requested(
                                sid,
                                leave_running=True,
                                checkpoint_id=job_id,
                            )
                            checkpoint_status = getattr(
                                getattr(ckpt_result, "status", None),
                                "value",
                                getattr(ckpt_result, "status", None),
                            )
                            checkpoint_manifest = getattr(
                                ckpt_result, "manifest", None
                            )
                            if (
                                checkpoint_status != "succeeded"
                                or checkpoint_manifest is None
                            ):
                                failure_code = getattr(
                                    getattr(ckpt_result, "failure_code", None),
                                    "value",
                                    "unknown",
                                )
                                raise RuntimeError(
                                    "logical checkpoint failed: "
                                    f"status={checkpoint_status} "
                                    f"failure_code={failure_code} "
                                    f"message={getattr(ckpt_result, 'message', None) or ''}"
                                )
                            resolved_id = str(ckpt_result.checkpoint_id)
                            if resolved_id != job_id:
                                raise RuntimeError(
                                    "logical checkpoint id changed during materialization: "
                                    f"expected={job_id} actual={resolved_id}"
                                )
                            result["checkpoint_id"] = job_id
                            result["checkpoint_materialization"] = (
                                checkpoint_manifest.metadata.get(
                                    "checkpoint_materialization", "legacy"
                                )
                            )
                            result["physical_checkpoint_created"] = bool(
                                checkpoint_manifest.metadata.get(
                                    "physical_checkpoint_created", True
                                )
                            )

                        # 3b. changeset
                        if do_changeset:
                            try:
                                if validated_changeset_since is not None:
                                    cs_result = eng.system.changeset_since(
                                        sid,
                                        validated_changeset_since,
                                        use_inspector_gate=False,
                                    )
                                else:
                                    cs_result = eng.system.fork_changeset(
                                        sid, force=True
                                    )
                                result["changeset"] = cs_result.to_json()
                            except Exception as cs_exc:
                                result["changeset"] = None
                                result["changeset_error"] = str(cs_exc)

                        _job_store.complete(job_id, result)
                    except Exception as exc:
                        _job_store.fail(job_id, str(exc))
                    finally:
                        # Release both gates even if checkpoint/changeset fails.
                        ckpt_event.set()
                        _sandbox_activity.end_background(sandbox_id)

                t = threading.Thread(
                    target=_background,
                    daemon=True,
                    name=f"action-bg-{job_id}",
                )
                try:
                    t.start()
                except BaseException:
                    ckpt_event.set()
                    _sandbox_activity.end_background(sandbox_id)
                    raise

            return response
        finally:
            _sandbox_activity.end_command(sandbox_id)

    def get_job(self, body: dict[str, Any], *, sandbox_id: str, job_id: str) -> dict[str, Any]:
        """Poll a background job's status (checkpoint + changeset)."""
        _parse_sandbox_id(sandbox_id)
        _parse_job_id(job_id)
        entry = _job_store.get(job_id)
        if entry is None:
            raise _BadRequest(f"unknown job_id: {job_id}")
        return entry


def _seed_inspector_running(engine: Engine, sandbox_id: SandboxId) -> None:
    """Mirror the SDK's local `Sandbox._mark_inspector_running`.

    In daemon mode the SDK side holds a no-op inspector shim, so the
    daemon must seed its own engine's inspector after launch/restore/fork
    — otherwise checkpoint flows fail with "sandbox snapshot not found"
    and the scheduler's running-guard blocks checkpoints."""
    try:
        engine.system.inspector.upsert_snapshot(
            SandboxSnapshot(
                sandbox_id=sandbox_id,
                runtime_name=engine.runtime.name,
                is_running=True,
                process_changed=False,
                filesystem_changed=False,
                observed_at=utc_now(),
            )
        )
    except Exception:
        logger.debug("failed to seed inspector snapshot for %s", sandbox_id, exc_info=True)


def _serialize_txn(description) -> dict[str, Any]:
    return {
        "txn_id": description.txn_id,
        "sandbox_id": description.sandbox_id,
        "base_checkpoint_id": description.base_checkpoint_id,
        "base_was_fresh": bool(description.base_was_fresh),
        "started_at": description.started_at,
        "label": description.label,
        "isolation": getattr(description, "isolation", "snapshot"),
        "effects": getattr(description, "effects", "allow"),
        "fork_sandbox_id": getattr(description, "fork_sandbox_id", None),
    }


def _serialize_description(description) -> dict[str, Any]:
    return {
        "sandbox_id": str(description.sandbox_id),
        "runtime_name": description.runtime_name,
        "status": description.status,
        "metadata": _jsonable(description.metadata),
    }


def _serialize_runtime_state(state) -> dict[str, Any]:
    return {
        "sandbox_id": str(state.sandbox_id),
        "runtime_name": state.runtime_name,
        "status": state.status,
        "pid": state.pid,
        "bundle_path": state.bundle_path,
        "metadata": _jsonable(state.metadata),
        "is_running": state.is_running,
    }


def _jsonable(value: Any) -> Any:
    """Best-effort coercion of metadata values to JSON-serializable form."""
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        pass
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    return str(value)


# ---------------------------------------------------------------------------
# Request handler — dispatches by (method, path) to a callable.
# ---------------------------------------------------------------------------


class _BadRequest(Exception):
    pass


class _TxnConflict(Exception):
    """409 with a machine-readable error_type so the SDK shim can raise
    the matching Txn* exception on the client side."""

    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(message)
        self.error_type = error_type


class _MergeConflict(Exception):
    """409 with error_type ``merge_error`` plus the serialized merge
    report (when the failure produced one) so the SDK shim rehydrates a
    ``MergeError`` with an intact ``report``."""

    def __init__(self, message: str, *, report: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.report = report


class _NotFound(Exception):
    pass


class _NotImplemented(Exception):
    """501 with machine-readable error_type (e.g. guest_serve_unsupported)."""

    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(message)
        self.error_type = error_type


class _ServiceUnavailable(Exception):
    """503 for transient unavailability (stopped container, concurrency cap, handshake timeout)."""

    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(message)
        self.error_type = error_type


def _write_chunk(wfile: Any, data: bytes) -> None:
    """Write a single HTTP chunked-encoding frame."""
    wfile.write(f"{len(data):x}\r\n".encode("ascii"))
    wfile.write(data)
    wfile.write(b"\r\n")
    wfile.flush()


def _build_handler(daemon: "DaemonServer"):
    routes = _Routes(daemon)

    # Path patterns: literal segments or `{var}` placeholders. Kept tiny
    # so the dispatch table is easy to audit.
    table: list[tuple[str, str, str, Callable[..., dict[str, Any]]]] = [
        ("GET", "/healthz", "", routes.healthz),
        ("GET", "/info", "", routes.info),
        ("POST", "/shutdown", "", routes.shutdown),
        ("GET", "/sandboxes", "", routes.list_sandboxes),
        ("POST", "/sandboxes", "", routes.launch_sandbox),
        ("POST", "/runtime/write_bundle_spec", "", routes.write_bundle_spec),
        ("GET", "/sandboxes/{sandbox_id}", "", routes.describe_sandbox),
        ("GET", "/sandboxes/{sandbox_id}/inspector", "", routes.inspect_sandbox),
        ("DELETE", "/sandboxes/{sandbox_id}", "", routes.kill_sandbox),
        ("POST", "/sandboxes/{sandbox_id}/exec", "", routes.exec_sandbox),
        ("POST", "/sandboxes/{sandbox_id}/guest-op", "", routes.guest_op_sandbox),
        ("POST", "/sandboxes/{sandbox_id}/upstream", "", routes.register_upstream),
        ("DELETE", "/sandboxes/{sandbox_id}/upstream", "", routes.unregister_upstream),
        ("POST", "/sandboxes/{sandbox_id}/network/lease", "", routes.allocate_network_lease),
        ("DELETE", "/sandboxes/{sandbox_id}/network/lease", "", routes.release_network_lease),
        (
            "POST",
            "/sandboxes/{sandbox_id}/host_inspector/filters",
            "",
            routes.update_host_inspector_filters,
        ),
        # Lifecycle (non-destructive)
        ("POST", "/sandboxes/{sandbox_id}/stop", "", routes.stop_sandbox),
        ("POST", "/sandboxes/{sandbox_id}/pause", "", routes.pause_sandbox),
        ("POST", "/sandboxes/{sandbox_id}/resume", "", routes.resume_sandbox),
        ("POST", "/sandboxes/{sandbox_id}/start", "", routes.start_sandbox),
        ("POST", "/sandboxes/{sandbox_id}/restart", "", routes.restart_sandbox),
        # Checkpoints (keyed by sandbox; checkpoint ids are unique per-sandbox)
        ("GET", "/sandboxes/{sandbox_id}/checkpoints", "", routes.list_checkpoints),
        ("POST", "/sandboxes/{sandbox_id}/checkpoints", "", routes.create_checkpoint),
        (
            "POST",
            "/sandboxes/{sandbox_id}/checkpoint-stop",
            "",
            routes.checkpoint_stop_sandbox,
        ),
        (
            "DELETE",
            "/sandboxes/{sandbox_id}/checkpoints/{checkpoint_id}",
            "",
            routes.delete_checkpoint,
        ),
        (
            "POST",
            "/sandboxes/{sandbox_id}/checkpoints/{checkpoint_id}/restore",
            "",
            routes.restore_checkpoint,
        ),
        # Fork (checkpoint + restore into new sandboxes)
        ("POST", "/sandboxes/{sandbox_id}/fork", "", routes.fork_sandbox),
        # Transactions (snapshot-based; see crab/txn.py)
        ("GET", "/sandboxes/{sandbox_id}/txn", "", routes.current_txn),
        ("POST", "/sandboxes/{sandbox_id}/txn", "", routes.begin_txn),
        ("POST", "/sandboxes/{sandbox_id}/txn/{txn_id}/commit", "", routes.commit_txn),
        ("POST", "/sandboxes/{sandbox_id}/txn/{txn_id}/abort", "", routes.abort_txn),
        # Filesystem merge + changesets (C2; see crab/merging.py)
        ("POST", "/sandboxes/{sandbox_id}/merge", "", routes.merge_sandbox),
        ("POST", "/sandboxes/{sandbox_id}/changeset", "", routes.changeset_sandbox),
        # Observation consolidation + journal reads (C3)
        (
            "POST",
            "/sandboxes/{sandbox_id}/observations/consolidate",
            "",
            routes.consolidate_observations_sandbox,
        ),
        ("POST", "/sandboxes/{sandbox_id}/actions", "", routes.sandbox_actions),
        # Effect ledger (D1)
        ("POST", "/sandboxes/{sandbox_id}/egress", "", routes.sandbox_egress),
        ("POST", "/sandboxes/{sandbox_id}/egress/replay", "", routes.sandbox_egress_replay),
        # Process merge (C4)
        ("POST", "/sandboxes/{sandbox_id}/processes/merge", "", routes.merge_processes_sandbox),
        # Batch action (exec + observe + checkpoint + changeset in one round-trip)
        ("POST", "/sandboxes/{sandbox_id}/action", "", routes.action_sandbox),
        # Background job polling
        ("GET", "/sandboxes/{sandbox_id}/jobs/{job_id}", "", routes.get_job),
    ]

    def _match(method: str, path: str):
        path = path.split("?", 1)[0]
        for route_method, pattern, _meta, fn in table:
            if route_method != method:
                continue
            variables = _try_match(pattern, path)
            if variables is not None:
                return fn, variables
        return None, None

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

    class Handler(BaseHTTPRequestHandler):
        server_version = "crab-daemon/1"
        sys_version = ""

        def log_message(self, fmt: str, *args: Any) -> None:
            logger.debug("crab-daemon: " + fmt, *args)

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

        def do_DELETE(self) -> None:  # noqa: N802
            self._dispatch("DELETE")

        def _dispatch(self, method: str) -> None:
            try:
                # Detect ?stream=1 query param for streaming exec
                raw_path = self.path
                query_string = ""
                if "?" in raw_path:
                    _, query_string = raw_path.split("?", 1)
                fn, variables = _match(method, raw_path)
                if fn is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})
                    return
                _validate_path_ids(variables)
                body = self._read_body()
                # Stream fork: if this is exec + stream=1, use streaming handler
                if getattr(fn, "__func__", None) is _Routes.exec_sandbox and "stream=1" in query_string:
                    self._handle_stream_exec(body, variables or {})
                    return
                result = fn(body, **(variables or {}))
                self._send_json(HTTPStatus.OK, result)
            except _BadRequest as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            except SandboxExecTimeout as exc:
                payload: dict[str, Any] = {
                    "ok": False,
                    "error": str(exc),
                    "error_type": SandboxExecTimeout.error_type,
                    "timeout_s": float(exc.timeout),
                    "stdout": exc.stdout or "",
                    "stderr": exc.stderr or "",
                    "cleanup_completed": True,
                }
                if exc.hint:
                    payload["hint"] = exc.hint
                self._send_json(HTTPStatus.REQUEST_TIMEOUT, payload)
            except SandboxExecCleanupError as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {
                        "ok": False,
                        "error": str(exc),
                        "error_type": SandboxExecCleanupError.error_type,
                        "timeout_s": exc.timeout,
                        "stdout": exc.stdout,
                        "stderr": exc.stderr,
                        "payload_pid": exc.payload_pid,
                        "cgroup_path": exc.cgroup_path,
                        "cleanup_completed": False,
                    },
                )
            except SandboxCreateCleanupError as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {
                        "ok": False,
                        "error": str(exc),
                        "error_type": SandboxCreateCleanupError.error_type,
                        "sandbox_id": exc.sandbox_id,
                        "cleanup_errors": list(exc.cleanup_errors),
                        "leaked_resources": list(exc.resources),
                    },
                )
            except SandboxImageError as exc:
                if isinstance(exc, ImageNotFoundError):
                    status = HTTPStatus.NOT_FOUND
                elif isinstance(exc, ImageRateLimitError):
                    status = HTTPStatus.TOO_MANY_REQUESTS
                elif isinstance(exc, ImagePullTimeoutError):
                    status = HTTPStatus.GATEWAY_TIMEOUT
                elif isinstance(exc, ImageInsufficientDiskError):
                    status = HTTPStatus.INSUFFICIENT_STORAGE
                elif isinstance(exc, (ImageAuthenticationError, ImagePullError)):
                    status = HTTPStatus.BAD_GATEWAY
                elif isinstance(
                    exc,
                    (
                        ImageCompatibilityError,
                        ImagePlatformError,
                        ImagePolicyError,
                        ImageReferenceError,
                        ImageTooLargeError,
                    ),
                ):
                    status = HTTPStatus.UNPROCESSABLE_ENTITY
                else:
                    status = HTTPStatus.BAD_REQUEST
                self._send_json(
                    status,
                    {
                        "ok": False,
                        "error": str(exc),
                        "error_type": exc.error_type,
                        "image": exc.reference,
                    },
                )
            except _TxnConflict as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {"ok": False, "error": str(exc), "error_type": exc.error_type},
                )
            except _MergeConflict as exc:
                payload: dict[str, Any] = {
                    "ok": False,
                    "error": str(exc),
                    "error_type": "merge_error",
                }
                if exc.report is not None:
                    payload["report"] = exc.report
                self._send_json(HTTPStatus.CONFLICT, payload)
            except _NotFound as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
            except _NotImplemented as exc:
                self._send_json(
                    HTTPStatus.NOT_IMPLEMENTED,
                    {"ok": False, "error": str(exc), "error_type": exc.error_type},
                )
            except _ServiceUnavailable as exc:
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {"ok": False, "error": str(exc), "error_type": exc.error_type},
                )
            except KeyError as exc:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"ok": False, "error": f"unknown sandbox: {exc.args[0] if exc.args else ''}"},
                )
            except Exception as exc:
                logger.exception("daemon request failed: %s %s", method, self.path)
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                )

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

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _handle_stream_exec(self, body: dict[str, Any], variables: dict[str, str]) -> None:
            """Write chunked NDJSON streaming exec response."""
            try:
                # Send HTTP headers directly (bypass BaseHTTPRequestHandler's
                # buffered response to get chunked transfer-encoding).
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Connection", "close")
                self.end_headers()
                routes.exec_sandbox_stream(body, wfile=self.wfile, **variables)
            except _BadRequest as exc:
                # If headers not yet sent this won't work cleanly, but
                # exec_sandbox_stream raises _BadRequest before any IO
                # if argv is empty, and we've already sent 200. Write an
                # error frame instead.
                err_line = json.dumps({"error": str(exc), "done": True, "rc": -1}) + "\n"
                try:
                    _write_chunk(self.wfile, err_line.encode("utf-8"))
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
            except SandboxExecTimeout as exc:
                err_payload: dict[str, Any] = {
                    "error": str(exc),
                    "error_type": SandboxExecTimeout.error_type,
                    "timeout_s": float(exc.timeout),
                    "stdout": exc.stdout or "",
                    "stderr": exc.stderr or "",
                    "cleanup_completed": True,
                    "done": True,
                    "rc": None,
                }
                if exc.hint:
                    err_payload["hint"] = exc.hint
                err_line = json.dumps(err_payload) + "\n"
                try:
                    _write_chunk(self.wfile, err_line.encode("utf-8"))
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
            except SandboxExecCleanupError as exc:
                err_line = json.dumps(
                    {
                        "error": str(exc),
                        "error_type": SandboxExecCleanupError.error_type,
                        "timeout_s": exc.timeout,
                        "stdout": exc.stdout,
                        "stderr": exc.stderr,
                        "payload_pid": exc.payload_pid,
                        "cgroup_path": exc.cgroup_path,
                        "cleanup_completed": False,
                        "done": True,
                        "rc": None,
                    }
                ) + "\n"
                try:
                    _write_chunk(self.wfile, err_line.encode("utf-8"))
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                logger.exception("stream exec failed: %s", self.path)
                err_line = json.dumps({"error": f"{type(exc).__name__}: {exc}", "done": True, "rc": -1}) + "\n"
                try:
                    _write_chunk(self.wfile, err_line.encode("utf-8"))
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
            finally:
                try:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

    return Handler


# ---------------------------------------------------------------------------
# DaemonServer — owns the Engine, the HTTP server, and the sandbox registry.
# ---------------------------------------------------------------------------


class DaemonServer:
    """The Crab daemon."""

    def __init__(
        self,
        *,
        engine_config: EngineConfig | str | os.PathLike[str] | None = None,
        socket_path: Path | None = None,
        pid_file: Path | None = None,
        socket_group: str | None = None,
    ) -> None:
        self._engine_config = engine_config
        self._socket_path = (socket_path or default_socket_path()).expanduser().resolve()
        self._pid_file = pid_file.expanduser().resolve() if pid_file else None
        # Opt-in group sharing (S1): when a group is named the socket is
        # chgrp'd and opened 0660 so a non-root gateway user in that group
        # can reach the daemon. Unset → 0600, zero behavior change.
        self._socket_group = socket_group
        self._socket_perms = DEFAULT_SOCKET_PERMS if socket_group is None else 0o660
        self._engine: Engine | None = None
        self._server = None
        self._serve_thread: threading.Thread | None = None
        self._sandboxes_lock = threading.Lock()
        self._sandboxes: set[SandboxId] = set()
        self._stop_event = threading.Event()

    @property
    def socket_path(self) -> Path:
        return self._socket_path

    @property
    def engine(self) -> Engine | None:
        return self._engine

    def require_engine(self) -> Engine:
        engine = self._engine
        if engine is None or not engine.started:
            raise RuntimeError("daemon engine is not running")
        return engine

    def sandbox_ids(self) -> list[SandboxId]:
        with self._sandboxes_lock:
            return list(self._sandboxes)

    def has_sandbox(self, sandbox_id: SandboxId) -> bool:
        with self._sandboxes_lock:
            return sandbox_id in self._sandboxes

    def register_sandbox(self, sandbox_id: SandboxId) -> None:
        with self._sandboxes_lock:
            self._sandboxes.add(sandbox_id)

    def unregister_sandbox(self, sandbox_id: SandboxId) -> None:
        with self._sandboxes_lock:
            self._sandboxes.discard(sandbox_id)

    def start(self) -> None:
        if self._engine is not None:
            raise RuntimeError("daemon is already started")
        logger.info("Starting Crab daemon; socket=%s", self._socket_path)
        engine = Engine.start(self._engine_config)
        self._engine = engine
        try:
            handler = _build_handler(self)
            self._server = serve_unix_socket(
                self._socket_path,
                handler,
                socket_perms=self._socket_perms,
                socket_group=self._socket_group,
            )
        except Exception:
            engine.stop()
            self._engine = None
            raise
        self._serve_thread = threading.Thread(
            target=self._server.serve_forever,
            name="crab-daemon-http",
            daemon=True,
        )
        self._serve_thread.start()
        if self._pid_file is not None:
            self._pid_file.parent.mkdir(parents=True, exist_ok=True)
            self._pid_file.write_text(str(os.getpid()))
        logger.info(
            "Crab daemon ready: socket=%s perms=%o pid=%d sandbox_count=%d",
            self._socket_path,
            self._socket_perms,
            os.getpid(),
            0,
        )

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                logger.exception("daemon HTTP server shutdown failed")
            self._server = None
        if self._serve_thread is not None:
            self._serve_thread.join(timeout=5.0)
            self._serve_thread = None
        # Kill any sandboxes the daemon launched but the SDK never cleaned
        # up. This is the equivalent of `dockerd` stopping its containers
        # on shutdown when configured to do so.
        engine = self._engine
        if engine is not None:
            for sandbox_id in self.sandbox_ids():
                try:
                    engine.runtime.delete(sandbox_id)
                except Exception:
                    logger.exception("runtime.delete failed for %s on daemon stop", sandbox_id)
            try:
                engine.stop()
            except Exception:
                logger.exception("engine.stop failed during daemon shutdown")
            self._engine = None
        if self._pid_file is not None:
            try:
                self._pid_file.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            if self._socket_path.exists():
                self._socket_path.unlink()
        except OSError:
            pass

    def request_shutdown(self) -> None:
        """Schedule shutdown without blocking the calling thread.

        The HTTP handler calls this so the response is delivered before
        the server tears itself down; the main thread is woken via
        `_stop_event` to drive `stop()`."""
        self._stop_event.set()

    def serve_forever(self) -> None:
        """Block until SIGTERM/SIGINT or `request_shutdown()`."""
        self._install_signal_handlers()
        try:
            while not self._stop_event.wait(timeout=1.0):
                continue
        finally:
            self.stop()

    def _install_signal_handlers(self) -> None:
        def _on_signal(signum: int, _frame: Any) -> None:
            logger.info("daemon received signal %d; shutting down", signum)
            self._stop_event.set()

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, _on_signal)
            except ValueError:
                # Not on the main thread; skipped in test embedding.
                pass


# ---------------------------------------------------------------------------
# CLI entry point — used by `python -m crab.daemon` and the
# `crabd` console script.
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="crabd",
        description="Run the Crab daemon (long-running host service).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to EngineConfig YAML. Defaults to $CRAB_DAEMON_CONFIG or built-in defaults.",
    )
    parser.add_argument(
        "--socket",
        type=Path,
        default=None,
        help="Override the Unix socket path the daemon listens on.",
    )
    parser.add_argument(
        "--pid-file",
        type=Path,
        default=None,
        help="Optional PID file path.",
    )
    parser.add_argument(
        "--socket-group",
        default=None,
        help=(
            "Group name to chgrp the daemon socket to; implies mode 0660 so "
            "group members (e.g. the crab-gateway user) can connect. "
            "Unset keeps the 0600 sole-user default."
        ),
    )
    parser.add_argument(
        "--log-level",
        default=os.environ.get("CRAB_DAEMON_LOG_LEVEL", "INFO"),
        help="Log level (DEBUG/INFO/WARNING/ERROR).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stderr,
        force=True,
    )

    config_arg = args.config
    if config_arg is None:
        env_config = os.environ.get("CRAB_DAEMON_CONFIG")
        if env_config:
            config_arg = Path(env_config)

    daemon = DaemonServer(
        engine_config=config_arg,
        socket_path=args.socket,
        pid_file=args.pid_file,
        socket_group=args.socket_group,
    )
    try:
        daemon.start()
    except Exception:
        logger.exception("daemon failed to start")
        return 1
    daemon.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
