"""Persistent in-container ``agenux-sandbox-agent guest-serve`` worker pool.

Eliminates per-operation ``runc exec`` cold startup and 32–48 KiB env-var
chunking for Crab OCI sandboxes by keeping at most one long-lived
``agenux-sandbox-agent guest-serve`` worker per sandbox attached over
anonymous ``runc exec`` stdio pipes.

Design invariants:
- Zero extra host TCP ports or container-visible sockets; works unchanged
  when ``network=false`` and behind cross-host ``crab-gateway`` HTTPS.
- Deadlock-free full-duplex I/O: ``_reader_thread`` ONLY reads ``stdout``
  (buffered) and dispatches ``on_pre_exec`` onto a worker thread, while a
  dedicated ``_writer_thread`` drains a write queue to ``stdin``; ``shutdown()``
  never blocks indefinitely on stdin writes before force-reaping both the
  host ``runc exec`` wrapper and the in-container ``guest-serve`` PID
  recorded via ``--pid-file``.
- Strict CRIU / lifecycle quiesce fences: ``quiesce_scope(sandbox_id)``
  prevents concurrent worker respawns across ``runc checkpoint``, ``pre-dump``,
  ``pause``, ``stop``, ``restore``, and ``delete``; ``discard_session()``
  shares the same refcounted per-sandbox guard as ``quiesce()``.
- Full cgroup v2 hard-timeout and eBPF ``btf_vfs`` parity for ``exec``:
  when ``wait_for_cgroup=True``, ``guest-serve`` pauses the forked child in
  ``pre_exec`` before ``execve``, reports its container-namespace ``ns_pid``,
  and waits for host ``exec_go`` / ``exec_abort`` after enrolling the
  resolved host PID into the dedicated ``exec-<token>`` cgroup leaf. Timeout
  re-checks cancellation under lock and waits for any in-flight ``on_pre_exec``
  to finish before tearing down cgroup artifacts.
- Honest failure boundaries: images without ``guest-serve`` (or failed
  ``pre_exec`` enrollment before ``execve``) raise typed pre-effect errors;
  healthy worker rejections (e.g. ``concurrency_limit_exceeded``) raise
  :class:`GuestAgentRejectedError` without tearing down concurrent calls;
  mid-flight worker crashes raise :class:`GuestAgentTransportError` and are
  never silently retried.
"""
from __future__ import annotations

import json
import logging
import os
import posixpath
import queue
import re
import signal
import subprocess
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from ..ids import SandboxId

logger = logging.getLogger(__name__)

DEFAULT_GUEST_AGENT_BIN = "agenux-sandbox-agent"
DEFAULT_HANDSHAKE_TIMEOUT_S = 5.0
DEFAULT_SHUTDOWN_TIMEOUT_S = 2.0
DEFAULT_QUIESCE_WAIT_TIMEOUT_S = 30.0
_MAX_STDERR_TAIL_BYTES = 8192
_MAX_UNSUPPORTED_PER_SANDBOX = 8
_BARE_AGENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")

_TRANSIENT_CONTAINER_ERROR_FRAGMENTS = (
    "container not running",
    "container does not exist",
    "container not found",
    "cannot exec in a paused container",
    "cannot allocate tty",
)

_UNSUPPORTED_BINARY_FRAGMENTS = (
    "executable file not found",
    "no such file or directory",
    "not found",
    "unknown command",
    "unknown subcommand",
    "unrecognized",
    "usage:",
    "permission denied",
)


class GuestAgentError(RuntimeError):
    """Base error for persistent in-container guest-serve operations."""


class GuestAgentUnsupportedError(GuestAgentError):
    """Raised before any effect when the sandbox image cannot run ``guest-serve``."""

    def __init__(
        self,
        message: str,
        *,
        cacheable: bool = True,
        disabled: bool = False,
    ) -> None:
        super().__init__(message)
        self.cacheable = cacheable
        self.disabled = disabled


class GuestAgentPreExecFallbackError(GuestAgentError):
    """Raised when ``pre_exec`` cgroup enrollment aborted before ``execve`` (zero effect)."""


class GuestAgentRejectedError(GuestAgentError):
    """Raised when a healthy ``guest-serve`` worker rejected a single request (e.g. concurrency limit)."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


class GuestAgentTransportError(GuestAgentError):
    """Raised when the worker exited or broke mid-flight after a request was dispatched."""


class GuestAgentTimeoutError(GuestAgentError):
    """Raised when an in-flight persistent guest-serve call exceeded ``timeout_s``."""

    def __init__(
        self,
        message: str,
        *,
        req_id: str,
        pending: "_PendingRequest",
    ) -> None:
        super().__init__(message)
        self.req_id = req_id
        self.pending = pending


def validate_guest_agent_bin(raw: str) -> str:
    """Validate and canonicalize a guest-agent binary name or container path.

    Rejects empty strings, control characters (including NUL/CR/LF), leading ``-``,
    relative paths with ``/``, and ``..`` traversal segments so untrusted callers
    cannot multiply worker keys or escape ``rootfs`` checks.
    """
    if not isinstance(raw, str):
        raise ValueError("guest-op 'agent' must be a string")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise ValueError("guest-op 'agent' must not contain control characters")
    value = raw.strip()
    if not value:
        raise ValueError("guest-op 'agent' must be a non-empty string")
    if value.startswith("-"):
        raise ValueError("guest-op 'agent' must not start with '-'")
    if "/" in value:
        if not value.startswith("/"):
            raise ValueError("guest-op 'agent' path must be absolute or a bare executable name")
        raw_parts = [part for part in value.split("/") if part]
        if not raw_parts or any(part in (".", "..") for part in raw_parts):
            raise ValueError("guest-op 'agent' path must not contain '.' or '..' segments")
        normalized = posixpath.normpath(value)
        if not normalized.startswith("/") or normalized == "/":
            raise ValueError("guest-op 'agent' path must not be '/'")
        return normalized
    if value in (".", "..") or not _BARE_AGENT_RE.match(value):
        raise ValueError("guest-op 'agent' executable name contains disallowed characters")
    return value


def env_persistent_guest_agent_override() -> bool | None:
    """Parse ``CRAB_PERSISTENT_GUEST_AGENT`` if set, else return ``None``."""
    raw = os.environ.get("CRAB_PERSISTENT_GUEST_AGENT")
    if raw is None or not raw.strip():
        return None
    normalized = raw.strip().lower()
    if normalized in {"0", "false", "no", "off"}:
        return False
    if normalized in {"1", "true", "yes", "on"}:
        return True
    logger.warning(
        "Ignoring invalid CRAB_PERSISTENT_GUEST_AGENT=%r (expected 0/1/true/false)",
        raw,
    )
    return None


def resolve_guest_serve_max_frame_bytes() -> str:
    """Return ``--max-frame-bytes`` argument for ``guest-serve`` (default ``unlimited``)."""
    raw = os.environ.get("CRAB_GUEST_SERVE_MAX_FRAME_BYTES", "").strip()
    if not raw or raw.lower() == "unlimited":
        return "unlimited"
    try:
        parsed = int(raw)
        if parsed > 0:
            return str(parsed)
    except ValueError:
        pass
    logger.warning(
        "Ignoring invalid CRAB_GUEST_SERVE_MAX_FRAME_BYTES=%r; using 'unlimited'",
        raw,
    )
    return "unlimited"


def resolve_guest_serve_max_output_bytes() -> int | str:
    """Return ``max_output_bytes`` sent on ``op='exec'`` frames.

    Defaults to ``'unlimited'`` so persistent exec matches ``runc exec`` stdout/stderr
    capture semantics; may be bounded via ``CRAB_GUEST_SERVE_MAX_OUTPUT_BYTES``.
    """
    raw = os.environ.get("CRAB_GUEST_SERVE_MAX_OUTPUT_BYTES", "").strip()
    if not raw or raw.lower() == "unlimited":
        return "unlimited"
    try:
        parsed = int(raw)
        if parsed > 0:
            return parsed
    except ValueError:
        pass
    logger.warning(
        "Ignoring invalid CRAB_GUEST_SERVE_MAX_OUTPUT_BYTES=%r; using 'unlimited'",
        raw,
    )
    return "unlimited"


def _read_proc_status_nspids_and_ppid(host_pid: int) -> tuple[list[int], int | None] | None:
    """Parse ``NSpid`` and ``PPid`` from ``/proc/<host_pid>/status``."""
    try:
        raw = Path(f"/proc/{host_pid}/status").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    nspids: list[int] | None = None
    ppid: int | None = None
    for line in raw.splitlines():
        if line.startswith("NSpid:"):
            parts = line.split(":", 1)[1].split()
            try:
                nspids = [int(item) for item in parts]
            except ValueError:
                return None
        elif line.startswith("PPid:"):
            val = line.split(":", 1)[1].strip()
            try:
                ppid = int(val)
            except ValueError:
                ppid = None
        if nspids is not None and ppid is not None:
            break
    if nspids is None:
        return None
    return nspids, ppid


def _proc_comm(host_pid: int) -> str:
    try:
        return Path(f"/proc/{host_pid}/comm").read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _read_pid_file(pid_file: Path | None) -> int | None:
    if pid_file is None:
        return None
    try:
        val = int(pid_file.read_text(encoding="utf-8").strip())
    except (FileNotFoundError, OSError, ValueError):
        return None
    return val if val > 0 else None


def _pid_is_live_non_zombie(pid: int) -> bool:
    if pid <= 0:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            raw = stat_path.read_text(encoding="utf-8", errors="replace")
            rparen = raw.rfind(")")
            if rparen >= 0:
                rest = raw[rparen + 1 :].lstrip()
                if rest and rest[0] == "Z":
                    return False
            return True
        except FileNotFoundError:
            return False
        except OSError:
            return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _reap_container_pid(pid: int, *, grace_s: float = 0.5) -> None:
    """Terminate and wait for an in-container host PID recorded by ``runc exec --pid-file``."""
    if not _pid_is_live_non_zombie(pid):
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except (ProcessLookupError, OSError):
        return
    deadline = time.monotonic() + max(0.05, grace_s)
    while time.monotonic() < deadline:
        if not _pid_is_live_non_zombie(pid):
            return
        time.sleep(0.02)
    try:
        os.kill(pid, signal.SIGKILL)
    except (ProcessLookupError, OSError):
        return
    kill_deadline = time.monotonic() + 1.0
    while time.monotonic() < kill_deadline:
        if not _pid_is_live_non_zombie(pid):
            return
        time.sleep(0.02)


def resolve_host_pid_for_ns_pid(
    parent_cgroup_path: Path,
    ns_pid: int,
    *,
    retries: int = 3,
    retry_delay_s: float = 0.002,
) -> int | None:
    """Resolve a container-namespace ``ns_pid`` to its host PID within ``parent_cgroup_path``.

    Scans ``<parent_cgroup_path>/cgroup.procs`` and matches ``/proc/<host_pid>/status``
    ``NSpid:`` columns. If multiple matches occur (e.g. a nested PID namespace inside
    the container), prefers the child whose parent in ``parent_cgroup_path`` is
    ``agenux-sandbox-agent`` (comm truncated to ``agenux-sandbox-`` by Linux 15-byte
    TASK_COMM_LEN), and otherwise the shallowest namespace nesting depth.
    """
    if ns_pid <= 0:
        return None
    procs_file = parent_cgroup_path / "cgroup.procs"
    for attempt in range(max(1, retries)):
        try:
            raw_pids = procs_file.read_text(encoding="utf-8")
        except OSError:
            raw_pids = ""
        cgroup_pids: list[int] = []
        for token in raw_pids.split():
            try:
                pid = int(token)
            except ValueError:
                continue
            if pid > 0:
                cgroup_pids.append(pid)
        cgroup_pid_set = set(cgroup_pids)

        matches: list[tuple[int, int, int | None]] = []
        for host_pid in cgroup_pids:
            parsed = _read_proc_status_nspids_and_ppid(host_pid)
            if parsed is None:
                continue
            nspids, ppid = parsed
            if len(nspids) >= 2 and nspids[-1] == ns_pid:
                matches.append((host_pid, len(nspids), ppid))

        if len(matches) == 1:
            return matches[0][0]
        if len(matches) > 1:
            agent_matches = [
                item
                for item in matches
                if item[2] in cgroup_pid_set
                and _proc_comm(int(item[2])).startswith("agenux-sandbox")
            ]
            if len(agent_matches) == 1:
                return agent_matches[0][0]
            matches.sort(key=lambda item: (item[1], item[0]))
            return matches[0][0]

        if attempt + 1 < max(1, retries):
            time.sleep(retry_delay_s)
    return None


@dataclass
class _PendingRequest:
    req_id: str
    done: threading.Event = field(default_factory=threading.Event)
    result: dict[str, Any] | None = None
    error: str | None = None
    on_pre_exec: Callable[[int], bool] | None = None
    pre_exec_seen: bool = False
    pre_exec_failed: bool = False
    pre_exec_error: Exception | None = None
    pre_exec_done: threading.Event = field(default_factory=threading.Event)
    cancelled: bool = False

    def __post_init__(self) -> None:
        self.pre_exec_done.set()


def _is_cacheable_unsupported(returncode: int | None, stderr_text: str) -> bool:
    lower = stderr_text.lower()
    if any(frag in lower for frag in _TRANSIENT_CONTAINER_ERROR_FRAGMENTS):
        return False
    if returncode in (126, 127, 2):
        return True
    if any(frag in lower for frag in _UNSUPPORTED_BINARY_FRAGMENTS):
        return True
    return False


def _write_all(stream: Any, payload: bytes) -> None:
    """Write ``payload`` completely to ``stream`` and flush, handling partial raw writes."""
    view = memoryview(payload)
    total = 0
    while total < len(view):
        written = stream.write(view[total:])
        if written is None:
            # BufferedIOBase/custom mocks may return None or full length.
            break
        if written <= 0:
            raise OSError("short write (0 bytes) to guest-serve stdin")
        total += written
    stream.flush()


class PersistentGuestAgentSession:
    """Single full-duplex stdio NDJSON connection to ``agenux-sandbox-agent guest-serve``."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        sandbox_id: str = "",
        agent_bin: str = DEFAULT_GUEST_AGENT_BIN,
        pid_file: Path | None = None,
        handshake_timeout_s: float = DEFAULT_HANDSHAKE_TIMEOUT_S,
    ) -> None:
        self._command = list(command)
        self._sandbox_id = sandbox_id
        self._agent_bin = agent_bin
        self._pid_file = pid_file
        self._handshake_timeout_s = float(handshake_timeout_s)
        self._proc: subprocess.Popen[bytes] | None = None
        self._state_lock = threading.Lock()
        self._next_id = 0
        self._pending: dict[str, _PendingRequest] = {}
        self._closed = False
        self._close_reason = "not started"
        self._ready_event = threading.Event()
        self._ready_ok = False
        self._ready_error: str | None = None
        self._capabilities: frozenset[str] = frozenset()
        self._stderr_chunks: deque[bytes] = deque()
        self._stderr_bytes = 0
        self._stderr_lock = threading.Lock()
        # Dedicated writer queue decouples `_reader_thread` and `shutdown()` from
        # blocking `stdin.write()` syscalls, preventing 4-way AB-BA pipe deadlocks.
        self._write_queue: queue.Queue[bytes | None] = queue.Queue()
        self._writer_thread: threading.Thread | None = None
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None

    @property
    def capabilities(self) -> frozenset[str]:
        return self._capabilities

    @property
    def agent_bin(self) -> str:
        return self._agent_bin

    @property
    def pid(self) -> int | None:
        proc = self._proc
        return None if proc is None else proc.pid

    def is_alive(self) -> bool:
        proc = self._proc
        if proc is None:
            return False
        with self._state_lock:
            if self._closed or not self._ready_ok:
                return False
        return proc.poll() is None

    def _stderr_text(self) -> str:
        with self._stderr_lock:
            data = b"".join(self._stderr_chunks)
        return data.decode("utf-8", errors="replace").strip()

    def _unlink_pid_file(self) -> None:
        if self._pid_file is None:
            return
        try:
            self._pid_file.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass

    def start(self) -> None:
        """Spawn the worker subprocess and wait for its ``ready`` banner."""
        try:
            # Use buffered stdio (`bufsize=-1`) so stdout reads do not issue 1-byte
            # syscalls on multi-megabyte file replies and stdin writes flush cleanly.
            proc = subprocess.Popen(
                self._command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=-1,
            )
        except OSError as exc:
            self._unlink_pid_file()
            raise GuestAgentUnsupportedError(
                f"failed to spawn persistent guest-serve worker ({self._agent_bin}): {exc}",
                cacheable=True,
            ) from exc
        self._proc = proc

        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            args=(proc.stderr,),
            name=f"crab-guest-stderr-{self._sandbox_id[:12]}",
            daemon=True,
        )
        self._stderr_thread.start()

        self._writer_thread = threading.Thread(
            target=self._write_stdin_loop,
            args=(proc.stdin,),
            name=f"crab-guest-stdin-{self._sandbox_id[:12]}",
            daemon=True,
        )
        self._writer_thread.start()

        self._reader_thread = threading.Thread(
            target=self._read_stdout_loop,
            args=(proc.stdout,),
            name=f"crab-guest-stdout-{self._sandbox_id[:12]}",
            daemon=True,
        )
        self._reader_thread.start()

        ready = self._ready_event.wait(timeout=self._handshake_timeout_s)
        if not ready or not self._ready_ok:
            rc = proc.poll()
            if rc is None and ready:
                # Stdout closed early on startup error; allow process a brief grace
                # window to exit cleanly so we observe its true exit code (2/127)
                # and flushed stderr before force-terminating.
                try:
                    rc = proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    rc = proc.poll()
            if rc is None:
                self._force_terminate_proc(proc)
                rc = proc.poll()
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=0.5)
            stderr_text = self._stderr_text()
            reason = self._ready_error or (
                f"timed out after {self._handshake_timeout_s:.1f}s waiting for guest-serve ready banner"
                if not ready
                else "guest-serve exited before ready banner"
            )
            cacheable = _is_cacheable_unsupported(rc, stderr_text)
            if not ready:
                cacheable = False
            detail = f"{reason} (rc={rc})"
            if stderr_text:
                detail = f"{detail}: {stderr_text}"
            self.shutdown(timeout_s=0.5)
            raise GuestAgentUnsupportedError(detail, cacheable=cacheable)

    def _drain_stderr(self, stream: Any) -> None:
        if stream is None:
            return
        try:
            while True:
                chunk = stream.read(4096)
                if not chunk or not isinstance(chunk, (bytes, bytearray)):
                    break
                with self._stderr_lock:
                    self._stderr_chunks.append(bytes(chunk))
                    self._stderr_bytes += len(chunk)
                    while self._stderr_bytes > _MAX_STDERR_TAIL_BYTES and self._stderr_chunks:
                        removed = self._stderr_chunks.popleft()
                        self._stderr_bytes -= len(removed)
        except OSError:
            pass
        finally:
            try:
                stream.close()
            except OSError:
                pass

    def _write_stdin_loop(self, stream: Any) -> None:
        if stream is None:
            return
        try:
            while True:
                item = self._write_queue.get()
                if item is None:
                    break
                try:
                    _write_all(stream, item)
                except OSError as exc:
                    self._finish_closed(f"guest-serve stdin write failed: {exc}")
                    break
        finally:
            try:
                stream.close()
            except OSError:
                pass

    def _read_stdout_loop(self, stream: Any) -> None:
        if stream is None:
            self._finish_closed("guest-serve stdout missing")
            return
        try:
            first_line = stream.readline()
            if not first_line or not isinstance(first_line, (bytes, bytearray)):
                self._ready_error = "guest-serve closed stdout before ready banner"
                self._ready_event.set()
                self._finish_closed(self._ready_error)
                return
            try:
                banner = json.loads(bytes(first_line).decode("utf-8", errors="replace"))
            except json.JSONDecodeError as exc:
                self._ready_error = f"invalid guest-serve ready banner: {exc}"
                self._ready_event.set()
                self._finish_closed(self._ready_error)
                return
            if (
                not isinstance(banner, dict)
                or banner.get("kind") != "ready"
                or banner.get("protocol") != 1
            ):
                self._ready_error = f"unexpected guest-serve ready banner: {banner!r}"
                self._ready_event.set()
                self._finish_closed(self._ready_error)
                return
            raw_caps = banner.get("capabilities")
            if isinstance(raw_caps, list):
                self._capabilities = frozenset(str(item) for item in raw_caps)
            self._ready_ok = True
            self._ready_event.set()

            while True:
                raw_line = stream.readline()
                if not raw_line or not isinstance(raw_line, (bytes, bytearray)):
                    break
                stripped = bytes(raw_line).strip()
                if not stripped:
                    continue
                try:
                    msg = json.loads(stripped.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    logger.warning(
                        "Ignoring malformed JSON line from guest-serve sandbox=%s",
                        self._sandbox_id,
                    )
                    continue
                if not isinstance(msg, dict):
                    continue
                self._handle_message(msg)
        except OSError as exc:
            if not self._ready_event.is_set():
                self._ready_error = f"guest-serve stdout error: {exc}"
                self._ready_event.set()
            self._finish_closed(f"guest-serve stdout read failed: {exc}")
            return
        finally:
            try:
                stream.close()
            except OSError:
                pass
        self._finish_closed("guest-serve worker exited")

    def _run_pre_exec_callback(self, pending: _PendingRequest, ns_pid: int) -> None:
        try:
            proceed = False
            if pending.on_pre_exec is not None and ns_pid > 0:
                try:
                    proceed = bool(pending.on_pre_exec(ns_pid))
                except Exception as exc:
                    pending.pre_exec_error = exc
                    proceed = False
            with self._state_lock:
                # Re-check cancellation AFTER on_pre_exec finishes so a timeout that
                # occurred mid-enrollment never releases execve post-timeout.
                should_go = proceed and not pending.cancelled and not self._closed
                if not should_go:
                    pending.pre_exec_failed = True
            if should_go:
                if not self._enqueue_frame_best_effort({"id": pending.req_id, "op": "exec_go"}):
                    with self._state_lock:
                        pending.pre_exec_failed = True
            else:
                self._enqueue_frame_best_effort({"id": pending.req_id, "op": "exec_abort"})
        finally:
            pending.pre_exec_done.set()

    def _handle_message(self, msg: dict[str, Any]) -> None:
        kind = msg.get("kind")
        raw_id = msg.get("id")
        req_id = "" if raw_id is None else str(raw_id)

        if kind == "event" and msg.get("event") == "pre_exec":
            with self._state_lock:
                pending = self._pending.get(req_id)
                is_cancelled = pending is None or pending.cancelled or self._closed
                if not is_cancelled and pending is not None:
                    pending.pre_exec_seen = True
                    pending.pre_exec_done.clear()
            if is_cancelled or pending is None:
                self._enqueue_frame_best_effort({"id": req_id, "op": "exec_abort"})
                return
            raw_ns_pid = msg.get("ns_pid")
            ns_pid = int(raw_ns_pid) if isinstance(raw_ns_pid, int) else 0
            # Offload on_pre_exec + exec_go/exec_abort so `_reader_thread` never blocks.
            threading.Thread(
                target=self._run_pre_exec_callback,
                args=(pending, ns_pid),
                name=f"crab-guest-preexec-{req_id}",
                daemon=True,
            ).start()
            return

        if kind == "result":
            if raw_id is None and msg.get("ok") is False:
                # Unattributed protocol error (e.g. `frame_too_large` / `invalid_json`):
                # fail-close the session so pending callers never hang indefinitely.
                err_code = str(msg.get("error") or "protocol_error")
                self._finish_closed(f"guest-serve unattributed protocol error: {err_code}")
                return
            with self._state_lock:
                pending = self._pending.pop(req_id, None)
            if pending is not None:
                pending.result = msg
                pending.done.set()

    def _finish_closed(self, reason: str) -> None:
        with self._state_lock:
            self._closed = True
            self._close_reason = reason
            pending_items = list(self._pending.values())
            self._pending.clear()
        for pending in pending_items:
            if pending.error is None:
                pending.error = reason
            pending.done.set()

    def _allocate_pending(
        self,
        *,
        on_pre_exec: Callable[[int], bool] | None = None,
    ) -> _PendingRequest:
        with self._state_lock:
            if self._closed or not self._ready_ok:
                raise GuestAgentTransportError(
                    f"guest-serve worker is not open: {self._close_reason}"
                )
            self._next_id += 1
            req_id = f"r{self._next_id}"
            pending = _PendingRequest(req_id=req_id, on_pre_exec=on_pre_exec)
            self._pending[req_id] = pending
            return pending

    def _encode_frame(self, payload: dict[str, Any]) -> bytes:
        try:
            text = json.dumps(payload, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid JSON payload for guest-serve: {exc}") from exc
        return text.encode("utf-8") + b"\n"

    def _enqueue_frame(self, payload: dict[str, Any]) -> None:
        encoded = self._encode_frame(payload)
        with self._state_lock:
            if self._closed or not self._ready_ok:
                raise GuestAgentTransportError(
                    f"guest-serve worker is not open: {self._close_reason}"
                )
        self._write_queue.put(encoded)

    def _enqueue_frame_best_effort(self, payload: dict[str, Any]) -> bool:
        try:
            encoded = self._encode_frame(payload)
        except ValueError:
            return False
        self._write_queue.put(encoded)
        return True

    def ping(self, *, timeout_s: float = 2.0) -> bool:
        pending = self._allocate_pending()
        try:
            self._enqueue_frame({"id": pending.req_id, "op": "ping"})
        except BaseException:
            with self._state_lock:
                self._pending.pop(pending.req_id, None)
            raise
        if not pending.done.wait(timeout=timeout_s):
            with self._state_lock:
                self._pending.pop(pending.req_id, None)
            return False
        return bool(pending.result and pending.result.get("ok") and pending.result.get("pong"))

    def call_guest(
        self,
        request: dict[str, Any],
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Execute a single ``guest_ops`` request in-process inside ``guest-serve``."""
        # Validate JSON strictness (reject NaN/Infinity) before allocating pending state.
        pending = self._allocate_pending()
        try:
            self._enqueue_frame({"id": pending.req_id, "op": "guest", "request": request})
        except BaseException:
            with self._state_lock:
                self._pending.pop(pending.req_id, None)
            raise
        if not pending.done.wait(timeout=timeout_s):
            with self._state_lock:
                self._pending.pop(pending.req_id, None)
            raise GuestAgentTimeoutError(
                f"guest-serve guest op timed out after {timeout_s}s",
                req_id=pending.req_id,
                pending=pending,
            )
        if pending.error is not None:
            raise GuestAgentTransportError(pending.error)
        result = pending.result or {}
        if not result.get("ok"):
            err_code = str(result.get("error") or "rejected")
            raise GuestAgentRejectedError(
                err_code,
                f"guest-serve rejected guest request: {err_code}",
            )
        reply = result.get("reply")
        if not isinstance(reply, dict):
            raise GuestAgentTransportError(f"guest-serve returned malformed reply: {result!r}")
        return reply

    def call_exec(
        self,
        argv: Sequence[str],
        *,
        cwd: str | None = None,
        env: dict[str, object] | None = None,
        capture_output: bool = True,
        wait_for_cgroup: bool = False,
        on_pre_exec: Callable[[int], bool] | None = None,
        max_output_bytes: int | str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Execute a command via ``guest-serve`` ``op='exec'``."""
        if wait_for_cgroup and "pre_exec_cgroup" not in self._capabilities:
            raise GuestAgentPreExecFallbackError(
                "guest-serve worker does not advertise pre_exec_cgroup capability"
            )
        if timeout_s is not None and timeout_s <= 0:
            dummy = _PendingRequest(req_id="")
            raise GuestAgentTimeoutError(
                f"exec timed out immediately (timeout_s={timeout_s})",
                req_id="",
                pending=dummy,
            )
        pending = self._allocate_pending(on_pre_exec=on_pre_exec if wait_for_cgroup else None)
        frame: dict[str, Any] = {
            "id": pending.req_id,
            "op": "exec",
            "argv": [str(arg) for arg in argv],
            "capture_output": bool(capture_output),
            "wait_for_cgroup": bool(wait_for_cgroup),
            "max_output_bytes": (
                resolve_guest_serve_max_output_bytes()
                if max_output_bytes is None
                else max_output_bytes
            ),
        }
        if cwd:
            frame["cwd"] = str(cwd)
        if env:
            frame["env"] = {str(k): str(v) for k, v in env.items()}
        try:
            self._enqueue_frame(frame)
        except BaseException:
            with self._state_lock:
                self._pending.pop(pending.req_id, None)
            raise

        if not pending.done.wait(timeout=timeout_s):
            # Mark cancelled under lock and wait for any in-flight `on_pre_exec` callback
            # to settle (sending `exec_abort`) BEFORE caller tears down cgroup artifacts.
            with self._state_lock:
                pending.cancelled = True
            pending.pre_exec_done.wait(timeout=2.0)
            raise GuestAgentTimeoutError(
                f"guest-serve exec timed out after {timeout_s}s",
                req_id=pending.req_id,
                pending=pending,
            )
        if pending.pre_exec_failed:
            detail = (
                f"pre_exec cgroup enrollment failed: {pending.pre_exec_error}"
                if pending.pre_exec_error is not None
                else "pre_exec cgroup enrollment returned False"
            )
            raise GuestAgentPreExecFallbackError(detail)
        if pending.error is not None:
            raise GuestAgentTransportError(pending.error)
        result = pending.result or {}
        if not result.get("ok"):
            err_code = str(result.get("error") or "rejected")
            raise GuestAgentRejectedError(
                err_code,
                f"guest-serve exec rejected: {err_code}",
            )
        return result

    def cancel_and_collect_exec(
        self,
        req_id: str,
        pending: _PendingRequest,
        *,
        wait_s: float = 2.0,
    ) -> tuple[str, str, bool]:
        """Cancel an in-flight ``exec`` by id and collect any partial stdout/stderr.

        Returns ``(stdout, stderr, completed_cleanly)``. If ``completed_cleanly`` is
        False, the caller should recycle the session.
        """
        if req_id:
            self._enqueue_frame_best_effort(
                {"id": f"cancel-{req_id}", "op": "cancel", "target_id": req_id}
            )
        finished = pending.done.wait(timeout=max(0.0, float(wait_s)))
        with self._state_lock:
            self._pending.pop(req_id, None)
        if finished and isinstance(pending.result, dict):
            return (
                str(pending.result.get("stdout") or ""),
                str(pending.result.get("stderr") or ""),
                True,
            )
        return "", "", False

    def _force_terminate_proc(self, proc: subprocess.Popen[bytes]) -> None:
        # Reap the in-container guest-serve PID first (recorded by `runc exec --pid-file`),
        # because SIGKILL on the host `runc exec` client alone can leave the double-forked
        # container process alive during a subsequent CRIU checkpoint.
        container_pid = _read_pid_file(self._pid_file)
        if container_pid is not None and container_pid != proc.pid:
            _reap_container_pid(container_pid, grace_s=0.3)
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            except Exception:
                pass
        if container_pid is not None and container_pid != proc.pid:
            _reap_container_pid(container_pid, grace_s=0.2)

    def shutdown(self, *, timeout_s: float = DEFAULT_SHUTDOWN_TIMEOUT_S) -> None:
        """Gracefully shut down the persistent worker and guarantee both host and container PIDs exit."""
        proc = self._proc
        if proc is None:
            self._unlink_pid_file()
            return
        with self._state_lock:
            already_closed = self._closed
            self._closed = True
            self._close_reason = "shutdown"
        if not already_closed and proc.poll() is None:
            self._enqueue_frame_best_effort({"id": "shutdown", "op": "shutdown"})
        # Signal `_writer_thread` to close stdin without ever blocking on a write lock.
        self._write_queue.put(None)

        if proc.poll() is None:
            try:
                proc.wait(timeout=max(0.05, float(timeout_s)))
            except subprocess.TimeoutExpired:
                self._force_terminate_proc(proc)
        # Verify the recorded in-container PID is also gone before returning to CRIU.
        container_pid = _read_pid_file(self._pid_file)
        if container_pid is not None and container_pid != proc.pid:
            deadline = time.monotonic() + 0.5
            while _pid_is_live_non_zombie(container_pid) and time.monotonic() < deadline:
                time.sleep(0.01)
            if _pid_is_live_non_zombie(container_pid):
                _reap_container_pid(container_pid, grace_s=0.3)

        if self._writer_thread is not None and self._writer_thread.is_alive():
            self._writer_thread.join(timeout=0.5)
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=0.5)
        if self._stderr_thread is not None and self._stderr_thread.is_alive():
            self._stderr_thread.join(timeout=0.2)
        self._finish_closed("shutdown")
        self._unlink_pid_file()


class PersistentGuestAgentPool:
    """Thread-safe pool enforcing at most one live persistent worker per sandbox."""

    def __init__(
        self,
        *,
        enabled: bool,
        explicitly_enabled: bool = False,
        command_builder: Callable[[SandboxId, str, Path | None], Sequence[str]],
        pid_file_builder: Callable[[SandboxId], Path | None] | None = None,
        handshake_timeout_s: float = DEFAULT_HANDSHAKE_TIMEOUT_S,
        shutdown_timeout_s: float = DEFAULT_SHUTDOWN_TIMEOUT_S,
    ) -> None:
        self._enabled = bool(enabled)
        self._explicitly_enabled = bool(explicitly_enabled)
        self._command_builder = command_builder
        self._pid_file_builder = pid_file_builder
        self._handshake_timeout_s = float(handshake_timeout_s)
        self._shutdown_timeout_s = float(shutdown_timeout_s)
        self._lock = threading.Lock()
        self._quiesce_cond = threading.Condition(self._lock)
        # Refcounted per-sandbox locks: `{sandbox_id: [Lock, refcount]}`.
        # Deleted only when refcount drops to 0 so concurrent holders never split locks.
        self._sandbox_lock_entries: dict[SandboxId, list[Any]] = {}
        self._quiescing: dict[SandboxId, int] = {}
        # At most one live worker per sandbox_id.
        self._sessions: dict[SandboxId, PersistentGuestAgentSession] = {}
        self._preferred_agent: dict[SandboxId, str] = {}
        self._unsupported: dict[SandboxId, set[str]] = {}

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def explicitly_enabled(self) -> bool:
        return self._explicitly_enabled

    def preferred_agent_for(self, sandbox_id: SandboxId) -> str:
        with self._lock:
            return self._preferred_agent.get(sandbox_id, DEFAULT_GUEST_AGENT_BIN)

    def has_live_session(self, sandbox_id: SandboxId, agent_bin: str | None = None) -> bool:
        resolved = (
            validate_guest_agent_bin(agent_bin)
            if agent_bin is not None
            else self.preferred_agent_for(sandbox_id)
        )
        with self._lock:
            existing = self._sessions.get(sandbox_id)
        return existing is not None and existing.agent_bin == resolved and existing.is_alive()

    @contextmanager
    def _sandbox_guard(self, sandbox_id: SandboxId) -> Iterator[None]:
        with self._lock:
            entry = self._sandbox_lock_entries.get(sandbox_id)
            if entry is None:
                entry = [threading.Lock(), 0]
                self._sandbox_lock_entries[sandbox_id] = entry
            entry[1] += 1
            lock: threading.Lock = entry[0]
        lock.acquire()
        try:
            yield
        finally:
            lock.release()
            with self._lock:
                cur = self._sandbox_lock_entries.get(sandbox_id)
                if cur is entry:
                    cur[1] -= 1
                    if cur[1] <= 0:
                        self._sandbox_lock_entries.pop(sandbox_id, None)

    def _wait_not_quiescing_locked(
        self,
        sandbox_id: SandboxId,
        *,
        timeout_s: float = DEFAULT_QUIESCE_WAIT_TIMEOUT_S,
    ) -> None:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while self._quiescing.get(sandbox_id, 0) > 0:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise GuestAgentUnsupportedError(
                    f"sandbox {sandbox_id} remained quiesced for lifecycle transition",
                    cacheable=False,
                )
            self._quiesce_cond.wait(timeout=remaining)

    def get_or_start(
        self,
        sandbox_id: SandboxId,
        *,
        agent_bin: str | None = None,
    ) -> PersistentGuestAgentSession:
        if not self._enabled:
            raise GuestAgentUnsupportedError(
                "persistent guest-serve pool is disabled",
                cacheable=False,
                disabled=True,
            )
        resolved_agent = (
            validate_guest_agent_bin(agent_bin)
            if agent_bin is not None
            else self.preferred_agent_for(sandbox_id)
        )

        with self._lock:
            self._wait_not_quiescing_locked(sandbox_id)
            existing = self._sessions.get(sandbox_id)
            if existing is not None and existing.agent_bin == resolved_agent and existing.is_alive():
                return existing
            if resolved_agent in self._unsupported.get(sandbox_id, ()):
                raise GuestAgentUnsupportedError(
                    f"sandbox {sandbox_id} image does not support '{resolved_agent} guest-serve'",
                    cacheable=True,
                )

        with self._sandbox_guard(sandbox_id):
            stale_to_close: PersistentGuestAgentSession | None = None
            with self._lock:
                self._wait_not_quiescing_locked(sandbox_id)
                existing = self._sessions.get(sandbox_id)
                if existing is not None and existing.agent_bin == resolved_agent and existing.is_alive():
                    return existing
                if resolved_agent in self._unsupported.get(sandbox_id, ()):
                    raise GuestAgentUnsupportedError(
                        f"sandbox {sandbox_id} image does not support '{resolved_agent} guest-serve'",
                        cacheable=True,
                    )
                if existing is not None:
                    # Enforce at most one live worker per sandbox.
                    stale_to_close = self._sessions.pop(sandbox_id, None)
            if stale_to_close is not None:
                stale_to_close.shutdown(timeout_s=0.5)

            pid_file = self._pid_file_builder(sandbox_id) if self._pid_file_builder is not None else None
            cmd = list(self._command_builder(sandbox_id, resolved_agent, pid_file))
            session = PersistentGuestAgentSession(
                cmd,
                sandbox_id=str(sandbox_id),
                agent_bin=resolved_agent,
                pid_file=pid_file,
                handshake_timeout_s=self._handshake_timeout_s,
            )
            try:
                session.start()
            except GuestAgentUnsupportedError as exc:
                if exc.cacheable:
                    with self._lock:
                        bucket = self._unsupported.setdefault(sandbox_id, set())
                        if len(bucket) < _MAX_UNSUPPORTED_PER_SANDBOX:
                            bucket.add(resolved_agent)
                raise
            with self._lock:
                # Re-check if a lifecycle fence entered while `session.start()` ran.
                if self._quiescing.get(sandbox_id, 0) > 0:
                    pass
                else:
                    self._sessions[sandbox_id] = session
                    self._preferred_agent[sandbox_id] = resolved_agent
                    logger.debug(
                        "Started persistent guest-serve worker sandbox=%s agent=%s host_pid=%s caps=%s",
                        sandbox_id,
                        resolved_agent,
                        session.pid,
                        sorted(session.capabilities),
                    )
                    return session
            # Lifecycle fence started concurrently; tear down immediately without caching.
            session.shutdown(timeout_s=0.5)
            raise GuestAgentUnsupportedError(
                f"sandbox {sandbox_id} entered lifecycle quiesce during worker startup",
                cacheable=False,
            )

    def discard_session(
        self,
        sandbox_id: SandboxId,
        session: PersistentGuestAgentSession,
    ) -> None:
        """Drop and synchronously shut down one unhealthy session under the sandbox guard."""
        with self._sandbox_guard(sandbox_id):
            removed = False
            with self._lock:
                if self._sessions.get(sandbox_id) is session:
                    self._sessions.pop(sandbox_id, None)
                    removed = True
            if removed:
                session.shutdown(timeout_s=0.5)

    def quiesce(
        self,
        sandbox_id: SandboxId,
        *,
        clear_unsupported: bool = False,
    ) -> int:
        """Synchronously shut down any persistent worker for ``sandbox_id``."""
        with self._sandbox_guard(sandbox_id):
            with self._lock:
                session = self._sessions.pop(sandbox_id, None)
                if clear_unsupported:
                    self._unsupported.pop(sandbox_id, None)
                    self._preferred_agent.pop(sandbox_id, None)
            if session is None:
                return 0
            try:
                session.shutdown(timeout_s=self._shutdown_timeout_s)
            except Exception:
                logger.exception(
                    "Failed shutting down persistent guest-serve worker sandbox=%s",
                    sandbox_id,
                )
            return 1

    @contextmanager
    def quiesce_scope(
        self,
        sandbox_id: SandboxId,
        *,
        clear_unsupported: bool = False,
    ) -> Iterator[int]:
        """Fence ``sandbox_id`` against new worker spawns across a lifecycle/CRIU operation."""
        with self._lock:
            self._quiescing[sandbox_id] = self._quiescing.get(sandbox_id, 0) + 1
        try:
            count = self.quiesce(sandbox_id, clear_unsupported=clear_unsupported)
            yield count
        finally:
            with self._lock:
                remaining = self._quiescing.get(sandbox_id, 1) - 1
                if remaining <= 0:
                    self._quiescing.pop(sandbox_id, None)
                else:
                    self._quiescing[sandbox_id] = remaining
                self._quiesce_cond.notify_all()

    def quiesce_all(self) -> int:
        """Synchronously shut down all persistent workers across all sandboxes."""
        with self._lock:
            sandbox_ids = list(self._sessions.keys())
        total = 0
        for sandbox_id in sandbox_ids:
            total += self.quiesce(sandbox_id, clear_unsupported=True)
        return total
