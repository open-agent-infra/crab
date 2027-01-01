"""Unit and integration tests for Crab's persistent in-container guest-serve pool."""
from __future__ import annotations

import base64
import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from crab.daemon.server import DaemonServer, _build_handler as _build_daemon_handler
from crab.daemon.transport import DaemonClient
from crab.errors import SandboxExecTimeout
from crab.gateway.server import GatewayServer, _ACTIVITY_SUBPATHS, _PASSTHROUGH_SANDBOX_ROUTES
from crab.ids import CheckpointId, SandboxId
from crab.models import SandboxDescription
from crab.runtime.base import CommandResult, CommandRunner
from crab.runtime.guest_agent import (
    GuestAgentPreExecFallbackError,
    GuestAgentRejectedError,
    GuestAgentTimeoutError,
    GuestAgentTransportError,
    GuestAgentUnsupportedError,
    PersistentGuestAgentPool,
    PersistentGuestAgentSession,
    resolve_host_pid_for_ns_pid,
    validate_guest_agent_bin,
)
from crab.runtime.runc import RuncRuntime, RuncRuntimeOptions, RuncRuntimePaths

# Standalone pure-Python protocol-v1 mock worker so CI tests run without needing
# a compiled Rust binary on GitHub runners.
_MOCK_GUEST_SERVE_SCRIPT = r"""
import json, os, signal, subprocess, sys, threading

mode = sys.argv[1] if len(sys.argv) > 1 else "normal"
if mode == "unsupported":
    sys.stderr.write("agenux-sandbox-agent: unknown command 'guest-serve'\n")
    sys.stderr.flush()
    sys.exit(2)
if mode == "transient_stopped":
    sys.stderr.write("time=... level=error msg=\"container not running\"\n")
    sys.stderr.flush()
    sys.exit(1)

write_lock = threading.Lock()
active = {}
active_lock = threading.Lock()

def emit(obj):
    line = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
    with write_lock:
        sys.stdout.buffer.write(line)
        sys.stdout.buffer.flush()

emit({
    "kind": "ready",
    "protocol": 1,
    "capabilities": ["guest", "exec", "pre_exec_cgroup", "cancel", "shutdown"],
})

def run_exec(req_id, msg):
    argv = msg["argv"]
    cwd = msg.get("cwd")
    env = dict(os.environ)
    if isinstance(msg.get("env"), dict):
        for k, v in msg["env"].items():
            env[str(k)] = str(v)
    wait_cg = bool(msg.get("wait_for_cgroup", False))
    gate = threading.Event()
    state = {"go": not wait_cg, "proc": None, "cancelled": False}
    with active_lock:
        active[req_id] = (gate, state)
    try:
        if wait_cg:
            emit({"id": req_id, "kind": "event", "event": "pre_exec", "ns_pid": 4242})
            gate.wait(timeout=10.0)
            if not state["go"]:
                emit({
                    "id": req_id,
                    "kind": "result",
                    "ok": True,
                    "returncode": 125,
                    "stdout": "",
                    "stderr": "aborted in pre_exec",
                })
                return
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        with active_lock:
            state["proc"] = proc
            already_cancelled = state["cancelled"]
        if already_cancelled:
            proc.kill()
        out, err = proc.communicate()
        emit({
            "id": req_id,
            "kind": "result",
            "ok": True,
            "returncode": proc.returncode,
            "stdout": out,
            "stderr": err,
        })
    finally:
        with active_lock:
            active.pop(req_id, None)

for raw in sys.stdin.buffer:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line.decode("utf-8"))
    req_id = msg.get("id")
    op = msg.get("op")
    if op == "ping":
        emit({"id": req_id, "kind": "result", "ok": True, "pong": True})
    elif op == "shutdown":
        with active_lock:
            items = list(active.values())
        for gate, st in items:
            st["cancelled"] = True
            st["go"] = False
            gate.set()
            if st["proc"] is not None:
                try:
                    st["proc"].kill()
                except Exception:
                    pass
        emit({"id": req_id, "kind": "result", "ok": True})
        break
    elif op == "guest":
        req = msg.get("request") or {}
        if req.get("op") == "crash_worker":
            os._exit(99)
        if req.get("op") == "reject_busy":
            emit({"id": req_id, "kind": "result", "ok": False, "error": "concurrency_limit_exceeded"})
            continue
        if req.get("op") == "null_id_error":
            emit({"id": None, "kind": "result", "ok": False, "error": "frame_too_large"})
            continue
        emit({
            "id": req_id,
            "kind": "result",
            "ok": True,
            "reply": {
                "echo_op": req.get("op"),
                "worker_pid": os.getpid(),
                "payload_len": len(str(req.get("content", ""))),
                "echo": req.get("echo", ""),
            },
        })
    elif op == "exec":
        threading.Thread(target=run_exec, args=(str(req_id), msg), daemon=True).start()
    elif op == "exec_go":
        tid = str(msg.get("target_id", req_id))
        with active_lock:
            item = active.get(tid)
        if item:
            item[1]["go"] = True
            item[0].set()
    elif op == "exec_abort":
        tid = str(msg.get("target_id", req_id))
        with active_lock:
            item = active.get(tid)
        if item:
            item[1]["go"] = False
            item[0].set()
    elif op == "cancel":
        tid = str(msg.get("target_id", req_id))
        with active_lock:
            item = active.get(tid)
        found = False
        if item:
            found = True
            item[1]["cancelled"] = True
            item[1]["go"] = False
            item[0].set()
            if item[1]["proc"] is not None:
                try:
                    item[1]["proc"].kill()
                except Exception:
                    pass
        emit({"id": req_id, "kind": "result", "ok": True, "cancelled": found})
"""


class _RecordingCommandRunner(CommandRunner):
    """Fake CommandRunner recording lifecycle commands for RuncRuntime tests."""

    def __init__(self) -> None:
        self.commands: list[list[str]] = []

    def run(
        self,
        command: list[str],
        *,
        cwd: Path | None = None,
        timeout_seconds: float | None = None,
    ) -> CommandResult:
        _ = (cwd, timeout_seconds)
        self.commands.append(list(command))
        return CommandResult(command=tuple(command), returncode=0, stdout="", stderr="")


def _find_real_agenux_sandbox_agent() -> Path | None:
    env_bin = os.environ.get("AGENUX_SANDBOX_AGENT", "").strip()
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    sibling = Path(__file__).resolve().parents[2] / "Agenux" / "agenux" / "target" / "debug" / "agenux-sandbox-agent"
    if sibling.is_file():
        return sibling
    return None


class PersistentGuestAgentUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.worker_script = self.tmp_dir / "mock_guest_serve.py"
        self.worker_script.write_text(_MOCK_GUEST_SERVE_SCRIPT, encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_pool(self, mode: str = "normal") -> tuple[PersistentGuestAgentPool, list[tuple[str, str]]]:
        spawns: list[tuple[str, str]] = []

        def builder(sid: SandboxId, agent: str, _pid_file: Path | None) -> list[str]:
            spawns.append((str(sid), agent))
            return [sys.executable, str(self.worker_script), mode]

        pool = PersistentGuestAgentPool(enabled=True, command_builder=builder)
        return pool, spawns

    def test_pool_reuses_single_worker_and_quiesces_cleanly(self) -> None:
        pool, spawns = self._make_pool("normal")
        sid = SandboxId("sbx-reuse-1")
        try:
            s1 = pool.get_or_start(sid)
            r1 = s1.call_guest({"op": "read", "content": "a" * 100_000})
            s2 = pool.get_or_start(sid)
            r2 = s2.call_guest({"op": "stat", "content": "b" * 10})
            self.assertIs(s1, s2)
            self.assertEqual(len(spawns), 1)
            self.assertEqual(r1["worker_pid"], r2["worker_pid"])
            self.assertEqual(r1["payload_len"], 100_000)
            self.assertTrue(s1.ping())

            # Quiesce stops the worker synchronously; next call spawns a fresh worker.
            stopped = pool.quiesce(sid)
            self.assertEqual(stopped, 1)
            self.assertFalse(s1.is_alive())

            s3 = pool.get_or_start(sid)
            r3 = s3.call_guest({"op": "stat"})
            self.assertEqual(len(spawns), 2)
            self.assertNotEqual(r1["worker_pid"], r3["worker_pid"])
        finally:
            pool.quiesce_all()

    def test_negative_cache_only_caches_permanent_unsupported(self) -> None:
        pool, spawns = self._make_pool("unsupported")
        sid = SandboxId("sbx-unsup-1")
        with self.assertRaises(GuestAgentUnsupportedError):
            pool.get_or_start(sid)
        with self.assertRaises(GuestAgentUnsupportedError):
            pool.get_or_start(sid)
        # Cached after first probe!
        self.assertEqual(len(spawns), 1)

        # clear_unsupported resets the negative cache (e.g. after restore/delete).
        pool.quiesce(sid, clear_unsupported=True)
        with self.assertRaises(GuestAgentUnsupportedError):
            pool.get_or_start(sid)
        self.assertEqual(len(spawns), 2)

        # Transient container-not-running errors MUST NOT be permanently cached.
        pool_transient, spawns_transient = self._make_pool("transient_stopped")
        with self.assertRaises(GuestAgentUnsupportedError):
            pool_transient.get_or_start(sid)
        with self.assertRaises(GuestAgentUnsupportedError):
            pool_transient.get_or_start(sid)
        self.assertEqual(len(spawns_transient), 2)

    def test_pre_exec_go_and_abort_zero_effect(self) -> None:
        pool, _ = self._make_pool("normal")
        sid = SandboxId("sbx-preexec-1")
        marker = self.tmp_dir / "should_not_exist.txt"
        seen_ns_pids: list[int] = []
        try:
            session = pool.get_or_start(sid)

            def allow(ns_pid: int) -> bool:
                seen_ns_pids.append(ns_pid)
                return True

            res = session.call_exec(
                [sys.executable, "-c", "print('enrolled-ok')"],
                wait_for_cgroup=True,
                on_pre_exec=allow,
            )
            self.assertEqual(seen_ns_pids, [4242])
            self.assertEqual(res["returncode"], 0)
            self.assertEqual(res["stdout"].strip(), "enrolled-ok")

            # Returning False aborts BEFORE execve: marker file must not exist.
            with self.assertRaises(GuestAgentPreExecFallbackError):
                session.call_exec(
                    [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('ran')"],
                    wait_for_cgroup=True,
                    on_pre_exec=lambda _pid: False,
                )
            self.assertFalse(marker.exists())
        finally:
            pool.quiesce_all()

    def test_mid_flight_worker_crash_raises_transport_error_without_retry(self) -> None:
        pool, spawns = self._make_pool("normal")
        sid = SandboxId("sbx-crash-1")
        try:
            session = pool.get_or_start(sid)
            with self.assertRaises(GuestAgentTransportError):
                session.call_guest({"op": "crash_worker"})
            pool.discard_session(sid, session)
            # Subsequent request transparently starts a fresh worker.
            fresh = pool.get_or_start(sid)
            reply = fresh.call_guest({"op": "stat"})
            self.assertEqual(reply["echo_op"], "stat")
            self.assertEqual(len(spawns), 2)
        finally:
            pool.quiesce_all()

    def test_exec_timeout_and_cancel_collects_and_keeps_worker_healthy(self) -> None:
        pool, _ = self._make_pool("normal")
        sid = SandboxId("sbx-timeout-1")
        try:
            session = pool.get_or_start(sid)
            with self.assertRaises(GuestAgentTimeoutError) as ctx:
                session.call_exec(
                    [sys.executable, "-c", "import time; print('partial', flush=True); time.sleep(10)"],
                    timeout_s=0.25,
                )
            stdout, _stderr, clean = session.cancel_and_collect_exec(
                ctx.exception.req_id,
                ctx.exception.pending,
                wait_s=2.0,
            )
            self.assertTrue(clean)
            self.assertIn("partial", stdout)
            # Same worker remains alive and responsive after cancelling one exec.
            self.assertTrue(session.ping())
        finally:
            pool.quiesce_all()

    def test_resolve_host_pid_for_ns_pid_disambiguates_nested_namespace(self) -> None:
        cg_dir = self.tmp_dir / "cg"
        cg_dir.mkdir()
        (cg_dir / "cgroup.procs").write_text("1000\n1001\n1002\n2005\n", encoding="utf-8")

        fake_status = {
            1000: ([1000, 1], 1),
            1001: ([1001, 42], 1000),  # agenux-sandbox-agent worker
            1002: ([1002, 77], 1001),  # direct child of agenux-sandbox-agent in container NS
            2005: ([2005, 88, 77], 1000),  # colliding ns_pid=77 in a nested PID namespace
        }
        fake_comm = {
            1000: "crab-init",
            1001: "agenux-sandbox-",
            1002: "agenux-sandbox-",
            2005: "unshare",
        }
        with (
            mock.patch(
                "crab.runtime.guest_agent._read_proc_status_nspids_and_ppid",
                side_effect=lambda pid: fake_status.get(pid),
            ),
            mock.patch(
                "crab.runtime.guest_agent._proc_comm",
                side_effect=lambda pid: fake_comm.get(pid, ""),
            ),
        ):
            self.assertEqual(resolve_host_pid_for_ns_pid(cg_dir, 77, retries=1), 1002)
            self.assertEqual(resolve_host_pid_for_ns_pid(cg_dir, 42, retries=1), 1001)
            self.assertIsNone(resolve_host_pid_for_ns_pid(cg_dir, 999, retries=1))

    def test_runc_runtime_guest_op_exec_and_criu_quiesce(self) -> None:
        runner = _RecordingCommandRunner()
        paths = RuncRuntimePaths(
            state_root=self.tmp_dir / "state",
            bundle_root=self.tmp_dir / "bundles",
            checkpoint_root=self.tmp_dir / "checkpoints",
            metadata_root=self.tmp_dir / "metadata",
        )
        runtime = RuncRuntime(
            paths=paths,
            command_runner=runner,
            options=RuncRuntimeOptions(persistent_guest_agent=True),
        )
        sid = SandboxId("sbx-runc-1")
        bundle = paths.bundle_root / str(sid)
        (bundle / "rootfs").mkdir(parents=True)
        runtime.adopt_sandbox_description(
            sid,
            runtime_name="runc",
            status="running",
            metadata={"bundle_path": str(bundle), "rootfs_path": str(bundle / "rootfs")},
        )
        spawn_count = 0

        def _fake_cmd(target_sid: SandboxId, agent: str, _pid_file: Path | None) -> list[str]:
            nonlocal spawn_count
            _ = (target_sid, agent)
            spawn_count += 1
            return [sys.executable, str(self.worker_script), "normal"]

        runtime._guest_agents._command_builder = _fake_cmd
        try:
            # 1. Direct guest_op reuses persistent worker.
            r1 = runtime.guest_op(sid, {"op": "read", "content": "hello"})
            r2 = runtime.guest_op(sid, {"op": "stat"})
            self.assertEqual(r1["worker_pid"], r2["worker_pid"])
            self.assertEqual(spawn_count, 1)

            # 2. Legacy `AGENUX_FILE_REQ` via exec() also reuses the SAME worker!
            legacy = runtime.exec(
                sid,
                ["agenux-sandbox-agent", "guest"],
                env={"AGENUX_FILE_REQ": json.dumps({"op": "list"})},
            )
            self.assertEqual(legacy.returncode, 0)
            legacy_reply = json.loads(legacy.stdout)
            self.assertEqual(legacy_reply["worker_pid"], r1["worker_pid"])
            self.assertEqual(spawn_count, 1)

            # 3. General exec() reuses the SAME worker!
            shell_res = runtime.exec(sid, [sys.executable, "-c", "print('fast-shell')"])
            self.assertEqual(shell_res.returncode, 0)
            self.assertEqual(shell_res.stdout.strip(), "fast-shell")
            self.assertEqual(spawn_count, 1)

            # 4. checkpoint_process MUST quiesce worker BEFORE invoking `runc checkpoint`!
            active_session = runtime._guest_agents._sessions[sid]
            self.assertTrue(active_session.is_alive())
            runtime.checkpoint_process(sid, CheckpointId("ckpt-1"), leave_running=True)
            self.assertFalse(active_session.is_alive())
            self.assertTrue(any("checkpoint" in cmd for cmd in runner.commands))

            # 5. Next op transparently respawns a fresh worker.
            r3 = runtime.guest_op(sid, {"op": "stat"})
            self.assertEqual(spawn_count, 2)
            self.assertNotEqual(r3["worker_pid"], r1["worker_pid"])
        finally:
            runtime.close()

    def test_concurrent_large_frames_and_pre_exec_never_deadlock(self) -> None:
        """Regression test for P0 #1 (full-duplex writer queue + offloaded on_pre_exec)."""
        pool, _ = self._make_pool("normal")
        sid = SandboxId("sbx-duplex-1")
        big = "Z" * (256 * 1024)
        errors: list[BaseException] = []
        try:
            session = pool.get_or_start(sid)

            def _guest_worker(idx: int) -> None:
                try:
                    reply = session.call_guest({"op": f"big-{idx}", "content": big, "echo": big}, timeout_s=10.0)
                    assert reply["payload_len"] == len(big)
                    assert len(reply["echo"]) == len(big)
                except BaseException as exc:
                    errors.append(exc)

            def _exec_worker() -> None:
                try:
                    res = session.call_exec(
                        [sys.executable, "-c", "print('duplex-ok')"],
                        wait_for_cgroup=True,
                        on_pre_exec=lambda _pid: True,
                        timeout_s=10.0,
                    )
                    assert res["returncode"] == 0
                    assert res["stdout"].strip() == "duplex-ok"
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_guest_worker, args=(i,)) for i in range(4)]
            threads.extend(threading.Thread(target=_exec_worker) for _ in range(3))
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15.0)
                self.assertFalse(t.is_alive(), "concurrent large-frame guest/exec thread deadlocked")
            self.assertEqual(errors, [])
        finally:
            pool.quiesce_all()

    def test_worker_rejection_preserves_session_and_null_id_fails_closed(self) -> None:
        pool, _ = self._make_pool("normal")
        sid = SandboxId("sbx-reject-1")
        try:
            session = pool.get_or_start(sid)
            with self.assertRaises(GuestAgentRejectedError) as ctx:
                session.call_guest({"op": "reject_busy"})
            self.assertEqual(ctx.exception.error_code, "concurrency_limit_exceeded")
            # Worker MUST remain alive and healthy after a concurrency rejection.
            self.assertTrue(session.is_alive())
            self.assertTrue(session.ping())

            # Unattributed id:null protocol error MUST fail-close instead of hanging.
            with self.assertRaises(GuestAgentTransportError):
                session.call_guest({"op": "null_id_error"}, timeout_s=5.0)
            self.assertFalse(session.is_alive())
        finally:
            pool.quiesce_all()

    def test_validate_guest_agent_bin_rejects_traversal_and_flags(self) -> None:
        self.assertEqual(validate_guest_agent_bin("agenux-sandbox-agent"), "agenux-sandbox-agent")
        self.assertEqual(
            validate_guest_agent_bin("/usr/local//bin/agenux-sandbox-agent"),
            "/usr/local/bin/agenux-sandbox-agent",
        )
        for bad in (
            "",
            "-v",
            "../evil",
            "/../../../etc/passwd",
            "/usr/local/bin/./agent",
            "relative/path",
            "agent\r\n",
            "agent\x00",
            "/",
        ):
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad!r}"):
                validate_guest_agent_bin(bad)

    def test_quiesce_scope_blocks_respawn_until_exit(self) -> None:
        pool, spawns = self._make_pool("normal")
        sid = SandboxId("sbx-fence-1")
        entered = threading.Event()
        acquired = threading.Event()
        try:
            s1 = pool.get_or_start(sid)
            self.assertTrue(s1.is_alive())
            with pool.quiesce_scope(sid):
                self.assertFalse(s1.is_alive())

                def _try_spawn() -> None:
                    entered.set()
                    pool.get_or_start(sid)
                    acquired.set()

                t = threading.Thread(target=_try_spawn, daemon=True)
                t.start()
                entered.wait(timeout=2.0)
                time.sleep(0.1)
                # Must NOT respawn while quiesce_scope is active!
                self.assertFalse(acquired.is_set())
                self.assertEqual(len(spawns), 1)
            # Once quiesce_scope exits, the waiter proceeds and spawns cleanly.
            self.assertTrue(acquired.wait(timeout=5.0))
            self.assertEqual(len(spawns), 2)
        finally:
            pool.quiesce_all()

    def test_real_agenux_sandbox_agent_guest_serve_if_built(self) -> None:
        agent_bin = _find_real_agenux_sandbox_agent()
        if agent_bin is None:
            self.skipTest("compiled agenux-sandbox-agent binary not found in workspace")
        ws = self.tmp_dir / "ws"
        ws.mkdir()
        session = PersistentGuestAgentSession(
            [str(agent_bin), "guest-serve"],
            sandbox_id="local-rust-test",
            agent_bin=str(agent_bin),
        )
        session.start()
        try:
            self.assertIn("guest", session.capabilities)
            self.assertIn("exec", session.capabilities)
            self.assertIn("pre_exec_cgroup", session.capabilities)
            self.assertTrue(session.ping())

            # Unchunked 160 KiB write + read via in-process guest_ops
            payload = b"X" * (160 * 1024)
            target = str((ws / "big.bin").resolve())
            w_reply = session.call_guest(
                {
                    "op": "write",
                    "path": target,
                    "bytes": base64.b64encode(payload).decode("ascii"),
                    "writableGit": True,
                }
            )
            self.assertTrue(w_reply.get("ok"), f"unexpected write reply: {w_reply!r}")
            r_reply = session.call_guest(
                {
                    "op": "file.read",
                    "path": target,
                    "max_file_bytes": 256 * 1024,
                }
            )
            self.assertTrue(r_reply.get("ok"), f"unexpected read reply: {r_reply!r}")
            self.assertEqual(base64.b64decode(r_reply["bytes"]), payload)

            # Exec with pre_exec_cgroup gate + exec_go
            seen: list[int] = []
            e_res = session.call_exec(
                [sys.executable, "-c", "import os; print(os.getcwd())"],
                cwd=str(ws),
                wait_for_cgroup=True,
                on_pre_exec=lambda pid: (seen.append(pid) or True),
            )
            self.assertEqual(len(seen), 1)
            self.assertGreater(seen[0], 0)
            self.assertEqual(e_res["returncode"], 0)
            self.assertEqual(Path(e_res["stdout"].strip()).resolve(), ws.resolve())

            # Exec with pre_exec_cgroup gate + exec_abort (zero execution)
            aborted_file = ws / "aborted.txt"
            with self.assertRaises(GuestAgentPreExecFallbackError):
                session.call_exec(
                    [sys.executable, "-c", f"open({str(aborted_file)!r}, 'w').write('no')"],
                    wait_for_cgroup=True,
                    on_pre_exec=lambda _pid: False,
                )
            self.assertFalse(aborted_file.exists())
        finally:
            t0 = time.perf_counter()
            session.shutdown()
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 2.0)


class DaemonAndGatewayGuestOpRouteTests(unittest.TestCase):
    def test_gateway_registers_guest_op_passthrough_and_activity(self) -> None:
        self.assertIn("/guest-op", _ACTIVITY_SUBPATHS)
        self.assertTrue(
            any(method == "POST" and subpath == "/guest-op" for method, subpath, _ in _PASSTHROUGH_SANDBOX_ROUTES)
        )

    def test_daemon_guest_op_status_codes(self) -> None:
        class _FakeRuntime:
            name = "runc"

            def __init__(self) -> None:
                self.mode = "ok"

            def guest_op(self, sid: SandboxId, request: dict[str, Any], *, agent: str, timeout_s: float | None):
                if str(sid) == "sbx-missing":
                    raise KeyError(sid)
                if self.mode == "unsupported":
                    raise GuestAgentUnsupportedError("old image without guest-serve", cacheable=True)
                if self.mode == "transient":
                    raise GuestAgentUnsupportedError("container not running", cacheable=False)
                if self.mode == "busy":
                    raise GuestAgentRejectedError("concurrency_limit_exceeded", "worker busy")
                return {"echo": request.get("op"), "agent": agent, "timeout_s": timeout_s}

        class _FakeEngine:
            started = True

            def __init__(self) -> None:
                self.runtime = _FakeRuntime()

        class _FakeDaemon:
            def __init__(self) -> None:
                self.engine = _FakeEngine()

            def require_engine(self):
                return self.engine

        with tempfile.TemporaryDirectory() as tmp:
            sock = Path(tmp) / "crabd.sock"
            daemon = _FakeDaemon()
            handler = _build_daemon_handler(daemon)  # type: ignore[arg-type]
            from crab.daemon.transport import serve_unix_socket

            server = serve_unix_socket(sock, handler, socket_perms=0o600)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                client = DaemonClient(sock, timeout_seconds=5.0)
                # 1. Success -> HTTP 200
                res = client.post_json(
                    "/sandboxes/sbx-live/guest-op",
                    {"agent": "agenux-sandbox-agent", "request": {"op": "stat"}},
                )
                self.assertTrue(res["ok"])
                self.assertEqual(res["result"]["returncode"], 0)
                self.assertEqual(res["result"]["reply"]["echo"], "stat")

                # 2. Unsupported image -> HTTP 501
                daemon.engine.runtime.mode = "unsupported"
                from crab.daemon.transport import DaemonRequestError

                with self.assertRaises(DaemonRequestError) as ctx501:
                    client.post_json(
                        "/sandboxes/sbx-live/guest-op",
                        {"request": {"op": "stat"}},
                    )
                self.assertEqual(ctx501.exception.status_code, 501)

                # 3. Unknown sandbox -> HTTP 404
                daemon.engine.runtime.mode = "ok"
                with self.assertRaises(DaemonRequestError) as ctx404:
                    client.post_json(
                        "/sandboxes/sbx-missing/guest-op",
                        {"request": {"op": "stat"}},
                    )
                self.assertEqual(ctx404.exception.status_code, 404)
                self.assertIn("unknown sandbox", str(ctx404.exception))

                # 4. Invalid request body, bool/NaN timeout, and traversal agent -> HTTP 400
                with self.assertRaises(DaemonRequestError) as ctx400:
                    client.post_json("/sandboxes/sbx-live/guest-op", {"request": "not-an-object"})
                self.assertEqual(ctx400.exception.status_code, 400)
                with self.assertRaises(DaemonRequestError) as ctx_bool:
                    client.post_json(
                        "/sandboxes/sbx-live/guest-op",
                        {"request": {"op": "stat"}, "timeout_s": True},
                    )
                self.assertEqual(ctx_bool.exception.status_code, 400)
                with self.assertRaises(DaemonRequestError) as ctx_agent:
                    client.post_json(
                        "/sandboxes/sbx-live/guest-op",
                        {"request": {"op": "stat"}, "agent": "/../../../bin/sh"},
                    )
                self.assertEqual(ctx_agent.exception.status_code, 400)

                # 5. Transient container-not-running / worker busy -> HTTP 503 (never 501!)
                daemon.engine.runtime.mode = "transient"
                with self.assertRaises(DaemonRequestError) as ctx503:
                    client.post_json("/sandboxes/sbx-live/guest-op", {"request": {"op": "stat"}})
                self.assertEqual(ctx503.exception.status_code, 503)

                daemon.engine.runtime.mode = "busy"
                with self.assertRaises(DaemonRequestError) as ctx_busy:
                    client.post_json("/sandboxes/sbx-live/guest-op", {"request": {"op": "stat"}})
                self.assertEqual(ctx_busy.exception.status_code, 503)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
