from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from crab.daemon import DaemonRequestError
from crab.errors import (
    ImageNotFoundError,
    SandboxExecCleanupError,
    SandboxExecTimeout,
)
from crab.ids import SandboxId
from crab.remote_engine import _map_create_error, _map_exec_error
from crab.runtime.runc import RuncRuntime, RuncRuntimePaths, _ExecScope


class RuntimeExecTimeoutTests(unittest.TestCase):
    def _runtime(self) -> RuncRuntime:
        temp_dir = tempfile.TemporaryDirectory(prefix="crab_exec_timeout_")
        self.addCleanup(temp_dir.cleanup)
        root = Path(temp_dir.name)
        return RuncRuntime(
            paths=RuncRuntimePaths(
                state_root=root / "state",
                bundle_root=root / "bundles",
                checkpoint_root=root / "checkpoints",
                metadata_root=root / "metadata",
                zfs_dataset_prefix="pool/crab",
            )
        )

    def test_untimed_exec_stays_in_registered_sandbox_cgroup(self) -> None:
        runtime = self._runtime()
        with patch.object(runtime, "_container_cgroup_path") as resolve:
            scope = runtime._prepare_exec_scope(
                SandboxId("sbx-untimed"), timeout_s=None
            )

        resolve.assert_not_called()
        self.assertIsNone(scope.cgroup_name)
        self.assertIsNone(scope.cgroup_path)

    def test_timeout_is_returned_only_after_payload_cleanup(self) -> None:
        runtime = self._runtime()
        scope = _ExecScope(
            token="token",
            pid_file=Path("/tmp/not-used.pid"),
            cgroup_name="exec-token",
            cgroup_path=Path("/sys/fs/cgroup/crab/exec-token"),
            parent_cgroup_path=Path("/sys/fs/cgroup/crab"),
        )
        proc = Mock()
        proc.communicate.side_effect = subprocess.TimeoutExpired(["runc"], 1.0)
        proc.poll.return_value = None
        proc.returncode = None

        with (
            patch.object(runtime, "_prepare_exec_scope", return_value=scope),
            patch(
                "crab.runtime.runc.subprocess.Popen", return_value=proc
            ) as popen,
            patch.object(
                runtime,
                "_abort_exec_process",
                return_value=("partial out", "partial err", None),
            ) as abort,
            patch.object(
                runtime, "_mark_isolated_exec_filesystem_changed"
            ) as mark_dirty,
        ):
            with self.assertRaises(SandboxExecTimeout) as caught:
                runtime.exec(
                    SandboxId("sbx-timeout"),
                    ["sh", "-c", "sleep 30 & wait"],
                    timeout_s=1.0,
                )

        abort.assert_called_once()
        mark_dirty.assert_called_once_with(SandboxId("sbx-timeout"), scope)
        self.assertEqual(caught.exception.stdout, "partial out")
        self.assertEqual(caught.exception.stderr, "partial err")
        command = popen.call_args.args[0]
        self.assertIn("--pid-file", command)
        self.assertEqual(command[command.index("--cgroup") + 1], "exec-token")

    def test_cleanup_failure_is_distinct_from_completed_timeout(self) -> None:
        runtime = self._runtime()
        scope = _ExecScope(token="token", pid_file=Path("/tmp/not-used.pid"))
        proc = Mock()
        proc.communicate.side_effect = subprocess.TimeoutExpired(["runc"], 1.0)
        proc.poll.return_value = None
        proc.returncode = None
        cleanup = SandboxExecCleanupError(
            "payload survived",
            cmd=["sleep", "30"],
            timeout=1.0,
            payload_pid=123,
        )

        with (
            patch.object(runtime, "_prepare_exec_scope", return_value=scope),
            patch("crab.runtime.runc.subprocess.Popen", return_value=proc),
            patch.object(
                runtime,
                "_abort_exec_process",
                return_value=("", "", cleanup),
            ),
        ):
            with self.assertRaises(SandboxExecCleanupError) as caught:
                runtime.exec(
                    SandboxId("sbx-timeout"), ["sleep", "30"], timeout_s=1.0
                )

        self.assertEqual(caught.exception.payload_pid, 123)

    def test_wait_pids_gone_ignores_dead_zombie_entries_but_reports_live_pids(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_proc_stat_") as td:
            fake_proc = Path(td)
            (fake_proc / "102").mkdir()
            (fake_proc / "102" / "stat").write_text("102 (sh (sub) worker) Z 1 1 1 0\n", encoding="utf-8")
            (fake_proc / "204").mkdir()
            (fake_proc / "204" / "stat").write_text("204 (sleep) S 1 1 1 0\n", encoding="utf-8")

            real_path = Path
            with patch(
                "crab.runtime.runc.Path",
                side_effect=lambda p: real_path(str(p).replace("/proc/", f"{fake_proc}/", 1))
                if str(p).startswith("/proc/")
                else real_path(p),
            ):
                self.assertIsNone(RuncRuntime._pid_proc_state(101))
                self.assertEqual(RuncRuntime._pid_proc_state(102), "Z")
                self.assertEqual(RuncRuntime._pid_proc_state(204), "S")
                self.assertEqual(RuncRuntime._wait_pids_gone({101, 102}, 0.05), [])
                self.assertEqual(RuncRuntime._wait_pids_gone({102, 204}, 0.01), [204])

    def test_abort_exec_process_bounds_post_kill_communicate_and_closes_pipes(self) -> None:
        runtime = self._runtime()
        scope = _ExecScope(token="token", pid_file=Path("/tmp/not-used.pid"))
        proc = Mock()
        proc.stdout = Mock()
        proc.stderr = Mock()
        proc.stdin = None
        proc.communicate.side_effect = [
            subprocess.TimeoutExpired(["runc"], 2.0),
            subprocess.TimeoutExpired(["runc"], 0.5),
            subprocess.TimeoutExpired(["runc"], 1.0),
        ]
        proc.wait.return_value = -9

        with patch.object(runtime, "_terminate_exec_payload", return_value=None):
            stdout, stderr, cleanup_err = runtime._abort_exec_process(
                proc,
                scope,
                command=["sh", "-c", "sleep 30"],
                timeout_s=1.0,
            )

        self.assertIsNone(stdout)
        self.assertIsNone(stderr)
        self.assertIsNone(cleanup_err)
        proc.kill.assert_called_once()
        self.assertEqual(proc.communicate.call_args_list[-1].kwargs.get("timeout"), 1.0)
        proc.stdout.close.assert_called_once()
        proc.stderr.close.assert_called_once()
        proc.wait.assert_called_once_with(timeout=1.0)

    def test_stream_exec_times_out_after_stdio_eof(self) -> None:
        runtime = self._runtime()
        scope = _ExecScope(
            token="tok-eof",
            pid_file=runtime.paths.bundle_root / "exec-eof.pid",
        )
        real_popen = subprocess.Popen
        spawned: list[subprocess.Popen] = []
        terminated_scopes: list[_ExecScope] = []

        def _fake_popen(_command, **kwargs):
            proc = real_popen(
                ["/bin/sh", "-c", "printf 'before\\n'; exec >&- 2>&-; sleep 10"],
                stdin=kwargs["stdin"],
                stdout=kwargs["stdout"],
                stderr=kwargs["stderr"],
                start_new_session=True,
            )
            spawned.append(proc)
            return proc

        def _terminate_payload(target_scope: _ExecScope) -> None:
            terminated_scopes.append(target_scope)
            if spawned and spawned[0].poll() is None:
                try:
                    os.killpg(spawned[0].pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

        events: list[tuple[str, str]] = []
        started = time.monotonic()
        try:
            with (
                patch.object(runtime, "_prepare_exec_scope", return_value=scope),
                patch("crab.runtime.runc.subprocess.Popen", side_effect=_fake_popen),
                patch.object(
                    runtime,
                    "_terminate_exec_payload",
                    side_effect=_terminate_payload,
                ),
                patch.object(
                    runtime, "_mark_isolated_exec_filesystem_changed"
                ) as mark_dirty,
            ):
                with self.assertRaises(SandboxExecTimeout) as caught:
                    for item in runtime.stream_exec(
                        SandboxId("sbx-eof"),
                        ["sh", "-c", "printf 'before\\n'; exec >&- 2>&-; sleep 10"],
                        timeout_s=0.2,
                    ):
                        events.append(item)
        finally:
            if spawned and spawned[0].poll() is None:
                try:
                    os.killpg(spawned[0].pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                spawned[0].wait(timeout=2.0)

        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 2.0)
        self.assertEqual(events, [("stdout", "before\n")])
        self.assertEqual(caught.exception.stdout, "before\n")
        self.assertEqual(terminated_scopes, [scope])
        self.assertIsNotNone(spawned[0].poll())
        self.assertEqual(runtime._active_execs, {})
        mark_dirty.assert_called_once_with(SandboxId("sbx-eof"), scope)

    def test_stream_exec_after_stdio_eof_yields_tail_hint_and_propagates_cleanup_error(
        self,
    ) -> None:
        runtime = self._runtime()
        scope = _ExecScope(
            token="tok-eof-detail",
            pid_file=runtime.paths.bundle_root / "exec-eof-detail.pid",
        )
        real_popen = subprocess.Popen

        # Case 1: TimeoutExpired after EOF yields tail output and attaches hint.
        spawned: list[subprocess.Popen] = []

        def _fake_popen(_command, **kwargs):
            proc = real_popen(
                ["/bin/sh", "-c", "exec >&- 2>&-; sleep 10"],
                stdin=kwargs["stdin"],
                stdout=kwargs["stdout"],
                stderr=kwargs["stderr"],
                start_new_session=True,
            )
            spawned.append(proc)
            return proc

        def _abort_with_tail(proc, target_scope, *, command, timeout_s):
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=2.0)
            return b"tail-out\n", b"tail-err\n", None

        events: list[tuple[str, str]] = []
        try:
            with (
                patch.object(runtime, "_prepare_exec_scope", return_value=scope),
                patch("crab.runtime.runc.subprocess.Popen", side_effect=_fake_popen),
                patch.object(
                    runtime,
                    "_detect_open_stdio_background_descendants",
                    return_value="background hint",
                ),
                patch.object(
                    runtime,
                    "_abort_exec_process",
                    side_effect=_abort_with_tail,
                ) as abort,
            ):
                with self.assertRaises(SandboxExecTimeout) as caught:
                    for item in runtime.stream_exec(
                        SandboxId("sbx-eof-tail"),
                        ["sh", "-c", "exec >&- 2>&-; sleep 10"],
                        timeout_s=0.1,
                    ):
                        events.append(item)
        finally:
            if spawned and spawned[0].poll() is None:
                try:
                    os.killpg(spawned[0].pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                spawned[0].wait(timeout=2.0)

        abort.assert_called_once()
        self.assertEqual(events, [("stdout", "tail-out\n"), ("stderr", "tail-err\n")])
        self.assertEqual(caught.exception.stdout, "tail-out\n")
        self.assertEqual(caught.exception.stderr, "tail-err\n")
        self.assertEqual(caught.exception.hint, "background hint")

        # Case 2: Cleanup error during post-EOF abort is raised instead of SandboxExecTimeout.
        spawned.clear()
        cleanup = SandboxExecCleanupError(
            "payload survived after eof",
            cmd=["sh", "-c", "exec >&- 2>&-; sleep 10"],
            timeout=0.1,
            payload_pid=456,
        )

        def _abort_with_error(proc, target_scope, *, command, timeout_s):
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=2.0)
            return b"", b"", cleanup

        try:
            with (
                patch.object(runtime, "_prepare_exec_scope", return_value=scope),
                patch("crab.runtime.runc.subprocess.Popen", side_effect=_fake_popen),
                patch.object(
                    runtime,
                    "_abort_exec_process",
                    side_effect=_abort_with_error,
                ),
            ):
                with self.assertRaises(SandboxExecCleanupError) as cleanup_caught:
                    list(
                        runtime.stream_exec(
                            SandboxId("sbx-eof-err"),
                            ["sh", "-c", "exec >&- 2>&-; sleep 10"],
                            timeout_s=0.1,
                        )
                    )
        finally:
            if spawned and spawned[0].poll() is None:
                try:
                    os.killpg(spawned[0].pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                spawned[0].wait(timeout=2.0)

        self.assertEqual(cleanup_caught.exception.payload_pid, 456)

    def test_stream_exec_capture_output_false_clamps_expired_deadline(self) -> None:
        runtime = self._runtime()
        scope = _ExecScope(
            token="tok-detach",
            pid_file=runtime.paths.bundle_root / "exec-detach.pid",
        )
        proc = Mock()
        proc.wait.side_effect = subprocess.TimeoutExpired(["runc"], 0.0)
        proc.poll.return_value = None
        proc.returncode = None

        # Simulate monotonic clock advancing past deadline before proc.wait().
        with (
            patch.object(runtime, "_prepare_exec_scope", return_value=scope),
            patch("crab.runtime.runc.subprocess.Popen", return_value=proc),
            patch(
                "crab.runtime.runc.time.monotonic",
                side_effect=[100.0, 105.0],
            ),
            patch.object(
                runtime,
                "_abort_exec_process",
                return_value=(None, None, None),
            ) as abort,
        ):
            with self.assertRaises(SandboxExecTimeout):
                list(
                    runtime.stream_exec(
                        SandboxId("sbx-detach"),
                        ["sleep", "10"],
                        timeout_s=1.0,
                        capture_output=False,
                    )
                )

        proc.wait.assert_called_once_with(timeout=0.0)
        abort.assert_called_once()

    def test_stream_exec_post_eof_wait_deterministic_deadline_cleanup_and_closure(
        self,
    ) -> None:
        runtime = self._runtime()
        scope = _ExecScope(
            token="tok-det",
            pid_file=runtime.paths.bundle_root / "exec-det.pid",
        )

        class _FakePipe:
            def __init__(self, chunks: list[bytes | None], fd: int) -> None:
                self._chunks = list(chunks)
                self._fd = fd
                self.closed = False

            def fileno(self) -> int:
                return self._fd

            def read(self, _n: int = -1) -> bytes | None:
                if not self._chunks:
                    return b""
                return self._chunks.pop(0)

            def close(self) -> None:
                self.closed = True

        class _FakeSelector:
            def __init__(self) -> None:
                self._registered: dict[object, Mock] = {}
                self.closed = False

            def register(self, fileobj, _events, data) -> None:
                self._registered[fileobj] = Mock(fileobj=fileobj, data=data)

            def unregister(self, fileobj) -> None:
                self._registered.pop(fileobj, None)

            def select(self, timeout=None):
                return [(key, 1) for key in list(self._registered.values())]

            def close(self) -> None:
                self.closed = True

        # Case 1: Deterministic post-EOF proc.wait clamps expired deadline to 0.0
        # and preserves previously streamed output on SandboxExecCleanupError.
        stdout_pipe = _FakePipe([None, b"streamed-out\n", b""], fd=101)
        stderr_pipe = _FakePipe([b"streamed-err\n", b""], fd=102)
        proc = Mock()
        proc.stdout = stdout_pipe
        proc.stderr = stderr_pipe
        proc.poll.return_value = None
        proc.returncode = None
        proc.wait.side_effect = subprocess.TimeoutExpired(["runc"], 0.0)
        cleanup = SandboxExecCleanupError(
            "cleanup failed",
            cmd=["sh", "-c", "exec >&- 2>&-; sleep 10"],
            timeout=1.0,
            payload_pid=789,
        )

        events: list[tuple[str, str]] = []
        with (
            patch.object(runtime, "_prepare_exec_scope", return_value=scope),
            patch("crab.runtime.runc.subprocess.Popen", return_value=proc),
            patch("crab.runtime.runc.os.set_blocking"),
            patch("crab.runtime.runc.selectors.DefaultSelector", return_value=_FakeSelector()),
            patch(
                "crab.runtime.runc.time.monotonic",
                # deadline = 100.0 + 1.0 = 101.0; loop reads at 100.1, 100.2, 100.3;
                # post-EOF wait computes max(0.0, 101.0 - 105.0) = 0.0.
                side_effect=[100.0, 100.1, 100.2, 100.3, 105.0],
            ),
            patch.object(
                runtime,
                "_abort_exec_process",
                return_value=(b"tail-out\n", b"", cleanup),
            ) as abort,
        ):
            with self.assertRaises(SandboxExecCleanupError) as caught:
                for item in runtime.stream_exec(
                    SandboxId("sbx-det-cleanup"),
                    ["sh", "-c", "exec >&- 2>&-; sleep 10"],
                    timeout_s=1.0,
                ):
                    events.append(item)

        proc.wait.assert_called_once_with(timeout=0.0)
        abort.assert_called_once()
        self.assertEqual(
            events,
            [
                ("stderr", "streamed-err\n"),
                ("stdout", "streamed-out\n"),
                ("stdout", "tail-out\n"),
            ],
        )
        self.assertEqual(caught.exception.stdout, "streamed-out\ntail-out\n")
        self.assertEqual(caught.exception.stderr, "streamed-err\n")
        self.assertTrue(stdout_pipe.closed)
        self.assertTrue(stderr_pipe.closed)

        # Case 2: Closing the generator during a post-EOF timeout tail yield
        # does not trigger a second _abort_exec_process call.
        stdout_pipe2 = _FakePipe([b""], fd=103)
        stderr_pipe2 = _FakePipe([b""], fd=104)
        proc2 = Mock()
        proc2.stdout = stdout_pipe2
        proc2.stderr = stderr_pipe2
        proc2.poll.return_value = None
        proc2.wait.side_effect = subprocess.TimeoutExpired(["runc"], 0.5)
        with (
            patch.object(runtime, "_prepare_exec_scope", return_value=scope),
            patch("crab.runtime.runc.subprocess.Popen", return_value=proc2),
            patch("crab.runtime.runc.os.set_blocking"),
            patch("crab.runtime.runc.selectors.DefaultSelector", return_value=_FakeSelector()),
            patch(
                "crab.runtime.runc.time.monotonic",
                side_effect=[200.0, 200.1, 200.5],
            ),
            patch.object(
                runtime,
                "_abort_exec_process",
                return_value=(b"tail-1\n", b"tail-2\n", None),
            ) as abort2,
        ):
            gen = runtime.stream_exec(
                SandboxId("sbx-det-close"),
                ["sh", "-c", "exec >&- 2>&-; sleep 10"],
                timeout_s=1.0,
            )
            first = next(gen)
            self.assertEqual(first, ("stdout", "tail-1\n"))
            gen.close()

        proc2.wait.assert_called_once_with(timeout=0.5)
        abort2.assert_called_once()
        self.assertTrue(stdout_pipe2.closed)
        self.assertTrue(stderr_pipe2.closed)

        # Case 3: timeout_s <= 0.0 fails immediately before spawning Popen
        # (avoiding any startup race), and timeout_s=None passes timeout=None
        # to proc.wait on normal EOF completion.
        for capture in (True, False):
            with (
                patch.object(runtime, "_prepare_exec_scope", return_value=scope),
                patch.object(runtime, "_remove_exec_scope_artifacts") as remove_artifacts,
                patch("crab.runtime.runc.subprocess.Popen") as popen_zero,
            ):
                with self.assertRaises(SandboxExecTimeout):
                    list(
                        runtime.stream_exec(
                            SandboxId("sbx-zero"),
                            ["sleep", "1"],
                            timeout_s=0.0,
                            capture_output=capture,
                        )
                    )
            popen_zero.assert_not_called()
            remove_artifacts.assert_called_once_with(scope)

        stdout_pipe4 = _FakePipe([b"done\n", b""], fd=107)
        stderr_pipe4 = _FakePipe([b""], fd=108)
        proc4 = Mock()
        proc4.stdout = stdout_pipe4
        proc4.stderr = stderr_pipe4
        proc4.returncode = 0
        proc4.poll.return_value = 0
        with (
            patch.object(runtime, "_prepare_exec_scope", return_value=scope),
            patch("crab.runtime.runc.subprocess.Popen", return_value=proc4),
            patch("crab.runtime.runc.os.set_blocking"),
            patch("crab.runtime.runc.selectors.DefaultSelector", return_value=_FakeSelector()),
            patch.object(runtime, "_release_successful_exec_scope") as release,
        ):
            out = list(
                runtime.stream_exec(
                    SandboxId("sbx-untimed"),
                    ["echo", "done"],
                    timeout_s=None,
                )
            )
        proc4.wait.assert_called_once_with(timeout=None)
        release.assert_called_once_with(scope)
        self.assertEqual(out, [("stdout", "done\n"), ("exit", "0")])
        self.assertTrue(stdout_pipe4.closed)
        self.assertTrue(stderr_pipe4.closed)


class RemoteTypedErrorTests(unittest.TestCase):
    @staticmethod
    def _error(payload: dict[str, object], *, status: int = 500) -> DaemonRequestError:
        return DaemonRequestError(status, "/sandboxes/sbx/exec", json.dumps(payload).encode())

    def test_exec_timeout_rehydrates_with_partial_output(self) -> None:
        mapped = _map_exec_error(
            self._error(
                {
                    "error_type": "exec_timeout",
                    "timeout_s": 2,
                    "stdout": "before\n",
                    "stderr": "partial\n",
                },
                status=408,
            ),
            cmd=["sleep", "30"],
            timeout_s=2,
        )
        self.assertIsInstance(mapped, SandboxExecTimeout)
        self.assertEqual(mapped.stdout, "before\n")
        self.assertEqual(mapped.stderr, "partial\n")

    def test_image_not_found_rehydrates_across_gateway_404(self) -> None:
        mapped = _map_create_error(
            self._error(
                {
                    "error_type": "image_not_found",
                    "image": "missing:latest",
                    "error": "public image was not found",
                },
                status=404,
            )
        )
        self.assertIsInstance(mapped, ImageNotFoundError)
        self.assertEqual(mapped.reference, "missing:latest")


if __name__ == "__main__":
    unittest.main()
