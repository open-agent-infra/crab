from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest

from crab.daemon import server as daemon_server
from crab.errors import SandboxExecTimeout
from crab.ids import SandboxId
from crab.models import SandboxExecResult
from crab.runtime.base import CommandResult
from crab.runtime.zfs_provider import ZfsProvider, parse_exec_zfs_write_keys


class ZfsExecWriteKeysParserTests(unittest.TestCase):
    def test_mutating_diff_normalizes_workspace_and_preserves_external_paths(self) -> None:
        mp = "/var/lib/crab/bundles/sbx-1/rootfs"
        raw = "\n".join(
            [
                f"M\t/\t{mp}",
                f"M\t/\t{mp}/app",
                f"+\tF\t{mp}/app/a.txt",
                f"M\tF\t{mp}/app/sub/b.py",
                f"-\tF\t{mp}/app/old\\0040name.txt",
                f"R\tF\t{mp}/app/before.py\t{mp}/app/after.py",
                f"+\tF\t{mp}/data/result.parquet",
                f"M\tF\t{mp}/etc/nginx/nginx.conf",
            ]
        )
        keys, truncated = parse_exec_zfs_write_keys(
            raw, mountpoint=mp, workspace_dir="/app", max_keys=1024
        )
        self.assertFalse(truncated)
        self.assertEqual(
            keys,
            [
                "/data/result.parquet",
                "/etc/nginx/nginx.conf",
                "a.txt",
                "after.py",
                "before.py",
                "old name.txt",
                "sub/b.py",
            ],
        )

    def test_readonly_inspection_ignores_dir_mtime_tmp_pycache_and_shell_history(self) -> None:
        mp = "/var/lib/crab/bundles/sbx-2/rootfs"
        raw = "\n".join(
            [
                f"M\t/\t{mp}",
                f"M\t/\t{mp}/app",
                f"M\t/\t{mp}/tmp",
                f"+\tF\t{mp}/tmp/pytest-of-root/tmp123",
                f"+\tF\t{mp}/var/tmp/cc123.s",
                f"+\tF\t{mp}/app/pkg/__pycache__/mod.cpython-312.pyc",
                f"+\tF\t{mp}/app/legacy.pyo",
                f"M\tF\t{mp}/root/.bash_history",
                f"M\tF\t{mp}/root/.python_history",
            ]
        )
        keys, truncated = parse_exec_zfs_write_keys(
            raw, mountpoint=mp, workspace_dir="/app", max_keys=1024
        )
        self.assertFalse(truncated)
        self.assertEqual(keys, [])

    def test_max_keys_overflow_and_unlimited(self) -> None:
        mp = "/mnt/rootfs"
        raw = "\n".join(f"+\tF\t{mp}/app/f{i}.txt" for i in range(5))
        keys_cap, trunc_cap = parse_exec_zfs_write_keys(
            raw, mountpoint=mp, workspace_dir="/app", max_keys=3
        )
        self.assertEqual(keys_cap, [])
        self.assertTrue(trunc_cap)

        keys_unlim, trunc_unlim = parse_exec_zfs_write_keys(
            raw, mountpoint=mp, workspace_dir="/app", max_keys=None
        )
        self.assertFalse(trunc_unlim)
        self.assertEqual(len(keys_unlim), 5)


class ZfsProviderExecTrackingLifecycleTests(unittest.TestCase):
    def test_begin_and_finish_always_destroy_transient_snapshot_including_on_abort(self) -> None:
        recorded: list[list[str]] = []
        mp = "/var/lib/crab/bundles/sbx-live/rootfs"

        def run_cmd(cmd: list[str], **_: object) -> CommandResult:
            recorded.append(list(cmd))
            if cmd[:3] == ["zfs", "diff", "-FH"]:
                return CommandResult(
                    command=tuple(cmd),
                    returncode=0,
                    stdout=f"+\tF\t{mp}/app/out.txt\nM\t/\t{mp}/app\n",
                )
            return CommandResult(command=tuple(cmd), returncode=0)

        provider = ZfsProvider(
            dataset_prefix="tank/crab",
            runtime_name="runc",
            run_command=run_cmd,
            run_status=lambda *_a, **_kw: None,  # type: ignore[arg-type]
            dataset_resolver=lambda sid: f"tank/crab/{sid}",
            rootfs_resolver=lambda _sid: Path(mp),
            zfs_bin="zfs",
            async_destroy=False,
        )
        sid = SandboxId("sbx-live")
        snap = provider.begin_exec_write_tracking(sid)
        self.assertIsNotNone(snap)
        keys, trunc = provider.finish_exec_write_tracking(
            sid, snap, workspace_dir="/app", max_keys=64, collect_diff=True
        )
        self.assertFalse(trunc)
        self.assertEqual(keys, ["out.txt"])
        self.assertEqual(recorded[0][:2], ["zfs", "snapshot"])
        self.assertEqual(recorded[1][:3], ["zfs", "diff", "-FH"])
        self.assertEqual(recorded[2][:2], ["zfs", "destroy"])
        self.assertEqual(recorded[0][2], recorded[2][2])

        # Timeout/abort path (`collect_diff=False`) still destroys transient snapshot.
        recorded.clear()
        snap2 = provider.begin_exec_write_tracking(sid)
        keys2, trunc2 = provider.finish_exec_write_tracking(
            sid, snap2, workspace_dir="/app", collect_diff=False
        )
        self.assertEqual(keys2, [])
        self.assertTrue(trunc2)
        self.assertEqual([c[:2] for c in recorded], [["zfs", "snapshot"], ["zfs", "destroy"]])


class DaemonExecWriteKeysRouteTests(unittest.TestCase):
    def test_daemon_exec_surfaces_write_keys_and_cleans_up_on_timeout(self) -> None:
        destroyed: list[str] = []

        class _FakeRuntime:
            name = "runc"
            should_timeout = False

            def begin_exec_write_tracking(self, _sid: SandboxId):
                return "agx-exec-fixed"

            def finish_exec_write_tracking(
                self, _sid: SandboxId, snap_id, *, workspace_dir="/work", max_keys=1024, collect_diff=True
            ):
                destroyed.append(f"{snap_id}:{collect_diff}:{workspace_dir}:{max_keys}")
                if not collect_diff:
                    return ([], True)
                return (["src/fix.py"], False)

            def exec(self, _sid: SandboxId, argv: list[str], **_kw: object) -> SandboxExecResult:
                if self.should_timeout:
                    raise SandboxExecTimeout(argv, 5.0, stdout="part", stderr="")
                return SandboxExecResult(args=tuple(argv), returncode=0, stdout="ok", stderr="")

        fake_rt = _FakeRuntime()
        fake_daemon = SimpleNamespace(require_engine=lambda: SimpleNamespace(runtime=fake_rt))
        routes = daemon_server._Routes(fake_daemon)
        out_plain = routes.exec_sandbox({"argv": ["true"]}, sandbox_id="sbx-1")
        self.assertNotIn("write_keys", out_plain["result"])
        self.assertEqual(destroyed, [])

        out_tracked = routes.exec_sandbox(
            {
                "argv": ["sh", "-lc", "echo hi > src/fix.py"],
                "cwd": "/app",
                "track_write_keys": True,
                "workspace_dir": "/app",
                "max_write_keys": "unlimited",
            },
            sandbox_id="sbx-1",
        )
        self.assertEqual(out_tracked["result"]["write_keys"], ["src/fix.py"])
        self.assertFalse(out_tracked["result"]["write_keys_truncated"])
        self.assertEqual(destroyed, ["agx-exec-fixed:True:/app:None"])

        destroyed.clear()
        fake_rt.should_timeout = True
        with self.assertRaises(SandboxExecTimeout):
            routes.exec_sandbox(
                {"argv": ["sleep", "10"], "track_write_keys": True, "workspace_dir": "/app"},
                sandbox_id="sbx-1",
            )
        self.assertEqual(destroyed, ["agx-exec-fixed:False:/app:1024"])

    def test_zfs_diff_concurrency_semaphore_and_snapshot_unmount_retry(self) -> None:
        import concurrent.futures
        import threading
        import time
        from unittest import mock
        from crab.ids import CheckpointId
        from crab.runtime.zfs_provider import ZfsProvider

        in_flight = 0
        peak_in_flight = 0
        lock = threading.Lock()

        def _slow_diff(cmd, **_kw):
            nonlocal in_flight, peak_in_flight
            if cmd[:3] == ["zfs", "diff", "-FH"]:
                with lock:
                    in_flight += 1
                    peak_in_flight = max(peak_in_flight, in_flight)
                try:
                    time.sleep(0.02)
                finally:
                    with lock:
                        in_flight -= 1
                mp = (_kw.get("metadata") or {}).get("mountpoint", "/mnt/sbx")
                return CommandResult(command=tuple(cmd), returncode=0, stdout=f"+\tF\t{mp}/app/a.py\n", stderr="")
            return CommandResult(command=tuple(cmd), returncode=0, stdout="", stderr="")

        prov1 = ZfsProvider(
            dataset_prefix="crab-tank/sandboxes",
            runtime_name="runc",
            run_command=_slow_diff,
            run_status=lambda *_a, **_kw: CommandResult(command=(), returncode=0, stdout="", stderr=""),
            dataset_resolver=lambda sid: f"crab-tank/sandboxes/{sid}",
            rootfs_resolver=lambda sid: Path(f"/mnt/{sid}"),
            zfs_diff_max_concurrency=1,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [
                pool.submit(
                    prov1.finish_exec_write_tracking,
                    SandboxId(f"sbx-{i}"),
                    CheckpointId(f"agx-exec-{i}"),
                    workspace_dir="/app",
                )
                for i in range(8)
            ]
            for f in futs:
                keys, truncated = f.result()
                self.assertEqual(keys, ["a.py"])
                self.assertFalse(truncated)
        self.assertEqual(peak_in_flight, 1)

        # Verify bounded concurrency = 2 allows >1 but never exceeds 2
        peak_in_flight = 0
        prov2 = ZfsProvider(
            dataset_prefix="crab-tank/sandboxes",
            runtime_name="runc",
            run_command=_slow_diff,
            run_status=lambda *_a, **_kw: CommandResult(command=(), returncode=0, stdout="", stderr=""),
            dataset_resolver=lambda sid: f"crab-tank/sandboxes/{sid}",
            rootfs_resolver=lambda sid: Path(f"/mnt/{sid}"),
            zfs_diff_max_concurrency=2,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [
                pool.submit(
                    prov2.finish_exec_write_tracking,
                    SandboxId(f"sbx-{i}"),
                    CheckpointId(f"agx-exec-{i}"),
                    workspace_dir="/app",
                )
                for i in range(8)
            ]
            for f in futs:
                f.result()
        self.assertLessEqual(peak_in_flight, 2)

        # Verify destroy_dataset unmounts .zfs/snapshot/* automounts on busy and retries once
        destroy_calls: list[list[str]] = []

        def _busy_then_ok(cmd, **_kw):
            destroy_calls.append(list(cmd))
            if len(destroy_calls) == 1:
                return CommandResult(
                    command=tuple(cmd),
                    returncode=1,
                    stdout="",
                    stderr="cannot destroy 'crab-tank/sandboxes/crab-d3': dataset is busy",
                )
            return CommandResult(command=tuple(cmd), returncode=0, stdout="", stderr="")

        prov_dst = ZfsProvider(
            dataset_prefix="crab-tank/sandboxes",
            runtime_name="runc",
            run_command=_busy_then_ok,
            run_status=lambda *_a, **_kw: CommandResult(command=(), returncode=0, stdout="", stderr=""),
            dataset_resolver=lambda sid: f"crab-tank/sandboxes/{sid}",
            rootfs_resolver=lambda sid: Path(f"/var/lib/crab/runtime/bundles/{sid}/rootfs"),
        )
        fake_mounts = (
            "crab-tank/sandboxes/crab-d3@snap1 "
            "/var/lib/crab/runtime/bundles/crab-d3/rootfs/.zfs/snapshot/snap1 zfs ro 0 0\n"
            "crab-tank/sandboxes/crab-d3@snap2 "
            "/var/lib/crab/runtime/bundles/crab-d3/rootfs/.zfs/snapshot/snap2 zfs ro 0 0\n"
            "crab-tank/sandboxes/crab-other@snap1 "
            "/var/lib/crab/runtime/bundles/crab-other/rootfs/.zfs/snapshot/snap1 zfs ro 0 0\n"
        )
        unmounted_mps: list[str] = []

        def _fake_umount(argv, **_kw):
            unmounted_mps.append(argv[-1])
            return mock.MagicMock(returncode=0)

        with mock.patch("crab.runtime.zfs_provider.Path.is_file", return_value=True), \
             mock.patch("crab.runtime.zfs_provider.Path.read_text", return_value=fake_mounts), \
             mock.patch("crab.runtime.zfs_provider.subprocess.run", side_effect=_fake_umount):
            prov_dst.destroy_dataset(
                "crab-tank/sandboxes/crab-d3",
                operation="sandbox.zfs_destroy",
                sandbox_id=SandboxId("crab-d3"),
            )
        self.assertEqual(len(destroy_calls), 2)
        self.assertEqual(
            unmounted_mps,
            [
                "/var/lib/crab/runtime/bundles/crab-d3/rootfs/.zfs/snapshot/snap2",
                "/var/lib/crab/runtime/bundles/crab-d3/rootfs/.zfs/snapshot/snap1",
            ],
        )

    def test_pr12_review_fast_detach_single_snap_sync_retry_and_octal_unescape(self) -> None:
        from pathlib import Path
        from unittest import mock

        from crab.ids import CheckpointId, SandboxId
        from crab.runtime.zfs_provider import (
            ZfsProvider,
            _DATASET_DESTROY_BUSY_RETRIES,
            _find_zfs_snapshot_automounts,
        )

        # 1. Linux /proc/mounts 3-digit octal unescaping (\040 space, \134 backslash) + single-snap '@' matching
        octal_mounts = (
            "crab-tank/sandboxes/crab-d3@agx-exec-1 "
            "/var/lib/crab/runtime/bundles/crab-d3/rootfs/.zfs/snapshot/agx-exec-1 zfs ro 0 0\n"
            "crab-tank/sandboxes/crab-d3@snap\\040with\\134esc "
            "/var/lib/crab/runtime/bundles/crab-d3/rootfs/.zfs/snapshot/snap\\040with\\134esc zfs ro 0 0\n"
            "crab-tank/sandboxes/crab-d3@agx-exec-2 "
            "/var/lib/crab/runtime/bundles/crab-d3/rootfs/.zfs/snapshot/agx-exec-2 zfs ro 0 0\n"
        )
        matched_single = _find_zfs_snapshot_automounts(
            "crab-tank/sandboxes/crab-d3@agx-exec-1",
            rootfs_path=Path("/var/lib/crab/runtime/bundles/crab-d3/rootfs"),
            mounts_text=octal_mounts,
        )
        self.assertEqual(
            matched_single,
            ["/var/lib/crab/runtime/bundles/crab-d3/rootfs/.zfs/snapshot/agx-exec-1"],
        )
        matched_all = _find_zfs_snapshot_automounts(
            "crab-tank/sandboxes/crab-d3",
            rootfs_path=Path("/var/lib/crab/runtime/bundles/crab-d3/rootfs"),
            mounts_text=octal_mounts,
        )
        self.assertIn(
            "/var/lib/crab/runtime/bundles/crab-d3/rootfs/.zfs/snapshot/snap with\\esc",
            matched_all,
        )

        # 2. _unmount_for_detach unmounts snapshot automounts on "target is busy" and stays on fast path
        detach_cmds: list[list[str]] = []

        def _detach_cmd(cmd, **_kw):
            detach_cmds.append(list(cmd))
            if cmd[:3] == ["zfs", "unmount", "-f"] and sum(1 for c in detach_cmds if c[:3] == ["zfs", "unmount", "-f"]) == 1:
                return CommandResult(command=tuple(cmd), returncode=1, stdout="", stderr="umount: target is busy")
            return CommandResult(command=tuple(cmd), returncode=0, stdout="", stderr="")

        prov_detach = ZfsProvider(
            dataset_prefix="crab-tank/sandboxes",
            runtime_name="runc",
            run_command=_detach_cmd,
            run_status=lambda *_a, **_kw: CommandResult(command=(), returncode=0, stdout="", stderr=""),
            dataset_resolver=lambda sid: f"crab-tank/sandboxes/{sid}",
            rootfs_resolver=lambda sid: Path(f"/var/lib/crab/runtime/bundles/{sid}/rootfs"),
        )
        detach_unmounts: list[str] = []
        with mock.patch("crab.runtime.zfs_provider.Path.is_file", return_value=True), \
             mock.patch("crab.runtime.zfs_provider.Path.read_text", return_value=octal_mounts), \
             mock.patch("crab.runtime.zfs_provider.time.sleep"), \
             mock.patch(
                 "crab.runtime.zfs_provider.subprocess.run",
                 side_effect=lambda argv, **_kw: (detach_unmounts.append(argv[-1]) or mock.MagicMock(returncode=0)),
             ):
            state = prov_detach._unmount_for_detach(SandboxId("crab-d3"), "crab-tank/sandboxes/crab-d3")
        self.assertEqual(state, "unmounted")
        self.assertEqual(len(detach_unmounts), 3)

        # 3. finish_exec_write_tracking & destroy_snapshot_ref unmount busy single snapshot and retry
        snap_cmds: list[list[str]] = []

        def _snap_cmd(cmd, **_kw):
            snap_cmds.append(list(cmd))
            if cmd[:2] == ["zfs", "diff"]:
                return CommandResult(
                    command=tuple(cmd),
                    returncode=0,
                    stdout="+\tF\t/var/lib/crab/runtime/bundles/crab-d3/rootfs/app/out.txt\n",
                    stderr="",
                )
            if cmd[:2] == ["zfs", "destroy"] and sum(1 for c in snap_cmds if c == list(cmd)) == 1:
                return CommandResult(command=tuple(cmd), returncode=1, stdout="", stderr="dataset is busy")
            return CommandResult(command=tuple(cmd), returncode=0, stdout="", stderr="")

        prov_snap = ZfsProvider(
            dataset_prefix="crab-tank/sandboxes",
            runtime_name="runc",
            run_command=_snap_cmd,
            run_status=lambda *_a, **_kw: CommandResult(command=(), returncode=0, stdout="", stderr=""),
            dataset_resolver=lambda sid: f"crab-tank/sandboxes/{sid}",
            rootfs_resolver=lambda sid: Path(f"/var/lib/crab/runtime/bundles/{sid}/rootfs"),
        )
        exec_unmounts: list[str] = []
        with mock.patch("crab.runtime.zfs_provider.Path.is_file", return_value=True), \
             mock.patch("crab.runtime.zfs_provider.Path.read_text", return_value=octal_mounts), \
             mock.patch(
                 "crab.runtime.zfs_provider.subprocess.run",
                 side_effect=lambda argv, **_kw: (exec_unmounts.append(argv[-1]) or mock.MagicMock(returncode=0)),
             ):
            keys, truncated = prov_snap.finish_exec_write_tracking(
                SandboxId("crab-d3"), CheckpointId("agx-exec-1"), workspace_dir="/app"
            )
            prov_snap.destroy_snapshot_ref("zfs:crab-tank/sandboxes/crab-d3@agx-exec-2")
        self.assertFalse(truncated)
        self.assertEqual(keys, ["out.txt"])
        self.assertEqual(
            exec_unmounts,
            [
                "/var/lib/crab/runtime/bundles/crab-d3/rootfs/.zfs/snapshot/agx-exec-1",
                "/var/lib/crab/runtime/bundles/crab-d3/rootfs/.zfs/snapshot/agx-exec-2",
            ],
        )
        self.assertEqual(
            sum(1 for c in snap_cmds if c == ["zfs", "destroy", "crab-tank/sandboxes/crab-d3@agx-exec-1"]),
            2,
        )
        self.assertEqual(
            sum(1 for c in snap_cmds if c == ["zfs", "destroy", "crab-tank/sandboxes/crab-d3@agx-exec-2"]),
            2,
        )

        # 4. _destroy_dataset_sync retries one final time after the last busy unmount; non-zero umount isn't counted
        sync_attempts = 0

        def _sync_cmd(cmd, **_kw):
            nonlocal sync_attempts
            sync_attempts += 1
            if sync_attempts <= _DATASET_DESTROY_BUSY_RETRIES:
                return CommandResult(command=tuple(cmd), returncode=1, stdout="", stderr="Dataset Is Busy")
            return CommandResult(command=tuple(cmd), returncode=0, stdout="", stderr="")

        prov_sync = ZfsProvider(
            dataset_prefix="crab-tank/sandboxes",
            runtime_name="runc",
            run_command=_sync_cmd,
            run_status=lambda *_a, **_kw: CommandResult(command=(), returncode=0, stdout="", stderr=""),
            dataset_resolver=lambda sid: f"crab-tank/sandboxes/{sid}",
            rootfs_resolver=lambda sid: Path(f"/var/lib/crab/runtime/bundles/{sid}/rootfs"),
        )
        with mock.patch("crab.runtime.zfs_provider.Path.is_file", return_value=True), \
             mock.patch("crab.runtime.zfs_provider.Path.read_text", return_value=octal_mounts), \
             mock.patch("crab.runtime.zfs_provider.time.sleep"), \
             mock.patch("crab.runtime.zfs_provider.subprocess.run", return_value=mock.MagicMock(returncode=1)):
            self.assertEqual(
                prov_sync._unmount_snapshot_automounts("crab-tank/sandboxes/crab-d3", sandbox_id=SandboxId("crab-d3")),
                0,
            )
            prov_sync._destroy_dataset_sync(SandboxId("crab-d3"), "crab-tank/sandboxes/crab-d3")
        self.assertEqual(sync_attempts, _DATASET_DESTROY_BUSY_RETRIES + 1)


if __name__ == "__main__":
    unittest.main()
