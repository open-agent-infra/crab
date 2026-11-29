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


if __name__ == "__main__":
    unittest.main()
