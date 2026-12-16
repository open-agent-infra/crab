from __future__ import annotations

import concurrent.futures
import os
import shutil
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace

from crab.daemon import server as daemon_server
from crab.errors import SandboxExecTimeout
from crab.ids import SandboxId
from crab.models import SandboxExecResult
from crab.runtime.rw_sets import (
    kernel_mkdev,
    normalize_exec_dir_scan_key,
    normalize_exec_neg_read_key,
    normalize_exec_read_key,
    normalize_exec_rw_sets,
    normalize_exec_rw_sets_full,
    normalize_workspace_root,
    parse_max_rw_keys,
)


class ExecRwSetsNormalizationTests(unittest.TestCase):
    def test_normalizes_workspace_reads_writes_and_dir_scans(self) -> None:
        reads, writes, dirs, truncated = normalize_exec_rw_sets(
            raw_reads=[
                "/usr/lib/python3.12/os.py",
                "/lib/x86_64-linux-gnu/libc.so.6",
                "/etc/ld.so.cache",
                "/tmp/scratch.txt",
                "/app/src/parser.py",
                "/app/pyproject.toml",
                "/app/pkg/__pycache__/mod.cpython-312.pyc",
                "/app/.agenux/state.json",
                "/outside/readonly.conf",
            ],
            raw_writes=[
                "/app/src/parser.py",
                "/app/sub/new.txt",
                "/tmp/ephemeral.tmp",
                "/app/pkg/__pycache__/mod.cpython-312.pyc",
                "/root/.bash_history",
                "/data/result.parquet",
                "/etc/nginx/nginx.conf",
            ],
            raw_dirs=[
                "/usr/bin",
                "/app",
                "/app/src",
                "/app/pkg/__pycache__",
                "/tmp",
            ],
            workspace_dir="/app",
            max_keys=1024,
        )
        self.assertFalse(truncated)
        self.assertEqual(reads, ["pyproject.toml", "src/parser.py"])
        self.assertEqual(
            writes,
            [
                "/data/result.parquet",
                "/etc/nginx/nginx.conf",
                "src/parser.py",
                "sub/new.txt",
            ],
        )
        self.assertEqual(dirs, [".", "src"])

    def test_max_rw_keys_cap_and_unlimited_policy(self) -> None:
        raw_reads = [f"/work/f{i}.py" for i in range(5)]
        reads_cap, writes_cap, dirs_cap, trunc_cap = normalize_exec_rw_sets(
            raw_reads, [], [], workspace_dir="/work", max_keys=3
        )
        self.assertTrue(trunc_cap)
        self.assertEqual(reads_cap, [])
        self.assertEqual(writes_cap, [])
        self.assertEqual(dirs_cap, [])

        reads_unlim, writes_unlim, dirs_unlim, trunc_unlim = normalize_exec_rw_sets(
            raw_reads, [], ["/work"], workspace_dir="/work", max_keys=None
        )
        self.assertFalse(trunc_unlim)
        self.assertEqual(len(reads_unlim), 5)
        self.assertEqual(writes_unlim, [])
        self.assertEqual(dirs_unlim, ["."])

        self.assertIsNone(parse_max_rw_keys("unlimited"))
        self.assertIsNone(parse_max_rw_keys(None))
        self.assertEqual(parse_max_rw_keys(64), 64)
        with self.assertRaises(ValueError):
            parse_max_rw_keys(-1)
        with self.assertRaises(ValueError):
            parse_max_rw_keys(True)

    def test_root_workspace_still_filters_system_library_noise(self) -> None:
        self.assertIsNone(normalize_exec_read_key("/usr/bin/python3", "/"))
        self.assertIsNone(normalize_exec_read_key("/etc/ld.so.cache", "/"))
        self.assertEqual(normalize_exec_read_key("/custom/file.txt", "/"), "/custom/file.txt")
        self.assertEqual(normalize_exec_dir_scan_key("/", "/"), ".")
        self.assertEqual(normalize_exec_dir_scan_key("/custom", "/"), "/custom")
        self.assertIsNone(normalize_exec_dir_scan_key("/usr/lib", "/"))

    def test_kernel_mkdev_encodes_12_20_bits_including_high_minors(self) -> None:
        # Minor > 255 has split bits in glibc/Linux userspace st_dev, whereas
        # kernel struct super_block::s_dev uses (major << 20) | minor.
        if hasattr(os, "makedev"):
            st_dev = os.makedev(0, 300)
            self.assertEqual(kernel_mkdev(st_dev), 300)
            st_dev2 = os.makedev(8, 17)
            self.assertEqual(kernel_mkdev(st_dev2), (8 << 20) | 17)

    def test_neg_read_keys_and_include_tmp_writes_policy(self) -> None:
        reads, writes, dirs, neg_reads, truncated = normalize_exec_rw_sets_full(
            raw_reads=["/work/a.py"],
            raw_writes=["/work/out.txt", "/tmp/shared_cache.json", "/var/tmp/state.db", "/tmp"],
            raw_dirs=["/work"],
            raw_neg_reads=[
                "/usr/local/bin/foo",
                "/tmp/missing.tmp",
                "/work/missing.cfg",
                "/work/sub/header.h",
                "/work",
            ],
            workspace_dir="/work",
            max_keys=1024,
            include_tmp_writes=False,
        )
        self.assertFalse(truncated)
        self.assertEqual(reads, ["a.py"])
        self.assertEqual(writes, ["out.txt"])
        self.assertEqual(dirs, ["."])
        self.assertEqual(neg_reads, ["missing.cfg", "sub/header.h"])
        self.assertIsNone(normalize_exec_neg_read_key("/usr/bin/missing", "/work"))

        _r2, writes_tmp, _d2, neg_tmp, trunc2 = normalize_exec_rw_sets_full(
            raw_reads=[],
            raw_writes=[
                "/work/out.txt",
                "/tmp/shared_cache.json",
                "/tmp/__pycache__/shared_mod.pyc",
                "/tmp/.agenux/cache.json",
                "/var/tmp/state.db",
                "/tmp",
                "/var/tmp",
            ],
            raw_dirs=[],
            raw_neg_reads=["/work/absent.txt"],
            workspace_dir="/work",
            max_keys=1024,
            include_tmp_writes=True,
        )
        self.assertFalse(trunc2)
        self.assertEqual(
            writes_tmp,
            [
                "/tmp/.agenux/cache.json",
                "/tmp/__pycache__/shared_mod.pyc",
                "/tmp/shared_cache.json",
                "/var/tmp/state.db",
                "out.txt",
            ],
        )
        self.assertEqual(neg_tmp, ["absent.txt"])

        r_cap, w_cap, d_cap, n_cap, trunc_cap = normalize_exec_rw_sets_full(
            [], [], [], [f"/work/m{i}.h" for i in range(4)], workspace_dir="/work", max_keys=2
        )
        self.assertTrue(trunc_cap)
        self.assertEqual((r_cap, w_cap, d_cap, n_cap), ([], [], [], []))

    def test_surrogates_and_workspace_root_canonicalization(self) -> None:
        from crab.runtime.zfs_provider import parse_exec_zfs_write_keys

        # Non-UTF-8 raw bytes decoded via surrogateescape must conservatively truncate.
        r, w, d, n, trunc = normalize_exec_rw_sets_full(
            raw_reads=["/work/bad_\udc80.txt"],
            raw_writes=[],
            raw_dirs=[],
            workspace_dir="/work",
        )
        self.assertTrue(trunc)
        self.assertEqual((r, w, d, n), ([], [], [], []))

        # Real OpenZFS octal escapes: invalid raw UTF-8 byte \0200 must decode
        # via surrogateescape and conservatively truncate, while valid multibyte
        # UTF-8 octal escapes (\0303\0251 -> 'é') round-trip cleanly.
        zw, ztrunc = parse_exec_zfs_write_keys(
            "+\tF\t/mnt/rootfs/work/bad_\\0200.txt\n",
            mountpoint="/mnt/rootfs",
            workspace_dir="/work",
        )
        self.assertTrue(ztrunc)
        self.assertEqual(zw, [])

        zw_utf8, ztrunc_utf8 = parse_exec_zfs_write_keys(
            "+\tF\t/mnt/rootfs/work/caf\\0303\\0251.txt\n",
            mountpoint="/mnt/rootfs",
            workspace_dir="/work",
        )
        self.assertFalse(ztrunc_utf8)
        self.assertEqual(zw_utf8, ["café.txt"])

        # Explicit /tmp/ws workspace must preserve workspace writes in ZFS diff too.
        zw_tmpws, ztrunc_tmpws = parse_exec_zfs_write_keys(
            "+\tF\t/mnt/rootfs/tmp/ws/out.txt\n+\tF\t/mnt/rootfs/tmp/other.txt\n",
            mountpoint="/mnt/rootfs",
            workspace_dir="/tmp/ws",
            include_tmp_writes=False,
        )
        self.assertFalse(ztrunc_tmpws)
        self.assertEqual(zw_tmpws, ["out.txt"])

        self.assertEqual(normalize_workspace_root("/work/"), "/work")
        self.assertEqual(normalize_workspace_root("/work/a/../b/"), "/work/b")
        self.assertEqual(normalize_workspace_root("/work/dir "), "/work/dir ")
        self.assertEqual(normalize_workspace_root("work/"), "/work")
        self.assertEqual(normalize_workspace_root("//"), "/")
        self.assertEqual(normalize_workspace_root(""), "/work")


class DaemonExecRwSetsRouteTests(unittest.TestCase):
    def test_btf_vfs_skips_zfs_snapshots_and_surfaces_rw_sets(self) -> None:
        zfs_calls: list[str] = []
        exec_calls: list[dict[str, object]] = []

        class _FakeRwRuntime:
            name = "runc"

            def begin_exec_write_tracking(self, _sid: SandboxId):
                zfs_calls.append("begin")
                return "agx-exec-should-not-run"

            def finish_exec_write_tracking(self, _sid: SandboxId, _snap, **_kw):
                zfs_calls.append("finish")
                return ([], False)

            def exec(self, _sid: SandboxId, argv: list[str], **kw: object) -> SandboxExecResult:
                exec_calls.append(dict(kw))
                return SandboxExecResult(
                    args=tuple(argv),
                    returncode=0,
                    stdout="ok",
                    stderr="",
                    write_keys=("src/fix.py",),
                    write_keys_truncated=False,
                    net_read_keys=("pyproject.toml", "src/fix.py"),
                    net_write_keys=("src/fix.py",),
                    dir_scan_keys=(".", "src"),
                    neg_read_keys=("optional.cfg",),
                    rw_sets_truncated=False,
                    rw_sets_backend="btf_vfs",
                    rw_sets_exact=True,
                    ringbuf_drops=0,
                    rw_sets_metrics={"begin_ms": 0.1, "end_ms": 0.1, "zfs_fallback_used": False},
                )

        fake_daemon = SimpleNamespace(require_engine=lambda: SimpleNamespace(runtime=_FakeRwRuntime()))
        routes = daemon_server._Routes(fake_daemon)
        out = routes.exec_sandbox(
            {
                "argv": ["sh", "-c", "sed -i 's/a/b/' src/fix.py"],
                "cwd": "/app",
                "track_rw_sets": True,
                "track_write_keys": True,
                "workspace_dir": "/app",
                "max_rw_keys": "unlimited",
                "include_tmp_writes": True,
            },
            sandbox_id="sbx-rw-1",
        )
        res = out["result"]
        self.assertEqual(zfs_calls, [])
        self.assertEqual(res["net_read_keys"], ["pyproject.toml", "src/fix.py"])
        self.assertEqual(res["net_write_keys"], ["src/fix.py"])
        self.assertEqual(res["write_keys"], ["src/fix.py"])
        self.assertEqual(res["dir_scan_keys"], [".", "src"])
        self.assertEqual(res["neg_read_keys"], ["optional.cfg"])
        self.assertEqual(res["rw_sets_backend"], "btf_vfs")
        self.assertTrue(res["rw_sets_exact"])
        self.assertFalse(res["rw_sets_truncated"])
        self.assertEqual(res["ringbuf_drops"], 0)
        self.assertIsNone(exec_calls[0]["max_rw_keys"])
        self.assertTrue(exec_calls[0]["include_tmp_writes"])

    def test_ringbuf_drops_and_fallback_surface_honest_uncertainty(self) -> None:
        class _DropRuntime:
            name = "runc"

            def exec(self, _sid: SandboxId, argv: list[str], **kw: object) -> SandboxExecResult:
                if kw.get("force_rw_backend") == "tracepoint_fallback":
                    return SandboxExecResult(
                        args=tuple(argv),
                        returncode=0,
                        net_read_keys=("a.py",),
                        net_write_keys=("out.txt",),
                        dir_scan_keys=(".",),
                        rw_sets_truncated=False,
                        rw_sets_backend="tracepoint_fallback",
                        rw_sets_exact=False,
                        ringbuf_drops=0,
                    )
                return SandboxExecResult(
                    args=tuple(argv),
                    returncode=0,
                    net_read_keys=(),
                    net_write_keys=(),
                    dir_scan_keys=(),
                    rw_sets_truncated=True,
                    rw_sets_backend="btf_vfs",
                    rw_sets_exact=False,
                    ringbuf_drops=42,
                )

        fake_daemon = SimpleNamespace(require_engine=lambda: SimpleNamespace(runtime=_DropRuntime()))
        routes = daemon_server._Routes(fake_daemon)

        out_drop = routes.exec_sandbox(
            {"argv": ["true"], "track_rw_sets": True, "track_write_keys": True},
            sandbox_id="sbx-drop",
        )
        self.assertTrue(out_drop["result"]["rw_sets_truncated"])
        self.assertFalse(out_drop["result"]["rw_sets_exact"])
        self.assertTrue(out_drop["result"]["write_keys_truncated"])
        self.assertEqual(out_drop["result"]["ringbuf_drops"], 42)

        out_fb = routes.exec_sandbox(
            {"argv": ["true"], "track_rw_sets": True, "force_rw_backend": "tracepoint_fallback"},
            sandbox_id="sbx-fb",
        )
        self.assertEqual(out_fb["result"]["rw_sets_backend"], "tracepoint_fallback")
        self.assertFalse(out_fb["result"]["rw_sets_exact"])
        self.assertEqual(out_fb["result"]["net_write_keys"], ["out.txt"])

        with self.assertRaises(daemon_server._BadRequest):
            routes.exec_sandbox(
                {"argv": ["true"], "track_rw_sets": True, "force_rw_backend": "bogus"},
                sandbox_id="sbx-bad",
            )

    def test_legacy_track_write_keys_forwards_include_tmp_writes(self) -> None:
        finish_calls: list[dict[str, object]] = []

        class _LegacyRuntime:
            name = "runc"

            def begin_exec_write_tracking(self, _sid: SandboxId):
                return "snap-legacy"

            def finish_exec_write_tracking(self, _sid: SandboxId, _snap, **kw: object):
                finish_calls.append(dict(kw))
                return (["/tmp/shared.txt"], False)

            def exec(self, _sid: SandboxId, argv: list[str], **_kw: object) -> SandboxExecResult:
                return SandboxExecResult(args=tuple(argv), returncode=0, stdout="", stderr="")

        fake_daemon = SimpleNamespace(require_engine=lambda: SimpleNamespace(runtime=_LegacyRuntime()))
        routes = daemon_server._Routes(fake_daemon)
        out = routes.exec_sandbox(
            {
                "argv": ["true"],
                "track_write_keys": True,
                "include_tmp_writes": True,
                "workspace_dir": "/work/",
            },
            sandbox_id="sbx-legacy-tmp",
        )
        self.assertEqual(out["result"]["write_keys"], ["/tmp/shared.txt"])
        self.assertEqual(len(finish_calls), 1)
        self.assertTrue(finish_calls[0].get("include_tmp_writes"))
        self.assertEqual(finish_calls[0].get("workspace_dir"), "/work")


class RuncRuntimeRwCleanupUnitTests(unittest.TestCase):
    def test_timeout_always_ends_rw_session_without_leaking(self) -> None:
        from unittest import mock

        from crab.runtime.runc import RuncRuntime, RuncRuntimePaths

        ended: list[tuple[int, bool]] = []
        zfs_finished: list[bool] = []

        class _StubInspector:
            def capabilities(self):
                return {"btf_vfs_available": True, "helper_running": True, "rw_schema_version": 2}

            def begin_exec_rw(self, **_kw):
                return {"ok": True, "exec_id": 77, "backend": "btf_vfs"}

            def end_exec_rw(self, exec_id: int, *, collect: bool = True):
                ended.append((exec_id, collect))
                return {
                    "ok": True,
                    "exec_id": exec_id,
                    "backend": "btf_vfs",
                    "ringbuf_drops": 0,
                    "reads": [],
                    "writes": [],
                    "dirs": [],
                    "neg_reads": [],
                }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = RuncRuntimePaths(
                bundle_root=root / "bundles",
                state_root=root / "state",
                checkpoint_root=root / "checkpoints",
                metadata_root=root / "meta",
            )
            rt = RuncRuntime(paths=paths, host_inspector_client=_StubInspector())  # type: ignore[arg-type]
            sid = SandboxId("sbx-timeout-rw")
            (paths.bundle_root / str(sid) / "rootfs" / "work").mkdir(parents=True)
            scope = rt._prepare_exec_scope(sid, timeout_s=None)
            cg_dir = root / "fake-cg"
            cg_dir.mkdir()
            from dataclasses import replace as _dc_replace

            scope = _dc_replace(scope, cgroup_name="exec-test", cgroup_path=cg_dir)

            class _TimingOutProc:
                returncode = None

                def communicate(self, timeout=None):
                    raise subprocess.TimeoutExpired(["runc", "exec"], timeout or 0.1)

                def poll(self):
                    return None

            import subprocess

            with (
                mock.patch.object(rt, "_prepare_exec_scope", return_value=scope),
                mock.patch.object(rt, "_ensure_exec_rw_cgroup", return_value=(scope, False)),
                mock.patch.object(rt, "begin_exec_write_tracking", side_effect=lambda _s: zfs_finished.append(False) or "snap"),
                mock.patch.object(rt, "finish_exec_write_tracking", side_effect=lambda *_a, **_kw: (zfs_finished.append(True) or ([], True))),
                mock.patch("crab.runtime.runc.subprocess.Popen", return_value=_TimingOutProc()),
                mock.patch.object(rt, "_abort_exec_process", return_value=("", "", None)),
                mock.patch.object(rt, "_mark_isolated_exec_filesystem_changed"),
            ):
                with self.assertRaises(SandboxExecTimeout):
                    rt.exec(
                        sid,
                        ["sleep", "10"],
                        timeout_s=0.1,
                        track_rw_sets=True,
                        workspace_dir="/work",
                    )

            # btf_vfs skipped ZFS snapshot entirely, and end_exec_rw(77, collect=False) ran in finally!
            self.assertEqual(zfs_finished, [])
            self.assertEqual(ended, [(77, False)])

    def test_explicit_tmp_workspace_preserves_workspace_keys(self) -> None:
        reads, writes, dirs, trunc = normalize_exec_rw_sets(
            raw_reads=["/tmp/ws/a.txt", "/tmp/other.txt"],
            raw_writes=["/tmp/ws/b.txt", "/tmp/other.txt"],
            raw_dirs=["/tmp/ws", "/tmp/ws/sub", "/tmp"],
            workspace_dir="/tmp/ws",
            max_keys=1024,
        )
        self.assertFalse(trunc)
        self.assertEqual(reads, ["a.txt"])
        self.assertEqual(writes, ["b.txt"])
        self.assertEqual(dirs, [".", "sub"])

    def test_remote_unlimited_and_batch_action_checkpoint_propagation(self) -> None:
        from crab.remote_engine import RuntimeProxy, _SystemShim
        from crab.sandbox import Sandbox

        sent: list[tuple[str, dict]] = []

        class _FakeClient:
            def post_json(self, path, payload, timeout_seconds=60.0):
                sent.append((path, dict(payload)))
                if path.endswith("/checkpoints"):
                    return {
                        "ok": True,
                        "checkpoint_id": payload.get("checkpoint_id"),
                        "status": "succeeded",
                        "metadata": {"checkpoint_materialization": "full", "physical_checkpoint_created": True},
                    }
                if path.endswith("/action"):
                    return {
                        "ok": True,
                        "exec": {
                            "returncode": 0,
                            "stdout": "ok",
                            "stderr": "",
                            "net_read_keys": ["a.py"],
                            "net_write_keys": ["b.py"],
                            "dir_scan_keys": ["."],
                            "neg_read_keys": ["missing.cfg"],
                            "rw_sets_truncated": False,
                            "rw_sets_backend": "btf_vfs",
                            "rw_sets_exact": True,
                            "ringbuf_drops": 0,
                        },
                        "checkpoint_status": "succeeded",
                        "checkpoint_id": payload.get("checkpoint_id"),
                    }
                return {
                    "ok": True,
                    "result": {
                        "returncode": 0,
                        "stdout": "ok",
                        "stderr": "",
                        "net_read_keys": ["a.py"],
                        "net_write_keys": ["b.py"],
                        "dir_scan_keys": ["."],
                        "rw_sets_truncated": False,
                        "rw_sets_backend": "btf_vfs",
                        "rw_sets_exact": True,
                        "ringbuf_drops": 0,
                    },
                }

        client = _FakeClient()
        proxy = RuntimeProxy(client, name="runc")  # type: ignore[arg-type]
        proxy_res = proxy.exec(
            SandboxId("sbx-rem"),
            ["true"],
            track_rw_sets=True,
            max_rw_keys=None,
            workspace_dir="/work",
        )
        self.assertEqual(sent[-1][0], "/sandboxes/sbx-rem/exec")
        self.assertEqual(sent[-1][1]["max_rw_keys"], "unlimited")
        # Older daemon response omitting neg_read_keys must downgrade rw_sets_exact to False.
        self.assertFalse(proxy_res.rw_sets_exact)

        # Verify legacy track_write_keys=True forwards include_tmp_writes=True over RPC.
        proxy.exec(
            SandboxId("sbx-rem"),
            ["true"],
            track_write_keys=True,
            include_tmp_writes=True,
            workspace_dir="/work",
        )
        self.assertTrue(sent[-1][1].get("include_tmp_writes"))

        # Verify _SystemShim.checkpoint_requested works with manifest.metadata
        shim = _SystemShim(client)  # type: ignore[arg-type]
        ckpt_res = shim.checkpoint_requested(SandboxId("sbx-rem"), checkpoint_id="ckpt-123")
        self.assertEqual(str(ckpt_res.checkpoint_id), "ckpt-123")
        self.assertIsNotNone(ckpt_res.manifest)
        self.assertEqual(ckpt_res.manifest.metadata["checkpoint_materialization"], "full")

        # Verify Sandbox.commands.run uses batch_action when remote + track_rw_sets + checkpoint=True
        sbx = Sandbox.__new__(Sandbox)
        sbx._sandbox_id = SandboxId("sbx-rem")
        sbx._auto_checkpoint = False
        sbx._last_checkpoint_id = None
        sbx._command_env = lambda overrides=None: dict(overrides) if overrides else None  # type: ignore[method-assign]
        sbx._engine = SimpleNamespace(runtime=proxy, system=shim)
        from crab.sandbox import _CommandsNamespace

        sbx.commands = _CommandsNamespace(sbx)
        action = sbx.commands.run(
            "true",
            track_rw_sets=True,
            max_rw_keys="unlimited",
            include_tmp_writes=True,
            checkpoint=True,
        )
        self.assertEqual(sent[-1][0], "/sandboxes/sbx-rem/action")
        self.assertTrue(sent[-1][1]["exec"]["track_rw_sets"])
        self.assertEqual(sent[-1][1]["exec"]["max_rw_keys"], "unlimited")
        self.assertTrue(sent[-1][1]["exec"]["include_tmp_writes"])
        self.assertEqual(action.net_read_keys, ["a.py"])
        self.assertEqual(action.net_write_keys, ["b.py"])
        self.assertEqual(action.dir_scan_keys, ["."])
        self.assertEqual(action.neg_read_keys, ["missing.cfg"])
        self.assertIsNotNone(action.checkpoint)


def _can_run_real_ebpf_runc_zfs_tests() -> bool:
    if os.name != "posix" or os.geteuid() != 0:
        return False
    if not Path("/sys/kernel/btf/vmlinux").is_file():
        return False
    if shutil.which("runc") is None or shutil.which("zfs") is None:
        return False
    helper = Path(__file__).resolve().parents[1] / "crab" / "host_inspector" / "bpf" / "fs_monitor"
    vfs_obj = Path(__file__).resolve().parents[1] / "crab" / "host_inspector" / "bpf" / "fs_monitor_vfs.bpf.o"
    return helper.is_file() and vfs_obj.is_file()


def _detect_zfs_pool() -> str | None:
    import subprocess

    res = subprocess.run(["zpool", "list", "-H", "-o", "name"], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return None
    pools = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    if not pools:
        return None
    return "crab" if "crab" in pools else pools[0]


@unittest.skipUnless(
    _can_run_real_ebpf_runc_zfs_tests() and _detect_zfs_pool() is not None,
    "requires root, Linux BTF (/sys/kernel/btf/vmlinux), runc, zfs pool, and built fs_monitor",
)
class RealKernelEbpfVfsRwSetsIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import subprocess
        from crab.engine import Engine, EngineConfig
        from crab.sandbox import Sandbox

        pool = _detect_zfs_pool()
        assert pool is not None
        cls._zfs_prefix = f"{pool}/crab-rw-test-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        exists = subprocess.run(
            ["zfs", "list", "-H", "-o", "name", cls._zfs_prefix],
            capture_output=True,
            text=True,
            check=False,
        )
        if exists.returncode == 0:
            raise RuntimeError(f"Refusing to reuse existing ZFS dataset {cls._zfs_prefix}")
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="crab-rw-int-")
        root = Path(cls._tmpdir.name)
        cfg = EngineConfig(
            runtime="runc",
            filesystem_backend="zfs",
            zfs_dataset_prefix=cls._zfs_prefix,
            storage_root=root / "storage",
            runtime_root=root / "runtime",
            enable_interceptor=False,
            enable_sandbox_network=False,
            host_inspector_launch_mode="thread",
            host_inspector_port=0,
        )
        cls._engine = Engine.start(cfg)
        cls._sbx = Sandbox(
            image="python:3.12-slim",
            engine=cls._engine,
            network=False,
        )
        cls._sbx.commands.run(
            "mkdir -p /work/src/deep/nested/dir && "
            "printf 'alpha\\n' > /work/src/a.py && "
            "printf 'beta needle\\n' > /work/src/deep/b.py && "
            "printf 'old_content\\n' > /work/target.txt && "
            "printf 'preexisting_del\\n' > /work/pre_del.txt && "
            "python3 -c \"open('/work/data.db','wb').write(b'HEADER01' + b'X'*4096)\"",
            check=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        import subprocess

        try:
            cls._sbx.kill()
        except Exception:
            pass
        try:
            cls._engine.stop()
        except Exception:
            pass
        try:
            list_res = subprocess.run(
                ["zfs", "list", "-H", "-o", "name"],
                check=False,
                capture_output=True,
                text=True,
            )
            for ds in (list_res.stdout or "").splitlines():
                ds = ds.strip()
                if ds == cls._zfs_prefix or ds.startswith(cls._zfs_prefix + "/") or ds.startswith(cls._zfs_prefix + "-cache-"):
                    subprocess.run(["zfs", "destroy", "-rf", ds], check=False, capture_output=True)
        except Exception:
            pass
        cls._tmpdir.cleanup()

    def test_01_mmap_read_and_mmap_shared_write(self) -> None:
        # Pure mmap read (PROT_READ, MAP_PRIVATE) with -I (so sys.path[0] doesn't listdir /work)
        # -> net_read_keys only, net_write_keys == [], dir_scan_keys == []
        r_read = self._sbx.commands.run(
            "python3 -I -c \""
            "import mmap\n"
            "with open('/work/data.db', 'rb') as f:\n"
            "  mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)\n"
            "  assert mm[:8] == b'HEADER01'\n"
            "  mm.close()\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertEqual(r_read.rw_sets_backend, "btf_vfs")
        self.assertTrue(r_read.rw_sets_exact)
        self.assertEqual(r_read.ringbuf_drops, 0)
        self.assertIn("data.db", r_read.net_read_keys or [])
        self.assertEqual(r_read.net_write_keys, [])
        self.assertEqual(r_read.dir_scan_keys, [])
        self.assertFalse(bool((r_read.rw_sets_metrics or {}).get("zfs_fallback_used")))

        # mmap shared write (PROT_WRITE, MAP_SHARED) -> detected in net_write_keys!
        r_write = self._sbx.commands.run(
            "python3 -c \""
            "import mmap\n"
            "with open('/work/data.db', 'r+b') as f:\n"
            "  mm = mmap.mmap(f.fileno(), 0, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ|mmap.PROT_WRITE)\n"
            "  mm[0:4] = b'MODI'\n"
            "  mm.flush()\n"
            "  mm.close()\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            verify_writes_with_zfs=True,
            check=True,
        )
        self.assertEqual(r_write.rw_sets_backend, "btf_vfs")
        self.assertTrue(r_write.rw_sets_exact)
        self.assertIn("data.db", r_write.net_read_keys or [])
        self.assertIn("data.db", r_write.net_write_keys or [])
        self.assertTrue(r_write.zfs_write_keys_match)

    def test_02_ordwr_without_write_stays_strictly_in_read_set(self) -> None:
        r = self._sbx.commands.run(
            "python3 -c \""
            "import os\n"
            "fd = os.open('/work/data.db', os.O_RDWR)\n"
            "data = os.read(fd, 16)\n"
            "assert len(data) == 16\n"
            "os.close(fd)\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            verify_writes_with_zfs=True,
            check=True,
        )
        self.assertEqual(r.rw_sets_backend, "btf_vfs")
        self.assertTrue(r.rw_sets_exact)
        self.assertEqual(r.net_read_keys, ["data.db"])
        self.assertEqual(r.net_write_keys, [])
        self.assertTrue(r.zfs_write_keys_match)

    def test_03_relative_openat_short_lived_subshells_and_deep_path_over_200_bytes(self) -> None:
        long_sub = "/".join([f"segment_{i:02d}_abcdefghij" for i in range(10)])
        self._sbx.commands.run(
            f"mkdir -p /work/{long_sub} && printf 'deep_val\\n' > /work/{long_sub}/leaf_file.txt",
            check=True,
        )
        r = self._sbx.commands.run(
            f"sh -c 'cd /work/src/deep && cat b.py >/dev/null && grep -q alpha ../a.py && cat /work/{long_sub}/leaf_file.txt >/dev/null'",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertTrue(r.rw_sets_exact)
        expected_deep = f"{long_sub}/leaf_file.txt"
        self.assertGreater(len(expected_deep), 200)
        self.assertIn("src/a.py", r.net_read_keys or [])
        self.assertIn("src/deep/b.py", r.net_read_keys or [])
        self.assertIn(expected_deep, r.net_read_keys or [])
        self.assertEqual(r.net_write_keys, [])

    def test_04_net_effect_temp_cancellation_sed_atomic_and_preexisting_unlink(self) -> None:
        # 4a. Same-command create+write+read+unlink AND create+rename_to_new+unlink -> empty!
        r_ephem = self._sbx.commands.run(
            "python3 -c \""
            "import os\n"
            "with open('/work/tmp1.scratch', 'w') as f: f.write('hello')\n"
            "assert open('/work/tmp1.scratch').read() == 'hello'\n"
            "os.unlink('/work/tmp1.scratch')\n"
            "with open('/work/tmp2.scratch', 'w') as f: f.write('world')\n"
            "os.rename('/work/tmp2.scratch', '/work/tmp3.scratch')\n"
            "os.unlink('/work/tmp3.scratch')\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            verify_writes_with_zfs=True,
            check=True,
        )
        self.assertTrue(r_ephem.rw_sets_exact)
        self.assertEqual(r_ephem.net_read_keys, [])
        self.assertEqual(r_ephem.net_write_keys, [])
        self.assertTrue(r_ephem.zfs_write_keys_match)

        # 4b. sed -i atomic temp -> rename -> target.txt: temp cancelled, target in read+write!
        r_sed = self._sbx.commands.run(
            "sed -i 's/old_content/new_content/' /work/target.txt",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            verify_writes_with_zfs=True,
            check=True,
        )
        self.assertTrue(r_sed.rw_sets_exact)
        self.assertEqual(r_sed.net_read_keys, ["target.txt"])
        self.assertEqual(r_sed.net_write_keys, ["target.txt"])
        self.assertTrue(r_sed.zfs_write_keys_match)

        # 4c. open(preexisting, O_WRONLY|O_CREAT|O_TRUNC) + unlink -> must remain in net_write_keys!
        r_pre_del = self._sbx.commands.run(
            "python3 -c \""
            "import os\n"
            "fd = os.open('/work/pre_del.txt', os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)\n"
            "os.write(fd, b'bye')\n"
            "os.close(fd)\n"
            "os.unlink('/work/pre_del.txt')\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            verify_writes_with_zfs=True,
            check=True,
        )
        self.assertTrue(r_pre_del.rw_sets_exact)
        self.assertEqual(r_pre_del.net_write_keys, ["pre_del.txt"])
        self.assertTrue(r_pre_del.zfs_write_keys_match)

    def test_05_dir_scan_vs_dirfd_openat_no_false_positive(self) -> None:
        # Opening a directory solely as dirfd for openat (NO getdents64) -> dir_scan_keys == []
        r_dirfd = self._sbx.commands.run(
            "python3 -c \""
            "import os\n"
            "dfd = os.open('/work/src', os.O_RDONLY | os.O_DIRECTORY)\n"
            "fd = os.open('a.py', os.O_RDONLY, dir_fd=dfd)\n"
            "os.read(fd, 64)\n"
            "os.close(fd)\n"
            "os.close(dfd)\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertTrue(r_dirfd.rw_sets_exact)
        self.assertEqual(r_dirfd.net_read_keys, ["src/a.py"])
        self.assertEqual(r_dirfd.dir_scan_keys, [])

        # Explicit directory scan via ls / os.listdir -> populates '.' and 'src'
        r_ls = self._sbx.commands.run(
            "ls /work /work/src >/dev/null",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertTrue(r_ls.rw_sets_exact)
        self.assertIn(".", r_ls.dir_scan_keys or [])
        self.assertIn("src", r_ls.dir_scan_keys or [])

    def test_06_concurrent_exec_and_noisy_background_isolation(self) -> None:
        self._sbx.commands.run(
            "printf 'bg\\n' > /work/bg_read.txt && "
            "printf 'left\\n' > /work/conc_left.txt && "
            "printf 'right\\n' > /work/conc_right.txt",
            check=True,
        )
        # Launch noisy detached background daemon reading bg_read.txt and writing bg_write.txt
        self._sbx.commands.run(
            "nohup sh -c 'echo $$ > /tmp/bg_noise.pid; for i in $(seq 1 80); do cat /work/bg_read.txt >/dev/null; echo $i >> /work/bg_write.txt; sleep 0.01; done' >/dev/null 2>&1 &",
            detach=True,
            check=True,
        )
        time.sleep(0.05)

        def _run_left():
            return self._sbx.commands.run(
                "sh -c 'cat /work/conc_left.txt >/dev/null; sleep 0.15; echo L > /work/conc_left_out.txt'",
                cwd="/work",
                track_rw_sets=True,
                workspace_dir="/work",
                check=True,
            )

        def _run_right():
            return self._sbx.commands.run(
                "sh -c 'cat /work/conc_right.txt >/dev/null; sleep 0.15; echo R > /work/conc_right_out.txt'",
                cwd="/work",
                track_rw_sets=True,
                workspace_dir="/work",
                check=True,
            )

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f_left = pool.submit(_run_left)
                f_right = pool.submit(_run_right)
                res_left = f_left.result()
                res_right = f_right.result()
        finally:
            self._sbx.commands.run(
                "if [ -f /tmp/bg_noise.pid ]; then kill $(cat /tmp/bg_noise.pid) 2>/dev/null || true; rm -f /tmp/bg_noise.pid; fi",
                check=False,
            )

        self.assertEqual(res_left.net_read_keys, ["conc_left.txt"])
        self.assertEqual(res_left.net_write_keys, ["conc_left_out.txt"])
        self.assertEqual(res_right.net_read_keys, ["conc_right.txt"])
        self.assertEqual(res_right.net_write_keys, ["conc_right_out.txt"])

    def test_07_forced_tracepoint_fallback_mode(self) -> None:
        r_fb = self._sbx.commands.run(
            "sh -c 'cat /work/src/a.py >/dev/null; echo fb > /work/fb_out.txt'",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            force_rw_backend="tracepoint_fallback",
            check=True,
        )
        self.assertEqual(r_fb.rw_sets_backend, "tracepoint_fallback")
        self.assertFalse(r_fb.rw_sets_exact)
        self.assertIn("fb_out.txt", r_fb.net_write_keys or [])
        self.assertTrue(bool((r_fb.rw_sets_metrics or {}).get("zfs_fallback_used")))

    def test_08_rename_algebra_unlinked_fd_ftruncate_chmod_and_dirty_preservation(self) -> None:
        self._sbx.commands.run(
            "printf 'origA\\n' > /work/ren_a.txt && "
            "printf 'origB\\n' > /work/ren_b.txt && "
            "printf '0123456789\\n' > /work/ftrunc_me.txt && "
            "printf 'perm\\n' > /work/chmod_me.txt && "
            "printf 'ro\\n' > /work/zero_w.txt",
            check=True,
        )

        # 8a. Rename existing A -> new B, then read B => A must be in net_read_keys!
        r_ren_read = self._sbx.commands.run(
            "python3 -I -c \""
            "import os\n"
            "os.rename('/work/ren_a.txt', '/work/ren_a_moved.txt')\n"
            "assert open('/work/ren_a_moved.txt').read() == 'origA\\n'\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            verify_writes_with_zfs=True,
            check=True,
        )
        self.assertTrue(r_ren_read.rw_sets_exact)
        self.assertEqual(r_ren_read.net_read_keys, ["ren_a.txt"])
        self.assertEqual(sorted(r_ren_read.net_write_keys or []), ["ren_a.txt", "ren_a_moved.txt"])
        self.assertTrue(r_ren_read.zfs_write_keys_match)

        # 8b. Create temp -> rename over existing B -> read B => B must NOT be in net_read_keys!
        r_rep_read = self._sbx.commands.run(
            "python3 -I -c \""
            "import os\n"
            "open('/work/ren_tmp.txt', 'w').write('fresh\\n')\n"
            "os.rename('/work/ren_tmp.txt', '/work/ren_b.txt')\n"
            "assert open('/work/ren_b.txt').read() == 'fresh\\n'\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            verify_writes_with_zfs=True,
            check=True,
        )
        self.assertTrue(r_rep_read.rw_sets_exact)
        self.assertEqual(r_rep_read.net_read_keys, [])
        self.assertEqual(r_rep_read.net_write_keys, ["ren_b.txt"])
        self.assertTrue(r_rep_read.zfs_write_keys_match)

        # 8c. Create -> open -> unlink -> write(fd) => deleted ephemeral file must NOT resurrect!
        r_unlinked = self._sbx.commands.run(
            "python3 -I -c \""
            "import os\n"
            "fd = os.open('/work/ghost_fd.tmp', os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)\n"
            "os.unlink('/work/ghost_fd.tmp')\n"
            "os.write(fd, b'still open after unlink')\n"
            "os.close(fd)\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            verify_writes_with_zfs=True,
            check=True,
        )
        self.assertTrue(r_unlinked.rw_sets_exact)
        self.assertEqual(r_unlinked.net_write_keys, [])
        self.assertTrue(r_unlinked.zfs_write_keys_match)

        # 8d. Nonzero ftruncate(fd, 5) then read => file stays in BOTH net_read_keys AND net_write_keys!
        r_ftrunc = self._sbx.commands.run(
            "python3 -I -c \""
            "import os\n"
            "fd = os.open('/work/ftrunc_me.txt', os.O_RDWR)\n"
            "os.ftruncate(fd, 5)\n"
            "assert os.pread(fd, 5, 0) == b'01234'\n"
            "os.close(fd)\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            verify_writes_with_zfs=True,
            check=True,
        )
        self.assertTrue(r_ftrunc.rw_sets_exact)
        self.assertEqual(r_ftrunc.net_read_keys, ["ftrunc_me.txt"])
        self.assertEqual(r_ftrunc.net_write_keys, ["ftrunc_me.txt"])
        self.assertTrue(r_ftrunc.zfs_write_keys_match)

        # 8e. Zero-byte write and failed write on read-only fd must NOT mark file written!
        r_zero = self._sbx.commands.run(
            "python3 -I -c \""
            "import os\n"
            "fd = os.open('/work/zero_w.txt', os.O_RDWR)\n"
            "assert os.write(fd, b'') == 0\n"
            "os.close(fd)\n"
            "rfd = os.open('/work/zero_w.txt', os.O_RDONLY)\n"
            "try:\n"
            "  os.write(rfd, b'fail')\n"
            "except OSError:\n"
            "  pass\n"
            "os.close(rfd)\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertTrue(r_zero.rw_sets_exact)
        self.assertEqual(r_zero.net_write_keys, [])

        # 8f. Metadata mutation (chmod) must be captured in net_write_keys!
        r_chmod = self._sbx.commands.run(
            "chmod 0755 /work/chmod_me.txt",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            verify_writes_with_zfs=True,
            check=True,
        )
        self.assertTrue(r_chmod.rw_sets_exact)
        self.assertEqual(r_chmod.net_write_keys, ["chmod_me.txt"])
        self.assertTrue(r_chmod.zfs_write_keys_match)

        # 8g. Writing and truncating scratch files under /tmp must stay suppressed
        # without producing unmatched-inode uncertainty on non-/tmp workspaces.
        r_tmp_write = self._sbx.commands.run(
            "python3 -I -c \""
            "import os\n"
            "open('/work/src/a.py').read()\n"
            "fd = os.open('/tmp/crab_scratch_test.bin', os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)\n"
            "os.write(fd, b'hello tmp scratch')\n"
            "os.ftruncate(fd, 0)\n"
            "os.close(fd)\n"
            "os.unlink('/tmp/crab_scratch_test.bin')\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertTrue(r_tmp_write.rw_sets_exact)
        self.assertEqual(r_tmp_write.net_read_keys, ["src/a.py"])
        self.assertEqual(r_tmp_write.net_write_keys, [])

        # 8h. Conservative dirty-state preservation: read-only child-cgroup exec still marks
        # filesystem_changed=True on the host inspector so checkpoints are never falsely clean!
        from crab.models import utc_now

        self._engine.system.inspector.mark_checkpoint_complete(
            self._sbx.sandbox_id, at=utc_now(), process=False, filesystem=True
        )
        self._sbx.commands.run(
            "cat /work/src/a.py >/dev/null",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        snap = self._engine.system.inspector.inspect(self._sbx.sandbox_id)
        self.assertTrue(snap.filesystem_changed)

    def test_09_occ_soundness_stat_enoent_symlink_touch_copy_hardlink_and_tmp(self) -> None:
        self._sbx.commands.run(
            "printf 'stat_target\\n' > /work/stat_only.txt && "
            "printf 'noexec\\n' > /work/noexec_script.sh && chmod 0644 /work/noexec_script.sh && "
            "printf 'copy_source_payload_0123456789\\n' > /work/copy_src.bin && "
            "printf 'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxx\\n' > /work/copy_dst.bin && "
            "printf 'touch_target\\n' > /work/touch_me.txt && "
            "printf 'hardlink_shared\\n' > /work/hl_orig.txt && ln -f /work/hl_orig.txt /work/hl_hidden.txt && "
            "printf 'single_link\\n' > /work/hl_single.txt && "
            "ln -sfn src/a.py /work/sym_a.py && "
            "ln -sfn src/deep /work/sym_dir && "
            "ln -sfn missing_leaf_target.txt /work/dangling_sym.txt",
            check=True,
        )

        # 9a. Metadata-only reads: stat (without open), faccessat (even on -EACCES!), and readlink.
        r_meta = self._sbx.commands.run(
            "python3 -I -c \""
            "import os\n"
            "st = os.stat('/work/stat_only.txt')\n"
            "assert st.st_size > 0\n"
            "assert os.access('/work/noexec_script.sh', os.X_OK) is False\n"
            "assert os.readlink('/work/sym_a.py') == 'src/a.py'\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertTrue(r_meta.rw_sets_exact)
        self.assertIn("stat_only.txt", r_meta.net_read_keys or [])
        self.assertIn("noexec_script.sh", r_meta.net_read_keys or [])
        self.assertIn("sym_a.py", r_meta.net_read_keys or [])
        self.assertEqual(r_meta.net_write_keys, [])

        # 9b. Workspace -ENOENT (neg_read_keys) + Net-Effect algebra:
        #     - pure ENOENT via stat + open -> in neg_read_keys (and NO $PATH / /usr noise)
        #     - ENOENT -> create -> in BOTH neg_read_keys AND net_write_keys
        #     - create -> unlink -> ENOENT -> in NEITHER neg_read_keys NOR net_write_keys
        r_neg = self._sbx.commands.run(
            "python3 -I -c \""
            "import os\n"
            "assert not os.path.exists('/work/missing_flag.cfg')\n"
            "try:\n"
            "  open('/work/missing_open.txt', 'r')\n"
            "except FileNotFoundError:\n"
            "  pass\n"
            "if not os.path.exists('/work/lazy_init.txt'):\n"
            "  open('/work/lazy_init.txt', 'w').write('init\\n')\n"
            "open('/work/ephem_neg.txt', 'w').write('tmp\\n')\n"
            "os.unlink('/work/ephem_neg.txt')\n"
            "assert not os.path.exists('/work/ephem_neg.txt')\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            verify_writes_with_zfs=True,
            check=True,
        )
        self.assertTrue(r_neg.rw_sets_exact)
        self.assertTrue(r_neg.zfs_write_keys_match)
        self.assertIn("missing_flag.cfg", r_neg.neg_read_keys or [])
        self.assertIn("missing_open.txt", r_neg.neg_read_keys or [])
        self.assertIn("lazy_init.txt", r_neg.neg_read_keys or [])
        self.assertIn("lazy_init.txt", r_neg.net_write_keys or [])
        self.assertNotIn("ephem_neg.txt", r_neg.neg_read_keys or [])
        self.assertNotIn("ephem_neg.txt", r_neg.net_write_keys or [])
        for k in r_neg.neg_read_keys or []:
            self.assertFalse(k.startswith("/"), f"unexpected non-workspace neg_read_key: {k}")

        # 9c. Symlink traversal (file & dir symlinks) + symlinked/dangling -ENOENT resolution.
        r_sym = self._sbx.commands.run(
            "python3 -I -c \""
            "import os\n"
            "assert open('/work/sym_a.py').read() == 'alpha\\n'\n"
            "assert 'needle' in open('/work/sym_dir/b.py').read()\n"
            "assert not os.path.exists('/work/sym_dir/no_such_header.h')\n"
            "assert not os.path.exists('/work/dangling_sym.txt')\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertTrue(r_sym.rw_sets_exact)
        self.assertIn("sym_a.py", r_sym.net_read_keys or [])
        self.assertIn("src/a.py", r_sym.net_read_keys or [])
        self.assertIn("sym_dir", r_sym.net_read_keys or [])
        self.assertIn("src/deep/b.py", r_sym.net_read_keys or [])
        self.assertIn("dangling_sym.txt", r_sym.net_read_keys or [])
        self.assertIn("src/deep/no_such_header.h", r_sym.neg_read_keys or [])
        self.assertIn("missing_leaf_target.txt", r_sym.neg_read_keys or [])

        # 9d. touch (utimensat) + zero-copy copy_file_range without O_TRUNC.
        r_touch = self._sbx.commands.run(
            "touch /work/touch_me.txt",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            verify_writes_with_zfs=True,
            check=True,
        )
        self.assertTrue(r_touch.rw_sets_exact)
        self.assertEqual(r_touch.net_write_keys, ["touch_me.txt"])
        self.assertTrue(r_touch.zfs_write_keys_match)

        r_cfr = self._sbx.commands.run(
            "python3 -I -c \""
            "import os\n"
            "src = os.open('/work/copy_src.bin', os.O_RDONLY)\n"
            "dst = os.open('/work/copy_dst.bin', os.O_WRONLY)\n"
            "n = os.copy_file_range(src, dst, 16)\n"
            "assert n == 16\n"
            "os.close(src)\n"
            "os.close(dst)\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            verify_writes_with_zfs=True,
            check=True,
        )
        self.assertTrue(r_cfr.rw_sets_exact)
        self.assertIn("copy_src.bin", r_cfr.net_read_keys or [])
        self.assertEqual(r_cfr.net_write_keys, ["copy_dst.bin"])
        self.assertTrue(r_cfr.zfs_write_keys_match)

        # 9e. Pre-existing hardlink overwrite -> conservative rw_sets_exact=False;
        #     in-exec link(a, b) + write(b) -> exact rw_sets_exact=True with BOTH aliases!
        r_hl_pre = self._sbx.commands.run(
            "python3 -I -c \""
            "import os\n"
            "fd = os.open('/work/hl_orig.txt', os.O_WRONLY)\n"
            "os.write(fd, b'mutated\\n')\n"
            "os.close(fd)\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertEqual(r_hl_pre.rw_sets_backend, "btf_vfs")
        self.assertFalse(r_hl_pre.rw_sets_exact)

        # Note: ZFS `zfs diff -FH` resolves only one primary parent path per
        # dnode and misses secondary hardlink names; btf_vfs accurately reports
        # BOTH aliases (hl_single.txt and hl_in_exec.txt) with rw_sets_exact=True.
        r_hl_in = self._sbx.commands.run(
            "python3 -I -c \""
            "import os\n"
            "os.link('/work/hl_single.txt', '/work/hl_in_exec.txt')\n"
            "fd = os.open('/work/hl_in_exec.txt', os.O_WRONLY)\n"
            "os.write(fd, b'both\\n')\n"
            "os.close(fd)\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertTrue(r_hl_in.rw_sets_exact)
        self.assertEqual(sorted(r_hl_in.net_write_keys or []), ["hl_in_exec.txt", "hl_single.txt"])

        # 9f. io_uring_setup conservative downgrade (if allowed by seccomp/kernel, must set rw_sets_exact=False).
        r_uring = self._sbx.commands.run(
            "python3 -I -c \""
            "import ctypes, os\n"
            "libc = ctypes.CDLL(None, use_errno=True)\n"
            "params = (ctypes.c_byte * 120)()\n"
            "fd = libc.syscall(425, 4, params)\n"
            "if fd >= 0:\n"
            "  os.close(fd)\n"
            "  print('CREATED')\n"
            "else:\n"
            "  print('BLOCKED', ctypes.get_errno())\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        if "CREATED" in r_uring.stdout:
            self.assertFalse(r_uring.rw_sets_exact)
        else:
            self.assertIn("BLOCKED", r_uring.stdout)

        # 9g. Opt-in include_tmp_writes=True retains surviving /tmp writes (including
        #     /tmp/__pycache__/*.pyc) while cancelling ephemeral /tmp scratch.
        try:
            r_tmp = self._sbx.commands.run(
                "python3 -I -c \""
                "import os\n"
                "open('/tmp/shared_artifact.txt', 'w').write('persist\\n')\n"
                "os.makedirs('/tmp/__pycache__', exist_ok=True)\n"
                "open('/tmp/__pycache__/shared_mod.pyc', 'wb').write(b'pyc')\n"
                "open('/tmp/ephem_scratch.txt', 'w').write('gone\\n')\n"
                "os.unlink('/tmp/ephem_scratch.txt')\n"
                "\"",
                cwd="/work",
                track_rw_sets=True,
                workspace_dir="/work",
                include_tmp_writes=True,
                verify_writes_with_zfs=True,
                check=True,
            )
            self.assertTrue(r_tmp.rw_sets_exact)
            self.assertIn("/tmp/shared_artifact.txt", r_tmp.net_write_keys or [])
            self.assertIn("/tmp/__pycache__/shared_mod.pyc", r_tmp.net_write_keys or [])
            self.assertNotIn("/tmp/ephem_scratch.txt", r_tmp.net_write_keys or [])
            self.assertTrue(r_tmp.zfs_write_keys_match)
        finally:
            self._sbx.commands.run("rm -rf /tmp/shared_artifact.txt /tmp/__pycache__", check=False)

        # 9h. Negative lookup with missing intermediate + ".." must stop at the missing
        #     component and MUST NOT poison pre-existence state of a later unlinked file.
        self._sbx.commands.run("printf 'flag\\n' > /work/unlink_after_neg.txt", check=True)
        r_neg_dotdot = self._sbx.commands.run(
            "python3 -I -c \""
            "import os\n"
            "assert not os.path.exists('/work/missing_dir_x/../unlink_after_neg.txt')\n"
            "os.unlink('/work/unlink_after_neg.txt')\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            verify_writes_with_zfs=True,
            check=True,
        )
        self.assertTrue(r_neg_dotdot.rw_sets_exact)
        self.assertTrue(r_neg_dotdot.zfs_write_keys_match)
        self.assertIn("missing_dir_x", r_neg_dotdot.neg_read_keys or [])
        self.assertNotIn("unlink_after_neg.txt", r_neg_dotdot.neg_read_keys or [])
        self.assertIn("unlink_after_neg.txt", r_neg_dotdot.net_write_keys or [])

        # 9i. Symlink followed by ".." in a negative lookup must expand symlink BEFORE "..":
        #     /work/sym_dir -> src/deep, so /work/sym_dir/../missing_sibling.h -> src/missing_sibling.h.
        r_sym_dotdot = self._sbx.commands.run(
            "python3 -I -c \""
            "import os\n"
            "assert not os.path.exists('/work/sym_dir/../missing_sibling.h')\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertTrue(r_sym_dotdot.rw_sets_exact)
        self.assertIn("src/missing_sibling.h", r_sym_dotdot.neg_read_keys or [])
        self.assertNotIn("missing_sibling.h", r_sym_dotdot.neg_read_keys or [])

        # 9j. Pre-existing hardlink open(a) -> unlink(a) -> write(fd) drops nlink 2->1
        #     with 0 bound paths; must conservatively set rw_sets_exact=False.
        self._sbx.commands.run(
            "printf 'hl2\\n' > /work/hl_unlnk_a.txt && ln -f /work/hl_unlnk_a.txt /work/hl_unlnk_b.txt",
            check=True,
        )
        r_hl_unlnk = self._sbx.commands.run(
            "python3 -I -c \""
            "import os\n"
            "fd = os.open('/work/hl_unlnk_a.txt', os.O_WRONLY)\n"
            "os.unlink('/work/hl_unlnk_a.txt')\n"
            "os.write(fd, b'mutated_via_unlinked_fd\\n')\n"
            "os.close(fd)\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertEqual(r_hl_unlnk.rw_sets_backend, "btf_vfs")
        self.assertFalse(r_hl_unlnk.rw_sets_exact)

        # 9k. Statting two hardlink aliases of the same inode must record BOTH aliases in net_read_keys.
        self._sbx.commands.run(
            "printf 'hl_read\\n' > /work/hl_read_a.txt && ln -f /work/hl_read_a.txt /work/hl_read_b.txt",
            check=True,
        )
        r_hl_read = self._sbx.commands.run(
            "python3 -I -c \""
            "import os\n"
            "os.stat('/work/hl_read_a.txt')\n"
            "os.stat('/work/hl_read_b.txt')\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertTrue(r_hl_read.rw_sets_exact)
        self.assertIn("hl_read_a.txt", r_hl_read.net_read_keys or [])
        self.assertIn("hl_read_b.txt", r_hl_read.net_read_keys or [])

        # 9l. Positive openat(O_PATH) bypasses security_file_open and must still enter net_read_keys.
        self._sbx.commands.run("printf 'opath\\n' > /work/opath_probe.txt", check=True)
        r_opath = self._sbx.commands.run(
            "python3 -I -c \""
            "import os\n"
            "fd = os.open('/work/opath_probe.txt', os.O_PATH)\n"
            "os.close(fd)\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertTrue(r_opath.rw_sets_exact)
        self.assertIn("opath_probe.txt", r_opath.net_read_keys or [])
        self.assertEqual(r_opath.net_write_keys, [])

        # 9m. Directory chmod/chown/xattr must conservatively set rw_sets_exact=False.
        self._sbx.commands.run("mkdir -p /work/chmod_dir", check=True)
        r_dir_chmod = self._sbx.commands.run(
            "chmod 0750 /work/chmod_dir",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertEqual(r_dir_chmod.rw_sets_backend, "btf_vfs")
        self.assertFalse(r_dir_chmod.rw_sets_exact)

        # 9n. open(a) -> unlink(a) -> fchmod(fd) on pre-existing hardlink b uses an
        #     unhashed dentry; must NOT rebind a and must conservatively set rw_sets_exact=False.
        self._sbx.commands.run(
            "printf 'hlf\\n' > /work/hl_fchmod_a.txt && ln -f /work/hl_fchmod_a.txt /work/hl_fchmod_b.txt",
            check=True,
        )
        r_hl_fchmod = self._sbx.commands.run(
            "python3 -I -c \""
            "import os\n"
            "fd = os.open('/work/hl_fchmod_a.txt', os.O_RDONLY)\n"
            "os.unlink('/work/hl_fchmod_a.txt')\n"
            "os.fchmod(fd, 0o600)\n"
            "os.close(fd)\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertEqual(r_hl_fchmod.rw_sets_backend, "btf_vfs")
        self.assertFalse(r_hl_fchmod.rw_sets_exact)

        # 9o. Standalone link(a, b) mutates a's st_nlink/ctime and creates b:
        #     BOTH a and b must appear in net_write_keys with rw_sets_exact=True.
        self._sbx.commands.run("printf 'solo\\n' > /work/link_src.txt", check=True)
        r_link_only = self._sbx.commands.run(
            "python3 -I -c \"import os; os.link('/work/link_src.txt', '/work/link_dst.txt')\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertTrue(r_link_only.rw_sets_exact)
        self.assertEqual(sorted(r_link_only.net_write_keys or []), ["link_dst.txt", "link_src.txt"])

        # 9p. Directory stat + failed open(O_CREAT|O_EXCL), mkdir, and symlink returning
        #     -EEXIST (via filename_create) must all appear in net_read_keys with rw_sets_exact=True.
        r_dir_eexist = self._sbx.commands.run(
            "python3 -I -c \""
            "import os, errno\n"
            "os.stat('/work/src')\n"
            "for fn in (\n"
            "  lambda: os.open('/work/stat_only.txt', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644),\n"
            "  lambda: os.mkdir('/work/chmod_dir'),\n"
            "  lambda: os.symlink('x', '/work/noexec_script.sh'),\n"
            "):\n"
            "  try:\n"
            "    fn()\n"
            "    raise AssertionError('expected EEXIST')\n"
            "  except OSError as e:\n"
            "    assert e.errno == errno.EEXIST\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertTrue(r_dir_eexist.rw_sets_exact)
        self.assertIn("src", r_dir_eexist.net_read_keys or [])
        self.assertIn("stat_only.txt", r_dir_eexist.net_read_keys or [])
        self.assertIn("chmod_dir", r_dir_eexist.net_read_keys or [])
        self.assertIn("noexec_script.sh", r_dir_eexist.net_read_keys or [])
        self.assertEqual(r_dir_eexist.net_write_keys, [])

        # 9p2. Explicit directory utimensat (touch dir) and rename overwriting one alias of a
        #      pre-existing hardlink pair must both conservatively set rw_sets_exact=False.
        r_dir_touch = self._sbx.commands.run(
            "touch /work/chmod_dir",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertEqual(r_dir_touch.rw_sets_backend, "btf_vfs")
        self.assertFalse(r_dir_touch.rw_sets_exact)

        self._sbx.commands.run(
            "printf 'rsrc\\n' > /work/ren_hl_src.txt && "
            "printf 'rdst\\n' > /work/ren_hl_a.txt && ln -f /work/ren_hl_a.txt /work/ren_hl_b.txt",
            check=True,
        )
        r_ren_hl = self._sbx.commands.run(
            "python3 -I -c \"import os; os.replace('/work/ren_hl_src.txt', '/work/ren_hl_a.txt')\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertEqual(r_ren_hl.rw_sets_backend, "btf_vfs")
        self.assertFalse(r_ren_hl.rw_sets_exact)

        # 9q. Read-only MAP_SHARED mmap upgraded via mprotect(PROT_READ|PROT_WRITE)
        #     must be captured in net_write_keys!
        self._sbx.commands.run("python3 -I -c \"open('/work/mprot.bin', 'wb').write(b'A' * 4096)\"", check=True)
        r_mprot = self._sbx.commands.run(
            "python3 -I -c \""
            "import ctypes, mmap, os\n"
            "libc = ctypes.CDLL(None, use_errno=True)\n"
            "libc.mmap.restype = ctypes.c_void_p\n"
            "libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]\n"
            "libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]\n"
            "libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]\n"
            "fd = os.open('/work/mprot.bin', os.O_RDWR)\n"
            "addr = libc.mmap(None, 4096, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)\n"
            "assert addr != ctypes.c_void_p(-1).value\n"
            "assert libc.mprotect(addr, 4096, mmap.PROT_READ | mmap.PROT_WRITE) == 0\n"
            "ctypes.memset(addr, ord('B'), 16)\n"
            "libc.munmap(addr, 4096)\n"
            "os.close(fd)\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            verify_writes_with_zfs=True,
            check=True,
        )
        self.assertTrue(r_mprot.rw_sets_exact)
        self.assertIn("mprot.bin", r_mprot.net_write_keys or [])
        self.assertTrue(r_mprot.zfs_write_keys_match)

        # 9r. Symlink inside /tmp pointing into /work must still record workspace -ENOENT probes.
        try:
            self._sbx.commands.run("ln -sfn /work /tmp/ws_bridge", check=True)
            r_tmp_link = self._sbx.commands.run(
                "python3 -I -c \"import os; assert not os.path.exists('/tmp/ws_bridge/via_tmp_link_missing.cfg')\"",
                cwd="/work",
                track_rw_sets=True,
                workspace_dir="/work",
                check=True,
            )
            self.assertTrue(r_tmp_link.rw_sets_exact)
            self.assertIn("via_tmp_link_missing.cfg", r_tmp_link.neg_read_keys or [])
        finally:
            self._sbx.commands.run("rm -f /tmp/ws_bridge", check=False)

        # 9s. Round-4 soundness regressions:
        #     (1) Pre-existing dangling /tmp symlink probed (-ENOENT) then unlinked before drain -> uncertain.
        #     (2) Relative -ENOENT lookup via open("/proc/self/fd") dirfd -> uncertain.
        #     (3) Rename inside /tmp overwriting a /tmp hardlink to a /work file -> uncertain.
        #     (4) Literal filename ending with " (deleted)" preserved verbatim in read/write sets.
        try:
            self._sbx.commands.run("ln -sfn /work/missing_via_rm.cfg /tmp/dangle_rm", check=True)
            r_dangle_rm = self._sbx.commands.run(
                "python3 -I -c \"import os; assert not os.path.exists('/tmp/dangle_rm'); os.unlink('/tmp/dangle_rm')\"",
                cwd="/work",
                track_rw_sets=True,
                workspace_dir="/work",
                check=True,
            )
            self.assertEqual(r_dangle_rm.rw_sets_backend, "btf_vfs")
            self.assertFalse(r_dangle_rm.rw_sets_exact)
        finally:
            self._sbx.commands.run("rm -f /tmp/dangle_rm", check=False)

        r_proc_fd_dir = self._sbx.commands.run(
            "python3 -I -c \""
            "import os, errno\n"
            "dfd = os.open('/proc/self/fd', os.O_RDONLY)\n"
            "wfd = os.open('/work', os.O_RDONLY)\n"
            "try:\n"
            "  os.stat(f'{wfd}/missing_via_proc_fd_dir.cfg', dir_fd=dfd)\n"
            "  raise AssertionError('expected ENOENT')\n"
            "except OSError as e:\n"
            "  assert e.errno == errno.ENOENT\n"
            "finally:\n"
            "  os.close(wfd)\n"
            "  os.close(dfd)\n"
            "\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertEqual(r_proc_fd_dir.rw_sets_backend, "btf_vfs")
        self.assertFalse(r_proc_fd_dir.rw_sets_exact)

        try:
            self._sbx.commands.run(
                "printf 'keep\\n' > /work/hl_tmp_survive.txt && "
                "ln -f /work/hl_tmp_survive.txt /tmp/hl_tmp_dst && "
                "printf 'src\\n' > /tmp/hl_tmp_src",
                check=True,
            )
            r_tmp_hl_ren = self._sbx.commands.run(
                "python3 -I -c \"import os; os.replace('/tmp/hl_tmp_src', '/tmp/hl_tmp_dst')\"",
                cwd="/work",
                track_rw_sets=True,
                workspace_dir="/work",
                check=True,
            )
            self.assertEqual(r_tmp_hl_ren.rw_sets_backend, "btf_vfs")
            self.assertFalse(r_tmp_hl_ren.rw_sets_exact)
        finally:
            self._sbx.commands.run("rm -f /tmp/hl_tmp_src /tmp/hl_tmp_dst /work/hl_tmp_survive.txt", check=False)

        r_lit_del_w = self._sbx.commands.run(
            "python3 -I -c \"open('/work/literal_name (deleted)', 'w').write('ok\\n')\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            verify_writes_with_zfs=True,
            check=True,
        )
        self.assertTrue(r_lit_del_w.rw_sets_exact)
        self.assertEqual(r_lit_del_w.net_write_keys, ["literal_name (deleted)"])
        self.assertTrue(r_lit_del_w.zfs_write_keys_match)

        r_lit_del_r = self._sbx.commands.run(
            "python3 -I -c \"assert open('/work/literal_name (deleted)').read() == 'ok\\n'\"",
            cwd="/work",
            track_rw_sets=True,
            workspace_dir="/work",
            check=True,
        )
        self.assertTrue(r_lit_del_r.rw_sets_exact)
        self.assertIn("literal_name (deleted)", r_lit_del_r.net_read_keys or [])
        self.assertNotIn("literal_name", r_lit_del_r.net_read_keys or [])


if __name__ == "__main__":
    unittest.main()
