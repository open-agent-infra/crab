from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from crab.daemon import DaemonRequestError
from crab.daemon.server import _Routes
from crab.errors import SandboxExecTimeout
from crab.host_inspector.process_filter import (
    ProcessIdentity,
    classify_pid_against_rules,
    parse_process_ignore_rules,
)
from crab.host_inspector.runtime_resolver import ResolvedSandbox
from crab.host_inspector.server import HostInspectorDaemon
from crab.ids import SandboxId
from crab.models import SandboxDescription
from crab.remote_engine import _map_exec_error
from crab.runtime.init_binary import (
    CRAB_INIT_ARGS,
    CRAB_INIT_CONTAINER_PATH,
    CRAB_INIT_EXECUTABLE_BASENAME,
    _find_c_compiler,
    canonical_init_ignore_rules,
    crab_init_binary_digest,
    crab_init_ignore_rules,
    ensure_crab_init_binary,
    install_crab_init_into_rootfs,
    is_valid_static_elf,
    sleep_infinity_ignore_rules,
)
from crab.runtime.runc import RuncRuntime, RuncRuntimePaths, _ExecScope
from crab.sandbox import Sandbox, _LaunchPlan


def _write_minimal_bundle(bundle_dir: Path, args: list[str] | None = None) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "ociVersion": "1.0.2-dev",
        "process": {
            "terminal": False,
            "cwd": "/work",
            "args": args if args is not None else ["sh"],
            "env": ["PATH=/usr/bin:/bin", "HOME=/root"],
        },
        "root": {"path": "rootfs", "readonly": False},
    }
    (bundle_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


class _FakeResolver:
    def resolve(self, runtime_name: str, object_id: str) -> ResolvedSandbox:
        return ResolvedSandbox(
            runtime=runtime_name,
            object_id=object_id,
            runtime_name=runtime_name,
            is_running=True,
            init_pid=101,
            cgroup_id=4242,
            cgroup_path="/sys/fs/cgroup/crab-test",
        )


class _FakeFsMonitor:
    def start(self, callback) -> None:
        self._callback = callback

    def stop(self) -> None:
        pass

    def upsert_sandbox(self, sandbox_id: str, cgroup_id: int) -> None:
        pass

    def remove_sandbox(self, sandbox_id: str) -> None:
        pass

    def set_sandbox_ignore_rules(self, sandbox_id: str, rules: object) -> None:
        pass

    def add_ignored_pid(self, pid: int) -> None:
        pass

    def remove_ignored_pid(self, pid: int) -> None:
        pass

    def sync(self, sandbox_id: str = "", timeout_s: float = 5.0) -> bool:
        return True


class CrabInitBinaryTests(unittest.TestCase):
    def test_non_linux_returns_none(self) -> None:
        with patch("crab.runtime.init_binary.sys.platform", "darwin"):
            self.assertIsNone(ensure_crab_init_binary())

    def test_missing_compiler_returns_none(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_init_noc_") as tmp:
            cache_dir = Path(tmp) / "cache"
            cache_dir.mkdir(mode=0o700)
            with (
                patch("crab.runtime.init_binary.sys.platform", "linux"),
                patch("crab.runtime.init_binary._find_c_compiler", return_value=None),
            ):
                self.assertIsNone(ensure_crab_init_binary(cache_dir=cache_dir))

    @unittest.skipUnless(sys.platform == "linux", "Linux-only cache security test")
    def test_cache_rejects_symlink_and_world_writable_dirs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_init_sec_") as tmp:
            root = Path(tmp)
            real_dir = root / "real"
            real_dir.mkdir(mode=0o700)
            sym_dir = root / "symlink-cache"
            sym_dir.symlink_to(real_dir)
            self.assertIsNone(ensure_crab_init_binary(cache_dir=sym_dir))

            loose_dir = root / "loose"
            loose_dir.mkdir()
            os.chmod(loose_dir, 0o777)
            self.assertIsNone(ensure_crab_init_binary(cache_dir=loose_dir))

    def test_install_crab_init_never_follows_escaping_or_dangling_symlinks(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_init_sym_") as tmp:
            root = Path(tmp)
            outside = root / "outside-host-file"
            outside.write_text("DO NOT OVERWRITE", encoding="utf-8")

            src = root / "crab-init-src"
            src.write_bytes(b"\x7fELFfake-init-payload")

            rootfs = root / "rootfs"
            rootfs.mkdir()

            # Case 1: Escaping relative symlink at rootfs/.crab-init via safe helper.
            dest = rootfs / ".crab-init"
            dest.symlink_to("../outside-host-file")
            install_crab_init_into_rootfs(src, rootfs)
            self.assertEqual(outside.read_text(encoding="utf-8"), "DO NOT OVERWRITE")
            self.assertFalse(dest.is_symlink())
            self.assertEqual(dest.read_bytes(), b"\x7fELFfake-init-payload")

            # Case 2: Dangling symlink at rootfs/.crab-init.
            dest.unlink()
            dest.symlink_to("../nonexistent-host-target")
            install_crab_init_into_rootfs(src, rootfs)
            self.assertFalse((root / "nonexistent-host-target").exists())
            self.assertFalse(dest.is_symlink())
            self.assertEqual(dest.read_bytes(), b"\x7fELFfake-init-payload")

            # Case 3: Colliding directory at rootfs/.crab-init.
            dest.unlink()
            dest.mkdir()
            (dest / "nested").write_text("x", encoding="utf-8")
            install_crab_init_into_rootfs(src, rootfs)
            self.assertTrue(dest.is_file())
            self.assertFalse(dest.is_symlink())
            self.assertEqual(dest.read_bytes(), b"\x7fELFfake-init-payload")

            # Case 4: RuncRuntime._copy_rootfs_paths with replace=True also never follows symlinks.
            dest.unlink()
            dest.symlink_to("../outside-host-file")
            RuncRuntime._copy_rootfs_paths(
                rootfs,
                [
                    {
                        "source": str(src),
                        "destination": CRAB_INIT_CONTAINER_PATH,
                        "replace": True,
                    }
                ],
            )
            self.assertEqual(outside.read_text(encoding="utf-8"), "DO NOT OVERWRITE")
            self.assertFalse(dest.is_symlink())
            self.assertEqual(dest.read_bytes(), b"\x7fELFfake-init-payload")

    @unittest.skipUnless(sys.platform == "linux", "Linux-only ELF compilation test")
    def test_compile_static_elf_cached_validation_sigterm_and_sigint(self) -> None:
        if _find_c_compiler() is None:
            self.skipTest("no C compiler available on Linux host")
        with tempfile.TemporaryDirectory(prefix="crab_init_elf_") as tmp:
            cache_dir = Path(tmp) / "cache"
            cache_dir.mkdir(mode=0o700)
            init_bin = ensure_crab_init_binary(cache_dir=cache_dir)
            self.assertIsNotNone(init_bin)
            assert init_bin is not None

            # Cached second call returns the exact same content-addressed path without rebuilding.
            mtime_before = init_bin.stat().st_mtime_ns
            init_bin_2 = ensure_crab_init_binary(cache_dir=cache_dir)
            self.assertEqual(init_bin, init_bin_2)
            self.assertEqual(init_bin.stat().st_mtime_ns, mtime_before)

            # Static ELF validation, content-addressed filename digest, and size sanity.
            self.assertTrue(is_valid_static_elf(init_bin))
            self.assertTrue(os.access(init_bin, os.X_OK))
            digest = crab_init_binary_digest(init_bin)
            self.assertIsNotNone(digest)
            assert digest is not None
            self.assertTrue(init_bin.name.endswith(f"-{digest}"))

            arch = platform.machine().lower()
            if arch in ("x86_64", "amd64", "aarch64", "arm64"):
                size_bytes = init_bin.stat().st_size
                self.assertGreater(size_bytes, 64)
                self.assertLess(size_bytes, 65536)

            # Negative ELF validation checks: wrong architecture, corrupted build-ID, truncated binary.
            valid_bytes = bytearray(init_bin.read_bytes())
            wrong_arch = Path(tmp) / "wrong-arch.elf"
            mutated_arch = bytearray(valid_bytes)
            other_machine = 183 if arch in ("x86_64", "amd64") else 62
            struct.pack_into("<H", mutated_arch, 18, other_machine)
            wrong_arch.write_bytes(mutated_arch)
            self.assertFalse(is_valid_static_elf(wrong_arch))

            no_build_id = Path(tmp) / "no-build-id.elf"
            mutated_note = bytearray(valid_bytes).replace(b"GNU\x00", b"BAD\x00")
            no_build_id.write_bytes(mutated_note)
            self.assertFalse(is_valid_static_elf(no_build_id))

            truncated = Path(tmp) / "truncated.elf"
            truncated.write_bytes(valid_bytes[:128])
            self.assertFalse(is_valid_static_elf(truncated))

            # Live SIGTERM exits cleanly with status 0 in milliseconds.
            proc = subprocess.Popen([str(init_bin)])
            try:
                time.sleep(0.03)
                self.assertIsNone(proc.poll(), "crab-init should stay running while idle")
                t0 = time.monotonic()
                proc.send_signal(signal.SIGTERM)
                rc = proc.wait(timeout=2.0)
                elapsed_s = time.monotonic() - t0
                self.assertEqual(rc, 0)
                self.assertLess(elapsed_s, 0.5)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2.0)

            # Live SIGINT also exits cleanly with status 0.
            proc_int = subprocess.Popen([str(init_bin)])
            try:
                time.sleep(0.03)
                proc_int.send_signal(signal.SIGINT)
                rc_int = proc_int.wait(timeout=2.0)
                self.assertEqual(rc_int, 0)
            finally:
                if proc_int.poll() is None:
                    proc_int.kill()
                    proc_int.wait(timeout=2.0)

    @unittest.skipUnless(sys.platform == "linux", "Linux-only subreaper zombie test")
    def test_reaps_orphaned_grandchildren_zero_zombies(self) -> None:
        if _find_c_compiler() is None:
            self.skipTest("no C compiler available on Linux host")
        with tempfile.TemporaryDirectory(prefix="crab_init_reap_") as tmp:
            cache_dir = Path(tmp) / "cache"
            cache_dir.mkdir(mode=0o700)
            init_bin = ensure_crab_init_binary(cache_dir=cache_dir)
            self.assertIsNotNone(init_bin)
            assert init_bin is not None

            # Spawn a helper that marks itself PR_SET_CHILD_SUBREAPER (preserved
            # across execve), forks a child which forks a grandchild and exits
            # immediately (reparenting the grandchild to the helper), and then
            # execs crab-init. Verify the grandchild disappears cleanly from
            # /proc (reaped, never stuck in State: Z).
            helper = """
import ctypes, os, sys, time
PR_SET_CHILD_SUBREAPER = 36
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
    sys.exit(2)
pid = os.fork()
if pid == 0:
    gpid = os.fork()
    if gpid == 0:
        time.sleep(0.08)
        os._exit(0)
    print(gpid, flush=True)
    os._exit(0)
os.execv(sys.argv[1], ["/.crab-init"])
"""
            proc = subprocess.Popen(
                [sys.executable, "-c", helper, str(init_bin)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                assert proc.stdout is not None
                line = proc.stdout.readline().strip()
                self.assertTrue(line.isdigit(), f"expected grandchild pid, got {line!r}")
                grandchild_pid = int(line)

                deadline = time.monotonic() + 3.0
                reaped = False
                while time.monotonic() < deadline:
                    if not Path(f"/proc/{grandchild_pid}").exists():
                        reaped = True
                        break
                    time.sleep(0.02)
                self.assertTrue(
                    reaped,
                    f"grandchild pid {grandchild_pid} was not reaped by crab-init",
                )

                proc.send_signal(signal.SIGTERM)
                self.assertEqual(proc.wait(timeout=2.0), 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2.0)

    @unittest.skipUnless(sys.platform == "linux", "Linux-only PID namespace test")
    def test_real_pid_namespace_pid1_handles_sigterm_and_sigint(self) -> None:
        if _find_c_compiler() is None or shutil.which("unshare") is None:
            self.skipTest("compiler or unshare unavailable")
        probe = subprocess.run(
            ["unshare", "--user", "--map-root-user", "--pid", "--fork", "--", "/bin/true"],
            capture_output=True,
            check=False,
        )
        if probe.returncode != 0:
            self.skipTest("unprivileged user+pid namespaces disabled on this host")

        with tempfile.TemporaryDirectory(prefix="crab_init_pidns_") as tmp:
            cache_dir = Path(tmp) / "cache"
            cache_dir.mkdir(mode=0o700)
            init_bin = ensure_crab_init_binary(cache_dir=cache_dir)
            self.assertIsNotNone(init_bin)
            assert init_bin is not None

            for sig in (signal.SIGTERM, signal.SIGINT):
                proc = subprocess.Popen(
                    ["unshare", "--user", "--map-root-user", "--pid", "--fork", "--", str(init_bin)]
                )
                try:
                    # Wait for unshare to fork PID 1 inside the child namespace.
                    pid1_host: int | None = None
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        try:
                            children_text = Path(f"/proc/{proc.pid}/task/{proc.pid}/children").read_text(
                                encoding="utf-8"
                            )
                            kids = [int(x) for x in children_text.split() if x.isdigit()]
                            if kids:
                                pid1_host = kids[0]
                                break
                        except OSError:
                            pass
                        time.sleep(0.01)
                    self.assertIsNotNone(pid1_host, "expected forked PID 1 inside namespace")
                    assert pid1_host is not None
                    time.sleep(0.05)

                    t0 = time.monotonic()
                    os.kill(pid1_host, sig)
                    rc = proc.wait(timeout=2.0)
                    elapsed_s = time.monotonic() - t0
                    self.assertEqual(rc, 0)
                    self.assertLess(elapsed_s, 0.5)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=2.0)


class InitIgnoreRuleSynchronizationTests(unittest.TestCase):
    def test_host_inspector_ignores_only_init_pid_not_workload_named_crab_init(self) -> None:
        rules = parse_process_ignore_rules(crab_init_ignore_rules())
        init_identity = ProcessIdentity(
            pid=101,
            executable_path="/var/lib/crab/bundles/sbx-1/rootfs/.crab-init",
            executable_basename=".crab-init",
            cmdline=("/.crab-init",),
        )
        impostor_identity = ProcessIdentity(
            pid=202,
            executable_path="/work/.crab-init",
            executable_basename=".crab-init",
            cmdline=("/work/.crab-init",),
        )

        # Direct classification: init_pid=101 matches (process_only); non-init pid=202 does NOT.
        with patch(
            "crab.host_inspector.process_filter.read_process_identity",
            side_effect=lambda p: init_identity if p == 101 else impostor_identity,
        ):
            m_init_any, m_init_fs = classify_pid_against_rules(101, rules, init_pid=101)
            m_imp_any, m_imp_fs = classify_pid_against_rules(202, rules, init_pid=101)
        self.assertTrue(m_init_any)
        self.assertFalse(m_init_fs)
        self.assertFalse(m_imp_any)
        self.assertFalse(m_imp_fs)

        # End-to-end HostInspectorDaemon check:
        # 1) When only PID 1 (/.crab-init) is running, it moves into ignored_pids
        #    so stack dirtying during SIGCHLD reaping never trips process_changed.
        daemon = HostInspectorDaemon(
            resolver=_FakeResolver(),
            fs_monitor=_FakeFsMonitor(),
            process_poll_interval_s=60.0,
        )
        with (
            patch(
                "crab.host_inspector.process_filter.read_process_identity",
                side_effect=lambda p: init_identity if p == 101 else impostor_identity,
            ),
            patch("crab.host_inspector.server.list_cgroup_pids", return_value={101}),
            patch("crab.host_inspector.server.reset_soft_dirty_for_pids", return_value=set()),
            patch("crab.host_inspector.server.dirty_pids", side_effect=lambda pids: set(pids)),
            patch("crab.host_inspector.server.all_deleted_mmap_paths", return_value=set()),
        ):
            daemon.register(
                "sbx-init-hi",
                "runc",
                "sbx-init-hi",
                ignore_process_rules=crab_init_ignore_rules(),
            )
            daemon.reset("sbx-init-hi")
            status = daemon.status("sbx-init-hi")
        self.assertFalse(status["process_changed"])
        meta = status["metadata"]
        assert isinstance(meta, dict)
        self.assertEqual(meta["tracked_pids"], [])
        self.assertEqual(meta["ignored_pids"], [101])
        self.assertEqual(meta["dirty_pids"], [])

        # 2) If a workload process (pid=202 != init_pid 101) also has basename
        #    `.crab-init`, it MUST stay tracked and flip process_changed=True.
        with (
            patch(
                "crab.host_inspector.process_filter.read_process_identity",
                side_effect=lambda p: init_identity if p == 101 else impostor_identity,
            ),
            patch("crab.host_inspector.server.list_cgroup_pids", return_value={101, 202}),
            patch("crab.host_inspector.server.dirty_pids", side_effect=lambda pids: set(pids)),
            patch("crab.host_inspector.server.all_deleted_mmap_paths", return_value=set()),
        ):
            status_with_workload = daemon.status("sbx-init-hi")
        self.assertTrue(status_with_workload["process_changed"])
        meta_w = status_with_workload["metadata"]
        assert isinstance(meta_w, dict)
        self.assertEqual(meta_w["tracked_pids"], [202])
        self.assertEqual(meta_w["ignored_pids"], [101])

        # Canonical helper covers both /.crab-init (init_only) and legacy sleep infinity.
        all_rules = parse_process_ignore_rules(canonical_init_ignore_rules())
        sleep_identity = ProcessIdentity(
            pid=102,
            executable_path="/usr/bin/sleep",
            executable_basename="sleep",
            cmdline=("sleep", "infinity"),
        )
        with patch(
            "crab.host_inspector.process_filter.read_process_identity",
            return_value=sleep_identity,
        ):
            s_any, s_fs = classify_pid_against_rules(102, all_rules, init_pid=102)
        self.assertTrue(s_any)
        self.assertFalse(s_fs)

    def test_sdk_derive_init_ignore_rules_and_prepare_runc_launch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_sdk_init_") as tmp:
            root = Path(tmp)
            sbx = Sandbox.__new__(Sandbox)
            sbx._desired_name = "sbx-test"

            bundle_init = root / "b-init"
            _write_minimal_bundle(bundle_init, args=["/.crab-init"])
            self.assertEqual(
                sbx._derive_init_ignore_rules(bundle_init),
                crab_init_ignore_rules(),
            )

            bundle_sleep = root / "b-sleep"
            _write_minimal_bundle(
                bundle_sleep, args=["/bin/sh", "-lc", "exec sleep infinity"]
            )
            self.assertEqual(
                sbx._derive_init_ignore_rules(bundle_sleep),
                sleep_infinity_ignore_rules(),
            )

            fake_init = root / "crab-init-bin"
            fake_init.write_bytes(b"\x7fELFfake-init-v1")
            key_no_init = Sandbox._shared_rootfs_key("img1234567890", None)
            key_with_init = Sandbox._shared_rootfs_key(
                "img1234567890", None, init_bin_path=fake_init
            )
            self.assertNotEqual(key_no_init, key_with_init)
            self.assertIn(f"-init{crab_init_binary_digest(fake_init)}", key_with_init)

            # Verify Local SDK _prepare_runc_launch wires /.crab-init,
            # rootfs_copy_paths (with replace=True), shared_rootfs_key, and ignore rules together.
            exported = root / "exported"
            exported.mkdir()
            rt = Mock()
            rt.name = "runc"
            rt.paths = RuncRuntimePaths(
                state_root=root / "state",
                bundle_root=root / "bundles",
                checkpoint_root=root / "checkpoints",
                metadata_root=root / "metadata",
                zfs_dataset_prefix="pool/crab",
            )
            rt.write_bundle_spec.side_effect = lambda bdir: _write_minimal_bundle(bdir)

            eng = Mock()
            eng.runtime = rt
            eng.image_cache_root = root / "images"
            eng.tls_ca_cert_path = None
            eng.config = Mock(
                default_image="ubuntu:22.04",
                image_pull_policy="if-not-present",
                image_allowed_registries=(),
                image_allowed_references=(),
                image_pull_timeout_seconds=60.0,
                image_max_bytes=None,
                image_min_free_bytes=None,
                image_cache_max_bytes=None,
                image_cache_retention_seconds=None,
                sandbox_network_mode="host",
            )
            eng.system = Mock(telemetry=None)

            resolved = Mock(
                normalized_reference="ubuntu:22.04",
                image_id="0123456789abcdef0123456789abcdef",
                digest="sha256:cafebabe",
                size_bytes=512,
            )
            defaults = Mock(environment=("LANG=C.UTF-8",))

            sbx._engine = eng
            sbx._sandbox_id = SandboxId("sbx-local-1")
            sbx._template = None
            sbx._work_dir_host = None
            sbx._resource_claim = {}
            sbx._metadata = {"labels": {}}
            sbx._user_env = {}
            sbx._network_requested = False
            sbx._network_lease = None
            sbx._default_ignore_process_rules = []
            sbx._default_ignored_path_prefixes = []
            sbx._agent_ignore_process_rules = []
            sbx._agent_ignored_path_prefixes = []

            plan = _LaunchPlan(
                runtime_name="runc",
                name="sbx-local-1",
                image="ubuntu:22.04",
                work_dir_host=None,
                bundle_dir=None,
            )
            with (
                patch("crab.sandbox.ensure_crab_init_binary", return_value=fake_init),
                patch("integrations.sandboxes.runtime.image.resolve_image", return_value=resolved),
                patch("integrations.sandboxes.runtime.image.inspect_image_runtime_defaults", return_value=defaults),
                patch("integrations.sandboxes.runtime.image.export_image_rootfs", return_value=exported),
                patch("integrations.sandboxes.runtime.bundle.write_bundle_config"),
            ):
                md = sbx._prepare_runc_launch(plan, SandboxId("sbx-local-1"))

            self.assertIn(
                {
                    "source": str(fake_init),
                    "destination": CRAB_INIT_CONTAINER_PATH,
                    "replace": True,
                },
                md["rootfs_copy_paths"],
            )
            self.assertIn(
                f"-init{crab_init_binary_digest(fake_init)}",
                str(md["shared_rootfs_key"]),
            )
            self.assertEqual(
                md["host_inspector_ignore_process_rules"],
                crab_init_ignore_rules(),
            )
            bundle_cfg = json.loads(
                (root / "bundles" / "sbx-local-1" / "config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(bundle_cfg["process"]["args"], list(CRAB_INIT_ARGS))

            # If digest computation fails (e.g. disappeared init binary), SDK
            # must fall back cleanly instead of producing a divergent key.
            with (
                patch("crab.sandbox.ensure_crab_init_binary", return_value=fake_init),
                patch("crab.sandbox.crab_init_binary_digest", return_value=None),
                patch("integrations.sandboxes.runtime.image.resolve_image", return_value=resolved),
                patch("integrations.sandboxes.runtime.image.inspect_image_runtime_defaults", return_value=defaults),
                patch("integrations.sandboxes.runtime.image.export_image_rootfs", return_value=exported),
                patch("integrations.sandboxes.runtime.bundle.write_bundle_config"),
            ):
                md_nodigest = sbx._prepare_runc_launch(plan, SandboxId("sbx-local-2"))
            self.assertNotIn("-init", str(md_nodigest["shared_rootfs_key"]))
            self.assertEqual(
                md_nodigest["host_inspector_ignore_process_rules"],
                sleep_infinity_ignore_rules(),
            )
            bundle_cfg_fb = json.loads(
                (root / "bundles" / "sbx-local-2" / "config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                bundle_cfg_fb["process"]["args"],
                ["/bin/sh", "-lc", "exec sleep infinity"],
            )

    def test_sdk_build_remote_launch_metadata_forwards_agent_ignore_rules(self) -> None:
        sbx = Sandbox.__new__(Sandbox)
        sbx._user_env = {"FOO": "bar"}
        sbx._network_requested = None
        sbx._agent_ignore_process_rules = [
            {"executable_basename": "tmux"},
        ]
        sbx._agent_ignored_path_prefixes = ["/tmp/agent-cache/"]
        plan = _LaunchPlan(
            runtime_name="runc",
            name="sbx-remote",
            image="ubuntu:22.04",
            work_dir_host=None,
            bundle_dir=None,
        )
        md = sbx._build_remote_launch_metadata(plan, SandboxId("sbx-remote"))
        self.assertEqual(
            md["host_inspector_ignore_process_rules"],
            [{"executable_basename": "tmux"}],
        )
        self.assertEqual(
            md["host_inspector_ignored_path_prefixes"],
            ["/tmp/agent-cache/"],
        )

    def test_daemon_prepare_image_launch_injects_crab_init_and_merges_ignore_rules(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_daemon_init_") as tmp:
            root = Path(tmp)
            fake_init = root / "crab-init-static"
            fake_init.write_bytes(b"\x7fELFfake-daemon-init")
            exported = root / "exported-rootfs"
            exported.mkdir()

            rt = Mock()
            rt.name = "runc"
            rt._paths = RuncRuntimePaths(
                state_root=root / "state",
                bundle_root=root / "bundles",
                checkpoint_root=root / "checkpoints",
                metadata_root=root / "metadata",
                zfs_dataset_prefix="pool/crab",
            )
            rt.write_bundle_spec.side_effect = lambda bdir: _write_minimal_bundle(bdir)

            eng = Mock()
            eng.runtime = rt
            eng.image_cache_root = root / "images"
            eng.config = Mock(
                image_pull_policy="if-not-present",
                image_allowed_registries=(),
                image_allowed_references=(),
                image_pull_timeout_seconds=60.0,
                image_max_bytes=None,
                image_min_free_bytes=None,
                image_cache_max_bytes=None,
                image_cache_retention_seconds=None,
                sandbox_network_mode="host",
            )
            eng.system = Mock(telemetry=None)

            resolved = Mock(
                normalized_reference="ubuntu:22.04",
                image_id="abcdef0123456789abcdef0123456789",
                digest="sha256:deadbeef",
                size_bytes=1234,
            )
            defaults = Mock(environment=("LANG=C.UTF-8",))

            routes = _Routes(Mock())
            with (
                patch("crab.runtime.init_binary.ensure_crab_init_binary", return_value=fake_init),
                patch("integrations.sandboxes.runtime.image.resolve_image", return_value=resolved),
                patch("integrations.sandboxes.runtime.image.inspect_image_runtime_defaults", return_value=defaults),
                patch("integrations.sandboxes.runtime.image.export_image_rootfs", return_value=exported),
                patch("integrations.sandboxes.runtime.bundle.write_bundle_config"),
            ):
                md = routes._prepare_image_launch(
                    eng,
                    {
                        "sandbox_id": "sbx-daemon-1",
                        "image": "ubuntu:22.04",
                        "network": False,
                        "host_inspector_ignore_process_rules": [
                            {"executable_basename": "custom-helper"}
                        ],
                    },
                )

            self.assertEqual(md["rootfs_init_dirs"], ["work", "tmp"])
            self.assertIn(
                {
                    "source": str(fake_init),
                    "destination": CRAB_INIT_CONTAINER_PATH,
                    "replace": True,
                },
                md["rootfs_copy_paths"],
            )
            self.assertIn(
                f"-init{crab_init_binary_digest(fake_init)}",
                str(md["shared_rootfs_key"]),
            )
            self.assertEqual(
                md["host_inspector_ignore_process_rules"],
                [
                    *crab_init_ignore_rules(),
                    {"executable_basename": "custom-helper"},
                ],
            )
            bundle_cfg = json.loads(
                (root / "bundles" / "sbx-daemon-1" / "config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(bundle_cfg["process"]["args"], list(CRAB_INIT_ARGS))

            # Fallback when crab-init is unavailable still injects sleep ignore rules.
            with (
                patch("crab.runtime.init_binary.ensure_crab_init_binary", return_value=None),
                patch("integrations.sandboxes.runtime.image.resolve_image", return_value=resolved),
                patch("integrations.sandboxes.runtime.image.inspect_image_runtime_defaults", return_value=defaults),
                patch("integrations.sandboxes.runtime.image.export_image_rootfs", return_value=exported),
                patch("integrations.sandboxes.runtime.bundle.write_bundle_config"),
            ):
                md_fallback = routes._prepare_image_launch(
                    eng,
                    {
                        "sandbox_id": "sbx-daemon-2",
                        "image": "ubuntu:22.04",
                        "network": False,
                    },
                )
            self.assertEqual(
                md_fallback["host_inspector_ignore_process_rules"],
                sleep_infinity_ignore_rules(),
            )
            bundle_cfg_fb = json.loads(
                (root / "bundles" / "sbx-daemon-2" / "config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                bundle_cfg_fb["process"]["args"],
                ["/bin/sh", "-lc", "exec sleep infinity"],
            )

    def test_daemon_update_host_inspector_filters_preserves_init_rules(self) -> None:
        daemon = Mock()
        eng = Mock()
        rt = Mock()
        rt.describe.return_value = SandboxDescription(
            sandbox_id=SandboxId("sbx-keep"),
            runtime_name="runc",
            status="running",
            metadata={
                "_daemon_init_ignore_process_rules": crab_init_ignore_rules(),
            },
        )
        eng.runtime = rt
        daemon.require_engine.return_value = eng

        routes = _Routes(daemon)
        routes.update_host_inspector_filters(
            {"ignore_process_rules": [{"executable_basename": "agent-proc"}]},
            sandbox_id="sbx-keep",
        )
        rt.update_host_inspector_filters.assert_called_once_with(
            SandboxId("sbx-keep"),
            ignore_process_rules=[
                *crab_init_ignore_rules(),
                {"executable_basename": "agent-proc"},
            ],
            ignored_path_prefixes=None,
        )

    def test_partial_runtime_filter_update_preserves_live_init_rules(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_partial_filter_") as tmp:
            root = Path(tmp)
            hi_client = Mock()
            runtime = RuncRuntime(
                paths=RuncRuntimePaths(
                    state_root=root / "state",
                    bundle_root=root / "bundles",
                    checkpoint_root=root / "checkpoints",
                    metadata_root=root / "metadata",
                    zfs_dataset_prefix="pool/crab",
                ),
                host_inspector_client=hi_client,
            )
            sid = SandboxId("sbx-partial")
            runtime.adopt_sandbox_description(
                sid,
                runtime_name="runc",
                status="running",
                metadata={
                    "host_inspector_ignore_process_rules": crab_init_ignore_rules(),
                    "host_inspector_ignored_path_prefixes": ["/tmp/existing/"],
                },
            )

            # Updating ONLY path prefixes must keep the persisted crab-init rule live!
            runtime.update_host_inspector_filters(
                sid,
                ignored_path_prefixes=["/tmp/new-prefix/"],
            )
            hi_client.update_filters.assert_called_once()
            pushed_rules = hi_client.update_filters.call_args.kwargs["ignore_process_rules"]
            pushed_prefixes = hi_client.update_filters.call_args.kwargs["ignored_path_prefixes"]
            self.assertIn(crab_init_ignore_rules()[0], pushed_rules)
            self.assertIn({"executable_basename": "criu"}, pushed_rules)
            self.assertIn("/tmp/new-prefix/", pushed_prefixes)

            # Updating ONLY process rules must keep the persisted path prefixes live!
            hi_client.reset_mock()
            runtime.update_host_inspector_filters(
                sid,
                ignore_process_rules=[*crab_init_ignore_rules(), {"executable_basename": "helper"}],
            )
            hi_client.update_filters.assert_called_once()
            pushed_prefixes_2 = hi_client.update_filters.call_args.kwargs["ignored_path_prefixes"]
            self.assertIn("/tmp/new-prefix/", pushed_prefixes_2)

    def test_mini_swe_and_terminus_harnesses_sync_init_and_fallback(self) -> None:
        stub_modules: dict[str, types.ModuleType] = {}
        if importlib.util.find_spec("swebench") is None and "integrations.sandboxes.swebench" not in sys.modules:
            fake_swebench = types.ModuleType("integrations.sandboxes.swebench")
            fake_swebench.ensure_instance_image_available = lambda instance_id: None  # type: ignore[attr-defined]
            stub_modules["integrations.sandboxes.swebench"] = fake_swebench

        with patch.dict(sys.modules, stub_modules):
            from integrations.agents.base import TaskConfig, TaskDescription
            from integrations.agents.contracts import SandboxHandle
            from integrations.agents.mini_swe import MiniSweAgent
            from integrations.agents.terminus import TerminusAgent

            with tempfile.TemporaryDirectory(prefix="crab_harness_init_") as tmp:
                root = Path(tmp)
                fake_init = root / "crab-init-bin"
                fake_init.write_bytes(b"\x7fELFfake-harness")

                # MiniSweAgent with crab-init available
                mini_bundle = root / "mini-init"
                _write_minimal_bundle(mini_bundle)
                mini_sbx = SandboxHandle(
                    sandbox_id=SandboxId("sbx-mini-1"),
                    bundle_dir=mini_bundle,
                    status_port=8123,
                    last_status={},
                    llm_service_type="mini_swe_trace_replay",
                    launch_source="compose",
                )
                with patch(
                    "integrations.agents.mini_swe.ensure_crab_init_binary",
                    return_value=fake_init,
                ):
                    mini = MiniSweAgent(
                        mini_sbx,
                        TaskDescription("task"),
                        TaskConfig(options={"swebench_instance_id": "django__django-13820"}),
                        runtime=Mock(),
                        llm_base_url="http://127.0.0.1:12345/v1",
                    )
                    mini.configure_bundle()
                    mini_meta = mini.extra_launch_metadata()
                mini_cfg = json.loads((mini_bundle / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(mini_cfg["process"]["args"], list(CRAB_INIT_ARGS))
                self.assertEqual(
                    mini_meta["rootfs_copy_paths"],
                    [
                        {
                            "source": str(fake_init),
                            "destination": CRAB_INIT_CONTAINER_PATH,
                            "replace": True,
                        }
                    ],
                )
                self.assertEqual(
                    mini_meta["host_inspector_ignore_process_rules"],
                    crab_init_ignore_rules(),
                )

                # MiniSweAgent fallback when crab-init unavailable
                mini_fb_bundle = root / "mini-fb"
                _write_minimal_bundle(mini_fb_bundle)
                mini_fb_sbx = SandboxHandle(
                    sandbox_id=SandboxId("sbx-mini-fb"),
                    bundle_dir=mini_fb_bundle,
                    status_port=8124,
                    last_status={},
                    llm_service_type="mini_swe_trace_replay",
                    launch_source="compose",
                )
                with patch(
                    "integrations.agents.mini_swe.ensure_crab_init_binary",
                    return_value=None,
                ):
                    mini_fb = MiniSweAgent(
                        mini_fb_sbx,
                        TaskDescription("task"),
                        TaskConfig(options={"swebench_instance_id": "django__django-13820"}),
                        runtime=Mock(),
                        llm_base_url="http://127.0.0.1:12345/v1",
                    )
                    mini_fb.configure_bundle()
                    mini_fb_meta = mini_fb.extra_launch_metadata()
                mini_fb_cfg = json.loads((mini_fb_bundle / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(
                    mini_fb_cfg["process"]["args"],
                    ["/bin/sh", "-c", "exec /bin/sleep infinity >/dev/null 2>&1"],
                )
                self.assertEqual(
                    mini_fb_meta,
                    {"host_inspector_ignore_process_rules": sleep_infinity_ignore_rules()},
                )

                # TerminusAgent with crab-init available
                term_bundle = root / "term-init"
                _write_minimal_bundle(term_bundle)
                term_sbx = SandboxHandle(
                    sandbox_id=SandboxId("sbx-term-1"),
                    bundle_dir=term_bundle,
                    status_port=8125,
                    last_status={},
                    llm_service_type="terminus_trace_replay",
                    launch_source="compose",
                )
                with patch(
                    "integrations.agents.terminus.ensure_crab_init_binary",
                    return_value=fake_init,
                ):
                    term = TerminusAgent(
                        term_sbx,
                        TaskDescription("task"),
                        TaskConfig(),
                        runtime=Mock(),
                        llm_base_url="http://127.0.0.1:12345/v1",
                    )
                    term.configure_bundle()
                    term_meta = term.extra_launch_metadata()
                term_cfg = json.loads((term_bundle / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(term_cfg["process"]["args"], list(CRAB_INIT_ARGS))
                self.assertEqual(
                    term_meta["rootfs_copy_paths"],
                    [
                        {
                            "source": str(fake_init),
                            "destination": CRAB_INIT_CONTAINER_PATH,
                            "replace": True,
                        }
                    ],
                )
                self.assertEqual(
                    term_meta["host_inspector_ignore_process_rules"][0],
                    crab_init_ignore_rules()[0],
                )

                # TerminusAgent fallback when crab-init unavailable
                term_fb_bundle = root / "term-fb"
                _write_minimal_bundle(term_fb_bundle)
                term_fb_sbx = SandboxHandle(
                    sandbox_id=SandboxId("sbx-term-fb"),
                    bundle_dir=term_fb_bundle,
                    status_port=8126,
                    last_status={},
                    llm_service_type="terminus_trace_replay",
                    launch_source="compose",
                )
                with patch(
                    "integrations.agents.terminus.ensure_crab_init_binary",
                    return_value=None,
                ):
                    term_fb = TerminusAgent(
                        term_fb_sbx,
                        TaskDescription("task"),
                        TaskConfig(),
                        runtime=Mock(),
                        llm_base_url="http://127.0.0.1:12345/v1",
                    )
                    term_fb.configure_bundle()
                    term_fb_meta = term_fb.extra_launch_metadata()
                term_fb_cfg = json.loads((term_fb_bundle / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(
                    term_fb_cfg["process"]["args"],
                    ["/bin/sh", "-c", "exec /bin/sleep infinity >/dev/null 2>&1"],
                )
                self.assertNotIn("rootfs_copy_paths", term_fb_meta)
                self.assertEqual(
                    term_fb_meta["host_inspector_ignore_process_rules"][:2],
                    sleep_infinity_ignore_rules(),
                )


class ExecTimeoutStdioDiagnosticTests(unittest.TestCase):
    def _runtime(self) -> RuncRuntime:
        temp_dir = tempfile.TemporaryDirectory(prefix="crab_stdio_hint_")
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

    def test_timeout_emits_stdio_redirect_hint_without_logging_secret_argv(self) -> None:
        runtime = self._runtime()
        scope = _ExecScope(
            token="tok",
            pid_file=Path("/tmp/unused.pid"),
            cgroup_name="exec-tok",
            cgroup_path=Path("/sys/fs/cgroup/crab/exec-tok"),
            parent_cgroup_path=Path("/sys/fs/cgroup/crab"),
        )
        proc = Mock()
        proc.communicate.side_effect = subprocess.TimeoutExpired(["runc"], 1.0)
        proc.poll.return_value = None
        proc.returncode = None

        states = {100: "Z", 200: "S"}
        with (
            patch.object(runtime, "_prepare_exec_scope", return_value=scope),
            patch("crab.runtime.runc.subprocess.Popen", return_value=proc),
            patch.object(runtime, "_exec_scope_payload_pid", return_value=100),
            patch.object(runtime, "_cgroup_pids", return_value=[200]),
            patch.object(runtime, "_pid_proc_state", side_effect=lambda p: states.get(p)),
            patch.object(runtime, "_abort_exec_process", return_value=("", "", None)),
            patch.object(runtime, "_mark_isolated_exec_filesystem_changed"),
            self.assertLogs("crab.runtime.runc", level="WARNING") as logs,
        ):
            with self.assertRaises(SandboxExecTimeout) as caught:
                runtime.exec(
                    SandboxId("sbx-bg-stdio"),
                    ["/bin/sh", "-c", "TOKEN=super-secret-xyz python3 -m http.server 8080 &"],
                    timeout_s=1.0,
                )

        self.assertIsNotNone(caught.exception.hint)
        self.assertIn(">/dev/null 2>&1 </dev/null &", str(caught.exception))
        # Warning log must never leak raw command arguments containing secrets.
        self.assertFalse(any("super-secret-xyz" in line for line in logs.output))

    def test_timeout_omits_stdio_hint_when_payload_root_still_running(self) -> None:
        runtime = self._runtime()
        scope = _ExecScope(
            token="tok2",
            pid_file=Path("/tmp/unused2.pid"),
            cgroup_name="exec-tok2",
            cgroup_path=Path("/sys/fs/cgroup/crab/exec-tok2"),
            parent_cgroup_path=Path("/sys/fs/cgroup/crab"),
        )
        proc = Mock()
        proc.communicate.side_effect = subprocess.TimeoutExpired(["runc"], 1.0)
        proc.poll.return_value = None
        proc.returncode = None

        states = {100: "S", 200: "S"}
        with (
            patch.object(runtime, "_prepare_exec_scope", return_value=scope),
            patch("crab.runtime.runc.subprocess.Popen", return_value=proc),
            patch.object(runtime, "_exec_scope_payload_pid", return_value=100),
            patch.object(runtime, "_cgroup_pids", return_value=[100, 200]),
            patch.object(runtime, "_pid_proc_state", side_effect=lambda p: states.get(p)),
            patch.object(runtime, "_abort_exec_process", return_value=("", "", None)),
            patch.object(runtime, "_mark_isolated_exec_filesystem_changed"),
        ):
            with self.assertRaises(SandboxExecTimeout) as caught:
                runtime.exec(
                    SandboxId("sbx-fg-slow"),
                    ["/bin/sh", "-c", "sleep 30"],
                    timeout_s=1.0,
                )

        self.assertIsNone(caught.exception.hint)

    def test_remote_engine_maps_timeout_hint(self) -> None:
        body = json.dumps(
            {
                "ok": False,
                "error_type": "exec_timeout",
                "timeout_s": 5.0,
                "stdout": "",
                "stderr": "",
                "hint": "redirect background daemon stdio (e.g. '>/dev/null 2>&1 </dev/null &')",
            }
        ).encode("utf-8")
        err = DaemonRequestError(408, "timeout", body=body)
        mapped = _map_exec_error(err, cmd=["sh", "-c", "bg &"], timeout_s=5.0)
        self.assertIsInstance(mapped, SandboxExecTimeout)
        assert isinstance(mapped, SandboxExecTimeout)
        self.assertIn(">/dev/null 2>&1 </dev/null &", str(mapped))


if __name__ == "__main__":
    unittest.main()
