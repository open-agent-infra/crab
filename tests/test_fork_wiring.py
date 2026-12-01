from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from crab import (
    AdapterFileSystemCWorker,
    AdapterFileSystemRWorker,
    AdapterProcessCWorker,
    AdapterProcessRWorker,
    CRExecutor,
    CRScheduler,
    CrabSystem,
    DefaultCWorker,
    DefaultRWorker,
    EBPFSandboxInspector,
    ExecutorConfig,
    InMemorySchedulerStateStore,
    InMemoryTelemetrySink,
    LocalCheckpointManager,
    RuncRuntime,
    RuncRuntimePaths,
    SandboxId,
    SandboxSnapshot,
    SchedulerConfig,
    StorageConfig,
)
from crab import forking
from crab.ids import CheckpointId
from crab.models import utc_now
from crab.runtime import CommandRunner
from crab.scheduler import FaultToleranceCheckpointingPolicy


class FakeCommandRunner(CommandRunner):
    def __init__(self) -> None:
        self.commands: list[tuple[str, ...]] = []

    def run(self, command: list[str], *, cwd: Path | None = None, timeout_seconds: float | None = None):
        _ = (cwd, timeout_seconds)
        self.commands.append(tuple(command))
        return type(
            "Result",
            (),
            {"command": tuple(command), "returncode": 0, "stdout": "", "stderr": ""},
        )()


class ForkingHelperTests(unittest.TestCase):
    def test_copy_plan_is_re_exported_from_benchmarks_support(self) -> None:
        from benchmarks import support

        self.assertIs(support.resolve_checkpoint_copy_plan, forking.resolve_checkpoint_copy_plan)

    def test_replicate_bundle_config_rewrites_per_sandbox_paths(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_fork_bundle_") as tmp:
            base = Path(tmp)
            source_dir = base / "sbx-src"
            target_dir = base / "sbx-src-fork-1"
            source_dir.mkdir()
            target_dir.mkdir()
            (base / "hostdirs" / "sbx-src" / "logs").mkdir(parents=True)
            source_cfg = {
                "mounts": [
                    {"destination": "/logs", "type": "bind", "source": str(base / "hostdirs" / "sbx-src" / "logs")},
                    {"destination": "/proc", "type": "proc", "source": "proc"},
                ],
                "process": {
                    "cwd": "/app",
                    "env": ["PATH=/usr/bin", "MARKER=1"],
                    "noNewPrivileges": False,
                    "capabilities": {"bounding": ["CAP_SETUID", "CAP_SETGID"]},
                    "user": {"uid": 0, "gid": 0},
                },
            }
            (source_dir / "config.json").write_text(json.dumps(source_cfg), encoding="utf-8")
            (target_dir / "config.json").write_text(json.dumps({"process": {}}), encoding="utf-8")

            forking.replicate_bundle_config(source_dir, target_dir, SandboxId("sbx-src"), SandboxId("sbx-src-fork-1"))

            rewritten = json.loads((target_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(
                rewritten["mounts"][0]["source"],
                str(base / "hostdirs" / "sbx-src-fork-1" / "logs"),
            )
            self.assertTrue((base / "hostdirs" / "sbx-src-fork-1" / "logs").is_dir())
            self.assertEqual(rewritten["mounts"][1]["source"], "proc")
            self.assertEqual(rewritten["process"]["cwd"], "/app")
            self.assertEqual(rewritten["process"]["env"], ["PATH=/usr/bin", "MARKER=1"])
            self.assertFalse(rewritten["process"]["noNewPrivileges"])
            self.assertEqual(rewritten["process"]["capabilities"]["bounding"], ["CAP_SETUID", "CAP_SETGID"])

    def test_rewrite_filesystem_artifact_stamps_fork_metadata(self) -> None:
        payload = json.dumps(
            {
                "sandbox_id": "sbx-src",
                "filesystem": {
                    "dataset": "pool/crab/sbx-src",
                    "snapshot": "pool/crab/sbx-src@ckpt-1",
                    "mountpoint": "/bundles/sbx-src/rootfs",
                    "fs_ref": "zfs:pool/crab/sbx-src@ckpt-1",
                    "phase": "filesystem_checkpoint",
                },
                "status": {"metadata": {"snapshot": "pool/crab/sbx-src@ckpt-1", "stdout": "keep-me"}},
            }
        ).encode("utf-8")
        fork_metadata = {
            "dataset": "pool/crab/sbx-fork",
            "snapshot": "pool/crab/sbx-fork@ckpt-1",
            "mountpoint": "/bundles/sbx-fork/rootfs",
            "fs_ref": "zfs:pool/crab/sbx-fork@ckpt-1",
        }

        rewritten = json.loads(
            forking.rewrite_filesystem_artifact(
                payload,
                target_sandbox_id=SandboxId("sbx-fork"),
                checkpoint_id=CheckpointId("ckpt-1"),
                filesystem_metadata=fork_metadata,
            ).decode("utf-8")
        )

        self.assertEqual(rewritten["sandbox_id"], "sbx-fork")
        self.assertEqual(rewritten["filesystem"]["fs_ref"], "zfs:pool/crab/sbx-fork@ckpt-1")
        self.assertEqual(rewritten["filesystem"]["snapshot"], "pool/crab/sbx-fork@ckpt-1")
        self.assertEqual(rewritten["filesystem"]["phase"], "filesystem_checkpoint")
        self.assertEqual(rewritten["status"]["metadata"]["snapshot"], "pool/crab/sbx-fork@ckpt-1")
        self.assertEqual(rewritten["status"]["metadata"]["stdout"], "keep-me")

    def test_rewrite_process_artifact_linked_rewrites_without_copying(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_fork_linked_") as tmp:
            base = Path(tmp)
            payload = json.dumps(
                {
                    "sandbox_id": "sbx-src",
                    "process_checkpoint_location": str(base / "ckpts" / "sbx-src" / "ckpt-1" / "process"),
                    "status": {"metadata": {"image_path": "old"}},
                }
            ).encode("utf-8")

            rewritten = json.loads(
                forking.rewrite_process_artifact_linked(
                    payload,
                    target_sandbox_id=SandboxId("sbx-fork"),
                    checkpoint_id=CheckpointId("ckpt-1"),
                    bundle_root=base / "bundles",
                    checkpoint_root=base / "ckpts",
                ).decode("utf-8")
            )

            self.assertEqual(rewritten["sandbox_id"], "sbx-fork")
            self.assertEqual(
                rewritten["process_checkpoint_location"],
                str(base / "ckpts" / "sbx-fork" / "ckpt-1" / "process"),
            )
            # No copytree: the fork's checkpoint dir must NOT have been created.
            self.assertFalse((base / "ckpts" / "sbx-fork").exists())


class ForkOnceTests(unittest.TestCase):
    """CrabSystem.fork_once against the real system wiring with a fake
    command runner: manifests/artifacts are cloned onto the fork id, the
    runtime adopts a description, and release hooks are safe no-ops when
    nothing is pinned."""

    def _build(self, root: Path):
        runner = FakeCommandRunner()
        telemetry = InMemoryTelemetrySink()
        inspector = EBPFSandboxInspector()
        runtime = RuncRuntime(
            command_runner=runner,
            paths=RuncRuntimePaths(
                state_root=root / "runtime-state",
                bundle_root=root / "bundles",
                checkpoint_root=root / "checkpoints",
                metadata_root=root / "sandbox-metadata",
                zfs_dataset_prefix="pool/crab",
            ),
        )
        storage = LocalCheckpointManager(
            StorageConfig(root_dir=root / "storage"),
            destroy_filesystem_ref=runtime.destroy_filesystem_ref,
        )
        executor = CRExecutor(
            ExecutorConfig(max_workers=1),
            DefaultCWorker(
                AdapterProcessCWorker(runtime),
                AdapterFileSystemCWorker(runtime),
                storage,
                runtime,
            ),
            DefaultRWorker(
                AdapterProcessRWorker(runtime),
                AdapterFileSystemRWorker(runtime),
                storage,
            ),
            telemetry,
        )
        scheduler_cfg = SchedulerConfig(
            min_checkpoint_interval_seconds=0.0,
            force_checkpoint_after_seconds=0.0,
            require_change_signal=True,
        )
        scheduler = CRScheduler(
            scheduler_cfg,
            inspector,
            runtime,
            InMemorySchedulerStateStore(),
            telemetry,
            FaultToleranceCheckpointingPolicy(scheduler_cfg),
        )
        system = CrabSystem(
            scheduler=scheduler,
            executor=executor,
            storage=storage,
            inspector=inspector,
            runtime=runtime,
            telemetry=telemetry,
        )
        return system, runtime, executor, inspector

    def test_fork_once_clones_checkpoint_state_onto_target(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_fork_once_") as tmp:
            root = Path(tmp)
            system, runtime, executor, inspector = self._build(root)
            self.addCleanup(executor.shutdown)
            source = SandboxId("sbx-src")
            bundle_dir = root / "bundles" / str(source)
            bundle_dir.mkdir(parents=True)
            (bundle_dir / "config.json").write_text(json.dumps({"process": {"cwd": "/work"}}), encoding="utf-8")
            runtime.launch("runc", {"sandbox_id": str(source), "bundle_path": str(bundle_dir)})
            inspector.upsert_snapshot(
                SandboxSnapshot(
                    sandbox_id=source,
                    runtime_name="runc",
                    is_running=True,
                    process_changed=True,
                    filesystem_changed=True,
                    observed_at=utc_now(),
                )
            )

            fork_id = SandboxId("sbx-src-fork-1")
            fork_bundle = root / "bundles" / str(fork_id)
            fork_bundle.mkdir(parents=True)
            result = system.fork_once(source, fork_id, target_rootfs_path=fork_bundle / "rootfs")

            # Fresh checkpoint was taken and cloned onto the fork id.
            self.assertEqual(result.source_sandbox_id, source)
            source_checkpoints = system.storage.list_checkpoints(source)
            self.assertIn(result.checkpoint_id, source_checkpoints)
            fork_checkpoints = system.storage.list_checkpoints(fork_id)
            self.assertIn(result.checkpoint_id, fork_checkpoints)
            fork_manifest = system.storage.get_manifest(fork_id, result.checkpoint_id)
            self.assertEqual(fork_manifest.sandbox_id, fork_id)
            # Filesystem artifact payload points at the fork's dataset/ref.
            fs_ref_payloads = [
                json.loads(system.storage.get_artifact(fork_id, result.checkpoint_id, ref).decode("utf-8"))
                for ref in fork_manifest.filesystem_artifacts
            ]
            self.assertTrue(fs_ref_payloads)
            for payload in fs_ref_payloads:
                self.assertEqual(payload["sandbox_id"], str(fork_id))
                self.assertIn(str(fork_id), str(payload["filesystem"]["fs_ref"]))
            # Runtime adopted a stopped description for the fork.
            description = runtime.describe(fork_id)
            self.assertEqual(description.status, "stopped")
            self.assertEqual(description.metadata["forked_from"], str(source))
            # The provider-level clone was issued for the fork's dataset.
            runner = runtime._runner  # test-owned fake
            self.assertIn(
                ("zfs", "clone", "-o", f"mountpoint={fork_bundle / 'rootfs'}",
                 f"pool/crab/{source}@{result.checkpoint_id}", f"pool/crab/{fork_id}"),
                runner.commands,
            )
            # No incremental chain on a fresh full checkpoint => no pin.
            self.assertFalse(result.chain_shared)
            system.release_fork(fork_id)  # safe no-op
            system.prepare_source_destroy(source)  # safe no-op

    def test_fork_once_clones_an_explicit_past_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_fork_point_") as tmp:
            root = Path(tmp)
            system, runtime, executor, inspector = self._build(root)
            self.addCleanup(executor.shutdown)
            source = SandboxId("sbx-src")
            bundle_dir = root / "bundles" / str(source)
            bundle_dir.mkdir(parents=True)
            (bundle_dir / "config.json").write_text(
                json.dumps({"process": {"cwd": "/work"}}), encoding="utf-8"
            )
            runtime.launch("runc", {"sandbox_id": str(source), "bundle_path": str(bundle_dir)})

            def signal_change() -> None:
                inspector.upsert_snapshot(
                    SandboxSnapshot(
                        sandbox_id=source,
                        runtime_name="runc",
                        is_running=True,
                        process_changed=True,
                        filesystem_changed=True,
                        observed_at=utc_now(),
                    )
                )

            signal_change()
            first = system.checkpoint_once(source, leave_running=True).checkpoint_id
            signal_change()
            second = system.checkpoint_once(source, leave_running=True).checkpoint_id
            self.assertNotEqual(first, second)

            fork_id = SandboxId("sbx-src-fork-past")
            fork_bundle = root / "bundles" / str(fork_id)
            fork_bundle.mkdir(parents=True)
            result = system.fork_once(
                source,
                fork_id,
                checkpoint_id=first,
                target_rootfs_path=fork_bundle / "rootfs",
            )

            self.assertEqual(result.checkpoint_id, first)
            self.assertEqual(result.filesystem_checkpoint_id, first)
            # The past checkpoint was cloned as-is: no third checkpoint of
            # the live source was taken.
            self.assertEqual(set(system.storage.list_checkpoints(source)), {first, second})
            # And the provider clone came off the fork point's snapshot,
            # not the latest one.
            runner = runtime._runner  # test-owned fake
            self.assertIn(
                ("zfs", "clone", "-o", f"mountpoint={fork_bundle / 'rootfs'}",
                 f"pool/crab/{source}@{first}", f"pool/crab/{fork_id}"),
                runner.commands,
            )

    def test_filesystem_checkpoint_restore_and_auto_fork_fallback_without_criu(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_fs_mode_") as tmp:
            root = Path(tmp)
            system, runtime, executor, inspector = self._build(root)
            self.addCleanup(executor.shutdown)
            source = SandboxId("sbx-qemu")
            bundle_dir = root / "bundles" / str(source)
            bundle_dir.mkdir(parents=True)
            (bundle_dir / "config.json").write_text(
                json.dumps({"process": {"cwd": "/work"}}), encoding="utf-8"
            )
            runtime.launch("runc", {"sandbox_id": str(source), "bundle_path": str(bundle_dir)})
            inspector.upsert_snapshot(
                SandboxSnapshot(
                    sandbox_id=source,
                    runtime_name="runc",
                    is_running=True,
                    process_changed=True,
                    filesystem_changed=True,
                    observed_at=utc_now(),
                )
            )
            runner = runtime._runner
            base_run = runner.run

            def fake_run(command, *, cwd=None, timeout_seconds=None):
                if len(command) >= 2 and command[-2] == "state":
                    return type(
                        "Result",
                        (),
                        {
                            "command": tuple(command),
                            "returncode": 0,
                            "stdout": json.dumps(
                                {"id": command[-1], "status": "running", "pid": 4242}
                            ),
                            "stderr": "",
                        },
                    )()
                return base_run(command, cwd=cwd, timeout_seconds=timeout_seconds)

            runner.run = fake_run

            # 1) Filesystem-only checkpoint skips runc/CRIU process checkpoint, preserves user
            #    metadata, and prevents user keys from spoofing internal manifest fields.
            runner.commands.clear()
            fs_ckpt = system.checkpoint_once(
                source,
                leave_running=True,
                mode="filesystem",
                label="agenux-fs",
                user_metadata={
                    "agenux-image": "tb-s57-qemu:v1",
                    "logical_checkpoint": True,
                    "process_restore_checkpoint_id": "spoof-proc-ckpt",
                },
            )
            self.assertEqual(fs_ckpt.status.value, "succeeded")
            manifest = system.storage.get_manifest(source, fs_ckpt.checkpoint_id)
            self.assertEqual(manifest.process_artifacts, [])
            self.assertTrue(manifest.filesystem_artifacts)
            self.assertEqual(manifest.metadata.get("agenux-image"), "tb-s57-qemu:v1")
            self.assertEqual(manifest.metadata.get("label"), "agenux-fs")
            self.assertEqual(manifest.metadata.get("mode"), "filesystem")
            self.assertFalse(bool(manifest.metadata.get("logical_checkpoint", False)))
            self.assertIsNone(manifest.metadata.get("process_restore_checkpoint_id"))
            self.assertEqual(
                manifest.metadata.get("user_metadata", {}).get("agenux-image"),
                "tb-s57-qemu:v1",
            )
            self.assertFalse(any("checkpoint" in cmd for cmd in runner.commands))

            # 2) Full-mode restore of a filesystem-only checkpoint MUST be rejected BEFORE
            #    killing the running container (`runc delete`) or rolling back ZFS, whereas
            #    filesystem restore rolls back ZFS and boots fresh container init.
            runner.commands.clear()
            bad_restore = system.restore_once(source, fs_ckpt.checkpoint_id, mode="full")
            self.assertEqual(bad_restore.status.value, "failed")
            self.assertEqual(bad_restore.failure_code.value, "validation_error")
            self.assertFalse(any("delete" in cmd for cmd in runner.commands))
            self.assertFalse(any("rollback" in cmd for cmd in runner.commands))
            self.assertEqual(runtime.describe(source).status, "running")

            from crab.ids import JobId
            from crab.models import RestoreJob

            direct_bad = executor.run_restore(
                RestoreJob(
                    job_id=JobId.new(),
                    sandbox_id=source,
                    checkpoint_id=fs_ckpt.checkpoint_id,
                    requested_at=utc_now(),
                    reason="manual",
                    metadata={"mode": "full"},
                )
            )
            self.assertEqual(direct_bad.status.value, "failed")
            self.assertEqual(direct_bad.failure_code.value, "validation_error")
            self.assertFalse(any("rollback" in cmd for cmd in runner.commands))

            ok_restore = system.restore_once(source, fs_ckpt.checkpoint_id, mode="filesystem")
            self.assertEqual(ok_restore.status.value, "succeeded")
            self.assertTrue(any("rollback" in cmd for cmd in runner.commands))
            self.assertTrue(any(cmd[-2:] == ("start", str(source)) for cmd in runner.commands))

            # 3) mode='auto' fork falls back to filesystem ZFS CoW clone when live CRIU dump fails
            #    (e.g. uncheckpointable QEMU/TUN/sudo process inside the source container).
            orig_run = runner.run

            def fail_process_checkpoint(command, *, cwd=None, timeout_seconds=None):
                if "checkpoint" in command:
                    return type(
                        "Result",
                        (),
                        {
                            "command": tuple(command),
                            "returncode": 1,
                            "stdout": "",
                            "stderr": "criu dump failed: unsupported tun/jit mapping",
                        },
                    )()
                return orig_run(command, cwd=cwd, timeout_seconds=timeout_seconds)

            runner.run = fail_process_checkpoint
            fork_id = SandboxId("sbx-qemu-fork-1")
            fork_bundle = root / "bundles" / str(fork_id)
            fork_bundle.mkdir(parents=True)
            fork_res = system.fork_once(
                source,
                fork_id,
                target_rootfs_path=fork_bundle / "rootfs",
                mode="auto",
            )
            self.assertFalse(fork_res.process_restorable)
            fork_manifest = system.storage.get_manifest(fork_id, fork_res.checkpoint_id)
            self.assertEqual(fork_manifest.process_artifacts, [])
            self.assertTrue(fork_manifest.filesystem_artifacts)


if __name__ == "__main__":
    unittest.main()


class ForkNetworkNamespaceRetargetTests(unittest.TestCase):
    """A fork must run in its own netns: inheriting the source's spec made
    it share the source's network stack, so its egress was attributed to
    the source and its own lease went unused (found by a D2 E2E)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="crab_fork_netns_")
        self.addCleanup(self._tmp.cleanup)
        self.bundle = Path(self._tmp.name) / "bundle"
        self.bundle.mkdir()

    def _write(self, namespaces) -> Path:
        config = {"linux": {"namespaces": namespaces}, "process": {"args": ["sh"]}}
        path = self.bundle / "config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return path

    def test_rewrites_only_the_network_namespace(self) -> None:
        path = self._write(
            [
                {"type": "pid"},
                {"type": "network", "path": "/var/run/netns/ts-source"},
                {"type": "mount"},
            ]
        )
        changed = forking.retarget_bundle_network_namespace(
            self.bundle, "/var/run/netns/ts-fork"
        )
        self.assertTrue(changed)
        namespaces = json.loads(path.read_text(encoding="utf-8"))["linux"]["namespaces"]
        self.assertEqual(
            namespaces,
            [
                {"type": "pid"},
                {"type": "network", "path": "/var/run/netns/ts-fork"},
                {"type": "mount"},
            ],
        )

    def test_no_change_when_already_correct_or_absent(self) -> None:
        self._write([{"type": "network", "path": "/var/run/netns/ts-fork"}])
        self.assertFalse(
            forking.retarget_bundle_network_namespace(self.bundle, "/var/run/netns/ts-fork")
        )
        # Host networking (no network namespace entry) is left alone.
        self._write([{"type": "pid"}])
        self.assertFalse(
            forking.retarget_bundle_network_namespace(self.bundle, "/var/run/netns/ts-fork")
        )

    def test_missing_or_broken_config_is_tolerated(self) -> None:
        empty = Path(self._tmp.name) / "empty"
        empty.mkdir()
        self.assertFalse(
            forking.retarget_bundle_network_namespace(empty, "/var/run/netns/ts-fork")
        )
        (self.bundle / "config.json").write_text("{not json", encoding="utf-8")
        self.assertFalse(
            forking.retarget_bundle_network_namespace(self.bundle, "/var/run/netns/ts-fork")
        )


class EngineForkPointTests(unittest.TestCase):
    """`Engine.fork_sandbox(checkpoint_id=...)` branches from a stored
    checkpoint instead of the sandbox's live state."""

    def _engine(self, *, checkpoints: list[CheckpointId]):
        from crab.engine import Engine

        calls: dict = {}

        class _Storage:
            def list_checkpoints(_self, sandbox_id):
                return list(checkpoints)

        class _System:
            storage = _Storage()

            def validate_standalone_fork_policy(_self, effects):
                return None

            def fork_once(_self, source, target, *, checkpoint_id=None, target_rootfs_path):
                calls["fork_point"] = checkpoint_id
                return type(
                    "Result", (), {"checkpoint_id": checkpoint_id or CheckpointId("fresh")}
                )()

            def restore_once(_self, sandbox_id, checkpoint_id, *, restore_metadata=None):
                calls["restored_from"] = checkpoint_id
                return type(
                    "Result", (), {"status": type("S", (), {"value": "succeeded"})()}
                )()

        class _Runtime:
            name = "runc"
            paths = type("P", (), {"bundle_root": Path("/tmp/crab-fake-bundles")})()

            def bundle_path_for(_self, sandbox_id):
                return Path("/tmp/crab-fake-bundles") / str(sandbox_id)

        engine = Engine.__new__(Engine)  # bypass full construction
        engine._system = _System()
        engine._runtime = _Runtime()
        engine._network_manager = None
        engine.repair_network_lease = lambda sandbox_id: None
        return engine, calls

    def _fork(self, engine, **kwargs):
        from unittest import mock

        with mock.patch.object(forking, "replicate_bundle_config"), mock.patch(
            "shutil.copy2"
        ), mock.patch("pathlib.Path.mkdir"), mock.patch(
            "pathlib.Path.is_file", return_value=False
        ):
            return engine.fork_sandbox(SandboxId("src"), **kwargs)

    def test_an_explicit_checkpoint_is_the_fork_point(self) -> None:
        engine, calls = self._engine(checkpoints=[CheckpointId("ckpt-1")])
        fork_ids = self._fork(engine, count=1, checkpoint_id=CheckpointId("ckpt-1"))
        self.assertEqual(len(fork_ids), 1)
        # No fresh checkpoint of the source: the stored one is cloned, and
        # the fork restores from exactly that point.
        self.assertEqual(calls["fork_point"], CheckpointId("ckpt-1"))
        self.assertEqual(calls["restored_from"], CheckpointId("ckpt-1"))

    def test_omitting_it_keeps_the_live_state_behaviour(self) -> None:
        engine, calls = self._engine(checkpoints=[CheckpointId("ckpt-1")])
        self._fork(engine, count=1)
        # None means "checkpoint the live state now", CrabSystem's default.
        self.assertIsNone(calls["fork_point"])

    def test_an_unknown_checkpoint_is_refused_before_any_fork_exists(self) -> None:
        engine, calls = self._engine(checkpoints=[CheckpointId("ckpt-1")])
        with self.assertRaises(ValueError):
            self._fork(engine, count=2, checkpoint_id=CheckpointId("ckpt-missing"))
        # Nothing was cloned, so no bundle or lease was left behind.
        self.assertEqual(calls, {})

    def test_auto_mode_process_restore_fallback_clears_process_baseline_and_preserves_storage_errors(
        self,
    ) -> None:
        from crab.engine import Engine
        from crab.models import FailureCode

        events: list[tuple] = []
        state = {"failure_code": FailureCode.RUNTIME_ERROR}

        class _Storage:
            def list_checkpoints(_self, sandbox_id):
                return [CheckpointId("ckpt-1")]

        class _System:
            storage = _Storage()

            def _normalize_checkpoint_mode(_self, mode, *, allow_auto=False):
                return mode

            def validate_standalone_fork_policy(_self, effects):
                return None

            def fork_once(
                _self, source, target, *, checkpoint_id=None, target_rootfs_path, mode=None
            ):
                events.append(("fork_once", str(target), mode))
                return type(
                    "Result",
                    (),
                    {
                        "checkpoint_id": CheckpointId("ckpt-1"),
                        "process_restorable": True,
                    },
                )()

            def restore_once(_self, sandbox_id, checkpoint_id, *, restore_metadata=None):
                events.append(("restore_once", str(sandbox_id)))
                return type(
                    "Result",
                    (),
                    {
                        "status": type("S", (), {"value": "failed"})(),
                        "failure_code": state["failure_code"],
                    },
                )()

            def _mark_current_restore_sources_incomplete(_self, sandbox_id, checkpoint_id):
                events.append(("mark_incomplete", str(sandbox_id), str(checkpoint_id)))

            def _mark_sandbox_running(_self, sandbox_id):
                events.append(("mark_running", str(sandbox_id)))

            def release_fork(_self, sandbox_id):
                events.append(("release_fork", str(sandbox_id)))

        class _Runtime:
            name = "runc"
            paths = type("P", (), {"bundle_root": Path("/tmp/crab-fake-bundles")})()

            def bundle_path_for(_self, sandbox_id):
                return Path("/tmp/crab-fake-bundles") / str(sandbox_id)

            def start(_self, sandbox_id):
                events.append(("runtime_start", str(sandbox_id)))

            def delete(_self, sandbox_id):
                events.append(("runtime_delete", str(sandbox_id)))

        engine = Engine.__new__(Engine)
        engine._system = _System()
        engine._runtime = _Runtime()
        engine._network_manager = None
        engine.repair_network_lease = lambda sandbox_id: True

        fork_ids = self._fork(engine, count=1, mode="auto")
        self.assertEqual(len(fork_ids), 1)
        fid = str(fork_ids[0])
        self.assertIn(("runtime_start", fid), events)
        self.assertIn(("mark_incomplete", fid, "ckpt-1"), events)
        self.assertIn(("mark_running", fid), events)

        events.clear()
        state["failure_code"] = FailureCode.STORAGE_ERROR
        with self.assertRaises(RuntimeError):
            self._fork(engine, count=1, mode="auto")
        self.assertFalse(any(ev[0] == "runtime_start" for ev in events))
