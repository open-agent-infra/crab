from __future__ import annotations

import http.client
import json
import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

from crab import CheckpointId, JobId, RuncRuntime, RuncRuntimePaths, SandboxId
from crab.config import StorageConfig
from crab.daemon.server import DaemonServer, _BadRequest, _Routes, _build_handler
from crab.daemon.transport import (
    FORBIDDEN_CLIENT_LAUNCH_METADATA_KEYS,
    DaemonClient,
    DaemonRequestError,
    serve_unix_socket,
)
from crab.engine import Engine
from crab.gateway.server import GatewayServer
from crab.journal import ActionJournal
from crab.runtime.base import CommandResult
from crab.runtime.runc import (
    _chown_chmod_nofollow,
    _lookup_unix_id,
    _repair_postfix_rootfs_permissions,
)
from crab.storage.local import LocalCheckpointManager
from crab.system import CrabSystem

# Independent expected set so removing a key from the production constant
# immediately fails regression tests rather than silently shrinking coverage.
EXPECTED_FORBIDDEN_LAUNCH_KEYS: frozenset[str] = frozenset(
    {
        "bundle_path",
        "rootfs_path",
        "zfs_dataset",
        "rootfs_copy_paths",
        "rootfs_post_clone_copy_paths",
        "rootfs_init_dirs",
        "work_dir_host_path",
        "network_namespace_path",
        "shared_rootfs_key",
        "shared_rootfs_persist",
        "_crab_rootfs_post_clone_copy_paths",
        "_crab_runtime_prepared",
        "_crab_runtime_reuse_existing_rootfs",
        "_daemon_init_ignore_process_rules",
    }
)


def _write_minimal_bundle(bundle_dir: Path) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "config.json").write_text(
        json.dumps({"ociVersion": "1.0.2", "process": {"args": ["sh"]}}),
        encoding="utf-8",
    )


class StrictIdentifierValidationTests(unittest.TestCase):
    def test_accepts_valid_identifiers(self) -> None:
        valid_values = (
            "a",
            "0",
            "sbx-1234567890ab",
            "ckpt_1.2-3",
            "A" * 128,
            "job.alpha_beta-9",
        )
        for cls in (SandboxId, CheckpointId, JobId):
            for value in valid_values:
                with self.subTest(cls=cls.__name__, value=value):
                    parsed = cls(value)
                    self.assertEqual(str(parsed), value)

    def test_rejects_traversal_slashes_dots_nul_newline_non_str_and_overlong(self) -> None:
        invalid_values: tuple[object, ...] = (
            "",
            None,
            123,
            ".",
            "..",
            ".hidden",
            "-leading-dash",
            "_leading_underscore",
            "../escape",
            "a/b",
            "a\\b",
            "a..b",
            "sbx..1",
            "sbx-1\x00",
            "sbx-1\n",
            "sbx 1",
            "sbx:1",
            "sbx%2f1",
            "a" * 129,
        )
        for cls in (SandboxId, CheckpointId, JobId):
            for bad in invalid_values:
                with self.subTest(cls=cls.__name__, bad=bad):
                    with self.assertRaises(ValueError):
                        cls(bad)  # type: ignore[arg-type]

    def test_legacy_invalid_manifest_and_journal_ids_are_skipped_gracefully(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_legacy_ids_") as tmp:
            root = Path(tmp)
            storage = LocalCheckpointManager(StorageConfig(root_dir=root / "storage"))
            sid = SandboxId("sbx-legacy-1")
            valid_ckpt = CheckpointId("ckpt-valid-1")
            child_ckpt = CheckpointId("ckpt-valid-2")
            manifest_dir = root / "storage" / "manifests" / str(sid)
            manifest_dir.mkdir(parents=True, exist_ok=True)
            (manifest_dir / f"{valid_ckpt}.json").write_text(
                json.dumps(
                    {
                        "checkpoint_id": str(valid_ckpt),
                        "sandbox_id": str(sid),
                        "created_at": "2026-01-01T00:00:01+00:00",
                    }
                ),
                encoding="utf-8",
            )
            (manifest_dir / f"{child_ckpt}.json").write_text(
                json.dumps(
                    {
                        "checkpoint_id": str(child_ckpt),
                        "sandbox_id": str(sid),
                        "parent_checkpoint_id": str(valid_ckpt),
                        "created_at": "2026-01-01T00:00:02+00:00",
                    }
                ),
                encoding="utf-8",
            )
            # Inject a legacy/corrupt manifest with an invalid checkpoint_id.
            bad_manifest = manifest_dir / "bad.json"
            bad_manifest.write_text(
                json.dumps(
                    {
                        "checkpoint_id": "../legacy-bad",
                        "sandbox_id": str(sid),
                        "created_at": "2026-01-01T00:00:00+00:00",
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(storage.list_checkpoints(sid), [valid_ckpt, child_ckpt])
            self.assertEqual(storage.descendants(sid, valid_ckpt), [child_ckpt])

            # Inject a legacy/corrupt journal filename alongside a valid sandbox journal.
            journal_dir = root / "journal"
            journal = ActionJournal(journal_dir)
            (journal_dir / ".corrupt-legacy.jsonl").write_text("{}\n", encoding="utf-8")
            journal.record_egress(
                SandboxId("sbx-good-1"),
                payload={"effect": "deferred", "txn_id": "txn-1"},
                txn_id="txn-1",
            )
            fake_sys = SimpleNamespace(journal=journal)
            appended = CrabSystem.backfill_lost_effects(fake_sys)  # type: ignore[arg-type]
            self.assertEqual(appended, 1)

    def test_fork_sandbox_bounds_generated_fork_ids_for_long_source_ids(self) -> None:
        for length in (114, 115, 128):
            with self.subTest(source_len=length):
                with tempfile.TemporaryDirectory(prefix="crab_fork_len_") as tmp:
                    root = Path(tmp)
                    source_id = SandboxId("a" * (length - 1) + "z")
                    bundle_root = root / "bundles"
                    src_bundle = bundle_root / str(source_id)
                    src_bundle.mkdir(parents=True)
                    (src_bundle / "config.json").write_text(
                        json.dumps({"linux": {"namespaces": []}}), encoding="utf-8"
                    )

                    runtime = Mock()
                    runtime.paths = RuncRuntimePaths(
                        state_root=root / "state",
                        bundle_root=bundle_root,
                        checkpoint_root=root / "checkpoints",
                        metadata_root=root / "metadata",
                        zfs_dataset_prefix="pool/crab",
                    )
                    runtime.bundle_path_for.return_value = src_bundle
                    runtime.describe.return_value = SimpleNamespace(metadata={})

                    system = Mock()
                    system.fork_once.side_effect = (
                        lambda src, target, **kwargs: SimpleNamespace(
                            status=SimpleNamespace(value="succeeded"),
                            checkpoint_id=CheckpointId("ckpt-fork-1"),
                            message="",
                        )
                    )
                    system.restore_once.return_value = SimpleNamespace(
                        status=SimpleNamespace(value="succeeded"),
                        message="",
                    )
                    engine = SimpleNamespace(
                        runtime=runtime,
                        system=system,
                        _network_manager=None,
                    )

                    with patch("crab.forking.replicate_bundle_config"):
                        first_gen = Engine.fork_sandbox(engine, source_id, count=1)  # type: ignore[arg-type]
                    self.assertEqual(len(first_gen), 1)
                    self.assertLessEqual(len(str(first_gen[0])), 128)
                    self.assertIsInstance(first_gen[0], SandboxId)

                    # Repeated fork from the max-length child also succeeds.
                    child_bundle = bundle_root / str(first_gen[0])
                    child_bundle.mkdir(parents=True, exist_ok=True)
                    (child_bundle / "config.json").write_text(
                        json.dumps({"linux": {"namespaces": []}}), encoding="utf-8"
                    )
                    runtime.bundle_path_for.return_value = child_bundle
                    with patch("crab.forking.replicate_bundle_config"):
                        second_gen = Engine.fork_sandbox(engine, first_gen[0], count=1)  # type: ignore[arg-type]
                    self.assertEqual(len(second_gen), 1)
                    self.assertLessEqual(len(str(second_gen[0])), 128)
                    self.assertNotEqual(second_gen[0], first_gen[0])


class PostfixPermissionRepairConfinementTests(unittest.TestCase):
    @staticmethod
    def _seed_postfix_rootfs(rootfs: Path) -> None:
        (rootfs / "etc").mkdir(parents=True, exist_ok=True)
        (rootfs / "etc" / "passwd").write_text(
            "postfix:x:101:103::/var/spool/postfix:/usr/sbin/nologin\n",
            encoding="utf-8",
        )
        (rootfs / "etc" / "group").write_text(
            "postfix:x:103:\npostdrop:x:104:\n",
            encoding="utf-8",
        )
        spool = rootfs / "var" / "spool" / "postfix"
        spool.mkdir(parents=True, exist_ok=True)
        for name in ("active", "defer", "private", "maildrop", "public", "pid"):
            subdir = spool / name
            subdir.mkdir(parents=True, exist_ok=True)
            subdir.chmod(0o755)
        restart = spool / "restart"
        restart.write_text("", encoding="utf-8")
        restart.chmod(0o600)
        var_lib = rootfs / "var" / "lib" / "postfix"
        var_lib.mkdir(parents=True, exist_ok=True)
        var_lib.chmod(0o700)

    def test_legitimate_postfix_repair_updates_modes_and_calls_fchown(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_postfix_ok_") as tmp:
            rootfs = Path(tmp) / "rootfs"
            self._seed_postfix_rootfs(rootfs)

            expected_inodes = {
                (rootfs / "var" / "spool" / "postfix").stat().st_ino: (0, 0),
                (rootfs / "var" / "spool" / "postfix" / "active").stat().st_ino: (101, 103),
                (rootfs / "var" / "spool" / "postfix" / "defer").stat().st_ino: (101, 103),
                (rootfs / "var" / "spool" / "postfix" / "private").stat().st_ino: (101, 103),
                (rootfs / "var" / "spool" / "postfix" / "maildrop").stat().st_ino: (101, 104),
                (rootfs / "var" / "spool" / "postfix" / "public").stat().st_ino: (101, 104),
                (rootfs / "var" / "spool" / "postfix" / "pid").stat().st_ino: (0, 0),
                (rootfs / "var" / "spool" / "postfix" / "restart").stat().st_ino: (0, 0),
                (rootfs / "var" / "lib" / "postfix").stat().st_ino: (101, 104),
            }
            observed_fchown: dict[int, tuple[int, int]] = {}

            def _record_fchown(fd: int, uid: int, gid: int) -> None:
                observed_fchown[os.fstat(fd).st_ino] = (uid, gid)

            with patch("os.fchown", side_effect=_record_fchown):
                _repair_postfix_rootfs_permissions(rootfs)

            self.assertEqual(observed_fchown, expected_inodes)
            self.assertEqual(
                (rootfs / "var" / "spool" / "postfix").stat().st_mode & 0o7777, 0o755
            )
            self.assertEqual(
                (rootfs / "var" / "spool" / "postfix" / "active").stat().st_mode & 0o7777,
                0o700,
            )
            self.assertEqual(
                (rootfs / "var" / "spool" / "postfix" / "maildrop").stat().st_mode & 0o7777,
                0o1730,
            )
            self.assertEqual(
                (rootfs / "var" / "spool" / "postfix" / "public").stat().st_mode & 0o7777,
                0o2710,
            )
            self.assertEqual(
                (rootfs / "var" / "spool" / "postfix" / "pid").stat().st_mode & 0o7777, 0o755
            )
            self.assertEqual(
                (rootfs / "var" / "spool" / "postfix" / "restart").stat().st_mode & 0o7777,
                0o644,
            )
            self.assertEqual(
                (rootfs / "var" / "lib" / "postfix").stat().st_mode & 0o7777, 0o755
            )

    def test_rejects_escaping_symlinks_across_all_postfix_paths(self) -> None:
        cases = (
            ("var/spool/postfix", "../../../outside-dir"),
            ("var/spool/postfix/active", "../../../../outside-dir"),
            ("var/spool/postfix/maildrop", "../../../../outside-dir"),
            ("var/spool/postfix/pid", "../../../../outside-dir"),
            ("var/spool/postfix/restart", "../../../../outside-file"),
            ("var/lib/postfix", "../../../outside-dir"),
            ("etc/passwd", "../../outside-file"),
            ("etc/group", "../../outside-file"),
        )
        for rel_target, link_dest in cases:
            with self.subTest(rel_target=rel_target):
                with tempfile.TemporaryDirectory(prefix="crab_postfix_esc_") as tmp:
                    root = Path(tmp)
                    outside_dir = root / "outside-dir"
                    outside_dir.mkdir(mode=0o700)
                    outside_dir.chmod(0o700)
                    outside_file = root / "outside-file"
                    outside_file.write_text(
                        "postfix:x:999:999::/:/bin/false\npostdrop:x:998:\n",
                        encoding="utf-8",
                    )
                    outside_file.chmod(0o600)

                    rootfs = root / "rootfs"
                    self._seed_postfix_rootfs(rootfs)

                    victim = rootfs / rel_target
                    if victim.is_dir():
                        shutil.rmtree(victim)
                    elif victim.exists() or victim.is_symlink():
                        victim.unlink()
                    victim.symlink_to(link_dest)

                    with (
                        patch("os.fchown") as mock_fchown,
                        patch("os.fchmod") as mock_fchmod,
                    ):
                        with self.assertRaises(ValueError):
                            _repair_postfix_rootfs_permissions(rootfs)
                        mock_fchown.assert_not_called()
                        mock_fchmod.assert_not_called()

                    self.assertEqual(outside_dir.stat().st_mode & 0o7777, 0o700)
                    self.assertEqual(outside_file.stat().st_mode & 0o7777, 0o600)

    def test_chown_chmod_nofollow_and_lookup_unix_id_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_nofollow_") as tmp:
            root = Path(tmp)
            target_dir = root / "dir"
            target_dir.mkdir()
            target_dir.chmod(0o755)
            target_file = root / "file"
            target_file.write_text("hello", encoding="utf-8")
            target_file.chmod(0o600)
            link_to_dir = root / "dir-link"
            link_to_dir.symlink_to(target_dir)
            link_to_file = root / "file-link"
            link_to_file.symlink_to(target_file)
            fifo_path = root / "pipe"
            os.mkfifo(fifo_path)

            uid, gid = os.getuid(), os.getgid()

            # Valid real fchown + fchmod with current uid/gid works without root.
            _chown_chmod_nofollow(target_dir, uid, gid, 0o700, require_dir=True)
            self.assertEqual(target_dir.stat().st_mode & 0o7777, 0o700)
            _chown_chmod_nofollow(target_file, uid, gid, 0o644, require_dir=False)
            self.assertEqual(target_file.stat().st_mode & 0o7777, 0o644)

            # Symlinks, wrong file types, and FIFOs fail closed.
            with self.assertRaises(ValueError):
                _chown_chmod_nofollow(link_to_dir, uid, gid, 0o700, require_dir=True)
            with self.assertRaises(ValueError):
                _chown_chmod_nofollow(link_to_file, uid, gid, 0o644, require_dir=False)
            with self.assertRaises(ValueError):
                _chown_chmod_nofollow(target_file, uid, gid, 0o700, require_dir=True)
            with self.assertRaises(ValueError):
                _chown_chmod_nofollow(fifo_path, uid, gid, 0o644, require_dir=False)

            # _lookup_unix_id rejects symlinks, directories, and FIFOs without hanging.
            with self.assertRaises(ValueError):
                _lookup_unix_id(link_to_file, "postfix", field_index=2)
            with self.assertRaises(ValueError):
                _lookup_unix_id(target_dir, "postfix", field_index=2)
            with self.assertRaises(ValueError):
                _lookup_unix_id(fifo_path, "postfix", field_index=2)

            # Simulated TOCTOU inode swap between lstat and fstat fails closed.
            real_lstat = os.lstat(target_dir)
            fake_fstat = os.stat_result(
                (
                    real_lstat.st_mode,
                    real_lstat.st_ino + 1,
                    real_lstat.st_dev,
                    real_lstat.st_nlink,
                    real_lstat.st_uid,
                    real_lstat.st_gid,
                    real_lstat.st_size,
                    real_lstat.st_atime,
                    real_lstat.st_mtime,
                    real_lstat.st_ctime,
                )
            )
            with (
                patch("os.fstat", return_value=fake_fstat),
                patch("os.fchown") as mock_fchown,
                patch("os.fchmod") as mock_fchmod,
            ):
                with self.assertRaises(ValueError):
                    _chown_chmod_nofollow(target_dir, uid, gid, 0o755, require_dir=True)
                mock_fchown.assert_not_called()
                mock_fchmod.assert_not_called()


class RuncCleanupFailedLaunchConfinementTests(unittest.TestCase):
    def test_resolve_launch_request_and_cleanup_failed_launch_confinement(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_runc_cleanup_") as tmp:
            root = Path(tmp)
            bundle_root = root / "bundles"
            bundle_root.mkdir()
            outside = root / "victim-host-dir"
            outside.mkdir()
            marker = outside / "important.txt"
            marker.write_text("KEEP", encoding="utf-8")

            fs_provider = Mock()
            fs_provider.default_dataset_name.side_effect = lambda sid: f"pool/crab/{sid}"
            runtime = RuncRuntime(
                paths=RuncRuntimePaths(
                    state_root=root / "state",
                    bundle_root=bundle_root,
                    checkpoint_root=root / "checkpoints",
                    metadata_root=root / "metadata",
                    zfs_dataset_prefix="pool/crab",
                ),
                fs_provider=fs_provider,
            )

            # _resolve_launch_request rejects traversal sandbox_id and out-of-root/symlink bundle_path.
            with self.assertRaises(ValueError):
                runtime._resolve_launch_request("runc", {"sandbox_id": "../victim"})
            for bad_bundle in (
                Path("/"),
                bundle_root,
                outside,
                bundle_root / ".." / "victim-host-dir",
            ):
                with self.subTest(resolve_bad_bundle=str(bad_bundle)):
                    with self.assertRaises(ValueError):
                        runtime._resolve_launch_request(
                            "runc",
                            {"sandbox_id": "sbx-safe-1", "bundle_path": str(bad_bundle)},
                        )

            symlink_bundle = bundle_root / "sbx-link-1"
            symlink_bundle.symlink_to(outside)
            with self.assertRaises(ValueError):
                runtime._resolve_launch_request(
                    "runc",
                    {"sandbox_id": "sbx-link-1", "bundle_path": str(symlink_bundle)},
                )

            # cleanup_failed_launch rejects invalid sandbox_id before touching anything.
            with self.assertRaises(ValueError):
                runtime.cleanup_failed_launch("../victim")  # type: ignore[arg-type]

            with patch.object(runtime, "delete_runtime"):
                # Mock destructive primitives for refusal cases (especially Path("/")) so a
                # future regression can never invoke real host deletion.
                for dangerous_path in (
                    Path("/"),
                    bundle_root,
                    outside,
                    bundle_root / ".." / "victim-host-dir",
                ):
                    with self.subTest(dangerous_path=str(dangerous_path)):
                        with (
                            patch("crab.runtime.runc.shutil.rmtree") as mock_rmtree,
                            patch.object(Path, "unlink") as mock_unlink,
                        ):
                            errs = runtime.cleanup_failed_launch(
                                SandboxId("sbx-safe-1"),
                                bundle_path=dangerous_path,
                            )
                            mock_rmtree.assert_not_called()
                            # Only metadata_path.unlink() may be called, never the dangerous bundle.
                            for call in mock_unlink.call_args_list:
                                self.assertNotEqual(call.args, (dangerous_path,))
                        self.assertTrue(
                            any("outside bundle_root" in e for e in errs),
                            f"expected refusal error, got {errs!r}",
                        )
                        self.assertTrue(outside.is_dir())
                        self.assertEqual(marker.read_text(encoding="utf-8"), "KEEP")
                        self.assertTrue(bundle_root.is_dir())

                # Real unlink inside temp fixture: symlink pointing outside is unlinked without following.
                errs = runtime.cleanup_failed_launch(
                    SandboxId("sbx-link-1"),
                    bundle_path=symlink_bundle,
                )
                self.assertEqual(errs, ())
                self.assertFalse(symlink_bundle.is_symlink())
                self.assertTrue(outside.is_dir())
                self.assertEqual(marker.read_text(encoding="utf-8"), "KEEP")

                # Real rmtree inside temp fixture: legitimate bundle directory IS removed cleanly.
                legit_bundle = bundle_root / "sbx-legit-1"
                legit_bundle.mkdir()
                (legit_bundle / "config.json").write_text("{}", encoding="utf-8")
                errs = runtime.cleanup_failed_launch(
                    SandboxId("sbx-legit-1"),
                    bundle_path=legit_bundle,
                )
                self.assertEqual(errs, ())
                self.assertFalse(legit_bundle.exists())

    def test_launch_keeps_generated_sandbox_id_stable_when_omitted_or_none(self) -> None:
        for initial_metadata in (None, {"sandbox_id": None}):
            with self.subTest(initial_metadata=initial_metadata):
                with tempfile.TemporaryDirectory(prefix="crab_runc_genid_") as tmp:
                    root = Path(tmp)
                    commands: list[tuple[str, ...]] = []

                    class _Runner:
                        def run(self, command, **kwargs):
                            commands.append(tuple(command))
                            return CommandResult(
                                command=tuple(command),
                                returncode=0,
                                stdout="",
                                stderr="",
                            )

                    fs_provider = Mock()
                    fs_provider.default_dataset_name.side_effect = (
                        lambda sid: f"pool/crab/{sid}"
                    )
                    fs_provider.dataset_exists.return_value = False
                    runtime = RuncRuntime(
                        command_runner=_Runner(),
                        paths=RuncRuntimePaths(
                            state_root=root / "state",
                            bundle_root=root / "bundles",
                            checkpoint_root=root / "checkpoints",
                            metadata_root=root / "metadata",
                            zfs_dataset_prefix="pool/crab",
                        ),
                        fs_provider=fs_provider,
                    )

                    md_arg = None if initial_metadata is None else dict(initial_metadata)
                    launched_id = runtime.launch("runc", md_arg)
                    create_cmds = [c for c in commands if "create" in c]
                    start_cmds = [c for c in commands if "start" in c]
                    self.assertEqual(len(create_cmds), 1)
                    self.assertEqual(len(start_cmds), 1)
                    self.assertEqual(create_cmds[0][-1], str(launched_id))
                    self.assertEqual(start_cmds[0][-1], str(launched_id))
                    # Dataset prepared matches the exact launched sandbox_id.
                    create_ds_calls = fs_provider.create_dataset.call_args_list
                    self.assertEqual(len(create_ds_calls), 1)
                    self.assertEqual(
                        create_ds_calls[0].kwargs.get("sandbox_id"), launched_id
                    )

    def test_write_bundle_spec_confines_bundle_dir_before_running_runc(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_runc_spec_") as tmp:
            root = Path(tmp)
            bundle_root = root / "bundles"
            bundle_root.mkdir()
            outside = root / "victim-host-dir"
            outside.mkdir()
            symlink_bundle = bundle_root / "sbx-sym-spec"
            symlink_bundle.symlink_to(outside)
            missing_bundle = bundle_root / "sbx-missing-spec"
            file_bundle = bundle_root / "sbx-file-spec"
            file_bundle.write_text("not a dir", encoding="utf-8")
            sym_cfg_bundle = bundle_root / "sbx-sym-cfg"
            sym_cfg_bundle.mkdir()
            (sym_cfg_bundle / "config.json").symlink_to(outside / "config.json")
            valid_bundle = bundle_root / "sbx-valid-spec"
            valid_bundle.mkdir()

            fs_provider = Mock()
            fs_provider.default_dataset_name.side_effect = lambda sid: f"pool/crab/{sid}"
            runtime = RuncRuntime(
                paths=RuncRuntimePaths(
                    state_root=root / "state",
                    bundle_root=bundle_root,
                    checkpoint_root=root / "checkpoints",
                    metadata_root=root / "metadata",
                    zfs_dataset_prefix="pool/crab",
                ),
                fs_provider=fs_provider,
            )

            with patch.object(runtime, "_run_command") as mock_run:
                for bad_dir in (
                    Path("/"),
                    Path("/tmp"),
                    outside,
                    bundle_root,
                    bundle_root / ".." / "victim-host-dir",
                    symlink_bundle,
                    missing_bundle,
                    file_bundle,
                    sym_cfg_bundle,
                ):
                    with self.subTest(bad_dir=str(bad_dir)):
                        with self.assertRaises(ValueError):
                            runtime.write_bundle_spec(bad_dir)
                mock_run.assert_not_called()

                runtime.write_bundle_spec(valid_bundle)
                expected_resolved = valid_bundle.resolve()
                mock_run.assert_called_once_with(
                    [runtime._runtime_bin, "spec"],
                    operation="sandbox.bundle_spec",
                    cwd=expected_resolved,
                    metadata={"bundle_dir": str(expected_resolved)},
                )


class _FakeDaemonForSecurityTests:
    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.registered: list[SandboxId] = []
        self.unregistered: list[SandboxId] = []
        self._active: set[SandboxId] = set()

    def require_engine(self) -> Any:
        return self.engine

    def sandbox_ids(self) -> list[SandboxId]:
        return list(self.registered)

    def has_sandbox(self, sandbox_id: SandboxId) -> bool:
        return sandbox_id in self._active

    def register_sandbox(self, sandbox_id: SandboxId) -> None:
        self.registered.append(sandbox_id)
        self._active.add(sandbox_id)

    def unregister_sandbox(self, sandbox_id: SandboxId) -> None:
        self.unregistered.append(sandbox_id)
        self._active.discard(sandbox_id)


class DaemonLaunchAndIdBoundaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="crab_daemon_sec_")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.bundle_root = self.root / "bundles"
        self.bundle_root.mkdir()
        self.victim_dir = self.root / "victim-host-dir"
        self.victim_dir.mkdir()
        (self.victim_dir / "keep.txt").write_text("KEEP", encoding="utf-8")

        self.runtime = Mock()
        self.runtime.name = "runc"
        self.runtime._paths = RuncRuntimePaths(
            state_root=self.root / "state",
            bundle_root=self.bundle_root,
            checkpoint_root=self.root / "checkpoints",
            metadata_root=self.root / "metadata",
            zfs_dataset_prefix="pool/crab",
        )
        self.runtime.cleanup_failed_launch.return_value = ()

        self.engine = Mock()
        self.engine.runtime = self.runtime
        self.engine.image_cache_root = self.root / "images"
        self.engine.config = Mock(
            runtime="runc",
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
        self.engine.system = Mock(telemetry=None)

        self.daemon = _FakeDaemonForSecurityTests(self.engine)
        self.socket_path = self.root / "daemon.sock"
        self.server = serve_unix_socket(self.socket_path, _build_handler(self.daemon))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop_server)
        self.client = DaemonClient(self.socket_path)

    def _stop_server(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5.0)

    def test_rejects_traversal_sandbox_id_and_forbidden_launch_metadata_keys(self) -> None:
        self.assertGreaterEqual(
            FORBIDDEN_CLIENT_LAUNCH_METADATA_KEYS, EXPECTED_FORBIDDEN_LAUNCH_KEYS
        )
        # Malformed / traversal sandbox_id values return 400 and never invoke runtime.
        for bad_sid in ("../victim-host-dir", ".hidden", "a..b", "sbx/1", "", "a" * 129, 42):
            with self.subTest(bad_sid=bad_sid):
                with self.assertRaises(DaemonRequestError) as ctx:
                    self.client.post_json(
                        "/sandboxes",
                        {"metadata": {"sandbox_id": bad_sid, "image": "ubuntu:22.04"}},
                    )
                self.assertEqual(ctx.exception.status_code, 400)
                self.runtime.launch.assert_not_called()
                self.runtime.cleanup_failed_launch.assert_not_called()

        # Non-dict metadata returns 400.
        with self.assertRaises(DaemonRequestError) as ctx:
            self.client.post_json("/sandboxes", {"metadata": ["not", "a", "dict"]})
        self.assertEqual(ctx.exception.status_code, 400)

        # Every expected forbidden client launch metadata key returns 400 and leaves host untouched.
        for key in sorted(EXPECTED_FORBIDDEN_LAUNCH_KEYS):
            with self.subTest(forbidden_key=key):
                payload: dict[str, Any] = {
                    "metadata": {
                        "sandbox_id": "sbx-forbidden-check",
                        "image": "ubuntu:22.04",
                        key: str(self.victim_dir),
                    }
                }
                with self.assertRaises(DaemonRequestError) as ctx:
                    self.client.post_json("/sandboxes", payload)
                self.assertEqual(ctx.exception.status_code, 400)
                self.runtime.launch.assert_not_called()
                self.runtime.cleanup_failed_launch.assert_not_called()

        # Missing or empty image for runc runtime returns 400.
        for bad_image_md in ({}, {"image": ""}, {"image": "   "}, {"image": 123}):
            with self.subTest(bad_image_md=bad_image_md):
                with self.assertRaises(DaemonRequestError) as ctx:
                    self.client.post_json("/sandboxes", {"metadata": bad_image_md})
                self.assertEqual(ctx.exception.status_code, 400)
                self.runtime.launch.assert_not_called()

        self.assertTrue(self.victim_dir.is_dir())
        self.assertEqual((self.victim_dir / "keep.txt").read_text(encoding="utf-8"), "KEEP")

    def test_failed_launch_exercises_real_prepare_and_passes_server_derived_cleanup_args(
        self,
    ) -> None:
        exported = self.root / "exported-rootfs"
        exported.mkdir()
        self.runtime.write_bundle_spec.side_effect = lambda bdir: _write_minimal_bundle(bdir)

        def _fake_prepare_launch(rt_name: str, md: dict[str, Any]) -> SandboxId:
            md["zfs_dataset"] = f"pool/crab/{md['sandbox_id']}"
            return SandboxId(str(md["sandbox_id"]))

        self.runtime.prepare_launch.side_effect = _fake_prepare_launch

        resolved = Mock(
            normalized_reference="ubuntu:22.04",
            image_id="abcdef0123456789abcdef0123456789",
            digest="sha256:deadbeef",
            size_bytes=1234,
        )
        defaults = Mock(environment=("LANG=C.UTF-8",))

        # Case 1: Failure during runtime.launch after real _prepare_image_launch succeeds.
        self.runtime.launch.side_effect = RuntimeError("runc create failed")
        with (
            patch("crab.runtime.init_binary.ensure_crab_init_binary", return_value=None),
            patch("integrations.sandboxes.runtime.image.resolve_image", return_value=resolved),
            patch(
                "integrations.sandboxes.runtime.image.inspect_image_runtime_defaults",
                return_value=defaults,
            ),
            patch(
                "integrations.sandboxes.runtime.image.export_image_rootfs",
                return_value=exported,
            ),
            patch("integrations.sandboxes.runtime.bundle.write_bundle_config"),
        ):
            with self.assertRaises(DaemonRequestError) as ctx:
                self.client.post_json(
                    "/sandboxes",
                    {
                        "metadata": {
                            "sandbox_id": "sbx-fail-launch",
                            "image": "ubuntu:22.04",
                            "network": False,
                        }
                    },
                )
        self.assertEqual(ctx.exception.status_code, 500)
        self.runtime.cleanup_failed_launch.assert_called_once_with(
            SandboxId("sbx-fail-launch"),
            bundle_path=self.bundle_root.resolve() / "sbx-fail-launch",
            dataset="pool/crab/sbx-fail-launch",
        )

        # Case 2: Failure during prepare_launch due to invalid image layout (ValueError)
        # surfaces as HTTP 422 ImageCompatibilityError and still cleans up server-derived bundle.
        self.runtime.cleanup_failed_launch.reset_mock()
        self.runtime.prepare_launch.side_effect = ValueError(
            "postfix permission repair path escapes rootfs"
        )
        with (
            patch("crab.runtime.init_binary.ensure_crab_init_binary", return_value=None),
            patch("integrations.sandboxes.runtime.image.resolve_image", return_value=resolved),
            patch(
                "integrations.sandboxes.runtime.image.inspect_image_runtime_defaults",
                return_value=defaults,
            ),
            patch(
                "integrations.sandboxes.runtime.image.export_image_rootfs",
                return_value=exported,
            ),
        ):
            with self.assertRaises(DaemonRequestError) as ctx:
                self.client.post_json(
                    "/sandboxes",
                    {
                        "metadata": {
                            "sandbox_id": "sbx-fail-prep",
                            "image": "ubuntu:22.04",
                            "network": False,
                        }
                    },
                )
        self.assertEqual(ctx.exception.status_code, 422)
        self.runtime.cleanup_failed_launch.assert_called_once_with(
            SandboxId("sbx-fail-prep"),
            bundle_path=self.bundle_root.resolve() / "sbx-fail-prep",
            dataset=None,
        )

    def test_prepare_image_launch_unlinks_symlink_bundle_dir_without_touching_target(
        self,
    ) -> None:
        exported = self.root / "exported-rootfs"
        exported.mkdir()
        self.runtime.write_bundle_spec.side_effect = lambda bdir: _write_minimal_bundle(bdir)

        symlink_bundle = self.bundle_root / "sbx-sym-1"
        symlink_bundle.symlink_to(self.victim_dir)

        resolved = Mock(
            normalized_reference="ubuntu:22.04",
            image_id="abcdef0123456789abcdef0123456789",
            digest="sha256:deadbeef",
            size_bytes=1234,
        )
        defaults = Mock(environment=("LANG=C.UTF-8",))

        routes = _Routes(self.daemon)
        with (
            patch("crab.runtime.init_binary.ensure_crab_init_binary", return_value=None),
            patch("integrations.sandboxes.runtime.image.resolve_image", return_value=resolved),
            patch(
                "integrations.sandboxes.runtime.image.inspect_image_runtime_defaults",
                return_value=defaults,
            ),
            patch(
                "integrations.sandboxes.runtime.image.export_image_rootfs",
                return_value=exported,
            ),
            patch("integrations.sandboxes.runtime.bundle.write_bundle_config"),
        ):
            md = routes._prepare_image_launch(
                self.engine,
                {"sandbox_id": "sbx-sym-1", "image": "ubuntu:22.04", "network": False},
            )

        self.assertFalse(symlink_bundle.is_symlink())
        self.assertTrue(symlink_bundle.is_dir())
        self.assertEqual(md["bundle_path"], str(self.bundle_root.resolve() / "sbx-sym-1"))
        self.assertTrue(self.victim_dir.is_dir())
        self.assertEqual((self.victim_dir / "keep.txt").read_text(encoding="utf-8"), "KEEP")

    def test_checkpoint_and_fork_validate_body_ids_before_acquiring_lifecycle_gate(
        self,
    ) -> None:
        routes = _Routes(self.daemon)
        with patch.object(routes, "_begin_lifecycle") as mock_begin:
            with self.assertRaises(_BadRequest):
                routes.create_checkpoint(
                    {"checkpoint_id": "../bad"}, sandbox_id="sbx-1"
                )
            with self.assertRaises(_BadRequest):
                routes.fork_sandbox({"checkpoint_id": "a..b"}, sandbox_id="sbx-1")
            mock_begin.assert_not_called()

    def test_daemon_routes_translate_invalid_path_and_body_ids_to_400(self) -> None:
        path_cases = (
            ("GET", "/sandboxes/.."),
            ("GET", "/sandboxes/.hidden"),
            ("DELETE", "/sandboxes/a..b"),
            ("POST", "/sandboxes/..%2Fescape/exec"),
            ("POST", "/sandboxes/..%2Fescape/exec?stream=1"),
            ("DELETE", "/sandboxes/sbx-1/checkpoints/.."),
            ("POST", "/sandboxes/sbx-1/checkpoints/..%2Fckpt/restore"),
            ("GET", "/sandboxes/sbx-1/jobs/.."),
        )
        for method, path in path_cases:
            with self.subTest(method=method, path=path):
                with self.assertRaises(DaemonRequestError) as ctx:
                    self.client._request_json(method, path, body=None)
                self.assertEqual(ctx.exception.status_code, 400)

        body_cases = (
            ("/sandboxes/sbx-1/checkpoints", {"checkpoint_id": "../bad"}),
            ("/sandboxes/sbx-1/checkpoint-stop", {"checkpoint_id": "../bad"}),
            ("/sandboxes/sbx-1/fork", {"checkpoint_id": "a..b"}),
            ("/sandboxes/sbx-1/merge", {"fork_sandbox_id": "../bad"}),
            ("/sandboxes/sbx-1/changeset", {"since": "../bad"}),
            ("/sandboxes/sbx-1/changeset", {"since": ""}),
            ("/sandboxes/sbx-1/observations/consolidate", {"fork_sandbox_id": ".hidden"}),
            ("/sandboxes/sbx-1/processes/merge", {"fork_sandbox_id": "sbx/1"}),
            (
                "/sandboxes/sbx-1/action",
                {"exec": {"argv": ["true"]}, "checkpoint": True, "checkpoint_id": "../bad"},
            ),
            (
                "/sandboxes/sbx-1/action",
                {"exec": {"argv": ["true"]}, "changeset": True, "changeset_since": "../bad"},
            ),
            (
                "/sandboxes/sbx-1/action",
                {"exec": {"argv": ["true"]}, "changeset": True, "changeset_since": ""},
            ),
        )
        for path, payload in body_cases:
            with self.subTest(path=path, payload=payload):
                with self.assertRaises(DaemonRequestError) as ctx:
                    self.client.post_json(path, payload)
                self.assertEqual(ctx.exception.status_code, 400)

    def test_write_bundle_spec_enforces_bundle_root_confinement_and_freshness(
        self,
    ) -> None:
        nested_dir = self.bundle_root / "sbx-nested-1" / "sub"
        nested_dir.mkdir(parents=True)
        hidden_dir = self.bundle_root / ".hidden"
        hidden_dir.mkdir()
        symlink_bundle = self.bundle_root / "sbx-sym"
        symlink_bundle.symlink_to(self.victim_dir)
        file_bundle = self.bundle_root / "sbx-not-a-dir"
        file_bundle.write_text("file", encoding="utf-8")

        active_bundle = self.bundle_root / "sbx-active-1"
        active_bundle.mkdir()
        self.daemon.register_sandbox(SandboxId("sbx-active-1"))

        existing_cfg_bundle = self.bundle_root / "sbx-existing-cfg"
        existing_cfg_bundle.mkdir()
        (existing_cfg_bundle / "config.json").write_text("{}", encoding="utf-8")

        symlink_cfg_bundle = self.bundle_root / "sbx-sym-cfg"
        symlink_cfg_bundle.mkdir()
        (symlink_cfg_bundle / "config.json").symlink_to(self.victim_dir / "missing.json")

        bad_payloads: list[dict[str, Any]] = [
            {},
            {"bundle_dir": ""},
            {"bundle_dir": "   "},
            {"bundle_dir": None},
            {"bundle_dir": 123},
            {"bundle_dir": f"{self.bundle_root}/sbx-nul\x00"},
            {"bundle_dir": "sbx-relative"},
            {"bundle_dir": "./sbx-relative"},
            {"bundle_dir": str(self.victim_dir)},
            {"bundle_dir": "/tmp"},
            {"bundle_dir": "/"},
            {"bundle_dir": str(self.bundle_root)},
            {"bundle_dir": f"{self.bundle_root}/../victim-host-dir"},
            {"bundle_dir": str(nested_dir)},
            {"bundle_dir": str(hidden_dir)},
            {"bundle_dir": str(symlink_bundle)},
            {"bundle_dir": str(file_bundle)},
            {"bundle_dir": str(self.bundle_root / "sbx-missing")},
            {"bundle_dir": str(active_bundle)},
            {"bundle_dir": str(existing_cfg_bundle)},
            {"bundle_dir": str(symlink_cfg_bundle)},
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(DaemonRequestError) as ctx:
                    self.client.post_json("/runtime/write_bundle_spec", payload)
                self.assertEqual(ctx.exception.status_code, 400)
                self.runtime.write_bundle_spec.assert_not_called()

        # Runtime errors (ValueError / NotImplementedError) translate to HTTP 400.
        fresh_bundle = self.bundle_root / "sbx-fresh-1"
        fresh_bundle.mkdir()
        expected_fresh = self.bundle_root.resolve() / "sbx-fresh-1"
        for exc_cls in (ValueError, NotImplementedError):
            self.runtime.write_bundle_spec.reset_mock()
            self.runtime.write_bundle_spec.side_effect = exc_cls("unsupported")
            with self.assertRaises(DaemonRequestError) as ctx:
                self.client.post_json(
                    "/runtime/write_bundle_spec",
                    {"bundle_dir": str(fresh_bundle)},
                )
            self.assertEqual(ctx.exception.status_code, 400)
            self.runtime.write_bundle_spec.assert_called_once_with(expected_fresh)

        # Fresh empty directory directly under bundle_root succeeds with canonical path.
        self.runtime.write_bundle_spec.reset_mock()
        self.runtime.write_bundle_spec.side_effect = None
        resp = self.client.post_json(
            "/runtime/write_bundle_spec",
            {"bundle_dir": str(fresh_bundle)},
        )
        self.assertEqual(resp, {"ok": True})
        self.runtime.write_bundle_spec.assert_called_once_with(
            self.bundle_root.resolve() / "sbx-fresh-1"
        )

        # DaemonServer.has_sandbox reflects register/unregister state thread-safely.
        real_daemon = DaemonServer(socket_path=self.root / "real-daemon.sock")
        sid = SandboxId("sbx-has-check")
        self.assertFalse(real_daemon.has_sandbox(sid))
        real_daemon.register_sandbox(sid)
        self.assertTrue(real_daemon.has_sandbox(sid))
        real_daemon.unregister_sandbox(sid)
        self.assertFalse(real_daemon.has_sandbox(sid))

        # Runtime without bundle_root returns HTTP 400.
        self.runtime.write_bundle_spec.reset_mock()
        self.runtime._paths = None
        self.runtime.paths = None
        with self.assertRaises(DaemonRequestError) as ctx:
            self.client.post_json(
                "/runtime/write_bundle_spec",
                {"bundle_dir": str(fresh_bundle)},
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.runtime.write_bundle_spec.assert_not_called()


class _RecordingDaemonClient:
    def __init__(self) -> None:
        self.socket_path = Path("/fake/daemon.sock")
        self.calls: list[tuple[str, str, Any]] = []

    def get_json(self, path: str, *, timeout_seconds: float | None = None) -> dict[str, Any]:
        self.calls.append(("GET", path, None))
        if path == "/info":
            return {"ok": True, "pid": 4242, "runtime": "runc", "default_image": "ubuntu:22.04"}
        if path == "/sandboxes":
            return {"ok": True, "sandboxes": []}
        return {"ok": True}

    def post_json(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        self.calls.append(("POST", path, payload))
        return {"ok": True, "sandbox_id": "sbx-created-1"}

    def delete(self, path: str, *, timeout_seconds: float | None = None) -> dict[str, Any]:
        self.calls.append(("DELETE", path, None))
        return {"ok": True}


class GatewayLaunchAndIdBoundaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="crab_gw_sec_")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.daemon_client = _RecordingDaemonClient()
        self.gw = GatewayServer(
            data_dir=self.root / "data",
            daemon_client=self.daemon_client,  # type: ignore[arg-type]
            host="127.0.0.1",
            port=0,
            admin_socket_path=self.root / "admin.sock",
        )
        self.gw.start()
        self.addCleanup(self.gw.stop)
        tenant = self.gw.registry.create_tenant("tenant-sec")
        self.tenant_id = tenant["id"]
        self.api_key = self.gw.registry.create_api_key(self.tenant_id)["api_key"]
        self.daemon_client.calls.clear()

    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        auth: bool = True,
    ) -> tuple[int, dict[str, Any]]:
        conn = http.client.HTTPConnection("127.0.0.1", self.gw.port, timeout=5.0)
        headers: dict[str, str] = {}
        if auth:
            headers["Authorization"] = f"Bearer {self.api_key}"
        raw = None
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(raw))
        try:
            conn.request(method, path, body=raw, headers=headers)
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, json.loads(data.decode("utf-8"))
        finally:
            conn.close()

    def test_gateway_rejects_traversal_sandbox_id_and_forbidden_keys_before_begin_create(
        self,
    ) -> None:
        self.assertGreaterEqual(
            FORBIDDEN_CLIENT_LAUNCH_METADATA_KEYS, EXPECTED_FORBIDDEN_LAUNCH_KEYS
        )
        for bad_sid in ("../victim", ".hidden", "a..b", "sbx/1", "", "x" * 129, 123):
            with self.subTest(bad_sid=bad_sid):
                status, payload = self._request(
                    "POST",
                    "/v1/sandboxes",
                    {"metadata": {"sandbox_id": bad_sid, "image": "ubuntu:22.04"}},
                )
                self.assertEqual(status, 400, payload)
                self.assertEqual(self.gw.registry.pending_rows(), [])
                self.assertEqual(self.daemon_client.calls, [])

        # Non-dict metadata returns 400 before begin_create.
        status, payload = self._request("POST", "/v1/sandboxes", {"metadata": "bad"})
        self.assertEqual(status, 400, payload)
        self.assertEqual(self.gw.registry.pending_rows(), [])
        self.assertEqual(self.daemon_client.calls, [])

        # Every expected forbidden launch metadata key returns 400 before begin_create / daemon proxy.
        for key in sorted(EXPECTED_FORBIDDEN_LAUNCH_KEYS):
            with self.subTest(forbidden_key=key):
                status, payload = self._request(
                    "POST",
                    "/v1/sandboxes",
                    {
                        "metadata": {
                            "sandbox_id": "sbx-gw-ok",
                            "image": "ubuntu:22.04",
                            key: "/etc/passwd",
                        }
                    },
                )
                self.assertEqual(status, 400, payload)
                self.assertEqual(self.gw.registry.pending_rows(), [])
                self.assertEqual(self.daemon_client.calls, [])

    def test_gateway_translates_invalid_path_and_body_ids_to_400(self) -> None:
        # Unauthenticated request still gets 401 (auth precedes ID validation).
        status, _ = self._request("GET", "/v1/sandboxes/..", auth=False)
        self.assertEqual(status, 401)

        for method, path in (
            ("GET", "/v1/sandboxes/.."),
            ("DELETE", "/v1/sandboxes/.bad"),
            ("POST", "/v1/sandboxes/..%2Fescape/exec?stream=1"),
            ("DELETE", "/v1/sandboxes/sbx-1/checkpoints/a..b"),
            ("POST", "/v1/sandboxes/sbx-1/checkpoints/..%2Fbad/restore"),
            ("GET", "/v1/sandboxes/sbx-1/jobs/.."),
        ):
            with self.subTest(method=method, path=path):
                status, payload = self._request(method, path)
                self.assertEqual(status, 400, payload)
                self.assertEqual(self.daemon_client.calls, [])

        # Body ID validation on fork & passthrough routes returns 400 before daemon proxy.
        self.gw.registry.register_sandbox(self.tenant_id, "sbx-owned-1")
        for path, body in (
            ("/v1/sandboxes/sbx-owned-1/fork", {"checkpoint_id": "../bad"}),
            ("/v1/sandboxes/sbx-owned-1/checkpoints", {"checkpoint_id": "a..b"}),
            ("/v1/sandboxes/sbx-owned-1/merge", {"fork_sandbox_id": "../bad"}),
            ("/v1/sandboxes/sbx-owned-1/changeset", {"since": ".hidden"}),
            ("/v1/sandboxes/sbx-owned-1/changeset", {"since": ""}),
            (
                "/v1/sandboxes/sbx-owned-1/action",
                {"exec": {"argv": ["true"]}, "checkpoint": True, "checkpoint_id": "../bad"},
            ),
            (
                "/v1/sandboxes/sbx-owned-1/action",
                {"exec": {"argv": ["true"]}, "changeset": True, "changeset_since": ""},
            ),
        ):
            with self.subTest(path=path, body=body):
                status, payload = self._request("POST", path, body)
                self.assertEqual(status, 400, payload)
                self.assertEqual(self.daemon_client.calls, [])

    def test_gateway_does_not_expose_write_bundle_spec(self) -> None:
        status, _ = self._request(
            "POST",
            "/v1/runtime/write_bundle_spec",
            {"bundle_dir": "/tmp/arbitrary-host-dir"},
        )
        self.assertEqual(status, 404)
        self.assertEqual(self.daemon_client.calls, [])

    def test_gateway_admin_adopt_rejects_malformed_batch_atomically(self) -> None:
        admin = DaemonClient(self.gw.admin_socket_path)
        with self.assertRaises(DaemonRequestError) as ctx:
            admin.post_json(
                "/admin/sandboxes/adopt",
                {
                    "tenant": self.tenant_id,
                    "sandbox_ids": ["sbx-valid-batch-1", "../bad-adopt"],
                },
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIsNone(self.gw.registry.get_sandbox("sbx-valid-batch-1"))
        self.assertIsNone(self.gw.registry.get_sandbox("../bad-adopt"))


if __name__ == "__main__":
    unittest.main()
