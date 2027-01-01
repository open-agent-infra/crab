from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from crab import RuncRuntime, RuncRuntimePaths
from crab.daemon.server import _Routes
from crab.runtime.runc import _resolve_confined_rootfs_path
from integrations.sandboxes.runtime.baseline import (
    SANDBOX_ROOTFS_PREPARATION_SCHEMA,
    version_shared_rootfs_key,
)


def _make_runtime(root: Path) -> RuncRuntime:
    return RuncRuntime(
        paths=RuncRuntimePaths(
            state_root=root / "state",
            bundle_root=root / "bundles",
            checkpoint_root=root / "checkpoints",
            metadata_root=root / "metadata",
            zfs_dataset_prefix="pool/crab",
        )
    )


def _write_minimal_bundle(bundle_dir: Path) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "config.json").write_text(
        json.dumps({"ociVersion": "1.0.2", "process": {"args": ["sh"]}}),
        encoding="utf-8",
    )


class ResolveConfinedRootfsPathTests(unittest.TestCase):
    def test_accepts_relative_and_legacy_leading_slash_paths(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_confine_") as tmp:
            rootfs = Path(tmp) / "rootfs"
            rootfs.mkdir()
            expected_root = rootfs.resolve()

            self.assertEqual(
                _resolve_confined_rootfs_path(rootfs, "work", directive="rootfs_init_dirs"),
                expected_root / "work",
            )
            self.assertEqual(
                _resolve_confined_rootfs_path(rootfs, "/work", directive="rootfs_init_dirs"),
                expected_root / "work",
            )
            self.assertEqual(
                _resolve_confined_rootfs_path(rootfs, "///tmp/nested/", directive="rootfs_init_dirs"),
                expected_root / "tmp" / "nested",
            )
            self.assertEqual(
                _resolve_confined_rootfs_path(
                    rootfs, "/", directive="rootfs_copy_paths destination", allow_root=True
                ),
                expected_root,
            )

    def test_rejects_empty_root_nul_parent_traversal_and_symlinked_rootfs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_confine_") as tmp:
            root = Path(tmp)
            rootfs = root / "rootfs"
            rootfs.mkdir()

            for bad in (
                None,
                "",
                "/",
                "///",
                ".",
                "./",
                "../escape",
                "/../escape",
                "work/../../escape",
                "work/..",
                "work\x00tmp",
            ):
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        _resolve_confined_rootfs_path(
                            rootfs, bad, directive="rootfs_init_dirs"
                        )

            # Even with allow_root=True, empty string, ".", and replace_leaf=True on "/" are rejected.
            with self.assertRaises(ValueError):
                _resolve_confined_rootfs_path(
                    rootfs, "", directive="rootfs_copy_paths destination", allow_root=True
                )
            with self.assertRaises(ValueError):
                _resolve_confined_rootfs_path(
                    rootfs, ".", directive="rootfs_copy_paths destination", allow_root=True
                )
            with self.assertRaises(ValueError):
                _resolve_confined_rootfs_path(
                    rootfs,
                    "/",
                    directive="rootfs_copy_paths destination",
                    allow_root=True,
                    replace_leaf=True,
                )

            # Symlinked rootfs anchor itself must be rejected.
            symlink_rootfs = root / "rootfs-link"
            symlink_rootfs.symlink_to(rootfs)
            with self.assertRaises(ValueError):
                _resolve_confined_rootfs_path(
                    symlink_rootfs, "work", directive="rootfs_init_dirs"
                )

    def test_rejects_escaping_dangling_cyclic_hop_out_and_invalid_intermediate_symlinks(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_confine_") as tmp:
            root = Path(tmp)
            outside = root / "outside"
            outside.mkdir()
            rootfs = root / "rootfs"
            rootfs.mkdir()
            (rootfs / "safe").mkdir()

            # Direct relative escape
            (rootfs / "rel_escape").symlink_to("../outside")
            with self.assertRaises(ValueError):
                _resolve_confined_rootfs_path(rootfs, "rel_escape", directive="rootfs_init_dirs")
            with self.assertRaises(ValueError):
                _resolve_confined_rootfs_path(rootfs, "rel_escape/sub", directive="rootfs_init_dirs")

            # Absolute escape
            (rootfs / "abs_escape").symlink_to("/tmp")
            with self.assertRaises(ValueError):
                _resolve_confined_rootfs_path(rootfs, "abs_escape", directive="rootfs_init_dirs")

            # Dangling escape
            (rootfs / "dangling_escape").symlink_to("../does-not-exist")
            with self.assertRaises(ValueError):
                _resolve_confined_rootfs_path(rootfs, "dangling_escape", directive="rootfs_init_dirs")

            # Multi-hop escape
            (rootfs / "hop").symlink_to("rel_escape")
            with self.assertRaises(ValueError):
                _resolve_confined_rootfs_path(rootfs, "hop/sub", directive="rootfs_init_dirs")

            # Hop-out-and-return attack
            (outside / "back").symlink_to(rootfs / "safe")
            with self.assertRaises(ValueError):
                _resolve_confined_rootfs_path(rootfs, "rel_escape/back", directive="rootfs_init_dirs")

            # Symlink loop
            (rootfs / "loop_a").symlink_to("loop_b")
            (rootfs / "loop_b").symlink_to("loop_a")
            with self.assertRaises(ValueError):
                _resolve_confined_rootfs_path(rootfs, "loop_a", directive="rootfs_init_dirs")

            # Invalid intermediate traversal through a regular file or nonexistent dir
            (rootfs / "regular").write_text("not-a-dir", encoding="utf-8")
            (rootfs / "bad_file_dotdot").symlink_to("regular/../safe")
            with self.assertRaises(ValueError):
                _resolve_confined_rootfs_path(
                    rootfs, "bad_file_dotdot", directive="rootfs_init_dirs"
                )
            with self.assertRaises(ValueError):
                _resolve_confined_rootfs_path(
                    rootfs, "regular/child", directive="rootfs_copy_paths destination", replace_leaf=True
                )
            (rootfs / "bad_missing_dotdot").symlink_to("nonexistent/../safe")
            with self.assertRaises(ValueError):
                _resolve_confined_rootfs_path(
                    rootfs, "bad_missing_dotdot", directive="rootfs_init_dirs"
                )

            # Trailing '/' or '/.' directory requirement on a regular file must fail
            (rootfs / "file_trailing_slash").symlink_to("regular/")
            with self.assertRaises(ValueError):
                _resolve_confined_rootfs_path(
                    rootfs, "file_trailing_slash", directive="rootfs_copy_paths destination"
                )
            (rootfs / "file_trailing_dot").symlink_to("regular/.")
            with self.assertRaises(ValueError):
                _resolve_confined_rootfs_path(
                    rootfs, "file_trailing_dot", directive="rootfs_copy_paths destination"
                )
            with self.assertRaises(ValueError):
                _resolve_confined_rootfs_path(
                    rootfs, "regular/", directive="rootfs_copy_paths destination"
                )

            # Safe in-rootfs relative symlink stays confined
            (rootfs / "var").mkdir()
            (rootfs / "run").mkdir()
            (rootfs / "var" / "run").symlink_to("../run")
            self.assertEqual(
                _resolve_confined_rootfs_path(rootfs, "var/run/app", directive="rootfs_init_dirs"),
                rootfs.resolve() / "run" / "app",
            )

            # replace_leaf=True allows unlinking an escaping leaf symlink,
            # while still rejecting escaping parent symlinks.
            self.assertEqual(
                _resolve_confined_rootfs_path(
                    rootfs,
                    "/rel_escape",
                    directive="rootfs_copy_paths destination",
                    replace_leaf=True,
                ),
                rootfs.resolve() / "rel_escape",
            )
            with self.assertRaises(ValueError):
                _resolve_confined_rootfs_path(
                    rootfs,
                    "/rel_escape/leaf",
                    directive="rootfs_copy_paths destination",
                    replace_leaf=True,
                )


class RootfsMaterializationConfinementTests(unittest.TestCase):
    def test_materialize_rootfs_confines_relative_and_legacy_absolute_init_dirs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_mat_") as tmp:
            root = Path(tmp)
            runtime = _make_runtime(root)

            # Relative init dirs
            rootfs_rel = root / "rootfs-rel"
            runtime._materialize_rootfs(
                rootfs_rel,
                {"rootfs_init_dirs": ["work", "tmp"], "rootfs_copy_paths": []},
            )
            self.assertTrue((rootfs_rel / "work").is_dir())
            self.assertTrue((rootfs_rel / "tmp").is_dir())

            # Legacy leading-slash init dirs must materialize inside rootfs_path,
            # never attempting to mkdir on the host filesystem root.
            rootfs_abs = root / "rootfs-abs"
            expected_root = rootfs_abs.resolve()
            created_paths: list[Path] = []
            real_mkdir = Path.mkdir

            def _guarded_mkdir(self_path: Path, *args, **kwargs):
                resolved = self_path.resolve()
                if not resolved.is_relative_to(expected_root):
                    raise AssertionError(
                        f"mkdir escaped rootfs_path: {resolved} not inside {expected_root}"
                    )
                created_paths.append(resolved)
                return real_mkdir(self_path, *args, **kwargs)

            with patch.object(Path, "mkdir", autospec=True, side_effect=_guarded_mkdir):
                runtime._materialize_rootfs(
                    rootfs_abs,
                    {"rootfs_init_dirs": ["/work", "/tmp"], "rootfs_copy_paths": []},
                )

            self.assertTrue((rootfs_abs / "work").is_dir())
            self.assertTrue((rootfs_abs / "tmp").is_dir())
            self.assertGreaterEqual(len(created_paths), 3)

    def test_materialize_rootfs_preserves_safe_image_work_symlink(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_mat_sym_") as tmp:
            root = Path(tmp)
            runtime = _make_runtime(root)
            exported = root / "exported"
            (exported / "opt" / "work").mkdir(parents=True)
            (exported / "opt" / "work" / "marker.txt").write_text("ok", encoding="utf-8")
            (exported / "work").symlink_to("opt/work")

            rootfs = root / "rootfs"
            runtime._materialize_rootfs(
                rootfs,
                {
                    "rootfs_init_dirs": ["work", "tmp"],
                    "rootfs_copy_paths": [{"source": str(exported), "destination": "/"}],
                },
            )

            self.assertTrue((rootfs / "work").is_symlink())
            self.assertEqual(os.readlink(rootfs / "work"), "opt/work")
            self.assertEqual(
                (rootfs / "work" / "marker.txt").read_text(encoding="utf-8"), "ok"
            )
            self.assertTrue((rootfs / "tmp").is_dir())

    def test_materialize_rootfs_creates_init_dirs_before_subpath_file_copies(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_mat_order_") as tmp:
            root = Path(tmp)
            runtime = _make_runtime(root)
            exported = root / "exported"
            exported.mkdir()
            (exported / "etc").mkdir()
            seed_file = root / "seed.txt"
            seed_file.write_text("seeded", encoding="utf-8")

            rootfs = root / "rootfs"
            runtime._materialize_rootfs(
                rootfs,
                {
                    "rootfs_init_dirs": ["work", "tmp"],
                    "rootfs_copy_paths": [
                        {"source": str(exported), "destination": "/"},
                        {"source": str(seed_file), "destination": "/work"},
                    ],
                },
            )

            self.assertTrue((rootfs / "work").is_dir())
            self.assertEqual(
                (rootfs / "work" / "seed.txt").read_text(encoding="utf-8"), "seeded"
            )
            self.assertTrue((rootfs / "tmp").is_dir())

    def test_materialize_rootfs_rejects_traversal_and_symlink_escapes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_mat_esc_") as tmp:
            root = Path(tmp)
            runtime = _make_runtime(root)
            rootfs = root / "rootfs"
            rootfs.mkdir()
            outside = root / "outside"
            outside.mkdir()

            with self.assertRaises(ValueError):
                runtime._materialize_rootfs(
                    rootfs,
                    {"rootfs_init_dirs": ["../escape"], "rootfs_copy_paths": []},
                )
            self.assertFalse((root / "escape").exists())

            with self.assertRaises(ValueError):
                runtime._materialize_rootfs(
                    rootfs,
                    {"rootfs_init_dirs": "work", "rootfs_copy_paths": []},
                )

            (rootfs / "work").symlink_to("../outside")
            with self.assertRaises(ValueError):
                runtime._materialize_rootfs(
                    rootfs,
                    {"rootfs_init_dirs": ["/work/sub"], "rootfs_copy_paths": []},
                )
            self.assertFalse((outside / "sub").exists())

    def test_copy_rootfs_paths_confines_destinations_and_handles_replace(self) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_copy_esc_") as tmp:
            root = Path(tmp)
            rootfs = root / "rootfs"
            rootfs.mkdir()
            outside_dir = root / "outside-dir"
            outside_dir.mkdir()
            outside_file = root / "outside.txt"
            outside_file.write_text("KEEP", encoding="utf-8")

            src_dir = root / "exported"
            src_dir.mkdir()
            (src_dir / "hello.txt").write_text("from-image", encoding="utf-8")
            src_file = root / "payload.txt"
            src_file.write_text("NEW", encoding="utf-8")

            # Copying exported rootfs into "/" succeeds.
            RuncRuntime._copy_rootfs_paths(
                rootfs,
                [{"source": str(src_dir), "destination": "/"}],
            )
            self.assertEqual((rootfs / "hello.txt").read_text(encoding="utf-8"), "from-image")

            # Both relative and leading-slash destinations stay inside rootfs.
            RuncRuntime._copy_rootfs_paths(
                rootfs,
                [
                    {"source": str(src_file), "destination": "work/a.txt"},
                    {"source": str(src_file), "destination": "/work/b.txt"},
                ],
            )
            self.assertEqual((rootfs / "work" / "a.txt").read_text(encoding="utf-8"), "NEW")
            self.assertEqual((rootfs / "work" / "b.txt").read_text(encoding="utf-8"), "NEW")

            # Parent traversal is rejected.
            with self.assertRaises(ValueError):
                RuncRuntime._copy_rootfs_paths(
                    rootfs,
                    [{"source": str(src_file), "destination": "../escape.txt"}],
                )
            self.assertFalse((root / "escape.txt").exists())

            # replace=True on "/" is rejected and never deletes rootfs.
            with self.assertRaises(ValueError):
                RuncRuntime._copy_rootfs_paths(
                    rootfs,
                    [{"source": str(src_dir), "destination": "/", "replace": True}],
                )
            self.assertTrue((rootfs / "hello.txt").is_file())

            # Escaping leaf symlink is rejected when replace=False.
            (rootfs / "leaf_link").symlink_to("../outside.txt")
            with self.assertRaises(ValueError):
                RuncRuntime._copy_rootfs_paths(
                    rootfs,
                    [{"source": str(src_file), "destination": "/leaf_link"}],
                )
            self.assertEqual(outside_file.read_text(encoding="utf-8"), "KEEP")

            # Escaping leaf symlink is safely unlinked & replaced when replace=True.
            RuncRuntime._copy_rootfs_paths(
                rootfs,
                [{"source": str(src_file), "destination": "/leaf_link", "replace": True}],
            )
            self.assertEqual(outside_file.read_text(encoding="utf-8"), "KEEP")
            self.assertFalse((rootfs / "leaf_link").is_symlink())
            self.assertEqual((rootfs / "leaf_link").read_text(encoding="utf-8"), "NEW")

            # Dangling leaf symlink, symlink-to-directory, and nonempty directory
            # are all safely replaced when replace=True.
            (rootfs / "dangling").symlink_to("../does-not-exist")
            RuncRuntime._copy_rootfs_paths(
                rootfs,
                [{"source": str(src_file), "destination": "/dangling", "replace": True}],
            )
            self.assertFalse((root / "does-not-exist").exists())
            self.assertEqual((rootfs / "dangling").read_text(encoding="utf-8"), "NEW")

            (rootfs / "dir_link").symlink_to("../outside-dir")
            RuncRuntime._copy_rootfs_paths(
                rootfs,
                [{"source": str(src_file), "destination": "/dir_link", "replace": True}],
            )
            self.assertTrue(outside_dir.is_dir())
            self.assertEqual((rootfs / "dir_link").read_text(encoding="utf-8"), "NEW")

            nonempty_dir = rootfs / "nonempty"
            nonempty_dir.mkdir()
            (nonempty_dir / "old.txt").write_text("old", encoding="utf-8")
            RuncRuntime._copy_rootfs_paths(
                rootfs,
                [{"source": str(src_file), "destination": "/nonempty", "replace": True}],
            )
            self.assertTrue(nonempty_dir.is_file())
            self.assertEqual(nonempty_dir.read_text(encoding="utf-8"), "NEW")

            # Real post-clone /etc/resolv.conf & /etc/hosts symlink replacement.
            (rootfs / "etc").mkdir(exist_ok=True)
            (rootfs / "etc" / "resolv.conf").symlink_to("/run/systemd/resolve/stub-resolv.conf")
            (rootfs / "etc" / "hosts").symlink_to("../outside.txt")
            RuncRuntime._copy_rootfs_paths(
                rootfs,
                [
                    {"source": str(src_file), "destination": "/etc/resolv.conf", "replace": True},
                    {"source": str(src_file), "destination": "/etc/hosts", "replace": True},
                ],
            )
            self.assertFalse((rootfs / "etc" / "resolv.conf").is_symlink())
            self.assertFalse((rootfs / "etc" / "hosts").is_symlink())
            self.assertEqual(outside_file.read_text(encoding="utf-8"), "KEEP")

            # Escaping parent symlink is rejected even when replace=True.
            (rootfs / "etc_link").symlink_to("../outside-dir")
            with self.assertRaises(ValueError):
                RuncRuntime._copy_rootfs_paths(
                    rootfs,
                    [
                        {
                            "source": str(src_file),
                            "destination": "/etc_link/resolv.conf",
                            "replace": True,
                        }
                    ],
                )
            self.assertFalse((outside_dir / "resolv.conf").exists())

    def test_copy_rootfs_paths_blocks_recursive_and_implicit_basename_symlink_escapes(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="crab_copy_rec_") as tmp:
            root = Path(tmp)
            rootfs = root / "rootfs"
            rootfs.mkdir()
            outside_dir = root / "outside-dir"
            outside_dir.mkdir(mode=0o700)
            outside_mode_before = outside_dir.stat().st_mode & 0o777
            outside_file = root / "outside-secret.txt"
            outside_file.write_text("DO NOT TOUCH", encoding="utf-8")

            # Case 1: Recursive merge into a destination directory containing a
            # nested escaping directory symlink must not write or copystat outside.
            (rootfs / "tests").mkdir()
            (rootfs / "tests" / "sub").symlink_to("../../outside-dir")
            src_tree = root / "src-tests"
            (src_tree / "sub").mkdir(parents=True)
            (src_tree / "sub" / "pwn.txt").write_text("BAD", encoding="utf-8")
            with self.assertRaises(ValueError):
                RuncRuntime._copy_rootfs_paths(
                    rootfs,
                    [{"source": str(src_tree), "destination": "/tests"}],
                )
            self.assertFalse((outside_dir / "pwn.txt").exists())
            self.assertEqual(outside_dir.stat().st_mode & 0o777, outside_mode_before)

            # Case 2: Recursive merge hitting a nested escaping file symlink.
            (rootfs / "tests" / "sub").unlink()
            (rootfs / "tests" / "sub").mkdir()
            (rootfs / "tests" / "sub" / "pwn.txt").symlink_to("../../../outside-secret.txt")
            with self.assertRaises(ValueError):
                RuncRuntime._copy_rootfs_paths(
                    rootfs,
                    [{"source": str(src_tree), "destination": "/tests"}],
                )
            self.assertEqual(outside_file.read_text(encoding="utf-8"), "DO NOT TOUCH")

            # Case 3: Copying a file into an existing directory (or "/") where
            # `destination / source.name` is an escaping symlink must not bypass
            # validation via implicit basename append.
            ca_src = root / "crab-ca.pem"
            ca_src.write_text("CERT", encoding="utf-8")
            (rootfs / "certs").mkdir()
            (rootfs / "certs" / "crab-ca.pem").symlink_to("../../outside-secret.txt")
            with self.assertRaises(ValueError):
                RuncRuntime._copy_rootfs_paths(
                    rootfs,
                    [{"source": str(ca_src), "destination": "/certs"}],
                )
            self.assertEqual(outside_file.read_text(encoding="utf-8"), "DO NOT TOUCH")

            (rootfs / "crab-ca.pem").symlink_to("../outside-secret.txt")
            with self.assertRaises(ValueError):
                RuncRuntime._copy_rootfs_paths(
                    rootfs,
                    [{"source": str(ca_src), "destination": "/"}],
                )
            self.assertEqual(outside_file.read_text(encoding="utf-8"), "DO NOT TOUCH")

    def test_daemon_prepare_image_launch_sets_relative_rootfs_init_dirs_and_bumped_schema(
        self,
    ) -> None:
        self.assertEqual(SANDBOX_ROOTFS_PREPARATION_SCHEMA, "v3")
        self.assertTrue(version_shared_rootfs_key("abc").startswith("v3-"))

        with tempfile.TemporaryDirectory(prefix="crab_daemon_dirs_") as tmp:
            root = Path(tmp)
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
                patch("crab.runtime.init_binary.ensure_crab_init_binary", return_value=None),
                patch("integrations.sandboxes.runtime.image.resolve_image", return_value=resolved),
                patch("integrations.sandboxes.runtime.image.inspect_image_runtime_defaults", return_value=defaults),
                patch("integrations.sandboxes.runtime.image.export_image_rootfs", return_value=exported),
                patch("integrations.sandboxes.runtime.bundle.write_bundle_config"),
            ):
                md = routes._prepare_image_launch(
                    eng,
                    {
                        "sandbox_id": "sbx-dirs-1",
                        "image": "ubuntu:22.04",
                        "network": False,
                    },
                )

            self.assertEqual(md["rootfs_init_dirs"], ["work", "tmp"])
            self.assertEqual(md["rootfs_preparation_schema"], "v3")


if __name__ == "__main__":
    unittest.main()
