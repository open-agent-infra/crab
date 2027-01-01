from __future__ import annotations

import contextlib
import logging
import os
import re
import subprocess
import threading
import time
import uuid
from collections import deque
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

from ..ids import CheckpointId, SandboxId
from ..models import RuntimeOperationStatus
from .base import CommandResult
from .fs_provider import (
    CHANGE_PRECEDENCE,
    ChangesetEntry,
    DatasetResolver,
    FilesystemProvider,
    FsCommandExecutor,
    FsStatusExecutor,
    RootfsResolver,
)

logger = logging.getLogger(__name__)

_DATASET_DESTROY_BUSY_RETRIES = 10
_DATASET_DESTROY_BUSY_RETRY_DELAY_S = 0.5
_DETACH_UNMOUNT_RETRIES = 3
_DETACH_UNMOUNT_RETRY_DELAY_S = 0.025
_TRASH_DIRNAME = ".trash"
_DATASET_PROMOTE_CONFLICT_RETRIES = 8
_PROMOTE_CONFLICTING_SNAPSHOT_RE = re.compile(r"conflicting snapshot '([^']+)'")
_FS_REF_PREFIX = "zfs:"
_ZFS_DIFF_CHANGE_KINDS = {"+": "added", "M": "modified", "-": "removed", "R": "renamed"}
_ZFS_OCTAL_ESCAPE_RE = re.compile(r"\\(\d{4})")
_DEFAULT_ZFS_DIFF_CONCURRENCY_ENV = "CRAB_ZFS_DIFF_MAX_CONCURRENCY"
_DEFAULT_ZFS_DIFF_SEMAPHORE_LOCK = threading.Lock()
_DEFAULT_ZFS_DIFF_SEMAPHORE_BY_LIMIT: dict[int, threading.BoundedSemaphore] = {}


def _resolve_default_zfs_diff_limit() -> int:
    raw = os.environ.get(_DEFAULT_ZFS_DIFF_CONCURRENCY_ENV, "1").strip()
    try:
        return int(raw) if raw else 1
    except ValueError:
        return 1


def _get_process_zfs_diff_semaphore(limit: int) -> threading.BoundedSemaphore:
    with _DEFAULT_ZFS_DIFF_SEMAPHORE_LOCK:
        sem = _DEFAULT_ZFS_DIFF_SEMAPHORE_BY_LIMIT.get(limit)
        if sem is None:
            sem = threading.BoundedSemaphore(limit)
            _DEFAULT_ZFS_DIFF_SEMAPHORE_BY_LIMIT[limit] = sem
        return sem


_PROC_MOUNT_OCTAL_RE = re.compile(r"\\([0-7]{3})")


def _unescape_proc_mount_field(raw: str) -> str:
    r"""Decode Linux `/proc/mounts` 3-digit octal escapes (`mangle_path`:
    `\040`, `\011`, `\012`, `\134`), distinct from `zfs diff`'s 4-digit octal."""
    return _PROC_MOUNT_OCTAL_RE.sub(lambda match: chr(int(match.group(1), 8)), raw)


def _find_zfs_snapshot_automounts(
    dataset: str,
    *,
    rootfs_path: Path | None = None,
    mounts_text: str | None = None,
) -> list[str]:
    """Return unique `.zfs/snapshot/*` mountpoints associated with `dataset` or `rootfs_path`.

    Supports both whole-dataset names (`pool/ds`) and single-snapshot names (`pool/ds@snap`).
    """
    if mounts_text is None:
        proc_mounts = Path("/proc/mounts")
        if not proc_mounts.is_file():
            return []
        try:
            mounts_text = proc_mounts.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
    is_single_snap = "@" in dataset
    snap_name = dataset.split("@", 1)[1] if is_single_snap else ""
    ds_prefix = f"{dataset}@"
    rootfs_trimmed = (
        str(rootfs_path).rstrip("/")
        if rootfs_path is not None and str(rootfs_path).strip()
        else ""
    )
    rootfs_snap_prefix = (
        f"{rootfs_trimmed}/.zfs/snapshot/{snap_name}"
        if (rootfs_trimmed and is_single_snap)
        else (f"{rootfs_trimmed}/.zfs/snapshot/" if rootfs_trimmed else "")
    )
    found: list[str] = []
    seen: set[str] = set()
    for raw_line in mounts_text.splitlines():
        line = raw_line.strip()
        if not line or "/.zfs/snapshot/" not in line:
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        src = _unescape_proc_mount_field(parts[0])
        mp = _unescape_proc_mount_field(parts[1])
        if is_single_snap:
            matched = src == dataset or (
                bool(rootfs_snap_prefix)
                and (mp == rootfs_snap_prefix or mp.startswith(f"{rootfs_snap_prefix}/"))
            )
        else:
            matched = src.startswith(ds_prefix) or (
                bool(rootfs_snap_prefix) and mp.startswith(rootfs_snap_prefix)
            )
        if matched and mp not in seen:
            seen.add(mp)
            found.append(mp)
    return found


def _decode_zfs_diff_path(raw: str) -> str:
    r"""zfs diff escapes non-printable and non-ASCII path bytes as 4-digit octal
    (space => ``\0040``, UTF-8 byte 0xC3 => ``\0303``). Decode octal escapes at
    the byte level so valid multibyte UTF-8 round-trips cleanly and invalid raw
    bytes surface as lone surrogates via ``surrogateescape``."""
    out = bytearray()
    pos = 0
    for match in _ZFS_OCTAL_ESCAPE_RE.finditer(raw):
        if match.start() > pos:
            out.extend(raw[pos : match.start()].encode("utf-8", errors="surrogateescape"))
        val = int(match.group(1), 8)
        if 0 <= val <= 0xFF:
            out.append(val)
        else:
            out.extend(match.group(0).encode("utf-8", errors="surrogateescape"))
        pos = match.end()
    if pos < len(raw):
        out.extend(raw[pos:].encode("utf-8", errors="surrogateescape"))
    return out.decode("utf-8", errors="surrogateescape")


def _container_path(raw: str, mountpoint: str) -> str | None:
    """Strip the live mountpoint prefix, yielding a ``/``-rooted
    container path; None when the path is outside the rootfs."""
    trimmed = mountpoint.rstrip("/")
    if raw.rstrip("/") == trimmed:
        return "/"
    if raw.startswith(trimmed + "/"):
        return raw[len(trimmed):]
    return None


def parse_zfs_diff(stdout: str, *, mountpoint: str) -> list[ChangesetEntry]:
    """Parse ``zfs diff -FH`` output (tab-separated: change, type, path
    [, rename-target]). Format pinned from real VM output — rename rows
    carry old and new as the 3rd and 4th tab fields. The rootfs root's
    own mtime churn ("/") is dropped as noise."""
    entries: dict[str, ChangesetEntry] = {}
    for line in stdout.splitlines():
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) < 3:
            continue
        change = _ZFS_DIFF_CHANGE_KINDS.get(fields[0])
        if change is None:
            continue
        path = _container_path(_decode_zfs_diff_path(fields[2]), mountpoint)
        if path is None or path == "/":
            continue
        renamed_from: str | None = None
        if change == "renamed":
            if len(fields) < 4:
                continue
            target = _container_path(_decode_zfs_diff_path(fields[3]), mountpoint)
            if target is None:
                continue
            renamed_from = path
            path = target
        existing = entries.get(path)
        if existing is not None:
            kinds = {existing.change, change}
            if kinds == {"added", "removed"}:
                # A write-temp-then-rename save (sed -i, editors) or a
                # delete-then-recreate shows up as the old inode removed
                # plus a new inode added at the same path: the path
                # survived with new content. btrfs's parser already
                # folds this shape to modified; keep parity.
                entries[path] = ChangesetEntry(path=path, change="modified")
                continue
            if kinds == {"renamed", "removed"}:
                # A rename onto an existing path replaces its inode;
                # keep the rename identity (the content moved in).
                if existing.change != "renamed":
                    existing = ChangesetEntry(path=path, change="renamed", renamed_from=renamed_from)
                entries[path] = existing
                continue
        if existing is None or CHANGE_PRECEDENCE[change] >= CHANGE_PRECEDENCE[existing.change]:
            entries[path] = ChangesetEntry(path=path, change=change, renamed_from=renamed_from)
    return [entries[key] for key in sorted(entries)]


_EPHEMERAL_EXEC_ROOTS: tuple[str, ...] = (
    "/tmp",
    "/var/tmp",
    "/run",
    "/var/run",
    "/proc",
    "/sys",
    "/dev",
    "/var/log",
    "/var/cache",
)
_EPHEMERAL_EXEC_EXACT: frozenset[str] = frozenset(
    {
        "/root/.bash_history",
        "/root/.python_history",
        "/root/.lesshst",
        "/root/.viminfo",
    }
)


def _is_ephemeral_exec_path(container_path: str, *, include_tmp_writes: bool = False) -> bool:
    if not container_path or container_path == "/" or container_path in _EPHEMERAL_EXEC_EXACT:
        return True
    if include_tmp_writes:
        if container_path in ("/tmp", "/var/tmp"):
            return True
        if container_path.startswith("/tmp/") or container_path.startswith("/var/tmp/"):
            return False
    for root in _EPHEMERAL_EXEC_ROOTS:
        if container_path == root or container_path.startswith(root + "/"):
            return True
    parts = [p for p in container_path.split("/") if p]
    if not parts:
        return True
    for seg in parts:
        if seg == "__pycache__" or seg.startswith(".agenux"):
            return True
    leaf = parts[-1]
    if leaf.endswith((".pyc", ".pyo")):
        return True
    return False


def _normalize_exec_write_key(
    container_path: str,
    workspace_dir: str,
    *,
    include_tmp_writes: bool = False,
) -> str | None:
    ws = ("/" + workspace_dir.strip("/")) if workspace_dir.strip("/") else "/"
    if ws != "/" and (
        ws == "/tmp" or ws.startswith("/tmp/") or ws == "/var/tmp" or ws.startswith("/var/tmp/")
    ):
        if container_path == ws:
            return None
        if container_path.startswith(ws + "/"):
            return container_path[len(ws) + 1 :]
    if _is_ephemeral_exec_path(container_path, include_tmp_writes=include_tmp_writes):
        return None
    if ws != "/":
        if container_path == ws:
            return None
        if container_path.startswith(ws + "/"):
            return container_path[len(ws) + 1 :]
    return container_path


def parse_exec_zfs_write_keys(
    stdout: str,
    *,
    mountpoint: str,
    workspace_dir: str = "/work",
    max_keys: int | None = 1024,
    include_tmp_writes: bool = False,
) -> tuple[list[str], bool]:
    """Extract normalized, sorted per-command write keys from ``zfs diff -FH``.

    Skips pure directory mtime churn (``M\\t/``), ephemeral runtime scratch paths
    (``/tmp``, ``__pycache__``, shell history), and normalizes paths inside
    ``workspace_dir`` to workspace-relative keys while retaining leading ``/``
    for mutations outside ``workspace_dir`` (such as ``/data/...`` or ``/etc/...``).
    When ``include_tmp_writes=True``, surviving writes under ``/tmp`` and
    ``/var/tmp`` are retained as leading-``/`` external write barriers.
    """
    if max_keys is not None and max_keys <= 0:
        return ([], True)
    keys: set[str] = set()
    for line in stdout.splitlines():
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) < 3:
            continue
        raw_kind = fields[0]
        obj_type = fields[1]
        if raw_kind not in _ZFS_DIFF_CHANGE_KINDS:
            continue
        # Directory mtime/linkcount updates are emitted whenever children change or
        # transient files inside the directory are created and unlinked in one command.
        if raw_kind == "M" and obj_type == "/":
            continue
        candidates: list[str] = []
        p_first = _container_path(_decode_zfs_diff_path(fields[2]), mountpoint)
        if p_first is not None:
            candidates.append(p_first)
        if raw_kind == "R" and len(fields) >= 4:
            p_second = _container_path(_decode_zfs_diff_path(fields[3]), mountpoint)
            if p_second is not None:
                candidates.append(p_second)
        for cand in candidates:
            norm = _normalize_exec_write_key(
                cand, workspace_dir, include_tmp_writes=include_tmp_writes
            )
            if norm is None:
                continue
            if any(ord(ch) < 32 or ord(ch) == 127 or 0xD800 <= ord(ch) <= 0xDFFF for ch in norm):
                return ([], True)
            keys.add(norm)
            if max_keys is not None and len(keys) > max_keys:
                return ([], True)
    return (sorted(keys), False)


class ZfsProvider(FilesystemProvider):
    """ZFS-backed filesystem provider.

    Extracted verbatim from ``RuncRuntime``: command lines, telemetry
    operation names, retry behavior, and error messages are unchanged.
    Commands run through the owning runtime's executor callables so the
    telemetry pipeline stays identical.
    """

    def __init__(
        self,
        *,
        dataset_prefix: str,
        runtime_name: str,
        run_command: FsCommandExecutor,
        run_status: FsStatusExecutor,
        dataset_resolver: DatasetResolver,
        rootfs_resolver: RootfsResolver,
        zfs_bin: str = "zfs",
        async_destroy: bool = True,
        zfs_diff_max_concurrency: int | None = None,
    ) -> None:
        self._dataset_prefix = dataset_prefix
        self._trash_prefix = f"{dataset_prefix.rstrip('/')}/{_TRASH_DIRNAME}"
        self._runtime_name = runtime_name
        self._run_command = run_command
        self._run_status = run_status
        self._dataset_resolver = dataset_resolver
        self._rootfs_resolver = rootfs_resolver
        self._zfs_bin = zfs_bin
        self._async_destroy = bool(async_destroy)
        self._zfs_diff_max_concurrency = zfs_diff_max_concurrency
        self._instance_diff_semaphore: threading.BoundedSemaphore | None = (
            threading.BoundedSemaphore(zfs_diff_max_concurrency)
            if (zfs_diff_max_concurrency is not None and zfs_diff_max_concurrency > 0)
            else None
        )
        self._trash_init_lock = threading.Lock()
        self._trash_ready = False
        self._reaper_cond = threading.Condition(threading.Lock())
        self._reaper_queue: deque[tuple[SandboxId | None, str]] = deque()
        self._reaper_queued_names: set[str] = set()
        self._reaper_active_dataset: str | None = None
        self._reaper_sweeping = False
        self._reaper_sweep_needed = True
        self._reaper_closed = False
        self._reaper_thread: threading.Thread | None = None

    @property
    def name(self) -> str:
        return "zfs"

    @property
    def async_destroy(self) -> bool:
        return self._async_destroy

    @property
    def trash_prefix(self) -> str:
        return self._trash_prefix

    # ------------------------------------------------------------------
    # Naming / layout
    # ------------------------------------------------------------------

    def default_dataset_name(self, sandbox_id: SandboxId) -> str:
        return f"{self._dataset_prefix}/{sandbox_id}"

    def _safe_prefix(self) -> str:
        return "".join(
            char if char.isalnum() or char in {"-", "_", "."} else "_"
            for char in self._dataset_prefix
        )

    def shared_rootfs_details(self, key: str, *, persist_across_runs: bool) -> tuple[str, Path]:
        if persist_across_runs:
            dataset = f"{self._dataset_prefix}-cache-{key}"
        else:
            dataset = f"{self._dataset_prefix}/_shared_rootfs_{key}"
        scope = "persistent" if persist_across_runs else "run"
        mountpoint = Path("/tmp/crab-rootfs-cache") / self._safe_prefix() / scope / key
        return dataset, mountpoint

    def shared_rootfs_lock_path(self, key: str, *, persist_across_runs: bool) -> Path:
        scope = "persistent" if persist_across_runs else "run"
        return Path("/tmp/crab-rootfs-cache-locks") / self._safe_prefix() / scope / f"{key}.lock"

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def object_exists(self, name: str) -> bool:
        result = self._run_command(
            [self._zfs_bin, "list", "-H", "-o", "name", name],
            operation="sandbox.zfs_list",
            check=False,
            metadata={"name": name},
        )
        return result.returncode == 0

    def dataset_exists(self, dataset: str) -> bool:
        result = self._run_command(
            [self._zfs_bin, "list", "-H", "-o", "name", dataset],
            operation="sandbox.zfs_exists",
            check=False,
            metadata={"dataset": dataset},
        )
        return result.returncode == 0

    def snapshot_exists(self, snapshot: str) -> bool:
        result = self._run_command(
            [self._zfs_bin, "list", "-H", "-o", "name", "-t", "snapshot", snapshot],
            operation="sandbox.zfs_snapshot_exists",
            check=False,
            metadata={"snapshot": snapshot},
        )
        return result.returncode == 0

    def _query_origin(self, dataset: str) -> str | None:
        result = self._run_command(
            [self._zfs_bin, "get", "-H", "-o", "value", "origin", dataset],
            operation="sandbox.zfs_get_origin",
            check=False,
            metadata={"dataset": dataset},
        )
        if result.returncode != 0:
            return None
        value = result.stdout.strip()
        if not value or value == "-":
            return None
        return value

    def _query_snapshot_sizes(
        self,
        snapshot: str,
        *,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
    ) -> tuple[int | None, int | None]:
        result = self._run_command(
            [self._zfs_bin, "get", "-Hp", "-o", "property,value", "written,used", snapshot],
            operation="sandbox.zfs_snapshot_stats",
            sandbox_id=sandbox_id,
            checkpoint_id=checkpoint_id,
            check=False,
            metadata={"snapshot": snapshot},
        )
        if result.returncode != 0:
            return None, None
        values: dict[str, int] = {}
        for line in result.stdout.splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            property_name = parts[0].strip()
            raw_value = parts[1].strip()
            try:
                values[property_name] = int(raw_value)
            except ValueError:
                continue
        return values.get("written"), values.get("used")

    # ------------------------------------------------------------------
    # Launch / shared-rootfs mutations
    # ------------------------------------------------------------------

    def create_dataset(
        self,
        dataset: str,
        mountpoint: Path,
        *,
        operation: str,
        sandbox_id: SandboxId | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self._run_command(
            [self._zfs_bin, "create", "-o", f"mountpoint={mountpoint}", dataset],
            operation=operation,
            sandbox_id=sandbox_id,
            metadata={"dataset": dataset, "mountpoint": str(mountpoint)},
            timeout_seconds=timeout_seconds,
        )

    def create_snapshot(self, dataset: str, snapshot: str, *, operation: str) -> None:
        self._run_command(
            [self._zfs_bin, "snapshot", snapshot],
            operation=operation,
            metadata={"dataset": dataset, "snapshot": snapshot},
        )

    def clone_shared_base(
        self,
        shared_dataset: str,
        shared_snapshot: str,
        dataset: str,
        rootfs_path: Path,
        *,
        sandbox_id: SandboxId,
    ) -> None:
        self._run_command(
            [self._zfs_bin, "clone", "-o", f"mountpoint={rootfs_path}", shared_snapshot, dataset],
            operation="sandbox.zfs_clone_launch_rootfs",
            sandbox_id=sandbox_id,
            metadata={
                "source_dataset": shared_dataset,
                "target_dataset": dataset,
                "snapshot": shared_snapshot,
                "mountpoint": str(rootfs_path),
            },
        )

    @contextlib.contextmanager
    def _diff_guard(self) -> Iterator[None]:
        """Serialize/bound concurrent `zfs diff -FH` invocations to avoid OpenZFS 2.2.2
        `zfs_ioc_obj_to_stats` (`dsl_pool_config`) kernel races under high exec concurrency.
        """
        if self._zfs_diff_max_concurrency is not None:
            sem = self._instance_diff_semaphore
        else:
            limit = _resolve_default_zfs_diff_limit()
            sem = _get_process_zfs_diff_semaphore(limit) if limit > 0 else None
        if sem is None:
            yield
            return
        with sem:
            yield

    def _unmount_snapshot_automounts(
        self,
        dataset: str,
        *,
        sandbox_id: SandboxId | None = None,
        mounts_text: str | None = None,
    ) -> int:
        rootfs_path: Path | None = None
        if sandbox_id is not None:
            try:
                rootfs_path = self._rootfs_resolver(sandbox_id)
            except Exception:
                rootfs_path = None
        mountpoints = _find_zfs_snapshot_automounts(
            dataset,
            rootfs_path=rootfs_path,
            mounts_text=mounts_text,
        )
        unmounted = 0
        for mp in reversed(mountpoints):
            try:
                res = subprocess.run(
                    ["umount", "-l", mp],
                    timeout=5.0,
                    check=False,
                    capture_output=True,
                )
                if res.returncode == 0:
                    unmounted += 1
            except Exception:
                logger.debug("Lazy unmount failed for ZFS snapshot automount %s", mp, exc_info=True)
        return unmounted

    def destroy_dataset(
        self,
        dataset: str,
        *,
        operation: str,
        sandbox_id: SandboxId | None = None,
    ) -> None:
        result = self._run_command(
            [self._zfs_bin, "destroy", "-r", dataset],
            operation=operation,
            sandbox_id=sandbox_id,
            check=False,
            metadata={"dataset": dataset},
        )
        if result.returncode != 0 and "busy" in result.stderr.lower():
            if self._unmount_snapshot_automounts(dataset, sandbox_id=sandbox_id) > 0:
                self._run_command(
                    [self._zfs_bin, "destroy", "-r", dataset],
                    operation=operation,
                    sandbox_id=sandbox_id,
                    check=False,
                    metadata={"dataset": dataset, "retry_after_snapshot_unmount": True},
                )

    # ------------------------------------------------------------------
    # Checkpoint / restore / fork flows
    # ------------------------------------------------------------------

    def checkpoint_filesystem(
        self,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
    ) -> RuntimeOperationStatus:
        dataset = self._dataset_resolver(sandbox_id)
        snapshot = f"{dataset}@{checkpoint_id}"
        status = self._run_status(
            [self._zfs_bin, "snapshot", snapshot],
            operation="sandbox.checkpoint_filesystem",
            sandbox_id=sandbox_id,
            checkpoint_id=checkpoint_id,
            metadata=self.filesystem_checkpoint_metadata(sandbox_id, checkpoint_id),
        )
        written_bytes, used_bytes = self._query_snapshot_sizes(snapshot, sandbox_id=sandbox_id, checkpoint_id=checkpoint_id)
        return replace(
            status,
            metadata={
                **status.metadata,
                "checkpoint_scope": "filesystem_only",
                "filesystem_checkpoint_written_bytes": written_bytes,
                "filesystem_checkpoint_used_bytes": used_bytes,
            },
        )

    def restore_filesystem(
        self,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
    ) -> RuntimeOperationStatus:
        dataset = self._dataset_resolver(sandbox_id)
        snapshot = f"{dataset}@{checkpoint_id}"
        metadata: dict[str, object] = {
            "phase": "filesystem_restore",
            "runtime": self._runtime_name,
            "dataset": dataset,
            "snapshot": snapshot,
            "mountpoint": str(self._rootfs_resolver(sandbox_id)),
        }
        origin = self._query_origin(dataset)
        if origin is not None and origin.endswith(f"@{checkpoint_id}"):
            # Dataset is a clone of the requested snapshot; its live state
            # already matches, so rollback would be a no-op. Skipping avoids a
            # same-name snapshot on the clone which would later collide with
            # `zfs promote`.
            return RuntimeOperationStatus(
                executed=False,
                reason="clone_origin_matches_checkpoint",
                command=(self._zfs_bin, "rollback", "-r", snapshot),
                metadata={**metadata, "origin": origin},
            )
        if self._async_destroy and self.has_pending_destroys():
            # Ensure any just-killed fork clones detached to .trash finish
            # reaping before `zfs rollback -r` destroys newer snapshots.
            self.wait_for_pending_destroys(timeout=5.0)
        return self._run_status(
            [self._zfs_bin, "rollback", "-r", snapshot],
            operation="sandbox.restore_filesystem",
            sandbox_id=sandbox_id,
            checkpoint_id=checkpoint_id,
            metadata=metadata,
        )

    def filesystem_checkpoint_metadata(
        self,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
    ) -> dict[str, object]:
        dataset = self._dataset_resolver(sandbox_id)
        snapshot = f"{dataset}@{checkpoint_id}"
        return {
            "phase": "filesystem_checkpoint",
            "runtime": self._runtime_name,
            "dataset": dataset,
            "snapshot": snapshot,
            "mountpoint": str(self._rootfs_resolver(sandbox_id)),
            # Backend-neutral handle for storage retention. The legacy
            # `snapshot` key above stays for one release so pre-fs_ref
            # manifests and readers keep working.
            "fs_ref": f"{_FS_REF_PREFIX}{snapshot}",
        }

    def destroy_snapshot_ref(self, fs_ref: str) -> None:
        # Legacy artifact payloads carry a bare snapshot name instead of a
        # prefixed fs_ref; accept both so retention of old checkpoints
        # keeps working after the cutover.
        snapshot = fs_ref[len(_FS_REF_PREFIX):] if fs_ref.startswith(_FS_REF_PREFIX) else fs_ref
        if not snapshot:
            return
        result = self._run_command(
            [self._zfs_bin, "destroy", snapshot],
            operation="storage.zfs_destroy_snapshot_ref",
            check=False,
            metadata={"snapshot": snapshot, "fs_ref": fs_ref},
        )
        if result.returncode != 0 and "busy" in result.stderr.lower():
            if self._unmount_snapshot_automounts(snapshot) > 0:
                result = self._run_command(
                    [self._zfs_bin, "destroy", snapshot],
                    operation="storage.zfs_destroy_snapshot_ref",
                    check=False,
                    metadata={"snapshot": snapshot, "fs_ref": fs_ref, "retry_after_snapshot_unmount": True},
                )
        if (
            result.returncode != 0
            and self._async_destroy
            and "dependent clones" in result.stderr
            and (self._trash_prefix in result.stderr or self.has_pending_destroys())
        ):
            self.wait_for_pending_destroys(timeout=5.0)
            result = self._run_command(
                [self._zfs_bin, "destroy", snapshot],
                operation="storage.zfs_destroy_snapshot_ref",
                check=False,
                metadata={"snapshot": snapshot, "fs_ref": fs_ref, "retry_after_trash_drain": True},
            )
        if result.returncode != 0:
            stderr = result.stderr.strip()
            if "dataset does not exist" in stderr or "snapshot does not exist" in stderr:
                return
            logger.warning(
                "Failed to destroy filesystem snapshot %s rc=%d stderr=%s",
                snapshot,
                result.returncode,
                stderr,
            )

    def destroy_filesystem_dataset(self, sandbox_id: SandboxId, dataset: str) -> None:
        if not self._async_destroy or self._is_reaper_closed() or self._is_trash_dataset(dataset):
            self._destroy_dataset_sync(sandbox_id, dataset)
            return

        # Fast-path check: confirm the dataset exists and has no live external
        # clone dependencies (`zfs rename` would succeed even with a live
        # dependent clone, hiding an error that `zfs destroy -r` surfaces).
        clones_result = self._run_command(
            [self._zfs_bin, "list", "-H", "-o", "clones", "-t", "snapshot", "-r", dataset],
            operation="sandbox.zfs_check_clones",
            sandbox_id=sandbox_id,
            check=False,
            metadata={"dataset": dataset},
        )
        if clones_result.returncode != 0:
            stderr = clones_result.stderr.strip()
            if "does not exist" in stderr:
                return
            self._destroy_dataset_sync(sandbox_id, dataset)
            return

        if self._has_live_external_clones(dataset, clones_result.stdout):
            self._destroy_dataset_sync(sandbox_id, dataset)
            return

        unmount_state = self._unmount_for_detach(sandbox_id, dataset)
        if unmount_state == "missing":
            return
        if unmount_state != "unmounted":
            self._destroy_dataset_sync(sandbox_id, dataset)
            return

        if not self._ensure_trash_dataset():
            self._destroy_dataset_sync(sandbox_id, dataset)
            return

        trash_target = self._next_trash_target(dataset, sandbox_id)
        rename_result = self._run_command(
            [self._zfs_bin, "rename", "-u", dataset, trash_target],
            operation="sandbox.zfs_rename_trash",
            sandbox_id=sandbox_id,
            check=False,
            metadata={"dataset": dataset, "trash_dataset": trash_target},
        )
        if rename_result.returncode != 0:
            stderr = rename_result.stderr.strip()
            if "parent does not exist" in stderr or (
                "does not exist" in stderr and self._trash_prefix in stderr
            ):
                with self._trash_init_lock:
                    self._trash_ready = False
                if self._ensure_trash_dataset():
                    rename_result = self._run_command(
                        [self._zfs_bin, "rename", "-u", dataset, trash_target],
                        operation="sandbox.zfs_rename_trash",
                        sandbox_id=sandbox_id,
                        check=False,
                        metadata={
                            "dataset": dataset,
                            "trash_dataset": trash_target,
                            "retry_ensure_trash": True,
                        },
                    )
            elif "does not exist" in stderr:
                return

        if rename_result.returncode == 0:
            if not self._enqueue_trash_destroy(sandbox_id, trash_target):
                self._destroy_dataset_sync(sandbox_id, trash_target)
            return

        stderr = rename_result.stderr.strip()
        if "does not exist" in stderr and "parent does not exist" not in stderr:
            return
        logger.debug(
            "ZFS fast detach rename failed; falling back to synchronous destroy "
            "sandbox=%s dataset=%s rc=%d stderr=%s",
            sandbox_id,
            dataset,
            rename_result.returncode,
            stderr,
        )
        self._destroy_dataset_sync(sandbox_id, dataset)

    def _destroy_dataset_sync(self, sandbox_id: SandboxId | None, dataset: str) -> None:
        result: CommandResult | None = None
        stderr = ""
        for attempt in range(1, _DATASET_DESTROY_BUSY_RETRIES + 2):
            result = self._run_command(
                [self._zfs_bin, "destroy", "-r", dataset],
                operation="sandbox.zfs_destroy",
                sandbox_id=sandbox_id,
                check=False,
                metadata={"dataset": dataset, "attempt": attempt},
            )
            stderr = result.stderr.strip()
            if result.returncode == 0 or "does not exist" in stderr:
                return
            if "busy" not in stderr.lower() or attempt > _DATASET_DESTROY_BUSY_RETRIES:
                break
            self._unmount_snapshot_automounts(dataset, sandbox_id=sandbox_id)
            logger.warning(
                "ZFS dataset destroy reported busy; retrying sandbox=%s dataset=%s attempt=%d/%d stderr=%s",
                sandbox_id,
                dataset,
                attempt,
                _DATASET_DESTROY_BUSY_RETRIES,
                stderr,
            )
            time.sleep(_DATASET_DESTROY_BUSY_RETRY_DELAY_S)
        assert result is not None
        if result.returncode != 0 and "does not exist" not in stderr:
            raise RuntimeError(
                f"command failed ({result.returncode}): {self._zfs_bin} destroy -r {dataset}"
                f"\nstdout: {result.stdout.strip()}"
                f"\nstderr: {stderr}"
            )

    # ------------------------------------------------------------------
    # Fast detach + asynchronous trash reaper
    # ------------------------------------------------------------------

    def _is_trash_dataset(self, dataset: str) -> bool:
        return dataset == self._trash_prefix or dataset.startswith(f"{self._trash_prefix}/")

    def _is_reaper_closed(self) -> bool:
        with self._reaper_cond:
            return self._reaper_closed

    def _has_live_external_clones(self, dataset: str, stdout: str) -> bool:
        trash_child_prefix = f"{self._trash_prefix}/"
        dataset_child_prefix = f"{dataset}/"
        for raw_line in stdout.splitlines():
            for part in raw_line.split(","):
                clone = part.strip()
                if not clone or clone == "-":
                    continue
                if clone == dataset or clone.startswith(dataset_child_prefix):
                    continue
                if clone.startswith(trash_child_prefix):
                    continue
                return True
        return False

    def _unmount_for_detach(self, sandbox_id: SandboxId, dataset: str) -> str:
        for attempt in range(1, _DETACH_UNMOUNT_RETRIES + 2):
            result = self._run_command(
                [self._zfs_bin, "unmount", "-f", dataset],
                operation="sandbox.zfs_unmount",
                sandbox_id=sandbox_id,
                check=False,
                metadata={"dataset": dataset, "attempt": attempt},
            )
            if result.returncode == 0:
                return "unmounted"
            stderr = result.stderr.strip()
            if (
                "not currently mounted" in stderr
                or "no mountpoint" in stderr
                or "not a mountpoint" in stderr
            ):
                return "unmounted"
            if "does not exist" in stderr:
                return "missing"
            if "busy" not in stderr.lower() or attempt > _DETACH_UNMOUNT_RETRIES:
                return "failed"
            self._unmount_snapshot_automounts(dataset, sandbox_id=sandbox_id)
            time.sleep(_DETACH_UNMOUNT_RETRY_DELAY_S)
        return "failed"

    def _ensure_trash_dataset(self) -> bool:
        with self._trash_init_lock:
            if self._trash_ready:
                return True
            result = self._run_command(
                [self._zfs_bin, "create", "-p", "-o", "mountpoint=none", self._trash_prefix],
                operation="sandbox.zfs_ensure_trash",
                check=False,
                metadata={"trash_prefix": self._trash_prefix},
            )
            stderr = result.stderr.strip()
            if (
                result.returncode == 0
                or "dataset already exists" in stderr
                or "filesystem already exists" in stderr
            ):
                self._trash_ready = True
                return True
            return False

    def _next_trash_target(self, dataset: str, sandbox_id: SandboxId) -> str:
        raw_leaf = dataset.rsplit("/", 1)[-1] or str(sandbox_id)
        safe_leaf = "".join(
            ch if ch.isalnum() or ch in {"-", "_", ".", ":"} else "_"
            for ch in raw_leaf
        )
        token = f"{time.monotonic_ns():x}-{uuid.uuid4().hex[:8]}"
        return f"{self._trash_prefix}/{safe_leaf}-{token}"

    def _ensure_reaper_thread_locked(self) -> None:
        if self._reaper_thread is not None and self._reaper_thread.is_alive():
            return
        self._reaper_thread = threading.Thread(
            target=self._reaper_loop,
            name=f"crab-zfs-reaper-{self._safe_prefix()}",
            daemon=True,
        )
        self._reaper_thread.start()

    def _enqueue_trash_destroy(self, sandbox_id: SandboxId | None, trash_dataset: str) -> bool:
        with self._reaper_cond:
            if self._reaper_closed:
                return False
            if trash_dataset not in self._reaper_queued_names:
                self._reaper_queue.append((sandbox_id, trash_dataset))
                self._reaper_queued_names.add(trash_dataset)
            self._ensure_reaper_thread_locked()
            self._reaper_cond.notify_all()
            return True

    def sweep_trash_async(self) -> None:
        if not self._async_destroy:
            return
        with self._reaper_cond:
            if self._reaper_closed:
                return
            self._reaper_sweep_needed = True
            self._ensure_reaper_thread_locked()
            self._reaper_cond.notify_all()

    def has_pending_destroys(self) -> bool:
        if not self._async_destroy:
            return False
        with self._reaper_cond:
            return bool(
                self._reaper_sweeping
                or self._reaper_queue
                or self._reaper_active_dataset is not None
            )

    def _is_reaper_idle_locked(self) -> bool:
        if self._reaper_thread is None:
            return not self._reaper_queue
        return (
            not self._reaper_sweep_needed
            and not self._reaper_sweeping
            and not self._reaper_queue
            and self._reaper_active_dataset is None
        )

    def wait_for_pending_destroys(self, timeout: float = 30.0) -> bool:
        if not self._async_destroy:
            return True
        deadline = time.monotonic() + max(float(timeout), 0.0)
        with self._reaper_cond:
            while not self._is_reaper_idle_locked():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._reaper_cond.wait(timeout=remaining)
            return True

    def close(self, timeout: float = 30.0) -> bool:
        if not self._async_destroy:
            return True
        deadline = time.monotonic() + max(float(timeout), 0.0)
        with self._reaper_cond:
            self._reaper_closed = True
            if self._reaper_thread is None and not self._reaper_queue:
                self._reaper_sweep_needed = False
                return True
            self._reaper_cond.notify_all()
            thread = self._reaper_thread
        drained = self.wait_for_pending_destroys(timeout=max(0.0, deadline - time.monotonic()))
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        return drained and (thread is None or not thread.is_alive())

    def _discover_leftover_trash(self) -> list[str]:
        result = self._run_command(
            [self._zfs_bin, "list", "-H", "-d", "1", "-o", "name,origin", self._trash_prefix],
            operation="sandbox.zfs_sweep_trash",
            check=False,
            metadata={"trash_prefix": self._trash_prefix},
        )
        if result.returncode != 0:
            return []
        origins: dict[str, str | None] = {}
        child_prefix = f"{self._trash_prefix}/"
        for line in result.stdout.splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            name = parts[0].strip()
            if not name.startswith(child_prefix):
                continue
            raw_origin = parts[1].strip() if len(parts) > 1 else "-"
            origin_ds = (
                raw_origin.split("@", 1)[0]
                if raw_origin and raw_origin != "-" and "@" in raw_origin
                else None
            )
            origins[name] = origin_ds
        ordered: list[str] = []
        remaining = dict(origins)
        while remaining:
            referenced_origins = {
                orig for orig in remaining.values() if orig in remaining
            }
            ready = sorted(ds for ds in remaining if ds not in referenced_origins)
            if not ready:
                ready = sorted(remaining)
            for ds in ready:
                ordered.append(ds)
                remaining.pop(ds, None)
        return ordered

    def _reaper_loop(self) -> None:
        while True:
            do_sweep = False
            item: tuple[SandboxId | None, str] | None = None
            with self._reaper_cond:
                while (
                    not self._reaper_sweep_needed
                    and not self._reaper_queue
                    and not self._reaper_closed
                ):
                    self._reaper_cond.wait()
                if self._reaper_sweep_needed:
                    self._reaper_sweep_needed = False
                    self._reaper_sweeping = True
                    do_sweep = True
                elif self._reaper_queue:
                    item = self._reaper_queue.popleft()
                    self._reaper_active_dataset = item[1]
                elif self._reaper_closed:
                    self._reaper_cond.notify_all()
                    return

            if do_sweep:
                try:
                    leftovers = self._discover_leftover_trash()
                except Exception:
                    logger.warning(
                        "ZFS trash startup sweep failed prefix=%s",
                        self._trash_prefix,
                        exc_info=True,
                    )
                    leftovers = []
                with self._reaper_cond:
                    for ds in leftovers:
                        if ds not in self._reaper_queued_names:
                            self._reaper_queue.append((None, ds))
                            self._reaper_queued_names.add(ds)
                    self._reaper_sweeping = False
                    self._reaper_cond.notify_all()
                continue

            assert item is not None
            sandbox_id, trash_dataset = item
            try:
                self._destroy_dataset_sync(sandbox_id, trash_dataset)
            except Exception:
                logger.warning(
                    "Background ZFS trash destroy failed sandbox=%s dataset=%s",
                    sandbox_id,
                    trash_dataset,
                    exc_info=True,
                )
            finally:
                with self._reaper_cond:
                    self._reaper_queued_names.discard(trash_dataset)
                    self._reaper_active_dataset = None
                    self._reaper_cond.notify_all()

    def promote_filesystem_dataset(self, sandbox_id: SandboxId) -> None:
        dataset = self._dataset_resolver(sandbox_id)
        last_result: CommandResult | None = None
        last_stderr = ""
        for attempt in range(1, _DATASET_PROMOTE_CONFLICT_RETRIES + 1):
            result = self._run_command(
                [self._zfs_bin, "promote", dataset],
                operation="sandbox.zfs_promote",
                sandbox_id=sandbox_id,
                check=False,
                metadata={"dataset": dataset, "attempt": attempt},
            )
            stderr = result.stderr.strip()
            if result.returncode == 0:
                return
            if "not a cloned filesystem" in stderr or "does not exist" in stderr:
                return
            conflict_match = _PROMOTE_CONFLICTING_SNAPSHOT_RE.search(stderr)
            if conflict_match is None:
                last_result = result
                last_stderr = stderr
                break
            snapshot_name = conflict_match.group(1)
            logger.warning(
                "ZFS dataset promote reported conflicting snapshot; deleting child snapshot and retrying "
                "sandbox=%s dataset=%s snapshot=%s attempt=%d/%d",
                sandbox_id,
                dataset,
                snapshot_name,
                attempt,
                _DATASET_PROMOTE_CONFLICT_RETRIES,
            )
            self._destroy_dataset_snapshot(
                dataset,
                snapshot_name,
                sandbox_id=sandbox_id,
            )
            last_result = result
            last_stderr = stderr
        assert last_result is not None
        raise RuntimeError(
            f"command failed ({last_result.returncode}): {self._zfs_bin} promote {dataset}"
            f"\nstdout: {last_result.stdout.strip()}"
            f"\nstderr: {last_stderr}"
        )

    def _destroy_dataset_snapshot(
        self,
        dataset: str,
        snapshot_name: str,
        *,
        sandbox_id: SandboxId,
    ) -> None:
        snapshot = f"{dataset}@{snapshot_name}"
        result = self._run_command(
            [self._zfs_bin, "destroy", snapshot],
            operation="sandbox.zfs_destroy_snapshot",
            sandbox_id=sandbox_id,
            check=False,
            metadata={"dataset": dataset, "snapshot": snapshot},
        )
        stderr = result.stderr.strip()
        if result.returncode == 0 or "does not exist" in stderr or "snapshot does not exist" in stderr:
            return
        raise RuntimeError(
            f"command failed ({result.returncode}): {self._zfs_bin} destroy {snapshot}"
            f"\nstdout: {result.stdout.strip()}"
            f"\nstderr: {stderr}"
        )

    def clone_filesystem_snapshot(
        self,
        source_sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
        target_sandbox_id: SandboxId,
        *,
        target_rootfs_path: Path,
    ) -> str:
        source_dataset = self._dataset_resolver(source_sandbox_id)
        target_dataset = f"{self._dataset_prefix}/{target_sandbox_id}"
        self._run_command(
            [self._zfs_bin, "destroy", "-r", target_dataset],
            operation="sandbox.zfs_destroy_clone_target",
            sandbox_id=target_sandbox_id,
            check=False,
            metadata={"dataset": target_dataset},
        )
        snapshot = f"{source_dataset}@{checkpoint_id}"
        self._run_command(
            [self._zfs_bin, "clone", "-o", f"mountpoint={target_rootfs_path}", snapshot, target_dataset],
            operation="sandbox.zfs_clone",
            sandbox_id=target_sandbox_id,
            checkpoint_id=checkpoint_id,
            metadata={"source_dataset": source_dataset, "target_dataset": target_dataset, "mountpoint": str(target_rootfs_path)},
        )
        # Materialize the fork-point snapshot on the fork's own dataset
        # (C1): gives changeset_since a local diff base, makes the fork
        # manifests' stamped fs_ref real so retention can reclaim it, and
        # decouples fork-point restores from the source's lineage.
        self._run_command(
            [self._zfs_bin, "snapshot", f"{target_dataset}@{checkpoint_id}"],
            operation="sandbox.zfs_fork_point_snapshot",
            sandbox_id=target_sandbox_id,
            checkpoint_id=checkpoint_id,
            metadata={"dataset": target_dataset},
        )
        return target_dataset

    def changeset_since(
        self,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
    ) -> list[ChangesetEntry]:
        dataset = self._dataset_resolver(sandbox_id)
        snapshot = f"{dataset}@{checkpoint_id}"
        if not self.snapshot_exists(snapshot):
            raise FileNotFoundError(f"changeset base snapshot missing: {snapshot}")
        mountpoint = str(self._rootfs_resolver(sandbox_id))
        with self._diff_guard():
            result = self._run_command(
                [self._zfs_bin, "diff", "-FH", snapshot, dataset],
                operation="sandbox.changeset_since",
                sandbox_id=sandbox_id,
                checkpoint_id=checkpoint_id,
                metadata={"dataset": dataset, "snapshot": snapshot, "mountpoint": mountpoint},
            )
        return parse_zfs_diff(result.stdout, mountpoint=mountpoint)

    def snapshot_content_root(
        self,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
    ) -> Path:
        dataset = self._dataset_resolver(sandbox_id)
        snapshot = f"{dataset}@{checkpoint_id}"
        if not self.snapshot_exists(snapshot):
            raise FileNotFoundError(f"snapshot missing: {snapshot}")
        # The .zfs control directory stays path-accessible under the
        # default snapdir=hidden; the snapshot automounts on access.
        return Path(str(self._rootfs_resolver(sandbox_id))) / ".zfs" / "snapshot" / str(checkpoint_id)

    def discard_partial_checkpoint(
        self,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
    ) -> None:
        dataset = self._dataset_resolver(sandbox_id)
        snapshot = f"{dataset}@{checkpoint_id}"
        if self.snapshot_exists(snapshot):
            try:
                self._run_command(
                    [self._zfs_bin, "destroy", snapshot],
                    operation="sandbox.discard_partial_checkpoint",
                    check=False,
                    metadata={"snapshot": snapshot},
                )
            except Exception:
                logger.exception(
                    "Failed to destroy partial zfs snapshot sandbox=%s checkpoint=%s snapshot=%s",
                    sandbox_id,
                    checkpoint_id,
                    snapshot,
                )

    def begin_exec_write_tracking(self, sandbox_id: SandboxId) -> CheckpointId | None:
        snap_id = CheckpointId(f"agx-exec-{uuid.uuid4().hex[:12]}")
        try:
            dataset = self._dataset_resolver(sandbox_id)
            snapshot = f"{dataset}@{snap_id}"
            res = self._run_command(
                [self._zfs_bin, "snapshot", snapshot],
                operation="sandbox.exec_write_keys_snapshot",
                sandbox_id=sandbox_id,
                checkpoint_id=snap_id,
                check=False,
                metadata={"dataset": dataset, "snapshot": snapshot},
            )
            if res.returncode != 0:
                return None
            return snap_id
        except Exception:
            logger.debug("begin_exec_write_tracking failed for sandbox=%s", sandbox_id, exc_info=True)
            return None

    def finish_exec_write_tracking(
        self,
        sandbox_id: SandboxId,
        snapshot_id: CheckpointId | None,
        *,
        workspace_dir: str = "/work",
        max_keys: int | None = 1024,
        collect_diff: bool = True,
        include_tmp_writes: bool = False,
    ) -> tuple[list[str], bool]:
        if snapshot_id is None:
            return ([], True)
        dataset: str | None = None
        snapshot: str | None = None
        try:
            dataset = self._dataset_resolver(sandbox_id)
            snapshot = f"{dataset}@{snapshot_id}"
            if not collect_diff:
                return ([], True)
            mountpoint = str(self._rootfs_resolver(sandbox_id))
            with self._diff_guard():
                res = self._run_command(
                    [self._zfs_bin, "diff", "-FH", snapshot, dataset],
                    operation="sandbox.exec_write_keys_diff",
                    sandbox_id=sandbox_id,
                    checkpoint_id=snapshot_id,
                    check=False,
                    metadata={"dataset": dataset, "snapshot": snapshot, "mountpoint": mountpoint},
                )
            if res.returncode != 0:
                return ([], True)
            return parse_exec_zfs_write_keys(
                res.stdout,
                mountpoint=mountpoint,
                workspace_dir=workspace_dir,
                max_keys=max_keys,
                include_tmp_writes=include_tmp_writes,
            )
        except Exception:
            logger.debug(
                "finish_exec_write_tracking failed for sandbox=%s snapshot=%s",
                sandbox_id,
                snapshot_id,
                exc_info=True,
            )
            return ([], True)
        finally:
            if snapshot is not None:
                try:
                    destroy_res = self._run_command(
                        [self._zfs_bin, "destroy", snapshot],
                        operation="sandbox.exec_write_keys_destroy",
                        sandbox_id=sandbox_id,
                        checkpoint_id=snapshot_id,
                        check=False,
                        metadata={"snapshot": snapshot},
                    )
                    if destroy_res.returncode != 0 and "busy" in destroy_res.stderr.lower():
                        if self._unmount_snapshot_automounts(snapshot, sandbox_id=sandbox_id) > 0:
                            self._run_command(
                                [self._zfs_bin, "destroy", snapshot],
                                operation="sandbox.exec_write_keys_destroy",
                                sandbox_id=sandbox_id,
                                checkpoint_id=snapshot_id,
                                check=False,
                                metadata={"snapshot": snapshot, "retry_after_snapshot_unmount": True},
                            )
                except Exception:
                    logger.debug(
                        "Failed to destroy transient exec snapshot %s", snapshot, exc_info=True
                    )

    # ------------------------------------------------------------------
    # Host preparation (used by the engine before any runtime exists)
    # ------------------------------------------------------------------

    @staticmethod
    def resolve_dataset_prefix(configured: str | None) -> str:
        """Resolve the dataset prefix for the SDK engine. Precedence:
        explicit config > $CRAB_ZFS_DATASET_PREFIX > $CRAB_ZPOOL_NAME >
        an installed zpool whose name starts with `crab`. Moved verbatim
        from Engine._resolve_zfs_dataset_prefix so pool discovery lives
        with the backend that understands it."""
        if configured:
            return configured.rstrip("/")
        env_prefix = os.environ.get("CRAB_ZFS_DATASET_PREFIX", "").strip()
        if env_prefix:
            return env_prefix.rstrip("/")
        env_pool = os.environ.get("CRAB_ZPOOL_NAME", "").strip()
        if env_pool:
            return f"{env_pool}/crab-sdk"
        try:
            result = subprocess.run(
                ["zpool", "list", "-H", "-o", "name"],
                check=False,
                capture_output=True,
                text=True,
            )
        except OSError:
            return "crab/crab-sdk"
        pools = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        for pool in pools:
            if pool.startswith("crab"):
                return f"{pool}/crab-sdk"
        return f"{pools[0]}/crab-sdk" if pools else "crab/crab-sdk"

    @staticmethod
    def ensure_parent_dataset(dataset_prefix: str) -> None:
        """Create the prefix's parent datasets if missing (e.g.
        `crab/crab-sdk` under pool `crab`). Moved verbatim from
        Engine._ensure_zfs_parent_dataset."""
        parts = [part for part in dataset_prefix.strip("/").split("/") if part]
        if len(parts) < 2:
            return
        current = parts[0]
        for part in parts[1:]:
            current = f"{current}/{part}"
            exists = subprocess.run(
                ["zfs", "list", "-H", "-o", "name", current],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode == 0
            if exists:
                continue
            subprocess.run(["zfs", "create", current], check=True)
