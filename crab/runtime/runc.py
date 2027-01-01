from __future__ import annotations

import errno
import fcntl
import json
import logging
import os
import posixpath
import selectors
import signal
import shutil
import stat
import subprocess
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from threading import Lock
from typing import Iterator

from ..contracts import ActionRecorder, Runtime, TelemetrySink
from ..errors import SandboxCreateCleanupError, SandboxExecCleanupError, SandboxExecTimeout
from ..ids import CheckpointId, SandboxId
from ..models import ChangesetEntry, RuntimeCapabilities, RuntimeOperationStatus, SandboxDescription, SandboxExecResult, SandboxRuntimeState, utc_now
from ..remote_inspector import HostInspectorServiceClient
from ..telemetry import NoopTelemetrySink, start_operation, telemetry_capture_command_output, telemetry_is_detailed
from .base import CommandResult, CommandRunner, SubprocessCommandRunner
from .btrfs_provider import BtrfsProvider
from .fs_provider import FilesystemProvider
from .guest_agent import (
    DEFAULT_GUEST_AGENT_BIN,
    GuestAgentPreExecFallbackError,
    GuestAgentRejectedError,
    GuestAgentTimeoutError,
    GuestAgentTransportError,
    GuestAgentUnsupportedError,
    PersistentGuestAgentPool,
    env_persistent_guest_agent_override,
    resolve_guest_serve_max_frame_bytes,
    resolve_host_pid_for_ns_pid,
    validate_guest_agent_bin,
)
from .overlay_provider import OverlayProvider
from .rw_sets import (
    kernel_mkdev,
    normalize_exec_rw_sets_full,
    normalize_workspace_root,
    parse_max_rw_keys,
)
from .zfs_provider import ZfsProvider

logger = logging.getLogger(__name__)
_HOST_INSPECTOR_REGISTER_ATTEMPTS = 3
_HOST_INSPECTOR_REGISTER_RETRY_DELAY_S = 0.2

# Runtime-default ignore rules added to every sandbox's
# `host_inspector_ignore_process_rules`. These cover host-side helpers that
# transiently enter the sandbox cgroup during checkpoint/restore: their
# writes (notably CRIU's `dump.log` / `restore.log` to host paths) get
# attributed to the sandbox by `bpf_get_current_cgroup_id()` and end up in
# `live_dirty_entries`. Reset clears the table when the checkpoint
# completes, but events queued by the per-sandbox event worker land
# AFTER the reset and immediately re-set `filesystem_changed=True` —
# blocking every subsequent `should_checkpoint=False` skip and forcing
# the scheduler to take a (mostly redundant) checkpoint on every LLM
# turn. With the rule active, the daemon drops these events at the
# user-space ignore-rule check before they ever touch the dirty
# entries.
_RUNTIME_DEFAULT_IGNORE_PROCESS_RULES: tuple[dict[str, object], ...] = (
    {"executable_basename": "criu"},
    {
        "executable_basename": "agenux-sandbox-agent",
        "cmdline_contains": ["guest-serve"],
        "scope": "process_only",
    },
)
_RESILIENT_EXEC_RECOVERY_TIMEOUT_S = 300.0
_DEFAULT_RUNTIME_COMMAND_TIMEOUT_SECONDS = 60.0
_DEFAULT_ZFS_PREPARE_TIMEOUT_SECONDS = 300.0
_LAUNCH_PREPARED_METADATA_KEY = "_crab_runtime_prepared"
_LAUNCH_REUSE_EXISTING_ROOTFS_METADATA_KEY = "_crab_runtime_reuse_existing_rootfs"
_SHARED_ROOTFS_KEY_METADATA_KEY = "shared_rootfs_key"
_SHARED_ROOTFS_PERSIST_METADATA_KEY = "shared_rootfs_persist"
_SHARED_ROOTFS_SNAPSHOT_NAME = "base"
_ROOTFS_POST_CLONE_COPY_PATHS_METADATA_KEY = "rootfs_post_clone_copy_paths"
_RESILIENT_EXEC_RETRYABLE_ERROR_FRAGMENTS = (
    "container does not exist",
    "container not running",
    "container not found",
    "unable to start container process",
    "failed to exec in container",
    "cannot allocate tty",
)
_POSTFIX_QUEUE_DIRS = (
    "active",
    "bounce",
    "corrupt",
    "defer",
    "deferred",
    "flush",
    "incoming",
    "private",
    "saved",
)
_POSTFIX_POSTDROP_DIRS = {
    "maildrop": 0o1730,
    "public": 0o2710,
}
_MAX_ROOTFS_SYMLINK_DEPTH = 40


def _resolve_confined_rootfs_path(
    rootfs_path: Path,
    raw_rel: object,
    *,
    directive: str,
    allow_root: bool = False,
    replace_leaf: bool = False,
) -> Path:
    """Resolve a container-relative path strictly inside ``rootfs_path``.

    Accepts relative paths (e.g. ``"work"``) as well as legacy container-root
    paths (e.g. ``"/work"``) by stripping leading slashes. Rejects NUL bytes,
    empty paths, ``..`` traversal segments, and any symlink component whose
    target escapes ``rootfs_path``.

    When ``allow_root`` is True (and ``replace_leaf`` is False), ``"/"``
    resolves to ``rootfs_path.resolve()``.

    When ``replace_leaf`` is True, all parent components are validated for
    symlink confinement while the final component itself is returned without
    following a leaf symlink, allowing callers with ``replace=True`` to unlink
    untrusted image symlinks safely without dereferencing them.
    """
    if raw_rel is None:
        raise ValueError(f"{directive} path must not be None")
    rel_str = str(raw_rel)
    if "\x00" in rel_str:
        raise ValueError(f"{directive} path contains NUL byte: {raw_rel!r}")
    if not rel_str:
        raise ValueError(f"{directive} path must not be empty: {raw_rel!r}")
    if rootfs_path.is_symlink():
        raise ValueError(f"rootfs path must not be a symlink: {rootfs_path}")
    stripped = rel_str.lstrip("/")
    rootfs_root = rootfs_path.resolve()
    if not stripped:
        if allow_root and not replace_leaf:
            return rootfs_root
        raise ValueError(f"{directive} path must not be empty or root: {raw_rel!r}")
    require_dir = (
        not replace_leaf
        and (rel_str.endswith("/") or stripped == "." or stripped.endswith("/."))
    )
    parts = PurePosixPath(stripped).parts
    if not parts:
        raise ValueError(f"{directive} path must not be empty or '.': {raw_rel!r}")
    if ".." in parts:
        raise ValueError(f"{directive} path must not traverse parents: {raw_rel!r}")

    pending = list(parts)
    current = rootfs_root
    symlinks_followed = 0
    while pending:
        part = pending.pop(0)
        if part in ("", "."):
            continue
        if part == "..":
            if current == rootfs_root:
                raise ValueError(
                    f"{directive} path {raw_rel!r} escapes rootfs {rootfs_root}"
                )
            try:
                cur_st = os.lstat(current)
            except OSError as exc:
                raise ValueError(
                    f"{directive} path {raw_rel!r} traverses '..' through nonexistent path {current}"
                ) from exc
            if not stat.S_ISDIR(cur_st.st_mode):
                raise ValueError(
                    f"{directive} path {raw_rel!r} traverses '..' through non-directory {current}"
                )
            current = current.parent
            continue
        candidate = current / part
        if not pending and replace_leaf:
            current = candidate
            break
        try:
            st = os.lstat(candidate)
        except FileNotFoundError:
            current = candidate
            continue
        except NotADirectoryError as exc:
            raise ValueError(
                f"{directive} path {raw_rel!r} traverses non-directory component under rootfs: {exc}"
            ) from exc
        except OSError as exc:
            raise ValueError(
                f"{directive} path {raw_rel!r} could not be inspected under rootfs: {exc}"
            ) from exc
        if stat.S_ISLNK(st.st_mode):
            symlinks_followed += 1
            if symlinks_followed > _MAX_ROOTFS_SYMLINK_DEPTH:
                raise ValueError(
                    f"{directive} path {raw_rel!r} exceeds symlink resolution depth under rootfs"
                )
            try:
                target = os.readlink(candidate)
            except OSError as exc:
                raise ValueError(
                    f"{directive} path {raw_rel!r} could not read symlink {candidate}: {exc}"
                ) from exc
            if "\x00" in target:
                raise ValueError(
                    f"{directive} path {raw_rel!r} symlink target contains NUL byte"
                )
            if not pending and (
                target.endswith("/") or target == "." or target.endswith("/.")
            ):
                require_dir = True
            if os.path.isabs(target):
                target_path = Path(target)
                if not target_path.is_relative_to(rootfs_root):
                    raise ValueError(
                        f"{directive} path {raw_rel!r} escapes rootfs via symlink {candidate} -> {target}"
                    )
                rel_from_root = target_path.relative_to(rootfs_root)
                current = rootfs_root
                pending = list(rel_from_root.parts) + pending
            else:
                pending = list(PurePosixPath(target).parts) + pending
        elif pending and not stat.S_ISDIR(st.st_mode):
            raise ValueError(
                f"{directive} path {raw_rel!r} traverses non-directory component {candidate}"
            )
        else:
            current = candidate

    if require_dir:
        try:
            final_st = os.lstat(current)
        except FileNotFoundError:
            final_st = None
        except OSError as exc:
            raise ValueError(
                f"{directive} path {raw_rel!r} could not be inspected under rootfs: {exc}"
            ) from exc
        if final_st is not None and not stat.S_ISDIR(final_st.st_mode):
            raise ValueError(
                f"{directive} path {raw_rel!r} requires a directory at {current}"
            )

    if not current.is_relative_to(rootfs_root):
        raise ValueError(
            f"{directive} path {raw_rel!r} resolved outside rootfs {rootfs_root}: {current}"
        )
    if current == rootfs_root and not (allow_root and not replace_leaf):
        raise ValueError(
            f"{directive} path {raw_rel!r} resolved to rootfs root {rootfs_root}"
        )
    return current


def _copy_file_confined(
    rootfs_root: Path,
    source: Path,
    destination: Path,
    *,
    directive: str,
    replace_leaf: bool,
) -> None:
    """Copy a file to an exact, confined target inside ``rootfs_root``.

    Unlike ``shutil.copy2``, never implicitly appends ``source.name`` onto an
    unvalidated directory path: if ``destination`` is an existing directory,
    the effective leaf path ``destination / source.name`` is explicitly
    re-validated through ``_resolve_confined_rootfs_path`` first, and exact-file
    copy semantics (``copyfile`` + ``copystat``) are used.
    """
    effective_dest = destination
    try:
        dest_st = os.lstat(effective_dest)
    except FileNotFoundError:
        dest_st = None
    if dest_st is not None and stat.S_ISDIR(dest_st.st_mode):
        rel_dir = effective_dest.relative_to(rootfs_root)
        rel_file = (
            source.name
            if rel_dir == Path(".")
            else str(PurePosixPath(*rel_dir.parts, source.name))
        )
        effective_dest = _resolve_confined_rootfs_path(
            rootfs_root,
            rel_file,
            directive=directive,
            replace_leaf=replace_leaf,
        )
        if replace_leaf:
            if effective_dest.is_symlink():
                effective_dest.unlink()
            elif effective_dest.exists():
                if effective_dest.is_dir():
                    shutil.rmtree(effective_dest)
                else:
                    effective_dest.unlink()
        else:
            try:
                leaf_st = os.lstat(effective_dest)
            except FileNotFoundError:
                leaf_st = None
            if leaf_st is not None and stat.S_ISDIR(leaf_st.st_mode):
                raise IsADirectoryError(
                    f"{directive} destination is a directory: {effective_dest}"
                )
    effective_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, effective_dest, follow_symlinks=True)
    shutil.copystat(source, effective_dest, follow_symlinks=True)


def _copy_tree_confined(
    rootfs_root: Path,
    source_dir: Path,
    dest_dir: Path,
    *,
    directive: str,
) -> None:
    """Recursively copy ``source_dir`` into ``dest_dir`` strictly inside ``rootfs_root``.

    Preserves symlinks from ``source_dir`` (matching ``shutil.copytree(..., symlinks=True)``)
    while validating every existing destination symlink against ``rootfs_root`` so an
    untrusted image symlink inside ``dest_dir`` can never redirect writes or metadata
    updates onto the host filesystem.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    rel_parent = dest_dir.relative_to(rootfs_root)
    with os.scandir(source_dir) as entries:
        for entry in entries:
            src_entry = Path(entry.path)
            dst_entry = dest_dir / entry.name
            try:
                existing_st = os.lstat(dst_entry)
            except FileNotFoundError:
                existing_st = None

            if entry.is_symlink():
                if existing_st is not None:
                    if stat.S_ISDIR(existing_st.st_mode):
                        raise FileExistsError(
                            f"cannot overwrite directory {dst_entry} with symlink from {src_entry}"
                        )
                    dst_entry.unlink()
                os.symlink(os.readlink(src_entry), dst_entry)
                try:
                    shutil.copystat(src_entry, dst_entry, follow_symlinks=False)
                except (NotImplementedError, OSError):
                    pass
                continue

            resolved_dst = dst_entry
            if existing_st is not None and stat.S_ISLNK(existing_st.st_mode):
                rel_child = (
                    entry.name
                    if rel_parent == Path(".")
                    else str(PurePosixPath(*rel_parent.parts, entry.name))
                )
                resolved_dst = _resolve_confined_rootfs_path(
                    rootfs_root,
                    rel_child,
                    directive=directive,
                )
                try:
                    existing_st = os.lstat(resolved_dst)
                except FileNotFoundError:
                    existing_st = None

            if entry.is_dir(follow_symlinks=False):
                if existing_st is not None and not stat.S_ISDIR(existing_st.st_mode):
                    raise FileExistsError(
                        f"cannot overwrite non-directory {resolved_dst} with directory from {src_entry}"
                    )
                _copy_tree_confined(
                    rootfs_root,
                    src_entry,
                    resolved_dst,
                    directive=directive,
                )
                continue

            if existing_st is not None and stat.S_ISDIR(existing_st.st_mode):
                raise IsADirectoryError(
                    f"cannot overwrite directory {resolved_dst} with file from {src_entry}"
                )
            shutil.copyfile(src_entry, resolved_dst, follow_symlinks=False)
            shutil.copystat(src_entry, resolved_dst, follow_symlinks=False)
    shutil.copystat(source_dir, dest_dir, follow_symlinks=False)


def _read_regular_file_nofollow(path: Path, *, directive: str) -> str | None:
    """Read a regular UTF-8 file strictly without following symlinks."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"{directive} path must not be a symlink: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{directive} path must be a regular file: {path}")
    flags = (
        os.O_RDONLY
        | os.O_NOFOLLOW
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"{directive} path must not be a symlink: {path}") from exc
        raise
    try:
        fd_st = os.fstat(fd)
        if fd_st.st_ino != st.st_ino or fd_st.st_dev != st.st_dev:
            raise ValueError(f"{directive} path changed during open: {path}")
        if not stat.S_ISREG(fd_st.st_mode):
            raise ValueError(f"{directive} path must be a regular file: {path}")
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, "r", encoding="utf-8") as handle:
        return handle.read()


def _lookup_unix_id(
    path: Path,
    name: str,
    *,
    field_index: int,
    directive: str = "postfix passwd lookup",
) -> int | None:
    content = _read_regular_file_nofollow(path, directive=directive)
    if content is None:
        return None
    for line in content.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split(":")
        if len(parts) <= field_index or parts[0] != name:
            continue
        try:
            return int(parts[field_index])
        except ValueError:
            return None
    return None


def _chown_chmod_nofollow(
    path: Path,
    uid: int,
    gid: int,
    mode: int,
    *,
    require_dir: bool = True,
) -> None:
    """Pin ``path`` to an open fd without following symlinks, then fchown/fchmod."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"postfix permission repair path must not be a symlink: {path}")
    if require_dir:
        if not stat.S_ISDIR(st.st_mode):
            raise ValueError(f"postfix permission repair path must be a directory: {path}")
    elif not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)):
        raise ValueError(
            f"postfix permission repair path must be a regular file or directory: {path}"
        )

    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    if require_dir:
        flags |= getattr(os, "O_DIRECTORY", 0)
    else:
        flags |= getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(
                f"postfix permission repair path must not be a symlink: {path}"
            ) from exc
        if require_dir and exc.errno == errno.ENOTDIR:
            raise ValueError(
                f"postfix permission repair path must be a directory: {path}"
            ) from exc
        raise
    try:
        fd_st = os.fstat(fd)
        if fd_st.st_ino != st.st_ino or fd_st.st_dev != st.st_dev:
            raise ValueError(
                f"postfix permission repair path changed during open: {path}"
            )
        if require_dir:
            if not stat.S_ISDIR(fd_st.st_mode):
                raise ValueError(
                    f"postfix permission repair path must be a directory: {path}"
                )
        elif not (stat.S_ISREG(fd_st.st_mode) or stat.S_ISDIR(fd_st.st_mode)):
            raise ValueError(
                f"postfix permission repair path must be a regular file or directory: {path}"
            )
        os.fchown(fd, uid, gid)
        os.fchmod(fd, mode)
    finally:
        os.close(fd)


def _repair_postfix_rootfs_permissions(rootfs_path: Path) -> None:
    spool_root = _resolve_confined_rootfs_path(
        rootfs_path,
        "var/spool/postfix",
        directive="postfix permission repair",
    )
    try:
        spool_st = os.lstat(spool_root)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(spool_st.st_mode):
        raise ValueError(
            f"postfix permission repair path must not be a symlink: {spool_root}"
        )
    if not stat.S_ISDIR(spool_st.st_mode):
        return

    passwd_path = _resolve_confined_rootfs_path(
        rootfs_path,
        "etc/passwd",
        directive="postfix passwd lookup",
    )
    group_path = _resolve_confined_rootfs_path(
        rootfs_path,
        "etc/group",
        directive="postfix group lookup",
    )
    postfix_uid = _lookup_unix_id(
        passwd_path,
        "postfix",
        field_index=2,
        directive="postfix passwd lookup",
    )
    postfix_gid = _lookup_unix_id(
        group_path,
        "postfix",
        field_index=2,
        directive="postfix group lookup",
    )
    postdrop_gid = _lookup_unix_id(
        group_path,
        "postdrop",
        field_index=2,
        directive="postfix group lookup",
    )
    if postfix_uid is None or postfix_gid is None or postdrop_gid is None:
        return

    # Resolve and confine every target path before mutating any ownership or mode
    # so an escaping image symlink anywhere in the Postfix tree fails closed.
    repair_plan: list[tuple[Path, int, int, int, bool, bool]] = [
        (spool_root, 0, 0, 0o755, True, False),
    ]
    for name in _POSTFIX_QUEUE_DIRS:
        target = _resolve_confined_rootfs_path(
            rootfs_path,
            f"var/spool/postfix/{name}",
            directive="postfix permission repair",
        )
        repair_plan.append((target, postfix_uid, postfix_gid, 0o700, True, True))

    for name, mode in _POSTFIX_POSTDROP_DIRS.items():
        target = _resolve_confined_rootfs_path(
            rootfs_path,
            f"var/spool/postfix/{name}",
            directive="postfix permission repair",
        )
        repair_plan.append((target, postfix_uid, postdrop_gid, mode, True, True))

    pid_dir = _resolve_confined_rootfs_path(
        rootfs_path,
        "var/spool/postfix/pid",
        directive="postfix permission repair",
    )
    repair_plan.append((pid_dir, 0, 0, 0o755, True, True))

    restart_marker = _resolve_confined_rootfs_path(
        rootfs_path,
        "var/spool/postfix/restart",
        directive="postfix permission repair",
    )
    repair_plan.append((restart_marker, 0, 0, 0o644, False, True))

    var_lib_postfix = _resolve_confined_rootfs_path(
        rootfs_path,
        "var/lib/postfix",
        directive="postfix permission repair",
    )
    repair_plan.append((var_lib_postfix, postfix_uid, postdrop_gid, 0o755, True, True))

    for target, uid, gid, mode, require_dir, optional in repair_plan:
        try:
            _chown_chmod_nofollow(target, uid, gid, mode, require_dir=require_dir)
        except FileNotFoundError:
            if not optional:
                raise


@dataclass(frozen=True)
class _LazyPagesDaemonHandle:
    """Records an in-flight ``criu lazy-pages`` daemon and the on-disk
    paths it depends on. Used by ``RuncRuntime.runtime_image_path_in_use``
    so storage retention can defer pruning a runtime checkpoint tree
    that's actively serving userfaultfd page faults."""

    pid: int
    sandbox_id: SandboxId
    checkpoint_id: CheckpointId
    image_path: Path
    work_path: Path


@dataclass(frozen=True)
class RuncRuntimePaths:
    state_root: Path = Path("/run/crab/runc")
    bundle_root: Path = Path("/var/lib/crab/bundles")
    checkpoint_root: Path = Path("/var/lib/crab/checkpoints")
    metadata_root: Path = Path("/var/lib/crab/sandbox-metadata")
    zfs_dataset_prefix: str = "crab/sandboxes"
    # Root of the btrfs filesystem holding sandbox subvolumes. Only
    # consulted when RuncRuntimeOptions.filesystem_backend == "btrfs".
    btrfs_root: Path = Path("/var/lib/crab/btrfs")
    # Root of the overlay backend's btrfs area (per-sandbox upper/work
    # subvolumes, shared lowers, snapshot mounts). Only consulted when
    # filesystem_backend == "overlay"; defaults to `<btrfs_root>/overlay`
    # so a host prepared for the btrfs backend runs overlay with zero
    # extra setup and the two backends' namespaces never collide.
    overlay_root: Path | None = None


@dataclass(frozen=True)
class RuncCheckpointOptions:
    tcp_established: bool = True
    shell_job: bool = True
    tcp_skip_in_flight: bool = True
    # Permit dumping anonymous AF_UNIX sockets whose peer lives outside
    # the container. The runc-exec stdio plumbing creates exactly such a
    # pair (peer is the host runc CLI), so any in-flight `runc exec` at
    # checkpoint time produces one. nofault/spec dodge this by gating
    # checkpoints to LLM-request boundaries (no exec in flight), but spot
    # preemption fires whenever the host says — usually mid-`tmux
    # wait-for marker`. Without this, CRIU aborts with "External socket
    # is used" and the preemption checkpoint fails. On restore the socket
    # comes back disconnected; the orphaned tmux client errors out and
    # the terminus wait-for loop reissues a fresh runc exec.
    ext_unix_sk: bool = True
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class RuncRestoreOptions:
    detach: bool = True
    tcp_established: bool = True
    shell_job: bool = True
    ext_unix_sk: bool = True
    # When True, ``runc restore`` is invoked with ``--lazy-pages``: CRIU
    # maps process memory but defers page population behind a userfaultfd
    # helper. Restore returns once metadata + the small eager page set are
    # in place; the bulk of pages stream in on demand. The helper is spawned
    # as a child of the restored process so cgroup cleanup on ``runc delete``
    # reaps it automatically. Requires kernel ``unprivileged_userfaultfd=1``
    # (or CAP_SYS_PTRACE in the runtime caps) and a runc + CRIU version that
    # supports ``--lazy-pages``.
    lazy_pages: bool = False
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class RuncRuntimeOptions:
    checkpoint: RuncCheckpointOptions = field(default_factory=RuncCheckpointOptions)
    restore: RuncRestoreOptions = field(default_factory=RuncRestoreOptions)
    command_timeout_seconds: float = _DEFAULT_RUNTIME_COMMAND_TIMEOUT_SECONDS
    zfs_prepare_timeout_seconds: float = _DEFAULT_ZFS_PREPARE_TIMEOUT_SECONDS
    # CoW backend for sandbox rootfs checkpoints: "zfs" (default),
    # "btrfs", or "overlay" (overlayfs rootfs with upper/work on btrfs).
    # Ignored when an explicit fs_provider is injected.
    filesystem_backend: str = "zfs"
    # Per-snapshot byte stats on btrfs/overlay require qgroups, which
    # carry real overhead; default off (stats degrade to unknown). On
    # overlay the stats cover the upper subvolume only.
    btrfs_qgroups_enabled: bool = False
    # Asynchronous ZFS dataset reaping (atomic rename into `<prefix>/.trash`
    # + background `zfs destroy -r`). `None` enables async reaping when using
    # the real SubprocessCommandRunner while keeping fake test CommandRunners
    # synchronous unless explicitly opted in.
    zfs_async_destroy: bool | None = None
    # Persistent in-container `agenux-sandbox-agent guest-serve` worker reuse
    # over anonymous `runc exec` stdio pipes. `None` checks
    # `CRAB_PERSISTENT_GUEST_AGENT` and otherwise enables automatically when
    # using SubprocessCommandRunner while keeping fake test runners unaffected.
    persistent_guest_agent: bool | None = None


@dataclass(frozen=True)
class _ExecScope:
    token: str
    pid_file: Path
    cgroup_name: str | None = None
    cgroup_path: Path | None = None
    parent_cgroup_path: Path | None = None


class RuncRuntime(Runtime):
    def __init__(
        self,
        *,
        version: str | None = None,
        paths: RuncRuntimePaths | None = None,
        command_runner: CommandRunner | None = None,
        runtime_bin: str = "runc",
        zfs_bin: str = "zfs",
        host_inspector_client: HostInspectorServiceClient | None = None,
        telemetry: TelemetrySink | None = None,
        checkpoint_options: RuncCheckpointOptions | None = None,
        restore_options: RuncRestoreOptions | None = None,
        options: RuncRuntimeOptions | None = None,
        fs_provider: FilesystemProvider | None = None,
        action_recorder: ActionRecorder | None = None,
    ) -> None:
        self._version = version
        resolved_options = options or RuncRuntimeOptions()
        self._paths = paths or RuncRuntimePaths()
        self._runner = command_runner or SubprocessCommandRunner(timeout_seconds=resolved_options.command_timeout_seconds)
        self._runtime_bin = runtime_bin
        self._host_inspector_client = host_inspector_client
        self._telemetry = telemetry or NoopTelemetrySink()
        # Action journal sink (roadmap B1). Optional; recording failures are
        # swallowed so journaling never breaks exec/launch.
        self.action_recorder = action_recorder
        self._checkpoint_options = checkpoint_options or resolved_options.checkpoint
        self._restore_options = restore_options or resolved_options.restore
        self._zfs_prepare_timeout_seconds = float(resolved_options.zfs_prepare_timeout_seconds)
        # Filesystem CoW backend. Provider commands run through this
        # runtime's _run_command/_run_status so telemetry stays identical;
        # dataset naming that depends on per-sandbox descriptions resolves
        # back through dataset_name_for/rootfs_path_for.
        if fs_provider is not None:
            self._fs = fs_provider
        elif resolved_options.filesystem_backend == "btrfs":
            self._fs = BtrfsProvider(
                btrfs_root=self._paths.btrfs_root,
                runtime_name=self.name,
                run_command=self._run_command,
                run_status=self._run_status,
                dataset_resolver=self.dataset_name_for,
                rootfs_resolver=self.rootfs_path_for,
                qgroups_enabled=resolved_options.btrfs_qgroups_enabled,
            )
        elif resolved_options.filesystem_backend == "overlay":
            self._fs = OverlayProvider(
                overlay_root=self._paths.overlay_root or self._paths.btrfs_root / "overlay",
                runtime_name=self.name,
                run_command=self._run_command,
                run_status=self._run_status,
                dataset_resolver=self.dataset_name_for,
                rootfs_resolver=self.rootfs_path_for,
                qgroups_enabled=resolved_options.btrfs_qgroups_enabled,
            )
        elif resolved_options.filesystem_backend == "zfs":
            async_destroy = (
                isinstance(self._runner, SubprocessCommandRunner)
                if resolved_options.zfs_async_destroy is None
                else bool(resolved_options.zfs_async_destroy)
            )
            self._fs = ZfsProvider(
                dataset_prefix=self._paths.zfs_dataset_prefix,
                runtime_name=self.name,
                run_command=self._run_command,
                run_status=self._run_status,
                dataset_resolver=self.dataset_name_for,
                rootfs_resolver=self.rootfs_path_for,
                zfs_bin=zfs_bin,
                async_destroy=async_destroy,
            )
        else:
            raise ValueError(
                f"unsupported filesystem_backend: {resolved_options.filesystem_backend!r} "
                "(expected 'zfs', 'btrfs' or 'overlay')"
            )
        self._lock = Lock()
        self._items: dict[SandboxId, SandboxDescription] = {}
        # In-flight `runc exec` subprocesses keyed by sandbox. The spot
        # preemption flow drains these before checkpointing because each
        # one wires an anonymous AF_UNIX stdio pair from the host runc
        # CLI into a process inside the container — CRIU sees one half
        # of that stream connection in the dump set and aborts with
        # "Can't dump half of stream unix connection" even with
        # --ext-unix-sk. Killing the host runc subprocess fires
        # PR_SET_PDEATHSIG SIGKILL on the in-container exec'd process,
        # closing the socket so CRIU can dump cleanly.
        self._active_execs_lock = Lock()
        self._active_execs: dict[SandboxId, dict[subprocess.Popen, _ExecScope]] = {}
        self._active_persistent_execs: dict[SandboxId, set[_ExecScope]] = {}
        self._cgroup_path_cache_lock = Lock()
        self._cgroup_path_cache: dict[SandboxId, Path] = {}
        self._cgroup_path_cache_gen: dict[SandboxId, int] = {}
        # Active `criu lazy-pages` daemons indexed by daemon PID. The CRIU
        # daemon serves userfaultfd page faults from the on-disk image set
        # for the lifetime of the restored process. If the runtime image
        # tree the daemon is reading from is pruned out from under it
        # (retention deleting a chain ancestor whose pages the leaf depends
        # on, or the source sandbox being destroyed before the fork's
        # daemon finishes), the kernel raises SIGBUS on the restored
        # process — not a clean restore failure, a fatal signal. Without
        # explicit tracking, this is currently kept latent only because
        # B's chain-pin holds the source's manifests for the fork's
        # lifetime, but the dependency is implicit. The registry below
        # makes the contract explicit so the storage layer can consult
        # ``runtime_image_path_in_use`` before pruning a runtime tree.
        self._lazy_pages_lock = Lock()
        self._lazy_pages_daemons: dict[int, _LazyPagesDaemonHandle] = {}
        if resolved_options.persistent_guest_agent is not None:
            persistent_guest_enabled = bool(resolved_options.persistent_guest_agent)
            persistent_guest_explicit = persistent_guest_enabled
        else:
            env_override = env_persistent_guest_agent_override()
            persistent_guest_enabled = (
                isinstance(self._runner, SubprocessCommandRunner)
                if env_override is None
                else env_override
            )
            persistent_guest_explicit = env_override is True
        self._guest_agents = PersistentGuestAgentPool(
            enabled=persistent_guest_enabled,
            explicitly_enabled=persistent_guest_explicit,
            command_builder=self._build_guest_serve_command,
            pid_file_builder=self._allocate_guest_serve_pid_file,
        )
        self._paths.metadata_root.mkdir(parents=True, exist_ok=True)
        self._paths.checkpoint_root.mkdir(parents=True, exist_ok=True)

    @property
    def name(self) -> str:
        return "runc"

    @property
    def version(self) -> str | None:
        return self._version

    @property
    def paths(self) -> RuncRuntimePaths:
        return self._paths

    def capabilities(self) -> RuntimeCapabilities:
        return RuntimeCapabilities(
            supports_process_checkpoint=True,
            supports_filesystem_checkpoint=True,
            supports_incremental_filesystem=True,
            supports_custom_checkpoint_dir=True,
            supports_incremental_process=True,
            supports_lazy_restore=True,
        )

    def _validate_bundle_path(
        self,
        bundle_path: Path,
        *,
        allow_symlink: bool = False,
    ) -> Path:
        """Ensure ``bundle_path`` stays strictly inside ``self._paths.bundle_root``.

        Refuses filesystem roots, ``bundle_root`` itself, paths resolving outside
        ``bundle_root``, and (unless ``allow_symlink=True``) symlink leaf paths.
        """
        bundle_root = self._paths.bundle_root.resolve()
        if bundle_path.is_symlink():
            if not allow_symlink:
                raise ValueError(
                    f"bundle path must not be a symlink: {bundle_path}"
                )
            symlink_parent = bundle_path.parent.resolve()
            if (
                symlink_parent != bundle_root
                and not symlink_parent.is_relative_to(bundle_root)
            ):
                raise ValueError(
                    f"refusing bundle path outside bundle_root {bundle_root}: {bundle_path}"
                )
            return bundle_path
        canonical_bundle = bundle_path.resolve()
        if (
            canonical_bundle == Path(canonical_bundle.anchor)
            or canonical_bundle == bundle_root
            or not canonical_bundle.is_relative_to(bundle_root)
        ):
            raise ValueError(
                f"refusing bundle path outside bundle_root {bundle_root}: {bundle_path}"
            )
        return canonical_bundle

    def _resolve_launch_request(
        self,
        runtime_name: str,
        metadata: dict[str, object] | None = None,
    ) -> tuple[SandboxId, dict[str, object], Path, Path, str]:
        if runtime_name != self.name:
            raise ValueError(f"unsupported runtime for real runtime: {runtime_name}")
        md = dict(metadata or {})
        raw_sid = md.get("sandbox_id")
        if raw_sid is None:
            sandbox_id = SandboxId.new()
        elif isinstance(raw_sid, SandboxId):
            sandbox_id = SandboxId(raw_sid.value)
        elif isinstance(raw_sid, str):
            sandbox_id = SandboxId(raw_sid)
        else:
            raise ValueError("sandbox_id must be a string")
        md["sandbox_id"] = str(sandbox_id)
        raw_bundle = (
            Path(str(md["bundle_path"]))
            if "bundle_path" in md
            else self._paths.bundle_root / str(sandbox_id)
        )
        bundle_path = self._validate_bundle_path(raw_bundle, allow_symlink=False)
        rootfs_path = bundle_path / "rootfs"
        dataset = str(md.get("zfs_dataset", self._fs.default_dataset_name(sandbox_id)))
        return sandbox_id, md, bundle_path, rootfs_path, dataset

    def _shared_rootfs_lock_path(self, key: str, *, persist_across_runs: bool) -> Path:
        return self._fs.shared_rootfs_lock_path(key, persist_across_runs=persist_across_runs)

    def _prepare_launch_attributes(
        self,
        *,
        sandbox_id: SandboxId | None = None,
        metadata: dict[str, object] | None = None,
        extra: dict[str, object] | None = None,
    ) -> dict[str, object]:
        attributes: dict[str, object] = {"launch_phase": "prepare"}
        if sandbox_id is not None:
            attributes["sandbox_id"] = str(sandbox_id)
        if metadata is not None:
            key = str(metadata.get(_SHARED_ROOTFS_KEY_METADATA_KEY, "")).strip()
            if key:
                attributes["shared_rootfs_key"] = key
                attributes["shared_rootfs_persist"] = bool(metadata.get(_SHARED_ROOTFS_PERSIST_METADATA_KEY, False))
            attributes["rootfs_init_dir_count"] = len(metadata.get("rootfs_init_dirs", []))
            attributes["rootfs_copy_path_count"] = len(metadata.get("rootfs_copy_paths", []))
            attributes["rootfs_post_clone_copy_path_count"] = len(
                metadata.get(_ROOTFS_POST_CLONE_COPY_PATHS_METADATA_KEY, [])
            )
        if extra:
            attributes.update(extra)
        return attributes

    def _materialize_rootfs(
        self,
        rootfs_path: Path,
        metadata: dict[str, object],
        *,
        sandbox_id: SandboxId | None = None,
    ) -> None:
        operation = start_operation(
            self._telemetry,
            "sandbox.rootfs_materialize",
            self._prepare_launch_attributes(
                sandbox_id=sandbox_id,
                metadata=metadata,
                extra={"rootfs_path": str(rootfs_path)},
            ),
        )
        try:
            if rootfs_path.is_symlink():
                raise ValueError(f"rootfs path must not be a symlink: {rootfs_path}")
            rootfs_path.mkdir(parents=True, exist_ok=True)
            init_dirs = metadata.get("rootfs_init_dirs", [])
            if not isinstance(init_dirs, (list, tuple)):
                raise ValueError("rootfs_init_dirs must be a list")
            raw_copy_paths = metadata.get("rootfs_copy_paths", [])
            if not isinstance(raw_copy_paths, (list, tuple)):
                raise ValueError("rootfs copy paths must be a list")
            # Fail fast on malformed init dirs before copying the full rootfs.
            for rel in init_dirs:
                _resolve_confined_rootfs_path(
                    rootfs_path,
                    rel,
                    directive="rootfs_init_dirs",
                )
            # Materialize any leading base-image root ("/") copies first so
            # legitimate image symlinks (e.g. `/work -> opt/work`) and modes
            # (e.g. `/tmp` 01777) are preserved, then create declared init
            # dirs so subsequent sub-path file copies targeting an init dir
            # (e.g. destination="/work") still treat it as a directory.
            split_idx = 0
            while split_idx < len(raw_copy_paths):
                item = raw_copy_paths[split_idx]
                if (
                    isinstance(item, dict)
                    and "destination" in item
                    and not bool(item.get("replace", False))
                    and str(item["destination"]).startswith("/")
                    and not str(item["destination"]).lstrip("/")
                ):
                    split_idx += 1
                    continue
                break
            if split_idx > 0:
                self._copy_rootfs_paths(rootfs_path, raw_copy_paths[:split_idx])
            for rel in init_dirs:
                target_dir = _resolve_confined_rootfs_path(
                    rootfs_path,
                    rel,
                    directive="rootfs_init_dirs",
                )
                target_dir.mkdir(parents=True, exist_ok=True)
            if split_idx < len(raw_copy_paths):
                self._copy_rootfs_paths(rootfs_path, raw_copy_paths[split_idx:])
        except Exception:
            operation.finish(status="failed")
            raise
        operation.finish(status="succeeded")

    def _materialize_post_clone_rootfs(
        self,
        rootfs_path: Path,
        metadata: dict[str, object],
        *,
        sandbox_id: SandboxId,
    ) -> None:
        items = metadata.get(_ROOTFS_POST_CLONE_COPY_PATHS_METADATA_KEY, [])
        operation = start_operation(
            self._telemetry,
            "sandbox.rootfs_post_clone_materialize",
            self._prepare_launch_attributes(
                sandbox_id=sandbox_id,
                metadata=metadata,
                extra={"rootfs_path": str(rootfs_path)},
            ),
        )
        try:
            self._copy_rootfs_paths(rootfs_path, items)
        except Exception:
            operation.finish(status="failed")
            raise
        operation.finish(status="succeeded")

    @staticmethod
    def _copy_rootfs_paths(rootfs_path: Path, raw_items: object) -> None:
        if not isinstance(raw_items, (list, tuple)):
            raise ValueError("rootfs copy paths must be a list")
        if rootfs_path.is_symlink():
            raise ValueError(f"rootfs path must not be a symlink: {rootfs_path}")
        rootfs_root = rootfs_path.resolve()
        for raw_item in raw_items:
            if not isinstance(raw_item, dict):
                raise ValueError(f"invalid rootfs copy directive: {raw_item!r}")
            if "source" not in raw_item or "destination" not in raw_item:
                raise ValueError(f"rootfs copy directive requires source and destination: {raw_item!r}")
            source = Path(str(raw_item["source"]))
            replace_target = bool(raw_item.get("replace", False))
            destination = _resolve_confined_rootfs_path(
                rootfs_path,
                raw_item["destination"],
                directive="rootfs_copy_paths destination",
                allow_root=not replace_target,
                replace_leaf=replace_target,
            )
            if not source.exists():
                raise FileNotFoundError(
                    f"rootfs materialization source does not exist: {source}"
                )
            if replace_target:
                if destination.is_symlink():
                    # `Path.exists()` is false for a dangling symlink; unlink
                    # before inspecting target type so symlinks are never followed.
                    destination.unlink()
                elif destination.exists():
                    if destination.is_dir():
                        shutil.rmtree(destination)
                    else:
                        destination.unlink()
            if source.is_dir():
                _copy_tree_confined(
                    rootfs_root,
                    source,
                    destination,
                    directive="rootfs_copy_paths destination",
                )
            else:
                _copy_file_confined(
                    rootfs_root,
                    source,
                    destination,
                    directive="rootfs_copy_paths destination",
                    replace_leaf=replace_target,
                )

    def _sync_clone_view_for_test_runner(self, source_rootfs_path: Path, target_rootfs_path: Path) -> None:
        if isinstance(self._runner, SubprocessCommandRunner):
            return
        if not source_rootfs_path.exists():
            return
        target_rootfs_path.mkdir(parents=True, exist_ok=True)
        for child in list(target_rootfs_path.iterdir()):
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
        for child in source_rootfs_path.iterdir():
            destination = target_rootfs_path / child.name
            if child.is_dir() and not child.is_symlink():
                shutil.copytree(child, destination, symlinks=True, dirs_exist_ok=True)
            elif child.is_symlink():
                destination.symlink_to(os.readlink(child))
            else:
                shutil.copy2(child, destination, follow_symlinks=True)

    def _ensure_shared_rootfs_base(
        self,
        key: str,
        *,
        persist_across_runs: bool,
        metadata: dict[str, object],
    ) -> tuple[str, Path]:
        dataset, mountpoint = self._fs.shared_rootfs_details(key, persist_across_runs=persist_across_runs)
        snapshot = f"{dataset}@{_SHARED_ROOTFS_SNAPSHOT_NAME}"
        lock_path = self._shared_rootfs_lock_path(key, persist_across_runs=persist_across_runs)
        operation = start_operation(
            self._telemetry,
            "sandbox.shared_rootfs_prepare",
            self._prepare_launch_attributes(
                metadata=metadata,
                extra={
                    "dataset": dataset,
                    "mountpoint": str(mountpoint),
                },
            ),
        )
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("w", encoding="utf-8") as lock_fh:
            lock_wait_started = time.perf_counter()
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            lock_wait_ms = (time.perf_counter() - lock_wait_started) * 1000.0
            self._telemetry.emit_metric(
                "sandbox.shared_rootfs_lock_wait_ms",
                lock_wait_ms,
                self._prepare_launch_attributes(
                    metadata=metadata,
                    extra={"dataset": dataset, "mountpoint": str(mountpoint)},
                ),
            )
            try:
                dataset_exists = self._fs.object_exists(dataset)
                snapshot_exists = self._fs.object_exists(snapshot)
                if dataset_exists and snapshot_exists:
                    operation.finish(status="succeeded", attributes={"cache_hit": True})
                    return dataset, mountpoint
                if dataset_exists and not snapshot_exists:
                    self._fs.destroy_dataset(
                        dataset,
                        operation="sandbox.zfs_destroy_incomplete_shared_rootfs",
                    )
                if str(mountpoint) != dataset:
                    # btrfs uses the subvolume path itself as the
                    # mountpoint; pre-creating it as a plain directory
                    # would break `btrfs subvolume create`.
                    mountpoint.mkdir(parents=True, exist_ok=True)
                self._fs.create_dataset(
                    dataset,
                    mountpoint,
                    operation="sandbox.zfs_create_shared_rootfs",
                )
                self._materialize_rootfs(mountpoint, metadata)
                self._fs.create_snapshot(
                    dataset,
                    snapshot,
                    operation="sandbox.zfs_snapshot_shared_rootfs",
                )
            except Exception:
                operation.finish(status="failed")
                raise
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        operation.finish(status="succeeded", attributes={"cache_hit": False})
        return dataset, mountpoint

    def prepare_launch(self, runtime_name: str, metadata: dict[str, object] | None = None) -> SandboxId:
        sandbox_id, md, bundle_path, rootfs_path, dataset = self._resolve_launch_request(runtime_name, metadata)
        if metadata is not None and metadata.get("sandbox_id") is None:
            metadata["sandbox_id"] = str(sandbox_id)
        shared_rootfs_key = str(md.get(_SHARED_ROOTFS_KEY_METADATA_KEY, "")).strip()
        if shared_rootfs_key:
            from integrations.sandboxes.runtime.baseline import version_shared_rootfs_key

            shared_rootfs_key = version_shared_rootfs_key(shared_rootfs_key)
            md[_SHARED_ROOTFS_KEY_METADATA_KEY] = shared_rootfs_key
            if metadata is not None:
                metadata[_SHARED_ROOTFS_KEY_METADATA_KEY] = shared_rootfs_key
        operation = start_operation(
            self._telemetry,
            "sandbox.runtime_prepare_launch",
            self._prepare_launch_attributes(
                sandbox_id=sandbox_id,
                metadata=md,
                extra={
                    "bundle_path": str(bundle_path),
                    "rootfs_path": str(rootfs_path),
                    "dataset": dataset,
                    "shared_rootfs_enabled": bool(shared_rootfs_key),
                },
            ),
        )
        if metadata is not None and bool(metadata.get(_LAUNCH_PREPARED_METADATA_KEY, False)):
            logger.info(
                "Skipping runtime launch preparation sandbox=%s bundle_path=%s dataset=%s reason=already_prepared",
                sandbox_id,
                bundle_path,
                dataset,
            )
            operation.finish(status="succeeded", attributes={"already_prepared": True})
            return sandbox_id

        logger.info(
            "Preparing runtime launch sandbox=%s bundle_path=%s rootfs_path=%s dataset=%s",
            sandbox_id,
            bundle_path,
            rootfs_path,
            dataset,
        )
        try:
            bundle_path.mkdir(parents=True, exist_ok=True)
            rootfs_path.mkdir(parents=True, exist_ok=True)
            reuse_existing_rootfs = bool(md.get(_LAUNCH_REUSE_EXISTING_ROOTFS_METADATA_KEY, False))
            if reuse_existing_rootfs and self._fs.dataset_exists(dataset):
                if metadata is not None:
                    metadata["rootfs_path"] = str(rootfs_path)
                    metadata["zfs_dataset"] = dataset
                    metadata[_LAUNCH_PREPARED_METADATA_KEY] = True
                logger.info(
                    "Prepared runtime launch sandbox=%s bundle_path=%s rootfs_path=%s dataset=%s "
                    "reason=reusing_existing_rootfs",
                    sandbox_id,
                    bundle_path,
                    rootfs_path,
                    dataset,
                )
                operation.finish(status="succeeded", attributes={"already_prepared": False, "reused_existing_rootfs": True})
                return sandbox_id
            if shared_rootfs_key:
                shared_dataset, shared_rootfs_path = self._ensure_shared_rootfs_base(
                    shared_rootfs_key,
                    persist_across_runs=bool(md.get(_SHARED_ROOTFS_PERSIST_METADATA_KEY, False)),
                    metadata=md,
                )
                self._fs.destroy_dataset(
                    dataset,
                    operation="sandbox.zfs_destroy_stale_launch_dataset",
                    sandbox_id=sandbox_id,
                )
                shared_snapshot = f"{shared_dataset}@{_SHARED_ROOTFS_SNAPSHOT_NAME}"
                self._fs.clone_shared_base(
                    shared_dataset,
                    shared_snapshot,
                    dataset,
                    rootfs_path,
                    sandbox_id=sandbox_id,
                )
                self._sync_clone_view_for_test_runner(shared_rootfs_path, rootfs_path)
            else:
                self._fs.destroy_dataset(
                    dataset,
                    operation="sandbox.zfs_destroy_stale_launch_dataset",
                    sandbox_id=sandbox_id,
                )
                self._fs.create_dataset(
                    dataset,
                    rootfs_path,
                    operation="sandbox.zfs_create",
                    sandbox_id=sandbox_id,
                    timeout_seconds=self._zfs_prepare_timeout_seconds,
                )
                self._materialize_rootfs(rootfs_path, md, sandbox_id=sandbox_id)
            self._materialize_post_clone_rootfs(
                rootfs_path,
                md,
                sandbox_id=sandbox_id,
            )
            _repair_postfix_rootfs_permissions(rootfs_path)
            if metadata is not None:
                metadata["rootfs_path"] = str(rootfs_path)
                metadata["zfs_dataset"] = dataset
                metadata[_LAUNCH_PREPARED_METADATA_KEY] = True
            logger.info(
                "Prepared runtime launch sandbox=%s bundle_path=%s rootfs_path=%s dataset=%s",
                sandbox_id,
                bundle_path,
                rootfs_path,
                dataset,
            )
        except Exception:
            operation.finish(status="failed", attributes={"already_prepared": False})
            raise
        operation.finish(status="succeeded", attributes={"already_prepared": False})
        return sandbox_id

    def launch(self, runtime_name: str, metadata: dict[str, object] | None = None) -> SandboxId:
        sandbox_id, md, bundle_path, rootfs_path, dataset = self._resolve_launch_request(runtime_name, metadata)
        working_metadata: dict[str, object] = metadata if metadata is not None else md
        if working_metadata.get("sandbox_id") is None:
            working_metadata["sandbox_id"] = str(sandbox_id)
        try:
            self.prepare_launch(runtime_name, working_metadata)
            sandbox_id, md, bundle_path, rootfs_path, dataset = self._resolve_launch_request(
                runtime_name, working_metadata
            )
            description_metadata = {
                key: value
                for key, value in md.items()
                if key
                not in {
                    _LAUNCH_PREPARED_METADATA_KEY,
                    _LAUNCH_REUSE_EXISTING_ROOTFS_METADATA_KEY,
                }
            }
            logger.info(
                "Launching prepared runtime sandbox=%s bundle_path=%s dataset=%s",
                sandbox_id,
                bundle_path,
                dataset,
            )
            self._run_command(
                [self._runtime_bin, "--root", str(self._paths.state_root), "create", "--bundle", str(bundle_path), str(sandbox_id)],
                operation="sandbox.runtime_create",
                sandbox_id=sandbox_id,
                metadata={"bundle_path": str(bundle_path)},
            )
            self._run_command(
                [self._runtime_bin, "--root", str(self._paths.state_root), "start", str(sandbox_id)],
                operation="sandbox.runtime_start",
                sandbox_id=sandbox_id,
            )
        except Exception as exc:
            cleanup_errors = self.cleanup_failed_launch(
                sandbox_id,
                bundle_path=bundle_path,
                dataset=dataset,
            )
            if cleanup_errors:
                raise SandboxCreateCleanupError(
                    str(sandbox_id),
                    exc,
                    cleanup_errors,
                    resources=(str(bundle_path), dataset),
                ) from exc
            raise

        try:
            description = SandboxDescription(
                sandbox_id=sandbox_id,
                runtime_name=runtime_name,
                status="running",
                metadata={
                    **description_metadata,
                    "bundle_path": str(bundle_path),
                    "rootfs_path": str(rootfs_path),
                    "zfs_dataset": dataset,
                },
            )
            with self._lock:
                self._items[sandbox_id] = description
            self._persist(description)
            self._register_with_host_inspector(description)
        except Exception as exc:
            # Starting runc is not the end of the create transaction. A
            # metadata-persist or inspector-registration failure must not
            # strand a running container that the caller was told failed.
            cleanup_errors = self.cleanup_failed_launch(
                sandbox_id,
                bundle_path=bundle_path,
                dataset=dataset,
            )
            if cleanup_errors:
                raise SandboxCreateCleanupError(
                    str(sandbox_id),
                    exc,
                    cleanup_errors,
                    resources=(str(bundle_path), dataset),
                ) from exc
            raise
        self._record_lifecycle_action(
            sandbox_id,
            "launch",
            metadata={"runtime_name": runtime_name, "bundle_path": str(bundle_path)},
        )
        logger.info(
            "Launched runtime sandbox=%s bundle_path=%s rootfs_path=%s dataset=%s",
            sandbox_id,
            bundle_path,
            rootfs_path,
            dataset,
        )
        return sandbox_id

    def cleanup_failed_launch(
        self,
        sandbox_id: SandboxId,
        *,
        bundle_path: Path | None = None,
        dataset: str | None = None,
    ) -> tuple[str, ...]:
        """Best-effort, complete cleanup for a failed create transaction."""

        sandbox_id = SandboxId(str(sandbox_id))
        errors: list[str] = []
        resolved_bundle = bundle_path or self.bundle_path_for(sandbox_id)
        try:
            self.delete_runtime(sandbox_id, force=True, ignore_missing=True)
        except Exception as exc:
            errors.append(f"runtime state: {exc}")
        try:
            resolved_dataset = dataset or self.dataset_name_for(sandbox_id)
            self._fs.destroy_filesystem_dataset(sandbox_id, resolved_dataset)
        except Exception as exc:
            errors.append(
                f"filesystem dataset {dataset or self.dataset_name_for(sandbox_id)}: {exc}"
            )
        metadata_path = self._metadata_path(sandbox_id)
        try:
            metadata_path.unlink()
        except FileNotFoundError:
            pass
        except Exception as exc:
            errors.append(f"runtime metadata {metadata_path}: {exc}")
        with self._lock:
            self._items.pop(sandbox_id, None)
        if self._host_inspector_client is not None:
            try:
                self._host_inspector_client.unregister_sandbox(sandbox_id)
            except Exception as exc:
                errors.append(f"host inspector registration: {exc}")
        try:
            validated_bundle = self._validate_bundle_path(
                resolved_bundle, allow_symlink=True
            )
            if validated_bundle.is_symlink():
                validated_bundle.unlink()
            elif validated_bundle.is_dir():
                shutil.rmtree(validated_bundle)
            elif validated_bundle.exists():
                validated_bundle.unlink()
        except Exception as exc:
            errors.append(f"bundle {resolved_bundle}: {exc}")
        return tuple(errors)

    # Graceful-stop escalation: `stop` sends SIGTERM, then escalates to SIGKILL
    # if the container is still running after the grace window. Sandboxes
    # launched with `/.crab-init` handle SIGTERM explicitly and exit in
    # milliseconds; legacy bundles using `sleep infinity` as PID 1 ignore
    # default-action SIGTERM in a PID namespace and fall through to SIGKILL
    # after `_STOP_GRACE_S` (docker-stop uses the same TERM-then-KILL pattern).
    _STOP_GRACE_S = 2.0
    _STOP_POLL_INTERVAL_S = 0.1

    def stop(self, sandbox_id: SandboxId) -> None:
        with self._guest_agents.quiesce_scope(sandbox_id):
            self._invalidate_cgroup_path_cache(sandbox_id)
            description = self.describe(sandbox_id)
            self._run_command(
                [self._runtime_bin, "--root", str(self._paths.state_root), "kill", str(sandbox_id), "TERM"],
                operation="sandbox.runtime_kill",
                sandbox_id=sandbox_id,
            )
            if not self._wait_for_stopped(sandbox_id, self._STOP_GRACE_S):
                self._run_command(
                    [self._runtime_bin, "--root", str(self._paths.state_root), "kill", str(sandbox_id), "KILL"],
                    operation="sandbox.runtime_kill_force",
                    sandbox_id=sandbox_id,
                    check=False,
                )
            self._update_description(replace(description, status="stopped"))

    def _wait_for_stopped(self, sandbox_id: SandboxId, timeout_s: float) -> bool:
        """Poll until the container reports a terminal state, or the grace
        window elapses. Returns True when the container is stopped/exited."""
        deadline = time.monotonic() + max(float(timeout_s), 0.0)
        while True:
            state = self.inspect_runtime(sandbox_id)
            if state.status.lower() in ("stopped", "exited", "missing"):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(self._STOP_POLL_INTERVAL_S)

    def pause(self, sandbox_id: SandboxId) -> None:
        with self._guest_agents.quiesce_scope(sandbox_id):
            description = self.describe(sandbox_id)
            try:
                self._run_command(
                    [self._runtime_bin, "--root", str(self._paths.state_root), "pause", str(sandbox_id)],
                    operation="sandbox.runtime_pause",
                    sandbox_id=sandbox_id,
                    expected_error_substrings=("container not running", "container does not exist"),
                )
            except RuntimeError as exc:
                if "container not running" in str(exc) or "container does not exist" in str(exc):
                    self.sync_runtime_state(sandbox_id, is_running=False)
                    raise
                self._defensive_resume(sandbox_id)
                raise
            self._update_description(replace(description, status="paused"))

    def resume(self, sandbox_id: SandboxId) -> None:
        description = self.describe(sandbox_id)
        try:
            self._run_command(
                [self._runtime_bin, "--root", str(self._paths.state_root), "resume", str(sandbox_id)],
                operation="sandbox.runtime_resume",
                sandbox_id=sandbox_id,
                expected_error_substrings=(
                    "container not paused",
                    "container not running",
                    "container does not exist",
                ),
            )
        except RuntimeError as exc:
            if any(
                fragment in str(exc)
                for fragment in ("container not paused", "container not running", "container does not exist")
            ):
                runtime_state = self.inspect_runtime(sandbox_id)
                if runtime_state.status.lower() == "running":
                    self._update_description(replace(description, status="running"))
                    return
                if runtime_state.status.lower() in {"paused", "created"}:
                    raise
                self.sync_runtime_state(sandbox_id, is_running=False)
                return
            raise
        self._update_description(replace(description, status="running"))

    def start(self, sandbox_id: SandboxId) -> None:
        """Re-launch a stopped sandbox from its existing bundle/rootfs.

        The bundle (config.json) and ZFS filesystem dataset persist across
        ``stop``; this clears the stale runc container state and re-runs
        ``runc create`` + ``runc start`` against the same bundle. The sandbox
        boots with the same filesystem but a fresh process tree (analogous to
        ``docker start`` on a stopped container). Process state from before the
        stop is gone — use checkpoint/restore to preserve it."""
        self._invalidate_cgroup_path_cache(sandbox_id)
        description = self.describe(sandbox_id)
        bundle_path = self.bundle_path_for(sandbox_id)
        self.delete_runtime(sandbox_id, force=True, ignore_missing=True)
        self._run_command(
            [self._runtime_bin, "--root", str(self._paths.state_root), "create", "--bundle", str(bundle_path), str(sandbox_id)],
            operation="sandbox.runtime_create",
            sandbox_id=sandbox_id,
            metadata={"bundle_path": str(bundle_path)},
        )
        try:
            self._run_command(
                [self._runtime_bin, "--root", str(self._paths.state_root), "start", str(sandbox_id)],
                operation="sandbox.runtime_start",
                sandbox_id=sandbox_id,
            )
        except Exception:
            try:
                self.delete_runtime(sandbox_id, force=True, ignore_missing=True)
            except Exception:
                logger.exception("Failed to clean up sandbox %s after start failure", sandbox_id)
            raise
        started = replace(description, status="running")
        with self._lock:
            self._items[sandbox_id] = started
        self._persist(started)
        self._register_with_host_inspector(started)
        self._record_lifecycle_action(
            sandbox_id,
            "start",
            metadata={"bundle_path": str(bundle_path)},
        )

    def restart(self, sandbox_id: SandboxId) -> None:
        """Stop then start the sandbox. Thaws a paused sandbox first so the
        stop signal can be delivered; the stop is tolerated when the sandbox is
        already stopped (start's forced delete_runtime clears any remainder)."""
        self.resume(sandbox_id)
        try:
            self.stop(sandbox_id)
        except RuntimeError:
            logger.debug("restart: stop raised (likely already stopped); proceeding to start sandbox=%s", sandbox_id)
        self.start(sandbox_id)

    _DEFENSIVE_RESUME_RETRY_DELAYS_S = (0.0, 5.0)
    _DEFENSIVE_RESUME_BENIGN_ERRORS = (
        "container not paused",
        "container not running",
        "container does not exist",
    )

    def _defensive_resume(self, sandbox_id: SandboxId) -> None:
        """Best-effort thaw after a `runc pause` failure.

        Calls `runc resume` up to len(_DEFENSIVE_RESUME_RETRY_DELAYS_S) times.
        First attempt is immediate. If it fails because runc's freezer-poll
        timed out (the cgroup.freeze=0 write itself succeeded — only the
        kernel's THAWED ack was slow), the kernel finishes thawing on its
        own within a few seconds; the next attempt's poll completes
        immediately AND updates runc's state.json to "running". Without
        this second pass, state.json stays "paused" and every subsequent
        `runc exec` is rejected, leaving the sandbox unrecoverable until
        the agent's 300s restore wait runs out.

        Final-attempt failure is logged but not raised — the caller is
        already propagating the original pause exception with its own
        retry/abort policy.
        """
        last_attempt = len(self._DEFENSIVE_RESUME_RETRY_DELAYS_S) - 1
        for attempt, delay in enumerate(self._DEFENSIVE_RESUME_RETRY_DELAYS_S):
            if delay > 0:
                time.sleep(delay)
            try:
                self._run_command(
                    [self._runtime_bin, "--root", str(self._paths.state_root), "resume", str(sandbox_id)],
                    operation="sandbox.runtime_pause_recover_resume",
                    sandbox_id=sandbox_id,
                    expected_error_substrings=self._DEFENSIVE_RESUME_BENIGN_ERRORS,
                )
                return
            except Exception:
                if attempt < last_attempt:
                    logger.warning(
                        "Defensive resume attempt %d failed sandbox=%s; retrying in %.1fs",
                        attempt + 1,
                        sandbox_id,
                        self._DEFENSIVE_RESUME_RETRY_DELAYS_S[attempt + 1],
                    )
                    continue
                logger.exception(
                    "Defensive resume after pause failure also failed sandbox=%s after %d attempts",
                    sandbox_id,
                    attempt + 1,
                )
                return

    def sync_runtime_state(self, sandbox_id: SandboxId, *, is_running: bool) -> None:
        description = self.describe(sandbox_id)
        self._update_description(replace(description, status="running" if is_running else "stopped"))

    def adopt_sandbox_description(
        self,
        sandbox_id: SandboxId,
        *,
        runtime_name: str,
        status: str,
        metadata: dict[str, object],
    ) -> None:
        description = SandboxDescription(
            sandbox_id=sandbox_id,
            runtime_name=runtime_name,
            status=status,
            metadata=dict(metadata),
        )
        with self._lock:
            self._items[sandbox_id] = description
        self._persist(description)

    def prepare_for_restore(self, sandbox_id: SandboxId) -> None:
        self._guest_agents.quiesce(sandbox_id, clear_unsupported=True)
        self._invalidate_cgroup_path_cache(sandbox_id)
        self.delete_runtime(sandbox_id, force=True, ignore_missing=True)

    def mark_restored(self, sandbox_id: SandboxId) -> None:
        self._invalidate_cgroup_path_cache(sandbox_id)
        description = self.describe(sandbox_id)
        updated = replace(description, status="running")
        self._update_description(updated)
        self._register_with_host_inspector(updated)

    def delete(self, sandbox_id: SandboxId) -> None:
        self._guest_agents.quiesce(sandbox_id, clear_unsupported=True)
        self._invalidate_cgroup_path_cache(sandbox_id)
        self.delete_runtime(sandbox_id, force=True, ignore_missing=True)
        self.destroy_filesystem_dataset(sandbox_id)
        metadata_path = self._metadata_path(sandbox_id)
        if metadata_path.exists():
            metadata_path.unlink()
        with self._lock:
            self._items.pop(sandbox_id, None)
        if self._host_inspector_client is not None:
            try:
                self._host_inspector_client.unregister_sandbox(sandbox_id)
            except Exception:
                logger.exception("Failed to unregister sandbox %s from host inspector", sandbox_id)

    def update_network_metadata(
        self,
        sandbox_id: SandboxId,
        *,
        guest_ip: str,
        network_namespace_path: str,
    ) -> None:
        """Re-point an already-launched sandbox's network metadata.

        Launch metadata is written once by the SDK from the sandbox's network
        lease and is otherwise immutable. Promotion breaks that assumption:
        the source identity adopts the fork's lease, so the address recorded
        at launch becomes dead. Two readers depend on it — the engine's
        interceptor attribution fallback and `Sandbox.get_host` — so the
        metadata is part of the identity swap, not cosmetic.

        Missing sandboxes are ignored: the caller is mid-swap and a sandbox
        without a description has no metadata to correct.
        """
        with self._lock:
            description = self._items.get(sandbox_id)
        if description is None:
            return
        new_metadata = dict(description.metadata)
        new_metadata["guest_ip"] = guest_ip
        new_metadata["network_namespace_path"] = network_namespace_path
        new_metadata["network_mode"] = "isolated"
        self._update_description(replace(description, metadata=new_metadata))

    def clear_network_metadata(self, sandbox_id: SandboxId) -> None:
        """Clear isolated network metadata after a sandbox's lease is released."""
        with self._lock:
            description = self._items.get(sandbox_id)
        if description is None:
            return
        new_metadata = dict(description.metadata)
        new_metadata.pop("guest_ip", None)
        new_metadata.pop("network_namespace_path", None)
        new_metadata["network_mode"] = "host"
        self._update_description(replace(description, metadata=new_metadata))

    def update_host_inspector_filters(
        self,
        sandbox_id: SandboxId,
        *,
        ignore_process_rules: list[dict[str, object]] | None = None,
        ignored_path_prefixes: list[str] | None = None,
    ) -> None:
        """Update the merged ignore filters for an already-launched sandbox.

        The new values become the authoritative list on the SandboxDescription
        (so a subsequent restore picks them up via `_register_with_host_inspector`)
        and are also pushed to the live host inspector daemon via
        `/update_filters`, which updates the daemon's record in place without
        resetting baseline pids or accumulated dirty state.
        """
        with self._lock:
            description = self._items.get(sandbox_id)
        if description is None:
            raise KeyError(sandbox_id)
        rules = (
            None
            if ignore_process_rules is None
            else [dict(rule) for rule in ignore_process_rules]
        )
        prefixes = (
            None
            if ignored_path_prefixes is None
            else [str(item) for item in ignored_path_prefixes]
        )
        new_metadata = dict(description.metadata)
        if rules is not None:
            new_metadata["host_inspector_ignore_process_rules"] = rules
        if prefixes is not None:
            new_metadata["host_inspector_ignored_path_prefixes"] = prefixes
        self._update_description(replace(description, metadata=new_metadata))
        if self._host_inspector_client is None:
            return
        # Layer runtime defaults (e.g. `criu`) on top of the updated persisted
        # metadata (not only the incoming partial argument) so partial updates
        # (prefixes-only or rules-only) never drop live init rules or prefixes.
        merged_rules: list[dict[str, object]] = [
            dict(rule) for rule in _RUNTIME_DEFAULT_IGNORE_PROCESS_RULES
        ]
        effective_rules = new_metadata.get("host_inspector_ignore_process_rules")
        if isinstance(effective_rules, list):
            merged_rules.extend(
                dict(rule) for rule in effective_rules if isinstance(rule, dict)
            )
        merged_prefixes = self._sandbox_ignored_path_prefixes(sandbox_id)
        effective_prefixes = new_metadata.get("host_inspector_ignored_path_prefixes")
        if isinstance(effective_prefixes, list):
            for item in effective_prefixes:
                if isinstance(item, str) and item and item not in merged_prefixes:
                    merged_prefixes.append(item)
        try:
            self._host_inspector_client.update_filters(
                sandbox_id,
                ignore_process_rules=merged_rules,
                ignored_path_prefixes=merged_prefixes,
            )
        except Exception:
            logger.exception(
                "Failed to update host-inspector filters for sandbox %s", sandbox_id
            )

    def describe(self, sandbox_id: SandboxId) -> SandboxDescription:
        with self._lock:
            current = self._items.get(sandbox_id)
        if current is not None:
            return current
        path = self._metadata_path(sandbox_id)
        if not path.exists():
            raise KeyError(sandbox_id)
        raw = json.loads(path.read_text(encoding="utf-8"))
        description = SandboxDescription(
            sandbox_id=sandbox_id,
            runtime_name=str(raw["runtime_name"]),
            status=str(raw["status"]),
            metadata=dict(raw.get("metadata", {})),
        )
        with self._lock:
            self._items[sandbox_id] = description
        return description

    def write_bundle_spec(self, bundle_dir: Path) -> None:
        validated_bundle = self._validate_bundle_path(
            Path(bundle_dir), allow_symlink=False
        )
        if not validated_bundle.is_dir():
            raise ValueError(f"bundle directory does not exist: {bundle_dir}")
        config_path = validated_bundle / "config.json"
        if config_path.is_symlink():
            raise ValueError(f"bundle config.json must not be a symlink: {config_path}")
        self._run_command(
            [self._runtime_bin, "spec"],
            operation="sandbox.bundle_spec",
            cwd=validated_bundle,
            metadata={"bundle_dir": str(validated_bundle)},
        )

    def inspect_runtime(self, sandbox_id: SandboxId) -> SandboxRuntimeState:
        description = self._try_describe(sandbox_id)
        result = self._run_command(
            [self._runtime_bin, "--root", str(self._paths.state_root), "state", str(sandbox_id)],
            operation="sandbox.runtime_state",
            sandbox_id=sandbox_id,
            check=False,
        )
        if result.returncode != 0:
            return SandboxRuntimeState(
                sandbox_id=sandbox_id,
                runtime_name=self.name,
                status="missing",
                pid=None,
                bundle_path=None if description is None else str(description.metadata.get("bundle_path", "")) or None,
                metadata={
                    "stdout": result.stdout.strip(),
                    "stderr": result.stderr.strip(),
                    "returncode": result.returncode,
                },
            )
        try:
            payload = json.loads(result.stdout or "{}")
        except json.JSONDecodeError:
            payload = {}
        pid = int(payload.get("pid", 0) or 0)
        return SandboxRuntimeState(
            sandbox_id=sandbox_id,
            runtime_name=self.name,
            status=str(payload.get("status", "unknown")),
            pid=pid if pid > 0 else None,
            bundle_path=None if description is None else str(description.metadata.get("bundle_path", "")) or None,
            metadata={"payload": payload, "stdout": result.stdout.strip(), "stderr": result.stderr.strip()},
        )

    def _prepare_exec_scope(
        self,
        sandbox_id: SandboxId,
        *,
        timeout_s: float | None,
    ) -> _ExecScope:
        token = uuid.uuid4().hex
        exec_state_dir = self.bundle_path_for(sandbox_id) / ".crab-exec"
        exec_state_dir.mkdir(parents=True, exist_ok=True)
        pid_file = exec_state_dir / f"{token}.pid"

        # A dedicated child cgroup is required for a hard timeout boundary,
        # but it also changes bpf_get_current_cgroup_id(): ordinary exec
        # filesystem events would no longer be attributed to the sandbox's
        # registered parent cgroup.  Keep untimed execs in the parent and use
        # the pid-file process-tree fallback for exceptional cancellation.
        if timeout_s is None:
            return _ExecScope(token=token, pid_file=pid_file)

        cgroup_root = Path("/sys/fs/cgroup")
        cgroup_v2 = (cgroup_root / "cgroup.controllers").is_file()
        parent = self._container_cgroup_path(sandbox_id) if cgroup_v2 else None
        require_cgroup = timeout_s is not None and isinstance(
            self._runner, SubprocessCommandRunner
        )
        if parent is None:
            if require_cgroup:
                raise SandboxExecCleanupError(
                    "cannot enforce sandbox exec timeout: the container cgroup could not be resolved",
                    cmd=(self._runtime_bin, "exec", str(sandbox_id)),
                    timeout=timeout_s,
                )
            return _ExecScope(token=token, pid_file=pid_file)

        cgroup_name = f"exec-{token}"
        cgroup_path = parent / cgroup_name
        try:
            cgroup_path.mkdir(mode=0o755)
        except OSError as exc:
            if require_cgroup:
                raise SandboxExecCleanupError(
                    f"cannot create isolated exec cgroup {cgroup_path}: {exc}",
                    cmd=(self._runtime_bin, "exec", str(sandbox_id)),
                    timeout=timeout_s,
                    cgroup_path=str(cgroup_path),
                ) from exc
            logger.debug(
                "Per-exec cgroup unavailable for sandbox=%s path=%s",
                sandbox_id,
                cgroup_path,
                exc_info=True,
            )
            return _ExecScope(token=token, pid_file=pid_file)
        return _ExecScope(
            token=token,
            pid_file=pid_file,
            cgroup_name=cgroup_name,
            cgroup_path=cgroup_path,
            parent_cgroup_path=parent,
        )

    def _invalidate_cgroup_path_cache(self, sandbox_id: SandboxId) -> None:
        with self._cgroup_path_cache_lock:
            self._cgroup_path_cache.pop(sandbox_id, None)
            self._cgroup_path_cache_gen[sandbox_id] = (
                self._cgroup_path_cache_gen.get(sandbox_id, 0) + 1
            )

    def _container_cgroup_path(self, sandbox_id: SandboxId) -> Path | None:
        with self._cgroup_path_cache_lock:
            gen = self._cgroup_path_cache_gen.get(sandbox_id, 0)
            cached = self._cgroup_path_cache.get(sandbox_id)
        if cached is not None and cached.is_dir():
            return cached
        cgroup_root = Path("/sys/fs/cgroup")
        config_path = self.bundle_path_for(sandbox_id) / "config.json"
        try:
            payload = json.loads(config_path.read_text(encoding="utf-8"))
            cgroups_path = (payload.get("linux") or {}).get("cgroupsPath")
        except (FileNotFoundError, json.JSONDecodeError, AttributeError):
            cgroups_path = None
        if isinstance(cgroups_path, str) and cgroups_path and ":" not in cgroups_path:
            candidate = cgroup_root / cgroups_path.lstrip("/")
            if candidate.is_dir():
                with self._cgroup_path_cache_lock:
                    if self._cgroup_path_cache_gen.get(sandbox_id, 0) == gen:
                        self._cgroup_path_cache[sandbox_id] = candidate
                return candidate

        # A systemd-style cgroupsPath is not a literal filesystem path.  The
        # live init PID is authoritative for both that form and any runtime
        # normalization performed by runc.
        try:
            state = self.inspect_runtime(sandbox_id)
            init_pid = state.pid
        except Exception:
            init_pid = None
        if init_pid is None:
            return None
        try:
            for line in Path(f"/proc/{init_pid}/cgroup").read_text(
                encoding="utf-8"
            ).splitlines():
                fields = line.split(":", 2)
                if len(fields) == 3 and fields[0] == "0":
                    candidate = cgroup_root / fields[2].lstrip("/")
                    if candidate.is_dir():
                        with self._cgroup_path_cache_lock:
                            if self._cgroup_path_cache_gen.get(sandbox_id, 0) == gen:
                                self._cgroup_path_cache[sandbox_id] = candidate
                        return candidate
        except OSError:
            return None
        return None

    @staticmethod
    def _exec_scope_payload_pid(scope: _ExecScope) -> int | None:
        try:
            value = int(scope.pid_file.read_text(encoding="utf-8").strip())
        except (FileNotFoundError, OSError, ValueError):
            return None
        return value if value > 0 else None

    @staticmethod
    def _cgroup_pids(cgroup_path: Path | None) -> list[int]:
        if cgroup_path is None:
            return []
        try:
            raw = (cgroup_path / "cgroup.procs").read_text(encoding="utf-8")
        except (FileNotFoundError, OSError):
            return []
        pids: list[int] = []
        for item in raw.split():
            try:
                pid = int(item)
            except ValueError:
                continue
            if pid > 0:
                pids.append(pid)
        return pids

    @classmethod
    def _wait_cgroup_empty(cls, cgroup_path: Path | None, timeout_s: float) -> bool:
        if cgroup_path is None or not cgroup_path.exists():
            return True
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            if not cls._cgroup_pids(cgroup_path):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)

    @staticmethod
    def _signal_pids(pids: list[int], sig: int) -> None:
        for pid in pids:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                continue

    @staticmethod
    def _pid_proc_state(pid: int) -> str | None:
        proc_dir = Path(f"/proc/{pid}")
        if not proc_dir.exists():
            return None
        try:
            raw = (proc_dir / "stat").read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return None
        except OSError:
            return "?"
        rparen = raw.rfind(")")
        if rparen < 0:
            return "?"
        rest = raw[rparen + 1 :].lstrip()
        return rest[0] if rest else "?"

    @classmethod
    def _wait_pids_gone(cls, pids: set[int], timeout_s: float) -> list[int]:
        """Wait for live non-zombie process-table entries to disappear.

        Once `cgroup.procs` is empty, any descendant reparented to a legacy
        non-reaping container PID 1 (such as `sleep infinity`, when `/.crab-init`
        is unavailable) can remain in `/proc/<pid>` in state `Z` until container
        teardown because that PID 1 does not reap children. Dead `Z` entries
        hold no execution threads or open descriptors and must not turn a
        completed exec timeout into a cleanup failure.
        """

        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            remaining = [
                pid
                for pid in pids
                if (state := cls._pid_proc_state(pid)) is not None and state != "Z"
            ]
            if not remaining or time.monotonic() >= deadline:
                return remaining
            time.sleep(0.02)

    @classmethod
    def _descendant_pids(cls, root_pid: int) -> list[int]:
        pending = [root_pid]
        seen: set[int] = set()
        while pending:
            pid = pending.pop()
            if pid <= 0 or pid in seen:
                continue
            seen.add(pid)
            task_root = Path(f"/proc/{pid}/task")
            try:
                task_dirs = list(task_root.iterdir())
            except (FileNotFoundError, PermissionError, OSError):
                continue
            for task_dir in task_dirs:
                try:
                    children = (task_dir / "children").read_text(
                        encoding="utf-8"
                    )
                except (FileNotFoundError, PermissionError, OSError):
                    continue
                for raw_child in children.split():
                    try:
                        pending.append(int(raw_child))
                    except ValueError:
                        continue
        return list(seen)

    def _terminate_exec_payload(self, scope: _ExecScope, *, grace_s: float = 2.0) -> None:
        if scope.cgroup_path is not None:
            payload_pid = self._exec_scope_payload_pid(scope)
            observed_pids = set(self._cgroup_pids(scope.cgroup_path))

            # Terminate descendants before the payload root. For the common
            # `sh -c 'child & wait'` shape this lets the waiting shell reap
            # its child and exit naturally, avoiding transient zombies even on
            # legacy `sleep infinity` bundles where PID 1 does not reap.
            child_deadline = time.monotonic() + min(0.25, max(0.0, grace_s))
            while True:
                current = self._cgroup_pids(scope.cgroup_path)
                observed_pids.update(current)
                children = [pid for pid in current if pid != payload_pid]
                if not children or time.monotonic() >= child_deadline:
                    break
                self._signal_pids(children, signal.SIGTERM)
                time.sleep(0.02)

            child_kill_deadline = time.monotonic() + min(
                0.25, max(0.0, grace_s)
            )
            while True:
                current = self._cgroup_pids(scope.cgroup_path)
                observed_pids.update(current)
                children = [pid for pid in current if pid != payload_pid]
                if not children or time.monotonic() >= child_kill_deadline:
                    break
                self._signal_pids(children, signal.SIGKILL)
                time.sleep(0.02)

            # Give a waiting root a moment to observe SIGCHLD, reap, and
            # finish before signaling whatever remains.
            if not self._wait_cgroup_empty(
                scope.cgroup_path, min(0.10, max(0.0, grace_s))
            ):
                current = self._cgroup_pids(scope.cgroup_path)
                observed_pids.update(current)
                self._signal_pids(current, signal.SIGTERM)

            if not self._wait_cgroup_empty(scope.cgroup_path, min(0.25, grace_s)):
                kill_file = scope.cgroup_path / "cgroup.kill"
                try:
                    kill_file.write_text("1", encoding="ascii")
                except (FileNotFoundError, OSError):
                    # Older cgroup-v2 kernels may lack cgroup.kill. Re-scan
                    # until empty so processes that forked after SIGTERM are
                    # included in the SIGKILL pass.
                    deadline = time.monotonic() + max(0.0, grace_s)
                    while self._cgroup_pids(scope.cgroup_path):
                        self._signal_pids(
                            self._cgroup_pids(scope.cgroup_path), signal.SIGKILL
                        )
                        if time.monotonic() >= deadline:
                            break
                        time.sleep(0.02)
            if not self._wait_cgroup_empty(scope.cgroup_path, grace_s):
                raise RuntimeError(
                    f"exec cgroup remained populated: {scope.cgroup_path} "
                    f"pids={self._cgroup_pids(scope.cgroup_path)}"
                )
            remaining_process_entries = self._wait_pids_gone(
                observed_pids, grace_s
            )
            if remaining_process_entries:
                raise RuntimeError(
                    "exec descendants remained in the process table after "
                    f"cgroup drain: pids={remaining_process_entries}"
                )
            return

        # Non-production fallback for runtimes without cgroup v2. Production
        # timeout calls refuse to launch without a dedicated cgroup above.
        payload_pid = self._exec_scope_payload_pid(scope)
        if payload_pid is None:
            raise RuntimeError("runc did not publish the exec payload PID")
        descendants = self._descendant_pids(payload_pid)
        self._signal_pids(list(reversed(descendants)), signal.SIGTERM)
        deadline = time.monotonic() + min(0.25, max(0.0, grace_s))
        while time.monotonic() < deadline and self._descendant_pids(payload_pid):
            time.sleep(0.02)
        descendants = self._descendant_pids(payload_pid)
        self._signal_pids(list(reversed(descendants)), signal.SIGKILL)
        deadline = time.monotonic() + max(0.0, grace_s)
        while time.monotonic() < deadline:
            if not self._descendant_pids(payload_pid):
                return
            time.sleep(0.02)
        if self._descendant_pids(payload_pid):
            raise RuntimeError(
                f"exec payload tree remained alive: root_pid={payload_pid}"
            )

    def _release_successful_exec_scope(self, scope: _ExecScope) -> None:
        """Move intentionally detached descendants to the container cgroup."""

        try:
            if scope.cgroup_path is not None and scope.parent_cgroup_path is not None:
                deadline = time.monotonic() + 1.0
                while True:
                    pids = self._cgroup_pids(scope.cgroup_path)
                    if not pids:
                        break
                    for pid in pids:
                        try:
                            (scope.parent_cgroup_path / "cgroup.procs").write_text(
                                str(pid), encoding="ascii"
                            )
                        except ProcessLookupError:
                            continue
                        except OSError:
                            logger.warning(
                                "Failed to migrate detached exec descendant sandbox_cgroup=%s "
                                "exec_cgroup=%s pid=%d",
                                scope.parent_cgroup_path,
                                scope.cgroup_path,
                                pid,
                                exc_info=True,
                            )
                            return
                    if time.monotonic() >= deadline:
                        logger.warning(
                            "Detached exec descendants kept transient cgroup=%s pids=%s",
                            scope.cgroup_path,
                            self._cgroup_pids(scope.cgroup_path),
                        )
                        return
                    time.sleep(0.01)
        finally:
            self._remove_exec_scope_artifacts(scope)

    def _mark_isolated_exec_filesystem_changed(
        self,
        sandbox_id: SandboxId,
        scope: _ExecScope,
    ) -> None:
        """Prevent a child-cgroup exec from producing a false-clean signal."""

        if scope.cgroup_path is None or self._host_inspector_client is None:
            return
        try:
            self._host_inspector_client.mark_filesystem_changed(
                sandbox_id,
                reason="timeout-isolated exec used an unregistered child cgroup",
            )
        except Exception:
            # Inspector integration is advisory for execution.  Keep the
            # command result intact, but make the loss of conservative dirty
            # tracking operationally visible.
            logger.warning(
                "Failed to invalidate host-inspector filesystem baseline "
                "after isolated exec sandbox=%s cgroup=%s",
                sandbox_id,
                scope.cgroup_path,
                exc_info=True,
            )

    @staticmethod
    def _remove_exec_scope_artifacts(scope: _ExecScope) -> None:
        try:
            scope.pid_file.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            logger.debug("Failed to remove exec pid file %s", scope.pid_file, exc_info=True)
        if scope.cgroup_path is not None:
            try:
                scope.cgroup_path.rmdir()
            except FileNotFoundError:
                pass
            except OSError:
                # A successful detached command may still be racing through
                # migration. Leaving an empty named cgroup is safer than
                # killing a user-requested background process.
                logger.debug(
                    "Failed to remove exec cgroup %s",
                    scope.cgroup_path,
                    exc_info=True,
                )
        # Keep `.crab-exec/` for the lifetime of the bundle so concurrent `runc exec`
        # `--pid-file` opens never race `rmdir()`.

    def _detect_open_stdio_background_descendants(
        self,
        scope: _ExecScope,
        *,
        sandbox_id: SandboxId,
        argv: list[str],
    ) -> str | None:
        """Detect when an attached exec timed out after the foreground command
        root exited while background descendants remained alive in the exec
        cgroup (likely keeping inherited stdout/stderr pipes open).

        Must be called BEFORE `_abort_exec_process` kills the exec cgroup so
        live surviving descendants are still observable. Strictly best-effort
        so diagnostic collection can never delay or fail cleanup. Standard
        POSIX pipe-EOF semantics are preserved."""
        _ = argv
        if scope.cgroup_path is None:
            return None
        try:
            payload_pid = self._exec_scope_payload_pid(scope)
            if payload_pid is None:
                return None
            cgroup_pids = self._cgroup_pids(scope.cgroup_path)
            if not cgroup_pids:
                return None
            payload_state = self._pid_proc_state(payload_pid)
            payload_exited = (
                payload_state is None
                or payload_state == "Z"
                or payload_pid not in cgroup_pids
            )
            if not payload_exited:
                return None
            surviving_descendants = [
                pid
                for pid in cgroup_pids
                if pid != payload_pid and self._pid_proc_state(pid) not in (None, "Z")
            ]
            if not surviving_descendants:
                return None
        except Exception:
            return None
        hint = (
            "foreground command exited, but surviving background descendant process(es) "
            f"(pids={surviving_descendants}) remained in the exec cgroup and are likely "
            "keeping stdout/stderr pipes open; redirect background daemon stdio "
            "(e.g. '>/dev/null 2>&1 </dev/null &')"
        )
        logger.warning(
            "Exec timed out after foreground root exited with surviving descendants "
            "sandbox=%s payload_pid=%s surviving_descendants=%s; %s",
            sandbox_id,
            payload_pid,
            surviving_descendants,
            hint,
        )
        return hint

    def _abort_exec_process(
        self,
        proc: subprocess.Popen,
        scope: _ExecScope,
        *,
        command: list[str],
        timeout_s: float | None,
    ) -> tuple[object, object, SandboxExecCleanupError | None]:
        cleanup_failure: Exception | None = None
        try:
            self._terminate_exec_payload(scope)
        except Exception as exc:
            cleanup_failure = exc

        try:
            stdout, stderr = proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            try:
                proc.terminate()
                stdout, stderr = proc.communicate(timeout=0.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    stdout, stderr = proc.communicate(timeout=1.0)
                except subprocess.TimeoutExpired:
                    stdout, stderr = None, None
                    for pipe in (proc.stdout, proc.stderr, proc.stdin):
                        if pipe is not None:
                            try:
                                pipe.close()
                            except OSError:
                                pass
                    try:
                        proc.wait(timeout=1.0)
                    except Exception as exc:
                        cleanup_failure = cleanup_failure or exc
            except Exception as exc:
                stdout, stderr = None, None
                cleanup_failure = cleanup_failure or exc
        except Exception as exc:
            stdout, stderr = None, None
            cleanup_failure = cleanup_failure or exc

        if scope.cgroup_path is not None and not self._wait_cgroup_empty(
            scope.cgroup_path, 0.5
        ):
            cleanup_failure = cleanup_failure or RuntimeError(
                f"exec cgroup remained populated: {scope.cgroup_path} "
                f"pids={self._cgroup_pids(scope.cgroup_path)}"
            )
        payload_pid = self._exec_scope_payload_pid(scope)
        self._remove_exec_scope_artifacts(scope)
        if cleanup_failure is None:
            return stdout, stderr, None
        return (
            stdout,
            stderr,
            SandboxExecCleanupError(
                f"sandbox exec timed out but payload cleanup failed: {cleanup_failure}",
                cmd=command,
                timeout=timeout_s,
                stdout=self._output_text(stdout),
                stderr=self._output_text(stderr),
                payload_pid=payload_pid,
                cgroup_path=None if scope.cgroup_path is None else str(scope.cgroup_path),
            ),
        )

    @staticmethod
    def _output_text(value: object) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value)

    def _register_active_exec(
        self,
        sandbox_id: SandboxId,
        proc: subprocess.Popen,
        scope: _ExecScope,
    ) -> None:
        with self._active_execs_lock:
            self._active_execs.setdefault(sandbox_id, {})[proc] = scope

    def _unregister_active_exec(
        self,
        sandbox_id: SandboxId,
        proc: subprocess.Popen,
    ) -> None:
        with self._active_execs_lock:
            bucket = self._active_execs.get(sandbox_id)
            if bucket is not None:
                bucket.pop(proc, None)
                if not bucket:
                    self._active_execs.pop(sandbox_id, None)

    def _ensure_exec_rw_cgroup(
        self,
        sandbox_id: SandboxId,
        scope: _ExecScope,
    ) -> tuple[_ExecScope, bool]:
        """Ensure an isolated per-exec child cgroup exists for eBPF RW tracking.

        Returns ``(updated_scope, created_for_rw)``. When ``scope`` already has
        a child cgroup (created because ``timeout_s`` was provided), reuses it.
        Falls back gracefully without error if cgroup v2 is unavailable.
        """
        if scope.cgroup_path is not None:
            return scope, False
        cgroup_root = Path("/sys/fs/cgroup")
        if not (cgroup_root / "cgroup.controllers").is_file():
            return scope, False
        parent = self._container_cgroup_path(sandbox_id)
        if parent is None:
            return scope, False
        cgroup_name = f"exec-{scope.token}"
        cgroup_path = parent / cgroup_name
        try:
            cgroup_path.mkdir(mode=0o755)
        except OSError:
            logger.debug(
                "Per-exec RW cgroup unavailable for sandbox=%s path=%s",
                sandbox_id,
                cgroup_path,
                exc_info=True,
            )
            return scope, False
        return (
            replace(
                scope,
                cgroup_name=cgroup_name,
                cgroup_path=cgroup_path,
                parent_cgroup_path=parent,
            ),
            True,
        )

    def _resolve_exec_rw_devices(
        self,
        sandbox_id: SandboxId,
        workspace_dir: str,
    ) -> tuple[int, int, int, str, bool]:
        bundle_path = self.bundle_path_for(sandbox_id)
        rootfs = bundle_path / "rootfs"
        rootfs_s_dev = 0
        workspace_s_dev = 0
        workspace_root_ino = 0
        uncertain = False
        try:
            rootfs_s_dev = kernel_mkdev(os.stat(rootfs).st_dev)
        except OSError:
            rootfs_s_dev = 0
            uncertain = True

        ws_norm = posixpath.normpath(workspace_dir or "/work")
        if not ws_norm.startswith("/"):
            ws_norm = "/" + ws_norm

        # Inspect bundle config.json for bind mounts covering or nested beneath
        # workspace_dir (e.g., host-mounted /work or a sub-mount on another device).
        ws_host: Path | None = None
        best_dest_len = -1
        best_mount_source: Path | None = None
        best_mount_dest: str = ""
        nested_mounts: list[Path] = []
        ws_prefix = ws_norm.rstrip("/") + "/"
        try:
            config = json.loads((bundle_path / "config.json").read_text(encoding="utf-8"))
            for mount in config.get("mounts") or ():
                if not isinstance(mount, dict):
                    continue
                dest = posixpath.normpath(str(mount.get("destination") or ""))
                src = str(mount.get("source") or "")
                mtype = str(mount.get("type") or "")
                opts = mount.get("options") or ()
                is_bind = mtype == "bind" or "bind" in opts or "rbind" in opts
                if not is_bind or not dest.startswith("/") or not src:
                    continue
                if ws_norm == dest or ws_norm.startswith(dest.rstrip("/") + "/"):
                    if len(dest) > best_dest_len:
                        best_dest_len = len(dest)
                        best_mount_source = Path(src)
                        best_mount_dest = dest
                elif dest.startswith(ws_prefix):
                    nested_mounts.append(Path(src))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            pass

        if best_mount_source is not None:
            rel_sub = ws_norm[len(best_mount_dest) :].lstrip("/")
            candidate = (best_mount_source / rel_sub) if rel_sub else best_mount_source
            try:
                src_resolved = best_mount_source.resolve()
                cand_resolved = candidate.resolve()
                cand_resolved.relative_to(src_resolved)
                ws_host = cand_resolved
            except (OSError, ValueError):
                ws_host = None
                uncertain = True
        else:
            ws_rel = ws_norm.lstrip("/")
            candidate = (rootfs / ws_rel) if ws_rel else rootfs
            try:
                rootfs_resolved = rootfs.resolve()
                cand_resolved = candidate.resolve()
                cand_resolved.relative_to(rootfs_resolved)
                ws_host = cand_resolved
            except (OSError, ValueError):
                ws_host = None
                uncertain = True

        if ws_host is not None:
            try:
                ws_st = os.stat(ws_host)
                workspace_s_dev = kernel_mkdev(ws_st.st_dev)
                if workspace_s_dev != rootfs_s_dev:
                    workspace_root_ino = int(ws_st.st_ino)
            except OSError:
                workspace_s_dev = rootfs_s_dev
                uncertain = True
        else:
            workspace_s_dev = rootfs_s_dev
            uncertain = True

        # Any nested bind mount on a distinct device cannot be matched by a single
        # workspace_s_dev filter; conservatively downgrade exactness.
        for nested_src in nested_mounts:
            try:
                nested_dev = kernel_mkdev(os.stat(nested_src).st_dev)
                if nested_dev not in (rootfs_s_dev, workspace_s_dev):
                    uncertain = True
            except OSError:
                uncertain = True

        return rootfs_s_dev, workspace_s_dev, workspace_root_ino, str(rootfs), uncertain

    def rw_tracking_capabilities(self) -> dict[str, object]:
        if self._host_inspector_client is None:
            return {"btf_vfs_available": False, "helper_running": False}
        try:
            return dict(self._host_inspector_client.capabilities())
        except Exception:
            logger.debug("Failed to query host-inspector RW capabilities", exc_info=True)
            return {"btf_vfs_available": False, "helper_running": False}

    def _allocate_guest_serve_pid_file(self, sandbox_id: SandboxId) -> Path | None:
        exec_state_dir = self.bundle_path_for(sandbox_id) / ".crab-exec"
        try:
            exec_state_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return None
        return exec_state_dir / f"guest-serve-{uuid.uuid4().hex}.pid"

    def _build_guest_serve_command(
        self,
        sandbox_id: SandboxId,
        agent_bin: str,
        pid_file: Path | None = None,
    ) -> list[str]:
        cmd = [
            self._runtime_bin,
            "--root",
            str(self._paths.state_root),
            "exec",
        ]
        if pid_file is not None:
            cmd.extend(["--pid-file", str(pid_file)])
        cmd.extend(
            [
                str(sandbox_id),
                agent_bin,
                "guest-serve",
                "--max-frame-bytes",
                resolve_guest_serve_max_frame_bytes(),
            ]
        )
        return cmd

    def _rootfs_has_guest_agent(
        self,
        sandbox_id: SandboxId,
        agent_bin: str = DEFAULT_GUEST_AGENT_BIN,
    ) -> bool:
        """Fast host-side check (<20 µs) for whether ``agent_bin`` exists inside confined rootfs."""
        rootfs = self.rootfs_path_for(sandbox_id)
        if not rootfs.is_dir() or rootfs.is_symlink():
            return False
        try:
            normalized = validate_guest_agent_bin(agent_bin)
        except ValueError:
            return False
        if "/" in normalized:
            try:
                candidate = _resolve_confined_rootfs_path(
                    rootfs,
                    normalized,
                    directive="guest_agent",
                )
                return candidate.is_file() or candidate.is_symlink()
            except (ValueError, OSError):
                return False
        search_dirs = [
            "usr/local/sbin",
            "usr/local/bin",
            "usr/sbin",
            "usr/bin",
            "sbin",
            "bin",
        ]
        config_path = self.bundle_path_for(sandbox_id) / "config.json"
        try:
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            for item in (cfg.get("process") or {}).get("env") or ():
                if isinstance(item, str) and item.startswith("PATH="):
                    for part in item[5:].split(":"):
                        stripped = part.strip().lstrip("/")
                        if stripped and ".." not in PurePosixPath(stripped).parts and stripped not in search_dirs:
                            search_dirs.append(stripped)
        except (FileNotFoundError, OSError, json.JSONDecodeError, TypeError):
            pass
        for rel_dir in search_dirs:
            try:
                candidate = _resolve_confined_rootfs_path(
                    rootfs,
                    f"{rel_dir}/{normalized}",
                    directive="guest_agent",
                )
                if candidate.is_file() or candidate.is_symlink():
                    return True
            except (ValueError, OSError):
                continue
        return False

    def _register_active_persistent_exec(self, sandbox_id: SandboxId, scope: _ExecScope) -> None:
        with self._active_execs_lock:
            self._active_persistent_execs.setdefault(sandbox_id, set()).add(scope)

    def _unregister_active_persistent_exec(self, sandbox_id: SandboxId, scope: _ExecScope) -> None:
        with self._active_execs_lock:
            bucket = self._active_persistent_execs.get(sandbox_id)
            if bucket is not None:
                bucket.discard(scope)
                if not bucket:
                    self._active_persistent_execs.pop(sandbox_id, None)

    def guest_op(
        self,
        sandbox_id: SandboxId,
        request: dict[str, object],
        *,
        agent: str = DEFAULT_GUEST_AGENT_BIN,
        timeout_s: float | None = None,
    ) -> dict[str, object]:
        """Run one structured guest operation over the persistent ``guest-serve`` worker.

        Raises :class:`KeyError` if ``sandbox_id`` is unknown,
        :class:`GuestAgentUnsupportedError` before any effect if the image cannot run
        ``guest-serve``, :class:`GuestAgentRejectedError` if the live worker rejected the
        request without breaking, :class:`SandboxExecTimeout` on timeout, and
        :class:`GuestAgentTransportError` if the worker broke mid-flight.
        """
        self.describe(sandbox_id)
        normalized_agent = validate_guest_agent_bin(agent)
        started = time.perf_counter()
        session = self._guest_agents.get_or_start(sandbox_id, agent_bin=normalized_agent)
        try:
            reply = session.call_guest(dict(request), timeout_s=timeout_s)
        except GuestAgentRejectedError:
            # Healthy worker rejection (e.g. concurrency_limit_exceeded): do NOT discard session.
            raise
        except GuestAgentTimeoutError as exc:
            self._guest_agents.discard_session(sandbox_id, session)
            raise SandboxExecTimeout(
                (self._runtime_bin, "guest-op", str(sandbox_id), normalized_agent),
                float(timeout_s or 0.0),
            ) from exc
        except GuestAgentTransportError:
            self._guest_agents.discard_session(sandbox_id, session)
            raise
        duration_ms = (time.perf_counter() - started) * 1000.0
        self._telemetry.emit_metric(
            "sandbox.guest_op_duration_ms",
            duration_ms,
            {
                "component": "runtime",
                "operation": "sandbox.guest_op",
                "sandbox_id": str(sandbox_id),
                "guest_op": str(request.get("op") or ""),
                "success": True,
            },
        )
        return reply

    def _try_persistent_guest_exec(
        self,
        sandbox_id: SandboxId,
        argv: list[str],
        *,
        cwd: str | None,
        env: dict[str, object] | None,
        timeout_s: float | None,
        scope: _ExecScope,
        track_rw_sets: bool,
        command: list[str],
    ) -> tuple[bool, int, str, str]:
        """Attempt to run ``exec`` via the persistent ``guest-serve`` worker.

        Returns ``(handled, returncode, stdout, stderr)``. Returns ``(False, 0, "", "")``
        ONLY when zero command execution occurred (unsupported image or pre-exec abort),
        in which case the caller falls back cleanly to one-shot ``runc exec``.
        """
        # Avoid spawning a persistent worker on non-Agenux images or mock bundles
        # when auto-enabled: either a live session already exists (e.g. started by
        # guest_op), persistent mode was explicitly opted in, or the rootfs holds
        # the agent binary.
        if timeout_s is not None and timeout_s <= 0:
            return False, 0, "", ""
        preferred_agent = self._guest_agents.preferred_agent_for(sandbox_id)
        if not (
            self._guest_agents.explicitly_enabled
            or self._guest_agents.has_live_session(sandbox_id, preferred_agent)
            or self._rootfs_has_guest_agent(sandbox_id, preferred_agent)
        ):
            return False, 0, "", ""

        # Legacy inline `agenux-sandbox-agent guest` env-var request fast path.
        if (
            len(argv) == 2
            and argv[1] == "guest"
            and cwd is None
            and not track_rw_sets
            and isinstance(env, dict)
            and "AGENUX_FILE_REQ" in env
            and "AGENUX_FILE_REQ_STAGE" not in env
        ):
            try:
                req_obj = json.loads(str(env["AGENUX_FILE_REQ"]))
            except (TypeError, ValueError, json.JSONDecodeError):
                req_obj = None
            if isinstance(req_obj, dict):
                try:
                    session = self._guest_agents.get_or_start(sandbox_id, agent_bin=argv[0])
                except GuestAgentUnsupportedError:
                    return False, 0, "", ""
                try:
                    reply = session.call_guest(req_obj, timeout_s=timeout_s)
                except GuestAgentRejectedError:
                    # Healthy worker refused request (e.g. concurrency cap): keep session intact
                    # and fall back cleanly to one-shot `runc exec` (zero effect occurred).
                    return False, 0, "", ""
                except GuestAgentTimeoutError as exc:
                    self._guest_agents.discard_session(sandbox_id, session)
                    raise SandboxExecTimeout(
                        command,
                        float(timeout_s or 0.0),
                    ) from exc
                except GuestAgentTransportError:
                    self._guest_agents.discard_session(sandbox_id, session)
                    raise
                return True, 0, json.dumps(reply, ensure_ascii=True), ""

        try:
            session = self._guest_agents.get_or_start(sandbox_id)
        except GuestAgentUnsupportedError:
            return False, 0, "", ""

        wait_for_cgroup = scope.cgroup_path is not None
        on_pre_exec = None
        if wait_for_cgroup:
            if scope.parent_cgroup_path is None:
                return False, 0, "", ""

            def _enroll_child(ns_pid: int) -> bool:
                assert scope.parent_cgroup_path is not None
                assert scope.cgroup_path is not None
                host_pid = resolve_host_pid_for_ns_pid(scope.parent_cgroup_path, ns_pid)
                if host_pid is None:
                    return False
                try:
                    (scope.cgroup_path / "cgroup.procs").write_text(
                        str(host_pid), encoding="ascii"
                    )
                    scope.pid_file.write_text(str(host_pid), encoding="ascii")
                except OSError:
                    return False
                return True

            on_pre_exec = _enroll_child

        self._register_active_persistent_exec(sandbox_id, scope)
        try:
            res = session.call_exec(
                argv,
                cwd=cwd,
                env=env,
                capture_output=True,
                wait_for_cgroup=wait_for_cgroup,
                on_pre_exec=on_pre_exec,
                timeout_s=timeout_s,
            )
        except (GuestAgentUnsupportedError, GuestAgentPreExecFallbackError, GuestAgentRejectedError):
            return False, 0, "", ""
        except GuestAgentTimeoutError as timeout_exc:
            timeout_hint = self._detect_open_stdio_background_descendants(
                scope,
                sandbox_id=sandbox_id,
                argv=argv,
            )
            cleanup_failure: Exception | None = None
            if scope.cgroup_path is not None:
                try:
                    self._terminate_exec_payload(scope)
                except Exception as exc:
                    cleanup_failure = exc
            stdout_text, stderr_text, clean = session.cancel_and_collect_exec(
                timeout_exc.req_id,
                timeout_exc.pending,
                wait_s=2.0,
            )
            if not clean:
                self._guest_agents.discard_session(sandbox_id, session)
            if scope.cgroup_path is not None and not self._wait_cgroup_empty(
                scope.cgroup_path, 0.5
            ):
                cleanup_failure = cleanup_failure or RuntimeError(
                    f"exec cgroup remained populated: {scope.cgroup_path} "
                    f"pids={self._cgroup_pids(scope.cgroup_path)}"
                )
            payload_pid = self._exec_scope_payload_pid(scope)
            self._remove_exec_scope_artifacts(scope)
            if cleanup_failure is not None:
                raise SandboxExecCleanupError(
                    f"sandbox exec timed out but payload cleanup failed: {cleanup_failure}",
                    cmd=command,
                    timeout=timeout_s,
                    stdout=stdout_text,
                    stderr=stderr_text,
                    payload_pid=payload_pid,
                    cgroup_path=None if scope.cgroup_path is None else str(scope.cgroup_path),
                ) from None
            raise SandboxExecTimeout(
                command,
                float(timeout_s or 0.0),
                stdout=stdout_text,
                stderr=stderr_text,
                hint=timeout_hint,
            ) from None
        except GuestAgentTransportError:
            self._guest_agents.discard_session(sandbox_id, session)
            if scope.cgroup_path is not None and self._cgroup_pids(scope.cgroup_path):
                try:
                    self._terminate_exec_payload(scope)
                except Exception:
                    logger.exception(
                        "Failed to drain exec cgroup after persistent guest-serve crash sandbox=%s",
                        sandbox_id,
                    )
            self._mark_isolated_exec_filesystem_changed(sandbox_id, scope)
            raise
        finally:
            self._unregister_active_persistent_exec(sandbox_id, scope)

        return (
            True,
            int(res.get("returncode", 1)),
            str(res.get("stdout") or ""),
            str(res.get("stderr") or ""),
        )

    def exec(
        self,
        sandbox_id: SandboxId,
        argv: list[str],
        *,
        cwd: str | None = None,
        env: dict[str, object] | None = None,
        user: str | None = None,
        timeout_s: float | None = None,
        capture_output: bool = True,
        track_rw_sets: bool = False,
        track_write_keys: bool = False,
        workspace_dir: str | None = None,
        max_rw_keys: int | str | None = 1024,
        verify_writes_with_zfs: bool = False,
        force_rw_backend: str = "auto",
        include_tmp_writes: bool = False,
    ) -> SandboxExecResult:
        rw_req_backend = (force_rw_backend or "auto").strip().lower()
        if rw_req_backend not in {"auto", "btf_vfs", "tracepoint_fallback"}:
            raise ValueError(f"unsupported force_rw_backend={force_rw_backend!r}")
        parsed_max_rw_keys = parse_max_rw_keys(max_rw_keys) if track_rw_sets else None

        scope = self._prepare_exec_scope(sandbox_id, timeout_s=timeout_s)
        ws_dir = normalize_workspace_root(workspace_dir or cwd or "/work")
        rw_exec_id: int | None = None
        rw_ended = False
        rw_defer_begin_pid = False
        rw_deferred_devices: tuple[int, int, int, str] = (0, 0, 0, "")
        rw_device_uncertain = False
        rw_schema_version = 0
        rw_begin_ms = 0.0
        rw_end_ms = 0.0
        zfs_snap_ms = 0.0
        zfs_diff_ms = 0.0
        snap_id: CheckpointId | None = None
        rw_backend_expected = "unavailable"
        operation_context = None

        try:
            if track_rw_sets:
                t_rw_setup0 = time.perf_counter()
                scope, _created_for_rw = self._ensure_exec_rw_cgroup(sandbox_id, scope)
                caps = self.rw_tracking_capabilities()
                btf_avail = bool(caps.get("btf_vfs_available", False))
                helper_running = bool(caps.get("helper_running", False))
                rw_schema_version = int(caps.get("rw_schema_version", 0) or 0)
                if helper_running and btf_avail and rw_req_backend in {"auto", "btf_vfs"}:
                    rw_backend_expected = "btf_vfs"
                elif helper_running:
                    rw_backend_expected = "tracepoint_fallback"
                else:
                    rw_backend_expected = "unavailable"

                exec_cgroup_id = 0
                if scope.cgroup_path is not None:
                    try:
                        exec_cgroup_id = int(os.stat(scope.cgroup_path).st_ino)
                    except OSError:
                        exec_cgroup_id = 0

                # Deferred PID fallback starts after Popen and can miss short-lived
                # processes, so always take a ZFS snapshot when exec_cgroup_id == 0.
                need_zfs_snapshot = (
                    bool(verify_writes_with_zfs)
                    or (rw_backend_expected != "btf_vfs")
                    or (exec_cgroup_id == 0)
                )
                if need_zfs_snapshot:
                    t_z0 = time.perf_counter()
                    snap_id = self.begin_exec_write_tracking(sandbox_id)
                    zfs_snap_ms = (time.perf_counter() - t_z0) * 1000.0

                if self._host_inspector_client is not None and helper_running:
                    rootfs_s_dev, workspace_s_dev, workspace_root_ino, rootfs_mp, rw_device_uncertain = self._resolve_exec_rw_devices(
                        sandbox_id, ws_dir
                    )
                    if rw_device_uncertain and snap_id is None:
                        t_z0 = time.perf_counter()
                        snap_id = self.begin_exec_write_tracking(sandbox_id)
                        zfs_snap_ms = (time.perf_counter() - t_z0) * 1000.0
                    if exec_cgroup_id > 0:
                        try:
                            begin_reply = self._host_inspector_client.begin_exec_rw(
                                sandbox_id=sandbox_id,
                                exec_cgroup_id=exec_cgroup_id,
                                root_pid=0,
                                rootfs_s_dev=rootfs_s_dev,
                                workspace_s_dev=workspace_s_dev,
                                workspace_root_ino=workspace_root_ino,
                                rootfs_mountpoint=rootfs_mp,
                                workspace_dir=ws_dir,
                                max_keys=int(parsed_max_rw_keys or 0),
                                backend=rw_req_backend,
                                include_tmp_writes=bool(include_tmp_writes),
                            )
                            if begin_reply.get("ok"):
                                rw_exec_id = int(begin_reply["exec_id"])
                                actual_start_backend = str(begin_reply.get("backend") or rw_backend_expected)
                                if actual_start_backend != "btf_vfs" and snap_id is None:
                                    t_z0 = time.perf_counter()
                                    snap_id = self.begin_exec_write_tracking(sandbox_id)
                                    zfs_snap_ms = (time.perf_counter() - t_z0) * 1000.0
                                rw_backend_expected = actual_start_backend
                            else:
                                logger.warning(
                                    "Host-inspector rejected RW session begin for sandbox=%s error=%s",
                                    sandbox_id,
                                    begin_reply.get("error"),
                                )
                                if snap_id is None:
                                    t_z0 = time.perf_counter()
                                    snap_id = self.begin_exec_write_tracking(sandbox_id)
                                    zfs_snap_ms = (time.perf_counter() - t_z0) * 1000.0
                        except Exception:
                            logger.warning(
                                "Failed to start host-inspector RW session for sandbox=%s",
                                sandbox_id,
                                exc_info=True,
                            )
                            if snap_id is None:
                                t_z0 = time.perf_counter()
                                snap_id = self.begin_exec_write_tracking(sandbox_id)
                                zfs_snap_ms = (time.perf_counter() - t_z0) * 1000.0
                    else:
                        # Fallback when per-exec cgroup v2 is unavailable: bind root_pid right after Popen.
                        rw_defer_begin_pid = True
                        rw_deferred_devices = (rootfs_s_dev, workspace_s_dev, workspace_root_ino, rootfs_mp)
                rw_begin_ms = (time.perf_counter() - t_rw_setup0) * 1000.0

            command = [self._runtime_bin, "--root", str(self._paths.state_root), "exec"]
            if cwd:
                command.extend(["--cwd", cwd])
            if user:
                command.extend(["--user", user])
            for key, value in sorted((env or {}).items()):
                command.extend(["--env", f"{key}={value}"])
            command.extend(["--pid-file", str(scope.pid_file)])
            if scope.cgroup_name is not None:
                command.extend(["--cgroup", scope.cgroup_name])
            command.append(str(sandbox_id))
            command.extend(argv)
            started = time.perf_counter()
            started_at_iso = utc_now().isoformat()
            stdout_target = subprocess.PIPE if capture_output else subprocess.DEVNULL
            stderr_target = subprocess.PIPE if capture_output else subprocess.DEVNULL
            operation_context = start_operation(
                self._telemetry,
                "sandbox.runtime_exec",
                self._command_attributes(
                    operation="sandbox.runtime_exec",
                    command=command,
                    sandbox_id=sandbox_id,
                    metadata={
                        "cwd": cwd,
                        "user": user,
                        "capture_output": capture_output,
                        "timeout_s": timeout_s,
                        "track_rw_sets": track_rw_sets,
                    },
                ),
            )
            persistent_handled = False
            persistent_rc = 0
            persistent_stdout = ""
            persistent_stderr = ""
            proc: subprocess.Popen | None = None
            if (
                self._guest_agents.enabled
                and capture_output
                and user is None
                and not rw_defer_begin_pid
            ):
                try:
                    (
                        persistent_handled,
                        persistent_rc,
                        persistent_stdout,
                        persistent_stderr,
                    ) = self._try_persistent_guest_exec(
                        sandbox_id,
                        argv,
                        cwd=cwd,
                        env=env,
                        timeout_s=timeout_s,
                        scope=scope,
                        track_rw_sets=track_rw_sets,
                        command=command,
                    )
                except SandboxExecTimeout as exc:
                    self._record_exec_action(
                        sandbox_id,
                        argv=argv,
                        cwd=cwd,
                        env=env,
                        user=user,
                        timeout_s=timeout_s,
                        capture_output=capture_output,
                        returncode=None,
                        duration_ms=(time.perf_counter() - started) * 1000.0,
                        stdout=exc.stdout or "",
                        stderr=exc.stderr or "",
                        started_at=started_at_iso,
                        timed_out=True,
                    )
                    operation_context.finish(
                        status="failed",
                        attributes={
                            "success": False,
                            "timed_out": True,
                            "cleanup_failed": False,
                            "guest_serve": True,
                        },
                    )
                    operation_context = None
                    self._mark_isolated_exec_filesystem_changed(sandbox_id, scope)
                    raise
                except SandboxExecCleanupError as exc:
                    self._record_exec_action(
                        sandbox_id,
                        argv=argv,
                        cwd=cwd,
                        env=env,
                        user=user,
                        timeout_s=timeout_s,
                        capture_output=capture_output,
                        returncode=None,
                        duration_ms=(time.perf_counter() - started) * 1000.0,
                        stdout=exc.stdout,
                        stderr=exc.stderr,
                        started_at=started_at_iso,
                        timed_out=True,
                    )
                    operation_context.finish(
                        status="failed",
                        attributes={
                            "success": False,
                            "timed_out": True,
                            "cleanup_failed": True,
                            "guest_serve": True,
                        },
                    )
                    operation_context = None
                    self._mark_isolated_exec_filesystem_changed(sandbox_id, scope)
                    raise
            if not persistent_handled:
                proc = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout_target,
                    stderr=stderr_target,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
        except BaseException:
            if rw_exec_id is not None and not rw_ended and self._host_inspector_client is not None:
                try:
                    self._host_inspector_client.end_exec_rw(rw_exec_id, collect=False)
                except Exception:
                    pass
                rw_ended = True
            if snap_id is not None:
                try:
                    self.finish_exec_write_tracking(
                        sandbox_id, snap_id, workspace_dir=ws_dir, max_keys=parsed_max_rw_keys, collect_diff=False
                    )
                except Exception:
                    pass
                snap_id = None
            self._remove_exec_scope_artifacts(scope)
            if operation_context is not None:
                operation_context.finish(status="failed")
            raise
        if proc is not None and rw_defer_begin_pid and self._host_inspector_client is not None:
            t_def0 = time.perf_counter()
            try:
                begin_reply = self._host_inspector_client.begin_exec_rw(
                    sandbox_id=sandbox_id,
                    exec_cgroup_id=0,
                    root_pid=int(getattr(proc, "pid", 0) or 0),
                    rootfs_s_dev=rw_deferred_devices[0],
                    workspace_s_dev=rw_deferred_devices[1],
                    workspace_root_ino=rw_deferred_devices[2],
                    rootfs_mountpoint=rw_deferred_devices[3],
                    workspace_dir=ws_dir,
                    max_keys=int(parsed_max_rw_keys or 0),
                    backend=rw_req_backend,
                    include_tmp_writes=bool(include_tmp_writes),
                )
                if begin_reply.get("ok"):
                    rw_exec_id = int(begin_reply["exec_id"])
            except Exception:
                logger.warning(
                    "Failed to start deferred pid-based RW session for sandbox=%s",
                    sandbox_id,
                    exc_info=True,
                )
            rw_begin_ms += (time.perf_counter() - t_def0) * 1000.0
        if proc is not None:
            self._register_active_exec(sandbox_id, proc, scope)
        scope_finalized = False
        net_read_keys: tuple[str, ...] | None = None
        net_write_keys: tuple[str, ...] | None = None
        dir_scan_keys: tuple[str, ...] | None = None
        neg_read_keys: tuple[str, ...] | None = None
        rw_sets_truncated = False
        rw_sets_backend: str | None = None
        rw_sets_exact = False
        ringbuf_drops = 0
        rw_raw_events = 0
        zfs_verified_write_keys: tuple[str, ...] | None = None
        zfs_write_keys_match: bool | None = None
        exec_completed_ok = False
        exec_only_ms = 0.0
        stdout: str | None = None
        stderr: str | None = None
        returncode = 0
        try:
            if persistent_handled:
                stdout = persistent_stdout
                stderr = persistent_stderr
                returncode = persistent_rc
                exec_only_ms = (time.perf_counter() - started) * 1000.0
                exec_completed_ok = True
            else:
                assert proc is not None
                try:
                    stdout, stderr = proc.communicate(timeout=timeout_s)
                    returncode = int(proc.returncode)
                    exec_only_ms = (time.perf_counter() - started) * 1000.0
                    exec_completed_ok = True
                except subprocess.TimeoutExpired:
                    timeout_hint = (
                        self._detect_open_stdio_background_descendants(
                            scope,
                            sandbox_id=sandbox_id,
                            argv=argv,
                        )
                        if capture_output
                        else None
                    )
                    stdout, stderr, cleanup_error = self._abort_exec_process(
                        proc,
                        scope,
                        command=command,
                        timeout_s=timeout_s,
                    )
                    scope_finalized = True
                    stdout_text = self._output_text(stdout)
                    stderr_text = self._output_text(stderr)
                    self._record_exec_action(
                        sandbox_id,
                        argv=argv,
                        cwd=cwd,
                        env=env,
                        user=user,
                        timeout_s=timeout_s,
                        capture_output=capture_output,
                        returncode=None,
                        duration_ms=(time.perf_counter() - started) * 1000.0,
                        stdout=stdout_text,
                        stderr=stderr_text,
                        started_at=started_at_iso,
                        timed_out=True,
                    )
                    operation_context.finish(
                        status="failed",
                        attributes={
                            "success": False,
                            "timed_out": True,
                            "cleanup_failed": cleanup_error is not None,
                        },
                    )
                    if cleanup_error is not None:
                        raise cleanup_error
                    raise SandboxExecTimeout(
                        command,
                        float(timeout_s or 0.0),
                        stdout=stdout_text,
                        stderr=stderr_text,
                        hint=timeout_hint,
                    ) from None
        finally:
            if proc is not None:
                self._unregister_active_exec(sandbox_id, proc)
            try:
                if track_rw_sets and exec_completed_ok:
                    t_rw_end0 = time.perf_counter()
                    end_reply: dict[str, object] | None = None
                    if rw_exec_id is not None and not rw_ended and self._host_inspector_client is not None:
                        try:
                            end_reply = self._host_inspector_client.end_exec_rw(rw_exec_id, collect=True)
                        except Exception:
                            logger.warning(
                                "Failed to finish host-inspector RW session sandbox=%s exec_id=%s",
                                sandbox_id,
                                rw_exec_id,
                                exc_info=True,
                            )
                        finally:
                            rw_ended = True
                    if end_reply and end_reply.get("ok"):
                        rw_sets_backend = str(end_reply.get("backend") or "unavailable")
                        ringbuf_drops = int(end_reply.get("ringbuf_drops", 0) or 0)
                        uncertain_events = int(end_reply.get("uncertain_events", 0) or 0)
                        rw_raw_events = int(end_reply.get("raw_events", 0) or 0)
                        r_keys, w_keys, d_keys, neg_keys, norm_trunc = normalize_exec_rw_sets_full(
                            end_reply.get("reads") or (),  # type: ignore[arg-type]
                            end_reply.get("writes") or (),  # type: ignore[arg-type]
                            end_reply.get("dirs") or (),  # type: ignore[arg-type]
                            end_reply.get("neg_reads") or (),  # type: ignore[arg-type]
                            workspace_dir=ws_dir,
                            max_keys=parsed_max_rw_keys,
                            include_tmp_writes=bool(include_tmp_writes),
                        )
                        if rw_sets_backend == "btf_vfs":
                            schema_compatible = (
                                rw_schema_version >= 2
                                and "neg_reads" in end_reply
                                and end_reply.get("has_neg_reads", True) is not False
                            )
                            if (
                                ringbuf_drops > 0
                                or uncertain_events > 0
                                or norm_trunc
                                or rw_defer_begin_pid
                                or rw_device_uncertain
                                or not schema_compatible
                            ):
                                rw_sets_truncated = bool(ringbuf_drops > 0 or uncertain_events > 0 or norm_trunc)
                                rw_sets_exact = False
                                if rw_sets_truncated:
                                    net_read_keys = ()
                                    net_write_keys = ()
                                    dir_scan_keys = ()
                                    neg_read_keys = ()
                                else:
                                    net_read_keys = tuple(r_keys)
                                    net_write_keys = tuple(w_keys)
                                    dir_scan_keys = tuple(d_keys)
                                    neg_read_keys = tuple(neg_keys) if schema_compatible else ()
                            else:
                                rw_sets_truncated = False
                                rw_sets_exact = True
                                net_read_keys = tuple(r_keys)
                                net_write_keys = tuple(w_keys)
                                dir_scan_keys = tuple(d_keys)
                                neg_read_keys = tuple(neg_keys)
                            if snap_id is not None:
                                t_zd0 = time.perf_counter()
                                zfs_keys, zfs_trunc = self.finish_exec_write_tracking(
                                    sandbox_id,
                                    snap_id,
                                    workspace_dir=ws_dir,
                                    max_keys=parsed_max_rw_keys,
                                    collect_diff=True,
                                    include_tmp_writes=bool(include_tmp_writes),
                                )
                                zfs_diff_ms = (time.perf_counter() - t_zd0) * 1000.0
                                snap_id = None
                                if verify_writes_with_zfs:
                                    zfs_verified_write_keys = tuple(zfs_keys)
                                    zfs_write_keys_match = (
                                        not zfs_trunc
                                        and not rw_sets_truncated
                                        and list(net_write_keys) == list(zfs_keys)
                                    )
                                    if not zfs_write_keys_match:
                                        rw_sets_exact = False
                                        if not zfs_trunc:
                                            net_write_keys = tuple(zfs_keys)
                                        else:
                                            rw_sets_truncated = True
                                            net_write_keys = ()
                                if (ringbuf_drops > 0 or uncertain_events > 0 or rw_defer_begin_pid or rw_device_uncertain) and not zfs_trunc:
                                    net_write_keys = tuple(zfs_keys)
                        else:
                            # tracepoint_fallback: combine eBPF read/dir sets with ZFS diff writes
                            zfs_keys = []
                            zfs_trunc = True
                            if snap_id is not None:
                                t_zd0 = time.perf_counter()
                                zfs_keys, zfs_trunc = self.finish_exec_write_tracking(
                                    sandbox_id,
                                    snap_id,
                                    workspace_dir=ws_dir,
                                    max_keys=parsed_max_rw_keys,
                                    collect_diff=True,
                                    include_tmp_writes=bool(include_tmp_writes),
                                )
                                zfs_diff_ms = (time.perf_counter() - t_zd0) * 1000.0
                                snap_id = None
                            rw_sets_truncated = bool(
                                norm_trunc or zfs_trunc or ringbuf_drops > 0 or uncertain_events > 0
                            )
                            rw_sets_exact = False
                            neg_read_keys = ()
                            if rw_sets_truncated:
                                net_read_keys = ()
                                net_write_keys = () if zfs_trunc else tuple(zfs_keys)
                                dir_scan_keys = ()
                            else:
                                net_read_keys = tuple(r_keys)
                                net_write_keys = tuple(zfs_keys)
                                dir_scan_keys = tuple(d_keys)
                    else:
                        rw_sets_backend = "unavailable"
                        rw_sets_exact = False
                        rw_sets_truncated = True
                        net_read_keys = ()
                        dir_scan_keys = ()
                        neg_read_keys = ()
                        if snap_id is not None:
                            t_zd0 = time.perf_counter()
                            zfs_keys, zfs_trunc = self.finish_exec_write_tracking(
                                sandbox_id,
                                snap_id,
                                workspace_dir=ws_dir,
                                max_keys=parsed_max_rw_keys,
                                collect_diff=True,
                                include_tmp_writes=bool(include_tmp_writes),
                            )
                            zfs_diff_ms = (time.perf_counter() - t_zd0) * 1000.0
                            snap_id = None
                            net_write_keys = () if zfs_trunc else tuple(zfs_keys)
                        else:
                            net_write_keys = ()
                    rw_end_ms = (time.perf_counter() - t_rw_end0) * 1000.0
                else:
                    if rw_exec_id is not None and not rw_ended and self._host_inspector_client is not None:
                        try:
                            self._host_inspector_client.end_exec_rw(rw_exec_id, collect=False)
                        except Exception:
                            pass
                        rw_ended = True
                    if snap_id is not None:
                        self.finish_exec_write_tracking(
                            sandbox_id,
                            snap_id,
                            workspace_dir=ws_dir,
                            max_keys=parsed_max_rw_keys,
                            collect_diff=False,
                        )
                        snap_id = None
            finally:
                if rw_exec_id is not None and not rw_ended and self._host_inspector_client is not None:
                    try:
                        self._host_inspector_client.end_exec_rw(rw_exec_id, collect=False)
                    except Exception:
                        pass
                    rw_ended = True
                if snap_id is not None:
                    try:
                        self.finish_exec_write_tracking(
                            sandbox_id,
                            snap_id,
                            workspace_dir=ws_dir,
                            max_keys=parsed_max_rw_keys,
                            collect_diff=False,
                        )
                    except Exception:
                        pass
                    snap_id = None
                if not scope_finalized:
                    if proc is not None and proc.poll() is None:
                        self._abort_exec_process(
                            proc,
                            scope,
                            command=command,
                            timeout_s=timeout_s,
                        )
                    else:
                        self._release_successful_exec_scope(scope)
                    scope_finalized = True
                # Always preserve conservative dirty-state invalidation whenever an exec
                # ran in an isolated child cgroup outside the registered parent cgroup.
                self._mark_isolated_exec_filesystem_changed(sandbox_id, scope)
        duration_ms = (time.perf_counter() - started) * 1000.0
        completed = subprocess.CompletedProcess(command, returncode, stdout, stderr)
        stdout = "" if completed.stdout is None else completed.stdout
        stderr = "" if completed.stderr is None else completed.stderr
        success = completed.returncode == 0
        self._record_exec_action(
            sandbox_id,
            argv=argv,
            cwd=cwd,
            env=env,
            user=user,
            timeout_s=timeout_s,
            capture_output=capture_output,
            returncode=int(completed.returncode),
            duration_ms=duration_ms,
            stdout=stdout,
            stderr=stderr,
            started_at=started_at_iso,
        )
        operation_context.finish(
            status="succeeded" if success else "failed",
            attributes=self._command_finish_attributes(
                success=success,
                returncode=completed.returncode,
                stdout=stdout,
                stderr=stderr,
            ),
        )
        self._telemetry.emit_metric(
            "sandbox.command_duration_ms",
            duration_ms,
            self._command_metric_attributes(
                operation="sandbox.runtime_exec",
                command=command,
                sandbox_id=sandbox_id,
                checkpoint_id=None,
                success=success,
                returncode=completed.returncode,
                metadata={
                    "cwd": cwd,
                    "user": user,
                    "capture_output": capture_output,
                    "timeout_s": timeout_s,
                },
                stdout=stdout,
                stderr=stderr,
            ),
        )
        self._telemetry.emit_event(
            "sandbox.command",
            self._command_metric_attributes(
                operation="sandbox.runtime_exec",
                command=command,
                sandbox_id=sandbox_id,
                checkpoint_id=None,
                success=success,
                returncode=completed.returncode,
                metadata={
                    "cwd": cwd,
                    "user": user,
                    "capture_output": capture_output,
                    "timeout_s": timeout_s,
                },
                stdout=stdout,
                stderr=stderr,
            ),
        )
        rw_metrics = (
            {
                "begin_ms": round(rw_begin_ms, 4),
                "exec_wall_ms": round(exec_only_ms, 4),
                "end_ms": round(rw_end_ms, 4),
                "zfs_snap_ms": round(zfs_snap_ms, 4),
                "zfs_diff_ms": round(zfs_diff_ms, 4),
                "raw_events": rw_raw_events,
                "zfs_fallback_used": (zfs_snap_ms > 0.0 or zfs_diff_ms > 0.0),
            }
            if track_rw_sets
            else None
        )
        effective_write_keys = net_write_keys if (track_rw_sets and track_write_keys) else None
        effective_write_keys_trunc = (
            bool(rw_sets_truncated) if (track_rw_sets and track_write_keys) else False
        )
        return SandboxExecResult(
            args=tuple(command),
            returncode=int(completed.returncode),
            stdout=stdout,
            stderr=stderr,
            write_keys=effective_write_keys,
            write_keys_truncated=effective_write_keys_trunc,
            net_read_keys=net_read_keys,
            net_write_keys=net_write_keys,
            dir_scan_keys=dir_scan_keys,
            neg_read_keys=neg_read_keys,
            rw_sets_truncated=rw_sets_truncated,
            rw_sets_backend=rw_sets_backend,
            rw_sets_exact=rw_sets_exact,
            ringbuf_drops=ringbuf_drops,
            rw_sets_metrics=rw_metrics,
            zfs_verified_write_keys=zfs_verified_write_keys,
            zfs_write_keys_match=zfs_write_keys_match,
        )

    def begin_exec_write_tracking(self, sandbox_id: SandboxId) -> CheckpointId | None:
        return self._fs.begin_exec_write_tracking(sandbox_id)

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
        return self._fs.finish_exec_write_tracking(
            sandbox_id,
            snapshot_id,
            workspace_dir=workspace_dir,
            max_keys=max_keys,
            collect_diff=collect_diff,
            include_tmp_writes=include_tmp_writes,
        )

    def stream_exec(
        self,
        sandbox_id: SandboxId,
        argv: list[str],
        *,
        cwd: str | None = None,
        env: dict[str, object] | None = None,
        user: str | None = None,
        timeout_s: float | None = None,
        capture_output: bool = True,
    ) -> Iterator[tuple[str, str]]:
        """Streaming exec: yields (channel, text) tuples as output arrives.

        channel is one of 'stdout', 'stderr', or 'exit'. The final yield
        is always ('exit', str(returncode)).

        When ``capture_output`` is False (detach), stdout/stderr are wired
        to ``/dev/null`` so a ``&``-backgrounded child cannot hold the exec
        pipe open; no output events are produced and only the final
        ('exit', rc) tuple is yielded once the foreground process exits.
        """
        scope = self._prepare_exec_scope(sandbox_id, timeout_s=timeout_s)
        command = [self._runtime_bin, "--root", str(self._paths.state_root), "exec"]
        if cwd:
            command.extend(["--cwd", cwd])
        if user:
            command.extend(["--user", user])
        for key, value in sorted((env or {}).items()):
            command.extend(["--env", f"{key}={value}"])
        command.extend(["--pid-file", str(scope.pid_file)])
        if scope.cgroup_name is not None:
            command.extend(["--cgroup", scope.cgroup_name])
        command.append(str(sandbox_id))
        command.extend(argv)

        if timeout_s is not None and timeout_s <= 0:
            self._remove_exec_scope_artifacts(scope)
            raise SandboxExecTimeout(command, float(timeout_s))
        deadline = (time.monotonic() + timeout_s) if timeout_s is not None else None
        if not capture_output:
            try:
                proc = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                self._remove_exec_scope_artifacts(scope)
                raise
            self._register_active_exec(sandbox_id, proc, scope)
            scope_finalized = False
            try:
                timeout_remaining = (
                    max(0.0, deadline - time.monotonic())
                    if deadline is not None
                    else None
                )
                try:
                    proc.wait(timeout=timeout_remaining)
                except subprocess.TimeoutExpired:
                    _, _, cleanup_error = self._abort_exec_process(
                        proc,
                        scope,
                        command=command,
                        timeout_s=timeout_s,
                    )
                    scope_finalized = True
                    if cleanup_error is not None:
                        raise cleanup_error
                    raise SandboxExecTimeout(
                        command,
                        float(timeout_s or 0.0),
                    ) from None
                self._release_successful_exec_scope(scope)
                scope_finalized = True
                yield ("exit", str(proc.returncode))
                return
            finally:
                self._unregister_active_exec(sandbox_id, proc)
                if not scope_finalized:
                    if proc.poll() is None:
                        _, _, cleanup_error = self._abort_exec_process(
                            proc,
                            scope,
                            command=command,
                            timeout_s=timeout_s,
                        )
                        if cleanup_error is not None:
                            logger.error("Streaming exec disconnect cleanup failed: %s", cleanup_error)
                    else:
                        self._release_successful_exec_scope(scope)
                self._mark_isolated_exec_filesystem_changed(sandbox_id, scope)
        try:
            proc = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except Exception:
            self._remove_exec_scope_artifacts(scope)
            raise
        self._register_active_exec(sandbox_id, proc, scope)
        sel: selectors.BaseSelector | None = None
        scope_finalized = False
        captured: dict[str, list[str]] = {"stdout": [], "stderr": []}

        def _abort_stream_on_timeout() -> Iterator[tuple[str, str]]:
            nonlocal scope_finalized
            timeout_hint = self._detect_open_stdio_background_descendants(
                scope,
                sandbox_id=sandbox_id,
                argv=argv,
            )
            stdout_tail, stderr_tail, cleanup_error = self._abort_exec_process(
                proc,
                scope,
                command=command,
                timeout_s=timeout_s,
            )
            scope_finalized = True
            if cleanup_error is not None:
                logger.error("Streaming exec timeout cleanup failed: %s", cleanup_error)
            for channel, tail in (
                ("stdout", self._output_text(stdout_tail)),
                ("stderr", self._output_text(stderr_tail)),
            ):
                if tail:
                    captured[channel].append(tail)
                    yield (channel, tail)
            full_stdout = "".join(captured["stdout"])
            full_stderr = "".join(captured["stderr"])
            if cleanup_error is not None:
                cleanup_error.stdout = full_stdout
                cleanup_error.stderr = full_stderr
                raise cleanup_error
            raise SandboxExecTimeout(
                command,
                float(timeout_s or 0.0),
                stdout=full_stdout,
                stderr=full_stderr,
                hint=timeout_hint,
            ) from None

        try:
            sel = selectors.DefaultSelector()
            # Set stdout/stderr to non-blocking
            os.set_blocking(proc.stdout.fileno(), False)
            os.set_blocking(proc.stderr.fileno(), False)
            sel.register(proc.stdout, selectors.EVENT_READ, "stdout")
            sel.register(proc.stderr, selectors.EVENT_READ, "stderr")
            open_count = 2
            while open_count > 0:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        yield from _abort_stream_on_timeout()
                else:
                    remaining = None
                events = sel.select(timeout=remaining)
                if not events:
                    # select timed out
                    yield from _abort_stream_on_timeout()
                for key, _ in events:
                    data = key.fileobj.read(65536)  # type: ignore[union-attr]
                    if data is None:
                        continue
                    if not data:
                        sel.unregister(key.fileobj)
                        open_count -= 1
                        continue
                    channel = key.data
                    text = data.decode("utf-8", errors="replace")
                    captured[channel].append(text)
                    yield (channel, text)
            wait_timeout = (
                max(0.0, deadline - time.monotonic())
                if deadline is not None
                else None
            )
            try:
                proc.wait(timeout=wait_timeout)
            except subprocess.TimeoutExpired:
                yield from _abort_stream_on_timeout()
            self._release_successful_exec_scope(scope)
            scope_finalized = True
            yield ("exit", str(proc.returncode))
        finally:
            if sel is not None:
                sel.close()
            self._unregister_active_exec(sandbox_id, proc)
            if not scope_finalized:
                if proc.poll() is None:
                    _, _, cleanup_error = self._abort_exec_process(
                        proc,
                        scope,
                        command=command,
                        timeout_s=timeout_s,
                    )
                    if cleanup_error is not None:
                        logger.error("Streaming exec disconnect cleanup failed: %s", cleanup_error)
                else:
                    self._release_successful_exec_scope(scope)
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
            self._mark_isolated_exec_filesystem_changed(sandbox_id, scope)

    def _record_exec_action(
        self,
        sandbox_id: SandboxId,
        *,
        argv: list[str],
        cwd: str | None,
        env: dict[str, object] | None,
        user: str | None,
        timeout_s: float | None,
        capture_output: bool,
        returncode: int | None,
        duration_ms: float,
        stdout: str | None,
        stderr: str | None,
        started_at: str,
        timed_out: bool = False,
    ) -> None:
        """Best-effort action-journal record; never breaks exec."""
        recorder = self.action_recorder
        if recorder is None:
            return
        try:
            recorder.record_exec(
                sandbox_id,
                argv=argv,
                cwd=cwd,
                env=env,
                user=user,
                timeout_s=timeout_s,
                capture_output=capture_output,
                returncode=returncode,
                duration_ms=duration_ms,
                stdout=stdout,
                stderr=stderr,
                started_at=started_at,
                finished_at=utc_now().isoformat(),
                timed_out=timed_out,
            )
        except Exception:
            logger.exception("Action journal record_exec failed for %s", sandbox_id)

    def _record_lifecycle_action(
        self,
        sandbox_id: SandboxId,
        event: str,
        *,
        metadata: dict[str, object] | None = None,
    ) -> None:
        recorder = self.action_recorder
        if recorder is None:
            return
        try:
            recorder.record_lifecycle(sandbox_id, event, metadata=metadata)
        except Exception:
            logger.exception("Action journal record_lifecycle failed for %s", sandbox_id)

    def cancel_active_execs(self, sandbox_id: SandboxId, *, timeout_s: float = 2.0) -> int:
        """Terminate all in-flight `runc exec` subprocesses targeting
        `sandbox_id`. Returns the count of subprocesses signaled.

        Used by the spot preemption flow so CRIU can dump the container
        without hitting the half-stream unix-socket abort caused by
        runc-exec stdio sockets crossing the container boundary.
        Timeout-isolated exec payloads have their own cgroup; untimed ones use
        the pid-file process tree. Drain the available scope first so
        descendants cannot outlive the host-side runc client, then terminate
        the client to close its stdio sockets before CRIU runs."""
        with self._active_execs_lock:
            entries = list(self._active_execs.get(sandbox_id, {}).items())
            persistent_scopes = list(self._active_persistent_execs.get(sandbox_id, set()))
        for p_scope in persistent_scopes:
            if p_scope.cgroup_path is not None:
                try:
                    self._terminate_exec_payload(p_scope, grace_s=timeout_s)
                except Exception:
                    logger.exception(
                        "Failed to drain active persistent exec cgroup sandbox=%s cgroup=%s",
                        sandbox_id,
                        p_scope.cgroup_path,
                    )
        quiesced = self._guest_agents.quiesce(sandbox_id)
        if not entries:
            return quiesced + len(persistent_scopes)
        for proc, scope in entries:
            try:
                self._terminate_exec_payload(scope, grace_s=timeout_s)
            except Exception:
                logger.exception(
                    "Failed to drain active exec payload sandbox=%s cgroup=%s",
                    sandbox_id,
                    scope.cgroup_path,
                )
            try:
                proc.terminate()
            except Exception:
                pass
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        for proc, _scope in entries:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining if remaining > 0 else 0.05)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            except Exception:
                pass
        return len(entries) + quiesced + len(persistent_scopes)

    def resilient_exec(
        self,
        sandbox_id: SandboxId,
        argv: list[str],
        *,
        cwd: str | None = None,
        env: dict[str, object] | None = None,
        user: str | None = None,
        timeout_s: float | None = None,
        capture_output: bool = True,
    ) -> SandboxExecResult:
        if not capture_output:
            raise ValueError("resilient_exec currently only supports attached capture_output=True mode")
        attempt = 0
        while True:
            attempt += 1
            result = self.exec(
                sandbox_id,
                argv,
                cwd=cwd,
                env=env,
                user=user,
                timeout_s=timeout_s,
                capture_output=capture_output,
            )
            if result.returncode == 0:
                return result
            if not self._is_retriable_resilient_exec_failure(sandbox_id, result):
                return result
            logger.warning(
                "Retrying resilient exec after sandbox interruption sandbox=%s attempt=%d command=%s",
                sandbox_id,
                attempt,
                " ".join(argv),
            )
            self._wait_for_runtime_running(sandbox_id, timeout_s=_RESILIENT_EXEC_RECOVERY_TIMEOUT_S)

    def _is_retriable_resilient_exec_failure(self, sandbox_id: SandboxId, result: SandboxExecResult) -> bool:
        stderr = result.stderr.lower()
        stdout = result.stdout.lower()
        if any(fragment in stderr or fragment in stdout for fragment in _RESILIENT_EXEC_RETRYABLE_ERROR_FRAGMENTS):
            return True
        try:
            runtime_state = self.inspect_runtime(sandbox_id)
        except Exception:
            logger.debug(
                "Treating exec failure as retriable because runtime inspection failed sandbox=%s",
                sandbox_id,
                exc_info=True,
            )
            return True
        return runtime_state.status.lower() in {"missing", "stopped"}

    def _wait_for_runtime_running(self, sandbox_id: SandboxId, *, timeout_s: float) -> None:
        deadline = time.monotonic() + max(1.0, timeout_s)
        while time.monotonic() < deadline:
            runtime_state = self.inspect_runtime(sandbox_id)
            if runtime_state.status.lower() == "running" and runtime_state.is_running:
                return
            time.sleep(0.2)
        raise RuntimeError(
            f"timed out waiting for sandbox {sandbox_id} to recover for resilient exec after {timeout_s:.1f}s"
        )

    def checkpoint_process(
        self,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
        *,
        leave_running: bool,
        parent_checkpoint_id: CheckpointId | None = None,
    ) -> RuntimeOperationStatus:
        with self._guest_agents.quiesce_scope(sandbox_id):
            image_path = Path(self.process_checkpoint_location(sandbox_id, checkpoint_id) or "")
            work_path = self.process_work_path(sandbox_id, checkpoint_id)
            image_path.mkdir(parents=True, exist_ok=True)
            work_path.mkdir(parents=True, exist_ok=True)

            parent_image_path = self._resolve_parent_pre_dump_path(
                sandbox_id=sandbox_id,
                parent_checkpoint_id=parent_checkpoint_id,
            )
            command = self._build_checkpoint_command(
                sandbox_id=sandbox_id,
                image_path=image_path,
                work_path=work_path,
                leave_running=leave_running,
                pre_dump=False,
                parent_image_path=parent_image_path,
            )
            metadata: dict[str, object] = {
                "phase": "process_checkpoint",
                "runtime": self.name,
                "image_path": str(image_path),
                "work_path": str(work_path),
                "bundle_path": str(self.bundle_path_for(sandbox_id)),
                "state_root": str(self._paths.state_root),
                "leave_running": leave_running,
            }
            if parent_checkpoint_id is not None:
                metadata["parent_checkpoint_id"] = str(parent_checkpoint_id)
                metadata["parent_image_path"] = str(parent_image_path)
                metadata["process_kind"] = "incremental"
            status = self._run_status(
                command,
                operation="sandbox.checkpoint_process",
                sandbox_id=sandbox_id,
                checkpoint_id=checkpoint_id,
                metadata=metadata,
            )
            size_bytes, file_count = self._summarize_directory(image_path)
            return replace(
                status,
                metadata={
                    **status.metadata,
                    "checkpoint_scope": "process_only",
                    "process_checkpoint_size_bytes": size_bytes,
                    "process_checkpoint_file_count": file_count,
                },
            )

    def pre_dump_process(
        self,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
        *,
        parent_checkpoint_id: CheckpointId | None = None,
    ) -> RuntimeOperationStatus:
        with self._guest_agents.quiesce_scope(sandbox_id):
            image_path = Path(self.pre_dump_location(sandbox_id, checkpoint_id) or "")
            work_path = self.pre_dump_work_path(sandbox_id, checkpoint_id)
            image_path.mkdir(parents=True, exist_ok=True)
            work_path.mkdir(parents=True, exist_ok=True)

            parent_image_path = self._resolve_parent_pre_dump_path(
                sandbox_id=sandbox_id,
                parent_checkpoint_id=parent_checkpoint_id,
            )
            command = self._build_checkpoint_command(
                sandbox_id=sandbox_id,
                image_path=image_path,
                work_path=work_path,
                leave_running=True,
                pre_dump=True,
                parent_image_path=parent_image_path,
            )
            metadata: dict[str, object] = {
                "phase": "process_pre_dump",
                "runtime": self.name,
                "image_path": str(image_path),
                "work_path": str(work_path),
                "bundle_path": str(self.bundle_path_for(sandbox_id)),
                "state_root": str(self._paths.state_root),
            }
            if parent_checkpoint_id is not None:
                metadata["parent_checkpoint_id"] = str(parent_checkpoint_id)
                metadata["parent_image_path"] = str(parent_image_path)
            status = self._run_status(
                command,
                operation="sandbox.pre_dump_process",
                sandbox_id=sandbox_id,
                checkpoint_id=checkpoint_id,
                metadata=metadata,
            )
            size_bytes, file_count = self._summarize_directory(image_path)
            return replace(
                status,
                metadata={
                    **status.metadata,
                    "checkpoint_scope": "process_pre_dump",
                    "pre_dump_size_bytes": size_bytes,
                    "pre_dump_file_count": file_count,
                },
            )

    def _build_checkpoint_command(
        self,
        *,
        sandbox_id: SandboxId,
        image_path: Path,
        work_path: Path,
        leave_running: bool,
        pre_dump: bool,
        parent_image_path: Path | None,
    ) -> list[str]:
        command = [
            self._runtime_bin,
            "--root",
            str(self._paths.state_root),
            "checkpoint",
            "--image-path",
            str(image_path),
            "--work-path",
            str(work_path),
        ]
        if pre_dump:
            # --pre-dump implies the container keeps running and enables
            # CRIU's track-mem so the next dump can be incremental. runc
            # rejects a combined --pre-dump and --leave-running=false, so
            # we omit --leave-running entirely in this branch.
            command.append("--pre-dump")
        else:
            command.append(f"--leave-running={'true' if leave_running else 'false'}")
        if parent_image_path is not None:
            # runc's --parent-path is resolved relative to --image-path's
            # directory; CRIU then writes a `parent` symlink into the new
            # image dir so restore walks the chain automatically.
            rel = os.path.relpath(parent_image_path, image_path)
            command.extend(["--parent-path", rel])
        command.extend(self._checkpoint_optional_args())
        command.append(str(sandbox_id))
        return command

    def _resolve_parent_pre_dump_path(
        self,
        *,
        sandbox_id: SandboxId,
        parent_checkpoint_id: CheckpointId | None,
    ) -> Path | None:
        if parent_checkpoint_id is None:
            return None
        parent = Path(self.pre_dump_location(sandbox_id, parent_checkpoint_id) or "")
        if not parent.exists():
            raise FileNotFoundError(
                f"parent pre-dump directory missing for incremental checkpoint: "
                f"sandbox={sandbox_id} parent={parent_checkpoint_id} path={parent}"
            )
        return parent

    def restore_process(
        self,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
        *,
        lazy_pages: bool | None = None,
    ) -> RuntimeOperationStatus:
        with self._guest_agents.quiesce_scope(sandbox_id, clear_unsupported=True):
            # Per-call override for fork-style restores that want a fast return
            # (Sandbox.fork(lazy=True)) without flipping the configured default.
            resolved_lazy_pages = self._restore_options.lazy_pages if lazy_pages is None else bool(lazy_pages)
            image_path = Path(self.process_checkpoint_location(sandbox_id, checkpoint_id) or "")
            work_path = self.process_work_path(sandbox_id, checkpoint_id)
            image_path.mkdir(parents=True, exist_ok=True)
            work_path.mkdir(parents=True, exist_ok=True)
            lazy_daemon_pid: int | None = None
            if resolved_lazy_pages:
                lazy_daemon_pid = self._spawn_lazy_pages_daemon(
                    sandbox_id=sandbox_id,
                    checkpoint_id=checkpoint_id,
                    image_path=image_path,
                    work_path=work_path,
                )
            command = [self._runtime_bin, "--root", str(self._paths.state_root), "restore"]
            if self._restore_options.detach:
                command.append("-d")
            command.extend(
                ["--bundle", str(self.bundle_path_for(sandbox_id)), "--image-path", str(image_path), "--work-path", str(work_path)]
            )
            command.extend(self._restore_optional_args(lazy_pages=resolved_lazy_pages))
            command.append(str(sandbox_id))
            try:
                return self._run_status(
                    command,
                    operation="sandbox.restore_process",
                    sandbox_id=sandbox_id,
                    checkpoint_id=checkpoint_id,
                    metadata={
                        "phase": "process_restore",
                        "runtime": self.name,
                        "image_path": str(image_path),
                        "work_path": str(work_path),
                        "bundle_path": str(self.bundle_path_for(sandbox_id)),
                        "state_root": str(self._paths.state_root),
                        "lazy_pages": resolved_lazy_pages,
                        "lazy_pages_daemon_pid": lazy_daemon_pid,
                    },
                )
            except Exception:
                # Restore raised before _run_status could return. Reap the daemon
                # so it doesn't leak after a fork-prep failure.
                if lazy_daemon_pid is not None:
                    self.reap_lazy_pages_daemon(lazy_daemon_pid)
                raise

    def _spawn_lazy_pages_daemon(
        self,
        *,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
        image_path: Path,
        work_path: Path,
    ) -> int | None:
        """Start ``criu lazy-pages -D <image_path> -W <work_path>`` and wait
        for the unix socket it writes (``lazy-pages.socket``) to appear in
        the work dir, since ``runc restore --lazy-pages`` invokes CRIU which
        connects to that socket on first userfaultfd page fault. Without
        this, restore aborts with ``Error (criu/uffd.c): connect to
        lazy-pages.socket failed: No such file or directory``.

        Returns the daemon PID on success, or None when spawn or socket
        wait fails — caller is responsible for falling back (or letting
        the restore fail with a clear error).
        """
        log_path = work_path / "lazy-pages.log"
        daemon_cmd = [
            "criu",
            "lazy-pages",
            "-D",
            str(image_path),
            "-W",
            str(work_path),
        ]
        try:
            log_handle = open(log_path, "ab")
        except OSError as exc:
            logger.warning(
                "Could not open lazy-pages log path=%s: %s",
                log_path,
                exc,
            )
            return None
        try:
            proc = subprocess.Popen(
                daemon_cmd,
                stdout=log_handle,
                stderr=log_handle,
                close_fds=True,
            )
        except OSError as exc:
            logger.warning(
                "Failed to spawn criu lazy-pages daemon sandbox=%s checkpoint=%s: %s",
                sandbox_id,
                checkpoint_id,
                exc,
            )
            log_handle.close()
            return None
        finally:
            # Once spawned, Popen has the fd; we can drop our copy. (The
            # daemon will continue writing through Popen's inherited fd.)
            log_handle.close()
        socket_path = work_path / "lazy-pages.socket"
        # Poll for the socket. CRIU usually creates it within a few ms; cap
        # the wait so a misconfigured daemon doesn't wedge fork prep forever.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if socket_path.exists():
                logger.debug(
                    "criu lazy-pages daemon ready sandbox=%s checkpoint=%s pid=%d socket=%s",
                    sandbox_id,
                    checkpoint_id,
                    proc.pid,
                    socket_path,
                )
                self._register_lazy_pages_daemon(
                    pid=proc.pid,
                    sandbox_id=sandbox_id,
                    checkpoint_id=checkpoint_id,
                    image_path=image_path,
                    work_path=work_path,
                )
                return proc.pid
            if proc.poll() is not None:
                logger.warning(
                    "criu lazy-pages daemon exited before socket appeared "
                    "sandbox=%s checkpoint=%s pid=%d rc=%s log=%s",
                    sandbox_id,
                    checkpoint_id,
                    proc.pid,
                    proc.returncode,
                    log_path,
                )
                return None
            time.sleep(0.02)
        logger.warning(
            "Timed out waiting for criu lazy-pages socket sandbox=%s checkpoint=%s pid=%d socket=%s",
            sandbox_id,
            checkpoint_id,
            proc.pid,
            socket_path,
        )
        # Best-effort kill so we don't leave a stuck daemon behind.
        self.reap_lazy_pages_daemon(proc.pid)
        return None

    def _register_lazy_pages_daemon(
        self,
        *,
        pid: int,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
        image_path: Path,
        work_path: Path,
    ) -> None:
        handle = _LazyPagesDaemonHandle(
            pid=pid,
            sandbox_id=sandbox_id,
            checkpoint_id=checkpoint_id,
            image_path=image_path.resolve(),
            work_path=work_path,
        )
        with self._lazy_pages_lock:
            self._lazy_pages_daemons[pid] = handle

    def reap_lazy_pages_daemon(self, pid: int | None) -> None:
        """Idempotent SIGTERM→SIGKILL of a previously-spawned lazy-pages
        daemon. Safe to call with None or after the daemon has already
        exited on its own (CRIU's lazy-pages exits once all pages have
        been faulted in by the restored process). Also unregisters the
        daemon from the runtime's tracking so storage retention can
        prune the previously-protected runtime tree."""
        if pid is None:
            return
        try:
            os.kill(pid, 15)  # SIGTERM
        except ProcessLookupError:
            self._unregister_lazy_pages_daemon(pid)
            return
        except OSError as exc:
            logger.debug("Failed to SIGTERM lazy-pages daemon pid=%d: %s", pid, exc)
            self._unregister_lazy_pages_daemon(pid)
            return
        # Brief grace, then SIGKILL if still alive.
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                self._unregister_lazy_pages_daemon(pid)
                return
            time.sleep(0.05)
        try:
            os.kill(pid, 9)  # SIGKILL
        except ProcessLookupError:
            pass
        except OSError as exc:
            logger.debug("Failed to SIGKILL lazy-pages daemon pid=%d: %s", pid, exc)
        self._unregister_lazy_pages_daemon(pid)

    def _unregister_lazy_pages_daemon(self, pid: int) -> None:
        with self._lazy_pages_lock:
            self._lazy_pages_daemons.pop(pid, None)

    def _live_lazy_pages_daemons(self) -> list[_LazyPagesDaemonHandle]:
        """Snapshot the registry, dropping any entries whose PID is no
        longer alive. CRIU lazy-pages exits cleanly once all pages have
        been faulted in by the restored process; we may therefore have
        stale entries the explicit ``reap_lazy_pages_daemon`` path never
        reached. Pruning here keeps ``runtime_image_path_in_use`` from
        falsely reporting an image dir as in-use after its daemon is
        already gone."""
        with self._lazy_pages_lock:
            handles = list(self._lazy_pages_daemons.values())
        live: list[_LazyPagesDaemonHandle] = []
        for handle in handles:
            try:
                os.kill(handle.pid, 0)
            except ProcessLookupError:
                self._unregister_lazy_pages_daemon(handle.pid)
                continue
            except OSError:
                # EPERM etc. — assume alive; we cannot prove otherwise.
                pass
            live.append(handle)
        return live

    def runtime_image_path_in_use(self, path: Path) -> bool:
        """Predicate the storage layer consults before pruning a runtime
        checkpoint tree (``LocalCheckpointManager._delete_process_runtime_paths``).
        Returns True when ``path`` (or one of its ancestors) is the image
        source for an in-flight ``criu lazy-pages`` daemon. The kernel
        will SIGBUS the restored process if its on-disk page source
        disappears mid-fault; deferring the prune until the daemon
        exits is the difference between a clean retention cycle and a
        fork crash. Resolves symlinks on both sides so a fork's
        chain-shared symlink into a source's ancestor still matches."""
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError):
            resolved = path
        for handle in self._live_lazy_pages_daemons():
            try:
                # `is_relative_to` (Python 3.9+) treats equality as a
                # match too, so a daemon whose image_path IS `resolved`
                # also returns True.
                if handle.image_path == resolved or handle.image_path.is_relative_to(resolved):
                    return True
                if resolved.is_relative_to(handle.image_path):
                    return True
            except (OSError, ValueError):
                continue
        return False

    def process_checkpoint_location(
        self,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
    ) -> str | None:
        return str(self._paths.checkpoint_root / str(sandbox_id) / str(checkpoint_id) / "process")

    def pre_dump_location(
        self,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
    ) -> str | None:
        return str(self._paths.checkpoint_root / str(sandbox_id) / str(checkpoint_id) / "pre_dump")

    def link_ancestor_pre_dump(
        self,
        source_sandbox_id: SandboxId,
        target_sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
    ) -> bool:
        source_dir = self._paths.checkpoint_root / str(source_sandbox_id) / str(checkpoint_id)
        if not source_dir.exists():
            raise FileNotFoundError(
                f"source checkpoint runtime dir missing for ancestor link: "
                f"source={source_sandbox_id} target={target_sandbox_id} "
                f"checkpoint={checkpoint_id} path={source_dir}"
            )
        target_dir = self._paths.checkpoint_root / str(target_sandbox_id) / str(checkpoint_id)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        if target_dir.is_symlink():
            target_dir.unlink()
        elif target_dir.exists():
            # An earlier copy-mode fork prep may have populated this path.
            # Reclaim it so the symlink takes precedence on retry.
            shutil.rmtree(target_dir)
        rel = os.path.relpath(source_dir, target_dir.parent)
        os.symlink(rel, target_dir)
        logger.debug(
            "Linked ancestor checkpoint runtime dir source=%s target=%s "
            "checkpoint=%s (target=%s -> %s)",
            source_sandbox_id,
            target_sandbox_id,
            checkpoint_id,
            target_dir,
            rel,
        )
        return True

    def materialize_linked_pre_dumps(self, sandbox_id: SandboxId) -> int:
        sandbox_root = self._paths.checkpoint_root / str(sandbox_id)
        if not sandbox_root.exists():
            return 0
        materialized = 0
        for entry in sandbox_root.iterdir():
            if not entry.is_symlink():
                continue
            try:
                resolved = entry.resolve(strict=True)
            except FileNotFoundError:
                logger.warning(
                    "Skipping dangling pre-dump symlink during materialization: %s",
                    entry,
                )
                continue
            tmp = entry.with_name(entry.name + ".materializing")
            if tmp.exists():
                shutil.rmtree(tmp)
            shutil.copytree(resolved, tmp, symlinks=True)
            entry.unlink()
            tmp.replace(entry)
            materialized += 1
        if materialized:
            logger.info(
                "Materialized %d linked pre-dump dir(s) under sandbox=%s",
                materialized,
                sandbox_id,
            )
        return materialized

    def pre_dump_work_path(self, sandbox_id: SandboxId, checkpoint_id: CheckpointId) -> Path:
        return self._paths.checkpoint_root / str(sandbox_id) / str(checkpoint_id) / "pre_dump_work"

    def checkpoint_filesystem(
        self,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
    ) -> RuntimeOperationStatus:
        return self._fs.checkpoint_filesystem(sandbox_id, checkpoint_id)

    def restore_filesystem(
        self,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
    ) -> RuntimeOperationStatus:
        return self._fs.restore_filesystem(sandbox_id, checkpoint_id)

    def filesystem_checkpoint_metadata(
        self,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
    ) -> dict[str, object]:
        return self._fs.filesystem_checkpoint_metadata(sandbox_id, checkpoint_id)

    def changeset_since(
        self,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
    ) -> list[ChangesetEntry]:
        return self._fs.changeset_since(sandbox_id, checkpoint_id)

    def snapshot_content_root(
        self,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
    ) -> Path:
        return self._fs.snapshot_content_root(sandbox_id, checkpoint_id)

    def delete_runtime(
        self,
        sandbox_id: SandboxId,
        *,
        force: bool = True,
        ignore_missing: bool = True,
    ) -> None:
        with self._guest_agents.quiesce_scope(sandbox_id, clear_unsupported=True):
            self._invalidate_cgroup_path_cache(sandbox_id)
            command = [self._runtime_bin, "--root", str(self._paths.state_root), "delete"]
            if force:
                command.append("-f")
            command.append(str(sandbox_id))
            result = self._run_command(
                command,
                operation="sandbox.runtime_delete",
                sandbox_id=sandbox_id,
                check=not ignore_missing,
            )
            if result.returncode != 0 and ignore_missing:
                stderr = result.stderr.strip()
                if "container init still running" in stderr:
                    logger.warning(
                        "Runtime delete reported a still-running init process; sending KILL and retrying delete sandbox=%s",
                        sandbox_id,
                    )
                    kill_command = [self._runtime_bin, "--root", str(self._paths.state_root), "kill", str(sandbox_id), "KILL"]
                    kill_result = self._run_command(
                        kill_command,
                        operation="sandbox.runtime_kill_force",
                        sandbox_id=sandbox_id,
                        check=False,
                    )
                    kill_stderr = kill_result.stderr.strip()
                    if (
                        kill_result.returncode != 0
                        and "does not exist" not in kill_stderr
                        and "container not found" not in kill_stderr
                        and "container not running" not in kill_stderr
                    ):
                        raise RuntimeError(
                            f"command failed ({kill_result.returncode}): {' '.join(kill_command)}"
                            f"\nstdout: {kill_result.stdout.strip()}"
                            f"\nstderr: {kill_stderr}"
                        )
                    result = self._run_command(
                        command,
                        operation="sandbox.runtime_delete_retry",
                        sandbox_id=sandbox_id,
                        check=False,
                    )
                    stderr = result.stderr.strip()
                if result.returncode != 0 and "does not exist" not in stderr and "container not found" not in stderr:
                    raise RuntimeError(
                        f"command failed ({result.returncode}): {' '.join(command)}"
                        f"\nstdout: {result.stdout.strip()}"
                        f"\nstderr: {stderr}"
                    )
            description = self._try_describe(sandbox_id)
            if description is not None:
                self._update_description(replace(description, status="stopped"))

    def destroy_filesystem_dataset(self, sandbox_id: SandboxId) -> None:
        description = self._try_describe(sandbox_id)
        dataset = None if description is None else str(description.metadata.get("zfs_dataset", "")) or None
        if not dataset:
            dataset = self._fs.default_dataset_name(sandbox_id)
        self._fs.destroy_filesystem_dataset(sandbox_id, dataset)

    def start_background_maintenance(self) -> None:
        self._fs.sweep_trash_async()

    def wait_for_pending_destroys(self, timeout: float = 30.0) -> bool:
        return self._fs.wait_for_pending_destroys(timeout=timeout)

    def close(self, timeout: float = 30.0) -> bool:
        self._guest_agents.quiesce_all()
        return self._fs.close(timeout=timeout)

    def destroy_filesystem_ref(self, fs_ref: str) -> None:
        self._fs.destroy_snapshot_ref(fs_ref)

    def promote_filesystem_dataset(self, sandbox_id: SandboxId) -> None:
        self._fs.promote_filesystem_dataset(sandbox_id)

    def clone_filesystem_snapshot(
        self,
        source_sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
        target_sandbox_id: SandboxId,
        *,
        target_rootfs_path: Path,
    ) -> str:
        return self._fs.clone_filesystem_snapshot(
            source_sandbox_id,
            checkpoint_id,
            target_sandbox_id,
            target_rootfs_path=target_rootfs_path,
        )

    def bundle_path_for(self, sandbox_id: SandboxId) -> Path:
        description = self._try_describe(sandbox_id)
        if description is None:
            return self._paths.bundle_root / str(sandbox_id)
        return Path(str(description.metadata.get("bundle_path", self._paths.bundle_root / str(sandbox_id))))

    def rootfs_path_for(self, sandbox_id: SandboxId) -> Path:
        description = self._try_describe(sandbox_id)
        if description is None:
            return self.bundle_path_for(sandbox_id) / "rootfs"
        return Path(str(description.metadata.get("rootfs_path", self.bundle_path_for(sandbox_id) / "rootfs")))

    def dataset_name_for(self, sandbox_id: SandboxId) -> str:
        description = self._try_describe(sandbox_id)
        if description is None:
            return self._fs.default_dataset_name(sandbox_id)
        return str(description.metadata.get("zfs_dataset", self._fs.default_dataset_name(sandbox_id)))

    def process_work_path(self, sandbox_id: SandboxId, checkpoint_id: CheckpointId) -> Path:
        return self._paths.checkpoint_root / str(sandbox_id) / str(checkpoint_id) / "work"

    def discard_partial_checkpoint(
        self,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId,
    ) -> None:
        # Best-effort cleanup. CRIU may have written ~GB of pages-N.img
        # before the composite checkpoint's other step failed (e.g. zfs
        # snapshot timeout); without this, the partial dir lives on as a
        # manifest-less orphan because LocalCheckpointManager.delete_checkpoint
        # walks artifacts to find runtime paths and we never persisted any
        # artifacts when the step failed.
        process_root = self._paths.checkpoint_root / str(sandbox_id) / str(checkpoint_id)
        if process_root.exists():
            try:
                shutil.rmtree(process_root, ignore_errors=True)
            except Exception:
                logger.exception(
                    "Failed to remove partial checkpoint directory sandbox=%s checkpoint=%s path=%s",
                    sandbox_id,
                    checkpoint_id,
                    process_root,
                )
        self._fs.discard_partial_checkpoint(sandbox_id, checkpoint_id)

    def _persist(self, description: SandboxDescription) -> None:
        path = self._metadata_path(description.sandbox_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(
                json.dumps(
                    {
                        "sandbox_id": str(description.sandbox_id),
                        "runtime_name": description.runtime_name,
                        "status": description.status,
                        "metadata": description.metadata,
                    },
                    sort_keys=True,
                    indent=2,
                ),
                encoding="utf-8",
            )
            tmp.replace(path)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    def _sandbox_ignored_path_prefixes(self, sandbox_id: SandboxId) -> list[str]:
        """Per-sandbox host-side path prefixes that should never count as
        sandbox state changes. Concatenated with `/` so a sandbox-id
        accidental substring of another (e.g. `spec-0` vs `spec-0-spec-1`)
        cannot leak the parent's filter onto the child."""
        sb = str(sandbox_id)
        return [
            f"{self._paths.checkpoint_root}/{sb}/",
            f"{self._paths.bundle_root}/{sb}/",
            f"{self._paths.state_root}/{sb}/",
            f"{self._paths.metadata_root}/{sb}/",
        ]

    def _register_with_host_inspector(self, description: SandboxDescription) -> None:
        if self._host_inspector_client is None:
            return
        per_sandbox_rules = description.metadata.get("host_inspector_ignore_process_rules")
        # Always layer the runtime defaults on top of any per-sandbox rules
        # so CRIU/runc helper writes can't masquerade as sandbox state
        # changes regardless of which agent is running.
        merged_rules: list[dict[str, object]] = [
            dict(rule) for rule in _RUNTIME_DEFAULT_IGNORE_PROCESS_RULES
        ]
        if per_sandbox_rules is not None:
            merged_rules.extend(dict(rule) for rule in per_sandbox_rules)
        # Path-prefix filter for host-side helper writes that get attributed
        # to the sandbox cgroup. Targets the per-sandbox checkpoint/bundle
        # directories CRIU writes `dump.log`/`restore.log` and runc writes
        # state metadata into. The PID-based ignore rule above also covers
        # CRIU, but CRIU's PIDs are short-lived enough that
        # /proc/PID/exe is often gone by the time the daemon classifies the
        # event — the path-prefix filter doesn't depend on the PID still
        # existing and catches the residual writes.
        ignored_path_prefixes = self._sandbox_ignored_path_prefixes(description.sandbox_id)
        per_sandbox_path_prefixes = description.metadata.get("host_inspector_ignored_path_prefixes")
        if isinstance(per_sandbox_path_prefixes, list):
            for item in per_sandbox_path_prefixes:
                if isinstance(item, str) and item and item not in ignored_path_prefixes:
                    ignored_path_prefixes.append(item)
        for attempt in range(1, _HOST_INSPECTOR_REGISTER_ATTEMPTS + 1):
            try:
                self._host_inspector_client.register_sandbox(
                    description.sandbox_id,
                    self.name,
                    str(description.sandbox_id),
                    ignore_process_rules=merged_rules,
                    ignored_path_prefixes=ignored_path_prefixes,
                )
                return
            except Exception as exc:
                if attempt >= _HOST_INSPECTOR_REGISTER_ATTEMPTS:
                    logger.exception("Failed to register sandbox %s with host inspector", description.sandbox_id)
                    return
                logger.warning(
                    "Host inspector registration attempt %d/%d failed for sandbox %s; retrying: %s",
                    attempt,
                    _HOST_INSPECTOR_REGISTER_ATTEMPTS,
                    description.sandbox_id,
                    exc,
                )
                time.sleep(_HOST_INSPECTOR_REGISTER_RETRY_DELAY_S)

    def _metadata_path(self, sandbox_id: SandboxId) -> Path:
        return self._paths.metadata_root / f"{sandbox_id}.json"

    def _try_describe(self, sandbox_id: SandboxId) -> SandboxDescription | None:
        try:
            return self.describe(sandbox_id)
        except KeyError:
            return None

    def _update_description(self, description: SandboxDescription) -> None:
        with self._lock:
            self._items[description.sandbox_id] = description
        self._persist(description)

    def _run_status(
        self,
        command: list[str],
        *,
        operation: str,
        sandbox_id: SandboxId,
        checkpoint_id: CheckpointId | None = None,
        metadata: dict[str, object] | None = None,
    ) -> RuntimeOperationStatus:
        result = self._run_command(
            command,
            operation=operation,
            sandbox_id=sandbox_id,
            checkpoint_id=checkpoint_id,
            metadata=metadata,
        )
        merged = dict(metadata or {})
        merged["stdout"] = result.stdout.strip()
        merged["stderr"] = result.stderr.strip()
        return RuntimeOperationStatus(executed=True, reason="command_executed", command=result.command, metadata=merged)

    def _run_command(
        self,
        command: list[str],
        *,
        operation: str,
        sandbox_id: SandboxId | None = None,
        checkpoint_id: CheckpointId | None = None,
        cwd: Path | None = None,
        check: bool = True,
        expected_error_substrings: tuple[str, ...] = (),
        metadata: dict[str, object] | None = None,
        timeout_seconds: float | None = None,
    ) -> CommandResult:
        operation_context = start_operation(
            self._telemetry,
            operation,
            self._command_attributes(
                operation=operation,
                command=command,
                sandbox_id=sandbox_id,
                checkpoint_id=checkpoint_id,
                metadata={**(metadata or {}), "cwd": None if cwd is None else str(cwd)},
            ),
        )
        result = self._runner.run(command, cwd=cwd, timeout_seconds=timeout_seconds)
        stderr = result.stderr.strip()
        stdout = result.stdout.strip()
        success = result.returncode == 0
        duration_ms = operation_context.finish(
            status="succeeded" if success else "failed",
            attributes=self._command_finish_attributes(
                success=success,
                returncode=result.returncode,
                stdout=stdout,
                stderr=stderr,
            ),
        )
        self._telemetry.emit_metric(
            "sandbox.command_duration_ms",
            duration_ms,
            self._command_metric_attributes(
                operation=operation,
                command=command,
                sandbox_id=sandbox_id,
                checkpoint_id=checkpoint_id,
                success=success,
                returncode=result.returncode,
                metadata={**(metadata or {}), "cwd": None if cwd is None else str(cwd)},
                stdout=stdout,
                stderr=stderr,
            ),
        )
        self._telemetry.emit_event(
            "sandbox.command",
            self._command_metric_attributes(
                operation=operation,
                command=command,
                sandbox_id=sandbox_id,
                checkpoint_id=checkpoint_id,
                success=success,
                returncode=result.returncode,
                metadata={**(metadata or {}), "cwd": None if cwd is None else str(cwd)},
                stdout=stdout,
                stderr=stderr,
            ),
        )
        if not success and check:
            expected_error = any(fragment in stderr for fragment in expected_error_substrings)
            log_fn = logger.info if expected_error else logger.error
            message = (
                "Runtime command returned expected non-zero rc=%d command=%s stdout=%s stderr=%s"
                if expected_error
                else "Runtime command failed rc=%d command=%s stdout=%s stderr=%s"
            )
            log_fn(
                message,
                result.returncode,
                " ".join(command),
                stdout,
                stderr,
            )
            raise RuntimeError(
                f"command failed ({result.returncode}): {' '.join(command)}"
                f"\nstdout: {stdout}"
                f"\nstderr: {stderr}"
            )
        return result

    def _command_attributes(
        self,
        *,
        operation: str,
        command: list[str],
        sandbox_id: SandboxId | None,
        checkpoint_id: CheckpointId | None = None,
        metadata: dict[str, object] | None = None,
    ) -> dict[str, object]:
        attributes = {
            "component": "runtime",
            "operation": operation,
            "command": list(command),
            "sandbox_id": "" if sandbox_id is None else str(sandbox_id),
            "checkpoint_id": "" if checkpoint_id is None else str(checkpoint_id),
            **(metadata or {}),
        }
        return attributes

    def _command_finish_attributes(
        self,
        *,
        success: bool,
        returncode: int,
        stdout: str,
        stderr: str,
    ) -> dict[str, object]:
        attributes: dict[str, object] = {
            "success": success,
            "returncode": int(returncode),
        }
        if telemetry_capture_command_output(self._telemetry) or telemetry_is_detailed(self._telemetry):
            attributes["stdout"] = stdout
            attributes["stderr"] = stderr
        return attributes

    def _command_metric_attributes(
        self,
        *,
        operation: str,
        command: list[str],
        sandbox_id: SandboxId | None,
        checkpoint_id: CheckpointId | None,
        success: bool,
        returncode: int,
        metadata: dict[str, object] | None,
        stdout: str,
        stderr: str,
    ) -> dict[str, object]:
        attributes = self._command_attributes(
            operation=operation,
            command=command,
            sandbox_id=sandbox_id,
            checkpoint_id=checkpoint_id,
            metadata=metadata,
        )
        attributes.update(self._command_finish_attributes(success=success, returncode=returncode, stdout=stdout, stderr=stderr))
        return attributes

    def _checkpoint_optional_args(self) -> list[str]:
        args: list[str] = []
        if self._checkpoint_options.tcp_established:
            args.append("--tcp-established")
        if self._checkpoint_options.shell_job:
            args.append("--shell-job")
        if self._checkpoint_options.tcp_skip_in_flight:
            args.append("--tcp-skip-in-flight")
        if self._checkpoint_options.ext_unix_sk:
            args.append("--ext-unix-sk")
        args.extend(self._checkpoint_options.extra_args)
        return args

    def _restore_optional_args(self, *, lazy_pages: bool | None = None) -> list[str]:
        resolved_lazy_pages = self._restore_options.lazy_pages if lazy_pages is None else bool(lazy_pages)
        args: list[str] = []
        if self._restore_options.tcp_established:
            args.append("--tcp-established")
        if self._restore_options.shell_job:
            args.append("--shell-job")
        if self._restore_options.ext_unix_sk:
            args.append("--ext-unix-sk")
        if resolved_lazy_pages:
            args.append("--lazy-pages")
        args.extend(self._restore_options.extra_args)
        return args

    def _summarize_directory(self, path: Path) -> tuple[int, int]:
        size_bytes = 0
        file_count = 0
        try:
            for root, _, files in os.walk(path):
                for name in files:
                    file_path = Path(root) / name
                    try:
                        size_bytes += file_path.stat().st_size
                        file_count += 1
                    except OSError:
                        continue
        except OSError:
            return 0, 0
        return size_bytes, file_count
