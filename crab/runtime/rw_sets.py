from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable

from .zfs_provider import _is_ephemeral_exec_path, _normalize_exec_write_key

_READ_SYSTEM_NOISE_ROOTS: tuple[str, ...] = (
    "/usr",
    "/lib",
    "/lib32",
    "/lib64",
    "/bin",
    "/sbin",
    "/proc",
    "/sys",
    "/dev",
    "/run",
    "/var/run",
    "/tmp",
    "/var/tmp",
    "/var/cache",
    "/var/log",
)

_READ_SYSTEM_NOISE_EXACT: frozenset[str] = frozenset(
    {
        "/etc/ld.so.cache",
        "/etc/ld.so.preload",
        "/etc/localtime",
    }
)


def kernel_mkdev(st_dev: int) -> int:
    """Encode a userspace ``os.stat().st_dev`` value into the Linux kernel's
    internal 12:20 ``MKDEV(major, minor)`` representation used by
    ``struct super_block::s_dev``."""
    return ((int(os.major(st_dev)) & 0xFFF) << 20) | (int(os.minor(st_dev)) & 0xFFFFF)


def parse_max_rw_keys(raw: object, *, default: int | None = 1024) -> int | None:
    """Parse a configurable RW key-set limit policy value.

    Accepts a positive/non-negative integer, ``None``, or ``"unlimited"``.
    Raises ``ValueError`` for invalid types or negative values.
    """
    if raw is None or raw == "unlimited":
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError("max_rw_keys must be an integer, null, or 'unlimited'")
    if raw < 0:
        raise ValueError("max_rw_keys must be non-negative")
    return int(raw)


def _normalize_workspace_root(workspace_dir: str) -> str:
    stripped = (workspace_dir or "/work").strip("/")
    return f"/{stripped}" if stripped else "/"


def _is_read_system_noise(container_path: str) -> bool:
    if container_path in _READ_SYSTEM_NOISE_EXACT:
        return True
    for root in _READ_SYSTEM_NOISE_ROOTS:
        if container_path == root or container_path.startswith(root + "/"):
            return True
    return False


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _workspace_is_under_tmp(ws: str) -> bool:
    return ws == "/tmp" or ws.startswith("/tmp/") or ws == "/var/tmp" or ws.startswith("/var/tmp/")


def _normalize_exec_write_key_for_workspace(container_path: str, workspace_dir: str) -> str | None:
    if not container_path or not container_path.startswith("/"):
        return None
    ws = _normalize_workspace_root(workspace_dir)
    if ws != "/" and _workspace_is_under_tmp(ws):
        if container_path == ws:
            return None
        if container_path.startswith(ws + "/"):
            return container_path[len(ws) + 1 :]
    return _normalize_exec_write_key(container_path, workspace_dir)


def normalize_exec_read_key(container_path: str, workspace_dir: str) -> str | None:
    """Normalize a read path into a workspace-relative key, suppressing system
    library/runtime noise and ephemeral paths."""
    if not container_path or not container_path.startswith("/"):
        return None
    ws = _normalize_workspace_root(workspace_dir)
    if ws != "/":
        if container_path == ws:
            return None
        if not container_path.startswith(ws + "/"):
            return None
        if not _workspace_is_under_tmp(ws) and _is_ephemeral_exec_path(container_path):
            return None
        return container_path[len(ws) + 1 :]
    if _is_ephemeral_exec_path(container_path) or _is_read_system_noise(container_path):
        return None
    return container_path


def normalize_exec_dir_scan_key(container_path: str, workspace_dir: str) -> str | None:
    """Normalize a directory scan path relative to ``workspace_dir``.

    The workspace root directory itself maps to ``"."`` so top-level ``ls``
    / ``find`` directory predicates are preserved accurately.
    """
    if not container_path or not container_path.startswith("/"):
        return None
    ws = _normalize_workspace_root(workspace_dir)
    if ws != "/":
        if container_path == ws:
            return "."
        if not container_path.startswith(ws + "/"):
            return None
        if not _workspace_is_under_tmp(ws) and _is_ephemeral_exec_path(container_path):
            return None
        return container_path[len(ws) + 1 :]
    if container_path == "/":
        return "."
    if _is_ephemeral_exec_path(container_path) or _is_read_system_noise(container_path):
        return None
    return container_path


def normalize_exec_rw_sets(
    raw_reads: Iterable[str],
    raw_writes: Iterable[str],
    raw_dirs: Iterable[str],
    *,
    workspace_dir: str = "/work",
    max_keys: int | None = 1024,
) -> tuple[list[str], list[str], list[str], bool]:
    """Normalize and bound raw container paths into sorted
    ``(net_read_keys, net_write_keys, dir_scan_keys, truncated)``.

    ``net_write_keys`` preserves full parity with ``parse_exec_zfs_write_keys``
    (workspace-relative inside ``workspace_dir``, leading ``/`` retained for
    non-ephemeral mutations outside ``workspace_dir``). ``net_read_keys`` and
    ``dir_scan_keys`` are strictly scoped to ``workspace_dir`` to eliminate
    dynamic-linker and system-library noise.
    """
    if max_keys is not None and max_keys <= 0:
        return ([], [], [], True)

    reads: set[str] = set()
    writes: set[str] = set()
    dirs: set[str] = set()

    for raw in raw_reads:
        norm = normalize_exec_read_key(str(raw), workspace_dir)
        if norm is None:
            continue
        if _has_control_chars(norm):
            return ([], [], [], True)
        reads.add(norm)
        if max_keys is not None and len(reads) > max_keys:
            return ([], [], [], True)

    for raw in raw_writes:
        norm = _normalize_exec_write_key_for_workspace(str(raw), workspace_dir)
        if norm is None:
            continue
        if _has_control_chars(norm):
            return ([], [], [], True)
        writes.add(norm)
        if max_keys is not None and len(writes) > max_keys:
            return ([], [], [], True)

    for raw in raw_dirs:
        norm = normalize_exec_dir_scan_key(str(raw), workspace_dir)
        if norm is None:
            continue
        if _has_control_chars(norm):
            return ([], [], [], True)
        dirs.add(norm)
        if max_keys is not None and len(dirs) > max_keys:
            return ([], [], [], True)

    return (sorted(reads), sorted(writes), sorted(dirs), False)


@dataclass(frozen=True)
class ExecRwTrackingOutput:
    net_read_keys: tuple[str, ...]
    net_write_keys: tuple[str, ...]
    dir_scan_keys: tuple[str, ...]
    rw_sets_truncated: bool
    rw_sets_backend: str
    rw_sets_exact: bool
    ringbuf_drops: int
    raw_events: int = 0
    begin_ms: float = 0.0
    end_ms: float = 0.0
