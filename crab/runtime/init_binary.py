from __future__ import annotations

import hashlib
import logging
import os
import platform
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from threading import Lock

if sys.platform != "win32":
    import fcntl
else:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

CRAB_INIT_CONTAINER_PATH = "/.crab-init"
CRAB_INIT_EXECUTABLE_BASENAME = ".crab-init"
CRAB_INIT_ARGS: tuple[str, ...] = (CRAB_INIT_CONTAINER_PATH,)

_FREESTANDING_ARCHES = frozenset({"x86_64", "amd64", "aarch64", "arm64"})
_ARCH_TO_ELF_MACHINE: dict[str, int] = {
    "x86_64": 62,   # EM_X86_64
    "amd64": 62,
    "aarch64": 183, # EM_AARCH64
    "arm64": 183,
}
_ELF_MAGIC = b"\x7fELF"
_ET_EXEC = 2
_PT_LOAD = 1
_PT_DYNAMIC = 2
_PT_INTERP = 3
_PT_NOTE = 4
_PF_X = 1
_NT_GNU_BUILD_ID = 3
_SHA1_BUILD_ID_LEN = 20
_MAX_INIT_ELF_BYTES = 2 * 1024 * 1024

_BUILD_LOCK = Lock()
_WARNED_REASONS: set[str] = set()
_FALLBACK_TEMP_CACHE_DIR: Path | None = None


def _warn_once(reason_key: str, message: str, *args: object) -> None:
    if reason_key in _WARNED_REASONS:
        return
    _WARNED_REASONS.add(reason_key)
    logger.warning(message, *args)


def crab_init_source_path() -> Path:
    return Path(__file__).resolve().parent / "init" / "crab_init.c"


def crab_init_ignore_rules() -> list[dict[str, object]]:
    """Host-inspector process-only ignore rule for `/.crab-init` PID 1.

    `scope="process_only"` moves PID 1 into `ignored_pids` so SIGCHLD reaping
    stack writes never trip `process_changed=True`, while keeping all workload
    processes and filesystem tracking intact. `init_only=True` restricts the
    rule to the container's actual `init_pid` so a non-init workload sharing
    the `.crab-init` basename is never silently dropped from process tracking.
    """
    return [
        {
            "executable_basename": CRAB_INIT_EXECUTABLE_BASENAME,
            "scope": "process_only",
            "init_only": True,
        }
    ]


def sleep_infinity_ignore_rules() -> list[dict[str, object]]:
    """Rules that suppress the legacy `sleep infinity` idle init.

    The shell-wrapped variants (`sh -c sleep infinity` /
    `sh -lc exec sleep infinity`) have `"sleep infinity"` as one argv element,
    so the joined-by-null cmdline contains the literal string — the first rule
    catches both the pre-exec shell pid and any case where the shell does NOT
    exec into sleep. The second rule catches the sleep child (whether forked
    by `sh -c CMD` or produced by the shell `exec`ing its only command), whose
    argv is `("sleep", "infinity")` and therefore does not contain the literal
    phrase.
    """
    return [
        {
            "cmdline_contains": ["sleep infinity"],
            "scope": "process_only",
        },
        {
            "executable_basename": "sleep",
            "cmdline_contains": ["infinity"],
            "scope": "process_only",
        },
    ]


def canonical_init_ignore_rules() -> list[dict[str, object]]:
    """Return `scope="process_only"` ignore rules for both `/.crab-init` and
    legacy `sleep infinity` idle inits."""
    return [
        *crab_init_ignore_rules(),
        *sleep_infinity_ignore_rules(),
    ]


def crab_init_binary_digest(path: Path | None) -> str | None:
    """Return a short sha256 digest of the compiled `crab-init` binary, or None."""
    if path is None:
        return None
    try:
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode) or st.st_size <= 0 or st.st_size > _MAX_INIT_ELF_BYTES:
            return None
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    except OSError:
        return None


def _note_segment_has_sha1_build_id(segment: bytes, endian: str) -> bool:
    """Parse ELF note records in a PT_NOTE segment and check for a 20-byte
    GNU SHA1 build-ID (`owner == b'GNU\\x00'`, `type == NT_GNU_BUILD_ID`)."""
    offset = 0
    total = len(segment)
    while offset + 12 <= total:
        n_namesz, n_descsz, n_type = struct.unpack_from(f"{endian}III", segment, offset)
        offset += 12
        name_aligned = (n_namesz + 3) & ~3
        desc_aligned = (n_descsz + 3) & ~3
        if offset + name_aligned + desc_aligned > total:
            break
        name = segment[offset : offset + n_namesz]
        offset += name_aligned
        desc_end = offset + n_descsz
        if desc_end > total:
            break
        if name == b"GNU\x00" and n_type == _NT_GNU_BUILD_ID and n_descsz == _SHA1_BUILD_ID_LEN:
            return True
        offset += desc_aligned
    return False


def is_valid_static_elf(
    path: Path,
    *,
    expected_arch: str | None = None,
) -> bool:
    """Verify `path` is a safe, native static ELF executable with a SHA1 GNU build-ID."""
    try:
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode):
            return False
        if st.st_size < 64 or st.st_size > _MAX_INIT_ELF_BYTES:
            return False
        data = path.read_bytes()
    except OSError:
        return False

    if len(data) < 64 or data[:4] != _ELF_MAGIC:
        return False

    ei_class = data[4]
    ei_data = data[5]
    expected_class = 2 if struct.calcsize("P") == 8 else 1
    expected_data = 1 if sys.byteorder == "little" else 2
    if ei_class != expected_class or ei_data != expected_data:
        return False
    endian = "<" if ei_data == 1 else ">"

    arch = (expected_arch or platform.machine() or "").lower()
    expected_machine = _ARCH_TO_ELF_MACHINE.get(arch)

    if ei_class == 2:
        # ELF64 header
        e_type, e_machine = struct.unpack_from(f"{endian}HH", data, 16)
        e_entry, e_phoff = struct.unpack_from(f"{endian}QQ", data, 24)
        e_phentsize, e_phnum = struct.unpack_from(f"{endian}HH", data, 54)
        expected_phentsize = 56
    else:
        # ELF32 header
        e_type, e_machine = struct.unpack_from(f"{endian}HH", data, 16)
        e_entry, e_phoff = struct.unpack_from(f"{endian}II", data, 24)
        e_phentsize, e_phnum = struct.unpack_from(f"{endian}HH", data, 42)
        expected_phentsize = 32

    if e_type != _ET_EXEC:
        return False
    if expected_machine is not None and e_machine != expected_machine:
        return False
    if e_phnum == 0 or e_phentsize != expected_phentsize:
        return False
    if e_phoff + e_phnum * e_phentsize > len(data):
        return False

    has_exec_entry_load = False
    has_sha1_build_id = False

    for idx in range(e_phnum):
        ph_off = e_phoff + idx * e_phentsize
        if ei_class == 2:
            p_type, p_flags, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, _p_align = (
                struct.unpack_from(f"{endian}IIQQQQQQ", data, ph_off)
            )
        else:
            p_type, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, p_flags, _p_align = (
                struct.unpack_from(f"{endian}IIIIIIII", data, ph_off)
            )

        if p_type in (_PT_INTERP, _PT_DYNAMIC):
            return False

        if p_offset + p_filesz > len(data):
            return False

        if p_type == _PT_LOAD:
            if p_filesz > p_memsz:
                return False
            if (p_flags & _PF_X) and p_vaddr <= e_entry < p_vaddr + p_filesz:
                has_exec_entry_load = True
        elif p_type == _PT_NOTE:
            if _note_segment_has_sha1_build_id(
                data[p_offset : p_offset + p_filesz], endian
            ):
                has_sha1_build_id = True

    return has_exec_entry_load and has_sha1_build_id


def _is_trusted_cache_dir(path: Path, *, require_private: bool = False) -> bool:
    """Return True iff `path` is a real directory owned by the current uid with
    safe permissions (never a symlink, never group/world writable)."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISDIR(st.st_mode):
        return False
    if st.st_uid != os.getuid():
        return False
    mode = stat.S_IMODE(st.st_mode)
    if require_private:
        if (mode & 0o077) != 0:
            return False
    elif (mode & 0o022) != 0:
        return False
    return os.access(path, os.W_OK | os.X_OK)


def _is_trusted_cached_binary(path: Path, expected_digest: str) -> bool:
    """Validate ownership, permissions, regular-file status, content digest,
    and native static ELF structure of a cached `crab-init` binary."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    if st.st_uid not in (os.getuid(), 0):
        return False
    if (stat.S_IMODE(st.st_mode) & 0o022) != 0:
        return False
    if not os.access(path, os.X_OK):
        return False
    actual_digest = crab_init_binary_digest(path)
    if actual_digest != expected_digest:
        return False
    return is_valid_static_elf(path)


def _ensure_trusted_dir(candidate: Path, *, mode: int, require_private: bool = False) -> bool:
    try:
        st = os.lstat(candidate)
    except FileNotFoundError:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            os.chmod(candidate, mode)
        except OSError:
            return False
        return _is_trusted_cache_dir(candidate, require_private=require_private)
    except OSError:
        return False
    if not stat.S_ISDIR(st.st_mode):
        return False
    return _is_trusted_cache_dir(candidate, require_private=require_private)


def _resolve_writable_cache_dir(explicit: Path | None) -> Path | None:
    global _FALLBACK_TEMP_CACHE_DIR
    if explicit is not None:
        target = Path(explicit)
        return target if _ensure_trusted_dir(target, mode=0o700) else None

    candidates: list[tuple[Path, int, bool]] = []
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        candidates.append((Path(xdg_cache) / "crab" / "init", 0o700, False))
    candidates.append((Path("/var/cache/crab/init"), 0o755, False))
    try:
        candidates.append((Path.home() / ".cache" / "crab" / "init", 0o700, False))
    except RuntimeError:
        pass

    for candidate, mode, require_private in candidates:
        if _ensure_trusted_dir(candidate, mode=mode, require_private=require_private):
            return candidate

    # Last-resort private temp directory: never trust a pre-created /tmp dir
    # owned by another user or with loose permissions.
    if _FALLBACK_TEMP_CACHE_DIR is not None and _is_trusted_cache_dir(
        _FALLBACK_TEMP_CACHE_DIR, require_private=True
    ):
        return _FALLBACK_TEMP_CACHE_DIR
    try:
        created = Path(tempfile.mkdtemp(prefix=f"crab-init-cache-{os.getuid()}-"))
        os.chmod(created, 0o700)
        if _is_trusted_cache_dir(created, require_private=True):
            _FALLBACK_TEMP_CACHE_DIR = created
            return created
    except OSError:
        pass
    return None


def _find_c_compiler() -> str | None:
    for name in ("cc", "gcc", "clang"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _compile_flags(arch: str) -> list[str]:
    if arch.lower() in _FREESTANDING_ARCHES:
        return [
            "-nostdlib",
            "-static",
            "-Os",
            "-fno-stack-protector",
            "-fno-asynchronous-unwind-tables",
            "-Wl,--build-id=sha1",
        ]
    return [
        "-static",
        "-Os",
        "-DCRAB_INIT_LIBC",
        "-Wl,--build-id=sha1",
    ]


def _find_existing_cached_binary(target_dir: Path, prefix: str) -> Path | None:
    try:
        entries = sorted(target_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return None
    for entry in entries:
        name = entry.name
        if not name.startswith(prefix) or name.endswith(".tmp"):
            continue
        suffix = name[len(prefix) :]
        if len(suffix) != 16:
            continue
        if _is_trusted_cached_binary(entry, expected_digest=suffix):
            return entry
    return None


def install_crab_init_into_rootfs(init_bin: Path, rootfs_dir: Path) -> Path:
    """Safely and atomically install `init_bin` at `<rootfs_dir>/.crab-init`.

    Never follows a destination symlink (including escaping or dangling
    symlinks provided by an untrusted container image) and replaces any
    colliding file, symlink, or directory at the target path.
    """
    dest = rootfs_dir / CRAB_INIT_EXECUTABLE_BASENAME
    try:
        dest_st = os.lstat(dest)
    except FileNotFoundError:
        dest_st = None
    if dest_st is not None and stat.S_ISDIR(dest_st.st_mode):
        shutil.rmtree(dest)

    data = init_bin.read_bytes()
    tmp_fd = -1
    tmp_path: Path | None = None
    try:
        tmp_fd, tmp_name = tempfile.mkstemp(
            prefix=".crab-init.",
            suffix=".tmp",
            dir=str(rootfs_dir),
        )
        tmp_path = Path(tmp_name)
        with os.fdopen(tmp_fd, "wb") as handle:
            tmp_fd = -1
            handle.write(data)
        os.chmod(tmp_path, 0o755)
        os.replace(tmp_path, dest)
        tmp_path = None
        return dest
    finally:
        if tmp_fd >= 0:
            try:
                os.close(tmp_fd)
            except OSError:
                pass
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def ensure_crab_init_binary(cache_dir: Path | None = None) -> Path | None:
    """Compile (on demand) and cache the statically linked `crab-init` binary.

    Published cache paths are immutable and content-addressed
    (`crab-init-<arch>-<source_hash>-<binary_hash>`), guarded by both an
    in-process lock and a cross-process `flock`, so concurrent callers never
    observe partial writes or stale pathname collisions.

    Returns the host path to the cached static ELF binary on Linux when a C
    compiler is available, or ``None`` on non-Linux hosts or when compilation
    is unavailable (so callers fall back cleanly to ``sleep infinity``).
    """
    if sys.platform != "linux":
        return None

    source_path = crab_init_source_path()
    try:
        source_bytes = source_path.read_bytes()
    except OSError as exc:
        _warn_once(
            "missing_source",
            "crab-init source %s is unavailable (%s); falling back to sleep infinity",
            source_path,
            exc,
        )
        return None

    arch = platform.machine() or "unknown"
    flags = _compile_flags(arch)
    source_key = hashlib.sha256(
        source_bytes + b"\0" + arch.encode("utf-8") + b"\0" + " ".join(flags).encode("utf-8")
    ).hexdigest()[:16]
    prefix = f"crab-init-{arch}-{source_key}-"

    target_dir = _resolve_writable_cache_dir(cache_dir)
    if target_dir is None:
        _warn_once(
            "unwritable_cache",
            "No trusted writable cache directory available for crab-init; falling back to sleep infinity",
        )
        return None

    existing = _find_existing_cached_binary(target_dir, prefix)
    if existing is not None:
        return existing

    with _BUILD_LOCK:
        existing = _find_existing_cached_binary(target_dir, prefix)
        if existing is not None:
            return existing

        compiler = _find_c_compiler()
        if compiler is None:
            _warn_once(
                "missing_compiler",
                "No C compiler (cc/gcc/clang) found to build crab-init; falling back to sleep infinity",
            )
            return None

        lock_fd = -1
        tmp_fd = -1
        tmp_path: Path | None = None
        try:
            lock_path = target_dir / ".build.lock"
            open_flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
            lock_fd = os.open(lock_path, open_flags, 0o600)
            if fcntl is not None:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)

            # Re-check under cross-process lock in case a sibling process finished.
            existing = _find_existing_cached_binary(target_dir, prefix)
            if existing is not None:
                return existing

            tmp_fd, tmp_name = tempfile.mkstemp(
                prefix=f".{prefix}",
                suffix=".tmp",
                dir=str(target_dir),
            )
            os.close(tmp_fd)
            tmp_fd = -1
            tmp_path = Path(tmp_name)

            cmd = [compiler, *flags, str(source_path), "-o", str(tmp_path)]
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30.0,
                check=False,
            )
            if result.returncode != 0:
                _warn_once(
                    f"compile_failed:{arch}",
                    "Failed to compile crab-init with %s (rc=%d): %s; falling back to sleep infinity",
                    compiler,
                    result.returncode,
                    (result.stderr or result.stdout or "").strip(),
                )
                return None

            if not is_valid_static_elf(tmp_path, expected_arch=arch):
                _warn_once(
                    f"invalid_elf:{arch}",
                    "Compiled crab-init binary at %s failed static ELF validation; falling back to sleep infinity",
                    tmp_path,
                )
                return None

            bin_digest = crab_init_binary_digest(tmp_path)
            if bin_digest is None:
                _warn_once(
                    f"digest_failed:{arch}",
                    "Unable to hash compiled crab-init binary; falling back to sleep infinity",
                )
                return None

            target_path = target_dir / f"{prefix}{bin_digest}"
            os.chmod(tmp_path, 0o755)
            os.replace(tmp_path, target_path)
            tmp_path = None
            return target_path
        except (OSError, subprocess.SubprocessError) as exc:
            _warn_once(
                f"compile_error:{type(exc).__name__}",
                "Unable to build crab-init (%s); falling back to sleep infinity",
                exc,
            )
            return None
        finally:
            if tmp_fd >= 0:
                try:
                    os.close(tmp_fd)
                except OSError:
                    pass
            if tmp_path is not None:
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if lock_fd >= 0:
                try:
                    if fcntl is not None:
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    os.close(lock_fd)
                except OSError:
                    pass
