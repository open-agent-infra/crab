# Per-Command VFS ReadSet / WriteSet / DirScanSet / NegReadSet Consumer Contract (OCC & Step Memoization)

This document defines the exact semantics, soundness boundaries, and consumer preconditions for Crab's per-command eBPF VFS tracking (`track_rw_sets=True`), hardened for optimistic concurrency control (OCC) and step memoization / replay ([crab#13](https://github.com/open-agent-infra/crab/issues/13), [crab#32](https://github.com/open-agent-infra/crab/issues/32)).

---

## 1. Tracked Key Sets & Net-Effect Semantics

When `track_rw_sets=True` runs on a Linux BTF kernel (`rw_sets_backend == "btf_vfs"`), Crab attaches VFS probes inside the command's isolated child cgroup, reduces raw kernel events to per-session Net-Effect sets in C (`fs_monitor.c`), and normalizes/sorts them in Python (`crab/runtime/rw_sets.py`) into four key sets:

| Field | Scope | Net-Effect Semantics |
| :--- | :--- | :--- |
| **`net_read_keys`** | Strictly `workspace_dir`-relative (suppressing `/usr`, `/lib`, `/bin`, `/sbin`, `/etc/ld.so.*`, `/proc`, `/sys`, `/dev`, `/tmp`, `__pycache__`, `.agenux*`) | Pre-existing workspace files, directories (excluding `workspace_dir` root itself), and symlinks whose content, permissions, xattrs/POSIX ACLs (`vfs_getxattr`/`vfs_listxattr`/`vfs_get_acl`), metadata (`stat`/`lstat`/`fstat`/`statx`/`access`/`faccessat`/`openat(..., O_PATH)`), existence (`-EEXIST` from `O_CREAT|O_EXCL`, `mkdir`, `symlink`, `link`), or link target (`readlink`, symlink traversal via `security_inode_follow_link`) were observed before being truncated to zero or replaced by this command. Files created and read in the same command are excluded. Multiply-linked inodes bypass per-inode read deduplication so distinct opened/statted aliases are all recorded. |
| **`neg_read_keys`** | Strictly `workspace_dir`-relative | Pre-existing **absent** paths probed inside `workspace_dir` that returned `-ENOENT` (`stat`, `access`, `readlink`, `getxattr`, `open` without `O_CREAT`). Paths are walked left-to-right under the container rootfs following Linux `link_path_walk()` semantics: symlinks (including symlinks from `/usr` or `/tmp` into `workspace_dir`) are expanded before any following `..`, and traversal stops at the first missing component rather than lexically collapsing past it. Net-Effect rules: `ENOENT -> create` keeps the key in **both** `neg_read_keys` and `net_write_keys`; `create -> unlink -> ENOENT` keeps the key in **neither**; negative lookups are stored independently from mutation state so they never poison pre-existence tracking. |
| **`net_write_keys`** | `workspace_dir`-relative inside `workspace_dir`; **leading `/` retained** for surviving mutations outside `workspace_dir` (e.g., `/etc/...`, `/usr/local/...`, or `/tmp/...` when `include_tmp_writes=True`) | Pre-existing files/symlinks/dirs mutated, truncated, chmod/chown/utimensat/xattr/POSIX-ACL-modified (`notify_change`, `vfs_setxattr`, `vfs_removexattr`, `vfs_set_acl`, `vfs_remove_acl`), zero-copy written (`copy_file_range`, `sendfile`/`splice`, `FICLONE`), writable-`MAP_SHARED`-mmapped or `mprotect(PROT_WRITE)`-upgraded, hardlinked/unlinked (including `st_nlink`/`ctime` mutation on surviving link aliases), renamed, or unlinked, plus newly created entries that still exist when the command exits. Same-command ephemeral files (`create -> write -> unlink`, or atomic `write tmp -> rename -> target`) cancel out cleanly. |
| **`dir_scan_keys`** | Strictly `workspace_dir`-relative (`"."` represents `workspace_dir` itself) | Workspace directories actually enumerated via `iterate_dir` (`getdents`/`getdents64`, e.g., `ls`, `os.listdir`, `find`, `glob`). Opening a directory solely as a `dirfd` for `openat` does **not** pollute `dir_scan_keys`. |

### Exactness Flag (`rw_sets_exact`) & Conservative Downgrades

`rw_sets_exact` is `True` **only** when **all** of the following hold:
1. `rw_sets_backend == "btf_vfs"` and the helper/daemon supports hardened schema v2 (`rw_schema_version >= 2` with `neg_read_keys` populated; non-BTF `tracepoint_fallback` and pre-v2 helpers/daemons always set `rw_sets_exact = False`).
2. `ringbuf_drops == 0` and `uncertain_events == 0` (every event submitted by the session to the BPF ringbuf was drained via the per-session `vfs_session_submitted` counter, with no `dentry_to_path`/`bpf_d_path` failures, no `max_entries_cap` overflow, no pending unmatched inode writes, and no non-UTF-8 / control-character path truncation).
3. `rw_sets_truncated == False` (none of the 4 key sets exceeded `max_rw_keys`).
4. No conservative soundness downgrade fired during the command:
   - **`io_uring_create` (`io_uring_setup`)**: any tracked process initializing an `io_uring` instance conservatively sets `rw_sets_exact = False` because async SQEs may execute outside synchronous task hooks.
   - **Pre-existing hardlink mutation (`__i_nlink > 0` with fewer bound paths than `__i_nlink`)**: mutating an inode with surviving directory links that outnumber the aliases bound in this session—including `open(a) -> unlink(a) -> write/fchmod(fd)` (unhashed dentry) or `unlink(a)` when another pre-existing hardlink alias survives—conservatively sets `rw_sets_exact = False`. (Truly orphaned inodes with `__i_nlink == 0`, and in-command `link(a, b)` followed by `write(b)` where both aliases are bound, keep `rw_sets_exact = True`.)
   - **Directory metadata, xattr, or POSIX ACL mutation**: `chmod`, `chown`, `utimensat`/`touch`, `setxattr`, `removexattr`, `setfacl` (`vfs_set_acl`), or `vfs_remove_acl` on a non-skipped directory conservatively sets `rw_sets_exact = False` because it can alter traversal/access/stat outcomes across the subtree while preserving `net_write_keys` parity with `zfs diff`.
   - **Pre-existing directory rename (`rename(old_dir, new_dir)`) or `RENAME_EXCHANGE` on directories**: conservatively sets `rw_sets_exact = False` because unenumerated pre-existing children may be read under the new path.
   - **Ambiguous negative-lookup or `-EEXIST` resolution**: symlink creation/unlink TOCTOU (including dangling symlink unlinked or renamed away before drain), symlink chain exceeding 40 hops, `RESOLVE_IN_ROOT` / custom lookup root, `/proc/*/fd|cwd|root|exe|map_files` magic-link negative lookups (within the 64-byte `/proc` prefix scan bound and procfs dirfd ancestry), or bind-mounted workspace on a separate device conservatively sets `rw_sets_exact = False`.
   - **Nested bind mounts on distinct devices** or **deferred PID-only attachment** (missing per-exec cgroup v2): conservatively sets `rw_sets_exact = False`.

---

## 2. Exact OCC Conflict Predicate

Given two concurrent transactions $T_a$ and $T_b$ executing against a common base snapshot:

1. **Exactness Precondition (Mandatory)**:
   - If `not (T_a.rw_sets_exact and not T_a.rw_sets_truncated and T_b.rw_sets_exact and not T_b.rw_sets_truncated)`, declare **CONFLICT** (fall back to conservative serialization / abort-and-retry).
2. **External Environment Write Barrier (Leading-`/` Keys)**:
   - Let $E(W) = \{ k \in W \mid k.\text{startswith}("/") \}$.
   - Because `net_read_keys` and `neg_read_keys` suppress read-only system trees (`/usr`, `/lib`, `/etc`, `/tmp`), any non-empty $E(T_a.\text{net\_write\_keys})$ or $E(T_b.\text{net\_write\_keys})$ acts as a **global rootfs write barrier** and MUST be treated as **CONFLICT** with any concurrent transaction sharing the same container environment (e.g., `pip install`, `apt-get`, `/etc` edits, or `/tmp` state when `include_tmp_writes=True`).
3. **Write-Write Conflict**:
   - $T_a.\text{net\_write\_keys} \cap T_b.\text{net\_write\_keys} \neq \emptyset \implies \text{CONFLICT}$.
4. **Read-Write & Negative-Read-Write Conflict**:
   - Let $R^{\text{all}}(T) = T.\text{net\_read\_keys} \cup T.\text{neg\_read\_keys}$.
   - $R^{\text{all}}(T_a) \cap T_b.\text{net\_write\_keys} \neq \emptyset$ **or** $R^{\text{all}}(T_b) \cap T_a.\text{net\_write\_keys} \neq \emptyset \implies \text{CONFLICT}$.
5. **Directory-Scan Predicate Conflict**:
   - For each workspace-relative key $w \in T_b.\text{net\_write\_keys}$, let $\text{parent}(w) = \text{"."}$ if `"/"` not in $w$ else `posixpath.dirname(w)`.
   - If $\text{parent}(w) \in T_a.\text{dir\_scan\_keys}$ or $w \in T_a.\text{dir\_scan\_keys}$ (and symmetrically swapping $a \leftrightarrow b$), declare **CONFLICT** (protects `ls`/`glob`/`find`/import-directory scans against phantom additions, deletions, or renames).
   - If `T_a` scanned a directory $d$ and `T_b` mutated any file under $d$, checking $\text{parent}(w) \in T_a.\text{dir\_scan\_keys}$ is sound for direct child scans (`os.listdir`, `ls d`); if consumers also cache recursive subtree metadata, check all ancestor prefixes of $w$ against `dir_scan_keys`.
6. **Ancestor / Descendant Path Prefix Conflict**:
   - Let $K(T) = T.\text{net\_read\_keys} \cup T.\text{neg\_read\_keys} \cup T.\text{net\_write\_keys} \cup T.\text{dir\_scan\_keys}$ (workspace-relative keys excluding `"."`).
   - If any $w \in T_b.\text{net\_write\_keys}$ is a strict path ancestor prefix of any $k \in K(T_a)$ (`k.startswith(w + "/")`), or any $k \in K(T_a)$ is a strict path ancestor prefix of $w$ (`w.startswith(k + "/")`)—and symmetrically swapping $a \leftrightarrow b$—declare **CONFLICT**.
   - This catches structural directory/file clashes such as `rmdir(d)` vs `create(d/f)`, `mkdir(p)` vs `stat(p/child)`, or replacing a regular file with a directory of the same name.

If none of conditions (1)–(6) hold, $T_a$ and $T_b$ are filesystem-serializable over `workspace_dir` (subject to the isolation assumptions in Section 3).

---

## 3. Step-Memoization & Deterministic Replay Preconditions

To reuse a cached command result `(returncode, stdout, stderr, workspace_delta)` from a prior execution $S$ in a new state $\Sigma$:

1. **Tracking & External Environment Immutability Preconditions**:
   - $S.\text{rw\_sets\_exact} == \text{True}$ and $S.\text{rw\_sets\_truncated} == \text{False}$.
   - $E(S.\text{net\_write\_keys}) == \emptyset$ (no surviving external mutations outside `workspace_dir`).
   - **External rootfs immutability**: because read-only accesses outside `workspace_dir` (e.g., `/etc`, `/usr`, `/lib`, installed toolchains) are suppressed from `net_read_keys`/`neg_read_keys`, replay state $\Sigma$ MUST share the exact same external rootfs state as $S$ (same base image/snapshot, with no intervening commands having $E(W) \neq \emptyset$ or host-injected mutations outside `workspace_dir`). Any external rootfs mutation invalidates cached steps from earlier external epochs.
2. **Invocation Key Equality**:
   - Identical `(argv, cwd, user, normalized_env)` (including `PATH`, `LANG`, `PYTHONPATH`, etc.).
3. **Input & Write-Preimage Fingerprint Validation in $\Sigma$**:
   - For every $k \in S.\text{net\_read\_keys}$: file/symlink $k$ exists in $\Sigma$ with identical file type, permission mode bits, `uid`/`gid`, size, timestamps (`mtime`/`ctime`, when command behavior can inspect them such as `make`/`git`/build caches), content digest (or `readlink` target for symlinks), and xattr digest (if applicable).
   - For every $k \in S.\text{neg\_read\_keys}$: path $k$ does **not** exist (`lstat` returns `ENOENT`) in $\Sigma$.
   - For every $d \in S.\text{dir\_scan\_keys}$: sorted directory entry name list of $d$ in $\Sigma$ matches the recorded listing digest.
   - For every workspace-relative $w \in S.\text{net\_write\_keys}$: validate the pre-execution state of $w$ and its parent directory in $\Sigma$ (existence/absence, file type, and preimage metadata/content when $w$ existed before $S$) so destination-dependent operations (`O_CREAT|O_EXCL`, `mkdir`, `unlink`, `rmdir`, `chmod`, `rename`, or partial overwrites) cannot silently diverge or overwrite unexpected files during replay.
4. **Cross-Command `/tmp` Isolation**:
   - By default (`include_tmp_writes=False`), `/tmp` and `/var/tmp` writes are filtered as ephemeral scratch, and `/tmp` reads are always excluded from `net_read_keys`/`neg_read_keys`.
   - Callers using step memoization or OCC across commands that may share state via `/tmp`—or commands that create or mutate cross-tree hardlinks or symlinks inside `/tmp` aliasing `workspace_dir` paths (e.g., `chmod`/`truncate` through a `/tmp` hardlink alias, or replacing a dangling `/tmp` symlink with a regular file in the same command)—MUST either:
     - Isolate each command with a fresh per-exec `TMPDIR` (recommended; guarantees both read and write isolation with zero false conflicts), **or**
     - Pass `include_tmp_writes=True`, which disables in-kernel `VFS_CFG_SKIP_TMP` and preserves all surviving `/tmp/...` and `/var/tmp/...` writes (including `/tmp/__pycache__`, `.pyc`, `.agenux*`) as leading-`/` external write barriers in `net_write_keys` (cancelling only same-command ephemeral temp files), and treat any prior command with non-empty `/tmp` writes as invalidating subsequent `/tmp`-sharing commands.
5. **Non-Filesystem Side-Effect Exclusions (Caller Responsibility)**:
   - VFS RW-sets observe filesystem inputs and outputs only. Consumers MUST NOT memoize or speculatively commit commands that depend on network egress (unless replayed via Crab's egress cassette), wall-clock time / randomness / PIDs, IPC sockets/shared memory with background daemons, or concurrent untracked background writers mutating `workspace_dir` inside the same sandbox.
