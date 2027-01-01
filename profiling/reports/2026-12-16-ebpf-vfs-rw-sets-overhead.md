# Crab Execution & eBPF VFS ReadSet/WriteSet/DirScanSet/NegReadSet Overhead & Concurrency Analysis

- **Date**: `2026-12-16` (updated for `#32` OCC soundness hardening + POSIX ACL / `mprotect` / directory metadata / `filename_create` & `do_filp_open` `-EEXIST` / provable `vfs_session_submitted` ringbuf drain + `1/16/32/64` shared-ringbuf concurrency gate)
- **Issues / Features**: [crab#13](https://github.com/open-agent-infra/crab/issues/13), [crab#32](https://github.com/open-agent-infra/crab/issues/32) — Per-command VFS `net_read_keys`, `neg_read_keys`, `net_write_keys`, and `dir_scan_keys` tracking via kernel BTF eBPF (`fexit/security_file_open`, `fexit/security_inode_getattr`, `fexit/security_inode_follow_link`, `fexit/security_inode_readlink`, `fentry+fexit/do_faccessat`, `fexit/filename_lookup`, `fexit/filename_create`, `fexit/do_filp_open` (including `O_PATH` positive probes and `-EEXIST` probes), `fexit/vfs_getxattr`/`vfs_listxattr`/`vfs_get_acl`, `fexit/iterate_dir`, `fexit/vfs_write`/`vfs_writev`/`do_truncate`/`vfs_truncate`/`vfs_fallocate`/`vfs_copy_file_range`/`do_splice_direct`/`do_splice`/`vfs_clone_file_range`/`security_mmap_file`/`security_file_mprotect`/`notify_change`/`vfs_setxattr`/`vfs_removexattr`/`vfs_set_acl`/`vfs_remove_acl`/`io_uring_create`, namespace hooks, `__i_nlink` hardlink & unhashed-dentry exactness tracking, per-session `vfs_session_submitted` drain counter, in-kernel LRU deduplication, `eventfd` wakeup, and C Net-Effect reduction)
- **Consumer Contract**: [`../../docs/exec-rw-sets-occ-contract.md`](../../docs/exec-rw-sets-occ-contract.md)
- **Interactive HTML Report**: [`2026-12-16-ebpf-vfs-rw-sets-overhead.html`](2026-12-16-ebpf-vfs-rw-sets-overhead.html) (self-contained offline browser report with Light/Dark theme and interactive charts)
- **Raw Telemetry (Serial)**: [`../results/ebpf_vfs_rw_sets_crab_vm_6.8.json`](../results/ebpf_vfs_rw_sets_crab_vm_6.8.json)
- **Raw Telemetry (1/16/32/64 Concurrency)**: [`../results/ebpf_vfs_concurrent_16_32_64_crab_vm_6.8.json`](../results/ebpf_vfs_concurrent_16_32_64_crab_vm_6.8.json)
- **Benchmark Harnesses**: [`../bench_exec_overhead.py`](../bench_exec_overhead.py) / [`../bench_concurrent_rw.py`](../bench_concurrent_rw.py) / [`../workloads.py`](../workloads.py)

---

## 1. Executive Summary

1. **No passive overhead penalty when disabled (`track_rw_sets=False`)**: Loading the full `#32`-hardened `fs_monitor_vfs.bpf.o` behind the 1-element `vfs_active_count` array gate (`if (*active == 0) return 0`) keeps `crab_after_pr_plain` within `1σ` VM noise of pre-`#13` `crab_before_pr_plain` across all 6 workloads (mean deltas from **`-7.7%` to `+0.1%`**, all well within trial-to-trial `runc exec` stdev of `3.45–22.07 ms`).
2. **`1.29×` to `2.84×` faster than pre-`#13` ZFS write-only tracking (`track_write_keys=True`)**: Even with the full `#32` OCC soundness probe set active (including directory `stat`, `filename_create`/`do_filp_open` `-EEXIST`, POSIX ACLs, `mprotect(PROT_WRITE)`, unhashed-dentry & rename-overwrite hardlink checks, left-to-right symlink/`..` negative-lookup resolution across `/usr` and `/tmp`, and per-session `vfs_session_submitted` drain), skipping per-command transient `zfs snapshot` + `zfs diff -FH` + `zfs destroy` saves **`27.56 ms` to `264.94 ms` per command (`p50`)** while upgrading observability from `WriteSet`-only to exact `ReadSet + NegReadSet + WriteSet + DirScanSet`.
3. **Full OCC metadata & `-ENOENT`/`-EEXIST` soundness at `+3.4%`–`+5.5%` `p50` overhead on real multi-process build/test workloads (`c_multi_file_build` and `pytest_suite`)**:
   - On `git_status_diff`, `#32`'s `security_inode_getattr` hook captures **all `486` workspace file + directory `lstat`/open reads** (up from `12` pre-`#32`, when `git status`'s clean-file and subdirectory `lstat` probes were invisible) at **`+6.56 ms` (`+26.3%`) `p50`** over plain Crab (`31.52 ms` vs `24.96 ms`) — still **`2.84×` faster** than legacy ZFS write-only tracking (`89.52 ms`).
   - On `c_multi_file_build` (`+3.4%` / `+10.55 ms` `p50`, `+2.6%` mean, `1σ = 6.60 ms`, `R=20 / W=1 / D=1`, `2,615.3` mean raw events) and `pytest_suite` (`+5.5%` / `+17.88 ms` `p50`, `+7.1%` mean, `1σ = 5.00 ms`, `R=81 / W=0 / D=9`, `894.8` mean raw events; note `crab_after_pr_plain` ran `-6.77 ms` faster than `crab_before_pr_plain` due to `14.35 ms` `1σ` VM variance, so `btf_vfs` is `+3.5%` vs `crab_before_pr_plain` `p50`), tracking overhead stays modest while saving `93.12–264.94 ms` over legacy ZFS.
   - On `large_io_burst`, in-kernel `VFS_DEDUP_WRITE` collapses `8,192` `write()` calls and `16,384` `read()` calls into `661.1` raw ringbuf events, running **`26.1%` faster (`p50`: `133.73 ms` vs `181.08 ms`)** than untracked `crab_after_pr_plain` and **`2.12×` faster** than legacy ZFS (`283.96 ms`).
4. **Validated 16 / 32 / 64 Concurrent Shared-Ringbuf Scalability Gate (`gate_passed = true`, `0` drops, `100%` exact, `<= 10.75%` of 1 CPU core)**:
   - Across **1,120 concurrent measured `exec`s at `C = 16, 32, 64` plus 40 serial `C = 1` baseline `exec`s (1,160 total)** over a 16-sandbox ZFS pool sharing one `fs_monitor` process and one `16 MiB` `vfs_events` BPF ringbuf (with verified `peak_concurrent_active_execs = 1, 16, 32, 64` and true simultaneous active BPF tracking sessions `peak_active_bpf_sessions = 1, 16, 32, 57–58`): **`ringbuf_drops_total = 0`**, **`all_trials_exact = true`**, and **`isolation_verified = true`** (exact `net_read_keys`, `neg_read_keys`, and `net_write_keys` set equality verified per worker with zero missing keys and zero cross-worker leakage even with 4 simultaneous `exec`s inside the same sandbox).
   - Replacing the pre-`#32` global ringbuf `c == 0` drain wait in `CTRL_REQ_END_EXEC_RW` with a provable per-session kernel `vfs_session_submitted` atomic counter (draining until `s->raw_events >= submitted` within a strict `50 ms` deadline checked on every loop iteration) keeps concurrent `end_ms` `p50` at **`1.01–7.29 ms`** (`p95` `4.80–84.65 ms`), sustains **`164.90–193.14 execs/sec`** on 8 vCPUs, and holds `fs_monitor` CPU to **`8.65–10.75%` of one core (`0.500–0.625 ms/exec`)** at `C = 16–64` (`2.54–2.95%` at `C = 1`) with RSS rising from **`41.98 MiB` baseline (`47.75 MiB` HWM) → `68.79 MiB` → `77.36–77.38 MiB` flat plateau** across all remaining waves.

---

## 2. Testbed & Methodology

| Property | Value |
| :--- | :--- |
| **Host** | `crab-dev` (`crab-vm`) |
| **CPU / RAM** | `8× Intel(R) Xeon(R) 6982P-C`, `15.62 GiB` RAM |
| **Kernel** | Linux `6.8.0-136-generic` (`x86_64`), `/sys/kernel/btf/vmlinux` present |
| **Filesystem** | OpenZFS `zfs-2.2.2-0ubuntu9.5` (pool `crab`) |
| **Container Image** | `crab-profiling-bench:latest` (`ubuntu:24.04` with `python3 3.12.3`, `python3-pytest`, `git`, `gcc`) |
| **Baseline Reference** | Clean pre-`#13` checkout `90b81c9` executed in an isolated worker subprocess with pre-`#13` Python code and pre-`#13` `fs_monitor` |
| **Serial Trials** | Warmup + measured trials: `noop_exec` (5+30), `git_status_diff` & `tree_grep_scan` (3+25), `large_io_burst` / `pytest_suite` / `c_multi_file_build` (2+10) |
| **Concurrency Trials** | 16 ZFS sandboxes sharing one `Engine` & `fs_monitor`; barrier-synchronized waves at `C = 1` (20 iters = 40 serial baseline execs across 2 workloads) and `C = 16, 32, 64` (1 warmup + 5 measured waves = 80 / 160 / 320 execs per workload = 1,120 concurrent execs) |

> **Note on `bare_host` `pytest_suite` (`396.07 ms`) vs Crab (`327.70–345.58 ms`)**: On `crab-vm`, the bare host's `python3 -B -m pytest` runs `pytest 9.1.1` across 142 globally installed Python distributions (auto-scanning `.dist-info` metadata and loading `anyio.pytest_plugin`) plus editable-install `.pth` hooks (`_EditableFinder` / `_distutils_hack`), whereas the clean `ubuntu:24.04` container image runs stock `pytest 7.4.4` with only 4 distributions, 0 third-party `pytest11` plugins, and no `.pth` hooks. A separate follow-up controlled ablation on `crab-vm` (measured outside the two benchmark JSON runs above, 2 warmup + 10 timed iterations each, `p50`) shows: `395.58 ms` default bare host → `307.77 ms` with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` (`-87.81 ms`) → `294.59 ms` with container-matched `pytest 7.4.4` (`-13.18 ms`) → **`286.93 ms`** without host `.pth` hooks (`-7.66 ms`), versus **`298.48 ms`** for pure in-container `python3 -B -m pytest` (without `runc exec` entry). For `pytest_suite`, compare `crab_after_pr_ebpf_btf_vfs` directly against `crab_before_pr_plain` and `crab_after_pr_plain`.

> **Note on conservative soundness downgrades**: `fexit/security_mmap_file` and `fexit/security_file_mprotect` mark writable `MAP_SHARED` mappings conservatively in `net_write_keys`; `fexit/io_uring_create`, directory `chmod`/`chown`/`utimensat`/`touch`/`xattr`/POSIX ACL changes, and mutations or `rename` overwrites on non-directory inodes with surviving unseen hardlinks (`__i_nlink > 0` and `bound_paths < __i_nlink`, including `open(a) -> unlink(a) -> write/fchmod(fd)` on unhashed dentries) conservatively downgrade `rw_sets_exact = False`. See [`docs/exec-rw-sets-occ-contract.md`](../../docs/exec-rw-sets-occ-contract.md).

---

## 3. Serial End-to-End Latency Comparison (`#32`-Hardened Probe Set)

### 3.1 Median (`p50`) & Tail (`p95`) Wall Time Across All 6 Modes

| Workload | `bare_host` (`p50` / `p95`) | `crab_before_pr_plain` (`p50` / `p95`) | `crab_after_pr_plain` (`p50` / `p95`) | `crab_before_pr_zfs_write_keys` (`p50` / `p95`) | **`crab_after_pr_ebpf_btf_vfs` (`p50` / `p95` / `1σ`)** | `crab_after_pr_tracepoint_fallback` (`p50` / `p95`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `noop_exec` | `0.41 / 0.63 ms` | `18.41 / 26.13 ms` | `19.00 / 24.91 ms` | `54.27 / 62.93 ms` | **`19.94 / 29.12 ms` (`±5.96`)** | `55.89 / 69.13 ms` |
| `git_status_diff` | `10.35 / 12.63 ms` | `27.68 / 35.93 ms` | `24.96 / 31.60 ms` | `89.52 / 99.91 ms` | **`31.52 / 39.65 ms` (`±3.85`)** | `88.41 / 102.85 ms` |
| `tree_grep_scan` | `4.22 / 4.57 ms` | `24.86 / 30.46 ms` | `24.08 / 31.70 ms` | `57.93 / 63.34 ms` | **`30.38 / 34.34 ms` (`±3.42`)** | `63.83 / 70.35 ms` |
| `large_io_burst` | `103.44 / 106.71 ms` | `192.20 / 204.35 ms` | `181.08 / 224.07 ms` | `283.96 / 301.24 ms` | **`133.73 / 137.77 ms` (`±4.01`)** | `201.99 / 214.35 ms` |
| `pytest_suite` | `396.07 / 421.00 ms`\* | `333.90 / 364.17 ms` | `327.70 / 340.72 ms` | `610.53 / 634.09 ms` | **`345.58 / 357.73 ms` (`±5.00`)** | `599.83 / 616.43 ms` |
| `c_multi_file_build` | `296.11 / 314.76 ms` | `312.66 / 322.59 ms` | `311.48 / 330.05 ms` | `415.15 / 434.92 ms` | **`322.03 / 325.25 ms` (`±6.60`)** | `420.28 / 439.98 ms` |

### 3.2 Relative Overhead & Speedup Summary (`p50` / `mean`)

| Workload | Crab Container Floor (`before_plain - bare_host` `p50`) | Passive BPF Load (`after_plain` vs `before_plain` `mean`) | **`btf_vfs` vs `after_plain` (`p50` / `mean`)** | **`btf_vfs` vs Pre-`#13` ZFS `track_write_keys` (`p50`)** |
| :--- | ---: | ---: | ---: | ---: |
| `noop_exec` | `+18.00 ms` | `+0.02 ms` (`+0.1%`, `1σ=5.27 ms`) | **`+5.0%` / `+11.8%`** (`+0.95 ms` / `+2.17 ms`, `1σ=5.96 ms`) | **`2.72×` faster** (`-34.32 ms`) |
| `git_status_diff` | `+17.32 ms` | `-2.17 ms` (`-7.7%`, `1σ=3.45 ms`) | **`+26.3%` / `+26.1%`** (`+6.56 ms` / `+6.77 ms` for `486` file+dir reads) | **`2.84×` faster** (`-58.00 ms`) |
| `tree_grep_scan` | `+20.64 ms` | `-1.29 ms` (`-5.1%`, `1σ=5.10 ms`) | **`+26.2%` / `+25.5%`** (`+6.30 ms` / `+6.08 ms` for `442` files+dirs) | **`1.91×` faster** (`-27.56 ms`) |
| `large_io_burst` | `+88.77 ms` | `-7.08 ms` (`-3.7%`, `1σ=22.07 ms`) | **`-26.1%` / `-28.4%`** (`-47.35 ms` / `-52.67 ms` **faster**) | **`2.12×` faster** (`-150.23 ms`) |
| `pytest_suite` | n/a\* | `-6.77 ms` (`-2.0%`, `1σ=14.35 ms`) | **`+5.5%` / `+7.1%`** (`+17.88 ms` / `+23.01 ms`, `1σ=5.00 ms`) | **`1.77×` faster** (`-264.94 ms`) |
| `c_multi_file_build` | `+16.55 ms` | `-2.59 ms` (`-0.8%`, `1σ=9.48 ms`) | **`+3.4%` / `+2.6%`** (`+10.55 ms` / `+8.13 ms`, `1σ=6.60 ms`) | **`1.29×` faster** (`-93.12 ms`) |

---

## 4. Serial Stage-by-Stage Overhead Breakdown (`mean ms`)

### 4.1 `crab_after_pr_ebpf_btf_vfs` (Full `#32` BTF VFS Fast Path)

| Workload | `begin_ms` | `exec_wall_ms` | `end_ms` | `zfs_snap_ms` | `zfs_diff_ms` | Mean Raw Ringbuf Events | Ringbuf Drops | Captured Sets (`R` / `W` / `D`, min==max) | All Trials Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `noop_exec` | `0.51 ms` | `19.31 ms` | `0.26 ms` | `0.00 ms` | `0.00 ms` | `10.23` | **`0`** | `0 / 0 / 0` | `True` |
| `git_status_diff` | `0.56 ms` | `28.66 ms` | `2.88 ms` | `0.00 ms` | `0.00 ms` | `721.0` | **`0`** | `486 / 0 / 29` | `True` |
| `tree_grep_scan` | `0.55 ms` | `26.34 ms` | `2.49 ms` | `0.00 ms` | `0.00 ms` | `541.0` | **`0`** | `442 / 0 / 21` | `True` |
| `large_io_burst` | `0.65 ms` | `131.32 ms` | `0.31 ms` | `0.00 ms` | `0.00 ms` | `661.1` | **`0`** | `3 / 1 / 0` | `True` |
| `pytest_suite` | `0.50 ms` | `345.25 ms` | `1.23 ms` | `0.00 ms` | `0.00 ms` | `894.8` | **`0`** | `81 / 0 / 9` | `True` |
| `c_multi_file_build` | `0.60 ms` | `317.44 ms` | `0.54 ms` | `0.00 ms` | `0.00 ms` | `2,615.3` | **`0`** | `20 / 1 / 1` | `True` |

### 4.2 Legacy ZFS `track_write_keys` vs Non-BTF `tracepoint_fallback` (`mean ms`)

| Workload | Legacy ZFS `zfs_snap_ms` | Legacy ZFS `exec_wall_ms` | Legacy ZFS `zfs_diff_ms` (incl. `destroy`) | Fallback `zfs_snap_ms` | Fallback `exec_wall_ms` | Fallback `zfs_diff_ms` | Fallback Sets (`R / W / D`, `all_trials_exact=False`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `noop_exec` | `8.71 ms` | `22.73 ms` | `22.84 ms` | `9.42 ms` | `22.86 ms` | `24.96 ms` | `1 / 0 / 0` |
| `git_status_diff` | `8.70 ms` | `28.30 ms` | `53.82 ms` | `8.73 ms` | `27.95 ms` | `52.95 ms` | `41 / 0 / 23` (`D: 15–25`) |
| `tree_grep_scan` | `8.76 ms` | `26.77 ms` | `22.88 ms` | `8.91 ms` | `29.65 ms` | `24.59 ms` | `431 / 0 / 17` (`R: 423–435`, `D: 10–20`) |
| `large_io_burst` | `10.76 ms` | `193.91 ms` | `80.22 ms` | `10.85 ms` | `133.49 ms` | `57.16 ms` | `203 / 1 / 0`\* |
| `pytest_suite` | `9.89 ms` | `341.86 ms` | `250.50 ms` | `9.03 ms` | `337.61 ms` | `242.03 ms` | `82 / 0 / 0`\* (`D: 0–2`) |
| `c_multi_file_build` | `13.38 ms` | `314.93 ms` | `88.25 ms` | `13.66 ms` | `327.17 ms` | `78.84 ms` | `20 / 1 / 0` (`D: 0–1`) |

> \* In `tracepoint_fallback`, `large_io_burst` reports `R=203` (failing to cancel the 200 ephemeral temp files) and `pytest_suite` misses 7–9 of 9 directory scans (`D: 0–2` vs `D=9`) due to `/proc/<pid>/fd` races on short-lived descriptors—confirming why `tracepoint_fallback` always reports `rw_sets_exact: false`.

---

## 5. High-Concurrency (`1 / 16 / 32 / 64`) Shared-Ringbuf Scalability & `fs_monitor` CPU / RSS Profile

To validate multi-branch OCC and speculative execution where dozens of sandboxes share a **single** `fs_monitor` helper process and **single** `16 MiB` `vfs_events` BPF ringbuf, [`bench_concurrent_rw.py`](../bench_concurrent_rw.py) runs barrier-synchronized waves at `C = 1, 16, 32, 64` simultaneous `exec`s across a 16-sandbox ZFS pool (up to 4 concurrent `exec`s per sandbox simultaneously), recording both `peak_concurrent_active_execs` and live simultaneous active BPF tracking sessions (`peak_active_bpf_sessions`), and hard-gating (`exit 1` on any failure) on `ringbuf_drops == 0`, `rw_sets_exact == True`, metrics presence, BPF overlap threshold, and **exact** per-worker `net_read_keys`, `neg_read_keys`, and `net_write_keys` equality.

### 5.1 `concurrent_repo_scan_and_write` (20 `stat` + 5 `-ENOENT` probes + 10 file reads + atomic temp-rename write per worker)

| Concurrency (`C` / `peak_bpf`) | Measured Execs | Wall (`p50` / `p95` / `max`) | `begin_ms` (`p50` / `p95`) | `end_ms` (`p50` / `p95` / `max`) | Throughput | Raw Events Total | Drops | Exact / Isolated | `fs_monitor` CPU (% of 1 core / `ms/exec`) | `fs_monitor` RSS / HWM |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **`1` (`1`)** | `20` | `32.37 / 39.78 / 45.25 ms` | `0.58 / 0.65 ms` | `0.41 / 0.46 / 0.68 ms` | `29.55 /s` | `1,500` | **`0`** | `True / True` | `2.95%` (`1.000 ms/exec`) | `68.79 / 68.79 MiB` |
| **`16` (`16`)** | `80` | `76.76 / 87.06 / 90.96 ms` | `12.86 / 26.56 ms` | `1.27 / 5.82 / 8.74 ms` | `173.05 /s` | `6,798` | **`0`** | `True / True` | `8.65%` (`0.500 ms/exec`) | `70.34 / 70.34 MiB` |
| **`32` (`32`)** | `160` | `140.66 / 181.71 / 189.09 ms` | `35.27 / 69.30 ms` | `3.80 / 15.45 / 37.38 ms` | `182.73 /s` | `13,581` | **`0`** | `True / True` | `10.28%` (`0.562 ms/exec`) | `73.62 / 73.62 MiB` |
| **`64` (`58`)** | `320` | `284.80 / 318.30 / 326.17 ms` | `79.19 / 157.37 ms` | `7.29 / 52.36 / 106.68 ms` | `193.14 /s` | `27,076` | **`0`** | `True / True` | `10.26%` (`0.531 ms/exec`) | `77.36 / 77.36 MiB` |

### 5.2 `concurrent_ephemeral_io_burst` (4 MiB chunked read + 3 `-ENOENT` probes + 40 ephemeral create/write/read/unlink + 1 surviving write per worker; `2,560` namespace lifecycles per wave at `C = 64`)

| Concurrency (`C` / `peak_bpf`) | Measured Execs | Wall (`p50` / `p95` / `max`) | `begin_ms` (`p50` / `p95`) | `end_ms` (`p50` / `p95` / `max`) | Throughput | Raw Events Total | Drops | Exact / Isolated | `fs_monitor` CPU (% of 1 core / `ms/exec`) | `fs_monitor` RSS / HWM |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **`1` (`1`)** | `20` | `39.35 / 45.33 / 45.78 ms` | `0.59 / 0.74 ms` | `0.29 / 0.35 / 0.39 ms` | `25.43 /s` | `3,480` | **`0`** | `True / True` | `2.54%` (`1.000 ms/exec`) | `77.36 / 77.36 MiB` |
| **`16` (`16`)** | `80` | `82.11 / 92.45 / 95.77 ms` | `12.23 / 23.97 ms` | `1.01 / 4.80 / 10.46 ms` | `164.90 /s` | `13,969` | **`0`** | `True / True` | `10.31%` (`0.625 ms/exec`) | `77.36 / 77.36 MiB` |
| **`32` (`32`)** | `160` | `155.18 / 191.77 / 195.25 ms` | `26.88 / 74.77 ms` | `2.75 / 16.81 / 32.87 ms` | `172.04 /s` | `27,947` | **`0`** | `True / True` | `10.75%` (`0.625 ms/exec`) | `77.36 / 77.36 MiB` |
| **`64` (`57`)** | `320` | `323.69 / 390.96 / 394.56 ms` | `90.90 / 180.14 ms` | `5.74 / 84.65 / 207.61 ms` | `169.43 /s` | `55,801` | **`0`** | `True / True` | `9.53%` (`0.562 ms/exec`) | `77.38 / 77.38 MiB` |

### 5.3 Concurrency Engineering Findings

1. **`fs_monitor` is NOT the bottleneck at 64 concurrent `exec`s**: On this 8-vCPU host, throughput saturates at **`164.90–193.14 execs/sec`** from `C = 16` upward because 16–64 concurrent Go `runc exec` + Python processes saturate all 8 vCPUs (`8×` oversubscription at `C = 64`, inflating per-thread scheduling wait in `begin_ms`, `exec_wall_ms`, and control-queue `end_ms` tails). Meanwhile, the single `fs_monitor` helper consumes only **`8.65–10.75%` of a single CPU core (`0.500–0.625 ms/exec`)** at `C = 16–64` even while walking every `/usr` and `/tmp` negative lookup left-to-right for cross-tree symlinks, drains `55,801` burst events with **`0` ringbuf drops**, proves **`57–58` simultaneously active BPF sessions at `C = 64`**, and stabilizes cleanly from **`41.98 MiB` baseline (`47.75 MiB` HWM) → `68.79 MiB` → `77.36–77.38 MiB` flat RSS/HWM plateau** across all remaining waves.
2. **Provable per-session ringbuf drain completeness (`vfs_session_submitted`)**: Before `#32`, `CTRL_REQ_END_EXEC_RW` checked whether the *global* shared ringbuf drained `c == 0` across 25 × `200 µs` passes, causing finished sessions under 16–64 concurrency to spin all 25 passes (measured during `#32` development before introducing `vfs_session_submitted`) and falsely increment `uncertain_events++`. Upgrading `fs_monitor_vfs.bpf.c` + `fs_monitor.c` to atomically increment a per-session `vfs_session_submitted[exec_id]` map before every `bpf_ringbuf_submit()` and drain until `s->raw_events >= submitted` (within a strict `50 ms` deadline checked on every loop iteration, flagging `uncertain_events++` on any short drain or consume error) eliminates both heuristic quiet-pass races and peer-traffic starvation—delivering concurrent `end_ms` `p50` of **`1.01–7.29 ms`**, **`0` drops**, and **`100%` exactness (`gate_passed = true`)** across all 1,160 measured executions.

---

## 6. Key Systems Findings & Optimizations

1. **`runc exec` dominates short commands (~18–20 ms fixed floor)**: Comparing `bare_host` (`0.41 ms`) to `crab_before_pr_plain` (`18.41 ms`) shows that spawning the Go `runc exec` CLI and entering container namespaces accounts for ~98% of `noop_exec` wall time.
2. **Linux 6.8 `vfs_statx` inlining of `vfs_getattr`, direct POSIX ACL dispatch, and `filename_create` `-EEXIST`**: On Linux `6.8.0-136-generic`, GCC inlines `vfs_getattr` into `vfs_statx` / `vfs_statx_fd` (calling `security_inode_getattr` out-of-line), `fs/xattr.c` dispatches `system.posix_acl_*` directly to `vfs_get_acl`/`vfs_set_acl`/`vfs_remove_acl` (bypassing `vfs_*xattr`), and `mkdir`/`symlink`/`link`/`mknod` fail with `-EEXIST` inside `filename_create` before `vfs_*` runs. Hooking `security_inode_getattr`, `vfs_*_acl`, and `filename_create` directly captures file and directory `stat` metadata reads (`486` workspace entries on `git_status_diff` vs `12` pre-`#32`), POSIX ACL operations, and `-EEXIST` creation probes.
3. **Why `btf_vfs` beats untracked plain Crab by `26.1%` (`p50`) on `large_io_burst`**: Plain `exec` runs in the sandbox's parent cgroup watched by legacy `raw_syscalls` (`8,192` raw `write` events + host `/proc/<pid>/fd` resolutions). Under `btf_vfs`, `O_CREAT` marks `VFS_DEDUP_WRITE` in `vfs_inode_dedup`, short-circuiting all `8,192` subsequent `write()` calls in-kernel with `0` extra ringbuf submissions.
4. **Cross-tree symlink safety at low cost**: Walking `-ENOENT` and `-EEXIST` paths left-to-right under `rootfs_mountpoint` (without dropping `/usr` or `/tmp` prefixes in-kernel, filtering only pseudo-fs mountpoints `/sys`, `/dev`, `/run` and downgrading `/proc/*/fd|cwd|root|exe|map_files` magic links) preserves cross-tree symlinks from `/usr` or `/tmp` into `workspace_dir` (including bind-mounted workspaces, subject to the contract preconditions in [`docs/exec-rw-sets-occ-contract.md`](../../docs/exec-rw-sets-occ-contract.md)) while keeping `c_multi_file_build` and `pytest_suite` `1.29×`–`1.77×` faster than legacy ZFS write-only tracking.
