# Crab Execution & eBPF VFS ReadSet/WriteSet/DirScanSet Overhead Analysis

- **Date**: `2026-12-16`
- **Issue / Feature**: [crab#13](https://github.com/open-agent-infra/crab/issues/13) — Per-command VFS `net_read_keys`, `net_write_keys`, and `dir_scan_keys` tracking via kernel BTF eBPF (`fexit/security_file_open` + `fexit/iterate_dir` + `fexit/vfs_write`/`vfs_writev`/`do_truncate`/`vfs_truncate`/`vfs_fallocate`/`security_mmap_file` + metadata & namespace hooks + in-kernel deduplication + `eventfd` wakeup + C Net-Effect reduction)
- **Raw Telemetry**: [`../results/ebpf_vfs_rw_sets_crab_vm_6.8.json`](../results/ebpf_vfs_rw_sets_crab_vm_6.8.json)
- **Benchmark Harness**: [`../bench_exec_overhead.py`](../bench_exec_overhead.py) / [`../workloads.py`](../workloads.py)

---

## 1. Executive Summary

1. **No systematic passive penalty when disabled (`track_rw_sets=False`)**: Loading `fs_monitor_vfs.bpf.o` behind a 1-element `vfs_active_count` array gate (`if (*active == 0) return 0`) keeps `crab_after_pr_plain` within trial-to-trial VM variance of `crab_before_pr_plain` across all 6 workloads (mean deltas from **`-8.7%` to `+9.8%`**, with 4 of 6 workloads faster or within `0.3%` and all deltas within `~1σ` of `runc exec` variance).
2. **`1.30×` to `3.32×` faster than pre-`#13` ZFS write-only tracking (`track_write_keys=True`)**: Skipping per-command transient `zfs snapshot` + `zfs diff -FH` + `zfs destroy` when `btf_vfs` is active with `0` ringbuf drops and `0` uncertain events saves **`27.04 ms` to `283.58 ms` per command (`p50`)** while upgrading observability from `WriteSet`-only to exact per-command `ReadSet + WriteSet + DirScanSet`.
3. **Sub-1.2 ms tracking control-plane overhead (`0.72–1.14 ms`) on 5 of 6 workloads**: With `eventfd` immediate wakeup in `fs_monitor.c`, in-process `local_daemon` dispatch, and generation-fenced `_container_cgroup_path` caching in `RuncRuntime`, mean `begin_ms + end_ms` totals **`0.72–1.14 ms`** on 5 of 6 workloads (`2.60 ms` on 421-file `tree_grep_scan`), while still preserving conservative host-inspector dirty-state invalidation for isolated child-cgroup execs.
4. **Zero ringbuf drops and 100% exactness across every measured trial**: Across all 110 measured `btf_vfs` trials (`all_trials_exact: true`, `any_trial_truncated: false`, `ringbuf_drops_total: 0`), `large_io_burst` (`16,384` `read()` calls + `64 MiB` `mmap` boundary read + `8,192` `write()` calls + `200` ephemeral temp files) collapses into `611` ringbuf events (mostly the 200 ephemeral temp lifecycles, since `O_CREAT` already marks `data/out_32m.bin` in `VFS_DEDUP_WRITE` so all `8,192` subsequent `write()` calls emit `0` additional ringbuf events) and runs **`30.5%` faster (`p50`: `125.19 ms` vs `180.10 ms`)** than untracked `crab_after_pr_plain`.
5. **Honest residual overhead on metadata-heavy single-dataset workloads**: On `tree_grep_scan` (421 files), `btf_vfs` adds `+4.45 ms` (`+17.2%` `p50`), and on `git_status_diff`, `+1.38 ms` (`+5.5%` `p50`). On longer realistic workloads (`pytest_suite` `+1.1%` / `+3.68 ms` `p50`, `c_multi_file_build` `-1.7%` / `-5.35 ms` `p50`), tracking cost is absorbed within `1σ` VM noise (`6.0–10.2 ms`). Because `/usr`, `/lib`, `/tmp`, and `/work` share one ZFS dataset `s_dev` in Crab's default rootfs layout, separating `/work` onto its own child ZFS dataset (`workspace_s_dev != rootfs_s_dev`) would allow O(1) `s_dev` filtering to skip `/usr` and `/lib` opens before `bpf_d_path()`.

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
| **Trials** | Warmup + measured trials: `noop_exec` (5+30), `git_status_diff` & `tree_grep_scan` (3+25), `large_io_burst` / `pytest_suite` / `c_multi_file_build` (2+10) |

> **Note on `bare_host` `pytest_suite` (`405.66 ms`) vs Crab (`328.09 ms`)**: On `crab-vm`, the bare host's `/usr/local/bin/pytest` loads globally installed pip plugins, whereas the clean `ubuntu:24.04` container image runs stock `python3-pytest` with no third-party plugins. For `pytest_suite`, compare `crab_after_pr_ebpf_btf_vfs` directly against `crab_before_pr_plain` and `crab_after_pr_plain` (which use the exact same container image and Python runtime).

> **Note on `MAP_SHARED | PROT_WRITE` semantics**: Once a file is mapped writable+shared via `mmap`, userspace stores mutate the page cache directly without crossing VFS syscalls; `fexit/security_mmap_file` therefore marks `PROT_WRITE | MAP_SHARED` mappings conservatively in `net_write_keys` for conflict-detection soundness.

### Modes Compared

1. **`bare_host`**: Direct `subprocess.run` on a dedicated host ZFS dataset (no Crab, no `runc` container).
2. **`crab_before_pr_plain`**: Pre-`#13` (`90b81c9`) `RuncRuntime.exec` with `host_inspector` active, no per-command tracking.
3. **`crab_after_pr_plain`**: Post-`#13` `RuncRuntime.exec` with `fs_monitor_vfs.bpf.o` loaded and `track_rw_sets=False`.
4. **`crab_before_pr_zfs_write_keys`**: Pre-`#13` (`90b81c9`) `track_write_keys=True` (`zfs snapshot` + `runc exec` + `zfs diff -FH` + `zfs destroy`, WriteSet only).
5. **`crab_after_pr_ebpf_btf_vfs`**: Post-`#13` `track_rw_sets=True` on BTF fast path (`btf_vfs`, skipping transient ZFS snapshots, capturing exact `ReadSet + WriteSet + DirScanSet`).
6. **`crab_after_pr_tracepoint_fallback`**: Post-`#13` `track_rw_sets=True` with `force_rw_backend="tracepoint_fallback"` (`raw_syscalls` read/dir fallback + ZFS diff writes, matching non-BTF custom kernels such as SEV-SNP hosts without `/sys/kernel/btf/vmlinux`).

---

## 3. End-to-End Latency Comparison (Median `p50` / Mean `ms`)

### 3.1 Median (`p50`) Wall Time Across All 6 Modes

| Workload | `bare_host` | `crab_before_pr_plain` | `crab_after_pr_plain` | `crab_before_pr_zfs_write_keys` | **`crab_after_pr_ebpf_btf_vfs`** | `crab_after_pr_tracepoint_fallback` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `noop_exec` | `0.50 ms` | `21.03 ms` | `19.77 ms` | `55.96 ms` | **`18.41 ms`** | `54.67 ms` |
| `git_status_diff` | `9.70 ms` | `25.21 ms` | `25.17 ms` | `88.15 ms` | **`26.55 ms`** | `95.33 ms` |
| `tree_grep_scan` | `4.00 ms` | `23.52 ms` | `25.87 ms` | `57.37 ms` | **`30.32 ms`** | `62.39 ms` |
| `large_io_burst` | `97.39 ms` | `192.06 ms` | `180.10 ms` | `282.70 ms` | **`125.19 ms`** | `205.30 ms` |
| `pytest_suite` | `405.66 ms`\* | `328.09 ms` | `329.28 ms` | `616.54 ms` | **`332.96 ms`** | `632.05 ms` |
| `c_multi_file_build` | `293.21 ms` | `306.04 ms` | `314.46 ms` | `402.34 ms` | **`309.11 ms`** | `410.56 ms` |

### 3.2 Relative Overhead & Speedup Summary (Based on `p50` / `mean`)

| Workload | Crab Container Floor (`before_plain - bare_host` `p50`) | Passive BPF Load (`after_plain` vs `before_plain` `mean`) | **`btf_vfs` vs `after_plain` (`p50` / `mean`)** | **`btf_vfs` vs Pre-`#13` ZFS `track_write_keys` (`p50`)** |
| :--- | ---: | ---: | ---: | ---: |
| `noop_exec` | `+20.53 ms` | `-1.74 ms` (`-8.7%`) | **`-6.9%` / `+0.3%`** (`-1.36 ms` / `+0.06 ms`) | **`3.04×` faster** (`-37.55 ms`) |
| `git_status_diff` | `+15.51 ms` | `-1.45 ms` (`-5.7%`) | **`+5.5%` / `+13.1%`** (`+1.38 ms` / `+3.17 ms`) | **`3.32×` faster** (`-61.60 ms`) |
| `tree_grep_scan` | `+19.52 ms` | `+2.41 ms` (`+9.8%`) | **`+17.2%` / `+16.2%`** (`+4.45 ms` / `+4.35 ms` for 421 files) | **`1.89×` faster** (`-27.04 ms`) |
| `large_io_burst` | `+94.67 ms` | `-12.81 ms` (`-6.5%`) | **`-30.5%` / `-32.1%`** (`-54.91 ms` / `-59.64 ms` **faster**) | **`2.26×` faster** (`-157.51 ms`) |
| `pytest_suite` | n/a\* | `-1.03 ms` (`-0.3%`) | **`+1.1%` / `+1.7%`** (`+3.68 ms` / `+5.64 ms`, `1σ=10.2 ms`) | **`1.85×` faster** (`-283.58 ms`) |
| `c_multi_file_build` | `+12.83 ms` | `+8.42 ms` (`+2.8%`) | **`-1.7%` / `-0.7%`** (`-5.35 ms` / `-2.20 ms`, `1σ=6.0 ms`) | **`1.30×` faster** (`-93.23 ms`) |

---

## 4. Stage-by-Stage Overhead Breakdown (`mean ms`)

### 4.1 `crab_after_pr_ebpf_btf_vfs` (New BTF VFS Fast Path)

| Workload | `begin_ms` | `exec_wall_ms` | `end_ms` | `zfs_snap_ms` | `zfs_diff_ms` | Mean Raw Ringbuf Events | Ringbuf Drops | Captured Sets (`R` / `W` / `D`, min==max) | All Trials Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `noop_exec` | `0.47 ms` | `17.22 ms` | `0.24 ms` | `0.00 ms` | `0.00 ms` | `1.0` | **`0`** | `0 / 0 / 0` | `True` |
| `git_status_diff` | `0.48 ms` | `25.95 ms` | `0.44 ms` | `0.00 ms` | `0.00 ms` | `73.0` | **`0`** | `12 / 0 / 29` | `True` |
| `tree_grep_scan` | `0.52 ms` | `28.12 ms` | `2.07 ms` | `0.00 ms` | `0.00 ms` | `464.0` | **`0`** | `421 / 0 / 21` | `True` |
| `large_io_burst` | `0.59 ms` | `124.59 ms` | `0.29 ms` | `0.00 ms` | `0.00 ms` | `611.0` | **`0`** | `2 / 1 / 0` | `True` |
| `pytest_suite` | `0.50 ms` | `333.71 ms` | `0.64 ms` | `0.00 ms` | `0.00 ms` | `177.9` | **`0`** | `73 / 0 / 9` | `True` |
| `c_multi_file_build` | `0.63 ms` | `308.89 ms` | `0.35 ms` | `0.00 ms` | `0.00 ms` | `24.0` | **`0`** | `18 / 1 / 1` | `True` |

### 4.2 Legacy ZFS `track_write_keys` vs Non-BTF `tracepoint_fallback` (`mean ms`)

| Workload | Legacy ZFS `zfs_snap_ms` | Legacy ZFS `exec_wall_ms` | Legacy ZFS `zfs_diff_ms` (incl. `destroy`) | Fallback `zfs_snap_ms` | Fallback `exec_wall_ms` | Fallback `zfs_diff_ms` | Fallback Sets (`R / W / D`, `all_trials_exact=False`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `noop_exec` | `9.53 ms` | `21.22 ms` | `25.76 ms` | `9.65 ms` | `22.21 ms` | `24.36 ms` | `1 / 0 / 0` |
| `git_status_diff` | `8.18 ms` | `26.10 ms` | `54.81 ms` | `10.81 ms` | `27.27 ms` | `57.11 ms` | `41 / 0 / 19` (`D: 15–24`) |
| `tree_grep_scan` | `8.99 ms` | `24.97 ms` | `24.35 ms` | `9.09 ms` | `25.98 ms` | `23.70 ms` | `433 / 0 / 16` (`D: 9–20`) |
| `large_io_burst` | `13.87 ms` | `180.24 ms` | `88.93 ms` | `12.73 ms` | `133.24 ms` | `57.22 ms` | `203 / 1 / 0`\* |
| `pytest_suite` | `10.19 ms` | `335.50 ms` | `262.00 ms` | `22.12 ms` | `336.42 ms` | `266.15 ms` | `82 / 0 / 1`\*\* (`D: 0–2`) |
| `c_multi_file_build` | `10.92 ms` | `308.86 ms` | `81.04 ms` | `13.18 ms` | `311.82 ms` | `84.93 ms` | `20 / 1 / 0` (`D: 0–1`) |

> \* In `tracepoint_fallback`, `large_io_burst` reports `R=203` (failing to cancel the 200 ephemeral temp files) and `pytest_suite` misses 7–9 of 9 directory scans (`D: 0–2` vs `D=9`) due to `/proc/<pid>/fd` races on short-lived descriptors—confirming why `tracepoint_fallback` always reports `rw_sets_exact: false`.

---

## 5. Key Systems Findings & Optimizations Uncovered by Profiling

1. **`runc exec` dominates short commands (~16–21 ms fixed floor)**: Comparing `bare_host` (`0.50 ms`) to `crab_before_pr_plain` (`21.03 ms`) shows that spawning the Go `runc exec` CLI and entering container namespaces accounts for ~97% of `noop_exec` wall time.
2. **Eliminating the `ring_buffer__poll(rb, 50)` sync sleep**: Prior to `#13`, `fs_monitor.c` waited inside `ring_buffer__poll(rb, 50)` without a wakeup mechanism for stdin control/sync requests, stalling callers up to 50 ms. Replacing it with `poll()` over `eventfd` + `ring_buffer__epoll_fd()` keeps `end_ms` at `0.24–0.64 ms` on 5 of 6 workloads (`2.07 ms` when draining and normalizing 464 events on `tree_grep_scan`).
3. **Eliminating per-`exec` `runc state` subprocesses**: Caching the container cgroup path per running sandbox (with a generation counter invalidated on `stop`/`start`/`prepare_for_restore`/`mark_restored`/`delete`/`delete_runtime`) keeps `begin_ms` at `0.47–0.63 ms` across all 6 workloads.
4. **Why `btf_vfs` beats untracked plain Crab by `30.5%` (`p50`) on `large_io_burst`**: Untimed plain `exec` executes inside the sandbox's parent cgroup, which is watched by legacy `fs_monitor.bpf.o` (`raw_syscalls/sys_enter` + `sys_exit`). Writing `32 MiB` in `4 KiB` chunks emits **8,192 raw `write` events** and host-side `/proc/<pid>/fd` resolutions. Under `btf_vfs`, `exec` runs in an isolated child cgroup where `O_CREAT` on `data/out_32m.bin` sets `VFS_DEDUP_WRITE` in `vfs_inode_dedup`, so all `8,192` subsequent `write()` syscalls short-circuit in-kernel with `0` additional ringbuf submissions (`-54.91 ms` `p50` wall time vs `crab_after_pr_plain`).
5. **In-kernel `/tmp` + read-only system-noise suppression and future dataset split**: In Crab's default rootfs layout, `/usr`, `/lib`, `/tmp`, and `/work` reside on the **same ZFS dataset (`s_dev`)**. In-kernel `bpf_ringbuf_discard` filtering (plus `VFS_DEDUP_TMP_SKIP` so skipped `/tmp` writes never emit orphaned inode-write events) keeps `pytest_suite` at `177.9` ringbuf events (`end_ms = 0.64 ms`) and `c_multi_file_build` at `24.0` ringbuf events (`end_ms = 0.35 ms`). Mounting `/work` on a dedicated child ZFS dataset (`workspace_s_dev != rootfs_s_dev`) would let O(1) `s_dev` filtering skip `/usr` and `/lib` opens before `bpf_d_path()` is ever called.
