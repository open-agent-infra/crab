# Crab Runtime & Kernel-Hook Overhead Profiling

This directory hosts **framework execution and kernel-tracking overhead benchmarks** and analysis reports for Crab, kept separate from the paper scenario replay harness under [`../benchmarks/`](../benchmarks/run.py).

## Purpose

- Measure end-to-end execution latency and stage-by-stage breakdown across:
  1. **Bare Host (`bare_host`)**: Direct `subprocess.run` on a host ZFS dataset with no container or Crab layer.
  2. **Crab Plain Before/After (`crab_before_pr_plain`, `crab_after_pr_plain`)**: `runc` + ZFS sandbox execution with `host_inspector` active and per-command tracking disabled (verifies passive eBPF load cost is negligible).
  3. **Crab Legacy ZFS Write Tracking (`crab_before_pr_zfs_write_keys`)**: Pre-`#13` per-command `zfs snapshot` + `zfs diff -FH` + `zfs destroy` write-set tracking.
  4. **Crab eBPF VFS RW+DirScan Tracking (`crab_after_pr_ebpf_btf_vfs`)**: BTF-enabled VFS `fexit/security_file_open` + `fexit/iterate_dir` + write/mmap/namespace hooks with in-kernel LRU deduplication, `eventfd` sync wakeup, and C Net-Effect reduction (skipping transient ZFS snapshots).
  5. **Crab Non-BTF Fallback (`crab_after_pr_tracepoint_fallback`)**: `raw_syscalls` tracepoint fallback + ZFS diff for custom kernels without `/sys/kernel/btf/vmlinux`.

## Workloads

Defined in [`workloads.py`](workloads.py):

- `noop_exec`: `/bin/true` (isolates fixed per-`exec` control-plane and `runc exec` floor).
- `git_status_diff`: `git status --porcelain && git diff --stat` over a 400-file repository with 2 modified files.
- `tree_grep_scan`: Recursive `grep -rl` across 400 Python modules (21 directories, 421 file opens).
- `large_io_burst`: 64 MiB chunked `read()` (16,384 calls) + 64 MiB `mmap` read + 32 MiB chunked `write()` (8,192 calls) + 200 ephemeral create/write/read/unlink files.
- `pytest_suite`: `python3 -B -m pytest -q` running 60 unit tests across 6 modules importing 60 workspace Python files.
- `c_multi_file_build`: `gcc -O2` compiling 17 C source files with shared headers and linking + executing the binary.

## Running the Benchmark

Requires Linux root, `runc`, `zfs` pool, and a container image containing `python3`, `pytest`, `git`, and `gcc` (for example an `ubuntu:24.04`-based image tagged `crab-profiling-bench:latest`):

```bash
PYTHONPATH=. python3 -m profiling.bench_exec_overhead \
  --image crab-profiling-bench:latest \
  --baseline-repo /path/to/pre-pr-crab \
  --json-out profiling/results/ebpf_vfs_rw_sets_crab_vm_6.8.json
```

If `--baseline-repo` is omitted, `crab_before_pr_*` modes default to the current checkout. Use `--modes` and `--workloads` to run subsets.

## Reports & Raw Telemetry

- [2026-12-16: eBPF VFS Per-Command ReadSet/WriteSet/DirScanSet Overhead Analysis](reports/2026-12-16-ebpf-vfs-rw-sets-overhead.md)
- Raw JSON telemetry: [`results/ebpf_vfs_rw_sets_crab_vm_6.8.json`](results/ebpf_vfs_rw_sets_crab_vm_6.8.json)
