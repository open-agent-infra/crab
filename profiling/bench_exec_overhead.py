#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from profiling.workloads import WORKLOADS, WorkloadSpec, build_benchmark_workspace

ALL_MODES: tuple[str, ...] = (
    "bare_host",
    "crab_before_pr_plain",
    "crab_after_pr_plain",
    "crab_before_pr_zfs_write_keys",
    "crab_after_pr_ebpf_btf_vfs",
    "crab_after_pr_tracepoint_fallback",
)


def _summarize(samples: list[float]) -> dict[str, Any]:
    if not samples:
        return {"n": 0, "p50_ms": 0.0, "mean_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0, "stdev_ms": 0.0}
    ordered = sorted(samples)
    p95_idx = min(len(ordered) - 1, max(0, int(round(0.95 * (len(ordered) - 1)))))
    return {
        "n": len(samples),
        "p50_ms": round(statistics.median(ordered), 4),
        "mean_ms": round(statistics.fmean(ordered), 4),
        "p95_ms": round(ordered[p95_idx], 4),
        "min_ms": round(ordered[0], 4),
        "max_ms": round(ordered[-1], 4),
        "stdev_ms": round(statistics.stdev(ordered), 4) if len(ordered) > 1 else 0.0,
    }


def _detect_zpool() -> str:
    res = subprocess.run(["zpool", "list", "-H", "-o", "name"], capture_output=True, text=True, check=True)
    pools = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    if not pools:
        raise RuntimeError("No ZFS pool found on host")
    return "crab" if "crab" in pools else pools[0]


def _collect_host_info() -> dict[str, Any]:
    cpu_model = ""
    cpu_count = os.cpu_count() or 0
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    mem_gb = 0.0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                mem_gb = round(int(line.split()[1]) / (1024 * 1024), 2)
                break
    except OSError:
        pass
    zfs_ver = ""
    try:
        r = subprocess.run(["zfs", "version"], capture_output=True, text=True, check=False)
        zfs_ver = r.stdout.splitlines()[0].strip() if r.stdout else ""
    except OSError:
        pass
    return {
        "hostname": platform.node(),
        "kernel": platform.release(),
        "arch": platform.machine(),
        "cpu_model": cpu_model,
        "cpu_count": cpu_count,
        "mem_gb": mem_gb,
        "btf_vmlinux_present": Path("/sys/kernel/btf/vmlinux").is_file(),
        "zfs_version": zfs_ver,
        "python_version": platform.python_version(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _run_bare_host_mode(
    workloads: list[WorkloadSpec],
    *,
    zpool: str,
    warmup_override: int | None,
    iters_override: int | None,
) -> dict[str, Any]:
    import uuid

    run_id = f"bare-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    dataset = f"{zpool}/crab-prof-{run_id}"
    tmpdir = tempfile.mkdtemp(prefix="crab-prof-bare-")
    ws = Path(tmpdir) / "work"
    results: dict[str, Any] = {}
    created_dataset = False
    try:
        subprocess.run(
            ["zfs", "create", "-o", f"mountpoint={ws}", dataset],
            check=True,
            capture_output=True,
            text=True,
        )
        created_dataset = True
        build_benchmark_workspace(ws)
        for spec in workloads:
            warmup = warmup_override if warmup_override is not None else spec.default_warmup
            iters = iters_override if iters_override is not None else spec.default_iters
            wall_samples: list[float] = []
            for trial in range(-warmup, iters):
                if spec.pre_iter_argv is not None:
                    subprocess.run(list(spec.pre_iter_argv), cwd=ws, check=True, capture_output=True)
                t0 = time.perf_counter()
                proc = subprocess.run(
                    list(spec.argv),
                    cwd=ws,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"bare_host workload {spec.name} failed rc={proc.returncode} stderr={proc.stderr!r}"
                    )
                if trial >= 0:
                    wall_samples.append(dt_ms)
            results[spec.name] = {
                "wall": _summarize(wall_samples),
                "breakdown_mean_ms": {
                    "exec_wall_ms": _summarize(wall_samples)["mean_ms"],
                },
            }
            print(
                f"  [bare_host] {spec.name:20s} p50={results[spec.name]['wall']['p50_ms']:8.2f}ms "
                f"mean={results[spec.name]['wall']['mean_ms']:8.2f}ms p95={results[spec.name]['wall']['p95_ms']:8.2f}ms",
                flush=True,
            )
    finally:
        if created_dataset:
            subprocess.run(["zfs", "destroy", "-rf", dataset], check=False, capture_output=True)
        shutil.rmtree(tmpdir, ignore_errors=True)
    return results


def _run_crab_worker(
    mode: str,
    workload_names: list[str],
    *,
    image: str,
    zpool: str,
    warmup_override: int | None,
    iters_override: int | None,
) -> dict[str, Any]:
    from crab.engine import Engine, EngineConfig
    from crab.sandbox import Sandbox

    run_id = f"{mode.replace('_', '-')}-{os.getpid()}-{int(time.time())}"
    zfs_prefix = f"{zpool}/crab-prof-{run_id}"
    tmpdir = Path(tempfile.mkdtemp(prefix=f"crab-prof-{mode}-"))
    results: dict[str, Any] = {}
    engine = None
    sbx = None
    try:
        cfg = EngineConfig(
            runtime="runc",
            filesystem_backend="zfs",
            zfs_dataset_prefix=zfs_prefix,
            storage_root=tmpdir / "storage",
            runtime_root=tmpdir / "runtime",
            enable_interceptor=False,
            enable_sandbox_network=False,
            host_inspector_launch_mode="thread",
            host_inspector_port=0,
        )
        engine = Engine.start(cfg)
        sbx = Sandbox(image=image, engine=engine, network=False)
        rt = engine.runtime
        sid = sbx.sandbox_id
        host_work = rt.bundle_path_for(sid) / "rootfs" / "work"
        build_benchmark_workspace(host_work)

        for name in workload_names:
            spec = WORKLOADS[name]
            warmup = warmup_override if warmup_override is not None else spec.default_warmup
            iters = iters_override if iters_override is not None else spec.default_iters

            wall_samples: list[float] = []
            begin_samples: list[float] = []
            exec_wall_samples: list[float] = []
            end_samples: list[float] = []
            zfs_snap_samples: list[float] = []
            zfs_diff_samples: list[float] = []
            raw_events_samples: list[int] = []
            drops_total = 0
            last_counts: dict[str, Any] = {}
            backends_seen: set[str] = set()
            all_trials_exact = True
            any_trial_truncated = False
            any_zfs_write_truncated = False
            read_counts: list[int] = []
            write_counts: list[int] = []
            dir_counts: list[int] = []

            for trial in range(-warmup, iters):
                if spec.pre_iter_argv is not None:
                    pre = rt.exec(sid, list(spec.pre_iter_argv), cwd="/work", capture_output=True)
                    if pre.returncode != 0:
                        raise RuntimeError(f"pre_iter failed for {name}: {pre.stderr}")

                if mode in ("crab_before_pr_plain", "crab_after_pr_plain"):
                    t0 = time.perf_counter()
                    res = rt.exec(sid, list(spec.argv), cwd="/work", capture_output=True)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if res.returncode != 0:
                        raise RuntimeError(f"{mode} {name} failed rc={res.returncode} stderr={res.stderr}")
                    if trial >= 0:
                        wall_samples.append(dt_ms)
                        exec_wall_samples.append(dt_ms)

                elif mode == "crab_before_pr_zfs_write_keys":
                    t_all0 = time.perf_counter()
                    t_s0 = time.perf_counter()
                    snap = rt.begin_exec_write_tracking(sid)
                    s_ms = (time.perf_counter() - t_s0) * 1000.0
                    t_e0 = time.perf_counter()
                    res = rt.exec(sid, list(spec.argv), cwd="/work", capture_output=True)
                    e_ms = (time.perf_counter() - t_e0) * 1000.0
                    t_d0 = time.perf_counter()
                    wkeys, wtrunc = rt.finish_exec_write_tracking(
                        sid, snap, workspace_dir="/work", max_keys=10000, collect_diff=True
                    )
                    d_ms = (time.perf_counter() - t_d0) * 1000.0
                    dt_ms = (time.perf_counter() - t_all0) * 1000.0
                    if res.returncode != 0:
                        raise RuntimeError(f"{mode} {name} failed rc={res.returncode} stderr={res.stderr}")
                    if trial >= 0:
                        wall_samples.append(dt_ms)
                        zfs_snap_samples.append(s_ms)
                        exec_wall_samples.append(e_ms)
                        zfs_diff_samples.append(d_ms)
                        write_counts.append(len(wkeys))
                        if wtrunc:
                            any_zfs_write_truncated = True
                        last_counts = {
                            "write_keys_count": len(wkeys),
                            "write_keys_count_min": min(write_counts),
                            "write_keys_count_max": max(write_counts),
                            "any_trial_truncated": any_zfs_write_truncated,
                        }

                elif mode in ("crab_after_pr_ebpf_btf_vfs", "crab_after_pr_tracepoint_fallback"):
                    force_backend = (
                        "btf_vfs"
                        if mode == "crab_after_pr_ebpf_btf_vfs"
                        else "tracepoint_fallback"
                    )
                    t0 = time.perf_counter()
                    res = rt.exec(
                        sid,
                        list(spec.argv),
                        cwd="/work",
                        capture_output=True,
                        track_rw_sets=True,
                        track_write_keys=True,
                        workspace_dir="/work",
                        max_rw_keys=10000,
                        force_rw_backend=force_backend,
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if res.returncode != 0:
                        raise RuntimeError(f"{mode} {name} failed rc={res.returncode} stderr={res.stderr}")
                    if res.rw_sets_backend != force_backend:
                        raise RuntimeError(
                            f"{mode} {name} trial={trial}: expected rw_sets_backend={force_backend!r}, "
                            f"got {res.rw_sets_backend!r}"
                        )
                    if trial >= 0:
                        wall_samples.append(dt_ms)
                        m = res.rw_sets_metrics or {}
                        begin_samples.append(float(m.get("begin_ms", 0.0)))
                        exec_wall_samples.append(float(m.get("exec_wall_ms", dt_ms)))
                        end_samples.append(float(m.get("end_ms", 0.0)))
                        zfs_snap_samples.append(float(m.get("zfs_snap_ms", 0.0)))
                        zfs_diff_samples.append(float(m.get("zfs_diff_ms", 0.0)))
                        raw_events_samples.append(int(m.get("raw_events", 0)))
                        drops_total += int(res.ringbuf_drops)
                        backends_seen.add(str(res.rw_sets_backend or "unavailable"))
                        if not res.rw_sets_exact:
                            all_trials_exact = False
                        if res.rw_sets_truncated:
                            any_trial_truncated = True
                        read_counts.append(len(res.net_read_keys or ()))
                        write_counts.append(len(res.net_write_keys or ()))
                        dir_counts.append(len(res.dir_scan_keys or ()))
                        last_counts = {
                            "rw_sets_backend": res.rw_sets_backend,
                            "backends_seen": sorted(backends_seen),
                            "all_trials_exact": all_trials_exact,
                            "any_trial_truncated": any_trial_truncated,
                            "read_keys_count": len(res.net_read_keys or ()),
                            "read_keys_count_min": min(read_counts),
                            "read_keys_count_max": max(read_counts),
                            "write_keys_count": len(res.net_write_keys or ()),
                            "write_keys_count_min": min(write_counts),
                            "write_keys_count_max": max(write_counts),
                            "dir_scan_keys_count": len(res.dir_scan_keys or ()),
                            "dir_scan_keys_count_min": min(dir_counts),
                            "dir_scan_keys_count_max": max(dir_counts),
                        }
                else:
                    raise ValueError(f"Unknown mode: {mode}")

            breakdown: dict[str, Any] = {
                "exec_wall_ms": round(statistics.fmean(exec_wall_samples), 4) if exec_wall_samples else 0.0,
            }
            if begin_samples:
                breakdown["begin_ms"] = round(statistics.fmean(begin_samples), 4)
            if end_samples:
                breakdown["end_ms"] = round(statistics.fmean(end_samples), 4)
            if zfs_snap_samples:
                breakdown["zfs_snap_ms"] = round(statistics.fmean(zfs_snap_samples), 4)
            if zfs_diff_samples:
                breakdown["zfs_diff_ms"] = round(statistics.fmean(zfs_diff_samples), 4)

            entry: dict[str, Any] = {
                "wall": _summarize(wall_samples),
                "breakdown_mean_ms": breakdown,
            }
            if raw_events_samples:
                entry["raw_events_mean"] = round(statistics.fmean(raw_events_samples), 2)
                entry["ringbuf_drops_total"] = drops_total
            if last_counts:
                entry["tracking"] = last_counts
            results[name] = entry
            print(
                f"  [{mode}] {name:20s} p50={entry['wall']['p50_ms']:8.2f}ms "
                f"mean={entry['wall']['mean_ms']:8.2f}ms p95={entry['wall']['p95_ms']:8.2f}ms"
                + (
                    f" drops={drops_total} ev={entry.get('raw_events_mean', 0):.0f} "
                    f"R={last_counts.get('read_keys_count')} W={last_counts.get('write_keys_count')} "
                    f"D={last_counts.get('dir_scan_keys_count')}"
                    if mode.startswith("crab_after_pr_ebpf")
                    else ""
                ),
                flush=True,
            )
    finally:
        if sbx is not None:
            try:
                sbx.kill()
            except Exception:
                pass
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass
        list_res = subprocess.run(["zfs", "list", "-H", "-o", "name"], check=False, capture_output=True, text=True)
        for ds in (list_res.stdout or "").splitlines():
            ds = ds.strip()
            if ds == zfs_prefix or ds.startswith(zfs_prefix + "/") or ds.startswith(zfs_prefix + "-cache-"):
                subprocess.run(["zfs", "destroy", "-rf", ds], check=False, capture_output=True)
        shutil.rmtree(tmpdir, ignore_errors=True)
    return results


def _invoke_worker_subprocess(
    mode: str,
    repo_root: Path,
    workload_names: list[str],
    *,
    image: str,
    zpool: str,
    warmup_override: int | None,
    iters_override: int | None,
) -> dict[str, Any]:
    out_fd, out_path = tempfile.mkstemp(prefix=f"crab-prof-out-{mode}-", suffix=".json")
    os.close(out_fd)
    try:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-mode",
            mode,
            "--worker-out",
            out_path,
            "--image",
            image,
            "--zpool",
            zpool,
            "--workloads",
            ",".join(workload_names),
        ]
        if warmup_override is not None:
            cmd.extend(["--warmup", str(warmup_override)])
        if iters_override is not None:
            cmd.extend(["--iters", str(iters_override)])
        env = dict(os.environ)
        # Put the target repo_root FIRST on PYTHONPATH so before-PR modes genuinely
        # load pre-PR Python modules AND pre-PR fs_monitor binary, while profiling.*
        # stays importable via the current repo root appended second.
        env["PYTHONPATH"] = f"{repo_root}:{ROOT}"
        subprocess.run(cmd, env=env, check=True)
        return json.loads(Path(out_path).read_text(encoding="utf-8"))
    finally:
        try:
            os.unlink(out_path)
        except OSError:
            pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Crab sandbox & eBPF VFS overhead profiler")
    p.add_argument("--modes", default=",".join(ALL_MODES), help="Comma-separated modes to run")
    p.add_argument("--workloads", default=",".join(WORKLOADS.keys()), help="Comma-separated workloads")
    p.add_argument("--image", default="crab-profiling-bench:latest", help="Container image for Crab modes")
    p.add_argument("--zpool", default="", help="ZFS pool name (auto-detected if empty)")
    p.add_argument("--baseline-repo", default="", help="Path to pre-PR Crab checkout for before-PR modes")
    p.add_argument("--warmup", type=int, default=None, help="Override warmup iterations")
    p.add_argument("--iters", type=int, default=None, help="Override measured iterations")
    p.add_argument("--json-out", default="", help="Write raw benchmark results JSON to this path")
    # Internal worker dispatch flags
    p.add_argument("--worker-mode", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-out", default="", help=argparse.SUPPRESS)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    zpool = args.zpool or _detect_zpool()
    workload_names = [w.strip() for w in args.workloads.split(",") if w.strip()]
    for w in workload_names:
        if w not in WORKLOADS:
            raise SystemExit(f"Unknown workload: {w!r}")

    if args.worker_mode:
        res = _run_crab_worker(
            args.worker_mode,
            workload_names,
            image=args.image,
            zpool=zpool,
            warmup_override=args.warmup,
            iters_override=args.iters,
        )
        Path(args.worker_out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        return 0

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    needs_baseline = any(m.startswith("crab_before_pr_") for m in modes)
    if needs_baseline and not args.baseline_repo:
        raise SystemExit(
            "Error: --baseline-repo <path-to-pre-PR-checkout> is required when running crab_before_pr_* modes."
        )
    baseline_repo = Path(args.baseline_repo).resolve() if args.baseline_repo else ROOT
    if needs_baseline and baseline_repo == ROOT:
        raise SystemExit(
            "Error: --baseline-repo must point to a distinct pre-PR checkout, not the current working tree."
        )
    host_info = _collect_host_info()
    report: dict[str, Any] = {
        "host": host_info,
        "image": args.image,
        "zpool": zpool,
        "workloads": {
            name: {
                "description": WORKLOADS[name].description,
                "argv": list(WORKLOADS[name].argv),
                "expected_syscalls_note": WORKLOADS[name].expected_syscalls_note,
            }
            for name in workload_names
        },
        "modes": {},
    }

    print(
        f"Running Crab overhead benchmark on {host_info['hostname']} "
        f"(Linux {host_info['kernel']}, {host_info['cpu_count']}x {host_info['cpu_model']}, "
        f"BTF={host_info['btf_vmlinux_present']}, ZFS={host_info['zfs_version']})",
        flush=True,
    )

    for mode in modes:
        print(f"\n=== Mode: {mode} ===", flush=True)
        if mode == "bare_host":
            report["modes"][mode] = _run_bare_host_mode(
                [WORKLOADS[n] for n in workload_names],
                zpool=zpool,
                warmup_override=args.warmup,
                iters_override=args.iters,
            )
        elif mode in ("crab_before_pr_plain", "crab_before_pr_zfs_write_keys"):
            report["modes"][mode] = _invoke_worker_subprocess(
                mode,
                baseline_repo,
                workload_names,
                image=args.image,
                zpool=zpool,
                warmup_override=args.warmup,
                iters_override=args.iters,
            )
        else:
            report["modes"][mode] = _invoke_worker_subprocess(
                mode,
                ROOT,
                workload_names,
                image=args.image,
                zpool=zpool,
                warmup_override=args.warmup,
                iters_override=args.iters,
            )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved raw results to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
