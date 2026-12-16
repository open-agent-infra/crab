#!/usr/bin/env python3
"""High-concurrency (1 / 16 / 32 / 64) eBPF VFS shared-ringbuf scalability &
fs_monitor CPU/RSS profiler for Crab per-command RW-set tracking (#32).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from profiling.bench_exec_overhead import _collect_host_info, _detect_zpool, _summarize
from profiling.workloads import build_benchmark_workspace


def _read_proc_cpu_seconds(pid: int) -> float:
    stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    # Field 2 (comm) may contain spaces/parentheses; anchor at last ')'.
    after_comm = stat_text[stat_text.rfind(")") + 2 :].split()
    utime = int(after_comm[11])
    stime = int(after_comm[12])
    clk_tck = float(os.sysconf("SC_CLK_TCK"))
    return (utime + stime) / clk_tck


def _read_proc_mem_mib(pid: int) -> tuple[float, float]:
    rss_kb = 0
    hwm_kb = 0
    for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            rss_kb = int(line.split()[1])
        elif line.startswith("VmHWM:"):
            hwm_kb = int(line.split()[1])
    return (round(rss_kb / 1024.0, 2), round(hwm_kb / 1024.0, 2))


def _find_fs_monitor_pid(engine: Any) -> int:
    srv = getattr(engine, "_host_inspector_server", None)
    daemon = getattr(srv, "_daemon", None)
    mon = getattr(daemon, "_fs_monitor", None)
    proc = getattr(mon, "_process", None)
    pid = getattr(proc, "pid", None)
    if pid is not None and int(pid) > 0:
        return int(pid)
    raise RuntimeError("Could not locate live fs_monitor PID on Engine")


def _worker_argv(workload: str, worker_id: int, wave_idx: int) -> list[str]:
    if workload == "concurrent_repo_scan_and_write":
        pkg_idx = worker_id % 20
        script = (
            "import os\n"
            f"w = {worker_id}\n"
            f"p = {pkg_idx}\n"
            "for i in range(20):\n"
            "    os.stat(f'/work/src/pkg_00/mod_{i:02d}.py')\n"
            "for j in range(5):\n"
            "    os.path.exists(f'/work/missing_probe_w{w}_{j}.cfg')\n"
            "total = 0\n"
            "for k in range(10):\n"
            "    with open(f'/work/src/pkg_{p:02d}/mod_{k:02d}.py', 'r') as f:\n"
            "        total += len(f.read())\n"
            "os.makedirs('/work/out', exist_ok=True)\n"
            f"tmp = '/work/out/.tmp_w{worker_id:03d}_{wave_idx}'\n"
            f"dst = '/work/out/worker_{worker_id:03d}.txt'\n"
            "with open(tmp, 'w') as f:\n"
            "    f.write(f'{w}:{total}\\n')\n"
            "os.replace(tmp, dst)\n"
        )
        return ["python3", "-I", "-c", script]

    if workload == "concurrent_ephemeral_io_burst":
        script = (
            "import os\n"
            f"w = {worker_id}\n"
            "with open('/work/data/blob_64m.bin', 'rb') as f:\n"
            "    for _ in range(1024):\n"
            "        if not f.read(4096):\n"
            "            break\n"
            "for j in range(3):\n"
            "    os.path.exists(f'/work/missing_burst_w{w}_{j}.cfg')\n"
            "for i in range(40):\n"
            f"    p = f'/work/.ephem_w{worker_id:03d}_{wave_idx}_{{i}}.scratch'\n"
            "    with open(p, 'wb') as f:\n"
            "        f.write(b'x' * 512)\n"
            "    with open(p, 'rb') as f:\n"
            "        _ = f.read(16)\n"
            "    os.unlink(p)\n"
            "os.makedirs('/work/out', exist_ok=True)\n"
            f"with open('/work/out/burst_w{worker_id:03d}.txt', 'w') as f:\n"
            "    f.write(f'{w}\\n')\n"
        )
        return ["python3", "-I", "-c", script]

    raise ValueError(f"Unknown concurrent workload: {workload!r}")


def _verify_worker_result(workload: str, worker_id: int, res: Any) -> str | None:
    if res.returncode != 0:
        return f"rc={res.returncode} stderr={res.stderr!r}"
    if res.rw_sets_backend != "btf_vfs":
        return f"unexpected backend={res.rw_sets_backend!r}"
    if int(res.ringbuf_drops) != 0:
        return f"ringbuf_drops={res.ringbuf_drops}"
    if not res.rw_sets_exact:
        return "rw_sets_exact=False"
    if res.rw_sets_truncated:
        return "rw_sets_truncated=True"
    metrics = res.rw_sets_metrics
    if not isinstance(metrics, dict):
        return "missing rw_sets_metrics"
    for req_key in ("begin_ms", "exec_wall_ms", "end_ms", "raw_events"):
        if req_key not in metrics:
            return f"missing metric key {req_key!r}"
    reads = set(res.net_read_keys or ())
    writes = sorted(res.net_write_keys or ())
    negs = set(res.neg_read_keys or ())
    if workload == "concurrent_repo_scan_and_write":
        pkg_idx = worker_id % 20
        expected_reads = (
            {f"src/pkg_00/mod_{i:02d}.py" for i in range(20)}
            | {f"src/pkg_{pkg_idx:02d}/mod_{k:02d}.py" for k in range(10)}
            | {"out"}
        )
        if reads != expected_reads:
            missing = sorted(expected_reads - reads)
            extra = sorted(reads - expected_reads)
            return f"read mismatch missing={missing[:5]!r} extra={extra[:5]!r}"
        expected_w = [f"out/worker_{worker_id:03d}.txt"]
        if writes != expected_w:
            return f"unexpected writes={writes!r} expected={expected_w!r}"
        expected_negs = {f"missing_probe_w{worker_id}_{j}.cfg" for j in range(5)}
        if negs != expected_negs:
            missing = sorted(expected_negs - negs)
            extra = sorted(negs - expected_negs)
            return f"neg_read mismatch missing={missing[:5]!r} extra={extra[:5]!r}"
    elif workload == "concurrent_ephemeral_io_burst":
        expected_reads = {"data/blob_64m.bin", "out"}
        if reads != expected_reads:
            return f"unexpected reads={sorted(reads)!r} expected={sorted(expected_reads)!r}"
        expected_negs = {f"missing_burst_w{worker_id}_{j}.cfg" for j in range(3)}
        if negs != expected_negs:
            return f"unexpected neg_reads={sorted(negs)!r} expected={sorted(expected_negs)!r}"
        expected_w = [f"out/burst_w{worker_id:03d}.txt"]
        if writes != expected_w:
            return f"unexpected writes={writes!r} expected={expected_w!r}"
    return None


def run_benchmark(
    *,
    concurrencies: list[int],
    workloads: list[str],
    pool_size: int,
    warmup_waves: int,
    measured_waves: int,
    serial_iters: int,
    image: str,
    zpool: str,
) -> dict[str, Any]:
    from crab.engine import Engine, EngineConfig
    from crab.sandbox import Sandbox

    run_id = f"conc-{os.getpid()}-{int(time.time())}"
    zfs_prefix = f"{zpool}/crab-prof-{run_id}"
    tmpdir = Path(tempfile.mkdtemp(prefix="crab-prof-conc-"))
    host_info = _collect_host_info()
    engine = None
    sandboxes: list[Sandbox] = []
    results: dict[str, Any] = {
        "host": host_info,
        "image": image,
        "zpool": zpool,
        "sandbox_pool_size": pool_size,
        "concurrencies": concurrencies,
        "workloads": {},
    }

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
        rt = engine.runtime
        fs_mon_pid = _find_fs_monitor_pid(engine)
        fs_mon = engine._host_inspector_server._daemon._fs_monitor
        bpf_overlap_lock = threading.Lock()
        bpf_tracking_enabled = False
        bpf_active_sessions = 0
        bpf_peak_sessions = 0
        orig_begin_rw = fs_mon.begin_exec_rw
        orig_end_rw = fs_mon.end_exec_rw

        def _wrapped_begin_rw(*args: Any, **kwargs: Any) -> dict[str, object]:
            nonlocal bpf_active_sessions, bpf_peak_sessions
            reply = orig_begin_rw(*args, **kwargs)
            if reply.get("ok"):
                with bpf_overlap_lock:
                    bpf_active_sessions += 1
                    if bpf_tracking_enabled and bpf_active_sessions > bpf_peak_sessions:
                        bpf_peak_sessions = bpf_active_sessions
            return reply

        def _wrapped_end_rw(*args: Any, **kwargs: Any) -> dict[str, object]:
            nonlocal bpf_active_sessions
            with bpf_overlap_lock:
                if bpf_active_sessions > 0:
                    bpf_active_sessions -= 1
            return orig_end_rw(*args, **kwargs)

        fs_mon.begin_exec_rw = _wrapped_begin_rw  # type: ignore[method-assign]
        fs_mon.end_exec_rw = _wrapped_end_rw  # type: ignore[method-assign]
        rss0, hwm0 = _read_proc_mem_mib(fs_mon_pid)
        results["fs_monitor_baseline"] = {"pid": fs_mon_pid, "rss_mib": rss0, "hwm_mib": hwm0}
        print(
            f"Launching pool of {pool_size} ZFS sandboxes (fs_monitor pid={fs_mon_pid}, "
            f"baseline RSS={rss0:.2f} MiB)...",
            flush=True,
        )
        for idx in range(pool_size):
            sbx = Sandbox(image=image, engine=engine, network=False)
            host_work = rt.bundle_path_for(sbx.sandbox_id) / "rootfs" / "work"
            build_benchmark_workspace(host_work)
            (host_work / "out").mkdir(exist_ok=True)
            sandboxes.append(sbx)
        print(f"Pool ready ({pool_size} sandboxes).", flush=True)

        for workload in workloads:
            results["workloads"][workload] = {}
            print(f"\n=== Concurrent Workload: {workload} ===", flush=True)
            for conc in concurrencies:
                waves = serial_iters if conc == 1 else measured_waves
                warm = 2 if conc == 1 else warmup_waves

                wall_samples: list[float] = []
                begin_samples: list[float] = []
                exec_wall_samples: list[float] = []
                end_samples: list[float] = []
                raw_events_total = 0
                drops_total = 0
                all_exact = True
                isolation_errors: list[str] = []
                active_lock = threading.Lock()
                active_now = 0
                peak_active = 0

                def _exec_wave(wave_idx: int, *, track_peak: bool) -> tuple[list[Any], float]:
                    barrier = threading.Barrier(conc)

                    def _one(worker_id: int) -> tuple[int, Any, float]:
                        nonlocal active_now, peak_active
                        sid = sandboxes[worker_id % len(sandboxes)].sandbox_id
                        argv = _worker_argv(workload, worker_id, wave_idx)
                        barrier.wait()
                        if track_peak:
                            with active_lock:
                                active_now += 1
                                if active_now > peak_active:
                                    peak_active = active_now
                        t0 = time.perf_counter()
                        try:
                            res = rt.exec(
                                sid,
                                argv,
                                cwd="/work",
                                capture_output=True,
                                track_rw_sets=True,
                                workspace_dir="/work",
                                max_rw_keys=10000,
                                force_rw_backend="btf_vfs",
                            )
                        finally:
                            if track_peak:
                                with active_lock:
                                    active_now -= 1
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        return (worker_id, res, dt_ms)

                    t_wave0 = time.perf_counter()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                        futs = [pool.submit(_one, wid) for wid in range(conc)]
                        out = [f.result() for f in futs]
                    wave_s = time.perf_counter() - t_wave0
                    return (out, wave_s)

                for w_idx in range(-warm, 0):
                    _exec_wave(w_idx, track_peak=False)

                with bpf_overlap_lock:
                    bpf_peak_sessions = 0
                    bpf_tracking_enabled = True
                cpu_before = _read_proc_cpu_seconds(fs_mon_pid)
                t_meas0 = time.perf_counter()
                for w_idx in range(waves):
                    wave_out, _wave_s = _exec_wave(w_idx, track_peak=True)
                    for wid, res, dt_ms in wave_out:
                        wall_samples.append(dt_ms)
                        err = _verify_worker_result(workload, wid, res)
                        if err is not None and len(isolation_errors) < 10:
                            isolation_errors.append(f"wave={w_idx} w={wid}: {err}")
                        m = res.rw_sets_metrics or {}
                        begin_samples.append(float(m.get("begin_ms", 0.0)))
                        exec_wall_samples.append(float(m.get("exec_wall_ms", dt_ms)))
                        end_samples.append(float(m.get("end_ms", 0.0)))
                        raw_events_total += int(m.get("raw_events", 0))
                        drops_total += int(res.ringbuf_drops)
                        if not res.rw_sets_exact:
                            all_exact = False
                measured_wall_s = time.perf_counter() - t_meas0
                cpu_after = _read_proc_cpu_seconds(fs_mon_pid)
                with bpf_overlap_lock:
                    bpf_tracking_enabled = False
                    cell_peak_bpf_sessions = bpf_peak_sessions
                rss_mib, hwm_mib = _read_proc_mem_mib(fs_mon_pid)

                total_execs = len(wall_samples)
                cpu_delta_s = max(0.0, cpu_after - cpu_before)
                cpu_pct = round(100.0 * cpu_delta_s / measured_wall_s, 2) if measured_wall_s > 0 else 0.0
                cpu_ms_per_exec = round(1000.0 * cpu_delta_s / total_execs, 4) if total_execs > 0 else 0.0
                throughput = round(total_execs / measured_wall_s, 2) if measured_wall_s > 0 else 0.0

                cell = {
                    "concurrency": conc,
                    "peak_concurrent_active_execs": peak_active,
                    "peak_active_bpf_sessions": cell_peak_bpf_sessions,
                    "measured_waves": waves,
                    "total_execs": total_execs,
                    "measured_wall_s": round(measured_wall_s, 4),
                    "throughput_execs_per_s": throughput,
                    "wall": _summarize(wall_samples),
                    "begin": _summarize(begin_samples),
                    "exec_wall": _summarize(exec_wall_samples),
                    "end": _summarize(end_samples),
                    "raw_events_total": raw_events_total,
                    "raw_events_mean_per_exec": round(raw_events_total / total_execs, 2) if total_execs else 0.0,
                    "ringbuf_drops_total": drops_total,
                    "all_trials_exact": all_exact,
                    "isolation_verified": len(isolation_errors) == 0,
                    "isolation_errors": isolation_errors,
                    "fs_monitor": {
                        "cpu_s": round(cpu_delta_s, 4),
                        "cpu_pct_of_one_core": cpu_pct,
                        "cpu_ms_per_exec": cpu_ms_per_exec,
                        "rss_mib": rss_mib,
                        "hwm_mib": hwm_mib,
                    },
                }
                results["workloads"][workload][str(conc)] = cell
                print(
                    f"  C={conc:2d} (peak_exec={peak_active:2d}, peak_bpf={cell_peak_bpf_sessions:2d}, {total_execs:3d} execs) "
                    f"wall p50={cell['wall']['p50_ms']:7.2f}ms p95={cell['wall']['p95_ms']:7.2f}ms | "
                    f"begin p50={cell['begin']['p50_ms']:5.2f}ms end p50={cell['end']['p50_ms']:6.2f}ms "
                    f"p95={cell['end']['p95_ms']:6.2f}ms | "
                    f"tput={throughput:6.2f}/s | drops={drops_total} exact={all_exact} iso={cell['isolation_verified']} | "
                    f"fs_mon CPU={cpu_pct:5.1f}% ({cpu_ms_per_exec:.3f}ms/exec) RSS={rss_mib:.1f}MiB",
                    flush=True,
                )
    finally:
        for sbx in sandboxes:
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

    gate_passed = True
    for _wl, cells in results["workloads"].items():
        for _c, cell in cells.items():
            conc_val = int(cell.get("concurrency", 1))
            min_bpf_overlap = min(conc_val, 4) if conc_val >= 16 else 1
            if (
                int(cell.get("ringbuf_drops_total", 1)) != 0
                or not bool(cell.get("all_trials_exact", False))
                or not bool(cell.get("isolation_verified", False))
                or int(cell.get("peak_active_bpf_sessions", 0)) < min_bpf_overlap
            ):
                gate_passed = False
    results["gate_passed"] = gate_passed
    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="High-concurrency eBPF VFS ringbuf scalability benchmark")
    p.add_argument("--concurrencies", default="1,16,32,64", help="Comma-separated concurrency levels")
    p.add_argument(
        "--workloads",
        default="concurrent_repo_scan_and_write,concurrent_ephemeral_io_burst",
        help="Comma-separated concurrent workloads",
    )
    p.add_argument("--pool-size", type=int, default=16, help="Number of ZFS sandboxes in the pool")
    p.add_argument("--warmup-waves", type=int, default=1, help="Warmup waves for C > 1")
    p.add_argument("--measured-waves", type=int, default=5, help="Measured waves for C > 1")
    p.add_argument("--serial-iters", type=int, default=20, help="Measured iterations for C == 1")
    p.add_argument("--image", default="crab-profiling-bench:latest", help="Container image")
    p.add_argument("--zpool", default="", help="ZFS pool name (auto-detected if empty)")
    p.add_argument("--json-out", default="", help="Output JSON path")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    zpool = args.zpool or _detect_zpool()
    concs = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
    workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]
    report = run_benchmark(
        concurrencies=concs,
        workloads=workloads,
        pool_size=max(1, int(args.pool_size)),
        warmup_waves=max(0, int(args.warmup_waves)),
        measured_waves=max(1, int(args.measured_waves)),
        serial_iters=max(1, int(args.serial_iters)),
        image=args.image,
        zpool=zpool,
    )
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved concurrent benchmark results to {out}", flush=True)
    if not report.get("gate_passed", False):
        print("CONCURRENCY GATE FAILED: drops, non-exactness, or isolation errors detected.", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
