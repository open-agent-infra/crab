from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WorkloadSpec:
    name: str
    description: str
    argv: tuple[str, ...]
    default_warmup: int
    default_iters: int
    pre_iter_argv: tuple[str, ...] | None = None
    expected_syscalls_note: str = ""


_IO_BURST_SCRIPT = r"""
import mmap
import os
from pathlib import Path

ws = Path(os.getcwd())
blob = ws / "data" / "blob_64m.bin"
out_path = ws / "data" / "out_32m.bin"

# 1. 64 MiB chunked read (16,384 read(2) syscalls of 4 KiB)
total = 0
with open(blob, "rb", buffering=0) as f:
    while True:
        chunk = f.read(4096)
        if not chunk:
            break
        total += len(chunk)
assert total == 64 * 1024 * 1024

# 2. mmap read of the same 64 MiB file
with open(blob, "rb") as f:
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    assert mm[0] == 0x42 and mm[-1] == 0x42
    mm.close()

# 3. 32 MiB chunked write (8,192 write(2) syscalls of 4 KiB)
block = b"W" * 4096
with open(out_path, "wb", buffering=0) as f:
    for _ in range(8192):
        f.write(block)

# 4. 200 ephemeral create + write + read + unlink temp files (should net-cancel to empty)
tmp_dir = ws / "data" / "ephemeral_burst"
tmp_dir.mkdir(exist_ok=True)
for i in range(200):
    p = tmp_dir / f"tmp_{i:03d}.scratch"
    p.write_bytes(b"scratch-payload-1234567890")
    assert p.read_bytes() == b"scratch-payload-1234567890"
    p.unlink()
""".lstrip()


def build_benchmark_workspace(workspace_root: Path) -> None:
    """Populate a deterministic, offline multi-language repository inside
    ``workspace_root`` for apples-to-apples bare-host vs Crab benchmarking."""
    workspace_root.mkdir(parents=True, exist_ok=True)

    # 1. 400 Python modules across 20 packages (for git status, grep, tree scan, pytest)
    src_root = workspace_root / "src"
    src_root.mkdir(exist_ok=True)
    (src_root / "__init__.py").write_text("", encoding="utf-8")
    for pkg_idx in range(20):
        pkg_dir = src_root / f"pkg_{pkg_idx:02d}"
        pkg_dir.mkdir(exist_ok=True)
        (pkg_dir / "__init__.py").write_text(f"PKG_ID = {pkg_idx}\n", encoding="utf-8")
        for mod_idx in range(20):
            marker = "CRAB_NEEDLE_MATCH" if (pkg_idx * 20 + mod_idx) % 13 == 0 else "normal_line"
            content = (
                f'"""Module pkg_{pkg_idx:02d}.mod_{mod_idx:02d}."""\n\n'
                f"FACTOR = {pkg_idx + 1}\n"
                f"OFFSET = {mod_idx}\n"
                f'TAG = "{marker}"\n\n'
                f"def compute(x: int) -> int:\n"
                f"    acc = x * FACTOR + OFFSET\n"
                f"    for i in range(8):\n"
                f"        acc = (acc ^ (i * 31)) + (acc & 0xFF)\n"
                f"    return acc\n"
            )
            (pkg_dir / f"mod_{mod_idx:02d}.py").write_text(content, encoding="utf-8")

    # 2. 60 pytest tests across 6 files exercising imports + computations + assertions
    tests_dir = workspace_root / "tests"
    tests_dir.mkdir(exist_ok=True)
    for t_idx in range(6):
        lines = [
            f"from src.pkg_{t_idx:02d} import "
            + ", ".join(f"mod_{m:02d}" for m in range(10)),
            "",
        ]
        for m in range(10):
            lines.extend(
                [
                    f"def test_pkg_{t_idx:02d}_mod_{m:02d}(tmp_path):",
                    f"    val = mod_{m:02d}.compute({t_idx + m + 3})",
                    "    assert isinstance(val, int)",
                    f"    p = tmp_path / 'out_{t_idx}_{m}.txt'",
                    "    p.write_text(str(val), encoding='utf-8')",
                    "    assert int(p.read_text(encoding='utf-8')) == val",
                    "",
                ]
            )
        (tests_dir / f"test_suite_{t_idx:02d}.py").write_text(
            "\n".join(lines), encoding="utf-8"
        )

    # 3. 16-file C project with shared headers for gcc -O2 build & link
    inc_dir = workspace_root / "include"
    csrc_dir = workspace_root / "csrc"
    build_dir = workspace_root / "build"
    inc_dir.mkdir(exist_ok=True)
    csrc_dir.mkdir(exist_ok=True)
    build_dir.mkdir(exist_ok=True)

    (inc_dir / "common.h").write_text(
        "#ifndef CRAB_BENCH_COMMON_H\n"
        "#define CRAB_BENCH_COMMON_H\n"
        "#include <stdint.h>\n"
        "#include <stddef.h>\n"
        "static inline uint64_t mix64(uint64_t x) {\n"
        "    x ^= x >> 30;\n"
        "    x *= 0xbf58476d1ce4e5b9ULL;\n"
        "    x ^= x >> 27;\n"
        "    x *= 0x94d049bb133111ebULL;\n"
        "    return x ^ (x >> 31);\n"
        "}\n"
        + "".join(f"uint64_t unit_{i:02d}_eval(uint64_t seed);\n" for i in range(16))
        + "#endif\n",
        encoding="utf-8",
    )
    for i in range(16):
        (csrc_dir / f"unit_{i:02d}.c").write_text(
            '#include "common.h"\n'
            f"uint64_t unit_{i:02d}_eval(uint64_t seed) {{\n"
            f"    uint64_t acc = seed + {i + 1}ULL;\n"
            "    for (int k = 0; k < 64; k++) {\n"
            f"        acc = mix64(acc + (uint64_t)k * {i + 7}ULL);\n"
            "    }\n"
            "    return acc;\n"
            "}\n",
            encoding="utf-8",
        )
    (csrc_dir / "main.c").write_text(
        '#include "common.h"\n'
        "#include <stdio.h>\n"
        "int main(void) {\n"
        "    uint64_t total = 0;\n"
        + "".join(f"    total ^= unit_{i:02d}_eval(total + {i + 1}ULL);\n" for i in range(16))
        + '    printf("%llu\\n", (unsigned long long)total);\n'
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )

    # 4. Data & scripts for large_io_burst (64 MiB binary file + script)
    data_dir = workspace_root / "data"
    scripts_dir = workspace_root / "scripts"
    data_dir.mkdir(exist_ok=True)
    scripts_dir.mkdir(exist_ok=True)
    (scripts_dir / "io_burst.py").write_text(_IO_BURST_SCRIPT, encoding="utf-8")

    blob_path = data_dir / "blob_64m.bin"
    chunk_1m = b"\x42" * (1024 * 1024)
    with open(blob_path, "wb") as fh:
        for _ in range(64):
            fh.write(chunk_1m)

    # 5. Initialize clean git repo (ignore large binary blob & build outputs)
    (workspace_root / ".gitignore").write_text(
        "build/\ndata/blob_64m.bin\ndata/out_32m.bin\ndata/ephemeral_burst/\n__pycache__/\n.pytest_cache/\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["GIT_AUTHOR_NAME"] = "crab-bench"
    env["GIT_AUTHOR_EMAIL"] = "bench@crab.local"
    env["GIT_COMMITTER_NAME"] = "crab-bench"
    env["GIT_COMMITTER_EMAIL"] = "bench@crab.local"
    subprocess.run(["git", "init", "-q"], cwd=workspace_root, env=env, check=True)
    subprocess.run(["git", "add", "."], cwd=workspace_root, env=env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial bench repo"], cwd=workspace_root, env=env, check=True)

    # Leave 2 tracked source files dirty so git status + git diff exercise real diffs
    dirty_a = src_root / "pkg_00" / "mod_00.py"
    dirty_a.write_text(dirty_a.read_text(encoding="utf-8") + "\n# local edit A\n", encoding="utf-8")
    dirty_b = src_root / "pkg_10" / "mod_05.py"
    dirty_b.write_text(dirty_b.read_text(encoding="utf-8") + "\n# local edit B\n", encoding="utf-8")


WORKLOADS: dict[str, WorkloadSpec] = {
    "noop_exec": WorkloadSpec(
        name="noop_exec",
        description="Minimal `/bin/true` command isolating fixed per-exec control-plane and runc entry floor",
        argv=("/bin/true",),
        default_warmup=5,
        default_iters=30,
        expected_syscalls_note="0 workspace files; pure fixed per-exec latency",
    ),
    "git_status_diff": WorkloadSpec(
        name="git_status_diff",
        description="`git status --porcelain && git diff --stat` over a 400-file git repo with 2 dirty files",
        argv=("/bin/sh", "-c", "git status --porcelain >/dev/null && git diff --stat >/dev/null"),
        default_warmup=3,
        default_iters=25,
        expected_syscalls_note="400+ stat/open/iterate_dir + .git/index mmap read",
    ),
    "tree_grep_scan": WorkloadSpec(
        name="tree_grep_scan",
        description="Recursive directory walk + regex grep across 400 Python modules",
        argv=("/bin/sh", "-c", "grep -rl CRAB_NEEDLE_MATCH src >/dev/null"),
        default_warmup=3,
        default_iters=25,
        expected_syscalls_note="21 directory scans + 421 file opens/reads",
    ),
    "large_io_burst": WorkloadSpec(
        name="large_io_burst",
        description="64 MiB chunked read (16,384 read() calls) + 64 MiB mmap boundary read + 32 MiB chunked write (8,192 write() calls) + 200 ephemeral create/write/read/unlink temp files",
        argv=("python3", "-I", "scripts/io_burst.py"),
        pre_iter_argv=("/bin/sh", "-c", "rm -f data/out_32m.bin"),
        default_warmup=2,
        default_iters=10,
        expected_syscalls_note="24,576+ read/write syscalls + 200 temp file lifecycles; verifies in-kernel dedup & 0 ringbuf drops",
    ),
    "pytest_suite": WorkloadSpec(
        name="pytest_suite",
        description="`python3 -B -m pytest -q` executing 60 unit tests across 6 modules importing 60 workspace Python files without bytecode cache",
        argv=("python3", "-B", "-m", "pytest", "-q", "-o", "cache_dir=/tmp/pytest_cache_bench", "-p", "no:cacheprovider", "tests"),
        default_warmup=2,
        default_iters=10,
        expected_syscalls_note="Heavy Python .py source import open/dir-scan (66+ workspace files) + tmp_path read/write",
    ),
    "c_multi_file_build": WorkloadSpec(
        name="c_multi_file_build",
        description="`gcc -O2` compiling 17 C source files with shared headers into object files and linking final binary",
        argv=(
            "/bin/sh",
            "-c",
            "gcc -O2 -Iinclude csrc/*.c -o build/bench_app && ./build/bench_app >/dev/null",
        ),
        pre_iter_argv=("/bin/sh", "-c", "rm -rf build/*"),
        default_warmup=2,
        default_iters=10,
        expected_syscalls_note="17x cc1/as/collect2/ld fork trees + repeated header opens + temp .s/.o files",
    ),
}
