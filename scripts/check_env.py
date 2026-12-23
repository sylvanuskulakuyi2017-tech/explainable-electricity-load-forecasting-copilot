"""Step 0 environment check.

    python scripts/check_env.py            # full check (GPU required)
    python scripts/check_env.py --cpu-ok   # allow running without a GPU

Checks: Python version, required packages, PyTorch + CUDA on the GTX 1060
(sm_61 kernels present, a real GPU computation), .env present with an API
key (never printed), .env not tracked by git, and no API-key-like strings in
tracked files. Exits with status 1 if any check fails. Paste the output into
the Step 0 evidence.
"""
from __future__ import annotations

import importlib
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ["numpy", "pandas", "anthropic", "mcp", "dotenv", "pytest"]
KEY_PATTERN = re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}")
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))


def git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def main() -> int:
    cpu_ok = "--cpu-ok" in sys.argv

    # Python
    v = sys.version_info
    check("python >= 3.10", v >= (3, 10), platform.python_version())

    # packages
    for mod in REQUIRED:
        try:
            m = importlib.import_module(mod)
            check(f"import {mod}", True, getattr(m, "__version__", ""))
        except ImportError as e:
            check(f"import {mod}", False, str(e))

    # PyTorch and GPU
    try:
        import torch
        check("import torch", True, f"{torch.__version__} (CUDA build {torch.version.cuda})")
        cuda = torch.cuda.is_available()
        check("CUDA available", cuda or cpu_ok, "yes" if cuda else "no GPU visible")
        if cuda:
            name = torch.cuda.get_device_name(0)
            cap = torch.cuda.get_device_capability(0)
            arch = f"sm_{cap[0]}{cap[1]}"
            supported = any(kernel.startswith("sm_") and kernel[3:].isdigit() and int(kernel[3:]) // 10 == cap[0] and int(kernel[3:]) % 10 <= cap[1] for kernel in torch.cuda.get_arch_list())
            check("GPU kernels for this card", supported,
                  f"{name}, {arch}; wheel supports {' '.join(torch.cuda.get_arch_list())}")
            try:
                a = torch.randn(512, 512, device="cuda")
                b = (a @ a.T).sum().item()
                lstm = torch.nn.LSTM(8, 16, batch_first=True).cuda()
                out, _ = lstm(torch.randn(4, 168, 8, device="cuda"))
                check("GPU matmul + LSTM forward", out.shape == (4, 168, 16), f"checksum {b:.1f}")
            except Exception as e:  # e.g. "no kernel image is available"
                check("GPU matmul + LSTM forward", False, str(e)[:120])
    except ImportError as e:
        check("import torch", False, str(e))

    # secrets
    env = ROOT / ".env"
    has_key = env.exists() and bool(re.search(r"^ANTHROPIC_API_KEY=\S+", env.read_text(), re.M)) \
        and "your-key-here" not in env.read_text()
    check(".env with ANTHROPIC_API_KEY", has_key, "present (value not shown)" if has_key else "missing; copy .env.example")

    tracked = git("ls-files")
    if tracked is None:
        check("git repository", False, "not a git repo or git missing")
    else:
        files = tracked.split()
        check(".env not tracked", ".env" not in files, "")
        leaks = [f for f in files if (ROOT / f).is_file()
                 and (ROOT / f).stat().st_size < 2_000_000
                 and KEY_PATTERN.search((ROOT / f).read_text(errors="ignore"))]
        check("no API keys in tracked files", not leaks, ", ".join(leaks))
        remote = (git("remote", "get-url", "origin") or "").strip()
        check("GitHub remote set", "github.com" in remote, remote or "no origin remote")

    # report
    print(f"Environment check  {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    print(f"OS: {platform.platform()}")
    width = max(len(n) for n, _, _ in results)
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<{width}}  {detail}")
    failed = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - failed}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
