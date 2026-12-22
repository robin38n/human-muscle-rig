"""`pipeline test`: pytest on every test file, each in a process of its own, as many at a time as there are jobs."""

import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import parallel
from .paths import ROOT


def run(paths=(), log=print):
    """Run pytest on each of `paths` (files or tests; default: every test file, the largest first)."""
    paths = paths or sorted((ROOT / "tests").glob("test_*.py"), key=lambda p: p.stat().st_size, reverse=True)

    def passes(path):
        command = [sys.executable, "-m", "pytest", "-q", str(path)]
        done = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        output = done.stdout.strip()
        name = Path(path).name
        log(f"FAIL {name}\n{output}" if done.returncode else f"PASS {name}: {output.splitlines()[-1]}")
        return done.returncode == 0

    start = time.monotonic()
    with ThreadPoolExecutor(parallel.jobs()) as pool:
        passed = list(pool.map(passes, paths))
    log(f"{sum(passed)} of {len(passed)} passed in {time.monotonic() - start:.0f} s")
    if not all(passed):
        raise SystemExit(1)
