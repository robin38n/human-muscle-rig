"""`pipeline test`: pytest on every test file, each in a process of its own, as many at a time as `_at_once` says."""

import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import parallel, timing
from .paths import BUILD, ROOT

TIMES = BUILD / "timing" / "test.json"


def _every():
    """Every test file, the one that took longest the last time first, so that none is left to run alone at the end;
    before all of them those not timed yet, the largest first."""
    try:
        took = {row["step"]: row["wall"] for row in json.loads(TIMES.read_text())["steps"]}
    except (OSError, ValueError):
        took = {}
    files = (ROOT / "tests").glob("test_*.py")
    return sorted(files, key=lambda p: (took.get(p.name, math.inf), p.stat().st_size), reverse=True)


def _at_once():
    """How many files run at a time: PIPELINE_JOBS, or three quarters of the cores."""
    return parallel.jobs() if os.environ.get("PIPELINE_JOBS") else max(1, (os.cpu_count() or 2) * 3 // 4)


def run(paths=(), log=print):
    """Run pytest on each of `paths` (files or tests; default: every test file)."""
    every = not paths
    paths = paths or _every()

    def passes(path):
        command, name = [sys.executable, "-m", "pytest", "-q", str(path)], Path(path).name
        with timing.step(name):
            done = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        output = done.stdout.strip()
        log(f"FAIL {name}\n{output}" if done.returncode else f"PASS {name}: {output.splitlines()[-1]}")
        return done.returncode == 0

    start = time.monotonic()
    with ThreadPoolExecutor(_at_once()) as pool:
        passed = list(pool.map(passes, paths))
    log(f"{sum(passed)} of {len(passed)} passed in {time.monotonic() - start:.0f} s")
    if every:
        timing.write(TIMES)
    if not all(passed):
        raise SystemExit(1)
