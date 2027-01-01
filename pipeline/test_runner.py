import importlib.util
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


def _solver():
    return set() if importlib.util.find_spec("warp") else set((ROOT / "tests").glob("test_tissue_*.py"))


def _every():
    try:
        took = {row["step"]: row["wall"] for row in json.loads(TIMES.read_text())["steps"]}
    except (OSError, ValueError):
        took = {}
    files = set((ROOT / "tests").glob("test_*.py")) - _solver()
    return sorted(files, key=lambda p: (took.get(p.name, math.inf), p.stat().st_size), reverse=True)


def _at_once():
    return parallel.jobs() if os.environ.get("PIPELINE_JOBS") else max(1, (os.cpu_count() or 2) * 3 // 4)


def run(paths=(), log=print):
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
        if left := len(_solver()):
            log(f"{left} files of the tissue solver left out, they need Warp: uv run --group tissue")
        timing.write(TIMES)
    if not all(passed):
        raise SystemExit(1)
