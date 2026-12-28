"""`pipeline test`: pytest on every test file, each in a process of its own, as many at a time as `_at_once` says; on
another body than the male one only the tests that take that body's build. What pytest finds is left in build/tests/ for
`pipeline report`, in the folder of the body."""

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import parallel, timing
from .paths import BODIES, BODY, BUILD, CARRIED, ROOT

TIMES = BUILD / "timing" / "test.json"
FOUND = BUILD / "tests"
# the tests of a body carried from the male one: those named after it, and those of how it is carried
ITS_OWN = ("-k", f"{BODY} or test_shape or test_carry") if CARRIED else ()
NONE = 5  # what pytest ends with where it ran no test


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
    shutil.rmtree(FOUND, ignore_errors=True)
    env = os.environ | {"PIPELINE_BODY": BODIES[0]}  # a test names the body it takes

    def passes(path):
        name = Path(path).name
        found = FOUND / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', name)}.xml"
        command = [sys.executable, "-m", "pytest", "-q", *ITS_OWN, f"--junitxml={found}", str(path)]
        with timing.step(name):
            done = subprocess.run(
                command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
        output, passed = done.stdout.strip(), done.returncode == 0 or bool(ITS_OWN) and done.returncode == NONE
        log(f"PASS {name}: {output.splitlines()[-1]}" if passed else f"FAIL {name}\n{output}")
        return passed

    start = time.monotonic()
    with ThreadPoolExecutor(_at_once()) as pool:
        passed = list(pool.map(passes, paths))
    log(f"{sum(passed)} of {len(passed)} passed in {time.monotonic() - start:.0f} s")
    if every:
        timing.write(TIMES)
    if not all(passed):
        raise SystemExit(1)
