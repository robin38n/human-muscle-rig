"""Parallel pytest runner (`pipeline test`): the test files packed into as many worker processes as there are jobs,
on every platform."""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import parallel
from .paths import ROOT

TESTS_DIR = ROOT / "tests"


def _pack_shards(files, workers):
    """Longest-processing-time (file-size proxy) bin packing into at most `workers` shards."""
    n = max(1, min(workers, len(files)))
    ranked = sorted(files, key=lambda p: p.stat().st_size if p.exists() else 0, reverse=True)
    buckets = [(0, []) for _ in range(n)]
    for path in ranked:
        size = path.stat().st_size if path.exists() else 1
        idx = min(range(n), key=lambda i: buckets[i][0])
        buckets[idx] = (buckets[idx][0] + size, [*buckets[idx][1], path])
    return [shard for _, shard in buckets if shard]


def run(paths=(), jobs=None, log=print):
    """Run pytest on `paths` (default: every test file) in parallel worker processes."""
    files = [Path(p) for p in paths] or sorted(TESTS_DIR.glob("test_*.py"))

    workers = jobs if jobs is not None else min(parallel.jobs(), 6)
    # Only shard file-level paths; keep explicit nodeids (file.py::test_x) in one invocation
    file_only = all(p.is_file() and "::" not in str(p) for p in files)
    shards = _pack_shards(files, workers) if file_only and len(files) > 1 and workers > 1 else [files]

    start = time.monotonic()

    def _run_shard(shard):
        cmd = [sys.executable, "-m", "pytest", "-q", *(str(p) for p in shard)]
        env = {**os.environ, "PIPELINE_JOBS": "1"} if len(shards) > 1 else None
        return shard, subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)

    if len(shards) == 1:
        results = [_run_shard(shards[0])]
    else:
        log(f"running {len(files)} test files across {len(shards)} parallel pytest workers...")
        with ThreadPoolExecutor(max_workers=len(shards)) as pool:
            results = list(pool.map(_run_shard, shards))

    failed = 0
    for idx, (shard, proc) in enumerate(results, start=1):
        summary = (proc.stdout.strip().splitlines() or [""])[-1]
        if proc.returncode != 0:
            failed += 1
            log(f"FAIL worker {idx} ({len(shard)} files): {summary}")
            if proc.stdout:
                log(proc.stdout.rstrip())
            if proc.stderr:
                log(proc.stderr.rstrip())
        else:
            log(f"PASS worker {idx} ({len(shard)} files): {summary}")
    log(f"tests done in {time.monotonic() - start:.1f}s")
    if failed:
        raise SystemExit(1)
    return 0
