"""Worker processes for the parts of the build that split into independent pieces.

Workers start fresh (spawn): forking a process that has loaded Blender or Accelerate is unsafe on macOS.
They run at lower priority and by default on half the cores, so the build can run beside other work.
"""

import fcntl
import multiprocessing
import os
import pickle
import shutil
import tempfile
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import trace


def jobs():
    """Number of worker processes: PIPELINE_JOBS, or half the cores."""
    return int(os.environ.get("PIPELINE_JOBS") or 0) or max(1, (os.cpu_count() or 2) // 2)


def _start(packed, recorded):
    os.nice(10)
    if recorded:  # before the setup and the work are imported: what they run at import counts too
        trace.recording(callers=0).__enter__()
    setup, args = pickle.loads(packed)
    if setup is not None:
        setup(*args)


def _work(fn, item, recorded):
    return fn(item), trace.handed() if recorded else None


def imap(fn, items, setup=None, args=()):
    """`fn(item)` for every item in worker processes, yielding the results in order as they arrive.

    `setup(*args)` runs once in every worker first. With one job everything runs in this process. While the caller
    is being recorded (trace), the workers record what they run and read, and it is added to the caller's.
    """
    items = list(items)
    if jobs() == 1 or len(items) < 2:
        if setup is not None:
            setup(*args)
        yield from map(fn, items)
        return
    workers = min(jobs(), len(items))
    context = multiprocessing.get_context("spawn")
    recordings = trace.open_here()
    started = (pickle.dumps((setup, args)), bool(recordings))

    def result(future):
        value, used = future.result()
        for recording in recordings if used else ():
            recording.add(used)
        return value

    with ProcessPoolExecutor(workers, mp_context=context, initializer=_start, initargs=started) as pool:
        pending = deque()
        for item in items:
            pending.append(pool.submit(_work, fn, item, bool(recordings)))
            if len(pending) > 2 * workers:  # submit ahead only a little, so finished results do not pile up
                yield result(pending.popleft())
        while pending:
            yield result(pending.popleft())


@contextmanager
def shared(**arrays):
    """Write large arrays once; workers map them read-only with `attach` instead of receiving copies."""
    folder = Path(tempfile.mkdtemp(prefix="pipeline-"))
    try:
        for name, array in arrays.items():
            np.save(folder / f"{name}.npy", array)
        yield str(folder)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def attach(folder):
    """The arrays written by `shared`, by name, mapped read-only."""
    return {path.stem: np.load(path, mmap_mode="r") for path in Path(folder).glob("*.npy")}


@contextmanager
def one_run_at_a_time(path, holder):
    """Hold the lock file `path` while the block runs; a second run waits for it. The OS frees it on exit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.seek(0)
            print(f"waiting for the pipeline run that holds {path} ({lock.read().strip() or 'unknown'})", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        lock.seek(0)
        lock.truncate()
        lock.write(holder)
        lock.flush()
        yield
