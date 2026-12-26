"""Threads and worker processes for the parts of the build that split into independent pieces.

Threads (`tmap`) share the arrays they work on, which suits what NumPy and SciPy do in long steps; in short ones they
hold each other up at Python's lock. Workers start fresh (spawn): forking a process that has loaded Blender or
Accelerate is unsafe on macOS. They run at lower priority and by default on half the cores, so the build can run beside
other work.
"""

import multiprocessing
import os
import pickle
import shutil
import sys
import tempfile
import threading
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import trace

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl


def jobs():
    """Number of worker processes: PIPELINE_JOBS, or half the cores."""
    return int(os.environ.get("PIPELINE_JOBS") or 0) or max(1, (os.cpu_count() or 2) // 2)


def _start(packed, recorded):
    if hasattr(os, "nice"):
        os.nice(10)
    os.environ["PIPELINE_JOBS"] = "1"  # the other cores are its siblings'
    if recorded:  # before the setup and the work are imported: what they run at import counts too
        trace.recording(callers=0).__enter__()
    setup, args = pickle.loads(packed)
    if setup is not None:
        setup(*args)


def _work(fn, item, recorded):
    return fn(item), trace.handed() if recorded else None


class Pool:
    """Reusable worker pool for callers that run several parallel phases with the same worker setup.

    Avoids spawning fresh processes and re-running expensive worker setup (such as loading models) between phases.
    With one job everything runs in this process. While the caller is recorded (`trace`), workers record what they
    run and read and hand it back on each item.
    """

    def __init__(self, setup=None, args=(), max_workers=None):
        self.setup, self.args = setup, args
        self.workers = jobs() if max_workers is None else min(jobs(), max_workers)
        self._pool, self._starting = None, threading.Lock()
        self._setup_local = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self._pool is not None:
            self._pool.__exit__(*exc)
            self._pool = None

    def _ensure_pool(self, workers, recorded):
        if self._pool is None:
            context = multiprocessing.get_context("spawn")
            started = (pickle.dumps((self.setup, self.args)), recorded)
            self._pool = ProcessPoolExecutor(workers, mp_context=context, initializer=_start, initargs=started)
            self._pool.__enter__()
        return self._pool

    def call(self, fn, item):
        """`fn(item)` in one of the workers, for a thread that waits for it beside others."""
        recordings = trace.open_here()
        with self._starting:
            pool = self._ensure_pool(self.workers, bool(recordings))
        value, used = pool.submit(_work, fn, item, bool(recordings)).result()
        for recording in recordings if used else ():
            recording.add(used)
        return value

    def imap(self, fn, items):
        items = list(items)
        if self.workers == 1 or len(items) < 2:
            if self.setup is not None and not self._setup_local:
                self.setup(*self.args)
                self._setup_local = True
            yield from map(fn, items)
            return
        recordings = trace.open_here()
        recorded = bool(recordings)
        pool = self._ensure_pool(self.workers, recorded)

        def result(future):
            value, used = future.result()
            for recording in recordings if used else ():
                recording.add(used)
            return value

        pending = deque()
        for item in items:
            pending.append(pool.submit(_work, fn, item, recorded))
            if len(pending) > 2 * self.workers:  # submit ahead only a little, so finished results do not pile up
                yield result(pending.popleft())
        while pending:
            yield result(pending.popleft())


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
    with Pool(setup, args, max_workers=len(items)) as pool:
        yield from pool.imap(fn, items)


_thread = threading.local()  # .busy: whether this thread is one of `threads`


def threads(count=None):
    """A pool of threads (`jobs` of them by default) that share a part of this thread's work, which is recorded as if
    this one did it (trace.heirs). In them `tmap` runs one after the other: the other cores are their siblings'."""
    count_as_this = trace.heirs()

    def begin():
        _thread.busy = True
        count_as_this()

    return ThreadPoolExecutor(count or jobs(), initializer=begin)


def cores():
    """How many threads a step of this thread's work may start: `jobs`, and in one of `threads` only itself."""
    return 1 if getattr(_thread, "busy", False) else jobs()


def tmap(fn, items, max_workers=None):
    """`fn(item)` in worker threads, in order: zero spawn/pickle overhead for NumPy/SciPy C loops and subprocesses."""
    items = list(items)
    workers = cores() if max_workers is None else min(cores(), max_workers)
    if workers <= 1 or len(items) < 2:
        return [fn(item) for item in items]
    with threads(min(workers, len(items))) as pool:
        return list(pool.map(fn, items))


# Numbers that a thread works out at once: a megabyte of double precision. They stay in its core's cache, and past that
# Windows fetches the memory of every array anew and clears it, which cost four times the work itself.
BLOCK = 125_000


def runs(count, length):
    """Slices of `length` that cut `count` items into runs, the last as long as is left: parts for `tmap`."""
    return [slice(k, min(k + length, count)) for k in range(0, count, length)]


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


def _try_lock(handle):
    """Acquire an exclusive non-blocking OS lock on `handle`, raising BlockingIOError if already held."""
    if sys.platform == "win32":
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise BlockingIOError from exc
    else:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _lock_blocking(handle):
    if sys.platform == "win32":
        import time

        while True:
            try:
                _try_lock(handle)
                return
            except BlockingIOError:
                time.sleep(0.1)
    else:
        fcntl.flock(handle, fcntl.LOCK_EX)


def _unlock(handle):
    if sys.platform == "win32":
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
    else:
        fcntl.flock(handle, fcntl.LOCK_UN)


@contextmanager
def one_run_at_a_time(path, holder):
    """Hold the lock file `path` while the block runs; a second run waits for it. The OS frees it on exit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as lock:
        try:
            _try_lock(lock)
        except BlockingIOError:
            lock.seek(0)
            info = ""
            if sys.platform != "win32":
                info = lock.read().strip()
            print(f"waiting for the pipeline run that holds {path} ({info or 'unknown'})", flush=True)
            _lock_blocking(lock)
        try:
            lock.seek(0)
            lock.truncate()
            lock.write(holder)
            lock.flush()
            yield
        finally:
            _unlock(lock)
