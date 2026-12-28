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

from . import cost, trace

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl


def jobs():
    return int(os.environ.get("PIPELINE_JOBS") or 0) or max(1, (os.cpu_count() or 2) // 2)


def _end_with_the_process_that_began_this():
    multiprocessing.parent_process().join()
    os._exit(1)


def _start(packed, recorded):
    threading.Thread(target=_end_with_the_process_that_began_this, daemon=True).start()
    if hasattr(os, "nice"):
        os.nice(10)
    os.environ["PIPELINE_JOBS"] = "1"
    if recorded:
        trace.recording(callers=0).__enter__()
    setup, args = pickle.loads(packed)
    if setup is not None:
        setup(*args)


def _work(fn, item, recorded):
    value = fn(item)
    return value, trace.handed() if recorded else None, cost.handed()


def _taken(future, recordings):
    value, used, spent = future.result()
    for recording in recordings if used else ():
        recording.add(used)
    cost.add(spent)
    return value


class Pool:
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

    def begin(self, fn, item):
        recordings = trace.open_here()
        with self._starting:
            pool = self._ensure_pool(self.workers, bool(recordings))
        begun = pool.submit(_work, fn, item, bool(recordings))
        return lambda: _taken(begun, recordings)

    def call(self, fn, item):
        return self.begin(fn, item)()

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
        pending = deque()
        for item in items:
            pending.append(pool.submit(_work, fn, item, recorded))
            if len(pending) > 2 * self.workers:
                yield _taken(pending.popleft(), recordings)
        while pending:
            yield _taken(pending.popleft(), recordings)


def imap(fn, items, setup=None, args=()):
    items = list(items)
    with Pool(setup, args, max_workers=len(items)) as pool:
        yield from pool.imap(fn, items)


_thread = threading.local()  # .busy: whether this thread is one of `threads`; .pool: those it keeps (`pooled`)


def threads(count=None):
    count_as_this = trace.heirs()

    def begin():
        _thread.busy = True
        count_as_this()

    return _Helpers(count or jobs(), initializer=begin)


def cores():
    return 1 if getattr(_thread, "busy", False) else jobs()


@contextmanager
def pooled():
    """While the block runs, every `tmap` of this thread takes the same threads: where thousands of short steps follow
    one another, starting new ones took a tenth of the time. All of it is recorded for the recordings open now."""
    if cores() == 1 or getattr(_thread, "pool", None):
        yield
        return
    with threads(cores()) as _thread.pool:
        try:
            yield
        finally:
            _thread.pool = None


def tmap(fn, items, max_workers=None):
    items = list(items)
    workers = cores() if max_workers is None else min(cores(), max_workers)
    if workers <= 1 or len(items) < 2:
        return [fn(item) for item in items]
    if max_workers is None and getattr(_thread, "pool", None):
        return list(_thread.pool.map(fn, items))
    with threads(min(workers, len(items))) as pool:
        return list(pool.map(fn, items))


BLOCK = 125_000


def runs(count, length):
    return [slice(k, min(k + length, count)) for k in range(0, count, length)]


@contextmanager
def shared(**arrays):
    folder = Path(tempfile.mkdtemp(prefix="pipeline-"))
    try:
        while arrays:
            name, array = arrays.popitem()
            np.save(folder / f"{name}.npy", array)
            del array
        yield str(folder)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def attach(folder):
    return {path.stem: np.load(path, mmap_mode="r") for path in Path(folder).glob("*.npy")}


def _try_lock(handle):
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
def alone(path):
    with open(path, "a+") as lock:
        _lock_blocking(lock)
        try:
            yield
        finally:
            _unlock(lock)


@contextmanager
def one_run_at_a_time(path, holder):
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
