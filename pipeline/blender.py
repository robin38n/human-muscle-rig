import os
import sys
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path

from . import parallel
from .paths import CACHE

THREADS = 2
ON_CARD = 3


def card():
    if os.environ.get("PIPELINE_GPU") == "0":
        return None
    if sys.platform == "win32":
        driver = Path(os.environ.get("SystemRoot", "C:/Windows"), "System32", "nvcuda.dll")
        return "OPTIX" if driver.exists() else None
    return "METAL" if sys.platform == "darwin" else None


def _on(threads):
    os.environ["PIPELINE_JOBS"] = str(threads)
    os.environ["CYCLES_CONCURRENT_STATES_FACTOR"] = "0.25"


def _draw(picture):
    from . import blender_ops

    layers, path, view = picture
    blender_ops.render(layers, path, *view)


@contextmanager
def drawing():
    jobs = parallel.jobs()
    if jobs == 1 and sys.platform != "win32":
        yield _draw
        return
    way = card()
    threads = jobs if way == "METAL" else min(THREADS, jobs)
    processes = min(jobs // threads, ON_CARD) if way == "OPTIX" else jobs // threads
    lock, holder = CACHE.resolve() / "card.lock", f"pid {os.getpid()}: drawing"
    turn = parallel.one_run_at_a_time(lock, holder) if way else nullcontext()
    with turn, parallel.Pool(_on, (threads,), max_workers=processes) as pool:
        yield partial(pool.call, _draw)


def _play(asked):
    from . import blender_ops

    return blender_ops.played(*asked)


def played(path, fps, samples):
    with parallel.Pool(max_workers=1) as pool:
        return pool.call(_play, (path, fps, samples))
