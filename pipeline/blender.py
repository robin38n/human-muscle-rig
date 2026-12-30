import os
import sys
import threading
from contextlib import ExitStack, contextmanager
from functools import cache
from pathlib import Path

from . import parallel, trace
from .paths import CACHE

THREADS = 2
ON_CARD = {"METAL": 2, "OPTIX": 3}
_begun = []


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


def _ready(_):
    from . import blender_ops

    blender_ops.ready()


def _here():
    return parallel.jobs() == 1 and sys.platform != "win32"


def begin():
    if not _here():
        jobs = parallel.jobs()
        threads = min(THREADS, jobs)
        pool = parallel.Pool(_on, (threads,), max_workers=min(jobs // threads, ON_CARD.get(card(), jobs)))
        _begun.append((pool, pool.begin(_ready, None)))


@contextmanager
def drawing():
    if _here():
        yield _draw
        return
    if not _begun:
        begin()
    lock, holder = CACHE.resolve() / "card.lock", f"pid {os.getpid()}: drawing"
    asking, (pool, ready) = threading.Lock(), _begun.pop()
    with pool, ExitStack() as held:

        @cache
        def take_the_card():
            ready()
            if card():
                held.enter_context(parallel.one_run_at_a_time(lock, holder))

        def draw(picture):
            with asking, trace.aside():
                take_the_card()
            return pool.call(_draw, picture)

        yield draw


def _play(asked):
    from . import blender_ops

    return blender_ops.played(*asked)


def played(path, fps, samples):
    with parallel.Pool(max_workers=1) as pool:
        return pool.call(_play, (path, fps, samples))
