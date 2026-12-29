"""Blender in processes of its own, for the reference renders and the import check.

OpenUSD brings other versions of the libraries that Blender is made of. On Windows a process that has loaded one of the
two cannot load the other, whichever comes first. So nothing here imports OpenUSD, nor a module that does, and Blender
only where a process has begun: it loads this module and what Blender needs, and no more.
"""

import os
import sys
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path

from . import parallel
from .paths import CACHE

THREADS = 2  # of a picture on the processor: Blender takes over a gigabyte for each, however many cores draw it
ON_CARD = 3  # processes at most that share an NVIDIA card: each takes a gigabyte of the memory that it has for itself


def card():
    """What Cycles calls the way to the graphics card that draws here: a Mac's, or an NVIDIA card on Windows. None where
    the processor draws, as with `PIPELINE_GPU=0`."""
    if os.environ.get("PIPELINE_GPU") == "0":
        return None
    if sys.platform == "win32":
        driver = Path(os.environ.get("SystemRoot", "C:/Windows"), "System32", "nvcuda.dll")  # which Cycles loads
        return "OPTIX" if driver.exists() else None
    return "METAL" if sys.platform == "darwin" else None


def _on(threads):
    """In each process of `drawing` first: how many cores Blender takes there."""
    os.environ["PIPELINE_JOBS"] = str(threads)
    os.environ["CYCLES_CONCURRENT_STATES_FACTOR"] = "0.25"  # of the 4 million paths kept on the card: 1 GB less


def _draw(picture):
    """A picture (its layers, its path, its view), as Blender draws it."""
    from . import blender_ops  # loaded only when something is drawn

    layers, path, view = picture
    blender_ops.render(layers, path, *view)


@contextmanager
def drawing():
    """What draws the pictures that the threads of `parallel.tmap` ask for: Blender in processes of its own, which start
    with the first picture and keep it loaded, on THREADS cores each, or in one where a Mac's graphics card draws. With
    one job it is this process, where Blender stays loaded from one call to the next, but not on Windows (see above).
    One command at a time draws on the card, as `space` takes no turn in the run lock and may run beside another."""
    jobs = parallel.jobs()
    if jobs == 1 and sys.platform != "win32":
        yield _draw
        return
    way = card()
    threads = jobs if way == "METAL" else min(THREADS, jobs)  # there a process holds 2.5 GB of the memory of all
    processes = min(jobs // threads, ON_CARD) if way == "OPTIX" else jobs // threads
    lock, holder = CACHE.resolve() / "card.lock", f"pid {os.getpid()}: drawing"
    turn = parallel.one_run_at_a_time(lock, holder) if way else nullcontext()
    with turn, parallel.Pool(_on, (threads,), max_workers=processes) as pool:
        yield partial(pool.call, _draw)


def _play(asked):
    from . import blender_ops

    return blender_ops.played(*asked)


def played(path, fps, samples):
    """`blender_ops.played` in a process of its own."""
    with parallel.Pool(max_workers=1) as pool:
        return pool.call(_play, (path, fps, samples))
