"""The rays of `rays.looks` in C, for the checks (ADR 4.5): rays.c does for one face after the other what NumPy does
step by step for all of them, in a quarter of the time. The rays come out as they do there, one by one and in the same
order (tests/test_native.py).

The machine's C compiler makes the library once and leaves it in .cache/. Without one, everything runs in NumPy.
"""

import ctypes
import hashlib
import os
import platform
import subprocess
import threading
from pathlib import Path

import numpy as np

from . import rays, trace
from .paths import CACHE

SOURCE = Path(__file__).with_name("rays.c")
# a product and a sum are rounded each by itself, as in NumPy
COMPILE = ("cc", "-O3", "-ffp-contract=off", "-fPIC", "-shared")
NONE = np.iinfo(np.int64).max  # on a line that meets no face


@trace.once
def library():
    """The compiled rays.c, or None where nothing compiles it. Whoever casts is recorded as reading that file."""
    made_from = hashlib.sha256(SOURCE.read_bytes() + repr((COMPILE, platform.platform())).encode()).hexdigest()
    made = CACHE / f"rays-{made_from[:16]}.so"
    try:
        if not made.exists():
            tmp = made.with_name(f".tmp.{os.getpid()}.{threading.get_ident()}.{made.name}")
            made.parent.mkdir(exist_ok=True)
            subprocess.run([*COMPILE, "-o", tmp, SOURCE, "-lm"], check=True, capture_output=True)
            os.replace(tmp, made)
        found = ctypes.CDLL(str(made))
    except (OSError, subprocess.CalledProcessError):
        return None
    array, whole = np.ctypeslib.ndpointer, ctypes.c_int64
    points, numbers = array(np.float64, flags="C_CONTIGUOUS"), array(np.int64, flags="C_CONTIGUOUS")
    found.cast.argtypes = [*3 * [points], numbers, *4 * [whole], ctypes.c_int, numbers, numbers]
    found.cast.restype = None
    return found


def looks(V, F, directions, step):
    """`rays.looks`, compiled where there is a compiler."""
    if library() is None or not len(F):
        return rays.looks(V, F, directions, step)
    return _looks(np.ascontiguousarray(np.asarray(V, float).T), np.ascontiguousarray(F, np.int64), directions, step)


def _looks(axes, F, directions, step):
    bits, kept = int(len(F) - 1).bit_length(), {}
    for d in (tuple(np.asarray(d, float).tolist()) for d in directions):
        if (opposite := tuple(-x for x in d)) in kept:
            keys = kept.pop(opposite)
        else:
            u, w, z = rays.across(d, step) @ axes
            i, j = int(np.floor(u.min())), int(np.floor(w.min()))
            tall, wide = int(np.ceil(u.max())) - i + 1, int(np.ceil(w.max())) - j + 1
            keys, kept[d] = np.full((2, tall * wide), NONE)
            library().cast(u, w, z, F, len(F), i, j, wide, bits, keys, kept[d])
        keys = keys[keys != NONE]
        yield keys & ((1 << bits) - 1), (keys >> bits) & 1 == 1
