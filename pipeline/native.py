"""What the checks work out in C (ADR 4.5): the rays of `rays.looks`. rays.c does for one face after the other what
NumPy does step by step for all of them, in a quarter of the time. The rays come out as they do there, one by one and
in the same order (tests/test_native.py).

The machine's C compiler makes each file once and leaves it in .cache/. Without one, everything runs in NumPy.
"""

import ctypes
import hashlib
import os
import platform
import subprocess
import threading
from pathlib import Path

import numpy as np

from . import trace
from .paths import CACHE

# a product and a sum are rounded each by itself, as in NumPy
COMPILE = ("cc", "-O3", "-ffp-contract=off", "-fPIC", "-shared")
WHOLE, REAL = ctypes.c_int64, ctypes.c_double
WHOLES, REALS = (np.ctypeslib.ndpointer(kind, flags="C_CONTIGUOUS") for kind in (np.int64, np.float64))
NONE = np.iinfo(np.int64).max  # on a line that meets no face


@trace.once
def compiled(name, function, *takes):
    """`function` of <name>.c, which takes these types, or None where nothing compiles it. Who calls it is recorded as
    reading that file."""
    source = Path(__file__).with_name(f"{name}.c")
    made_from = hashlib.sha256(source.read_bytes() + repr((COMPILE, platform.platform())).encode()).hexdigest()
    made = CACHE / f"{name}-{made_from[:16]}.so"
    try:
        if not made.exists():
            tmp = made.with_name(f".tmp.{os.getpid()}.{threading.get_ident()}.{made.name}")
            made.parent.mkdir(exist_ok=True)
            subprocess.run([*COMPILE, "-o", tmp, source, "-lm"], check=True, capture_output=True)
            os.replace(tmp, made)
        found = getattr(ctypes.CDLL(str(made)), function)
    except (OSError, subprocess.CalledProcessError):
        return None
    found.argtypes, found.restype = takes, None
    return found


def cast():
    """What casts the rays of one direction and of the opposite one, or None."""
    axes, met = [REALS] * 3, [WHOLES] * 2
    return compiled("rays", "cast", *axes, WHOLES, WHOLE, WHOLE, WHOLE, WHOLE, ctypes.c_int, *met)


def looks(V, F, directions, step):
    """`rays.looks`, compiled where there is a compiler."""
    from . import rays  # here, not above: a model that something of this file helps to make would hold rays.py too

    if cast() is None or not len(F):
        return rays.looks(V, F, directions, step)
    return _looks(np.ascontiguousarray(np.asarray(V, float).T), np.ascontiguousarray(F, np.int64), directions, step)


def _looks(axes, F, directions, step):
    from . import rays

    bits, kept = int(len(F) - 1).bit_length(), {}
    for d in (tuple(np.asarray(d, float).tolist()) for d in directions):
        if (opposite := tuple(-x for x in d)) in kept:
            keys = kept.pop(opposite)
        else:
            u, w, z = rays.across(d, step) @ axes
            i, j = int(np.floor(u.min())), int(np.floor(w.min()))
            tall, wide = int(np.ceil(u.max())) - i + 1, int(np.ceil(w.max())) - j + 1
            keys, kept[d] = np.full((2, tall * wide), NONE)
            cast()(u, w, z, F, len(F), i, j, wide, bits, keys, kept[d])
        keys = keys[keys != NONE]
        yield keys & ((1 << bits) - 1), (keys >> bits) & 1 == 1
