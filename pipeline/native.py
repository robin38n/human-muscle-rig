"""What takes the checks longest, in C (ADR 4.5): the rays of `rays.looks` (rays.c), the looks at a muscle that meet
what it lies on before it (through.c) and how a posed face compares with itself at rest (folded.c), in a quarter to half
of the time that NumPy takes for them step by step; the points nearest to others (nearest.c) and a surface in several
frames (posed.c), in a fifth and a third of SciPy's. The results are the same, one by one and in the same order
(tests/test_native.py).

The machine's C compiler makes each file once and leaves it in .cache/. Without one, everything runs in NumPy and SciPy.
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


def through():
    """What counts the looks at a muscle that meet what it lies on before it (checks/body._come_through), or None."""
    return compiled(
        "through", "through", WHOLE, REALS, WHOLE, WHOLES, WHOLE, REALS, WHOLE, WHOLES, WHOLE, REAL, WHOLES, WHOLES
    )


def posed():
    """What poses the points of a surface in several frames at once (pose.Skinned.each), or None."""
    small = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    return compiled("posed", "posed", WHOLE, WHOLE, small, small, REALS, REALS, REALS)


def folded():
    """What compares the faces of a posed figure with those at rest (checks/body.Faces.judged), or None."""
    columns, flags = np.ctypeslib.ndpointer(np.int64, flags="F_CONTIGUOUS"), np.ctypeslib.ndpointer(bool)
    at_rest = REALS, REALS, flags, WHOLES, WHOLES
    return compiled(
        "folded",
        "folded",
        REALS,
        columns,
        WHOLE,
        *at_rest,
        REALS,
        REAL,
        REAL,
        WHOLES,
        WHOLE,
        flags,
        flags,
        REALS,
        REALS,
    )


def search():
    """What finds the points nearest to others, or None."""
    return compiled("nearest", "nearest", REALS, WHOLES, WHOLE, REALS, WHOLES, WHOLE, REAL, WHOLES)


def beside(points):
    """The points' numbers in an order that puts neighbours beside each other, for `nearest`."""
    from scipy.spatial import cKDTree

    return cKDTree(points, leafsize=1).indices.astype(np.int64)


def nearest(points, order, asked, reach, turn=None, start=None):
    """For each place of `asked` the number of the one of `points` nearest to it, or -1 where none is closer than
    `reach`; of two at the same place either. `order`: `beside` of the points, in this pose or in another; `turn`: that
    of the places, where they do not lie beside each other as they are; `start`: for each place the number of a point
    that may lie near it, which spares most of the search."""
    points, asked = (np.ascontiguousarray(a, np.float64) for a in (points, asked))
    if search() is None:
        return _nearest(points, asked, reach)
    if not np.isfinite(points).all():
        raise ValueError("points must be finite")  # as SciPy says; compared in C they would only never be the nearest
    found = np.full(len(asked), -1) if start is None else np.array(start, np.int64)
    turn = np.arange(len(asked)) if turn is None else turn
    search()(points, order, len(points), asked, turn, len(asked), reach, found)
    return found


def _nearest(points, asked, reach):
    from scipy.spatial import cKDTree

    found = np.full(len(asked), -1)
    low, high = points.min(axis=0) - reach, points.max(axis=0) + reach
    close = np.flatnonzero(np.all((asked > low) & (asked < high), axis=1))
    # a tree split in the middle of its boxes: built and asked sooner than a balanced one
    tree = cKDTree(points, leafsize=32, balanced_tree=False, compact_nodes=False)
    distance, number = tree.query(asked[close], distance_upper_bound=reach)
    found[close] = np.where(np.isfinite(distance), number, -1)
    return found
