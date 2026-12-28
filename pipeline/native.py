import ctypes
import hashlib
import math
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import parallel, rust, trace
from .paths import CACHE

# the first of these the machine has: MinGW on Windows brings gcc and no cc
COMPILERS = ("cc", "gcc", "clang")
# a product and a sum are rounded each by itself, as in NumPy
COMPILE = ("-O3", "-ffp-contract=off", "-fPIC", "-shared")
# What else a source is compiled with, before its name and after it, one way after the other until one compiles it: the
# kernels of the tissue run on threads of their own and may use all that this processor has. Windows gives a thread's
# stack no more than 16 bytes of alignment: there vectors are moved as if they had none, and its threads are linked in
_THREADS = (("-static", "-Wa,-muse-unaligned-vector-move"), ("-lpthread",)) if os.name == "nt" else (("-pthread",), ())
MORE = {"tissue/kernels": [((*own, "-fno-math-errno", *_THREADS[0]), _THREADS[1]) for own in (("-march=native",), ())]}
WHOLE, REAL = ctypes.c_int64, ctypes.c_double
WHOLES, REALS = (np.ctypeslib.ndpointer(kind, flags="C_CONTIGUOUS") for kind in (np.int64, np.float64))
NONE = np.iinfo(np.int64).max  # on a line that meets no face


@trace.once
def compiled(name, function, *takes):
    """`function` of <name>.c, which takes these types, or None where nothing compiles it. Who calls it is recorded as
    reading that file."""
    source = Path(__file__).parent / f"{name}.c"
    compiler = next(filter(None, map(shutil.which, COMPILERS)), None)
    if compiler is None:
        return None
    ways = MORE.get(name, [((), ())])
    command = (Path(compiler).stem, *COMPILE)
    if name in MORE:  # and for what processor
        command = (*command, ways, platform.processor())
    made_from = hashlib.sha256(source.read_bytes() + repr((command, platform.platform())).encode()).hexdigest()
    made = CACHE / f"{name.replace('/', '-')}-{made_from[:16]}.so"
    try:
        if not made.exists():
            tmp = made.with_name(f".tmp.{os.getpid()}.{threading.get_ident()}.{made.name}")
            made.parent.mkdir(exist_ok=True)
            for before, after in ways:
                command = [compiler, *COMPILE, *before, "-o", tmp, source, "-lm", *after]
                done = subprocess.run(command, capture_output=True)
                if not done.returncode:
                    break
            done.check_returncode()
            try:
                os.replace(tmp, made)
            except OSError:  # Windows, where another thread was first and has it loaded
                tmp.unlink(missing_ok=True)
                if not made.exists():
                    raise
        found = getattr(ctypes.CDLL(str(made)), function)
    except (OSError, subprocess.CalledProcessError):
        return None
    found.argtypes, found.restype = takes, None
    return found


@trace.once
def _fields(name, kind, home):
    text = sources(name, home)[f"{name}.rs"]
    fields = dict(re.findall(r"pub (\w+): (.+),", re.search(rf"pub struct {kind}<'a> {{\n(.*?)\n}}", text, re.S)[1]))
    laid = [(field, Handed if _rows(rust) else _numbers(rust)) for field, rust in fields.items()]
    return fields, type(kind, (ctypes.Structure,), {"_fields_": laid})


def struct(name, kind, home=HERE, **given):
    fields, made = _fields(name, kind, home)
    if given.keys() != fields.keys():
        raise TypeError(f"{kind} takes {', '.join(fields)}, not {', '.join(given)}")
    out = made()
    out.arrays = {}
    for field, written in fields.items():
        if rows := _rows(written):
            out.arrays[field] = np.ascontiguousarray(given[field], rows[0]).reshape(-1, *rows[1])
            setattr(out, field, handed(out.arrays[field], rows[1]))
        else:
            setattr(out, field, _numbers(written)(*np.ravel(given[field]).tolist()))
    out._as_parameter_ = ctypes.byref(out)
    return out


def looks(V, F, directions, step):
    if not len(F):
        return ((np.zeros(0, np.int64), np.zeros(0, bool)) for _ in directions)
    return _looks(np.ascontiguousarray(np.asarray(V, float).T), np.ascontiguousarray(F, np.int64), directions, step)


def _looks(axes, F, directions, step):
    from . import rays

    bits, kept = int(len(F) - 1).bit_length(), {}
    for d in (tuple(np.asarray(d, float).tolist()) for d in directions):
        if (opposite := tuple(-x for x in d)) in kept:
            keys = kept.pop(opposite)
        else:
            u, w, _ = across = rays.across(d, step) @ axes
            i, j = int(np.floor(u.min())), int(np.floor(w.min()))
            tall, wide = int(np.ceil(u.max())) - i + 1, int(np.ceil(w.max())) - j + 1
            keys, kept[d] = np.full((2, tall * wide), NONE)
            compiled("rays", "cast")(across, F, (i, j), wide, bits, keys, kept[d])
        keys = keys[keys != NONE]
        yield keys & ((1 << bits) - 1), (keys >> bits) & 1 == 1


def beside(points):
    from .tree import Tree

    return Tree(points).order()


def nearest(points, order, asked, reach, turn=None, start=None):
    points, asked = (np.ascontiguousarray(a, np.float64) for a in (points, asked))
    if not np.isfinite(points).all():
        raise ValueError("points must be finite")
    found = np.full(len(asked), -1) if start is None else np.array(start, np.int64)
    compiled("nearest")(points, order, asked, np.arange(len(asked)) if turn is None else turn, reach, found)
    return found
