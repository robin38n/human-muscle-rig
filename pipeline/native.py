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

COMPILERS = ("cc", "gcc", "clang")
COMPILE = ("-O3", "-ffp-contract=off", "-fPIC", "-shared")
_THREADS = (("-static", "-Wa,-muse-unaligned-vector-move"), ("-lpthread",)) if os.name == "nt" else (("-pthread",), ())
MORE = {"tissue/kernels": [((*own, "-fno-math-errno", *_THREADS[0]), _THREADS[1]) for own in (("-march=native",), ())]}
WHOLE, REAL = ctypes.c_int64, ctypes.c_double
WHOLES, REALS = (np.ctypeslib.ndpointer(kind, flags="C_CONTIGUOUS") for kind in (np.int64, np.float64))
NONE = np.iinfo(np.int64).max


class Handed(ctypes.Structure):
    _fields_ = [("at", ctypes.c_void_p), ("many", ctypes.c_int64)]


def handed(array, row=()):
    fits = array.shape[array.ndim - len(row) :] == row
    if not (fits and array.flags.c_contiguous and array.flags.aligned):
        raise TypeError(f"{array.dtype} {array.shape} is not made of rows {row} in one piece")
    return Handed(array.ctypes.data, array.size // math.prod(row))


def _array(kind, row):
    def from_param(array):
        if array.dtype != kind:
            raise TypeError(f"{array.dtype} is not {np.dtype(kind)}")
        return handed(array, row)

    return SimpleNamespace(from_param=from_param)


def _row(kind):
    def from_param(numbers):
        if len(numbers) != kind._length_:
            raise TypeError(f"{len(numbers)} numbers are not {kind._length_}")
        return kind(*numbers)

    return SimpleNamespace(from_param=from_param)


def _rows(rust):
    if array := re.fullmatch(r"(?:Given|Filled|Shared)<(?:'a, )?\[*(\w+)([^>]*)>", rust):
        return KINDS[array[1]], tuple(map(int, re.findall(r"\d+", array[2])))[::-1]


def _numbers(rust):
    if row := re.fullmatch(r"&?\[(\w+); (\d+)\]", rust):
        return np.ctypeslib.as_ctypes_type(KINDS[row[1]]) * int(row[2])
    return np.ctypeslib.as_ctypes_type(KINDS[rust]) if rust in KINDS else ctypes.c_void_p


def _taken(rust):
    if rows := _rows(rust):
        return _array(*rows)
    return _row(_numbers(rust)) if rust.startswith("&[") else _numbers(rust)


def sources(name, home=HERE):
    own = Path(home, f"{name}.rs")
    text = (own if own.exists() else HERE / own.name).read_text(encoding="utf-8")
    parts = (sources(part, home) for part in re.findall(r"^mod (\w+);", text, re.M))
    return {own.name: text} | {file: found for part in parts for file, found in part.items()}


def made(name, home=HERE):
    files = sources(name, home)
    made_from = hashlib.sha256(repr((files, rust.version(), COMPILE, platform.platform())).encode()).hexdigest()
    library = CACHE / f"{name}-{made_from[:16]}.so"
    if not library.exists():
        library.parent.mkdir(exist_ok=True)
        own = tempfile.TemporaryDirectory(dir=library.parent)
        with parallel.alone(library.with_name(f"{name}.lock")), own as folder:
            if not library.exists():
                for file, text in files.items():
                    Path(folder, file).write_text(text, encoding="utf-8")
                fresh = Path(folder, library.name)
                subprocess.run([rust.RUSTC, *COMPILE, "-o", fresh, Path(folder, f"{name}.rs")], check=True)
                os.replace(fresh, library)
    return library


@trace.once
def compiled(name, function, *takes):
    source = Path(__file__).parent / f"{name}.c"
    compiler = next(filter(None, map(shutil.which, COMPILERS)), None)
    if compiler is None:
        return None
    ways = MORE.get(name, [((), ())])
    command = (Path(compiler).stem, *COMPILE)
    if name in MORE:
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
            except OSError:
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
