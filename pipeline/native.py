import ctypes
import hashlib
import math
import os
import platform
import re
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import rust, trace
from .paths import CACHE
from .rust import RUSTC  # noqa: F401

HERE = Path(__file__).parent
COMPILE = ("--edition=2024", "--crate-type=cdylib", "-Copt-level=3", "-Ccodegen-units=1", "-Cpanic=abort")
if platform.machine() in ("x86_64", "AMD64"):
    COMPILE += ("-Ctarget-cpu=x86-64-v3",)
KINDS = {
    "f64": np.float64, "f32": np.float32, "usize": np.int64, "i64": np.int64, "i32": np.int32,
    "u32": np.uint32, "u16": np.uint16, "u8": np.uint8, "bool": np.bool_, "AtomicBool": np.bool_,
}  # fmt: skip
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


def _sources(name, home):
    own = Path(home, f"{name}.rs")
    text = (own if own.exists() else HERE / own.name).read_text(encoding="utf-8")
    parts = (_sources(part, home) for part in re.findall(r"^mod (\w+);", text, re.M))
    return {own.name: text} | {file: found for part in parts for file, found in part.items()}


def _made(name, sources):
    made_from = hashlib.sha256(repr((sources, rust.version(), COMPILE, platform.platform())).encode()).hexdigest()
    made = CACHE / f"{name}-{made_from[:16]}.so"
    if not made.exists():
        made.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=made.parent) as folder:
            for file, text in sources.items():
                Path(folder, file).write_text(text, encoding="utf-8")
            fresh = Path(folder, made.name)
            subprocess.run([rust.RUSTC, *COMPILE, "-o", fresh, Path(folder, f"{name}.rs")], check=True)
            try:
                os.replace(fresh, made)
            except PermissionError:
                if not made.exists():
                    raise
    return made


@trace.once
def compiled(name, function=None, home=HERE):
    sources, function = _sources(name, home), function or name
    found = getattr(ctypes.CDLL(str(_made(name, sources))), function)
    exported = rf"C\" fn {function}(?:<'a>)?\((.*?)\)(?: -> (.*?))? {{\n"
    asked, given = re.search(exported, sources[f"{name}.rs"], re.S).groups()
    found.argtypes = [_taken(kind.strip()) for kind in re.findall(r": ([^,]+)", asked)]
    found.restype = given and _taken(given)
    return found


@trace.once
def _fields(name, kind, home):
    text = _sources(name, home)[f"{name}.rs"]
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
    from . import rays

    if compiled("rays", "cast") is None or not len(F):
        return rays.looks(V, F, directions, step)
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
    from scipy.spatial import cKDTree

    return cKDTree(points, leafsize=1).indices.astype(np.int64)


def nearest(points, order, asked, reach, turn=None, start=None):
    points, asked = (np.ascontiguousarray(a, np.float64) for a in (points, asked))
    if (search := compiled("nearest")) is None:
        return _nearest(points, asked, reach)
    if not np.isfinite(points).all():
        raise ValueError("points must be finite")
    found = np.full(len(asked), -1) if start is None else np.array(start, np.int64)
    search(points, order, asked, np.arange(len(asked)) if turn is None else turn, reach, found)
    return found


def _nearest(points, asked, reach):
    from scipy.spatial import cKDTree

    found = np.full(len(asked), -1)
    low, high = points.min(axis=0) - reach, points.max(axis=0) + reach
    close = np.flatnonzero(np.all((asked > low) & (asked < high), axis=1))
    tree = cKDTree(points, leafsize=32, balanced_tree=False, compact_nodes=False)
    distance, number = tree.query(asked[close], distance_upper_bound=reach)
    found[close] = np.where(np.isfinite(distance), number, -1)
    return found
