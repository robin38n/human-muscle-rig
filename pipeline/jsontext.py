import hashlib
import json
from itertools import accumulate
from operator import mul

import numpy as np

from . import native

HOLE = "\0"
WIDEST_NUMBER = 27
WORTH_KEEPING = 10_000
_kept = {}


def text(array, tight=False):
    kinds = {"f": (np.float64, "fractions"), "i": (np.int64, "integers"), "u": (np.int64, "integers")}
    kind, written = kinds[array.dtype.kind]
    values = np.ascontiguousarray(array, kind)
    if array.size < WORTH_KEEPING:
        return _text(written, values, array.shape, tight)
    held = written, array.shape, tight, hashlib.sha256(values).digest()
    if held not in _kept:
        _kept[held] = _text(written, values, array.shape, tight)
    return _kept[held]


def _text(written, values, shape, tight):
    out = np.empty(WIDEST_NUMBER * values.size + 4 * sum(accumulate(shape, mul, initial=1)), np.uint8)
    end = native.compiled("written", written)(values, np.array(shape, np.int64), tight, out)
    return str(memoryview(out)[:end], "ascii")


def dumps(value, separators=None):
    arrays = []

    def hole(item):
        if not isinstance(item, np.ndarray):
            raise TypeError(f"{type(item).__name__} is not written as JSON")
        arrays.append(item)
        return HOLE

    around = json.dumps(value, default=hole, separators=separators).split(json.dumps(HOLE))
    if len(around) != len(arrays) + 1:
        raise ValueError("a string that marks the place of an array is among the values")
    tight = separators == (",", ":")
    return "".join([around[0], *(part for a, after in zip(arrays, around[1:]) for part in (text(a, tight), after))])
