import json
from itertools import accumulate
from operator import mul

import numpy as np

from . import native

HOLE = "\0"
WIDEST_NUMBER = 27


def text(array, tight=False):
    kinds = {"f": (np.float64, "fractions"), "i": (np.int64, "integers"), "u": (np.int64, "integers")}
    kind, written = kinds[array.dtype.kind]
    values = np.ascontiguousarray(array, kind)
    out = np.empty(WIDEST_NUMBER * array.size + 4 * sum(accumulate(array.shape, mul, initial=1)), np.uint8)
    shape = np.array(array.shape, np.int64)
    end = native.compiled("written", written)(values, shape, tight, out)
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
