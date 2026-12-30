import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg

from . import native


def _in_c():
    whole, real, reals = native.WHOLE, native.REAL, native.REALS
    shorts = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    product = native.compiled("conjugate", "product", whole, shorts, shorts, shorts, reals, reals, reals)
    stepped = native.compiled("conjugate", "stepped", whole, real, *[reals] * 6)
    turned = native.compiled("conjugate", "turned", whole, real, reals, reals)
    return product and (product, stepped, turned)


def _runs(matrix):
    n, count = len(matrix.indptr) - 1, np.diff(matrix.indptr)
    row, off, value = np.repeat(np.arange(n), count), np.zeros((n, count.max()), np.int32), np.zeros((n, count.max()))
    at = row, np.arange(len(row)) - matrix.indptr[row]
    off[at], value[at] = matrix.indices - row, matrix.data
    same = (count[1:] == count[:-1]) & (off[1:] == off[:-1]).all(axis=1) & (value[1:] == value[:-1]).all(axis=1)
    begin = np.flatnonzero(np.r_[True, ~same])
    end = np.append(begin[1:], n)
    order = np.lexsort((count[begin], end - begin == 1))
    begin, end = begin[order], end[order]
    held = np.arange(off.shape[1]) < count[begin, None]
    rows, first = np.stack([begin, end], axis=1), np.r_[0, np.cumsum(count[begin])]
    return len(begin), rows.astype(np.int32), first.astype(np.int32), off[begin][held], value[begin][held]


class System:
    def __init__(self, matrix, scale):
        self.matrix, self.scale = matrix, scale
        self.runs = _runs(matrix) if _in_c() else None

    def solve(self, b, x0=None, *, rtol, maxiter):
        if self.runs is None:
            return cg(self.matrix, b, x0, rtol=rtol, maxiter=maxiter, M=sparse.diags(self.scale))
        product, stepped, turned = _in_c()
        n, b = len(b), np.ascontiguousarray(b, np.float64)
        x, pushed = np.zeros(n) if x0 is None else np.array(x0, np.float64), np.empty(n)
        left, enough = b.copy(), rtol * np.sqrt(b.dot(b))
        if x.any():
            product(*self.runs, x, pushed)
            left -= pushed
        scaled = self.scale * left
        way, before = scaled.copy(), None
        for _ in range(maxiter if enough else 0):
            if np.sqrt(left.dot(left)) < enough:
                return x, 0
            now = left.dot(scaled)
            if before is not None:
                turned(n, now / before, scaled, way)
            product(*self.runs, way, pushed)
            stepped(n, now / way.dot(pushed), way, pushed, self.scale, x, left, scaled)
            before = now
        return (x, maxiter) if enough else (b, 0)
