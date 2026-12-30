import weakref

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg

from . import native


class System:
    def __init__(self, matrix, scale):
        self.matrix, self.scale, self.held = matrix, scale, None
        if kept := native.compiled("conjugate", "matrix"):
            self.held = kept(matrix.indptr, matrix.indices, matrix.data)
            weakref.finalize(self, native.compiled("conjugate", "dismissed"), self.held)

    def __reduce__(self):
        return System, (self.matrix, self.scale)

    def solve(self, b, x0=None, *, rtol, maxiter):
        if self.held is None:
            return cg(self.matrix, b, x0, rtol=rtol, maxiter=maxiter, M=sparse.diags(self.scale))
        product, stepped, turned = (native.compiled("conjugate", name) for name in ("product", "stepped", "turned"))
        n, b = len(b), np.ascontiguousarray(b, np.float64)
        x, pushed = np.zeros(n) if x0 is None else np.array(x0, np.float64), np.empty(n)
        left, enough = b.copy(), rtol * np.sqrt(b.dot(b))
        if x.any():
            product(self.held, x, pushed)
            left -= pushed
        scaled = self.scale * left
        way, before = scaled.copy(), None
        for _ in range(maxiter if enough else 0):
            if np.sqrt(left.dot(left)) < enough:
                return x, 0
            now = left.dot(scaled)
            if before is not None:
                turned(now / before, scaled, way)
            product(self.held, way, pushed)
            stepped(now / way.dot(pushed), way, pushed, self.scale, x, left, scaled)
            before = now
        return (x, maxiter) if enough else (b, 0)
