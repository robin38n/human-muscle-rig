import ctypes
import weakref

import numpy as np

from . import native, parallel

LANES = 4


class System:
    def __init__(self, matrix, wall):
        self.size = len(wall)
        self.held = native.compiled("conjugate", "matrix")(matrix.indptr, matrix.indices, matrix.data, wall)
        if self.held is None:
            raise ValueError("a row of the matrix has more entries than a cell of a lattice and its six sides")
        weakref.finalize(self, native.compiled("conjugate", "dismissed"), self.held)

    def solve(self, right, tasks, start=None, *, rtol, most=5000):
        right, tasks = np.ascontiguousarray(right, np.float64), np.array(tasks, np.int64).reshape(-1, 2)
        x = np.zeros((len(tasks), self.size)) if start is None else np.array(start.T, np.float64, order="C")
        steps, turn, solved = np.empty(len(tasks), np.int64), ctypes.c_int64(), native.compiled("conjugate", "solved")
        crew = min(parallel.cores(), -(-len(tasks) // LANES))

        def work(_):
            solved(self.held, right, tasks, rtol, most, ctypes.byref(turn), x, steps)

        parallel.tmap(work, range(crew))
        if (steps < 0).any():
            raise RuntimeError(f"no solution in {most} steps for {tasks[steps < 0].tolist()}")
        return x
