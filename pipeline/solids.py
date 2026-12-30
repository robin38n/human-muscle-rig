import numpy as np

from . import parallel, voxel
from .lattice import H
from .tree import Surface

FINE = H / 2


def lattice(lo, hi):
    return voxel.Grid.around(lo, hi, FINE, pad=6)


def in_slabs(work, *fields):
    fields = np.broadcast_arrays(*fields)
    parts = parallel.runs(len(fields[0]), max(parallel.BLOCK // max(fields[0][0].size, 1), 1))
    first = work(*(field[parts[0]] for field in fields))
    out = np.empty(fields[0].shape, first.dtype)
    out[parts[0]] = first

    def rest(part):
        out[part] = work(*(field[part] for field in fields))

    parallel.tmap(rest, parts[1:])
    return out


def joined(a, b, k):

    def union(a, b):
        t = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
        return b * (1 - t) + a * t - k * t * (1 - t)

    return in_slabs(union, a, b)


def without(a, b, k):
    return -joined(-a, b, k)


def coords(grid):
    return [grid.centers(a).reshape([-1 if b == a else 1 for b in range(3)]).astype(np.float32) for a in range(3)]


def distance(mesh, grid, inside):
    field = voxel.sdf(inside, grid.h, smooth=0)
    near = np.argwhere(np.abs(field) < 1.6 * grid.h)
    _, _, off, height = Surface(*mesh).nearest(grid.world(near))
    known = off < 2.5 * grid.h
    field[tuple(near[known].T)] = np.where(height > 0, off, -off)[known]
    return field
