"""Solids by their signed distance, on a lattice twice as fine as the body's: joined with rounded creases, cut, and
taken from closed meshes to a fraction of a voxel. For what the body's lattice of 1.25 mm is too coarse for (detail.py,
ear.py).
"""

import numpy as np

from . import meshops, parallel, voxel
from .lattice import H

FINE = H / 2


def lattice(lo, hi, midline=False):
    """The grid round a box in metres; with `midline` exactly up to x = 0."""
    g = voxel.Grid.around(lo, hi, FINE, pad=6)
    return voxel.Grid(g.lo, (-g.lo[0], *g.shape[1:]), FINE) if midline else g


def in_slabs(work, *fields):
    """`work(*fields)` of fields of one shape, voxel by voxel: in threads, over slabs that stay in a core's cache."""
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
    """The union of two solids given by their signed distances, the crease between them rounded over about k metres."""

    def union(a, b):
        t = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
        return b * (1 - t) + a * t - k * t * (1 - t)

    return in_slabs(union, a, b)


def without(a, b, k):
    """The first solid less the second, the edge rounded."""
    return -joined(-a, b, k)


def coords(grid):
    """The coordinates x, y and z of a grid's voxels, ready to be broadcast together."""
    return [grid.centers(a).reshape([-1 if b == a else 1 for b in range(3)]).astype(np.float32) for a in range(3)]


def cone(grid, start, end, r0, r1):
    """Signed distance to the spheres swept from `start` with radius r0 to `end` with radius r1."""
    x = coords(grid)
    d = np.subtract(end, start)
    t = sum((x[a] - start[a]) * d[a] for a in range(3)) / max(float(d @ d), 1e-12)
    t = np.clip(t, 0, 1)
    return np.sqrt(sum((x[a] - start[a] - t * d[a]) ** 2 for a in range(3))) - (r0 + (r1 - r0) * t)


def ellipsoid(grid, centre, radii, axes, affine=None):
    """About the signed distance to an ellipsoid with the unit vectors `axes` (rows), its place given on the source."""

    def off(*x):
        if affine is not None:
            x = affine(x)
        q = [sum(axes[k][a] * (x[a] - centre[a]) for a in range(3)) for k in range(3)]
        near = np.sqrt(sum((q[k] / radii[k]) ** 2 for k in range(3)))
        slope = np.sqrt(sum((q[k] / radii[k] ** 2) ** 2 for k in range(3)))
        return near * (near - 1) / np.maximum(slope, 1e-9)

    return in_slabs(off, *coords(grid))


def distance(mesh, grid, inside, band=1.6, reach=np.inf):
    """Signed distance to a closed mesh: exact near it, from the lattice's voxels `inside` it further off, outside up to
    `reach` voxels (voxel.sdf). The side a point lies on is read off the nearest triangle, so of a thin wall only the
    outer face counts."""
    field = voxel.sdf(inside, grid.h, smooth=0, reach=reach)
    find = meshops.triangle_tree(*mesh).find_nearest
    near = np.argwhere(np.abs(field) < band * grid.h)
    value = np.empty(len(near))
    for i, p in enumerate(grid.world(near)):
        q, n, _, d = find(p)
        outside = (p[0] - q[0]) * n[0] + (p[1] - q[1]) * n[1] + (p[2] - q[2]) * n[2] > 0
        value[i] = d if outside else -d
    known = np.abs(value) < 2.5 * grid.h
    field[tuple(near[known].T)] = value[known]
    return field
