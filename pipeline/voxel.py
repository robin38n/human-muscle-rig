"""Voxel and signed-distance tools on one global lattice.

All grids share the lattice `index -> world = (index + 0.5) * h`, so sub-grids of different
structures line up and can be combined with plain array operations.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure

from . import meshops, parallel


@dataclass(frozen=True)
class Grid:
    """Axis-aligned block of the global lattice: `lo` is the index of its first voxel."""

    lo: tuple[int, int, int]
    shape: tuple[int, int, int]
    h: float

    @classmethod
    def around(cls, lo_world, hi_world, h, pad=4):
        lo = np.floor(np.asarray(lo_world) / h).astype(int) - pad
        hi = np.ceil(np.asarray(hi_world) / h).astype(int) + pad
        return cls(tuple(int(v) for v in lo), tuple(int(v) for v in hi - lo), h)

    @classmethod
    def union(cls, grids):
        lo = np.min([g.lo for g in grids], axis=0)
        hi = np.max([np.add(g.lo, g.shape) for g in grids], axis=0)
        return cls(tuple(int(v) for v in lo), tuple(int(v) for v in hi - lo), grids[0].h)

    @property
    def origin(self):
        """World position of the corner of voxel (0, 0, 0)."""
        return np.asarray(self.lo, dtype=np.float64) * self.h

    def centers(self, axis):
        return (self.lo[axis] + np.arange(self.shape[axis]) + 0.5) * self.h

    def world(self, index):
        return (np.asarray(index, dtype=np.float64) + np.asarray(self.lo) + 0.5) * self.h

    def index(self, world):
        """Continuous index coordinates of world points (voxel centres sit at integers)."""
        return np.asarray(world, dtype=np.float64) / self.h - np.asarray(self.lo) - 0.5

    def slices_in(self, outer):
        """Slices that place this grid inside `outer` (which must contain it)."""
        off = np.subtract(self.lo, outer.lo)
        return tuple(slice(int(o), int(o + n)) for o, n in zip(off, self.shape))


def paste(target, target_grid, block, block_grid, op=np.logical_or):
    """Combine `block` into `target` where the two grids overlap."""
    lo = np.maximum(target_grid.lo, block_grid.lo)
    hi = np.minimum(np.add(target_grid.lo, target_grid.shape), np.add(block_grid.lo, block_grid.shape))
    if np.any(hi <= lo):
        return
    ts = tuple(slice(int(a - o), int(b - o)) for a, b, o in zip(lo, hi, target_grid.lo))
    bs = tuple(slice(int(a - o), int(b - o)) for a, b, o in zip(lo, hi, block_grid.lo))
    target[ts] = op(target[ts], block[bs])


def crop(array, array_grid, grid, fill=False):
    """Read the part of `array` that lies in `grid` (padding with `fill` outside)."""
    out = np.full(grid.shape, fill, dtype=array.dtype)
    paste(out, grid, array, array_grid, op=lambda a, b: b)
    return out


def voxelize(V, F, grid, chunk=4_000_000):
    """Solid occupancy of a closed, outward-oriented mesh by winding number along z.

    Overlapping closed components count as their union. A tiny irrational offset keeps
    column centres off triangle edges.
    """
    P = grid.index(V)
    px, py, pz = P[:, 0] + 1.2345e-4, P[:, 1] + 2.3456e-4, P[:, 2]
    nx, ny, nz = grid.shape
    ax, ay, az = px[F], py[F], pz[F]
    x0 = np.clip(np.ceil(ax.min(1)), 0, nx).astype(np.int64)
    x1 = np.clip(np.floor(ax.max(1)), -1, nx - 1).astype(np.int64)
    y0 = np.clip(np.ceil(ay.min(1)), 0, ny).astype(np.int64)
    y1 = np.clip(np.floor(ay.max(1)), -1, ny - 1).astype(np.int64)
    wx, wy = np.maximum(x1 - x0 + 1, 0), np.maximum(y1 - y0 + 1, 0)
    count = wx * wy
    acc = np.zeros((nx, ny, nz + 1), dtype=np.int16)
    order = np.flatnonzero(count)
    start = 0
    while start < len(order):
        stop = start + max(1, np.searchsorted(np.cumsum(count[order[start:]]), chunk, side="right"))
        tris = order[start:stop]
        start = stop
        n = count[tris]
        tri = np.repeat(tris, n)
        local = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        ix = x0[tri] + local % wx[tri]
        iy = y0[tri] + local // wx[tri]
        xa, xb, xc = ax[tri, 0], ax[tri, 1], ax[tri, 2]
        ya, yb, yc = ay[tri, 0], ay[tri, 1], ay[tri, 2]
        area2 = (xb - xa) * (yc - ya) - (xc - xa) * (yb - ya)
        w0 = (xb - ix) * (yc - iy) - (xc - ix) * (yb - iy)
        w1 = (xc - ix) * (ya - iy) - (xa - ix) * (yc - iy)
        w2 = area2 - w0 - w1
        sign = np.sign(area2)
        hit = (area2 != 0) & (w0 * sign >= 0) & (w1 * sign >= 0) & (w2 * sign >= 0)
        tri, ix, iy, w0, w1, w2, area2, sign = (a[hit] for a in (tri, ix, iy, w0, w1, w2, area2, sign))
        depth = (w0 * az[tri, 0] + w1 * az[tri, 1] + w2 * az[tri, 2]) / area2
        k = np.clip(np.ceil(depth), 0, nz).astype(np.int64)
        # going up +z we enter the solid where the outward normal points down (area2 < 0)
        np.add.at(acc.reshape(-1), (ix * ny + iy) * (nz + 1) + k, (-sign).astype(np.int16))
    return np.cumsum(acc, axis=2, dtype=np.int16)[:, :, :nz] > 0


def surface(V, F, grid):
    """Voxels that the surface of a mesh passes through, from points sampled closer than a voxel apart."""
    P = grid.index(V)
    tri = P[F]
    longest = np.max(np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2), axis=1)
    out = np.zeros(grid.shape, bool)
    steps = np.maximum(np.ceil(longest / 0.6).astype(int), 1)

    def passed(task):
        w, some = task
        points = np.einsum("sc,tcd->tsd", w, tri[some]).reshape(-1, 3)
        index = np.round(points).astype(int)
        index = index[((index >= 0) & (index < grid.shape)).all(axis=1)]
        out[tuple(index.T)] = True

    tasks = []
    for k in np.unique(steps):
        a, b = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        keep = a + b <= k
        w = np.stack([a[keep], b[keep], k - a[keep] - b[keep]], axis=1) / k  # barycentric sample grid
        mine = np.flatnonzero(steps == k)
        tasks += [(w, mine[part]) for part in parallel.runs(len(mine), max(200_000 // len(w), 1))]
    parallel.tmap(passed, tasks)
    return out


def sdf(occ, h, smooth=0.8, reach=np.inf, depth=np.inf):
    """Signed distance (positive outside) from an occupancy grid, lightly smoothed. Voxels further than `reach` voxels
    outside or `depth` inside count as just beyond that."""
    d, inside = distance(occ, reach), distance(~occ, depth)
    for side, last in ((d, reach + 1), (inside, depth + 1)):  # over themselves: of a body each takes 1.5 GB
        np.minimum(side, last, out=side)
        side -= 0.5
    np.negative(inside, out=d, where=occ)
    del inside, side
    if smooth:
        d = smoothed(d, smooth)
    d *= h
    return d.astype(np.float32)


def felt(sigma):
    """Voxels off a solid from which on its distance (`sdf`) has no part in where the field smoothed by `sigma` comes
    to nothing: the filter reaches four sigma each way, and its surface keeps close to the solid's."""
    return 10 * sigma + 4


def mesh(field, grid, level=0.0):
    """Closed triangle mesh of the `level` surface of a signed-distance field."""
    if field.min() >= level or field.max() <= level:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    V, F, _, _ = measure.marching_cubes(field, level=level, gradient_direction="ascent")
    V = grid.world(V)
    F = F.astype(np.int64)
    if meshops.volume(V, F) < 0:
        F = F[:, [0, 2, 1]]
    return V, F


def ball(radius_vox):
    r = int(np.ceil(radius_vox))
    z, y, x = np.ogrid[-r : r + 1, -r : r + 1, -r : r + 1]
    return x * x + y * y + z * z <= radius_vox * radius_vox


def sample(field, grid, points, order=1, outside=0.0):
    """Interpolate a grid at world points."""
    idx = grid.index(points).T
    return ndimage.map_coordinates(field, idx, order=order, mode="constant", cval=outside)


# ------------------------------------------------------------------------------------------------- distances
#
# What scipy.ndimage gives, to the last bit, for lattices of up to a hundred million voxels: in threads, each over a
# plane that stays in its core's cache, and no further than asked for.


BLOCK = 1 << 18  # voxels whose distances are worked out at once: in arrays that are written over, few calls count more


def _nearer(line, best, reach):
    """`best` lowered to the least of what `line` holds k places further on along its first axis and k squared more."""
    n, room = len(line), np.empty_like(line)
    for k in range(1, int(min(n - 1, reach)) + 1):
        more = np.float32(k * k)
        if k % 8 == 0 and best.max() <= more:
            break
        for own, other in ((slice(0, n - k), slice(k, n)), (slice(k, n), slice(0, n - k))):
            np.minimum(best[own], np.add(line[other], more, out=room[: n - k]), out=best[own])


def _squares(solid, reach):
    """The square of the distance in voxels from every voxel to the nearest one of `solid`, a whole number: exact up
    to `reach` voxels, and beyond them more than `reach` squared.

    The square is a sum over the axes, so that they are taken one by one: along z by the nearest voxel before and
    after, then along x and along y by `_nearer`."""
    out = np.empty(solid.shape, np.float32)
    z, none = np.arange(solid.shape[2], dtype=np.float32), np.float32(np.inf)

    def across(part):
        own = solid[:, part]
        before = np.maximum.accumulate(np.where(own, z, -none), axis=2)
        after = np.minimum.accumulate(np.where(own, z, none)[:, :, ::-1], axis=2)[:, :, ::-1]
        line = np.minimum(z - before, after - z) ** 2
        best = line.copy()
        _nearer(line, best, reach)
        out[:, part] = best

    def up(part):
        line = np.ascontiguousarray(out[part].transpose(1, 0, 2))
        best = line.copy()
        _nearer(line, best, reach)
        out[part] = best.transpose(1, 0, 2)

    for work, own, other in ((across, 0, 1), (up, 1, 0)):
        parallel.tmap(work, _planes(solid.shape[other], solid.shape[own] * solid.shape[2]))
    return out


def _planes(count, size):
    """Runs of `count` planes of so many voxels, each run as many as a thread works out at once."""
    return parallel.runs(count, max(BLOCK // max(size, 1), 1))


def _each(fn, count):
    """`fn(k)` for every plane k of so many, in threads that take a run of them at a time."""

    def some(part):
        for k in range(part.start, part.stop):
            fn(k)

    parallel.tmap(some, parallel.runs(count, -(-count // (6 * parallel.jobs()))))


def distance(solid, reach=np.inf):
    """Distance in voxels from every voxel to the nearest one of `solid`, as ndimage.distance_transform_edt(~solid)
    gives it; past `reach` voxels only that it is more."""
    found = _squares(solid, reach)
    out = np.empty(found.shape)

    def root(part):
        np.sqrt(found[part], out=out[part], dtype=float)

    parallel.tmap(root, _planes(len(found), found[0].size))
    return out


def within(solid, radius, h):
    """The voxels at most `radius` metres from the nearest one of `solid`, on a lattice of `h` metres:
    ndimage.distance_transform_edt(~solid) * h <= radius."""
    most = int((radius / h) ** 2) + 2
    counts = np.sqrt(np.arange(most + 1, dtype=float)) * h <= radius
    most = np.flatnonzero(counts)[-1]  # the largest square that lies within, by the same rounding
    return _squares(solid, np.ceil(np.sqrt(most))) <= most


class Nearest:
    """The nearest voxel of a solid to single voxels of its lattice, as the indices of
    ndimage.distance_transform_edt(~solid) name it: of several as near the first by z, then by y, then by x."""

    def __init__(self, solid):
        self.solid = solid
        rim = np.argwhere(solid & grown(~solid))  # on which the nearest one lies
        self.rim = rim[np.lexsort(rim.T)]
        self.tree = cKDTree(self.rim)

    def __call__(self, index):
        """The nearest voxels (n, 3) to the voxels `index` (n, 3); one of the solid is its own."""
        out, many = np.array(index), 8
        todo = np.flatnonzero(~self.solid[tuple(out.T)])
        while len(todo):
            far, near = self.tree.query(index[todo], k=many, workers=parallel.cores() if len(todo) > 10_000 else 1)
            alike = far == far[:, :1]  # square roots of whole numbers
            out[todo] = self.rim[np.where(alike, near, len(self.rim)).min(axis=1)]
            todo, many = todo[alike[:, -1]], 4 * many  # there may be more of them
        return out


def grown(solid, steps=1):
    """A solid with the voxels next to it, so many times over: ndimage.binary_dilation."""
    for _ in range(steps):
        out = solid.copy()
        for axis in range(3):
            line, wider = np.moveaxis(solid, axis, 0), np.moveaxis(out, axis, 0)
            wider[1:] |= line[:-1]
            wider[:-1] |= line[1:]
        solid = out
    return solid


def opened(solid, ball):
    """What of a solid a ball (`ball`) that stays within it reaches: ndimage.binary_opening."""
    size = np.array(ball.shape) // 2
    steps = [tuple(at) for at in np.argwhere(ball) - size]

    def moved(source, start, met):
        out = start
        for step in steps:
            into = tuple(slice(max(s, 0), n + min(s, 0)) for s, n in zip(step, source.shape))
            of = tuple(slice(max(-s, 0), n + min(-s, 0)) for s, n in zip(step, source.shape))
            met(out[into], source[of], out=out[into])
        return out

    room = np.zeros(np.add(solid.shape, 2 * size), bool)  # beyond its lattice there is none of it
    room[tuple(slice(s, -s or None) for s in size)] = solid
    held = moved(room, room.copy(), np.logical_and)
    return moved(held, np.zeros_like(held), np.logical_or)[tuple(slice(s, -s or None) for s in size)]


def filled(solid, levels=True):
    """`solid` with its holes filled, what is cut off from the lattice's rim, as ndimage.binary_fill_holes finds them:
    those of every level (its second axis) by itself, or without `levels` those of the whole."""
    if not levels:
        free, count = ndimage.label(~solid)
        faces = [np.unique(np.moveaxis(free, axis, 0)[[0, -1]]) for axis in range(3)]
        open_ = np.zeros(count + 1, bool)
        open_[np.concatenate(faces)] = True
        open_[0] = False
        return ~open_[free]
    out = np.empty_like(solid)

    def level(y):
        free, _ = ndimage.label(~solid[:, y])
        rim = np.concatenate([free[0], free[-1], free[:, 0], free[:, -1]])
        open_ = np.zeros(free.max() + 1, bool)
        open_[rim] = True
        open_[0] = False
        out[:, y] = ~open_[free]

    _each(level, solid.shape[1])
    return out


def smoothed(field, sigma, mode="reflect"):
    """ndimage.gaussian_filter of a field, axis by axis in slabs."""
    out = np.empty_like(field)
    for axis in range(3):
        across = 1 if axis == 0 else 0
        slabs = parallel.runs(field.shape[across], -(-field.shape[across] // (4 * parallel.jobs())))

        def slab(part, axis=axis, across=across, source=field if axis == 0 else out):
            own = (part,) if across == 0 else (slice(None), part)
            ndimage.gaussian_filter1d(source[own], sigma, axis, output=out[own], mode=mode)

        parallel.tmap(slab, slabs)
    return out
