import ctypes
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure

from . import meshops, native, parallel


@dataclass(frozen=True)
class Grid:
    lo: tuple[int, int, int]
    shape: tuple[int, int, int]
    h: float

    @classmethod
    def around(cls, lo_world, hi_world, h, pad=4):
        lo = np.floor(np.asarray(lo_world) / h).astype(int) - pad
        hi = np.ceil(np.asarray(hi_world) / h).astype(int) + pad
        return cls(tuple(int(v) for v in lo), tuple(int(v) for v in hi - lo), h)

    @property
    def origin(self):
        return np.asarray(self.lo, dtype=np.float64) * self.h

    def centers(self, axis):
        return (self.lo[axis] + np.arange(self.shape[axis]) + 0.5) * self.h

    def world(self, index):
        return (np.asarray(index, dtype=np.float64) + np.asarray(self.lo) + 0.5) * self.h

    def index(self, world):
        return np.asarray(world, dtype=np.float64) / self.h - np.asarray(self.lo) - 0.5

    def read(self, volume, points, outside=0):
        at = np.floor(np.asarray(points, dtype=np.float64) / self.h - np.asarray(self.lo)).astype(np.int64)
        held = ((at >= 0) & (at < volume.shape)).all(axis=1)
        out = np.full(len(at), outside, np.result_type(volume.dtype, np.min_scalar_type(outside)))
        out[held] = volume[tuple(at[held].T)]
        return out

    def slices_in(self, outer):
        off = np.subtract(self.lo, outer.lo)
        return tuple(slice(int(o), int(o + n)) for o, n in zip(off, self.shape))


def paste(target, target_grid, block, block_grid, op=np.logical_or):
    lo = np.maximum(target_grid.lo, block_grid.lo)
    hi = np.minimum(np.add(target_grid.lo, target_grid.shape), np.add(block_grid.lo, block_grid.shape))
    if np.any(hi <= lo):
        return
    ts = tuple(slice(int(a - o), int(b - o)) for a, b, o in zip(lo, hi, target_grid.lo))
    bs = tuple(slice(int(a - o), int(b - o)) for a, b, o in zip(lo, hi, block_grid.lo))
    target[ts] = op(target[ts], block[bs])


def crop(array, array_grid, grid):
    out = np.zeros(grid.shape, dtype=array.dtype)
    paste(out, grid, array, array_grid, op=lambda a, b: b)
    return out


OFF_EDGES = (1.2345e-4, 2.3456e-4)


def voxelize(V, F, grid, chunk=4_000_000):
    P = grid.index(V)
    px, py, pz = P[:, 0] + OFF_EDGES[0], P[:, 1] + OFF_EDGES[1], P[:, 2]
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
        np.add.at(acc.reshape(-1), (ix * ny + iy) * (nz + 1) + k, (-sign).astype(np.int16))
    return np.cumsum(acc, axis=2, dtype=np.int16)[:, :, :nz] > 0


def _in_c(name, *takes):
    return native.compiled("voxel", name, *takes)


SIDE = native.WHOLES
FLAGS, SINGLES = (np.ctypeslib.ndpointer(kind, flags="C_CONTIGUOUS") for kind in (bool, np.float32))
SMOOTHED = (
    *[ctypes.c_void_p, native.WHOLE, SIDE, native.WHOLE, native.WHOLE, SIDE, native.REALS, native.WHOLE],
    *[ctypes.c_void_p, native.WHOLE, native.WHOLE],
)
SPACING, FUSED = 0.6, 8


def surface(V, F, grid):
    P, out = grid.index(V), np.zeros(grid.shape, bool)
    kernel = _in_c("surface", native.REALS, SIDE, native.WHOLE, native.WHOLE, native.REAL, SIDE, FLAGS)

    def passed(part):
        if kernel:
            return kernel(P, faces, part.start, part.stop, SPACING, shape, out)
        index = np.round(meshops.surface_points(P, F[part], SPACING)[0]).astype(int)
        out[tuple(index[((index >= 0) & (index < grid.shape)).all(axis=1)].T)] = True

    faces, shape = np.ascontiguousarray(F, np.int64), np.array(grid.shape, np.int64)
    parallel.tmap(passed, parallel.runs(len(F), 10_000))
    return out


def sdf(occ, h, smooth=0.8, reach=np.inf, depth=np.inf):
    squares, free = _squares(occ, reach), ~occ
    squares += _squares(free, depth)
    d = _roots(squares)
    del squares
    for side, last in ((free, reach + 1), (occ, depth + 1)):
        if last < np.inf:
            np.minimum(d, last, out=d, where=side)
    d -= 0.5
    np.negative(d, out=d, where=occ)
    if smooth:
        d = smoothed(d, smooth)
    d *= h
    return d.astype(np.float32)


def felt(sigma):
    return 10 * sigma + 4


def mesh(field, grid, level=0.0):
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


BLOCK = 1 << 18


def _nearer(line, best, reach):
    n, room = len(line), np.empty_like(line)
    for k in range(1, int(min(n - 1, reach)) + 1):
        more = np.float32(k * k)
        if k % 8 == 0 and best.max() <= more:
            break
        for own, other in ((slice(0, n - k), slice(k, n)), (slice(k, n), slice(0, n - k))):
            np.minimum(best[own], np.add(line[other], more, out=room[: n - k]), out=best[own])


def _squares(solid, reach, most=np.inf):
    planes = _in_c("planes", FLAGS, SIDE, ctypes.c_void_p, native.WHOLE, SINGLES, native.WHOLE, native.WHOLE)
    if planes is None:
        return _squares_of_numpy(solid, reach)
    lines = _in_c("lines", SIDE, ctypes.c_void_p, native.WHOLE, SINGLES, native.WHOLE, native.WHOLE)
    solid, out = np.ascontiguousarray(solid, bool), np.empty(solid.shape, np.float32)
    shape, room = np.array(solid.shape, np.int64), max(solid.shape) + 8
    square = np.arange(-room, room + 1, dtype=np.float32) ** 2
    square[square > most] = np.inf
    middle = square.ctypes.data + room * square.itemsize
    deep, wide = (int(min(n - 1, reach)) for n in solid.shape[:2])
    for work, count in (
        (lambda part: planes(solid, shape, middle, wide, out, part.start, part.stop), solid.shape[0]),
        (lambda part: lines(shape, middle, deep, out, part.start, part.stop), solid.shape[1]),
    ):
        parallel.tmap(work, _planes(count, solid.size // max(count, 1)))
    return out


def _squares_of_numpy(solid, reach):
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
    return parallel.runs(count, max(BLOCK // max(size, 1), 1))


def _each(fn, count):

    def some(part):
        for k in range(part.start, part.stop):
            fn(k)

    parallel.tmap(some, parallel.runs(count, -(-count // (6 * parallel.jobs()))))


def distance(solid, reach=np.inf):
    return _roots(_squares(solid, reach))


def _roots(found):
    out = np.empty(found.shape)

    def root(part):
        np.sqrt(found[part], out=out[part], dtype=float)

    parallel.tmap(root, _planes(len(found), found[0].size))
    return out


def within(solid, radius, h):
    most = int((radius / h) ** 2) + 2
    counts = np.sqrt(np.arange(most + 1, dtype=float)) * h <= radius
    most = np.flatnonzero(counts)[-1]
    return _squares(solid, np.ceil(np.sqrt(most)), most) <= most


class Nearest:
    def __init__(self, solid):
        self.solid = solid
        rim = np.argwhere(solid & grown(~solid))
        self.rim = rim[np.lexsort(rim.T)]
        self.tree = cKDTree(self.rim)

    def __call__(self, index):
        out, many = np.array(index), 8
        todo = np.flatnonzero(~self.solid[tuple(out.T)])
        while len(todo):
            far, near = self.tree.query(index[todo], k=many, workers=parallel.cores() if len(todo) > 10_000 else 1)
            alike = far == far[:, :1]
            out[todo] = self.rim[np.where(alike, near, len(self.rim)).min(axis=1)]
            todo, many = todo[alike[:, -1]], 4 * many
        return out


def grown(solid, steps=1):
    for _ in range(steps):
        out = solid.copy()
        for axis in range(3):
            line, wider = np.moveaxis(solid, axis, 0), np.moveaxis(out, axis, 0)
            wider[1:] |= line[:-1]
            wider[:-1] |= line[1:]
        solid = out
    return solid


def opened(solid, ball):
    size = np.array(ball.shape) // 2
    steps = [tuple(at) for at in np.argwhere(ball) - size]

    def moved(source, start, met):
        out = start
        for step in steps:
            into = tuple(slice(max(s, 0), n + min(s, 0)) for s, n in zip(step, source.shape))
            of = tuple(slice(max(-s, 0), n + min(-s, 0)) for s, n in zip(step, source.shape))
            met(out[into], source[of], out=out[into])
        return out

    room = np.zeros(np.add(solid.shape, 2 * size), bool)
    room[tuple(slice(s, -s or None) for s in size)] = solid
    held = moved(room, room.copy(), np.logical_and)
    return moved(held, np.zeros_like(held), np.logical_or)[tuple(slice(s, -s or None) for s in size)]


def filled(solid, levels=True):
    if not levels:
        free, count = ndimage.label(~solid)
        faces = [np.unique(np.moveaxis(free, axis, 0)[[0, -1]]) for axis in range(3)]
        open_ = np.zeros(count + 1, bool)
        open_[np.concatenate(faces)] = True
        open_[0] = False
        return ~open_[free]
    out = np.empty_like(solid)
    kernel = _in_c("filled", FLAGS, SIDE, FLAGS, native.WHOLE, native.WHOLE)
    if kernel and out.flags.c_contiguous:
        whole, shape = np.ascontiguousarray(solid), np.array(solid.shape, np.int64)
        levels = _planes(shape[1], shape[0] * shape[2])
        parallel.tmap(lambda part: kernel(whole, shape, out, part.start, part.stop), levels)
        return out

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
    radius, out = int(4 * float(sigma) + 0.5), np.empty_like(field)
    kernel = _in_c("smoothed", *SMOOTHED) if field.dtype in (np.float32, np.float64) and radius <= FUSED else None
    if kernel:
        field, out = np.ascontiguousarray(field), np.empty(field.shape, field.dtype)
        single = np.zeros(4 * radius + 1)
        single[2 * radius] = 1
        share = ndimage.gaussian_filter1d(single, sigma)[radius : 3 * radius + 1]
        strides = np.array([out.size // len(out), out.shape[2], 1])
    for axis in range(3):
        across = 1 if axis == 0 else 0
        slabs = parallel.runs(field.shape[across], -(-field.shape[across] // (4 * parallel.jobs())))
        source = field if axis == 0 else out
        if kernel:
            beside = 3 - axis - across
            place = np.pad(np.arange(out.shape[axis]), radius, mode={"reflect": "symmetric", "nearest": "edge"}[mode])
            given = field.dtype == np.float32, strides[[across, axis, beside]], out.shape[axis], out.shape[beside]
            given = source.ctypes.data, *given, place, share, radius, out.ctypes.data

        def slab(part, axis=axis, across=across, source=source, given=given if kernel else None):
            if given:
                return kernel(*given, part.start, part.stop)
            own = (part,) if across == 0 else (slice(None), part)
            ndimage.gaussian_filter1d(source[own], sigma, axis, output=out[own], mode=mode)

        parallel.tmap(slab, slabs)
    return out
