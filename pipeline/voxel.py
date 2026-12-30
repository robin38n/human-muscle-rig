from dataclasses import dataclass

import numpy as np
from scipy import ndimage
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


def voxelize(V, F, grid):
    P = grid.index(V)
    P[:, :2] += OFF_EDGES
    out = np.empty(grid.shape, bool)
    native.compiled("voxel", "voxelized")(P, np.ascontiguousarray(F, np.int64), grid.shape, out)
    return out


SPACING = 0.6


def surface(V, F, grid):
    P, out = grid.index(V), np.zeros(grid.shape, bool)
    faces, voxels = np.ascontiguousarray(F, np.int64), native.compiled("voxel", "surface")
    parallel.tmap(lambda part: voxels(P, faces[part], SPACING, grid.shape, out), parallel.runs(len(F), 10_000))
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


def marched(field, level, **given):
    field = np.ascontiguousarray(field, np.float32)
    crossed, mark = np.zeros(field.shape, bool), native.compiled("voxel", "crossed")
    parts = _planes(len(field) - 1, field.size // len(field))
    parallel.tmap(lambda part: mark(field, field.shape, level, crossed, part.start, part.stop), parts)
    return measure.marching_cubes(field, level=level, mask=crossed, **given)


def mesh(field, grid, level=0.0):
    if field.min() >= level or field.max() <= level:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    V, F, _, _ = marched(field, level, gradient_direction="ascent")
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
SMOOTHED = {np.float32: "smoothed_singles", np.float64: "smoothed_reals"}


def _squares(solid, reach):
    planes, lines = (native.compiled("voxel", name) for name in ("planes", "lines"))
    reach = np.ceil(reach)
    shape, limit = solid.shape, np.float32((reach + 1) ** 2)
    solid, out = np.ascontiguousarray(solid, bool), np.empty(shape, np.float32)
    if not out.size:
        return out
    _by_planes_and_lines(
        lambda part: planes(solid[part], shape, limit, out[part]),
        lambda part: lines(shape, limit, out, part.start, part.stop),
        shape,
    )
    return out


def _by_planes_and_lines(planes, lines, shape):
    parallel.tmap(planes, _planes(shape[0], shape[1] * shape[2]))
    parallel.tmap(lines, _planes(shape[1], shape[0] * shape[2]))


def _planes(count, size):
    return parallel.runs(count, max(BLOCK // max(size, 1), 1))


def distance(solid, reach=np.inf):
    return _roots(_squares(solid, reach))


def nearest(solid):
    if not solid.any():
        raise ValueError("no cell is solid")
    planes, lines = (native.compiled("voxel", name) for name in ("nearest_in_planes", "nearest_in_lines"))
    solid, shape, out = np.ascontiguousarray(solid), solid.shape, np.empty(solid.shape)
    _by_planes_and_lines(
        lambda part: planes(solid[part], shape, part.start, out[part]),
        lambda part: lines(shape, out, part.start, part.stop),
        shape,
    )
    return out.view(np.int64)


def _roots(found):
    out = np.empty(found.shape)

    def root(part):
        np.sqrt(found[part], out=out[part], dtype=float)

    parallel.tmap(root, _planes(len(found), found.size // max(len(found), 1)))
    return out


def within(solid, radius, h):
    most = int((radius / h) ** 2) + 2
    counts = np.sqrt(np.arange(most + 1, dtype=float)) * h <= radius
    most = np.flatnonzero(counts)[-1]
    return _squares(solid, np.sqrt(most)) <= most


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


def labelled(solid):
    labels = np.zeros(solid.shape, np.int32)
    return labels, native.compiled("voxel", "labelled")(np.ascontiguousarray(solid), solid.shape, labels)


def filled(solid, levels=True):
    if not levels:
        free, count = labelled(~solid)
        faces = [np.unique(np.moveaxis(free, axis, 0)[[0, -1]]) for axis in range(3)]
        open_ = np.zeros(count + 1, bool)
        open_[np.concatenate(faces)] = True
        open_[0] = False
        return ~open_[free]
    whole, shape, out = np.ascontiguousarray(solid), solid.shape, np.empty(solid.shape, bool)
    fill = native.compiled("voxel", "filled")
    parts = _planes(shape[1], shape[0] * shape[2])
    parallel.tmap(lambda part: fill(whole, shape, out, part.start, part.stop), parts)
    return out


def smoothed(field, sigma, mode="reflect"):
    if not (kernel := SMOOTHED.get(field.dtype.type)):
        raise TypeError(f"{field.dtype} is not a float32 or float64 field")
    radius, smooth = int(4 * float(sigma) + 0.5), native.compiled("voxel", kernel)
    field, out = np.ascontiguousarray(field), np.empty(field.shape, field.dtype)
    single = np.zeros(4 * radius + 1)
    single[2 * radius] = 1
    share = ndimage.gaussian_filter1d(single, sigma)[radius : 3 * radius + 1]
    strides = np.array([out.size // len(out), out.shape[2], 1])
    for axis in range(3):
        across = 1 if axis == 0 else 0
        slabs = parallel.runs(field.shape[across], -(-field.shape[across] // (4 * parallel.jobs())))
        beside = 3 - axis - across
        place = np.pad(np.arange(out.shape[axis]), radius, mode={"reflect": "symmetric", "nearest": "edge"}[mode])
        given = field if axis == 0 else out, strides[[across, axis, beside]], place, share, out, out.shape[beside]
        parallel.tmap(lambda part, given=given: smooth(*given, part.start, part.stop), slabs)
    return out
