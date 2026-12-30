import functools
import math
from dataclasses import dataclass

import numpy as np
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


def _away(occ, reach, depth):
    squares = _squares(occ, reach)
    squares += _squares(~occ, depth)
    d, signed = np.empty(occ.shape), native.compiled("voxel", "signed")
    parts = _planes(len(occ), occ.size // max(len(occ), 1))
    parallel.tmap(lambda part: signed(squares[part], occ[part], reach + 1, depth + 1, d[part]), parts)
    return d


def sdf(occ, h, smooth=0.8, reach=np.inf, depth=np.inf):
    d = _away(np.ascontiguousarray(occ, bool), reach, depth)
    if smooth:
        d = smoothed(d, smooth)
    d *= h
    return d.astype(np.float32)


def sdf_in_boxes(occ, h, smooth=0.8):
    d, reach = _away(np.ascontiguousarray(occ, bool), np.inf, np.inf), _radius(smooth)

    def inside(box):
        around = tuple(slice(max(along.start - reach, 0), along.stop + reach) for along in box)
        inner = tuple(slice(along.start - wide.start, along.stop - wide.start) for along, wide in zip(box, around))
        return (smoothed(d[around], smooth)[inner] * h).astype(np.float32)

    return inside


def felt(sigma):
    return 10 * sigma + 4


def marched(field, level, **given):
    field = np.ascontiguousarray(field, np.float32)
    crossed, mark = np.zeros(field.shape, bool), native.compiled("voxel", "crossed")
    parts = _planes(len(field) - 1, field.size // len(field))
    parallel.tmap(lambda part: mark(field, field.shape, level, crossed, part.start, part.stop), parts)
    return measure.marching_cubes(field, level=level, mask=crossed, **given)


@functools.cache
def _tiles():
    out = np.zeros((1 << 8, 16), np.uint8)
    for code, tile in enumerate(out):
        above = (code >> np.arange(8) & 1 == 1).reshape(2, 2, 2)
        if labelled(above)[1] == labelled(~above)[1] == 1:
            field = np.where(above, 1, -1).astype(np.float32)
            V, F, _, _ = measure.marching_cubes(field, level=0, gradient_direction="ascent")
            edges = 3 * (V.astype(int) @ [4, 2, 1]) + np.argmax(V % 1, axis=1)
            tile[: F.size + 1] = F.size, *edges[F.ravel()]
    return out


def _cut(field, level):
    field, cubes = np.ascontiguousarray(field, np.float32), native.compiled("cubes")
    room = field.size // 8, field.size // 4
    while True:
        V, F, many = np.empty((room[0], 3), np.float32), np.empty((room[1], 3), np.int64), np.zeros(2, np.int64)
        if not cubes(field, field.shape, level, _tiles(), V, F, many):
            V, F, _, _ = marched(field, level, gradient_direction="ascent")
            return V, F.astype(np.int64)
        if (many <= room).all():
            return V[: many[0]], F[: many[1]].copy()
        room = many.tolist()


def mesh(field, grid, level=0.0):
    if field.min() >= level or field.max() <= level:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    V, F = _cut(field, level)
    V = grid.world(V)
    if meshops.volume(V, F) < 0:
        F = F[:, [0, 2, 1]]
    return V, F


def ball(radius_vox):
    r = int(np.ceil(radius_vox))
    z, y, x = np.ogrid[-r : r + 1, -r : r + 1, -r : r + 1]
    return x * x + y * y + z * z <= radius_vox * radius_vox


BLOCK = 1 << 18
AT_ONCE = 100_000
SMOOTHED = {np.float32: "smoothed_singles", np.float64: "smoothed_reals"}


def _nearer(line, best, reach):
    n, room = len(line), np.empty_like(line)
    for k in range(1, int(min(n - 1, reach)) + 1):
        more = np.float32(k * k)
        if k % 8 == 0 and best.max() <= more:
            break
        for own, other in ((slice(0, n - k), slice(k, n)), (slice(k, n), slice(0, n - k))):
            np.minimum(best[own], np.add(line[other], more, out=room[: n - k]), out=best[own])


def _squares(solid, reach):
    if not solid.size:
        return np.empty(solid.shape, np.float32)
    if sum((n - 1) ** 2 for n in solid.shape) > 1 << (np.finfo(np.float32).nmant + 1):
        return _squares_numpy(solid, reach)
    bits, values, small = (np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS") for t in (bool, np.float32, np.int32))
    first = native.compiled("voxel", "first_axis", native.WHOLE, native.WHOLE, bits, values)
    more = native.compiled("voxel", "next_axis", *([native.WHOLE] * 5), values, values, small)
    if first is None or more is None:
        return _squares_numpy(solid, reach)
    solid = np.ascontiguousarray(solid, dtype=bool)
    n, h, w = solid.shape
    limit = max(0, int(min(reach, max(n, h))))
    out = np.empty(solid.shape, np.float32)

    def room(length):
        return np.empty((length, 64), np.float32), np.empty((3, length), np.int32)

    def planes(part):
        first((part.stop - part.start) * h, w, solid[part], out[part])
        work, indices = room(h)
        for k in range(part.start, part.stop):
            more(h, w, w, limit, work.shape[1], out[k], work, indices)

    def columns(part):
        work, indices = room(n)
        start = out.reshape(-1)[part.start * w :]
        more(n, (part.stop - part.start) * w, h * w, limit, work.shape[1], start, work, indices)

    parallel.tmap(planes, _planes(n, h * w))
    parallel.tmap(columns, _planes(h, n * w))
    return out


def _squares_numpy(solid, reach):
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
    if not found.size:
        return out

    def root(part):
        np.sqrt(found[part], out=out[part], dtype=float)

    parallel.tmap(root, _planes(len(found), found.size // max(len(found), 1)))
    return out


def _most(radius, h):
    most = int((radius / h) ** 2) + 2
    counts = np.sqrt(np.arange(most + 1, dtype=float)) * h <= radius
    most = np.flatnonzero(counts)[-1]
    return _squares(solid, np.ceil(np.sqrt(most))) <= most


BY_BITS = 64


def within(solid, radius, h):
    most = _most(radius, h)
    if most > BY_BITS:
        return _squares(solid, np.sqrt(most)) <= most
    reach = math.isqrt(most)
    away = np.indices(3 * (2 * reach + 1,)) - reach
    return _morphed(solid, (away * away).sum(axis=0) <= most, [False])


def _steps(ball):
    return np.ascontiguousarray(np.argwhere(ball) - np.array(ball.shape) // 2)


def _morphed(solid, ball, eroding):
    solid, out = np.ascontiguousarray(solid, bool), np.empty(solid.shape, bool)
    native.compiled("voxel", "morphed")(solid, solid.shape, _steps(ball), np.array(eroding, bool), out)
    return out


def grown(solid, steps=1):
    return _morphed(solid, ball(1), [False] * steps) if steps else solid


def opened(solid, ball):
    return _morphed(solid, ball, [True, False])


def closed(solid, ball):
    return _morphed(solid, ball, [False, True])


def around(solid, radius, h):
    most = _most(radius, h)
    steps = _steps(np.ones(3 * (2 * math.isqrt(most) + 1,)))
    squares = (steps * steps).sum(axis=1)
    order = np.lexsort((*steps.T, squares))
    order = order[(squares[order] > 0) & (squares[order] <= most)]
    solid = np.ascontiguousarray(solid, bool)
    found = np.empty((solid.size, 3), np.int64)
    count = native.compiled("voxel", "around")(solid, solid.shape, np.ascontiguousarray(steps[order]), found)
    return found[:count].T


def below(field, level):
    out = np.empty(field.shape, bool)
    native.compiled("voxel", "below")(np.ascontiguousarray(field, np.float32), level, out)
    return out


def among(numbers, values):
    if numbers.dtype != np.uint16:
        return np.isin(numbers, values)
    table = np.zeros(1 << 16, bool)
    table[np.asarray(values, np.int64)] = True
    numbers = np.ascontiguousarray(numbers)
    out = np.empty(numbers.shape, bool)
    native.compiled("voxel", "among")(numbers, table, out)
    return out


def uphill(field, h, floor):
    if min(field.shape) < 2:
        raise ValueError(f"a field {field.shape} has no slope in every direction")
    field = np.ascontiguousarray(field, np.float64)
    out = np.empty((3, *field.shape))
    native.compiled("voxel", "uphill")(field, field.shape, h, floor, out)
    return out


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


BEYOND = {"reflect": "symmetric", "nearest": "edge", "wrap": "wrap"}


def _radius(sigma):
    return int(4 * float(sigma) + 0.5)


def _shares(sigma, radius):
    share = np.exp(-0.5 / (sigma * sigma) * np.arange(-radius, radius + 1) ** 2)
    return share / share.sum()


def smoothed_near(field, sigma, near, mode="reflect", truncate=4):
    radius, field = int(truncate * float(sigma) + 0.5), np.ascontiguousarray(field, np.float32)
    place = np.concatenate([np.pad(np.arange(many), radius, mode=BEYOND[mode]) for many in field.shape])
    out = np.full(field.shape, np.nan, np.float32)
    smooth = native.compiled("voxel", "smoothed_singles_near")
    smooth(field, field.shape, np.ascontiguousarray(near), place, _shares(sigma, radius), out)
    return out


def smoothed(field, sigma, mode="reflect", axes=None):
    if not (kernel := SMOOTHED.get(field.dtype.type)):
        raise TypeError(f"{field.dtype} is not a float32 or float64 field")
    radius, smooth = _radius(sigma), native.compiled("voxel", kernel)
    lead = 3 - field.ndim
    axes = [lead + axis for axis in (range(field.ndim) if axes is None else axes)]
    field = np.ascontiguousarray(field)[(None,) * lead]
    out = np.empty(field.shape, field.dtype)
    if not out.size:
        return out.reshape(field.shape[lead:])
    share = _shares(sigma, radius)
    strides = np.array([out.size // len(out), out.shape[2], 1])
    for n, axis in enumerate(axes):
        across = 1 if axis == 0 else 0
        slabs = parallel.runs(field.shape[across], -(-field.shape[across] // (4 * parallel.jobs())))
        beside = 3 - axis - across
        place = np.pad(np.arange(out.shape[axis]), radius, mode=BEYOND[mode])
        given = out if n else field, strides[[across, axis, beside]], place, share, out, out.shape[beside]
        parallel.tmap(lambda part, given=given: smooth(*given, part.start, part.stop), slabs)
    return out.reshape(out.shape[lead:])


SAMPLED = {np.float32: "singles", np.float64: "reals"}


def interpolated(field, at, outside=None):
    if not (kernel := SAMPLED.get(field.dtype.type)):
        raise TypeError(f"{field.dtype} is not a float32 or float64 field")
    at = np.asarray(at, np.float64)
    axes, many = at.shape[0], at.shape[1:]
    cells, parts = field.shape[:axes], field.shape[axes:]
    if len(cells) != axes or len(parts) > 1:
        raise ValueError(f"a field {field.shape} is not read at places of {axes} numbers")
    shape, wide = np.array((1,) * (3 - axes) + cells, np.int64), parts[0] if parts else 1
    places = np.zeros((math.prod(many), 3))
    places[:, 3 - axes :] = at.reshape(axes, -1).T
    field = np.ascontiguousarray(field).ravel()
    out = np.empty((len(places), wide), field.dtype)
    read = native.compiled("grids", kernel)

    def some(part):
        read(field, shape, wide, places[part], outside is None, outside or 0.0, out[part])

    parallel.tmap(some, parallel.runs(len(places), AT_ONCE))
    return out.reshape(*many, *parts)


def zoomed(field, by, wanted, ahead=(0, 0, 0)):
    field, wanted = np.ascontiguousarray(field, np.float32), np.ascontiguousarray(wanted, bool)
    if field.ndim != 3 or wanted.ndim != 3:
        raise ValueError(f"a field {field.shape} is not zoomed to {wanted.shape}")
    out = np.empty(np.count_nonzero(wanted), np.float32)
    shape = np.array(field.shape, np.int64), wanted, np.array(wanted.shape, np.int64), by, np.array(ahead, np.int64)
    native.compiled("grids", "zoomed")(field, shape[0], *shape[1:], out)
    return out


def enclosed(points, planes, low, high, most):
    points, planes = np.ascontiguousarray(points, np.float64), np.ascontiguousarray(planes, np.float64)
    out = np.empty(len(points), bool)
    native.compiled("grids", "enclosed")(points, planes, low, high, most, out)
    return out


def _extreme(field, size, largest):
    if size % 2 == 0:
        raise ValueError(f"a box {size} cells wide has no cell in its middle")
    kernel = {np.bool_: "extreme_bytes", np.float64: "extreme_reals"}[field.dtype.type]
    out = np.array(field, order="C")
    shape = np.array((1,) * (3 - out.ndim) + out.shape, np.int64)
    native.compiled("grids", kernel)(shape, size // 2, largest, out.view(np.uint8) if out.dtype == bool else out)
    return out


def highest(field, size):
    return _extreme(field, size, True)


def lowest(field, size):
    return _extreme(field, size, False)


def boxes(label, most):
    found = np.empty((most, 6), np.int64)
    shape = np.array(label.shape, np.int64)
    native.compiled("grids", "boxed")(np.ascontiguousarray(label, np.uint16), shape, found)
    return [tuple(map(slice, box[:3], box[3:])) if box[3] else None for box in found.tolist()]
