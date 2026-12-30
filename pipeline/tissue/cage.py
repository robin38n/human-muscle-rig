import ctypes
import functools
import itertools
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .. import native, voxel
from . import cells

FINE = 6
LEAST = 0.1
WAYS = [d for d in itertools.product((-1, 0, 1), repeat=3) if d > (0, 0, 0)]


@functools.cache
def _neighbours():
    radius = 2 * FINE
    axis = range(-radius, radius + 1)
    offsets = np.array(list(itertools.product(axis, repeat=3)), dtype=np.int64)
    squared = (offsets**2).sum(1)
    offsets = offsets[np.lexsort((*offsets.T, squared))]
    return offsets[: np.count_nonzero(squared <= radius**2)]


@functools.cache
def _nearby():
    member = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    points, count = native.WHOLES, native.WHOLE
    kernel = native.compiled("tissue/kernels", "nearby", member, points, points, count, points, count, points)
    if kernel is not None:
        kernel.restype = ctypes.c_int
    return kernel


@dataclass
class Cage:
    h: float
    X: np.ndarray
    place: np.ndarray
    corners: np.ndarray
    fill: np.ndarray
    kept: np.ndarray
    cell: np.ndarray
    nodes: np.ndarray
    share: np.ndarray
    grid: voxel.Grid
    member: np.ndarray

    @property
    def filled(self):
        return np.where(self.kept, np.maximum(self.fill, LEAST), 0) * self.h**3 / 6

    @property
    def middle(self):
        low = self.grid_low()
        return low[:, None] + cells.CORNERS[cells.KUHN].mean(1) * self.h

    def grid_low(self):
        return self.low * self.h

    low: np.ndarray = None
    _nearest: np.ndarray = None

    def find(self, points):
        at = np.floor(points / self.grid.h).astype(np.int64) - self.grid.lo
        held = ((at >= 0) & (at < self.member.shape)).all(1)
        cube = np.full(len(points), -1)
        cube[held] = self.member[tuple(at[held].T)]
        number, share = cells.locate(np.clip(points / self.h - np.floor(points / self.h), 0, 1))
        cube[(cube >= 0) & ~self.kept[cube, number]] = -1
        return cube, number, share

    def _closest(self, near):
        if self._nearest is None and self.member.dtype == np.int32 and self.member.flags.c_contiguous:
            if (kernel := _nearby()) is not None:
                offsets = _neighbours()
                near = np.ascontiguousarray(near, np.int64)
                shape, out = np.array(self.member.shape, np.int64), np.empty_like(near)
                if kernel(self.member, shape, offsets, len(offsets), near, len(near), out):
                    return out
        if self._nearest is None:
            self._nearest = ndimage.distance_transform_edt(self.member < 0, return_distances=False, return_indices=True)
        return self._nearest[(slice(None), *near.T)].T

    def within(self, points):
        at = np.floor(points / self.grid.h).astype(np.int64) - self.grid.lo
        inside = ((at >= 0) & (at < self.member.shape)).all(1)
        out = ~inside
        out[inside] = self.member[tuple(at[inside].T)] < 0
        places = points.copy()
        if out.any():
            near = np.clip(at[out], 0, np.array(self.member.shape) - 1)
            at[out] = self._closest(near)
            start = at[out] + self.grid.lo
            middle = (start + 0.5) * self.grid.h
            low = np.nextafter(start * self.grid.h, middle)
            high = np.nextafter((start + 1) * self.grid.h, middle)
            places[out] = np.clip(points[out], low, high)
        cube = self.member[tuple(at.T)]
        tet, share = cells.locate(np.clip(places / self.h - self.low[cube], 0, 1))
        snap = ~self.kept[cube, tet]
        if snap.any():
            fine = round(self.h / self.grid.h)
            places[snap] = (at[snap] + self.grid.lo + 0.5) * self.grid.h
            tet[snap], share[snap] = cells.locate((at[snap] % fine + 0.5) / fine)
        return places, cube, tet, share, np.linalg.norm(places - points, axis=1)

    def described(self):
        kept = self.fill[self.kept]
        edges = np.sqrt([1, 1, 1, 2, 2, 3]) * self.h
        return {
            "cubes": len(self.corners),
            "tetrahedra": int(self.kept.sum()),
            "nodes": len(self.X),
            "barely filled": float((kept < LEAST).mean()),
            "volume": float((self.fill * self.kept).sum() * self.h**3 / 6),
            "longest over shortest edge": float(edges.max() / edges.min()),
        }


def _stepped(solid):
    at = np.argwhere(solid)
    shape, more = np.array(solid.shape), []
    for way in (np.array(w) for w in WAYS):
        axes = np.flatnonzero(way)
        if len(axes) < 2:
            continue
        beside = at + way
        both = ((beside >= 0) & (beside < shape)).all(1)
        both[both] = solid[tuple(beside[both].T)]
        a = at[both]
        between = [
            way * np.isin(range(3), some) for n in range(1, len(axes)) for some in itertools.combinations(axes, n)
        ]
        met = np.any([solid[tuple((a + step).T)] for step in between], axis=0) if len(a) else np.zeros(0, bool)
        more += [a[~met] + way * (np.arange(3) <= axis) for axis in axes[:-1]]
    out = solid.copy()
    for places in more:
        out[tuple(places.T)] = True
    return out


SIDES = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]


def _braced(node, kept):
    kept = kept.copy()
    while True:
        cube, tet = np.nonzero(kept)
        corners, count = node[cube[:, None], cells.KUHN[tet]], len(cube)
        sides = np.sort(np.concatenate([corners[:, k] for k in SIDES]), axis=1)
        side = np.unique(sides, axis=0, return_inverse=True)[1].ravel()

        def parts(of, count=count):
            rows, size = np.tile(np.arange(count), len(of) // count), count + int(of.max()) + 1
            graph = coo_matrix((np.ones(len(of)), (rows, count + of)), shape=(size, size))
            return np.unique(connected_components(graph, directed=False)[1][:count], return_inverse=True)[1]

        firm, joined = parts(side), parts(corners.T.ravel())
        size = np.bincount(firm)
        of_piece = np.zeros(joined.max() + 1, np.int64)
        for part in np.argsort(size, kind="stable"):
            of_piece[joined[np.flatnonzero(firm == part)[0]]] = part
        loose = firm != of_piece[joined]
        if not loose.any():
            return kept
        near = np.unique(cube[np.isin(corners, corners[loose]).any(1)])
        if kept[near].all():
            return None
        kept[near] = True


@functools.cache
def _partition(fine):
    at = np.indices((fine, fine, fine)).reshape(3, -1).T
    label = cells.locate((at + 0.5) / fine)[0]
    return label, np.bincount(label, minlength=6)


def around(V, F, h, fine=FINE, also=()):
    also = np.reshape(np.asarray(also, float), (-1, 3))
    V, step = np.asarray(V, float), h / fine
    whole = np.concatenate([V, also])
    low = np.floor(whole.min(0) / h).astype(np.int64)
    size = np.floor(whole.max(0) / h).astype(np.int64) + 1 - low
    grid = voxel.Grid(tuple(int(v) for v in low * fine), tuple(int(v) for v in size * fine), step)
    inside = voxel.voxelize(V, F, grid)
    solid = inside | voxel.surface(V, F, grid)
    own = np.minimum(np.floor(V / step).astype(np.int64) - grid.lo, np.array(grid.shape) - 1)
    solid[tuple(own.T)] = True
    solid[tuple((np.floor(also / step).astype(np.int64) - grid.lo).T)] = True
    solid = _stepped(solid)

    ids = np.flatnonzero(solid)
    at = np.stack(np.unravel_index(ids, solid.shape), axis=1)
    cube, number = at // fine, np.full(solid.size, -1)
    number[ids] = np.arange(len(ids))
    strides = np.array([solid.shape[1] * solid.shape[2], solid.shape[2], 1])
    within, across = [], []
    for way in WAYS:
        beside = at + way
        a = np.flatnonzero(((beside >= 0) & (beside < solid.shape)).all(1))
        b = number[ids[a] + np.dot(way, strides)]
        a, b = a[b >= 0], b[b >= 0]
        same = (cube[a] == cube[b]).all(1)
        within.append((a[same], b[same]))
        across.append((a[~same], b[~same]))
    a, b = (np.concatenate([pair[k] for pair in within]) for k in (0, 1))
    label = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=2 * (len(ids),)), directed=False)[1]
    _, first, member = np.unique(label, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order))
    member, places = rank[member], cube[first[order]]

    a, b = (member[np.concatenate([pair[k] for pair in across])] for k in (0, 1))
    met = np.unique(a * len(places) + b)
    a, b = met // len(places), met % len(places)
    off, ones, others = places[b] - places[a], [], []
    for c, corner in enumerate(cells.CORNERS):
        its = corner - off
        on = ((its >= 0) & (its <= 1)).all(1)
        ones.append(8 * a[on] + c)
        others.append(8 * b[on] + its[on] @ [4, 2, 1])
    ones, others, count = np.concatenate(ones), np.concatenate(others), 8 * len(places)
    node = connected_components(coo_matrix((np.ones(len(ones)), (ones, others)), shape=(count, count)), directed=False)[
        1
    ]

    label, whole = _partition(fine)
    local = (at % fine) @ [fine * fine, fine, 1]
    key = 6 * member + label[local]
    full = inside.ravel()[ids]
    fill = np.bincount(key[full], minlength=6 * len(places)).reshape(-1, 6) / whole
    kept = np.bincount(key, minlength=6 * len(places)).reshape(-1, 6) > 0
    where = member[number[own @ strides]]
    tet, share = cells.locate(np.clip(V / h - (places[where] + low), 0, 1))
    kept[where, tet] = True
    braced = _braced(node.reshape(-1, 8), kept)
    if braced is None:
        pieces = ndimage.label(solid)[0].ravel()[ids]
        group = pieces[first[order]]
        if np.array_equal(group[member], pieces) and not np.ptp(group[where][F], axis=1).any():
            separate = np.repeat(group.astype(np.int64), 8) * len(node) + node
            node = np.unique(separate, return_inverse=True)[1]
            braced = _braced(node.reshape(-1, 8), kept)
        if braced is None:
            raise ValueError("a part of the cage hangs on the rest by an edge")
    kept = braced

    corners = np.full((len(places), 8), -1)
    for t, tetrahedron in enumerate(cells.KUHN):
        for c in tetrahedron:
            corners[kept[:, t], c] = node[8 * np.flatnonzero(kept[:, t]) + c]
    used, small = np.unique(corners[corners >= 0], return_inverse=True)
    corners[corners >= 0] = small
    held = np.zeros((len(used), 3), np.int64)
    cubes, c = np.nonzero(corners >= 0)
    held[corners[cubes, c]] = places[cubes] + low + cells.CORNERS[c]
    of = np.full(solid.size, -1, np.int32)
    of[ids] = member
    return Cage(h, held * h, held, corners, fill, kept, where, corners[where[:, None], cells.KUHN[tet]], share, grid,
                of.reshape(solid.shape), places + low)  # fmt: skip
