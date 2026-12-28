"""A cage of tetrahedra round a closed surface, which carries the surface's points (ADR 46).

The cubes of one lattice that the body fills or its surface passes through, cut into tetrahedra (cells.KUHN), all of one
shape. Each tetrahedron knows how much of it the body fills. Parts of a body that a cube holds without joining them, two
heads beside each other or the sides of a fold, get a cube each on nodes of their own, so that no cube glues them. Every
point of the surface lies in a tetrahedron that is kept: its shares of the four nodes are never negative.
"""

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .. import voxel
from . import cells

FINE = 6  # voxels along the side of a cube that tell what the body fills of it
LEAST = 0.1  # share of a tetrahedron that counts as filled at least, or its nodes would hang on nothing
WAYS = [d for d in itertools.product((-1, 0, 1), repeat=3) if d > (0, 0, 0)]  # one of each two opposite neighbours


@dataclass
class Cage:
    h: float  # side of a cube
    X: np.ndarray  # (n, 3) nodes
    place: np.ndarray  # (n, 3) their place on the lattice, in cubes
    corners: np.ndarray  # (c, 8) nodes of each cube, -1 where no kept tetrahedron has one
    fill: np.ndarray  # (c, 6) share of each tetrahedron that the body fills
    kept: np.ndarray  # (c, 6)
    cell: np.ndarray  # (p,) the cube of each point of the surface
    nodes: np.ndarray  # (p, 4) the nodes that carry it
    share: np.ndarray  # (p, 4)
    grid: voxel.Grid
    member: np.ndarray  # cube of every fine voxel of the grid, -1 outside the body

    @property
    def filled(self):
        """The volume of tissue that each tetrahedron counts with, (c, 6)."""
        return np.where(self.kept, np.maximum(self.fill, LEAST), 0) * self.h**3 / 6

    @property
    def middle(self):
        """The middle of every tetrahedron, (c, 6, 3)."""
        low = self.grid_low()
        return low[:, None] + cells.CORNERS[cells.KUHN].mean(1) * self.h

    def grid_low(self):
        """The lowest corner of every cube, (c, 3)."""
        return self.low * self.h

    low: np.ndarray = None  # (c, 3) the cubes' places on the lattice

    def find(self, points):
        """(cube, tetrahedron, shares (n, 4)) of points inside the body; cube -1 for one that lies in none."""
        at = np.floor(points / self.grid.h).astype(np.int64) - self.grid.lo
        held = ((at >= 0) & (at < self.member.shape)).all(1)
        cube = np.full(len(points), -1)
        cube[held] = self.member[tuple(at[held].T)]
        number, share = cells.locate(np.clip(points / self.h - np.floor(points / self.h), 0, 1))
        cube[(cube >= 0) & ~self.kept[cube, number]] = -1
        return cube, number, share

    def described(self):
        """What says how good the cage is: every tetrahedron has one shape, so their fill and number are left."""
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


def around(V, F, h, fine=FINE):
    """The cage of a closed surface V, F on the lattice of cubes h wide."""
    V, step = np.asarray(V, float), h / fine
    low = np.floor(V.min(0) / h).astype(np.int64)
    size = np.floor(V.max(0) / h).astype(np.int64) + 1 - low
    grid = voxel.Grid(tuple(int(v) for v in low * fine), tuple(int(v) for v in size * fine), step)
    inside = voxel.voxelize(V, F, grid)
    solid = inside | voxel.surface(V, F, grid)
    own = np.minimum(np.floor(V / step).astype(np.int64) - grid.lo, np.array(grid.shape) - 1)
    solid[tuple(own.T)] = True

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
    order = np.argsort(first, kind="stable")  # the parts in the order of their first voxel
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order))
    member, places = rank[member], cube[first[order]]

    # two parts in neighbouring cubes that touch share the corners their cubes have in common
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

    # what each tetrahedron is filled of, and which are kept: the filled ones and those that hold a point
    middle = (np.stack(np.meshgrid(*3 * [np.arange(fine)], indexing="ij"), -1).reshape(-1, 3) + 0.5) / fine
    whole = np.bincount(cells.locate(middle)[0], minlength=6)
    full = inside.ravel()[ids]
    tet = cells.locate((at[full] % fine + 0.5) / fine)[0]
    fill = np.bincount(6 * member[full] + tet, minlength=6 * len(places)).reshape(-1, 6) / whole
    where = member[number[own @ strides]]
    tet, share = cells.locate(np.clip(V / h - (places[where] + low), 0, 1))
    kept = fill > 0
    kept[where, tet] = True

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
