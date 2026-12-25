"""The relief of the skin: what shows of the muscles beneath it (ADR 44).

Laid on what is beneath it as softly as its fat lets that through (outline.py), the skin of a lean man had next to
nothing left of the border of his chest, the line over the breastbone and the abdominals. So it takes its relief from
what has one. BodyParts3D has the skin of the same body, whose furrows lie over the borders of the same muscles, but
whose belly is smooth: there it comes from the muscle.

The light takes the short forms, from about 20 to 65 mm, from the lattice as well, and not from the faces of the mesh,
which showed in it. Shorter ones are marks of the source's meshes. Of the longer ones, up to 160 mm, the skin has its
own; where the source's volume belongs to its edges, as on the chest, it takes that skin's whole, moved evenly to where
its own lies (`Source.over`, `level`).
"""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import lattice, meshops, parallel, voxel

COARSE = 2  # cells of the body's lattice to one of this one
FINE, WIDE = 0.0035, 0.016  # metres over which a surface is evened out: what lies between the two are its short forms
CARRIED = 0.008  # the first for the skin of a carried body: it keeps traces of the lattice a centimetre or two long
MOST = 0.0025  # metres that they rise or sink at most
LEVEL = 0.030  # metres over which the way from the skin to the source's is evened out: forms up to 160 mm stay in it
SURE = 0.004, 0.008  # metres between the two from which on that counts less for the level, and not at all
FAR = 0.018, 0.024  # metres off the source's skin from which on its short forms count less, and not at all
ALIKE, ALONG = (0.80, 0.92), (0.60, 0.85)  # cosines between the two ways out from which on they count, and the whole
GONE = 0.3  # share of the way from the source's skin to the laid one from which on it counts wholly
# metres: a furrow deeper than this is a fold, where the source's arm lies against its trunk, and so far off one the
# short forms begin, and count wholly
FOLD, OFF = 0.0035, (0.015, 0.045)
ACROSS = 0.010, 0.020  # and from the midline, for skin that faces the other side's: thighs lie close together there


def _step(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def within(asked, down, up):
    """The share that is taken of `asked` metres of relief where it may sink by `down` and rise by `up`: nearly all of
    it up to four fifths of that."""
    most = np.maximum(np.where(asked < 0, down, up), 1e-6)
    return (1 + (asked / most) ** 4) ** -0.25


def level(evened, sure, off):
    """How far the source's skin lies off another one, on the whole: the metres `off` evened out by `evened(values,
    metres)` three times over, where it is `sure` that they are no part of its forms."""
    values = np.stack([sure * off, sure], axis=1) + [0, 1e-6]
    for _ in range(3):
        values = evened(values, LEVEL * np.sqrt(2 / 3))
    return values[:, 0] / values[:, 1]


class Forms:
    """The short forms of a surface from which the cells of a lattice `grid` lie `off` metres."""

    def __init__(self, off, grid, fine=FINE):
        fine, wide = (metres / grid.h for metres in (fine, WIDE))
        rest = off - voxel.smoothed(off, wide)  # without what evening out takes off the body's longer forms
        self.grid, self.high = grid, voxel.smoothed(rest, wide) - voxel.smoothed(rest, fine)

    def _read(self, field, x):
        return ndimage.map_coordinates(field, self.grid.index(x).T, order=1, mode="nearest")

    def _slope(self, field, x):
        steps = np.eye(3) * self.grid.h
        return np.stack([self._read(field, x + s) - self._read(field, x - s) for s in steps], axis=1) / 2 / self.grid.h

    def at(self, x, out):
        """Metres that it rises at points x of it, and what normals `out` lose to be lit so."""
        high, tilt = self._read(self.high, x) / MOST, self._slope(self.high, x)
        tilt -= (tilt * out).sum(axis=1)[:, None] * out
        return MOST * np.tanh(high), tilt / np.cosh(high)[:, None] ** 2


def _right(V, N):
    """Points and their ways out as on the right side, and what brings directions back; the midline's into its plane."""
    side = np.where([True, False, False], -np.sign(V[:, :1]), 1.0)
    return V * side, N * side, side


class Source(Forms):
    """Those of the source's skin, which lies `off` metres (right half, on the lattice `grid`) from every cell, for one
    that has gone the share `way` of the way from it: where it is still that one it has its own."""

    def __init__(self, off, way, grid, fine=FINE):
        (blocks, pads), way = lattice.blocks(off, COARSE), lattice.blocks(way, COARSE)[0]
        lo = tuple((low - pad[0]) / COARSE for low, pad in zip(grid.lo, pads))
        off, self.way = (a.mean(axis=(1, 3, 5)).astype(np.float32) for a in (blocks, way))
        super().__init__(off, voxel.Grid(lo, off.shape, grid.h * COARSE), fine)
        self.skin = voxel.smoothed(off, fine / self.grid.h)
        folds = (self.high < -FOLD) & (np.abs(self.skin) < self.grid.h)
        self.off = (voxel.distance(folds, OFF[1] / self.grid.h + 1) * self.grid.h).astype(np.float32)

    def _way_out(self, x):
        way = self._slope(self.skin, x)
        return way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 0.3)

    def __call__(self, V, N):
        """For points V of a skin on either side with their ways out N: the metres that each rises, and what its normal
        loses to be lit so."""
        x, out, side = _right(V, N)
        foot = x.copy()
        for _ in range(3):  # the place of the source's skin that lies over or under each
            way = self._way_out(foot)
            foot -= self._read(self.skin, foot)[:, None] * way
        counts = _step((FAR[1] - np.linalg.norm(foot - x, axis=1)) / (FAR[1] - FAR[0]))
        counts *= _step(((way * out).sum(axis=1) - ALIKE[0]) / (ALIKE[1] - ALIKE[0]))
        counts *= _step(self._read(self.way, x) / GONE)
        counts *= _step((self._read(self.off, foot) - OFF[0]) / (OFF[1] - OFF[0]))
        counts *= 1 - _step((x[:, 0] + ACROSS[1]) / (ACROSS[1] - ACROSS[0])) * _step(2 * out[:, 0])
        rise, tilt = self.at(foot, out)
        return counts * rise, counts[:, None] * tilt * side

    def over(self, V, N):
        """Metres from points along their ways out N to the source's skin, and how much that counts, up to 1."""
        x, out, _ = _right(V, N)
        off = np.zeros(len(x))
        for _ in range(8):
            foot = x + off[:, None] * out
            slope = (self._slope(self.skin, foot) * out).sum(axis=1)
            off = np.clip(off - self._read(self.skin, foot) / np.maximum(slope, 0.5), -0.03, 0.03)
        alike = (self._way_out(x + off[:, None] * out) * out).sum(axis=1)
        return off, _step((alike - ALONG[0]) / (ALONG[1] - ALONG[0]))


class Beneath(Forms):
    """Those that what is beneath has at the depth at which the skin lies over it: of the surface (P, F), in front of
    the body round the points `near` of either side."""

    CELL, REACH = 0.0025, 0.05  # metres between the points of its lattice, and up to which distances are looked for

    def __init__(self, P, F, near, fine=FINE):
        lo, hi = near.min(axis=0) - 3 * WIDE, near.max(axis=0) + 3 * WIDE
        self.lo, self.hi = near.min(axis=0), near.max(axis=0)
        some = ((P[F].max(axis=1) > lo) & (P[F].min(axis=1) < hi)).all(axis=1)
        points = meshops.surface_points(P, F[some], self.CELL)[0]
        grid = voxel.Grid.around(lo, hi, self.CELL, pad=0)
        at = np.floor(grid.index(points) + 0.5).astype(int)
        held = ((at >= 0) & (at < grid.shape)).all(axis=1)
        points, (x, y, _) = points[held], at[held].T
        front = np.full(grid.shape[:2], -np.inf)
        np.maximum.at(front, (x, y), points[:, 2])
        foremost = cKDTree(points[points[:, 2] > front[x, y] - self.CELL / 2])  # all behind it is within the body
        front = np.where(np.isfinite(front), front, ndimage.maximum_filter(front, 5))[..., None]
        cells = np.stack(np.unravel_index(np.arange(np.prod(grid.shape)), grid.shape), axis=1)
        off = foremost.query(grid.world(cells), distance_upper_bound=self.REACH, workers=parallel.cores())[0]
        off = np.minimum(off, self.REACH).reshape(grid.shape) * np.where(grid.centers(2) < front, -1, 1)
        super().__init__(off.astype(np.float32), grid, fine)

    def __call__(self, V, N):
        """As `Source`."""
        x, out, side = _right(V, N)
        inside = ((x > self.lo - WIDE) & (x < self.hi + WIDE)).all(axis=1)
        rise, tilt = np.zeros(len(V)), np.zeros(V.shape)
        x, out = x[inside], out[inside]
        counts = _step(np.minimum(x - self.lo, self.hi - x).min(axis=1) / WIDE + 1) * _step(2 * out[:, 2])
        rise[inside], tilt[inside] = self.at(x, out)
        rise[inside] *= counts
        tilt[inside] *= counts[:, None]
        return rise, tilt * side
