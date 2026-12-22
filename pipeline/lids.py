"""The lids of the eyes. BodyParts3D's skin has none: it turns in round an opening, on its lower side four millimetres
before the eye, and ends within the globe. Here the lids lie on the eye as thick as lids are, their margins where they
are measured to stand (`lids` of catalog/sheets.yaml), and pass into the source's skin about a centimetre off.

They are a height: how far forward the face stands round the right eye, seen from the front, between the lids that of
the eye itself. Places are given in the eye's own frame: metres outwards from its axis, upwards, and forwards of its
front.
"""

import functools

import numpy as np
import yaml
from scipy import ndimage
from scipy.interpolate import PchipInterpolator, RBFInterpolator, RegularGridInterpolator
from scipy.spatial import cKDTree

from . import eyes, meshops
from .paths import BODY, CARRIED, CATALOG

STEP = 0.0003  # metres between the points of the surface
WIDE = ((-0.0240, 0.0300), (-0.0225, 0.0210))  # how far it reaches: outwards, upwards
RIM = 0.0016  # metres round the source's opening in which its skin turns in
OVER_EYE = 0.0005  # metres by which the skin's surface stands before the eye between the lids
THICK = ((0.0, 0.0012), (0.0007, 0.0019), (0.002, 0.0025), (0.006, 0.0029))  # a lid's, by the metres off its margin
STEEP = 1.4  # how fast its surface falls back at most, per metre outwards, where the eye turns away to the side
CREASE = 0.0026  # metres over which the fold of the upper lid is rounded
EVEN = 0.0015  # and over which the source's skin is evened out beside the lids
UPPER, LOWER = (0.0008, 0.0050), (0.0008, 0.0110)  # metres off the margin over which a lid passes into the skin beside
EDGE = 0.0085, 0.0110  # and over which the surface passes into the source's skin as it is
NOSE = 2.0  # times as soon as elsewhere on the flank of the nose
OVERLAP = 0.0040  # metres by which it runs on over that, whose triangles are made smaller than this round it
COLUMNS, ROW = 30, 0.0013  # of the finished skin's mesh over the eye, and metres between the points of a column
RINGS = (0.00035, 0.0008, 0.0015, 0.0026, 0.0042, 0.0062)  # and off the margins of its rings round them
FULL = 0.58  # how full the margins are between the corners, which this sets at 38 degrees


@functools.cache
def spec():
    given = yaml.safe_load(open(CATALOG / "sheets.yaml", encoding="utf-8"))["lids"]
    own = {k: np.array(v, float) / 1000 for k, v in given.items()}
    if CARRIED:
        from . import shape

        for corner in ("inner", "outer"):
            own[corner] *= [shape.load(BODY)["lids"], 1.0, 1.0]
    return own


def place(V):
    """Points in model space in the frame of the right eye."""
    return (V - eyes.spec()["front"]) * [-1.0, 1.0, 1.0]


def back(P):
    """Points in the frame of the right eye in model space."""
    return P * [-1.0, 1.0, 1.0] + eyes.spec()["front"]


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _greater(a, b, k):
    """The greater of two heights, the crease between them rounded over about k metres."""
    t = np.clip(0.5 + 0.5 * (a - b) / k, 0, 1)
    return b * (1 - t) + a * t + k * t * (1 - t)


@functools.cache
def margins(n=801):
    """(upper, lower): points along the margins from the inner corner to the outer, metres outwards and upwards."""
    own = spec()
    (start, low), (end, high) = own["inner"][:2], own["outer"][:2]
    t = np.linspace(0, 1, n)
    line = lambda at: low + (high - low) * at  # noqa: E731
    out = []
    for at, height in (own["upper"], own["lower"]):
        middle = (at - start) / (end - start)
        turn = np.pi * t ** (np.log(0.5) / np.log(middle))  # the furthest place of the margin lies at `at`
        bow = FULL * np.sin(turn) + (1 - FULL) * np.sin(turn) ** 2
        out.append(np.stack([start + (end - start) * t, line(t) + (height - line(middle)) * bow], axis=1))
    return tuple(out)


def opening(P):
    """Metres that places (outwards, upwards) lie within the opening of the lids, negative outside it."""
    upper, lower = margins()
    off = cKDTree(np.concatenate([upper, lower])).query(P[:, :2])[0]
    x, y = P[:, 0], P[:, 1]
    within = (x > upper[0, 0]) & (x < upper[-1, 0])
    within &= (y < np.interp(x, *upper.T)) & (y > np.interp(x, *lower.T))
    return np.where(within, off, -off)


def white(P):
    """Metres that places lie within what is seen of the eye itself: the opening but for the caruncle at its inner
    corner, which is as red as the skin."""
    return np.minimum(opening(P), np.linalg.norm(P[:, :2] - spec()["inner"][:2], axis=1) - spec()["caruncle"])


def face(P):
    """Height of the skin's surface between the lids at places (outwards, upwards): just before the eye, and at the
    corners, where the eye falls back, that of what covers it there: the caruncle and the fold beside it."""
    inner, outer = spec()["inner"], spec()["outer"]
    corner = np.minimum(P[:, 0] - inner[0], outer[0] - P[:, 0])  # metres off the nearer one
    return _greater(_over_eye(P, OVER_EYE, 4.0, 0.0003), _corners(P) - 0.0005 - 0.35 * np.maximum(corner, 0), 0.0008)


def _over_eye(P, off, steep, bridge):
    """Height of what lies `off` metres over the front of the eye, square to it, on straight where it would fall back
    faster than `steep`, and rounded over about `bridge` metres where cornea and globe meet."""
    (globe, half), (cornea, bend) = eyes.shape()["globe"], eyes.shape()["cornea"]
    r, out = np.hypot(P[:, 0], P[:, 1]), []
    for middle, wide, deep in ((globe[2], half[0] + off, half[2] + off), (cornea[2], bend + off, bend + off)):
        at = np.minimum(r, wide / np.sqrt(1 + (deep / wide / steep) ** 2))
        out.append(middle + deep * np.sqrt(1 - (at / wide) ** 2) - steep * (r - at))
    return _greater(*out, bridge) - eyes.spec()["front"][2]


def _corners(P, axis=2):
    """What lies on the line between the corners of the eye beside or over places: its height, or with axis 1 how far
    up it runs."""
    inner, outer = spec()["inner"], spec()["outer"]
    return inner[axis] + (outer[axis] - inner[axis]) * (P[:, 0] - inner[0]) / (outer[0] - inner[0])


def beyond(P):
    """Metres off the margins at places outside the opening, more towards the nose: where the surface ends."""
    return np.maximum(-opening(P), NOSE * (spec()["inner"][0] - P[:, 0]))


class Lids:
    """The face round the right eye with its lids, on the source's skin (V, F) or on another body's in the source's
    measure."""

    def __init__(self, V, F):
        for _ in range(4):
            here = place(V)
            round_ = (np.abs(here[:, :2]) < 0.040).all(axis=1) & (np.abs(here[:, 2]) < 0.06)
            long = np.linalg.norm(V[F] - V[np.roll(F, 1, axis=1)], axis=2).max(axis=1) > 0.6 * OVERLAP
            V, F = meshops.refine(V, F, np.isin(np.arange(len(V)), F[long & round_[F].any(axis=1)]))
        self.V, self.F, self.seen = V, F, place(V)
        self.x, self.y = (np.arange(lo, hi + STEP / 2, STEP) for lo, hi in WIDE)
        self.net = np.stack(np.meshgrid(self.x, self.y, indexing="ij"), axis=-1)
        P, skin = self.net.reshape(-1, 2), self._bare()
        even = ndimage.gaussian_filter(skin, EVEN / STEP, mode="nearest").ravel()
        within = opening(P)
        off = np.maximum(-within, 0)
        thick = PchipInterpolator(*np.transpose(THICK))(np.minimum(off, THICK[-1][0]))
        # beside the globe a lid hangs between the corners
        lid = _greater(_over_eye(P, thick, STEEP, 0.0015), _corners(P) + thick / 3, 0.0015)
        upper = lid + (_greater(lid, even, CREASE) - lid) * _smooth((off - UPPER[0]) / (UPPER[1] - UPPER[0]))
        lower = lid + (even - lid) * _smooth((off - LOWER[0]) / (LOWER[1] - LOWER[0]))
        around = lower + (upper - lower) * _smooth(0.5 + (P[:, 1] - _corners(P, 1)) / 0.004)
        around = around + (skin.ravel() - around) * _smooth((beyond(P) - EDGE[0]) / (EDGE[1] - EDGE[0]))
        height = around + (face(P) - around) * _smooth(0.5 + within / 0.0006)
        self.height = RegularGridInterpolator((self.x, self.y), height.reshape(self.net.shape[:2]), bounds_error=False)

    def _bare(self):
        """Heights of the skin without lids, and across its opening those of a smooth surface."""
        near = (np.abs(self.seen[:, :2]) < 0.036).all(axis=1) & (np.abs(self.seen[:, 2]) < 0.06)
        faces = self.F[near[self.F].all(axis=1)][:, ::-1]  # the frame is a mirror image
        tree = meshops.triangle_tree(*meshops.compact(self.seen, faces))
        hits = [tree.ray_cast((*p, 0.05), (0, 0, -1))[0] for p in self.net.reshape(-1, 2).tolist()]
        height = np.array([np.nan if hit is None else hit[2] for hit in hits]).reshape(self.net.shape[:2])
        # the opening: what lies nearest to the axis without skin before it, or far behind the skin round it
        behind = np.isnan(height) | (height < ndimage.grey_closing(np.nan_to_num(height, nan=-0.05), 25) - 0.004)
        label, _ = ndimage.label(behind)
        at = label[np.abs(self.x).argmin(), np.abs(self.y).argmin()]
        if not at:
            raise RuntimeError("The source's skin has no opening before the eye")
        off = ndimage.distance_transform_edt(label != at) * STEP
        known = np.isfinite(height) & (off > RIM)
        ring = np.argwhere(known & (off < RIM + 0.006))[::7]
        spots, there = self.net[tuple(ring.T)], height[tuple(ring.T)]
        fill = RBFInterpolator(spots, there, kernel="thin_plate_spline", smoothing=1e-9)
        height[~known] = fill(self.net[~known])
        return height

    def skin(self):
        """(vertices, faces) of the skin with its lids, the skin's own vertices first and as they were. The new surface
        runs on over what is left of the old, where both are the same."""
        nx, ny = self.net.shape[:2]
        at = np.arange(nx * ny).reshape(nx, ny)
        P = np.c_[self.net.reshape(-1, 2), self.height(self.net).ravel()]
        faces = np.concatenate(_quads(at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]))  # they face forwards
        own = beyond(P).reshape(nx, ny) < EDGE[1]
        faces = faces[(ndimage.distance_transform_edt(~own) * STEP < OVERLAP).ravel()[faces].all(axis=1)]
        behind = np.abs(self.seen[:, 2] - self.height(self.seen[:, :2])) < 0.015  # with the rim that ends in the globe
        gone = behind & (beyond(self.seen) < EDGE[1])
        F = np.concatenate([self.F[~gone[self.F].any(axis=1)], faces + len(self.V)])
        return np.concatenate([self.V, back(P)]), F

    def mesh(self):
        """Lids and eye for the finished skin, with edges along the margins: (places, faces, the places along its rim
        in order as its faces' edges run)."""
        t = np.linspace(0, 1, COLUMNS + 1)
        t = 0.4 * t + 0.6 * (1 - np.cos(np.pi * t)) / 2  # closer together towards the corners
        upper, lower = (m[np.round(t * (len(m) - 1)).astype(int)] for m in margins())
        P, lines = [], []  # columns over the eye from the lower margin to the upper, the corners a point each
        for a, b in zip(lower, upper):
            rows = int(np.ceil(np.linalg.norm(b - a) / ROW - 1e-6))
            lines.append(np.arange(rows + 1) + len(P))
            P += [a + (b - a) * k / max(rows, 1) for k in range(rows + 1)]
        eye = len(P)
        margin = np.array([line[-1] for line in lines] + [line[0] for line in lines[-2:0:-1]])  # over it and back
        edge = np.array(P)[margin]
        middle = np.clip(edge[:, 0], spec()["inner"][0] + 0.005, spec()["outer"][0] - 0.005)
        way = edge - np.stack([middle, _corners(edge, 1)], axis=1)
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        near, far = np.zeros(len(edge)), np.full(len(edge), RINGS[-1])
        for _ in range(30):  # as far as the last ring may lie, which is less towards the nose
            half = (near + far) / 2
            short = beyond(edge + half[:, None] * way) < RINGS[-1]
            near, far = np.where(short, half, near), np.where(short, far, half)
        rings = [margin]
        for d in RINGS:
            rings.append(np.arange(len(edge)) + len(P))
            P += list(edge + (d * (1 - (1 - near / RINGS[-1]) * d / RINGS[-1]))[:, None] * way)
        P = np.array(P)
        F = [_ladder(P, one, other) for one, other in zip(lines, lines[1:])]
        rings = np.array(rings)
        F += _quads(rings[:-1], rings[1:], np.roll(rings[1:], -1, axis=1), np.roll(rings[:-1], -1, axis=1))
        whole = np.c_[P, np.r_[face(P[:eye]), self.height(P[eye:])]]
        fine = np.hypot(*P.T) < 1.4 * eyes.shape()["pupil"]  # so that the pupil comes out round
        whole, F = meshops.refine(whole, np.concatenate(F), fine)
        whole[len(P) :, 2] = face(whole[len(P) :])
        return whole, F, rings[-1]


def _ladder(P, one, other):
    """The faces between two lines of points side by side, by the shorter diagonal each time."""
    i, j, out = 0, 0, []
    while i < len(one) - 1 or j < len(other) - 1:
        ahead = np.linalg.norm(P[one[i + 1]] - P[other[j]]) if i < len(one) - 1 else np.inf
        beside = np.linalg.norm(P[other[j + 1]] - P[one[i]]) if j < len(other) - 1 else np.inf
        if ahead <= beside:
            out.append((one[i], one[i + 1], other[j]))
            i += 1
        else:
            out.append((one[i], other[j + 1], other[j]))
            j += 1
    return np.array(out)


def _quads(a, b, c, d):
    """Two triangles for each quad with the corners a, b, c, d in order."""
    a, b, c, d = (np.asarray(k).ravel() for k in (a, b, c, d))
    return [np.stack([a, b, c], 1), np.stack([a, c, d], 1)]
