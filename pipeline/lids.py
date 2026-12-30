import functools

import numpy as np
import scipy
from scipy.spatial import cKDTree

from . import eyes, meshops, tables, voxel
from .paths import CATALOG

STEP = 0.0003
WIDE = ((-0.0240, 0.0300), (-0.0225, 0.0210))
RIM = 0.0016
OVER_EYE = 0.0005
THICK = ((0.0, 0.0012), (0.0007, 0.0019), (0.002, 0.0025), (0.006, 0.0029))
STEEP = 1.4
CREASE = 0.0026
EVEN = 0.0015
UPPER, LOWER = (0.0008, 0.0050), (0.0008, 0.0110)
EDGE = 0.0085, 0.0110
NOSE = 2.0
OVERLAP = 0.0040
FULL = 0.58


@functools.cache
def spec():
    given = tables.read(CATALOG / "sheets.yaml")["lids"]
    return {k: np.array(v, float) / 1000 for k, v in given.items()}


def place(V):
    return (V - eyes.spec()["front"]) * [-1.0, 1.0, 1.0]


def back(P):
    return P * [-1.0, 1.0, 1.0] + eyes.spec()["front"]


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _greater(a, b, k):
    t = np.clip(0.5 + 0.5 * (a - b) / k, 0, 1)
    return b * (1 - t) + a * t + k * t * (1 - t)


@functools.cache
def margins():
    own = spec()
    (start, low), (end, high) = own["inner"][:2], own["outer"][:2]
    t = np.linspace(0, 1, 801)
    line = lambda at: low + (high - low) * at  # noqa: E731
    out = []
    for at, height in (own["upper"], own["lower"]):
        middle = (at - start) / (end - start)
        turn = np.pi * t ** (np.log(0.5) / np.log(middle))
        bow = FULL * np.sin(turn) + (1 - FULL) * np.sin(turn) ** 2
        out.append(np.stack([start + (end - start) * t, line(t) + (height - line(middle)) * bow], axis=1))
    return tuple(out)


def opening(P):
    upper, lower = margins()
    off = cKDTree(np.concatenate([upper, lower])).query(P[:, :2])[0]
    x, y = P[:, 0], P[:, 1]
    within = (x > upper[0, 0]) & (x < upper[-1, 0])
    within &= (y < np.interp(x, *upper.T)) & (y > np.interp(x, *lower.T))
    return np.where(within, off, -off)


def face(P):
    inner, outer = spec()["inner"], spec()["outer"]
    corner = np.minimum(P[:, 0] - inner[0], outer[0] - P[:, 0])
    return _greater(_over_eye(P, OVER_EYE, 4.0, 0.0003), _corners(P) - 0.0005 - 0.35 * np.maximum(corner, 0), 0.0008)


def _over_eye(P, off, steep, bridge):
    (globe, half), (cornea, bend) = eyes.shape()["globe"], eyes.shape()["cornea"]
    r, out = np.hypot(P[:, 0], P[:, 1]), []
    for middle, wide, deep in ((globe[2], half[0] + off, half[2] + off), (cornea[2], bend + off, bend + off)):
        at = np.minimum(r, wide / np.sqrt(1 + (deep / wide / steep) ** 2))
        out.append(middle + deep * np.sqrt(1 - (at / wide) ** 2) - steep * (r - at))
    return _greater(*out, bridge) - eyes.spec()["front"][2]


def _corners(P, axis=2):
    inner, outer = spec()["inner"], spec()["outer"]
    return inner[axis] + (outer[axis] - inner[axis]) * (P[:, 0] - inner[0]) / (outer[0] - inner[0])


def beyond(P):
    return np.maximum(-opening(P), NOSE * (spec()["inner"][0] - P[:, 0]))


class Lids:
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
        even = voxel.smoothed(skin, EVEN / STEP, "nearest").ravel()
        within = opening(P)
        off = np.maximum(-within, 0)
        thick = scipy.interpolate.PchipInterpolator(*np.transpose(THICK))(np.minimum(off, THICK[-1][0]))
        lid = _greater(_over_eye(P, thick, STEEP, 0.0015), _corners(P) + thick / 3, 0.0015)
        upper = lid + (_greater(lid, even, CREASE) - lid) * _smooth((off - UPPER[0]) / (UPPER[1] - UPPER[0]))
        lower = lid + (even - lid) * _smooth((off - LOWER[0]) / (LOWER[1] - LOWER[0]))
        around = lower + (upper - lower) * _smooth(0.5 + (P[:, 1] - _corners(P, 1)) / 0.004)
        around = around + (skin.ravel() - around) * _smooth((beyond(P) - EDGE[0]) / (EDGE[1] - EDGE[0]))
        height = around + (face(P) - around) * _smooth(0.5 + within / 0.0006)
        self.height = functools.partial(on_net, (self.x, self.y), height.reshape(self.net.shape[:2]))

    def _bare(self):
        near = (np.abs(self.seen[:, :2]) < 0.036).all(axis=1) & (np.abs(self.seen[:, 2]) < 0.06)
        faces = self.F[near[self.F].all(axis=1)][:, ::-1]
        tree = meshops.triangle_tree(*meshops.compact(self.seen, faces))
        hits = [tree.ray_cast((*p, 0.05), (0, 0, -1))[0] for p in self.net.reshape(-1, 2).tolist()]
        height = np.array([np.nan if hit is None else hit[2] for hit in hits]).reshape(self.net.shape[:2])
        closed = voxel.lowest(voxel.highest(np.nan_to_num(height, nan=-0.05), 25), 25)
        behind = np.isnan(height) | (height < closed - 0.004)
        label = voxel.labelled(behind[None])[0][0]
        at = label[np.abs(self.x).argmin(), np.abs(self.y).argmin()]
        if not at:
            raise RuntimeError("The source's skin has no opening before the eye")
        off = voxel.distance((label == at)[None])[0] * STEP
        known = np.isfinite(height) & (off > RIM)
        ring = np.argwhere(known & (off < RIM + 0.006))[::7]
        spots, there = self.net[tuple(ring.T)], height[tuple(ring.T)]
        fill = scipy.interpolate.RBFInterpolator(spots, there, kernel="thin_plate_spline", smoothing=1e-9)
        height[~known] = fill(self.net[~known])
        return height

    def skin(self):
        nx, ny = self.net.shape[:2]
        at = np.arange(nx * ny).reshape(nx, ny)
        P = np.c_[self.net.reshape(-1, 2), self.height(self.net).ravel()]
        faces = np.concatenate(_quads(at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]))
        own = beyond(P).reshape(nx, ny) < EDGE[1]
        faces = faces[(voxel.distance(own[None])[0] * STEP < OVERLAP).ravel()[faces].all(axis=1)]
        behind = np.abs(self.seen[:, 2] - self.height(self.seen[:, :2])) < 0.015
        gone = behind & (beyond(self.seen) < EDGE[1])
        F = np.concatenate([self.F[~gone[self.F].any(axis=1)], faces + len(self.V)])
        return np.concatenate([self.V, back(P)]), F


def on_net(axes, values, points):
    at = []
    for k, ticks in enumerate(axes):
        asked = points[..., k]
        low = np.clip(np.searchsorted(ticks, asked, "right") - 1, 0, len(ticks) - 2)
        at.append(low + (asked - ticks[low]) / (ticks[low + 1] - ticks[low]))
    return voxel.interpolated(values, np.stack(at), np.nan)


def _quads(a, b, c, d):
    a, b, c, d = (np.asarray(k).ravel() for k in (a, b, c, d))
    return [np.stack([a, b, c], 1), np.stack([a, c, d], 1)]
