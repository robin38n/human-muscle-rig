"""What lies between neighbours: areolar tissue that lets them glide on each other and leaves no hollow (ADR 63).

By contact alone two muscles part as if there were air between them: with the knee at 40 degrees 317 cm2 of their
surface had come more than 4 mm off what they lie on at rest. In a body loose tissue and fat are there, and the pressure
in them is a little lower than outside, so that what parts is pressed together. Here each point of a muscle with a
neighbour at rest is drawn by that pressure, times the surface it has that way, straight towards the nearest place of
whatever lies before it now. That place goes along as the two glide, so nothing holds them against it, and the pull does
not grow with the gap: a taut tendon still stands off, as over the bent knee.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .. import meshops
from . import law, touch

# Pa by which the pressure between neighbours is lower than outside: 2.6 cm of water, as measured under the skin of 38
# healthy arms (Bates 1992, International Journal of Microcirculation 11: 359-373) and taken to hold between muscles too
PULL = 255.0
NEAR = 0.0025  # metres at rest up to which a surface is a neighbour's
COMES = 0.001  # metres of parting over which the pull comes in
FAR = 0.040  # metres up to which something is looked for before a point; the pull fades over the last quarter of them
ASIDE = 0.3, 0.6  # cosine between the way there and the outward normal, for no pull and for all of it
LOOK, RING, STRIDES = 6, 28, 4  # faces looked at of each body, and round the last one, and how often in one step


@dataclass
class Pull:
    """The points that are drawn, each with the face that it is drawn to (System._layers)."""

    pairs: np.ndarray  # (m, 4) a point and the three of the face
    size: np.ndarray  # (m,) N
    least: np.ndarray  # (m,) metres to its neighbour at rest: from there on it is drawn

    def pressed(self, P, stiffness=True):
        """(energy, forces (m, 4, 3), stiffness (m, 12, 12) without negative eigenvalues) with the points at P."""
        x, m = P[self.pairs], len(self.pairs)
        d = touch.distance(touch.FACE, x) if m else np.zeros(0)
        off = np.maximum(d - self.least, 0.0)
        energy = float((self.size * np.where(off < COMES, off**2 / (2 * COMES), off - COMES / 2)).sum())
        g, H = np.zeros((m, 4, 3)), np.zeros((m, 12, 12)) if stiffness else None
        if len(on := np.flatnonzero(off > 0)):
            x, d, size = x[on], d[on], self.size[on]
            first, second = np.minimum(off[on] / COMES, 1.0), (off[on] < COMES) / COMES
            _, G, K = touch.squared(touch.FACE, x)
            B1, B2 = size * first / (2 * d), size * (second - first / d) / (4 * d**2)
            g[on] = ((B1[:, None] * G) @ touch.LED).reshape(-1, 4, 3)
            if stiffness:
                K = law.positive(B2[:, None, None] * G[:, :, None] * G[:, None] + B1[:, None, None] * K)
                H[on] = touch.LED.T @ K @ touch.LED
        return energy, g, H

    def part(self, goes, number):
        """That of the pairs with a point that `goes` (p,), by the new `number` (p,) of each point."""
        own = goes[self.pairs].any(1)
        if not own.any():
            return None
        return replace(self, pairs=np.ascontiguousarray(number[self.pairs[own]]), size=self.size[own],
                       least=self.least[own])  # fmt: skip


class Areolar:
    """Which points of the muscles have a neighbour, and what lies before each of them now."""

    def __init__(self, on, V, muscles, bodies, free):
        """`on`: the surfaces (touch.Surfaces) with the points V at rest, the `muscles` those of the first so many
        bodies; `bodies`: the numbers of all that count as neighbours; `free` (p,): the points that may be drawn."""
        self.on, body = on, on.body[on.faces[:, 0]]
        self.bodies = {k: np.flatnonzero(body == k) for k in bodies}
        self.muscles = on.faces[body < muscles]
        n = len(on.faces)
        of = sparse.csr_matrix((np.ones(3 * n), (np.repeat(np.arange(n), 3), on.faces.ravel())), shape=(n, len(V)))
        beside = (of @ of.T).tocsr()
        beside.sort_indices()
        row, place = np.repeat(np.arange(n), np.diff(beside.indptr)), np.arange(beside.nnz)
        place -= beside.indptr[row]
        some = place < RING
        self.ring = np.repeat(np.arange(n)[:, None], RING, axis=1)
        self.ring[row[some], place[some]] = beside.indices[some]
        self.points = np.flatnonzero(free & (on.body < muscles))
        self.face = np.full(len(self.points), -1)
        far, size = self._before(V)
        near = (far < NEAR) & (size > 0)
        self.points, self.least, self.face = self.points[near], far[near], self.face[near]
        self.size = np.zeros(len(self.points))

    def _before(self, P):
        """(metres (m,) to the nearest face that lies before each point, inf for none; the force (m,) that it is drawn
        there with): which one it is goes into `face`."""
        faces, m = self.on.faces, len(self.points)
        X, own, tied = P[self.points], self.on.body[self.points], self.on.tied[self.points]
        across = np.cross(*(P[self.muscles[:, k]] - P[self.muscles[:, 0]] for k in (1, 2)))
        out = np.stack([np.bincount(self.muscles.ravel(), np.repeat(across[:, i], 3), len(P)) for i in range(3)], 1)
        out = out[self.points] / 6  # a third of each face round it
        area = np.linalg.norm(out, axis=1)
        out /= np.maximum(area, 1e-300)[:, None]
        far, cosine, self.face = np.full(m, np.inf), np.zeros(m), np.full(m, -1)
        for number, its in self.bodies.items():
            its = its if self.on.bare is None else its[~self.on.bare[its]]
            if not len(its):
                continue
            T = P[faces[its]]
            middle, low, high = T.mean(1), T.min((0, 1)) - FAR, T.max((0, 1)) + FAR
            some = np.flatnonzero((own != number) & ((X > low) & (X < high)).all(1) & (tied != number).all(1))
            if not len(some):
                continue
            count, reach = min(LOOK, len(its)), FAR + np.linalg.norm(T - middle[:, None], axis=2).max()
            gap, which = cKDTree(middle).query(X[some], k=count, distance_upper_bound=reach)
            row, column = np.nonzero(np.isfinite(gap.reshape(len(some), count)))
            at, which = some[row], which.reshape(len(some), count)[row, column]
            way = meshops.on_triangles(X[at], T[which]) - X[at]
            d = np.linalg.norm(way, axis=1)
            along = np.einsum("ij,ij->i", way, out[at]) / np.maximum(d, 1e-12)
            good = np.flatnonzero((along > ASIDE[0]) & (d < FAR))
            good = good[np.argsort(-d[good], kind="stable")]  # of several the nearest is written last
            best = np.full(m, -1)
            best[at[good]] = good
            better = np.flatnonzero(best >= 0)
            better = better[d[best[better]] < far[better]]
            take = best[better]
            far[better], cosine[better], self.face[better] = d[take], along[take], its[which[take]]
        aside = np.clip((cosine - ASIDE[0]) / (ASIDE[1] - ASIDE[0]), 0, 1)
        near = np.clip((FAR - np.minimum(far, FAR)) / (FAR / 4), 0, 1)
        return far, PULL * area * cosine * aside * near

    def look(self, P):
        """Finds what lies before each point anew."""
        _, self.size = self._before(P)

    def glide(self, P):
        """The Pull with the points at P: the nearest place on the same surface, face by face from the last one."""
        some, faces = np.flatnonzero(self.size > 0), self.on.faces
        for _ in range(STRIDES if len(some) else 0):
            round_ = self.ring[self.face[some]]
            at = np.repeat(P[self.points[some]], RING, axis=0)
            d = np.linalg.norm(meshops.on_triangles(at, P[faces[round_.ravel()]]) - at, axis=1).reshape(-1, RING)
            here = np.where(round_ == self.face[some][:, None], d, np.inf).min(1)
            best = d.argmin(1)
            nearer = np.flatnonzero(d[np.arange(len(some)), best] < here - 1e-9)
            if not len(nearer):
                break
            self.face[some[nearer]] = round_[nearer, best[nearer]]
        own = self.points[some]
        pairs = np.concatenate([own[:, None], faces[self.face[some]]], axis=1)
        return Pull(np.ascontiguousarray(pairs), self.size[some], self.least[some])
