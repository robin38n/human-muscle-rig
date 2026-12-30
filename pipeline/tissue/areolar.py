from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .. import meshops, native
from . import touch

PULL = 255.0
NEAR = 0.0025
COMES = 0.001
FAR = 0.012
ASIDE = 0.3, 0.6
SLIGHT = 0.01
LOOK, RING, STRIDES = 6, 28, 4


def _glide():
    if native.projector() is None:
        return None
    ids, count = native.WHOLES, native.WHOLE
    return native.compiled("projection", "glide", native.REALS, ids, ids, ids, count, count, count, ids)


@dataclass
class Pull:
    pairs: np.ndarray
    faces: np.ndarray
    size: np.ndarray
    least: np.ndarray

    def pressed(self, P, stiffness=True):
        x, m = np.concatenate([P[self.pairs[:, :1]], self.faces], axis=1), len(self.pairs)
        d = touch.distance(touch.FACE, x) if m else np.zeros(0)
        off = np.maximum(d - self.least, 0.0)
        energy = float((self.size * np.where(off < COMES, off**2 / (2 * COMES), off - COMES / 2)).sum())
        g, H = np.zeros((m, 4, 3)), np.zeros((m, 12, 12)) if stiffness else None
        if len(on := np.flatnonzero(off > 0)):
            x, d, size = x[on], d[on], self.size[on]
            first, second = np.minimum(off[on] / COMES, 1.0), (off[on] < COMES) / COMES
            _, G, K = touch.squared(touch.FACE, x)
            B1, B2 = size * first / (2 * d), size * (second - first / d) / (4 * d**2)
            own = touch.LED[:, :3]
            G = G @ own
            g[on, 0] = B1[:, None] * G
            if stiffness:
                H[on, :3, :3] = B2[:, None, None] * G[:, :, None] * G[:, None] + B1[:, None, None] * (own.T @ K @ own)
        return energy, g, H

    def part(self, goes, number):
        own = goes[self.pairs[:, 0]]
        if not own.any():
            return None
        its = {k: getattr(self, k)[own] for k in ("faces", "size", "least")}
        return Pull(np.ascontiguousarray(number[self.pairs[own]]), **its)


class Areolar:
    def __init__(self, on, V, muscles, bodies, free):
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
        far, size, _ = self._before(V)
        near = (far < NEAR) & (size > 0)
        self.points, self.least = self.points[near], far[near]
        self.pulls = np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)

    def _before(self, P):
        faces, m = self.on.faces, len(self.points)
        X, own, tied = P[self.points], self.on.body[self.points], self.on.tied[self.points]
        across = np.cross(*(P[self.muscles[:, k]] - P[self.muscles[:, 0]] for k in (1, 2)))
        out = np.stack([np.bincount(self.muscles.ravel(), np.repeat(across[:, i], 3), len(P)) for i in range(3)], 1)
        out = out[self.points] / 6
        area = np.linalg.norm(out, axis=1)
        out /= np.maximum(area, 1e-300)[:, None]
        far, cosine, face = np.full(m, np.inf), np.zeros(m), np.full(m, -1)
        bare = self.on.all_bare()
        for number, its in self.bodies.items():
            its = its if bare is None else its[~bare[its]]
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
            good = good[np.argsort(-d[good], kind="stable")]
            best = np.full(m, -1)
            best[at[good]] = good
            better = np.flatnonzero(best >= 0)
            better = better[d[best[better]] < far[better]]
            take = best[better]
            far[better], cosine[better], face[better] = d[take], along[take], its[which[take]]
        aside = np.clip((cosine - ASIDE[0]) / (ASIDE[1] - ASIDE[0]), 0, 1)
        near = np.clip((FAR - np.minimum(far, FAR)) / (FAR / 4), 0, 1)
        return far, PULL * area * cosine * aside * near, face

    def look(self, P, share=1.0):
        _, force, face = self._before(P)
        which = np.flatnonzero(force > 0)
        face, force = face[which], force[which]
        if share < 1:
            which, face = np.concatenate([which, self.pulls[0]]), np.concatenate([face, self.pulls[1]])
            force = np.concatenate([share * force, (1 - share) * self.pulls[2]])
            _, first, same = np.unique(which * len(self.on.faces) + face, return_index=True, return_inverse=True)
            force = np.bincount(same.ravel(), force)
            left = force > SLIGHT * force.max(initial=0)
            which, face, force = which[first][left], face[first][left], force[left]
        self.pulls = which, face, force

    def glide(self, P):
        (which, face, force), faces = self.pulls, self.on.faces
        points = self.points[which]
        if (
            P.dtype == np.float64
            and P.shape == (len(self.on.body), 3)
            and face.dtype == np.int64
            and face.flags.c_contiguous
            and face.flags.writeable
            and (move := _glide()) is not None
        ):
            move(np.ascontiguousarray(P), faces, self.ring, points, len(points), self.ring.shape[1], STRIDES, face)
        else:
            self._across(P, points, face, faces)
        own = np.repeat(points[:, None], 4, axis=1)
        return Pull(own, P[faces[face]], force, self.least[which])

    def _across(self, P, points, face, faces):
        moving = np.arange(len(points))
        for _ in range(STRIDES):
            if not len(moving):
                break
            current = face[moving]
            round_ = self.ring[current]
            at = np.repeat(P[points[moving]], RING, axis=0)
            d = np.linalg.norm(meshops.on_triangles(at, P[faces[round_.ravel()]]) - at, axis=1).reshape(-1, RING)
            here = np.where(round_ == current[:, None], d, np.inf).min(1)
            best = d.argmin(1)
            nearer = np.flatnonzero(d[np.arange(len(moving)), best] < here - 1e-9)
            moving = moving[nearer]
            face[moving] = round_[nearer, best[nearer]]
