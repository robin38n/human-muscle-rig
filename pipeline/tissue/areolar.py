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
RING, STRIDES = 28, 4


def _pulls():
    return native.compiled("gaps", "pulls")


def _distance(X, faces):
    x = np.ascontiguousarray(X, float)
    if (kernel := _pulls()) is None:
        return touch.distance(touch.FACE, np.concatenate([x[:, None], faces], 1))
    pairs = np.zeros((len(x), 4), np.int64)
    pairs[:, 0] = np.arange(len(x))
    d = np.empty(len(x))
    nothing = np.empty(0)
    kernel(x, pairs, np.ascontiguousarray(faces, float), nothing, nothing, COMES, -1, d, np.empty(0), np.empty(0))
    return d


def _glide():
    return _corner()


def _corner():
    return native.compiled("projection", "glide") if native.projector() is not None else None


def _split():
    return native.compiled("projection", "between") if native.projector() is not None else None


def _facing():
    return native.compiled("projection", "facing") if native.projector() is not None else None


def _within(P, faces, its, X, some, limit):
    triangles = P[faces[its]]
    middle = triangles.mean(1)
    reach = limit + np.linalg.norm(triangles - middle[:, None], axis=2).max()
    tree = cKDTree(middle)
    for begin in range(0, len(some), 256):
        here = some[begin : begin + 256]
        near = tree.query_ball_point(X[here], np.nextafter(reach, np.inf))
        at = np.repeat(here, list(map(len, near)))
        if not len(at):
            continue
        ids = its[np.concatenate(near).astype(np.int64)]
        yield at, ids


def _nearest(P, faces, its, X, out, some, far, cosine, face, limit=FAR):
    for at, ids in _within(P, faces, its, X, some, limit):
        way = meshops.on_triangles(X[at], P[faces[ids]]) - X[at]
        d = np.linalg.norm(way, axis=1)
        order = np.lexsort((ids, d, at))
        take = order[np.r_[True, np.diff(at[order]) != 0]]
        along = np.einsum("ij,ij->i", way[take], out[at[take]]) / np.maximum(d[take], 1e-12)
        good = d[take] < limit
        take = take[good]
        far[at[take]], cosine[at[take]], face[at[take]] = d[take], along[good], ids[take]


def nearest(P, faces, its, X, limit):
    X = np.ascontiguousarray(X, np.float64)
    some = np.arange(len(X), dtype=np.int64)
    d, cosine = np.full(len(X), limit, np.float64), np.empty(len(X))
    face, out = np.full(len(X), -1, np.int64), np.zeros_like(X)
    if not len(its) or not len(X):
        return d, face
    if (find := _facing()) is None:
        _nearest(P, faces, its, X, out, some, d, cosine, face, limit)
    else:
        boxes = np.empty((2 * len(its), 6))
        find(P, faces, its, len(its), boxes, X, out, some, len(some), limit, d, cosine, face)
    return d, face


def _at_seam(on, P, points, out, distance, face, cosine):
    row, col = np.nonzero(distance < on.reach[points])
    triangles = on.faces[face[row, col]]
    shared = (on.tied[triangles] == on.body[points[col], None, None]).any(axis=(1, 2))
    if not shared.any():
        return
    row, col, triangles = row[shared], col[shared], triangles[shared]
    reach = np.minimum(on.reach[points[col]], on.reach[triangles].min(axis=1))
    a, b, c = np.moveaxis(P[triangles], 1, 0)
    normal = np.cross(b - a, c - a)
    length = np.linalg.norm(normal, axis=1)
    valid = (reach > distance[row, col]) & (length > 0)
    row, col = row[valid], col[valid]
    opposed = -np.einsum("ni,ni->n", normal[valid], out[col]) / length[valid]
    blend = distance[row, col] / reach[valid]
    cosine[row, col] = opposed + blend * (cosine[row, col] - opposed)


def _rivals(P, faces, its, X, test, face, far, other, weight):
    for at, ids in _within(P, faces, its, X, test, FAR):
        different = ~(faces[ids, :, None] == faces[face[at], None, :]).any((1, 2))
        ids, at = ids[different], at[different]
        if not len(at):
            continue
        x, d = X[at], far[at]
        a = meshops.on_triangles(x, P[faces[face[at]]])
        b = meshops.on_triangles(x, P[faces[ids]])
        delta, gap = b - x, a - b
        square = np.einsum("ni,ni->n", delta, delta)
        span = np.einsum("ni,ni->n", gap, gap)
        ok = (span > np.finfo(float).eps * d * d) & (square < FAR * FAR)
        at, ids, d, square, span = (q[ok] for q in (at, ids, d, square, span))
        if not len(at):
            continue
        fraction = 1 - np.maximum(4 * np.abs(square - d * d) / span, (np.sqrt(square) - d) / (FAR - d))
        order = np.lexsort((ids, -fraction, at))
        take = order[np.r_[True, np.diff(at[order]) != 0]]
        take = take[fraction[take] > 0]
        other[at[take]], weight[at[take]] = ids[take], fraction[take]


def _shadows(P, faces, trees, X, out, far, cosine, face):
    blocked = face >= 0
    second, share = np.full_like(face, -1), np.empty_like(far)
    find = native.compiled("projection", "rival") if _facing() else None
    for row, (its, boxes) in trees.items():
        test = np.flatnonzero(blocked[row])
        if not len(test):
            continue
        if find is not None:
            find(P, faces, its, boxes, X, test, face[row], far[row], FAR, second[row], share[row])
        else:
            _rivals(P, faces, its, X, test, face[row], far[row], second[row], share[row])
    ratio = np.zeros_like(far)
    native.compiled("projection", "share_pull")(P, faces, X, out, second, share, ASIDE, cosine, ratio)
    return second, ratio


def _shares(d, cosine, surface):
    order = d.argsort(axis=0, kind="stable")
    weight = np.zeros_like(d, dtype=float)
    native.compiled("projection", "exposure")(*surface, d, cosine, order, d.shape[1], FAR, ASIDE, weight)
    return (order, np.arange(d.shape[1])), weight


@dataclass
class Pull:
    pairs: np.ndarray
    faces: np.ndarray
    size: np.ndarray
    least: np.ndarray

    def pressed(self, P, stiffness=True):
        m = len(self.pairs)
        g, H = np.zeros((m, 4, 3)), np.zeros((m, 12, 12)) if stiffness else None
        if (kernel := _pulls()) is not None:
            e = np.empty(m)
            kernel(
                np.ascontiguousarray(P, float),
                np.ascontiguousarray(self.pairs, np.int64),
                np.ascontiguousarray(self.faces, float),
                np.ascontiguousarray(self.size, float),
                np.ascontiguousarray(self.least, float),
                COMES,
                int(stiffness),
                e,
                g,
                H if stiffness else np.empty(1),
            )
            return float(e.sum()), g, H
        x = np.concatenate([P[self.pairs[:, :1]], self.faces], axis=1)
        d = touch.distance(touch.FACE, x) if m else np.zeros(0)
        off = np.maximum(d - self.least, 0.0)
        energy = float((self.size * np.where(off < COMES, off**2 / (2 * COMES), off - COMES / 2)).sum())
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


def _neighbours(F):
    edge, pairs = meshops.adjacent(F)
    across = np.full(F.shape, -1, np.int64)
    corners = np.zeros(F.shape, np.int64)
    others = F[pairs].sum(2) - edge.sum(1)[:, None]
    for j in (0, 1):
        faces = pairs[:, j]
        at = faces, (F[faces] == others[:, j, None]).argmax(1)
        across[at] = pairs[:, 1 - j]
        corners[at] = others[:, 1 - j]
    return across, corners


def _inward(x, a, b, apex):
    edge, high = b - a, apex - a
    along = np.einsum("...i,...i->...", edge, high) / np.maximum(np.einsum("...i,...i->...", edge, edge), 1e-100)
    high -= edge * along[..., None]
    return np.einsum("...i,...i->...", x - a, high) / np.maximum(np.linalg.norm(high, axis=-1), 1e-100)


class Areolar:
    def __init__(self, on, V, muscles, bodies, free):
        self.on, body = on, on.body[on.faces[:, 0]]
        self.bodies = {}
        for k in bodies:
            its = np.flatnonzero(body == k)
            if len(its):
                self.bodies[k] = its[native.beside(V[on.faces[its]].mean(1))]
        self.across, self.corners = _neighbours(on.faces)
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
        gap = np.full((len(self.points), int(on.body.max(initial=0)) + 1), FAR)
        which, face, _ = self._before(V, gap)
        least = np.full(len(self.points), np.inf)
        np.minimum.at(least, which, gap[which, body[face]])
        near = least < NEAR
        self.points, self.least, self.gap = self.points[near], least[near], gap[near]
        self.pulls = np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)

    def _corners(self, P, points, face, other, weight, end):
        faces, total = self.on.faces, 0
        for start in range(0, len(face), 512):
            at = slice(start, start + 512)
            x, first, nearby = P[points[at]], faces[face[at]], self.ring[face[at]]
            same = (faces[nearby, :, None] == first[:, None, None, :]).any(axis=-1)
            row, col = np.nonzero((same.sum(axis=2) >= 1) & (nearby != face[at, None]))
            if not len(row):
                end[at] = total
                continue
            here = meshops.on_triangles(x, P[first])
            q = meshops.on_triangles(x[row], P[faces[nearby[row, col]]])
            d = ((here - x) ** 2).sum(axis=1)[row]
            span = ((here[row] - q) ** 2).sum(axis=1)
            diff = 4 * np.abs(((q - x[row]) ** 2).sum(axis=1) - d)
            take = np.flatnonzero((span > diff) & (span > np.finfo(float).eps * d))
            end[at] = total + np.cumsum(np.bincount(row[take], minlength=len(nearby)))
            to = slice(total, total + len(take))
            other[to] = nearby[row[take], col[take]]
            weight[to] = 1 - diff[take] / span[take]
            total += len(take)

    def _around(self, P, points, face, steps=0, move=None):
        size = len(face) * self.ring.shape[1]
        other, weight, end = np.empty(size, np.int64), np.empty(size), np.empty(len(face), np.int64)
        if kernel := move or _corner():
            kernel(
                np.ascontiguousarray(P, float),
                self.on.faces,
                self.ring,
                np.ascontiguousarray(points, np.int64),
                len(face),
                self.ring.shape[1],
                steps,
                np.ascontiguousarray(face, np.int64),
                other,
                weight,
                end,
            )
        else:
            self._corners(P, points, face, other, weight, end)
        count = end[-1] if len(face) else 0
        row = np.searchsorted(end, np.arange(count), side="right")
        return row, other[:count], weight[:count]

    def _together(self, P, points, face, row, adjacent, fraction):
        native.compiled("projection", "together")(
            np.ascontiguousarray(P, float),
            self.on.faces,
            np.ascontiguousarray(points, np.int64),
            np.ascontiguousarray(face, np.int64),
            np.ascontiguousarray(row, np.int64),
            adjacent,
            fraction,
            len(face),
            len(row),
        )

    def _between(self, P, points, face, around=None):
        source = np.array(face, np.int64, copy=True, order="C")
        portions = np.zeros((len(face), 3))
        if (split := _split()) is not None:
            split(
                np.ascontiguousarray(P, float),
                self.on.faces,
                self.across,
                self.corners,
                np.ascontiguousarray(points, np.int64),
                source,
                len(face),
                portions,
            )
        else:
            i, j, fraction, other = self._overlap(P, points, source)
            portions[i, j] = fraction
            again = np.flatnonzero((other >= 0) & ~portions.any(1))
            if len(again):
                source[again] = other[again]
                i, j, fraction, _ = self._overlap(P, points[again], source[again])
                portions[again[i], j] = fraction
        more, extra, weight = self._around(P, points, face) if around is None else around
        if len(more):
            agree = (self.across[source[more]] == extra[:, None]) & (portions[more] > 0)
            added, slot = np.nonzero(agree)
            np.maximum.at(portions, (more[added], slot), weight[added])
            uncounted = ~agree.any(axis=1)
            more, extra, weight = more[uncounted], extra[uncounted], weight[uncounted]
        i, j = np.nonzero(portions)
        fraction, adjacent = portions[i, j], self.across[source[i], j]
        origin = source[i]
        if len(more):
            i = np.concatenate((i, more))
            fraction = np.concatenate((fraction, weight))
            adjacent = np.concatenate((adjacent, extra))
            origin = np.concatenate((origin, face[more]))
        if not len(i):
            return None
        if (bare := self.on.all_bare()) is not None:
            keep = ~bare[adjacent] & ~bare[origin]
            if not keep.any():
                return None
            i, adjacent, fraction = i[keep], adjacent[keep], fraction[keep]
        self._together(P, points, face, i, adjacent, fraction)
        seen = fraction > 0
        if not seen.all():
            i, adjacent, fraction = i[seen], adjacent[seen], fraction[seen]
        keep = 1 / (1 + np.bincount(i, fraction, minlength=len(points)))
        return i, adjacent, fraction * keep[i], keep

    def _overlap(self, P, points, face):
        F = self.on.faces[face]
        x = P[points, None]
        a, b = P[np.roll(F, -1, axis=1)], P[np.roll(F, 1, axis=1)]
        other = self.across[face]
        apex, edge = P[self.corners[face]], b - a
        left, right = _inward(x, a, b, P[F]), _inward(x, a, b, apex)
        at = np.einsum("...i,...i->...", x - a, edge)
        along = (at > 0) & (at < np.einsum("...i,...i->...", edge, edge)) & (other >= 0)
        edge = along & (left <= 0) & (right <= 0)
        twin = np.where(edge.any(1), other[np.arange(len(points)), edge.argmax(1)], -1)
        some = (left > 0) & (right > 0) & along
        i, j = np.nonzero(some)
        m, n, tip = a[i, j], b[i, j], apex[i, j]
        distance = np.minimum(_inward(x[i, 0], m, tip, n), _inward(x[i, 0], n, tip, m))
        inside = np.minimum(left[i, (j + 1) % 3], left[i, (j + 2) % 3])
        fraction = np.minimum(right[i, j], np.minimum(inside, distance)) / left[i, j]
        X = x[i, 0]
        step = n - m

        def dot(u, v):
            return np.einsum("ij,ij->i", u, v)

        foot = (X - m) - step * (at[i, j] / dot(step, step))[:, None]
        one = meshops.on_triangles(X, P[F[i]]) - X
        two = meshops.on_triangles(X, P[self.on.faces[other[i, j]]]) - X
        d, q, r = dot(foot, foot), dot(one, one), dot(two, two)
        gap = d - np.maximum(q, r)
        near = gap > np.finfo(float).eps * d
        fraction[near] = np.maximum(fraction[near], 1 - np.abs(q[near] - r[near]) / gap[near])
        good = fraction > 0
        return i[good], j[good], fraction[good], twin

    def _before(self, P, gap=None):
        P, faces, m = np.ascontiguousarray(P, float), self.on.faces, len(self.points)
        X = P[self.points]
        eligible = np.ones((int(self.on.body.max(initial=0)) + 2, m), bool)
        column = np.arange(m)
        eligible[self.on.body[self.points], column] = False
        eligible[self.on.tied[self.points], column[:, None]] = False
        across = np.cross(*(P[self.muscles[:, k]] - P[self.muscles[:, 0]] for k in (1, 2)))
        out = np.stack([np.bincount(self.muscles.ravel(), np.repeat(across[:, i], 3), len(P)) for i in range(3)], 1)
        out = out[self.points] / 6
        area = np.linalg.norm(out, axis=1)
        out /= np.maximum(area, 1e-300)[:, None]
        shape = len(self.bodies), m
        far, cosine, face = np.full(shape, np.inf), np.zeros(shape), np.full(shape, -1, np.int64)
        bare, find = self.on.all_bare(), _facing()
        trees = {}
        for row, (number, its) in enumerate(self.bodies.items()):
            its = its if bare is None else its[~bare[its]]
            if not len(its):
                continue
            some = np.flatnonzero(eligible[number])
            boxes = np.empty((2 * len(its), 6))
            trees[row] = its, boxes
            if find is not None:
                find(
                    P,
                    faces,
                    its,
                    len(its),
                    boxes,
                    X,
                    out,
                    some,
                    len(some),
                    FAR,
                    far[row],
                    cosine[row],
                    face[row],
                )
            else:
                _nearest(P, faces, its, X, out, some, far[row], cosine[row], face[row])
        row, where = np.nonzero(face >= 0)
        if gap is not None:
            triangles = faces[face[row, where]]
            gap[where, self.on.body[triangles[:, 0]]] = _distance(X[where], P[triangles])
        if (over := self._between(P, self.points[where], face[row, where])) is not None:
            i, extra, share, keep = over
            x = X[where[i]]
            q = meshops.on_triangles(x, P[faces[extra]]) - x
            co = (q * out[where[i]]).sum(1) / np.maximum(np.linalg.norm(q, axis=1), 1e-12)
            cosine[row, where] = cosine[row, where] * keep + np.bincount(i, share * co, minlength=len(where))
        second, ratio = _shadows(P, faces, trees, X, out, far, cosine, face)
        _at_seam(self.on, P, self.points, out, far, face, cosine)
        at, weight = _shares(far, cosine, (P, faces, X, face))
        row, which = np.nonzero(weight > 0)
        ids = at[0][row, which], which
        portion = ratio[ids]
        value = PULL * area[which] * weight[row, which]
        extra = portion > 0
        main = portion < 1
        return (
            np.concatenate([which[main], which[extra]]),
            np.concatenate([face[ids][main], second[ids][extra]]),
            np.concatenate([value[main] * (1 - portion[main]), value[extra] * portion[extra]]),
        )

    def look(self, P, share=1.0):
        which, face, force = self._before(P)
        if share < 1:
            which, face, force = self.mixed((which, face, force), self.pulls, share)
        self.pulls = which, face, force

    def mixed(self, new, old, share):
        which, face = (np.concatenate([a, b]) for a, b in zip(new[:2], old[:2]))
        force = np.concatenate([share * new[2], (1 - share) * old[2]])
        _, first, same = np.unique(which * len(self.on.faces) + face, return_index=True, return_inverse=True)
        return which[first], face[first], np.bincount(same.ravel(), force)

    def glide(self, P):
        (which, face, force), faces = self.pulls, self.on.faces
        points = self.points[which]
        around = None
        if (
            P.dtype == np.float64
            and P.shape == (len(self.on.body), 3)
            and face.dtype == np.int64
            and face.flags.c_contiguous
            and face.flags.writeable
            and (move := _glide()) is not None
        ):
            around = self._around(P, points, face, STRIDES, move)
        else:
            self._across(P, points, face, faces)
        own = np.repeat(points[:, None], 4, axis=1)
        body = self.on.body[faces[face, 0]]
        least = np.maximum(self.least[which], self.gap[which, body])
        triangles = P[faces[face]]
        if (over := self._between(P, points, face, around)) is None:
            return Pull(own, triangles, force, least)
        i, extra, share, keep = over
        other, x = P[faces[extra]], P[points[i]]
        a, b = _distance(x, triangles[i]), _distance(x, other)
        return Pull(
            np.concatenate([own, own[i]]),
            np.concatenate([triangles, other]),
            np.concatenate([force * keep, force[i] * share]),
            np.concatenate([least, (least[i] - a) + b]),
        )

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
