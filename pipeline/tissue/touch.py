"""What keeps surfaces apart: the barrier between a point and a face and between two edges, and how far a step may go
before any of them would meet (ADR 64).

A pair is four points: one and the three of a face (kind 0, FACE), or the two of either edge (kind 1, EDGE). Its
energy is weight * b(d / reach) with b(z) = -(1 - z)^2 ln z below 1, which grows without bound as the distance d goes
to 0; that of nearly parallel edges is taken down smoothly, as their nearest places jump. `safe_step` bounds the whole
way of a step.
"""

import ctypes
import functools
from dataclasses import dataclass

import numpy as np

from .. import native, parallel
from . import law

FACE, EDGE = 0, 1
TIES = 8  # bodies a point may be joined to
SIDES = np.array([[0, 1], [1, 2], [2, 0]])  # of a face
PARALLEL = 1e-3  # squared sine of the angle below which edges count as nearly parallel
SLACK = 0.2  # share of its distance that a pair keeps in one step
RUN = 4096  # pairs a thread works out at once
PAD = 0.0005  # metres on every side by which `about` looks further than it is asked

# the cases of either kind by which places are nearest: (form, u, v, w), each a difference of two of the four points.
# Form 0: two points w apart; 1: a point w from the start of an edge u; 2: w between two edges u and v, or from a corner
# of the face u, v to the point
NONE = (0, 0)
CASES = (
    ((0, NONE, NONE, (0, 1)), (0, NONE, NONE, (0, 2)), (0, NONE, NONE, (0, 3)), (1, (2, 1), NONE, (0, 1)),
     (1, (3, 2), NONE, (0, 2)), (1, (1, 3), NONE, (0, 3)), (2, (2, 1), (3, 1), (0, 1))),
    ((0, NONE, NONE, (0, 2)), (0, NONE, NONE, (0, 3)), (0, NONE, NONE, (1, 2)), (0, NONE, NONE, (1, 3)),
     (1, (3, 2), NONE, (0, 2)), (1, (3, 2), NONE, (1, 2)), (1, (1, 0), NONE, (2, 0)), (1, (1, 0), NONE, (3, 0)),
     (2, (1, 0), (3, 2), (2, 0))),
)  # fmt: skip


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def case(kind, x):
    """Which of CASES the nearest places of each pair are, for points x (n, 4, 3)."""
    if kind == FACE:
        u, v = x[:, 2] - x[:, 1], x[:, 3] - x[:, 1]
        d1, d3, d5 = (_dot(u, x[:, 0] - x[:, k]) for k in (1, 2, 3))
        d2, d4, d6 = (_dot(v, x[:, 0] - x[:, k]) for k in (1, 2, 3))
        vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
        return np.select(
            [(d1 <= 0) & (d2 <= 0), (d3 >= 0) & (d4 <= d3), (d6 >= 0) & (d5 <= d6), (vc <= 0) & (d1 >= 0) & (d3 <= 0),
             (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), (vb <= 0) & (d2 >= 0) & (d6 <= 0)],
            range(6), 6)  # fmt: skip
    u, v, w = x[:, 1] - x[:, 0], x[:, 3] - x[:, 2], x[:, 0] - x[:, 2]
    a, e, f, c, b = _dot(u, u), _dot(v, v), _dot(v, w), _dot(u, w), _dot(u, v)
    across = a * e - b * b
    apart = across > 1e-12 * a * e
    s = np.where(apart, np.clip((b * f - c * e) / np.where(apart, across, 1), 0, 1), 0)
    t = (b * s + f) / e
    s = np.where(t < 0, np.clip(-c / a, 0, 1), np.where(t > 1, np.clip((b - c) / a, 0, 1), s))
    of = lambda q: np.where(q <= 0, 0, np.where(q >= 1, 1, 2))  # noqa: E731
    s, t = of(s), of(t)
    return np.select([(s < 2) & (t < 2), s < 2, t < 2], [2 * s + t, 4 + s, 6 + t], 8)


def _squared(form, u, v, w):
    """The squared distance of a form, its derivatives by (u, v, w): (n,), (n, 9), (n, 9, 9)."""
    n, one = len(w), np.eye(3)
    g, H = np.zeros((n, 3, 3)), np.zeros((n, 3, 3, 3, 3))  # H by (vector, component, vector, component)
    if form == 0:
        g[:, 2], H[:, 2, :, 2, :] = 2 * w, 2 * one
        return _dot(w, w), g.reshape(n, 9), H.reshape(n, 9, 9)
    outer = lambda a, b: a[:, :, None] * b[:, None, :]  # noqa: E731
    if form == 1:
        m, p = _dot(u, u)[:, None], (_dot(u, w) / _dot(u, u))[:, None]
        g[:, 2], g[:, 0] = 2 * (w - p * u), 2 * p * (p * u - w)
        m, p = m[:, :, None], p[:, :, None]
        H[:, 2, :, 2, :] = 2 * one - 2 / m * outer(u, u)
        H[:, 2, :, 0, :] = -2 * (outer(u, w - 2 * p[:, 0] * u) / m + p * one)
        H[:, 0, :, 2, :] = np.swapaxes(H[:, 2, :, 0, :], 1, 2)
        H[:, 0, :, 0, :] = (-2 * outer(w, w) + 4 * p * (outer(w, u) + outer(u, w)) - 8 * p**2 * outer(u, u)) / m
        H[:, 0, :, 0, :] += 2 * p**2 * one
        return _dot(w, w) - _dot(u, w) ** 2 / _dot(u, u), g.reshape(n, 9), H.reshape(n, 9, 9)
    normal = np.cross(u, v)
    m, dm, twice = _spread(u, v)
    ds = np.concatenate([np.cross(v, w), np.cross(w, u), normal], axis=1)
    dm = np.concatenate([dm, np.zeros((n, 3))], axis=1)
    p = _dot(w, normal) / m
    g = 2 * p[:, None] * ds - (p**2)[:, None] * dm
    m, p = m[:, None, None], p[:, None, None]
    H = 2 / m * (outer(ds, ds) - p * (outer(ds, dm) + outer(dm, ds)) + p**2 * outer(dm, dm))
    H[:, :6, :6] -= p**2 * twice
    for b, third in enumerate((w, u, v)):
        X = np.einsum("jkl,nl->njk", law.EPSILON, third)
        row, column = slice(3 * b, 3 * b + 3), slice(3 * ((b + 1) % 3), 3 * ((b + 1) % 3) + 3)
        H[:, row, column] += 2 * p * X
        H[:, column, row] += 2 * p * np.swapaxes(X, 1, 2)
    return (_dot(w, normal) ** 2) / m[:, 0, 0], g, H


def _spread(u, v):
    """|u x v|^2 and its derivatives by (u, v)."""
    uu, vv, uv, one = _dot(u, u)[:, None], _dot(v, v)[:, None], _dot(u, v)[:, None], np.eye(3)
    outer = lambda a, b: a[:, :, None] * b[:, None, :]  # noqa: E731
    g = np.concatenate([2 * (vv * u - uv * v), 2 * (uu * v - uv * u)], axis=1)
    uu, vv, uv = uu[:, :, None], vv[:, :, None], uv[:, :, None]
    H = np.zeros((len(u), 6, 6))
    H[:, :3, :3], H[:, 3:, 3:] = 2 * (vv * one - outer(v, v)), 2 * (uu * one - outer(u, u))
    H[:, :3, 3:] = 4 * outer(u, v) - 2 * outer(v, u) - 2 * uv * one
    H[:, 3:, :3] = np.swapaxes(H[:, :3, 3:], 1, 2)
    normal = np.cross(u, v)  # not uu vv - uv^2, which loses all its digits where the two are nearly parallel
    return _dot(normal, normal), g, H


def _lead(ways):
    """The matrix (3 vectors, 9) that makes the differences `ways` of the points 1, 2, 3 with point 0 held."""
    L = np.zeros((len(ways), 4))
    for row, (to, start) in zip(L, ways):
        row[to] += 1
        row[start] -= 1
    return np.kron(L[:, 1:], np.eye(3))


LED = np.kron(np.concatenate([-np.ones((3, 1)), np.eye(3)], axis=1), np.eye(3))  # (9, 12) four points to 1, 2, 3 by 0


def squared(kind, x):
    """The squared distance (n,) of pairs with points x (n, 4, 3), and its derivatives (n, 9) and (n, 9, 9) by the
    points 1, 2, 3 with point 0 held (LED)."""
    n, which = len(x), case(kind, x)
    f, G, K = np.zeros(n), np.zeros((n, 9)), np.zeros((n, 9, 9))
    for number, (form, *ways) in enumerate(CASES[kind]):
        if len(on := np.flatnonzero(which == number)):
            f[on], g, H = _squared(form, *(x[on, to] - x[on, start] for to, start in ways))
            L = _lead(ways)
            G[on], K[on] = g @ L, L.T @ H @ L
    return f, G, K


def barrier(kind, x, reach, weight, parallel_below, project=True):
    """In NumPy: (energy (n,), gradient (n, 4, 3), stiffness (n, 12, 12)) of pairs with points x (n, 4, 3). With
    `project` no stiffness has a negative eigenvalue, else it is the exact second derivative."""
    n, (f, G, K) = len(x), squared(kind, x)
    d = np.sqrt(f)
    z = d / reach
    on = z < 1
    z = np.where(on, z, 1.0)
    ln, o = np.log(z), 1 - z
    B = -weight * o**2 * ln
    first, second = weight * (2 * o * ln - o**2 / z), weight * (-2 * ln + 4 * o / z + o**2 / z**2)
    B1, B2 = first / (2 * reach * d), (second / reach - first / d) / (4 * reach * f)
    part, part1, part2, M, T = np.ones(n), np.zeros(n), np.zeros(n), np.zeros((n, 9)), np.zeros((n, 9, 9))
    if kind == EDGE:
        c, g, H = _spread(x[:, 1] - x[:, 0], x[:, 3] - x[:, 2])
        L, q = _lead(((1, 0), (3, 2))), np.minimum(c / parallel_below, 1)
        part, part1 = q * (2 - q), 2 * (1 - q) / parallel_below
        part2 = np.where(q < 1, -2 / parallel_below**2, 0)
        M, T = g @ L, L.T @ H @ L
    outer = lambda a, b: a[:, :, None] * b[:, None, :]  # noqa: E731
    wide = lambda a: a[:, None, None]  # noqa: E731
    K = wide(part) * (wide(B2) * outer(G, G) + wide(B1) * K) + wide(part2 * B) * outer(M, M)
    K += wide(part1) * (wide(B) * T + wide(B1) * (outer(M, G) + outer(G, M)))
    G = (part * B1)[:, None] * G + (part1 * B)[:, None] * M
    G, K = G * on[:, None], K * wide(on)
    if project:
        K = law.positive(K)
    return np.where(on, part * B, 0.0), (G @ LED).reshape(n, 4, 3), LED.T @ K @ LED


def distance(kind, x):
    """The distance of each pair, for points x (n, 4, 3)."""
    which, f = case(kind, x), np.zeros(len(x))
    for number, (form, *ways) in enumerate(CASES[kind]):
        if len(on := np.flatnonzero(which == number)):
            u, v, w = (x[on, to] - x[on, start] for to, start in ways)
            if form == 0:
                f[on] = _dot(w, w)
            else:
                n = np.cross(u, w if form == 1 else v)
                f[on] = _dot(n, n) / _dot(u, u) if form == 1 else _dot(w, n) ** 2 / _dot(n, n)
    return np.sqrt(f)


def foot(kind, x):
    """The shares (n, 4) of the four points in the way between the nearest places: to the point from the face, or to the
    first edge from the second."""
    which, out = case(kind, x), np.zeros((len(x), 4))

    def along(p, a, b):
        """How far along the edge from point a to point b its place nearest to point p lies."""
        way = x[:, b] - x[:, a]
        return _dot(x[:, p] - x[:, a], way) / np.maximum(_dot(way, way), 1e-300)

    none, one = np.zeros(len(x)), np.ones(len(x))
    if kind == FACE:
        u, v, w = x[:, 2] - x[:, 1], x[:, 3] - x[:, 1], x[:, 0] - x[:, 1]
        uu, vv, uv, wu, wv = _dot(u, u), _dot(v, v), _dot(u, v), _dot(w, u), _dot(w, v)
        size = np.maximum(uu * vv - uv**2, 1e-300)
        b, c = (vv * wu - uv * wv) / size, (uu * wv - uv * wu) / size
        first, second, third = along(0, 1, 2), along(0, 2, 3), along(0, 3, 1)
        own = [(one, none, none), (none, one, none), (none, none, one), (1 - first, first, none),
               (none, 1 - second, second), (third, none, 1 - third), (1 - b - c, b, c)]  # fmt: skip
        out[:, 0] = 1
        for number, shares in enumerate(own):
            on = which == number
            out[on, 1:] = -np.stack(shares, axis=1)[on]
        return out
    u, v, w = x[:, 1] - x[:, 0], x[:, 3] - x[:, 2], x[:, 0] - x[:, 2]
    a, e, f, c, b = _dot(u, u), _dot(v, v), _dot(v, w), _dot(u, w), _dot(u, v)
    inner = (b * f - c * e) / np.maximum(a * e - b * b, 1e-300)
    s = np.select([which < 4, which < 6, which < 8], [which // 2, which - 4, 0.0], inner)
    s = np.where(which == 6, along(2, 0, 1), np.where(which == 7, along(3, 0, 1), s))
    t = np.select([which < 4, (which == 6) | (which == 7)], [which % 2, which - 6], (b * s + f) / e)
    return np.stack([1 - s, s, t - 1, -t], axis=1)


def advance(kind, x, move, apart, slack=SLACK, rounds=10_000):
    """In NumPy: how far (n,), 0 to 1, each pair x (n, 4, 3) goes along `move` and surely keeps `slack` of its distance
    beyond `apart`: steps that add up, each no longer than what is left over the most the two can come nearer."""
    move = move - move.mean(axis=1, keepdims=True)
    length = np.linalg.norm(move, axis=2)
    fast = length[:, 0] + length[:, 1:].max(1) if kind == FACE else length[:, :2].max(1) + length[:, 2:].max(1)
    left = distance(kind, x) - apart
    keep, t = slack * left, np.where(left > 0, 1.0, 0.0)
    on = np.flatnonzero((fast > (1 - slack) * left) & (left > 0))
    t[on] = 0.0
    step = (1 - slack) * left[on] / fast[on]
    for _ in range(rounds):
        if not len(on):
            break
        ahead = t[on] + step
        left = distance(kind, x[on] + ahead[:, None, None] * move[on]) - apart[on]
        going = (left >= keep[on]) | (t[on] == 0)
        t[on[going]] = np.minimum(ahead[going], 1.0)
        step = 0.9 * left / fast[on]
        going &= (ahead < 1) & (step >= 1e-7)
        on, step = on[going], step[going]
    return t


# ---- the same compiled


@functools.cache
def _kernel(name):
    real, wholes, whole = native.REALS, native.WHOLES, native.WHOLE
    number = ctypes.c_int
    boxes = [real, real, wholes, number]
    takes = {
        "distances": [number, real, wholes, whole, whole, real],
        "press": [number, real, wholes, real, real, real, whole, whole, number, real, real, real],
        "advance": [number, real, real, wholes, real, native.REAL, whole, whole, real],
        "contacts": [
            number,
            real,
            wholes,
            whole,
            wholes,
            wholes,
            whole,
            *4 * [real],
            *2 * [native.REAL],
            number,
            wholes,
            *4 * [real],
            whole,
        ],
        "overlaps": [number, *2 * [*boxes, whole], number, *3 * [wholes], number, native.REAL, wholes, whole],
        "boxes": [real, real, wholes, number, whole, real, real],
        "beside_boxes": [real, real, whole, native.REAL, real, real, whole, wholes],
        "leeway": [real, wholes, wholes, real, whole, whole, real],
        "winding": [real, real, whole, whole, whole, real],
    }[name]
    found = native.compiled("tissue/kernels", name, *takes)
    if found is not None and name in ("contacts", "overlaps", "beside_boxes"):
        found.restype = whole
    return found


@dataclass
class Surfaces:
    """The surfaces of bones and soft bodies that may touch, all on common points."""

    faces: np.ndarray  # (f, 3) points of each face, outward by the right hand
    edges: np.ndarray  # (e, 2)
    body: np.ndarray  # (p,) number of the body each point belongs to
    rigid: np.ndarray  # (p,) whether that is a bone
    tied: np.ndarray  # (p, TIES) bodies the point is joined to and does not press on, its own among them; -1 for none
    reach: np.ndarray  # (p,) distance from which on a point is pressed away
    area: np.ndarray  # (p,) surface a point stands for at rest
    edge_area: np.ndarray  # (e,) surface an edge stands for at rest
    length: np.ndarray  # (e,) length of an edge at rest
    looked: tuple = None  # the last look of `about`: the least and the greatest place of each point, and what it found
    bare: np.ndarray = None  # (f,) faces that nothing is asked to keep clear of now, as another bone lies over them
    gone: tuple = None  # masks and their cached exclusions for points, edges and faces
    inside: dict = None  # {body: (f,) faces of bone inside that body, out of contact with it alone}

    @classmethod
    def of(cls, X, faces, body, rigid, tied, reach):
        faces = np.ascontiguousarray(faces, np.int64)
        edges = np.unique(
            np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0
        )
        whole = np.linalg.norm(np.cross(X[faces[:, 1]] - X[faces[:, 0]], X[faces[:, 2]] - X[faces[:, 0]]), axis=1) / 2
        area = np.bincount(faces.ravel(), np.repeat(whole / 3, 3), len(X))
        key = lambda e: np.minimum(e[:, 0], e[:, 1]) * len(X) + np.maximum(e[:, 0], e[:, 1])  # noqa: E731
        of_edge = np.zeros(len(edges))
        for side in ([0, 1], [1, 2], [2, 0]):
            of_edge += np.bincount(np.searchsorted(key(edges), key(faces[:, side])), whole / 3, len(edges))
        length = np.linalg.norm(X[edges[:, 1]] - X[edges[:, 0]], axis=1)
        bonds = np.full((len(X), TIES), -1)
        bonds[:, : np.shape(tied)[1]] = tied
        of = lambda a, kind: np.ascontiguousarray(a, kind)  # noqa: E731
        return cls(faces, of(edges, np.int64), of(body, np.int64), of(rigid, np.int64), of(bonds, np.int64),
                   of(reach, np.float64), area, of_edge, length)  # fmt: skip

    def all_bare(self):
        """(f,) faces of bone left out of contact with any body, including those inside just one."""
        return np.logical_or.reduce([self.bare, *self.inside.values()]) if self.inside else self.bare

    def _covered(self, bare):
        """The points and edges that have no face left, and the faces that were left out. A rim still stops what
        lies outside it."""
        points, left = np.zeros(len(self.body), bool), self.faces[~bare]
        points[self.faces[bare]] = True
        some = np.flatnonzero(points[self.edges].all(1))
        points[left] = False
        edges = np.zeros(len(self.edges), bool)
        edges[some] = ~np.isin(self.key(self.edges[some]), self.key(left[:, SIDES]))
        return points, edges, bare

    def covered(self):
        """((p,) points, (e,) edges, (f,) faces) that are out of contact with every body, None for none."""
        if self.bare is None:
            return None
        if self.gone is None or self.gone[0] is not self.bare or self.gone[1] is not self.inside:
            shared = self._covered(self.bare) if self.bare.any() else None
            masks = {m: self._covered(self.bare | faces) for m, faces in (self.inside or {}).items()}
            self.gone = self.bare, self.inside, shared, masks
        return self.gone[2]

    def retained(self, pairs, first, second, used=None):
        """Which pairs remain in contact. 0 points (numbered by `used`), 1 edges, 2 faces. Where a bone lies inside
        one muscle the other muscles must still stop at its surface."""
        gone = self.covered()
        if gone is None and not self.inside:
            return pairs
        i, j = pairs.T
        if gone is None:
            skip = np.zeros(len(i), bool)
        else:
            shared = gone[first][used[:, 0]] if used is not None else gone[first]
            skip = shared[i] | gone[second][j]
        if self.inside:
            # Only the few pairs beside the covered patch need the other body's number.
            side = None, self.edges[:, 0], self.faces[:, 0]
            if used is not None:
                i = used[i, 0]
            for m, mask in self.gone[3].items():
                a = np.flatnonzero(mask[first][i] & ~skip)
                skip[a] = self.body[side[second][j[a]]] == m
                b = np.flatnonzero(mask[second][j] & ~skip)
                skip[b] = self.body[side[first][i[b]] if first else i[b]] == m
        return pairs.compress(~skip, axis=0)

    def key(self, edges):
        """A number (...) for each pair of points (..., 2), the same whichever comes first."""
        return edges.min(-1) * len(self.body) + edges.max(-1)


def _overlapping(lowA, highA, A, lowB, highB, B, same, on):
    if (kernel := _kernel("overlaps")) is None:
        return _overlapping_by_hand(lowA, highA, A, lowB, highB, B, same, on)
    if on.tied.shape[1] != TIES:
        raise ValueError(f"surfaces with {on.tied.shape[1]} ties a point where the kernels read {TIES}: made before")
    A, wide = np.ascontiguousarray(A, np.int64), 1.5 * float(np.median((highB - lowB).max(1))) if len(B) else 1.0
    room = 8 * len(A) + 4096
    while True:
        out = np.empty((room, 2), np.int64)
        found = kernel(parallel.cores(), lowA, highA, A, A.shape[1], len(A), lowB, highB, B, B.shape[1], len(B),
                       int(same), on.body, on.rigid, on.tied, TIES, max(wide, 1e-9), out, room)  # fmt: skip
        if found < 0:
            raise MemoryError("no room for what lies near")
        if found <= room:
            return out[:found]
        room = found


def _overlapping_by_hand(lowA, highA, A, lowB, highB, B, same, on):
    out = []
    for n in range(len(A)):
        m = np.flatnonzero((lowA[n] <= highB).all(1) & (highA[n] >= lowB).all(1))
        m = m[m > n] if same else m
        a, b = A[n], B[m]
        alike = on.body[a[0]] == on.body[b[:, 0]]
        shared = (b[:, :, None] == a).any((1, 2))
        joined = (on.tied[a].ravel()[None] == on.body[b[:, 0]][:, None]).any(1)
        joined |= (on.tied[b] == on.body[a[0]]).any((1, 2))
        bones = (on.rigid[a[0]] == 1) & (on.rigid[b[:, 0]] == 1)
        m = m[~(bones | joined | (alike & shared))]
        out.append(np.stack([np.full(len(m), n), m], 1))
    return np.concatenate([np.empty((0, 2), np.int64), *out])


def _boxes(low, high, of):
    """(lowest, highest, of): the boxes of primitives with the points `of` (n, k), from the box of each point."""
    if (kernel := _kernel("boxes")) is None:
        return low[of].min(1), high[of].max(1), of
    lowest, highest = np.empty((len(of), 3)), np.empty((len(of), 3))
    kernel(low, high, of, of.shape[1], len(of), lowest, highest)
    return lowest, highest, of


def _spans(x, within, move):
    """The box of each point along its `move`, wider by half of `within` on every side."""
    wide = np.broadcast_to(np.asarray(within, float) / 2, len(x))[:, None]
    low, high = (x, x) if move is None else (np.minimum(x, x + move), np.maximum(x, x + move))
    return low - wide, high + wide


def _near(on, low, high):
    used = np.flatnonzero(on.area > 0)[:, None]
    points, faces, edges = (_boxes(low, high, of) for of in (used, on.faces, on.edges))
    out = []
    for (one, other), same in (((points, faces), False), ((edges, edges), True)):
        found = _overlapping(*one, *other, same, on)
        found = on.retained(found, 1, 1) if same else on.retained(found, 0, 2, used)
        out.append((np.concatenate([one[2][found[:, 0]], other[2][found[:, 1]]], axis=1), found))
    return out[0][0], out[1][0], out[0][1], out[1][1]


def around(low, high, lowest, highest, cell):
    """(n,) which of the boxes lowest, highest may touch one of the boxes low, high, and some more: those in a `cell` of
    a grid with one of them."""
    if (kernel := _kernel("beside_boxes")) is None:
        return ((lowest <= high.max(0)) & (highest >= low.min(0))).all(1) if len(low) else np.zeros(len(lowest), bool)
    flag = np.zeros(len(lowest), np.int64)
    if kernel(low, high, len(low), cell, lowest, highest, len(lowest), flag) < 0:
        raise MemoryError("no room for the cells round some boxes")
    return flag > 0


def near(on, x, within, move=None):
    """The pairs of either kind, as points (n, 4), whose boxes come closer than `within` (a number, or one for each
    point), anywhere along `move` where there is one."""
    return _near(on, *_spans(x, within, move))


def about(on, x, within, move=None):
    """`near`'s pairs and some more, in the same order: those of the last look where it covers what is asked now, and
    else of a new one, wider by PAD. A step asks for its way, for what presses along it and for what does at its end."""
    low, high = _spans(x, within, move)
    if on.looked is None or (low < on.looked[0]).any() or (high > on.looked[1]).any():
        low, high = low - PAD, high + PAD
        on.looked = low, high, *_near(on, low, high)
    return on.looked[2:]


def distances(kind, x, pairs):
    """`distance` of pairs of the points x (p, 3), compiled where there is a compiler."""
    if (kernel := _kernel("distances")) is None:
        return distance(kind, x[pairs])
    out = np.empty(len(pairs))
    parallel.tmap(lambda s: kernel(kind, x, pairs, s.start, s.stop, out), parallel.runs(len(pairs), RUN))
    return out


def pressed(kind, x, pairs, reach, weight, parallel_below, stiffness=True, project=True):
    """`barrier` of pairs of the points x (p, 3), compiled where there is a compiler."""
    if (kernel := _kernel("press")) is None:
        return barrier(kind, x[pairs], reach, weight, parallel_below, project)
    n = len(pairs)
    energy, force = np.zeros(n), np.zeros((n, 12))
    K = np.zeros((n, 12, 12) if stiffness else (1, 12, 12))
    mode = (1 + project) if stiffness else 0

    def run(s):
        kernel(kind, x, pairs, reach, weight, parallel_below, s.start, s.stop, mode, energy, force, K)

    parallel.tmap(run, parallel.runs(n, RUN))
    return energy, force.reshape(n, 4, 3), K


def contacts(on, x, size, stiffness=True):
    """(pairs (n, 4), their energies, forces (n, 4, 3), stiffness (n, 12, 12) without negative eigenvalues, the exact
    one) of all that presses at the points x, the points on faces first: `barrier` for what is closer than its reach,
    with `size` Pa. None where there is no compiler."""
    if (kernel := _kernel("contacts")) is None:
        return None
    faces, edges, _, of = about(on, x, on.reach)
    room = 2048
    while True:
        chosen, energy, force = np.empty(room, np.int64), np.empty(room), np.empty((room, 12))
        soft, exact = (np.empty((room if stiffness else 1, 12, 12)) for _ in range(2))
        found = kernel(parallel.cores(), x, faces, len(faces), edges, of, len(edges), on.reach, on.area, on.edge_area,
                       on.length, size, PARALLEL, int(stiffness), chosen, energy, force, soft, exact, room)  # fmt: skip
        if found < 0:
            raise MemoryError("no room for what presses")
        if found <= room:
            break
        room = found
    chosen, first = chosen[:found], int(np.searchsorted(chosen[:found], len(faces)))
    pairs = np.concatenate([faces[chosen[:first]], edges[chosen[first:] - len(faces)]])
    return pairs, energy[:found], force[:found].reshape(-1, 4, 3), soft[:found], exact[:found]


def ways(kind, x, move, pairs, apart, slack=SLACK):
    """`advance` (n,) of pairs of the points x (p, 3), compiled where there is a compiler."""
    if (kernel := _kernel("advance")) is None:
        return advance(kind, x[pairs], move[pairs], apart, slack)
    out = np.empty(len(pairs))
    parallel.tmap(lambda s: kernel(kind, x, move, pairs, apart, slack, s.start, s.stop, out),
                  parallel.runs(len(pairs), RUN))  # fmt: skip
    return out


def steps(kind, x, move, pairs, apart, slack=SLACK):
    """The least of `ways`."""
    return float(ways(kind, x, move, pairs, apart, slack).min()) if len(pairs) else 1.0


def meeting(on, x, move, bow=0.0, checked=None):
    """[(pairs, shares, directions, distances, ways)] of what meets first along `move` (0 to 1): of each point and each
    edge the first place it comes to on every other body, how far apart the two are now and how far along they meet.
    Where they nearly do, the vector between the nearest places is the sum of the points by `shares` (n, 4), and
    `directions` (n, 3) are its own. `checked`: what `safe_step` told of this move."""
    out = []
    for kind, pairs, t in checked if checked is not None else _times(on, x, move, bow):
        if not len(pairs):
            continue
        some = np.flatnonzero(t < 1)
        if not len(some):
            continue
        one = pairs[some, 0] if kind == FACE else pairs[some, 0] * len(x) + pairs[some, 1]
        other = on.body[pairs[some, 1 if kind == FACE else 2]]
        order = np.lexsort((t[some], other, one))
        first = np.ones(len(order), bool)
        first[1:] = (np.diff(one[order]) != 0) | (np.diff(other[order]) != 0)
        some = some[order[first]]
        at = x[pairs[some]] + t[some, None, None] * move[pairs[some]]
        share = foot(kind, at)
        way = np.einsum("nk,nki->ni", share, at)
        far = np.linalg.norm(way, axis=1)
        good = far > 1e-12
        way, some = way[good] / far[good, None], some[good]
        out.append((pairs[some], share[good], way, distances(kind, x, pairs[some]), t[some]))
    return out


def _candidates(on, x, move, bow):
    """[(kind, pairs, metres they stay apart beyond none)] of what may meet along `move`. `bow`: metres, for all or for
    each point, by which the bones' real way, a turn, may leave the straight one."""
    bow = np.where(on.rigid > 0, bow, 0.0)
    faces, edges, *_ = about(on, x, 2 * bow + 1e-9, move)
    return [(kind, pairs, _leeway(on, move, pairs, bow) if bow.any() else np.zeros(len(pairs)))
            for kind, pairs in ((FACE, faces), (EDGE, edges))]  # fmt: skip


def _leeway(on, move, pairs, bow):
    """Metres that each pair stays apart beyond none for the way of a turning bone, which leaves the straight one by
    `bow` (p,): what goes along with the bone turns as it does, so only as much of it counts as the two move apart."""
    apart = np.zeros(len(pairs))
    if (kernel := _kernel("leeway")) is not None:
        parallel.tmap(lambda s: kernel(move, pairs, on.rigid, bow, s.start, s.stop, apart),
                      parallel.runs(len(pairs), RUN))  # fmt: skip
        return apart
    some = np.flatnonzero(on.rigid[pairs[:, [0, 2]]].any(1))  # one point of each side
    way = move[pairs[some]]
    off = np.linalg.norm(way - way.mean(1, keepdims=True), axis=2).max(1, initial=0)
    far = np.linalg.norm(way, axis=2).max(1, initial=0)
    apart[some] = bow[pairs[some]].max(1, initial=0) * np.minimum(2 * off / np.maximum(far, 1e-300), 1.0)
    return apart


def _times(on, x, move, bow):
    """(kind, pairs, how far along `move` each may surely go) of all pairs that come near each other on it."""
    for kind, pairs, apart in _candidates(on, x, move, bow):
        if len(pairs):
            yield kind, pairs, ways(kind, x, move, pairs, apart)


def safe_step(on, x, move, bow=0.0, checked=None):
    """How far along `move` (0 to 1) no two of the surfaces surely meet, on the whole way (`_candidates`). `checked`: a
    list for what bars it, of use to `meeting` along the same move."""
    least = 1.0
    for kind, pairs, t in _times(on, x, move, bow):
        least = min(least, float(t.min()))
        if checked is not None and least < 1:
            checked.append((kind, pairs, t))
    return least


def stopping(on, x, move, bow=0.0):
    """The points (4,) of the pair that goes the least way along `move` (`safe_step`), None where all go all the way."""
    least, found = 1.0, None
    for kind, pairs, apart in _candidates(on, x, move, bow):
        if not len(pairs):
            continue
        t = advance(kind, x[pairs], move[pairs], apart)
        if t.min() < least:
            least, found = float(t.min()), pairs[int(t.argmin())]
    return found
