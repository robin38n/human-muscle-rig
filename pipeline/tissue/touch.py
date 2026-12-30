import ctypes
import functools
from dataclasses import dataclass

import numpy as np

from .. import native, parallel
from . import law

FACE, EDGE = 0, 1
TIES = 8
SIDES = np.array([[0, 1], [1, 2], [2, 0]])
PARALLEL = 1e-3
SLACK = 0.2
RUN = 4096
PAD = 0.0005
REUSE = 0.00009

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
    n, one = len(w), np.eye(3)
    g, H = np.zeros((n, 3, 3)), np.zeros((n, 3, 3, 3, 3))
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
    uu, vv, uv, one = _dot(u, u)[:, None], _dot(v, v)[:, None], _dot(u, v)[:, None], np.eye(3)
    outer = lambda a, b: a[:, :, None] * b[:, None, :]  # noqa: E731
    g = np.concatenate([2 * (vv * u - uv * v), 2 * (uu * v - uv * u)], axis=1)
    uu, vv, uv = uu[:, :, None], vv[:, :, None], uv[:, :, None]
    H = np.zeros((len(u), 6, 6))
    H[:, :3, :3], H[:, 3:, 3:] = 2 * (vv * one - outer(v, v)), 2 * (uu * one - outer(u, u))
    H[:, :3, 3:] = 4 * outer(u, v) - 2 * outer(v, u) - 2 * uv * one
    H[:, 3:, :3] = np.swapaxes(H[:, :3, 3:], 1, 2)
    normal = np.cross(u, v)
    return _dot(normal, normal), g, H


def _lead(ways):
    L = np.zeros((len(ways), 4))
    for row, (to, start) in zip(L, ways):
        row[to] += 1
        row[start] -= 1
    return np.kron(L[:, 1:], np.eye(3))


LED = np.kron(np.concatenate([-np.ones((3, 1)), np.eye(3)], axis=1), np.eye(3))


def squared(kind, x):
    n, which = len(x), case(kind, x)
    f, G, K = np.zeros(n), np.zeros((n, 9)), np.zeros((n, 9, 9))
    for number, (form, *ways) in enumerate(CASES[kind]):
        if len(on := np.flatnonzero(which == number)):
            f[on], g, H = _squared(form, *(x[on, to] - x[on, start] for to, start in ways))
            L = _lead(ways)
            G[on], K[on] = g @ L, L.T @ H @ L
    return f, G, K


def barrier(kind, x, reach, weight, parallel_below, project=True):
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
    which, out = case(kind, x), np.zeros((len(x), 4))

    def along(p, a, b):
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


@functools.cache
def _kernel(name):
    real, wholes, whole = native.REALS, native.WHOLES, native.WHOLE
    number = ctypes.c_int
    boxes = [real, real, wholes, number]
    takes = {
        "distances": [number, real, wholes, whole, whole, real],
        "possible": [number, real, wholes, whole, real, native.REAL, wholes],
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
        "overlaps": [number, *2 * [*boxes, whole], number, *3 * [wholes], number, whole, native.REAL, wholes, whole],
        "boxes": [real, real, wholes, number, whole, real, real],
        "beside_boxes": [real, real, whole, native.REAL, real, real, whole, wholes],
        "leeway": [real, wholes, wholes, real, whole, whole, real],
        "winding": [real, real, whole, whole, whole, real],
    }[name]
    found = native.compiled("tissue/kernels", name, *takes)
    if found is not None and name in ("contacts", "overlaps", "beside_boxes", "possible"):
        found.restype = whole
    return found


@dataclass
class Surfaces:
    faces: np.ndarray
    edges: np.ndarray
    body: np.ndarray
    rigid: np.ndarray
    tied: np.ndarray
    reach: np.ndarray
    area: np.ndarray
    edge_area: np.ndarray
    length: np.ndarray
    looked: tuple = None
    bare: np.ndarray = None
    gone: tuple = None
    inside: dict = None
    shortlist: tuple = None
    press_room = 2048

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
        return np.logical_or.reduce([self.bare, *self.inside.values()]) if self.inside else self.bare

    def _covered(self, bare):
        points, left = np.zeros(len(self.body), bool), self.faces[~bare]
        points[self.faces[bare]] = True
        some = np.flatnonzero(points[self.edges].all(1))
        points[left] = False
        edges = np.zeros(len(self.edges), bool)
        edges[some] = ~np.isin(self.key(self.edges[some]), self.key(left[:, SIDES]))
        return points, edges, bare

    def covered(self):
        if self.bare is None:
            return None
        if self.gone is None or self.gone[0] is not self.bare or self.gone[1] is not self.inside:
            shared = self._covered(self.bare) if self.bare.any() else None
            masks = {m: self._covered(self.bare | faces) for m, faces in (self.inside or {}).items()}
            self.gone = self.bare, self.inside, shared, masks
        return self.gone[2]

    def retained(self, pairs, first, second, used=None):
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
        return edges.min(-1) * len(self.body) + edges.max(-1)


def _overlapping(lowA, highA, A, lowB, highB, B, same, on):
    if (kernel := _kernel("overlaps")) is None:
        return _overlapping_by_hand(lowA, highA, A, lowB, highB, B, same, on)
    if on.tied.shape[1] != TIES:
        raise ValueError(f"surfaces with {on.tied.shape[1]} ties a point where the kernels read {TIES}: made before")
    A, wide = np.ascontiguousarray(A, np.int64), 1.5 * float(np.median((highB - lowB).max(1))) if len(B) else 1.0
    room, count = 8 * len(A) + 4096, len(on.tied)
    while True:
        out = np.empty((room, 2), np.int64)
        found = kernel(parallel.cores(), lowA, highA, A, A.shape[1], len(A), lowB, highB, B, B.shape[1], len(B),
                       int(same), on.body, on.rigid, on.tied, TIES, count, max(wide, 1e-9), out, room)  # fmt: skip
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
    if (kernel := _kernel("boxes")) is None:
        return low[of].min(1), high[of].max(1), of
    lowest, highest = np.empty((len(of), 3)), np.empty((len(of), 3))
    kernel(low, high, of, of.shape[1], len(of), lowest, highest)
    return lowest, highest, of


def _spans(x, within, move):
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
    if (kernel := _kernel("beside_boxes")) is None:
        return ((lowest <= high.max(0)) & (highest >= low.min(0))).all(1) if len(low) else np.zeros(len(lowest), bool)
    flag = np.zeros(len(lowest), np.int64)
    if kernel(low, high, len(low), cell, lowest, highest, len(lowest), flag) < 0:
        raise MemoryError("no room for the cells round some boxes")
    return flag > 0


def near(on, x, within, move=None):
    return _near(on, *_spans(x, within, move))


def about(on, x, within, move=None):
    low, high = _spans(x, within, move)
    if on.looked is None or (low < on.looked[0]).any() or (high > on.looked[1]).any():
        low, high = low - PAD, high + PAD
        on.looked = low, high, *_near(on, low, high)
        on.shortlist = None
    return on.looked[2:]


def distances(kind, x, pairs):
    if (kernel := _kernel("distances")) is None:
        return distance(kind, x[pairs])
    out = np.empty(len(pairs))
    parallel.tmap(lambda s: kernel(kind, x, pairs, s.start, s.stop, out), parallel.runs(len(pairs), RUN))
    return out


def pressed(kind, x, pairs, reach, weight, parallel_below, stiffness=True, project=True):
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


def _possible(on, x):
    faces, edges, _, of = about(on, x, on.reach)
    if (kernel := _kernel("possible")) is None:
        return faces, edges, of
    if on.shortlist is not None:
        before, reach, kept = on.shortlist[:3]
        if np.array_equal(reach, on.reach) and np.abs(x - before).max(initial=0) <= REUSE:
            return kept

    def selected(kind, pairs):
        indices = np.empty(len(pairs), np.int64)
        count = kernel(kind, x, pairs, len(pairs), on.reach, 2 * np.sqrt(3) * REUSE + 1e-12, indices)
        return indices[:count].copy()

    first, second = selected(FACE, faces), selected(EDGE, edges)
    kept = faces[first], edges[second], of[second]
    on.shortlist = x.copy(), on.reach.copy(), kept, (first, second)
    return kept


def contacts(on, x, size, stiffness=True):
    if (kernel := _kernel("contacts")) is None:
        return None
    faces, edges, of = _possible(on, x)
    room = on.press_room
    while True:
        chosen, energy, force = np.empty(room, np.int64), np.empty(room), np.empty((room, 12))
        soft, exact = (np.empty((room if stiffness else 1, 12, 12)) for _ in range(2))
        found = kernel(parallel.cores(), x, faces, len(faces), edges, of, len(edges), on.reach, on.area, on.edge_area,
                       on.length, size, PARALLEL, int(stiffness), chosen, energy, force, soft, exact, room)  # fmt: skip
        if found < 0:
            raise MemoryError("no room for what presses")
        if found <= room:
            break
        on.press_room = room = (found + 255) // 256 * 256
    chosen, first = chosen[:found], int(np.searchsorted(chosen[:found], len(faces)))
    pairs = np.concatenate([faces[chosen[:first]], edges[chosen[first:] - len(faces)]])
    return pairs, energy[:found], force[:found].reshape(-1, 4, 3), soft[:found], exact[:found]


def ways(kind, x, move, pairs, apart, slack=SLACK, runs=None):
    if (kernel := _kernel("advance")) is None:
        return advance(kind, x[pairs], move[pairs], apart, slack)
    out = np.empty(len(pairs))
    spans = parallel.runs(len(pairs), RUN) if runs is None else runs
    parallel.tmap(lambda s: kernel(kind, x, move, pairs, apart, slack, s.start, s.stop, out), spans)
    return out


def steps(kind, x, move, pairs, apart, slack=SLACK):
    return float(ways(kind, x, move, pairs, apart, slack).min()) if len(pairs) else 1.0


def meeting(on, x, move, bow=0.0, checked=None):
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
    bow = np.where(on.rigid > 0, bow, 0.0)
    faces, edges, *_ = about(on, x, 2 * bow + 1e-9, move)
    return [(kind, pairs, _leeway(on, move, pairs, bow) if bow.any() else np.zeros(len(pairs)))
            for kind, pairs in ((FACE, faces), (EDGE, edges))]  # fmt: skip


def _leeway(on, move, pairs, bow):
    apart = np.zeros(len(pairs))
    if (kernel := _kernel("leeway")) is not None:
        parallel.tmap(lambda s: kernel(move, pairs, on.rigid, bow, s.start, s.stop, apart),
                      parallel.runs(len(pairs), RUN))  # fmt: skip
        return apart
    some = np.flatnonzero(on.rigid[pairs[:, [0, 2]]].any(1))
    way = move[pairs[some]]
    off = np.linalg.norm(way - way.mean(1, keepdims=True), axis=2).max(1, initial=0)
    far = np.linalg.norm(way, axis=2).max(1, initial=0)
    apart[some] = bow[pairs[some]].max(1, initial=0) * np.minimum(2 * off / np.maximum(far, 1e-300), 1.0)
    return apart


def _within_shortlist(on, x, move, bow):
    if on.shortlist is None or len(on.shortlist) < 4 or np.any(bow):
        return False
    before, reach, _, _ = on.shortlist
    drift = np.abs(x - before).max(initial=0)
    if drift > REUSE:
        return False
    gap = reach.min(initial=0) + 2 * np.sqrt(3) * (REUSE - drift)
    speed = 3 * np.sqrt(3) * np.abs(move).max(initial=0)
    return speed <= (1 - SLACK) * gap


def _times(on, x, move, bow):
    candidates = _candidates(on, x, move, bow)
    short = on.shortlist if _within_shortlist(on, x, move, bow) else None
    for kind, pairs, apart in candidates:
        if not len(pairs):
            continue
        if short is None:
            yield kind, pairs, ways(kind, x, move, pairs, apart)
            continue
        _, _, kept, indices = short
        selected = indices[kind]
        cuts = np.searchsorted(selected, np.arange(0, len(pairs) + RUN, RUN))
        runs = [slice(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]
        times = np.ones(len(pairs))
        times[selected] = ways(kind, x, move, kept[kind], apart[selected], runs=runs)
        yield kind, pairs, times


def safe_step(on, x, move, bow=0.0, checked=None):
    least = 1.0
    for kind, pairs, t in _times(on, x, move, bow):
        least = min(least, float(t.min()))
        if checked is not None and least < 1:
            checked.append((kind, pairs, t))
    return least


def stopping(on, x, move, bow=0.0):
    least, found = 1.0, None
    for kind, pairs, apart in _candidates(on, x, move, bow):
        if not len(pairs):
            continue
        t = advance(kind, x[pairs], move[pairs], apart)
        if t.min() < least:
            least, found = float(t.min()), pairs[int(t.argmin())]
    return found
