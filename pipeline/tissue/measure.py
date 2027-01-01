import functools

import numpy as np

from .. import graph, meshops, native, parallel

PLANE = 1e-9


def volumes(on, P, count):
    A, B, C = (P[on.faces[:, k]] for k in range(3))
    return np.bincount(on.body[on.faces[:, 0]], np.einsum("ij,ij->i", A, np.cross(B, C)) / 6, count)


def edge_midpoints(own):
    from . import cells

    s = own.system
    bounds = np.searchsorted(s.on.edges[:, 0], s.start[: len(own.names) + 1])
    edges, nodes, weights = [], [], []
    for k, name in enumerate(own.names):
        box = own.cages[name]
        pair = s.on.edges[bounds[k] : bounds[k + 1]]
        cube, tet, share = box.find(s.rest[pair].mean(axis=1))
        use = cube >= 0
        edges.append(pair[use])
        nodes.append(s.of_soft[k][box.corners[cube[use, None], cells.KUHN[tet[use]]]])
        weights.append(share[use])
    edge = np.concatenate(edges)
    rows = np.repeat(np.arange(len(edge)), 4)
    left, right = (s.carry[side] for side in edge.T)
    difference = graph.Rows.summed(
        np.concatenate([rows, left.row(), right.row()]),
        np.concatenate([np.concatenate(nodes).ravel(), left.to, right.to]),
        np.concatenate([np.concatenate(weights).ravel(), -0.5 * left.value, -0.5 * right.value]),
        len(edge),
        len(s.X),
    )

    def measure(x):
        result = {"total": int(bounds[-1]), "mapped": len(edge), "maximum": None}
        if len(edge):
            distance = np.linalg.norm(difference @ (x - s.X), axis=1)
            i = distance.argmax()
            k = s.on.body[edge[i, 0]]
            result.update(maximum=float(distance[i]), muscle=own.names[k], edge=(edge[i] - s.start[k]).tolist())
        return result

    return measure


def corners(edges, start, names, rest, P):
    first = start[: len(names) + 1]
    begin = np.searchsorted(edges[:, 0], first)
    edges = edges[: begin[-1]]
    i, j = edges.T
    count = np.bincount(edges.ravel(), minlength=first[-1])

    def distances(X):
        d = X[j] - X[i]
        total = np.stack([np.bincount(i, x, len(count)) - np.bincount(j, x, len(count)) for x in d.T], axis=1)
        return np.linalg.norm(total, axis=1) / np.maximum(count, 1), np.linalg.norm(d, axis=1)

    was, length = distances(rest)
    now, moved = distances(P)
    offset, growth = now - was, moved - length
    out = {}
    for name, a, b, u, v in zip(names, first, first[1:], begin, begin[1:]):
        if u == v:
            continue
        p = a + offset[a:b].argmax()
        e = u + growth[u:v].argmax()
        out[name] = {
            "point": int(p - a),
            "offset change": float(offset[p]),
            "edge": (edges[e] - a).tolist(),
            "length at rest": float(length[e]),
            "length": float(moved[e]),
        }
    return out


def crossings(on, P):
    from . import device
    from .elements import Vector

    P = np.ascontiguousarray(P, np.float64)
    return _cuts(P, on.edges, on.faces, on.lists.search.crossing(device.given(P, Vector)))


def _cuts(P, edges, faces, pairs):
    if (kernel := native.compiled("gaps", "crossings")) is not None and native.projector() is not None:
        out = np.empty_like(pairs)
        count = kernel(P, edges, faces, pairs, PLANE, out)
        return out[:count].copy()
    p, q = (P[edges[pairs[:, 0], k]] for k in range(2))
    a, b, c = (P[faces[pairs[:, 1], k]] for k in range(3))
    way, u, v = q - p, b - a, c - a
    across, off = np.cross(way, v), p - a
    beside = np.cross(off, u)
    dot = lambda x, y: np.einsum("ij,ij->i", x, y)  # noqa: E731
    size = dot(u, across)
    flat = np.abs(size) <= PLANE * np.sqrt(dot(way, way) * dot(u, u) * dot(v, v))
    size = np.where(flat, np.inf, size)
    s, t, r = dot(off, across) / size, dot(way, beside) / size, dot(v, beside) / size
    return pairs[~flat & (s >= 0) & (t >= 0) & (s + t <= 1) & (r >= 0) & (r <= 1)]


def between(on, found):
    pairs = np.sort(np.stack([on.body[on.edges[found[:, 0], 0]], on.body[on.faces[found[:, 1], 0]]], 1), axis=1)
    kinds, count = np.unique(pairs, axis=0, return_counts=True)
    return {(int(a), int(b)): int(n) for (a, b), n in zip(kinds, count)}


@functools.cache
def _rays():
    prepare, reach = (native.compiled("projection", name) for name in ("covered", "turns"))
    return (prepare, reach) if prepare is not None and reach is not None else None


class Enclosure:
    def __init__(self, V, F):
        self.V, self.F = V, F
        self.rays, self.order = None, None
        if not len(F) or (rays := _rays()) is None:
            return
        self.V, self.F = V, F = np.ascontiguousarray(V, np.float64), np.ascontiguousarray(F, np.int64)
        edges, at = meshops.edges_of(F)
        net = np.bincount(at.ravel(), weights=np.sign(np.roll(F, -1, axis=1) - F).ravel()).astype(np.int64)
        rim = np.repeat(np.where((net < 0)[:, None], edges[:, ::-1], edges), abs(net), axis=0)
        self.order = native.beside(V[F].mean(1))
        boxes = np.empty((2 * len(F), 6))
        rays[0](V, F, self.order, len(F), boxes)
        self.rays, self.body = rays[1], (V, F, self.order, len(F), boxes, rim, len(rim))

    def inside(self, points):
        if not len(self.F) or not len(points):
            return np.zeros(len(points), bool)
        if self.rays is None:
            return winding(points, self.V, self.F) > 0.5
        points = np.ascontiguousarray(points, np.float64)
        turns = np.empty(len(points))
        self.rays(*self.body, points, len(points), turns)
        doubtful = ~np.isfinite(turns) | (np.abs(turns - 0.5) <= np.sqrt(np.finfo(float).eps) * len(self.F))
        if doubtful.any():
            turns[doubtful] = winding(points[doubtful], self.V, self.F)
        return turns > 0.5


def winding(points, V, F):
    out, corners = np.zeros(len(points)), V[F]
    if (kernel := native.compiled("gaps", "winding")) is not None:
        full = np.zeros((-(-len(F) // 8) * 8, 9))
        full[: len(F)] = corners.reshape(-1, 9)
        T = np.ascontiguousarray(full.reshape(-1, 8, 9).transpose(0, 2, 1))
        points, some = np.ascontiguousarray(points, float), max(1, 500_000 // max(len(F), 1))
        parallel.tmap(lambda s: kernel(points[s], T, out[s]), parallel.runs(len(points), some))
        return out
    for at in range(0, len(points), 256):
        a, b, c = np.moveaxis(corners[None] - points[at : at + 256, None, None], 2, 0)
        la, lb, lc = (np.linalg.norm(q, axis=2) for q in (a, b, c))
        dot = lambda x, y: np.einsum("nfi,nfi->nf", x, y)  # noqa: E731
        size = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb
        out[at : at + 256] = np.arctan2(dot(a, np.cross(b, c)), size).sum(1) / (2 * np.pi)
    return out


def depths(on, P, found):
    from . import touch

    out = {}
    for a, b in {pair for one in between(on, found) for pair in (one, one[::-1])}:
        if a == b:
            continue
        faces = on.faces[on.body[on.faces[:, 0]] == b]
        low, high = P[faces].min((0, 1)), P[faces].max((0, 1))
        own = np.flatnonzero((on.body == a) & (on.area > 0) & ~(on.tied == b).any(1))
        own = own[((P[own] > low) & (P[own] < high)).all(1)]
        if not len(own):
            continue
        own = own[winding(P[own], P, faces) > 0.5]
        if len(own):
            pairs = np.concatenate([np.repeat(own, len(faces))[:, None], np.tile(faces, (len(own), 1))], axis=1)
            d = touch.distances(touch.FACE, P, np.ascontiguousarray(pairs)).reshape(len(own), -1).min(1)
            out[a, b] = float(d.max())
    return out
