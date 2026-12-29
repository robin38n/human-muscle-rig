"""What posed surfaces are judged by: the volume they hold, where they pass through each other and how deep (ADR 64).

It asks nothing of how a pose was made, so that the figure's skinning, the tissue at rest and what an app shows are
judged alike.
"""

import numpy as np

from .. import parallel
from . import touch

PLANE = 1e-9  # share of the volume that an edge and two sides of a face could span, below which they lie in one plane


def volumes(on, P, count):
    """The volume inside the surface of each of `count` bodies; it says something of a closed surface only."""
    A, B, C = (P[on.faces[:, k]] for k in range(3))
    return np.bincount(on.body[on.faces[:, 0]], np.einsum("ij,ij->i", A, np.cross(B, C)) / 6, count)


def corners(edges, start, names, rest, P):
    """Where each muscle's surface grows a corner. Distances are in metres, indices local to that muscle.
    Compare each point's distance from the mean of its neighbours with that at rest. A rigid turn or a sharp
    corner already there should make no difference. Also locate the edge that grew most in length."""
    # The surfaces' unique edges are sorted by point number. Leave out sleeves, walls and bones.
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
    """(edge, face) of every edge that passes through a face: of another body it is not joined to, or of its own where
    they share no point. Two bones are not asked."""
    boxes = lambda of: (P[of].min(1), P[of].max(1), of)  # noqa: E731
    pairs = touch._overlapping(*boxes(on.edges), *boxes(on.faces), False, on)
    if (gone := on.covered()) is not None:  # nor what is left out of the contact in this pose
        pairs = pairs[~(gone[1][pairs[:, 0]] | gone[2][pairs[:, 1]])]
    p, q = (P[on.edges[pairs[:, 0], k]] for k in range(2))
    a, b, c = (P[on.faces[pairs[:, 1], k]] for k in range(3))
    way, u, v = q - p, b - a, c - a
    across, off = np.cross(way, v), p - a
    beside = np.cross(off, u)
    dot = lambda x, y: np.einsum("ij,ij->i", x, y)  # noqa: E731
    size = dot(u, across)
    # an edge in the plane of a face passes through nowhere, and what rounding leaves of the volume says nothing
    flat = np.abs(size) <= PLANE * np.sqrt(dot(way, way) * dot(u, u) * dot(v, v))
    size = np.where(flat, np.inf, size)
    s, t, r = dot(off, across) / size, dot(way, beside) / size, dot(v, beside) / size
    return pairs[~flat & (s >= 0) & (t >= 0) & (s + t <= 1) & (r >= 0) & (r <= 1)]


def between(on, found):
    """{(body, body): how many of the crossings `found` lie between them}, the lower number first."""
    pairs = np.sort(np.stack([on.body[on.edges[found[:, 0], 0]], on.body[on.faces[found[:, 1], 0]]], 1), axis=1)
    kinds, count = np.unique(pairs, axis=0, return_counts=True)
    return {(int(a), int(b)): int(n) for (a, b), n in zip(kinds, count)}


def winding(points, V, F):
    """How often a surface goes round each point: 1 inside a closed one, 0 outside, between where it is open."""
    out, corners = np.zeros(len(points)), V[F]
    if (kernel := touch._kernel("winding")) is not None:
        full = np.zeros((-(-len(F) // 8) * 8, 9))  # eights of them, filled up with faces of no size
        full[: len(F)] = corners.reshape(-1, 9)
        T = np.ascontiguousarray(full.reshape(-1, 8, 9).transpose(0, 2, 1))
        points, some = np.ascontiguousarray(points, float), max(1, 500_000 // max(len(F), 1))
        parallel.tmap(lambda s: kernel(points, T, len(T), s.start, s.stop, out), parallel.runs(len(points), some))
        return out
    for at in range(0, len(points), 256):
        a, b, c = np.moveaxis(corners[None] - points[at : at + 256, None, None], 2, 0)
        la, lb, lc = (np.linalg.norm(q, axis=2) for q in (a, b, c))
        dot = lambda x, y: np.einsum("nfi,nfi->nf", x, y)  # noqa: E731
        size = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb
        out[at : at + 256] = np.arctan2(dot(a, np.cross(b, c)), size).sum(1) / (2 * np.pi)
    return out


def depths(on, P, found):
    """{(body a, body b): metres} by which the points of a lie inside b, at most, for bodies whose surfaces cross. The
    surface between the points may lie deeper."""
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
