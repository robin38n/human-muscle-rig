from dataclasses import dataclass

import numpy as np

from .. import meshops
from . import measure, touch

GAP = 0.0003
LOOK = 0.003
ROUNDS = 600
AGAIN = 5
PATIENCE = 150
LARGE = 0.0005
MOST = 0.002
RELAX = 0.6
FACING = -0.2
SMOOTH = 0.05
BACK = 0.02


@dataclass
class Apart:
    V: np.ndarray
    rounds: int
    before: int
    left: dict
    nearest: float


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _unit(n):
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)


def _normals(x, faces, sides, size):
    corners = x[faces]
    ways = np.roll(corners, -1, axis=1) - corners
    face = _unit(np.cross(ways[:, 0], ways[:, 1]))
    point, edge = np.zeros_like(x), np.zeros((size, 3))
    for k in range(3):
        angle = np.arccos(np.clip(-_dot(_unit(ways[:, k]), _unit(ways[:, k - 1])), -1, 1))
        for i in range(3):
            point[:, i] += np.bincount(faces[:, k], angle * face[:, i], len(x))
            edge[:, i] += np.bincount(sides[:, k], face[:, i], len(edge))
    return face, _unit(point), _unit(edge)


def _moving_normals(on, x, sides):
    fixed = on.rigid > 0
    if not fixed.any() or (fixed[on.edges[:, 0]] != fixed[on.edges[:, 1]]).any():
        return lambda X: _normals(X, on.faces, sides, len(on.edges))
    points = np.flatnonzero(~fixed)
    faces = np.flatnonzero(~fixed[on.faces[:, 0]])
    edges = np.flatnonzero(~fixed[on.edges[:, 0]])
    local = np.searchsorted(points, on.faces[faces])
    numbers = np.searchsorted(edges, sides[faces])
    directions = _normals(x, on.faces, sides, len(on.edges))

    def moved(X):
        fresh = _normals(X[points], local, numbers, len(edges))
        for full, at, now in zip(directions, (faces, points, edges), fresh):
            full[at] = now
        return directions

    return moved


def _apart(kind, x, pairs, share, ours, theirs, gap):
    way = np.einsum("nk,nki->ni", share, x[pairs])
    far = np.linalg.norm(way, axis=1)
    side = np.where(_dot(way, theirs) >= 0, 1.0, -1.0)
    out = np.where((far > 1e-9)[:, None], (side / np.maximum(far, 1e-300))[:, None] * way, theirs)
    if kind == touch.FACE:
        says = (side > 0) | (_dot(ours, theirs) < FACING)
    else:
        least = np.where(side > 0, 0.0, 0.5)
        says = (_dot(out, theirs) > least) & (_dot(out, ours) < -least)
    says &= far <= LOOK
    return share, out, np.where(says, np.maximum(gap - side * far, 0.0), 0.0), np.where(says, far, np.inf)


def _face_pushes(on, x, pairs, faces, sides, normals, gap):
    face, point, edge = normals
    _, share, which = touch.nearest(touch.FACE, x, pairs)
    theirs = face[faces].copy()
    for k in range(3):
        theirs[which == k] = point[pairs[which == k, 1 + k]]
        theirs[which == 3 + k] = edge[sides[faces[which == 3 + k], k]]
    share, out, missing, far = _apart(touch.FACE, x, pairs, share, point[pairs[:, 0]], theirs, gap)
    its = on.body[pairs[:, 1]]
    order = np.lexsort((far, its, pairs[:, 0]))
    first = np.ones(len(order), bool)
    first[1:] = (np.diff(pairs[order, 0]) != 0) | (np.diff(its[order]) != 0)
    keep = order[first]
    return pairs[keep], share[keep], out[keep], missing[keep]


def _edge_pushes(x, pairs, edges, normals, gap):
    _, share, which = touch.nearest(touch.EDGE, x, pairs)
    pairs, edges, share = pairs[which == 8], edges[which == 8], share[which == 8]
    share, out, missing, _ = _apart(touch.EDGE, x, pairs, share, normals[2][edges[:, 0]], normals[2][edges[:, 1]], gap)
    return pairs, share, out, missing


def separate(V, on, gap=GAP, rounds=ROUNDS, log=None, most=MOST):
    x, loose = np.array(V, dtype=np.float64), np.where(on.rigid > 0, 0.0, 1.0)
    before = len(measure.crossings(on, x))
    key = lambda e: np.minimum(e[..., 0], e[..., 1]) * len(x) + np.maximum(e[..., 0], e[..., 1])  # noqa: E731
    sides = np.stack([np.searchsorted(key(on.edges), key(on.faces[:, s])) for s in ([0, 1], [1, 2], [2, 0])], axis=1)
    beside, n = meshops.neighbour_mean(on.edges, len(x)), 0
    moved = _moving_normals(on, x, sides)
    best, fewest, since = x.copy(), np.inf, 0
    for n in range(rounds):
        if n % AGAIN == 0:
            faces, edges, a, b = touch.near(on, x, LOOK)
            other = on.body[faces[:, 0]] != on.body[faces[:, 1]]
            faces, a = np.ascontiguousarray(faces[other]), a[other]
            other = on.body[edges[:, 0]] != on.body[edges[:, 2]]
            edges, b = np.ascontiguousarray(edges[other]), b[other]
        normals = moved(x)
        moves, weight, worst, tight = np.zeros_like(x), np.zeros(len(x)), 0.0, 0
        pushes = _face_pushes(on, x, faces, a[:, 1], sides, normals, gap), _edge_pushes(x, edges, b, normals, gap)
        for pairs, share, out, missing in pushes:
            some = missing > 0
            pairs, share, out, missing = pairs[some], share[some], out[some], missing[some]
            if not len(pairs):
                continue
            worst = max(worst, float(missing.max()))
            tight += int((missing > gap / 2).sum())
            give = (loose[pairs] * share**2).sum(1)
            step = np.where(give > 0, missing / np.maximum(give, 1e-300), 0.0)
            for k in range(4):
                heavy = np.abs(share[:, k]) * loose[pairs[:, k]]
                for i in range(3):
                    moves[:, i] += np.bincount(pairs[:, k], heavy * step * share[:, k] * out[:, i], len(x))
                weight += np.bincount(pairs[:, k], heavy, len(x))
        if n % AGAIN == 0:
            count = len(measure.crossings(on, x))
            score = count + tight / 10 + worst / gap / 1000
            if score < fewest:
                best, fewest, since = x.copy(), score, n
            if log and n % 50 == 0:
                log(f"  round {n}: {count} crossings, {worst * 1e3:.2f} mm missing at most")
            if (not count and worst <= 0.1 * gap) or n - since > PATIENCE:
                break
        moves *= np.where(weight > 0, RELAX / np.maximum(weight, 1e-300), 0.0)[:, None]
        size = np.linalg.norm(moves, axis=1, keepdims=True)
        U = x - V + moves * np.minimum(1.0, LARGE / np.maximum(size, 1e-300))
        U += loose[:, None] * SMOOTH * (beside @ U - U)
        U -= (loose * (weight == 0) * BACK)[:, None] * U
        x = V + U * np.minimum(1.0, most / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-300))
    x = best
    left = measure.crossings(on, x)
    faces, edges, *_ = touch.near(on, x, 2 * gap)
    near = [touch.distances(kind, x, pairs) for kind, pairs in ((touch.FACE, faces), (touch.EDGE, edges))]
    nearest = min((float(d.min()) for d in near if len(d)), default=np.inf)
    return Apart(x, n + 1, before, measure.between(on, left), nearest)
