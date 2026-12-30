import numpy as np
from scipy import ndimage

from . import meshops, native, parallel, voxel

CELL = 2
LOOK = 0.006
ALONG = 0.006
RIM = (0.03, 0.10)
END = (0.35, 0.60)
BAND = 3.0
BLUR = 1.6
FAULT = 4e-6
GAIN = 1e-6
THIN = 0.0012
SLIVER = 20e-6
OVER = 100e-6
LOW, SHORT = 0.0006, 0.002
REACH = 0.002, 0.004, 0.006
ROUND = 8
TURNS = 4
SNAP = 0.0008
TURNED, SPLIT = 0.025, 0.030
RIPPLE, WAVE = 0.0001, 0.006
CRUMB = 0.02
SOME = 20_000
SAMPLES = np.array([[1 / 3, 1 / 3, 1 / 3], [2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])


def _ramp(t, ends):
    t = np.clip((t - ends[0]) / (ends[1] - ends[0]), 0, 1)
    return t * t * (3 - 2 * t)


def _runs(V, F, grid):
    h, shape = grid.h * CELL, tuple(-(-n // CELL) + 1 for n in grid.shape)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = np.linalg.norm(n, axis=1)
    n = n / np.maximum(area, 1e-15)[:, None]
    at = ((V[F].mean(axis=1) - grid.origin) / h).astype(int)
    at = np.ravel_multi_index(np.clip(at, 0, np.array(shape) - 1).T, shape)
    held = np.zeros(np.prod(shape), bool)
    held[at] = True
    held = ndimage.binary_dilation(held.reshape(shape), np.ones((3, 3, 3)))
    turns = np.empty((held.sum(), 3, 3))
    for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)):
        share = np.bincount(at, area * n[:, i] * n[:, j], held.size).reshape(shape).astype(np.float32)
        turns[:, i, j] = turns[:, j, i] = ndimage.gaussian_filter(share, LOOK / h, mode="constant", truncate=3)[held]
    values, ways = np.linalg.eigh(turns)
    values = np.maximum(values, 0) / np.maximum(values.sum(axis=1, keepdims=True), 1e-30)
    rim = _ramp(values[:, 1], RIM) * (1 - _ramp(values[:, 0] / np.maximum(values[:, 1], 1e-9), END))
    index = np.full(shape, -1)
    index[held] = np.arange(len(ways))
    return index, ways[:, :, 0], rim


def _at(field, places):
    return ndimage.map_coordinates(field, places.T, order=1, mode="nearest")


def _total(field, index, ways, at, weight):
    total, last = weight[0] * field[tuple(at.T)], np.array(field.shape) - 1
    in_rust = native.compiled("evened", "along") if field.dtype == np.float32 else None
    if in_rust:
        given = np.ascontiguousarray(field), field.shape, index, index.shape, CELL, ways, at, weight, total
        parallel.tmap(lambda part: in_rust(*given, part.start, part.stop), parallel.runs(len(at), SOME))
        return total
    for sign in (1.0, -1.0):
        place, way = at.astype(float), sign * ways[index[tuple((at // CELL).T)]]
        for k in range(1, len(weight)):
            place += way
            total += weight[k] * _at(field, place)
            there = index[tuple(np.clip(np.rint(place).astype(int), 0, last).T // CELL)]
            on = ways[there]
            turn = on[:, 0] * way[:, 0] + on[:, 1] * way[:, 1] + on[:, 2] * way[:, 2]
            way = np.where(((there >= 0) & (np.abs(turn) > 0.7))[:, None], on * np.sign(turn)[:, None], way)
    return total


def along_rims(field, grid, level, V, F, along=ALONG):
    index, ways, rim = _runs(V, F, grid)
    at = np.argwhere(np.abs(field - level) < BAND * grid.h)
    cell = index[tuple((at // CELL).T)]
    use = (cell >= 0) & (rim[cell] > 0.02)
    at, cell = at[use], cell[use]
    own = field[tuple(at.T)]
    steps = np.arange(int(np.ceil(2.2 * along / grid.h)) + 1)
    weight = np.exp(-0.5 * (steps * grid.h / along) ** 2)
    total = _total(field, index, np.ascontiguousarray(ways), np.ascontiguousarray(at), weight)
    out = field.copy()
    out[tuple(at.T)] = own + rim[cell] * (total / (2 * weight.sum() - weight[0]) - own)
    return _with_necks(field, out, level)


def _with_necks(field, out, level):
    left, parts = voxel.labelled(out < level)
    if parts < 2:
        return out
    whole, _ = voxel.labelled(field < level)
    size = np.bincount(whole.ravel())
    size[0] = 0
    broken_from = ndimage.maximum(size[whole], left, np.arange(parts + 1))
    crumb = (left > 0) & (np.bincount(left.ravel()) < CRUMB * broken_from)[left]
    left[crumb] = 0
    out[crumb] = 2 * level - out[crumb]
    lost, count = voxel.labelled((field < level) & (out >= level))
    if not count:
        return out
    each = np.arange(1, count + 1)
    last = ndimage.maximum(ndimage.maximum_filter(left, 3), lost, each)
    first = ndimage.minimum(ndimage.minimum_filter(np.where(left > 0, left, parts + 1), 3), lost, each)
    neck = np.isin(lost, each[last > first])
    if not neck.any():
        return out
    share = ndimage.gaussian_filter(ndimage.binary_dilation(neck, iterations=4).astype(np.float32), 1)
    return out + share * (field - out)


def ripple(x, y, z):
    turn = 2 * np.pi / WAVE
    return RIPPLE * np.cos(turn * x) * np.sin(turn * y) * np.sin(turn * z)


class Surface:
    def __init__(self, field, grid, level):
        self.field, self.grid, self.level = field, grid, level
        self.blurred = voxel.smoothed(field, BLUR)

    def _slope(self, field, places):
        ahead, behind = ([_at(field, places + side * step) for step in np.eye(3)] for side in (1, -1))
        return np.stack([a - b for a, b in zip(ahead, behind)], axis=1) / 2

    def normals(self, points):
        slope = self._slope(self.blurred, self.grid.index(points.reshape(-1, 3)))
        return (slope / np.maximum(np.linalg.norm(slope, axis=1, keepdims=True), 1e-12)).reshape(points.shape)

    def onto(self, points, rounds=3):
        places = self.grid.index(points)
        for _ in range(rounds):
            slope, off = self._slope(self.field, places), _at(self.field, places) - self.level
            step = (off / np.maximum((slope**2).sum(axis=1), 0.1 * self.grid.h**2))[:, None] * slope
            places -= step / np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1)
        return self.grid.world(places)

    def misfit(self, corners):
        n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        twice = np.linalg.norm(n, axis=1)
        wanted = self.normals(np.einsum("sk,nkx->nsx", SAMPLES, corners))
        off = 2 - 2 * np.einsum("nx,nsx->n", n / np.maximum(twice, 1e-15)[:, None], wanted) / len(SAMPLES)
        longest = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
        thin = np.maximum(1 - twice / np.maximum(longest, 1e-12) / THIN, 0)
        return twice / 2 * off + SLIVER * thin**2 + OVER * (off > 2)


def short(V, F, surface, longest=SPLIT):
    edges, which = meshops.edges_of(F)
    count = len(V)
    V, F = meshops.halved(V, F, edges, which, np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1) > longest)
    V[count:] = surface.onto(V[count:])
    return V, F


def lined(V, F, x):
    near = np.abs(V[:, 0] - x) < SNAP
    V = V.copy()
    V[near, 0] = x
    edges, which = meshops.edges_of(F)
    a, b = V[edges[:, 0]], V[edges[:, 1]]
    over = (a[:, 0] - x) * (b[:, 0] - x) < 0
    share = (x - a[over, 0]) / (b[over, 0] - a[over, 0])
    count = len(V)
    V, F = meshops.halved(V, F, edges, which, over)
    V[count:] = a[over] + share[:, None] * (b[over] - a[over])
    V[count:, 0] = x
    return V, F


def half(V, F):
    V, F = lined(V, F, 0.0)
    x = V[F][:, :, 0]
    return meshops.compact(V, F[(x <= 0).all(axis=1) & (x < 0).any(axis=1)])


def _turned(V, F, surface, cost):
    F, cost = F.copy(), cost.copy()
    while True:
        edges, which = meshops.edges_of(F)
        order = np.argsort(which.ravel(), kind="stable")
        count = np.bincount(which.ravel(), minlength=len(edges))
        first = (np.cumsum(count) - count)[count == 2]
        (t, k), (u, m) = (np.divmod(order[at], 3) for at in (first, first + 1))
        a, b, c, d = F[t, k], F[t, (k + 1) % 3], F[t, (k + 2) % 3], F[u, (m + 2) % 3]
        pair = np.minimum(c, d) * len(V) + np.maximum(c, d)
        free = (F[u, m] == b) & (c != d) & ~np.isin(pair, edges[:, 0] * len(V) + edges[:, 1])
        free &= np.linalg.norm(V[c] - V[d], axis=1) < np.maximum(TURNED, np.linalg.norm(V[a] - V[b], axis=1))
        t, u, pair = t[free], u[free], pair[free]
        new = np.stack([np.stack([a, d, c], axis=1)[free], np.stack([d, b, c], axis=1)[free]])
        costs = np.stack([surface.misfit(V[faces]) for faces in new])
        gain = cost[t] + cost[u] - costs.sum(axis=0)
        best = np.argsort(-gain, kind="stable")
        best = best[gain[best] > GAIN]
        taken, some = set(), []
        for i, *keys in zip(best.tolist(), t[best].tolist(), u[best].tolist(), (-1 - pair[best]).tolist()):
            if taken.isdisjoint(keys):
                taken.update(keys)
                some.append(i)
        if not some:
            return F, cost
        F[t[some]], F[u[some]] = new[0][some], new[1][some]
        cost[t[some]], cost[u[some]] = costs[0][some], costs[1][some]


def _around(points, normals):
    side = np.cross(normals, np.eye(3)[np.abs(normals).argmin(axis=1)])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up, angle = np.cross(normals, side), np.arange(ROUND) * 2 * np.pi / ROUND
    ring = np.cos(angle)[:, None, None] * side + np.sin(angle)[:, None, None] * up
    return np.concatenate([points[None], *(points + reach * ring for reach in REACH)])


def _set_right(V, F, surface, cost, held):
    corner = np.argsort(F.ravel(), kind="stable")
    count = np.bincount(F.ravel(), minlength=len(V))
    start = np.cumsum(count) - count
    load = np.bincount(F.ravel(), np.repeat(cost, 3), len(V))
    busy, some = held.copy(), []
    for i in np.argsort(-load, kind="stable"):
        if load[i] < FAULT:
            break
        faces = corner[start[i] : start[i] + count[i]] // 3
        if not busy[i]:
            busy[F[faces]] = True
            some.append(i)
    if not some:
        return V, False
    some = np.array(some)
    places = _around(V[some], surface.normals(V[some]))
    places[1:] = surface.onto(places[1:].reshape(-1, 3)).reshape(places[1:].shape)
    own = np.repeat(np.arange(len(some)), count[some])
    ring = np.concatenate([corner[start[i] : start[i] + count[i]] for i in some])
    corners = np.repeat(V[F[ring // 3]][None], len(places), axis=0)
    corners[:, np.arange(len(ring)), ring % 3] = places[:, own]
    costs = surface.misfit(corners.reshape(-1, 3, 3)).reshape(len(places), -1)
    costs = np.stack([np.bincount(own, row, len(some)) for row in costs])
    best = costs.argmin(axis=0)
    better = costs[0] - costs[best, np.arange(len(some))] > GAIN
    V = V.copy()
    V[some[better]] = places[best, np.arange(len(some))][better]
    return V, better.any()


def _joined(V, F, surface, held):
    V, F = V.copy(), F.copy()
    while True:
        edges, which = meshops.edges_of(F)
        long = np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1)
        low = 2 * meshops.face_areas(V, F) < LOW * long[which].max(axis=1)
        some = np.unique(which[low, long[which[low]].argmin(axis=1)])
        some = some[long[some] < SHORT]
        corner = np.argsort(F.ravel(), kind="stable")
        count = np.bincount(F.ravel(), minlength=len(V))
        start = np.cumsum(count) - count
        busy, gone = np.zeros(len(V), bool), np.zeros(len(F), bool)
        for e in some[np.argsort(long[some], kind="stable")]:
            a, b = edges[e]
            if held[a] and held[b]:
                continue
            of_a, of_b = (corner[start[i] : start[i] + count[i]] // 3 for i in (a, b))
            both, ring = np.intersect1d(of_a, of_b), np.union1d(of_a, of_b)
            if busy[F[ring]].any() or len(np.intersect1d(F[of_a], F[of_b])) != 2 + len(both):
                continue
            place = V[a] if held[a] else V[b] if held[b] else surface.onto((V[a] + V[b])[None] / 2)[0]
            left = np.setdiff1d(ring, both)
            faces = np.where(F[left] == b, a, F[left])
            if len(np.unique(np.sort(faces, axis=1), axis=0)) < len(faces):
                continue
            corners = np.where((faces == a)[:, :, None], place, V[faces])
            if surface.misfit(corners).sum() > surface.misfit(V[F[ring]]).sum():
                continue
            busy[F[ring]] = gone[both] = True
            V[a], held[a] = place, held[a] or held[b]
            F[left] = faces
        if not gone.any():
            return meshops.compact(V, F)
        F = F[~gone]


def settled(V, F, surface, held):
    for _ in range(TURNS):
        F, cost = _turned(V, F, surface, surface.misfit(V[F]))
        V, more = _set_right(V, F, surface, cost, held)
        if not more:
            break
    V, F = _joined(V, F, surface, held.copy())
    return V, _turned(V, F, surface, surface.misfit(V[F]))[0]
