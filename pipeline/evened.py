import numpy as np

from . import holes, meshops, native, parallel, solvers, voxel

CELL = 2
LOOK = 0.006
ALONG = 0.006
RIM = (0.03, 0.10)
END = (0.35, 0.60)
BAND = 3.0
BLUR = 1.6
BESIDE = 5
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


def blurred(field, sigma, truncate):
    radius = int(truncate * sigma + 0.5)
    share = np.exp(-0.5 / (sigma * sigma) * np.arange(-radius, radius + 1) ** 2)
    share /= share.sum()
    lead = 3 - field.ndim
    field = np.ascontiguousarray(field, np.float32)[(None,) * lead]
    strides = np.array([field[0].size, field.shape[2], 1])
    out, smooth = np.empty(field.shape, np.float32), native.compiled("voxel", "smoothed_singles")
    for n, axis in enumerate(range(lead, 3)):
        across = 1 if axis == 0 else 0
        beside = 3 - axis - across
        place = np.pad(np.arange(field.shape[axis]), radius, mode="edge")
        given = out if n else field, strides[[across, axis, beside]], place, share, out, field.shape[beside]
        smooth(*given, 0, field.shape[across])
    return out[(0,) * lead]


def _flat(at, shape):
    return at @ [shape[1] * shape[2], shape[2], 1]


def _runs(V, F, grid):
    h, shape = grid.h * CELL, tuple(-(-n // CELL) + 1 for n in grid.shape)
    held, shares = np.zeros(np.prod(shape), bool), np.zeros((np.prod(shape), 6))
    facing = native.compiled("evened", "facing")
    facing(np.ascontiguousarray(V, np.float64), np.ascontiguousarray(F, np.int64), grid.origin, h, shape, held, shares)
    some, held = np.flatnonzero(held), voxel.highest(held.reshape(shape), 3)
    near, share = np.pad(held, 1), np.zeros(np.add(shape, 2), np.float32)
    given = _flat(np.stack(np.unravel_index(some, shape), axis=1) + 1, near.shape)
    asked = np.flatnonzero(near)
    turns = np.empty((len(asked), 3, 3))
    for k, (i, j) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
        share.ravel()[given] = shares[some, k]
        turns[:, i, j] = turns[:, j, i] = voxel.smoothed_near(share, LOOK / h, near, "nearest", 3).ravel()[asked]
    values, ways = solvers.symmetric_ways(turns)
    values = np.maximum(values, 0) / np.maximum(values.sum(axis=1, keepdims=True), 1e-30)
    rim = _ramp(values[:, 1], RIM) * (1 - _ramp(values[:, 0] / np.maximum(values[:, 1], 1e-9), END))
    index = np.full(shape, -1)
    index[held] = np.arange(len(rim))
    return index, ways[:, 0], rim


def _beside_rims(field, level, band, index, rim, least):
    near = native.compiled("evened", "beside_rims")
    at = np.empty((field.size // 8, 3), np.int64)
    given = field, field.shape, level, band, index, index.shape, CELL, rim, least
    while (many := near(*given, at)) > len(at):
        at = np.empty((many, 3), np.int64)
    return at[:many].copy()


def _total(field, index, ways, at, weight):
    total = weight[0] * field[tuple(at.T)]
    along = native.compiled("evened", "along")
    given = np.ascontiguousarray(field), field.shape, index, index.shape, CELL, ways, at, weight, total
    parallel.tmap(lambda part: along(*given, part.start, part.stop), parallel.runs(len(at), SOME))
    return total


def along_rims(field, grid, level, V, F, along=ALONG):
    field = np.ascontiguousarray(field, np.float32)
    index, ways, rim = _runs(V, F, grid)
    at = _beside_rims(field, level, BAND * grid.h, index, rim, 0.02)
    cell = index.ravel()[_flat(at // CELL, index.shape)]
    place = _flat(at, field.shape)
    own = field.ravel()[place]
    steps = np.arange(int(np.ceil(2.2 * along / grid.h)) + 1)
    weight = np.exp(-0.5 * (steps * grid.h / along) ** 2)
    total = _total(field, index, np.ascontiguousarray(ways), at, weight)
    out = field.copy()
    out.ravel()[place] = own + rim[cell] * (total / (2 * weight.sum() - weight[0]) - own)
    return holes.kept(field, _without_crumbs(field, out, level), level, grid.h)


def _without_crumbs(field, out, level):
    left, parts = voxel.labelled(voxel.below(out, level))
    if parts < 2:
        return out
    whole, many = voxel.labelled(voxel.below(field, level))
    size = np.bincount(whole.ravel()[np.flatnonzero(whole)], minlength=many + 1)
    some = np.flatnonzero(left)
    own, broken_from = left.ravel()[some], np.zeros(parts + 1, size.dtype)
    np.maximum.at(broken_from, own, size[whole.ravel()[some]])
    crumbs = some[(np.bincount(own, minlength=parts + 1) < CRUMB * broken_from)[own]]
    out.ravel()[crumbs] = 2 * level - out.ravel()[crumbs]
    return out


def ripple(x, y, z):
    turn = 2 * np.pi / WAVE
    return RIPPLE * np.cos(turn * x) * np.sin(turn * y) * np.sin(turn * z)


def rippled(field, grid, level):
    x, y, z = (grid.centers(a) for a in range(3))
    turn, field = 2 * np.pi / WAVE, np.ascontiguousarray(field, np.float32)
    lines, out = RIPPLE * np.cos(turn * x)[:, None] * np.sin(turn * y), np.empty(field.shape, np.float32)
    native.compiled("evened", "rippled")(field, level, np.ascontiguousarray(lines), np.sin(turn * z), out)
    return out


class Surface:
    def __init__(self, field, grid, level):
        self.field, self.grid, self.level = field, grid, level
        inner, outer = (voxel.below(field, level + side * BESIDE * grid.h) for side in (-1, 1))
        self.blurred = voxel.smoothed_near(field, BLUR, outer & ~inner)

    def _of_blurred(self, read):
        found = read(self.blurred)
        if np.isnan(found).any():
            self.blurred = voxel.smoothed(self.field, BLUR)
            found = read(self.blurred)
        return found

    def _slope(self, field, places):
        places = np.ascontiguousarray(places, np.float64)
        out = np.empty((len(places), 3), np.float32)
        native.compiled("evened", "slopes")(np.ascontiguousarray(field), field.shape, places, out)
        return out

    def normals(self, points):
        places = self.grid.index(points.reshape(-1, 3))
        slope = self._of_blurred(lambda blurred: self._slope(blurred, places))
        return (slope / np.maximum(np.linalg.norm(slope, axis=1, keepdims=True), 1e-12)).reshape(points.shape)

    def onto(self, points, rounds=3):
        places = self.grid.index(points)
        for _ in range(rounds):
            slope, off = self._slope(self.field, places), voxel.interpolated(self.field, places.T) - self.level
            step = (off / np.maximum((slope**2).sum(axis=1), 0.1 * self.grid.h**2))[:, None] * slope
            places -= step / np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1)
        return self.grid.world(places)

    def misfit(self, corners):
        corners, lo = np.ascontiguousarray(corners, np.float64), np.asarray(self.grid.lo, np.float64)
        samples = np.ascontiguousarray(SAMPLES.reshape(-1, 2, 3).swapaxes(1, 2))
        given = self.field.shape, self.grid.h, lo, corners, samples, THIN, SLIVER, OVER

        def read(blurred):
            out = np.empty(len(corners))
            native.compiled("evened", "misfit")(blurred, *given, out)
            return out

        return self._of_blurred(read)


def short(V, F, surface, longest=SPLIT):
    edges, which = meshops.edges_of(F)
    count = len(V)
    V, F = meshops.halved(V, F, edges, which, np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1) > longest)
    V[count:] = surface.onto(V[count:])
    return V, F


def finer(V, F, surface, bends):
    for places, within, longest in bends:
        while True:
            edges, which = meshops.edges_of(F)
            ends = V[edges]
            near = np.linalg.norm(ends.mean(axis=1)[:, None] - places, axis=2).min(axis=1) < within
            long = near & (np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1) > longest)
            if not long.any():
                break
            count = len(V)
            V, F = meshops.halved(V, F, edges, which, long)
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


def _forget(turned, which, faces):
    beside = np.zeros(which.max() + 1, bool)
    beside[which[faces]] = True
    turned[beside[which].ravel()] = np.nan


def _turned(V, F, surface, cost, turned):
    F, cost = F.copy(), cost.copy()
    while True:
        edges, which = meshops.edges_of(F)
        order = np.argsort(which.ravel(), kind="stable")
        count = np.bincount(which.ravel(), minlength=len(edges))
        first = (np.cumsum(count) - count)[count == 2]
        (t, k), (u, m) = (np.divmod(order[at], 3) for at in (first, first + 1))
        a, b, c, d = F[t, k], F[t, (k + 1) % 3], F[t, (k + 2) % 3], F[u, (m + 2) % 3]
        pair = np.minimum(c, d) * len(V) + np.maximum(c, d)
        there = edges[:, 0] * len(V) + edges[:, 1]
        free = (F[u, m] == b) & (c != d) & (there[np.searchsorted(there[:-1], pair)] != pair)
        free &= np.linalg.norm(V[c] - V[d], axis=1) < np.maximum(TURNED, np.linalg.norm(V[a] - V[b], axis=1))
        t, u, pair, side = t[free], u[free], pair[free], order[first][free]
        new = np.stack([np.stack([a, d, c], axis=1)[free], np.stack([d, b, c], axis=1)[free]])
        unknown = np.isnan(turned[side, 0])
        turned[side[unknown]] = surface.misfit(V[new[:, unknown]].reshape(-1, 3, 3)).reshape(2, -1).T
        costs = turned[side].T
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
        _forget(turned, which, [*t[some], *u[some]])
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
    corners = np.repeat(V[F[ring // 3]][None], len(places) - 1, axis=0)
    corners[:, np.arange(len(ring)), ring % 3] = places[1:, own]
    costs = np.concatenate([cost[ring // 3], surface.misfit(corners.reshape(-1, 3, 3))]).reshape(len(places), -1)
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
    cost, turned = surface.misfit(V[F]), np.full((F.size, 2), np.nan)
    for _ in range(TURNS):
        F, cost = _turned(V, F, surface, cost, turned)
        before, (V, more) = V, _set_right(V, F, surface, cost, held)
        if not more:
            break
        faces = np.flatnonzero((V != before).any(axis=1)[F].any(axis=1))
        _forget(turned, meshops.edges_of(F)[1], faces)
        cost[faces] = surface.misfit(V[F[faces]])
    many = len(F)
    V, F = _joined(V, F, surface, held.copy())
    if len(F) < many:
        cost, turned = surface.misfit(V[F]), np.full((F.size, 2), np.nan)
    return V, _turned(V, F, surface, cost, turned)[0]
