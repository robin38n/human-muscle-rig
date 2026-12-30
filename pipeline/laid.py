from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.optimize import nnls
from scipy.spatial import cKDTree

from . import meshops, native, parallel, strung, voxel

H = 0.004
ROOM = 0.05
SHORT = 0.35
VOLUME = 6.0, 2.0
ASLANT = 0.5
TOGETHER = 2.0
CONTACT = 2e6, 1.2e4
FAIR, OUT = 3.0, 0.004
LEAST, MOST, SLACK = 0.0005, 0.0015, 0.001
OUTSIDE = 0.6, 0.003
TOUCH = 0.0025
BESIDE = 0.010
LIES = 0.004
ACROSS = 0.03
FACING = -0.2
MOVES = 0.85
STEPS = (300, (6, 4), 150)
ROUNDS = 5
PACE = (0.02, 0.012)
EDGE_COLUMN = 0.005
LEVELS_FROM, LEVELS_AT_MOST = 0.01, 0.03
FULLY_DRAWN_UP, FAR_AWAY = 30, 0.05
SHOWN_BESIDE, OFF_RIBS, OFF_COVER, COVER_THICK = 0.006, 0.002, 0.0015, 0.012
FOLLOWS_THE_LIFT, ALIKE_ALONG_THE_EDGE = 2.0, 60.0
PULL, PRESS = 300.0, 6.0
MIDDLE = np.full((1, 3), 1 / 3)
SPREAD = np.concatenate([MIDDLE, *(np.eye(3) * (a - b) + b for a, b in ((2 / 3, 1 / 6), (0.1, 0.45)))])


class Beneath:
    def __init__(self, meshes, matrices, lo, hi, closed, trunk):
        V, F = meshops.merge([(P, faces) for P, faces, _ in meshes])
        W = sparse.csr_matrix(np.concatenate([W for *_, W in meshes]))
        lo, hi = np.array(lo, float), np.array(hi, float)
        if trunk:
            lo[0], hi[0] = min(lo[0], V[:, 0].min() - 2 * H), 0.0
        self.grid = voxel.Grid.around(lo, hi, H, pad=0)
        if trunk:
            self.grid = voxel.Grid(self.grid.lo, (-self.grid.lo[0], *self.grid.shape[1:]), H)

        def field(M):
            occupied = voxel.surface(posed(V, W, M), F, self.grid)
            if trunk:
                occupied = np.concatenate([occupied, occupied[::-1]])
            shut = voxel.within(occupied, closed, H)
            if trunk:
                shut = voxel.filled(shut)
            solid = ~voxel.within(~shut, closed, H)
            return voxel.sdf(solid, H)[: self.grid.shape[0] + 1 if trunk else None]

        self.fields = np.stack(parallel.tmap(field, matrices))

    def __call__(self, x, part=slice(None)):
        fields = self.fields[part]
        poses, *shape = fields.shape
        at = [np.clip(axis, 0, size - 1.001) for axis, size in zip(np.moveaxis(self.grid.index(x), -1, 0), shape)]
        cell = [axis.astype(np.int64) for axis in at]
        u, v, w = (axis - whole for axis, whole in zip(at, cell))
        across = shape[1] * shape[2], shape[2], 1
        first = np.arange(poses) * (shape[0] * across[0]) + sum(whole * step for whole, step in zip(cell, across))
        values = fields.reshape(-1)

        def between(corner):
            begin = values[corner]
            rise = values[corner + across[0]] - begin
            return begin + u * rise, rise

        (a, ax), (b, bx) = between(first), between(first + across[1])
        (c, cx), (d, dx) = between(first + 1), between(first + across[1] + 1)
        ab, cd = b - a, d - c
        near, far = a + v * ab, c + v * cd
        slope, rise = np.empty(x.shape), far - near
        slope[..., 0] = (1 - w) * (ax + v * (bx - ax)) + w * (cx + v * (dx - cx))
        slope[..., 1] = (1 - w) * ab + w * cd
        slope[..., 2] = rise
        return near + w * rise, slope / H


def _in_c():
    whole, real, wholes, reals = native.WHOLE, native.REAL, native.WHOLES, native.REALS
    singles, truths = (np.ctypeslib.ndpointer(kind, flags="C_CONTIGUOUS") for kind in (np.float32, bool))
    takes = {
        "sprung": [whole] * 2 + [reals] * 4,
        "crossed": [whole] * 2 + [wholes, reals, reals],
        "pressed": [whole] * 2 + [singles, wholes, wholes, real, real] + [reals] * 3 + [truths, real, real, reals],
    }
    steps = {name: native.compiled("laid", name, *kinds) for name, kinds in takes.items()}
    return SimpleNamespace(**steps) if all(steps.values()) else None


def posed(V, W, M):
    W = sparse.csr_matrix(W).tocoo()
    moved = np.einsum("nij,nj->ni", M[W.col, :3, :3], V[W.row]) + M[W.col, :3, 3]
    return np.stack([np.bincount(W.row, W.data * moved[:, a], minlength=len(V)) for a in range(3)], axis=1)


def _times(much, ways):
    return ways * np.repeat(much, 3, axis=1).reshape(ways.shape)


class Sheet:
    def __init__(self, parts, touches=MIDDLE):
        self.in_c = _in_c()
        self.V, self.F = V, F = meshops.merge(parts)
        n = len(V)
        self.normals = meshops.vertex_normals(V, F)
        part = np.repeat(np.arange(len(parts)), [len(P) for P, _ in parts])
        faces = meshops.face_areas(V, F)
        self.area = np.bincount(F.ravel(), np.repeat(faces / 3, 3), n)
        edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        edges, back = np.unique(edges, axis=0, return_inverse=True)
        along = np.bincount(back.ravel(), np.tile(faces / 3, 3))
        tree = cKDTree(V)
        beside = tree.query_pairs(TOUCH, output_type="ndarray")
        beside = beside[part[beside[:, 0]] != part[beside[:, 1]]]
        self.through = through = self._through(tree)
        rows, k = np.arange(len(through)), len(through)
        self.across = sparse.csr_matrix(
            (np.repeat([1.0, -1.0], k), (np.tile(rows, 2), through.T.ravel())), shape=(k, n)
        )
        fan = sparse.csr_matrix((np.ones(3 * len(F)), (F.ravel(), np.repeat(np.arange(len(F)), 3))), shape=(n, len(F)))
        fan = fan[through[:, 0]]
        size = np.linalg.norm(fan @ np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
        self.fan = sparse.diags(1 / np.maximum(size, 1e-12)) @ fan
        self.thick = self.thickness(V[:, None])[0]
        self.stiff = self.area[through[:, 0]][:, None] / np.maximum(self.thick, 0.003) ** 2

        def spring(pairs, area, least):
            length = np.linalg.norm(V[pairs[:, 0]] - V[pairs[:, 1]], axis=1)
            return length, area / np.maximum(length, least) ** 2

        first = lambda pairs: self.area[pairs[:, 0]]  # noqa: E731
        kinds = [
            (edges, *spring(edges, along, 0.002), SHORT),
            (through, *spring(through, ASLANT * first(through), 0.003), 1.0),
            (beside, spring(beside, 0, 1)[0], TOGETHER * first(beside) / OUT**2, 1.0),
        ]
        self.pairs = np.concatenate([pairs for pairs, *_ in kinds])
        self.length = np.concatenate([length for _, length, *_ in kinds])
        self.cost = np.concatenate([cost for _, _, cost, _ in kinds])
        self.short = np.concatenate([np.full(len(pairs), short) for pairs, *_, short in kinds])
        m = len(self.pairs)
        rows = np.tile(np.arange(m), 2)
        self.step = sparse.csr_matrix((np.repeat([1.0, -1.0], m), (rows, self.pairs.T.ravel())), shape=(m, n))
        rows, corners = np.repeat(np.arange(len(F)), 3), F.ravel()
        within = [sparse.csr_matrix((np.tile(at, len(F)), (rows, corners)), shape=(len(F), n)) for at in touches]
        self.places = sparse.vstack([sparse.identity(n), *within]).tocsr()
        self.shares = np.concatenate([self.area, *[faces / len(touches)] * len(touches)]) / 2
        facing = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        facing = facing / np.maximum(np.linalg.norm(facing, axis=1), 1e-12)[:, None]
        self.facing = np.concatenate([self.normals, *[facing] * len(touches)])
        i, j = np.concatenate([edges, beside]).T
        graph = sparse.coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
        self.mean = sparse.diags(1 / np.maximum(np.asarray(graph.sum(axis=1)).ravel(), 1)) @ graph
        self.back = {name: getattr(self, name).T.tocsr() for name in ("step", "places", "across", "mean")}

    def thickness(self, x):
        if self.in_c:
            faces = np.empty((len(self.F), *x.shape[1:]))
            self.in_c.crossed(*faces.shape[:2], self.F, np.ascontiguousarray(x), faces)
        else:
            a, b, c = (x[self.F[:, k]] for k in range(3))
            (px, py, pz), (qx, qy, qz) = np.moveaxis(b - a, 2, 0), np.moveaxis(c - a, 2, 0)
            faces = np.stack([py * qz - pz * qy, pz * qx - px * qz, px * qy - py * qx], axis=2)
        out = (self.fan @ faces.reshape(len(faces), -1)).reshape(-1, *x.shape[1:])
        way = (self.across @ x.reshape(len(x), -1)).reshape(out.shape)
        return np.einsum("npk,npk->np", way, out), out

    def _through(self, tree):
        distance, near = tree.query(self.V, k=min(24, len(self.V)), distance_upper_bound=ACROSS)
        a, b = np.nonzero(np.isfinite(distance))
        other = near[a, b]
        facing = np.einsum("ij,ij->i", self.normals[a], self.normals[other]) < -0.4
        a, first = np.unique(a[facing], return_index=True)
        return np.c_[a, other[facing][first]]


class Fit:
    def __init__(
        self, sheet, beneath, matrices, W, joints, held, beside=None, over=None, trunk=0.0, given=None,
        *, contact, volume, fair, stands=np.inf, settled=0.0, stay=0.0, pull=TOGETHER,
    ):  # fmt: skip
        self.sheet, self.moves, self.beside = sheet, ~held, beside
        self.volume, self.fair, self.stay, self.pull = volume, fair, stay, pull
        self.start = W[:, joints] / W[:, joints].sum(axis=1, keepdims=True)
        self.given = self.start if given is None else given[:, joints] / given[:, joints].sum(axis=1, keepdims=True)
        n, self.poses, k = len(sheet.V), len(matrices), len(joints)
        point = np.c_[sheet.V, np.ones(n)]
        self.places = np.einsum("pjab,nb->npaj", np.asarray(matrices)[:, joints, :3], point).reshape(n, -1, k)
        self.alike = self.places.transpose(0, 2, 1) @ self.places / self.poses
        still = np.repeat((sheet.places @ sheet.V)[:, None], self.poses, axis=1)
        off, out = beneath(still)
        off, out = off[:, 0], out[:, 0]
        out = out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        self.inner = np.einsum("ij,ij->i", sheet.facing, out) < FACING
        least = np.where(self.inner, np.minimum(off, LEAST), np.minimum(OUTSIDE[0] * off, OUTSIDE[1]))
        most = np.maximum(np.minimum(off, stands), MOST) + SLACK
        none = np.full((len(still), 1), np.inf)
        self.presses = [(beneath, least[:, None], most[:, None], *contact, sheet.shares)]
        if settled:
            self.presses.append((beneath, -none, most[:, None], 0.0, settled, sheet.shares * (sheet.places @ trunk)))
        if over:
            off = over(still)[0][:, 0]
            least = np.where(self.inner, -np.inf, np.minimum(OUTSIDE[0] * off, OUTSIDE[1]))
            self.presses.append((over, least[:, None], none, contact[0], 0.0, sheet.shares))
        self.parts = parallel.runs(self.poses, max(parallel.BLOCK // (3 * max(sheet.step.shape[0], len(still))), 1))

    def at(self, w):
        return (self.places @ w[:, :, None]).reshape(len(w), self.poses, 3)

    def _pulled(self, x, part):
        sheet = self.sheet

        def at(matrix, values):
            return (matrix @ values.reshape(len(values), -1)).reshape(-1, *values.shape[1:])

        slope = at(sheet.back["step"], self._sprung(at(sheet.step, x)))
        for press in self.presses:
            slope += at(sheet.back["places"], self._pressed(at(sheet.places, x), part, *press))
        if self.beside:
            own, theirs, length = self.beside
            way = x[own] - theirs[:, part]
            now = np.sqrt((way * way).sum(axis=2) + 1e-12)
            rate = self.pull / OUT**2 * sheet.area[own][:, None]
            slope[own] += (2 * rate * (now - length[:, None]) / now)[..., None] * way
        thick, out = sheet.thickness(x)
        change = thick - sheet.thick
        rate = sheet.stiff * np.where(change < 0, *self.volume)
        return slope + at(sheet.back["across"], _times(2 * rate * change, out))

    def _sprung(self, way):
        sheet = self.sheet
        if sheet.in_c:
            sheet.in_c.sprung(*way.shape[:2], sheet.length, sheet.cost, sheet.short, way)
            return way
        a, b, c = np.moveaxis(way, 2, 0)
        now = np.sqrt(a * a + b * b + c * c + 1e-12)
        change = now - sheet.length[:, None]
        rate = sheet.cost[:, None] * np.where(change > 0, 1.0, sheet.short[:, None])
        return _times(2 * rate * change / now, way)

    def _pressed(self, x, part, beneath, least, most, sink, lift, shares):
        sheet = self.sheet
        if sheet.in_c:
            fields, grid = beneath.fields[part], beneath.grid
            inside = fields, np.array(fields.shape[1:]), np.array(grid.lo), grid.h, H
            costs = least, most, shares, self.inner, sink, lift
            sheet.in_c.pressed(*x.shape[:2], *inside, *costs, x)
            return x
        off, out = beneath(x, part)
        sunk = np.maximum(least - off, 0)
        stands = np.where(self.inner[:, None], np.maximum(off - most, 0), 0)
        return _times(2 * shares[:, None] * (lift * stands - sink * sunk), out)

    def slope(self, w, each=map):
        sheet, x = self.sheet, self.at(w)
        slope = np.concatenate(list(each(lambda part: self._pulled(x[:, part], part), self.parts)), axis=1)
        by = (self.places.transpose(0, 2, 1) @ slope.reshape(len(x), -1, 1))[..., 0] / self.poses
        apart = w - sheet.mean @ w
        pulled = self.fair / OUT**2 * sheet.area[:, None] * np.einsum("nkl,nl->nk", self.alike, apart)
        slope = by + 2 * (pulled - sheet.back["mean"] @ pulled)
        if self.stay:
            away = np.einsum("nkl,nl->nk", self.alike, w - self.given)
            slope += 2 * self.stay / OUT**2 * sheet.area[:, None] * away
        return slope

    def descend(self, w, steps, pace, may):
        first, second = np.zeros_like(w), np.zeros((len(w), 1))
        w = w.copy()
        with parallel.threads() as pool:
            for k in range(1, steps + 1):
                slope = self.slope(w, pool.map)
                first = 0.9 * first + 0.1 * slope
                second = 0.99 * second + 0.01 * (slope**2).mean(axis=1, keepdims=True)
                rate = pace * (1 - 0.92 * k / steps) / (1 - 0.9**k)
                new = w - rate * first / (np.sqrt(second / (1 - 0.99**k)) + 1e-10)
                w[self.moves] = _simplex(np.where(may, new, -1e3))[self.moves]
        return w

    def fitted(self):
        first, keeps, steps = STEPS
        w = self.descend(self.start, first, PACE[0], np.ones(self.start.shape, bool))
        own = np.einsum("nkk->nk", self.alike)
        size = np.sqrt(np.maximum(own + own.mean(axis=1, keepdims=True) - 2 * self.alike.mean(axis=1), 0))
        for keep in keeps:
            much = w * size
            for _ in range(6):
                much = (much + self.sheet.mean @ much) / 2
            much = np.where(w > 1e-4, much + 1e-9, much)
            order = np.argsort(-much, axis=1, kind="stable")[:, :keep]
            may = np.zeros(w.shape, bool)
            np.put_along_axis(may, order, True, axis=1)
            w = np.where(self.moves[:, None], _simplex(np.where(may, w, -1e3)), self.start)
            w = self.descend(w, steps, PACE[1], may)
        return w


def _simplex(W):
    ordered = -np.sort(-W, axis=1)
    over = np.cumsum(ordered, axis=1) - 1
    count = (ordered * np.arange(1, W.shape[1] + 1) > over).sum(axis=1)
    return np.maximum(W - (over[np.arange(len(W)), count - 1] / count)[:, None], 0)


def turned(V, W, lies, there, ends, by):
    off = np.maximum(cKDTree(lies).query(V)[0] - LIES, 0)
    share = np.where(there, 1.0, off / (off + cKDTree(V[there]).query(V)[0] + 1e-9))
    each, (first, last) = np.eye(W.shape[1]), ends

    def only(joints, other):
        own = W * np.isin(np.arange(W.shape[1]), joints)
        much = own.sum(axis=1, keepdims=True)
        return np.where(much > 0.05, own / np.maximum(much, 1e-9), each[other])

    steps = [only(np.setdiff1d(np.arange(W.shape[1]), [*last, *by]), first[-1]), *each[by], only(last, last[0])]
    at = share * (len(steps) - 1)
    begin = sum(np.maximum(1 - np.abs(at - k), 0)[:, None] * step for k, step in enumerate(steps))
    return np.where(there[:, None], W, begin)


def below_upper_edge(V):
    x, y = V[:, 0], V[:, 1]
    columns = np.arange(x.min(), x.max() + EDGE_COLUMN, EDGE_COLUMN)
    top = np.array([y[np.abs(x - at) <= EDGE_COLUMN].max(initial=-np.inf) for at in columns])
    there = np.isfinite(top)
    return np.interp(x, columns[there], top[there]) - y


def _eased(share):
    share = np.clip(share, 0, 1)
    return share * share * (3 - 2 * share)


def _between(points, ribs, cover):
    def depths(P):
        tree = cKDTree(P[:, :2])
        return [P[near, 2] for near in tree.query_ball_point(points[:, :2], SHOWN_BESIDE)]

    out = points.copy()
    for k, (rib, own) in enumerate(zip(depths(ribs), depths(cover), strict=True)):
        behind_ribs = rib.min() - OFF_RIBS if len(rib) else np.inf
        beneath_cover = own[own < own.min() + COVER_THICK].max() + OFF_COVER if len(own) else -np.inf
        if beneath_cover > behind_ribs:
            out[k, 2] = (beneath_cover + behind_ribs) / 2
        else:
            out[k, 2] = np.clip(points[k, 2], beneath_cover, behind_ribs)
    return out


def edge_drawn_up(V, W, edge, inwards, bone, matrices, lifts, lifted, ribs, cover, higher):
    at = lambda own, given: np.stack([posed(V[edge], own, M) for M in given], axis=1)  # noqa: E731
    with_bone = np.tile(np.eye(W.shape[1])[bone], (len(edge), 1))
    goes = at(W[edge], matrices) + at(with_bone, lifts) - at(W[edge], lifts)
    away = np.linalg.norm(at(with_bone, matrices) - V[edge][:, None], axis=2)
    goes[..., 1] += higher * np.clip(away / FAR_AWAY, 0, 1) * (lifted == 0)
    height, beside = V[edge, 1], np.abs(inwards[edge]) < LEVELS_FROM * 1.2
    level = np.clip(np.quantile(height[beside], 0.9) - height, 0, LEVELS_AT_MOST)
    level *= np.clip(inwards[edge] / LEVELS_FROM, 0, 1)
    goes[..., 1] += level[:, None] * np.clip(lifted / FULLY_DRAWN_UP, 0, 1)
    for k in np.flatnonzero(lifted):
        behind = [np.concatenate([posed(P, own, matrices[k]) for P, _, own in some]) for some in (ribs, cover)]
        goes[:, k] = _between(goes[:, k], *behind)
    return goes


def carried_to(V, goes, matrices, joints, much):
    point = np.c_[V, np.ones(len(V))]
    moves = np.einsum("pjab,nb->npaj", matrices[:, joints, :3], point) - V[:, None, :, None]
    A = (moves * much[:, None, None]).reshape(len(V), -1, len(joints)) * 1000
    b = ((goes - V[:, None]) * much[:, None]).reshape(len(V), -1) * 1000
    whole = np.full((1, len(joints)), 1e4)

    def found(near):
        rows = [] if near is None else [np.eye(len(joints)) * ALIKE_ALONG_THE_EDGE]
        ends = [] if near is None else [near * ALIKE_ALONG_THE_EDGE]
        own = [nnls(np.vstack([a, whole, *rows]), np.concatenate([c, [1e4], *ends]))[0] for a, c in zip(A, b)]
        return np.array(own) / np.sum(own, axis=1, keepdims=True)

    return found(found(None).mean(axis=0))


def riding(skeleton, spec, parts, W, under, over, matrices, lifts, lifted):
    rides, sheet = spec["rides"], Sheet(parts, SPREAD)
    V, index = sheet.V, lambda names: [skeleton.index(skeleton.joints(name)[0]) for name in names]
    (bone,), girdle = index([rides["bone"]]), index(rides["joints"])
    below, inwards = below_upper_edge(V), V[:, 0] - skeleton.positions[bone][0]
    outer, inner = rides["reaches"]
    edge = np.flatnonzero((below < rides["edge"]) & (inwards > -outer) & (inwards < inner))
    ribs = [part for part in under if part[0][:, 2].min() < 0.02]
    goes = edge_drawn_up(V, W, edge, inwards, bone, matrices, lifts, lifted, ribs, over, rides["higher"])
    own = np.zeros((len(edge), W.shape[1]))
    own[:, girdle] = carried_to(V[edge], goes, matrices, girdle, np.where(lifted != 0, FOLLOWS_THE_LIFT, 1.0))
    away, near = cKDTree(V[edge]).query(V, k=min(12, len(edge)))
    much = 1 / (away + 0.004) ** 2
    fade = 1 - np.clip(below / rides["down"], 0, 1)
    fade = fade**2 * (3 - 2 * fade) * _eased(1 - (-inwards - outer) / 0.035) * _eased(1 - (inwards - inner) / 0.03)
    begin = (1 - fade[:, None]) * W + fade[:, None] * np.einsum("nk,nkj->nj", much, own[near]) / much.sum(1)[:, None]
    begin[edge] = own
    held = (below > rides["down"]) | (inwards < -rides["free"]) | (np.abs(V[:, 0]) < 0.012)
    begin[held] = W[held]
    joints = index(spec["joints"])
    joints += [int(j) for j in np.flatnonzero((W + begin).max(axis=0) > 1e-3) if j not in joints]
    joints += [j for j in girdle if j not in joints]
    reach = np.concatenate([goes.reshape(-1, 3), *(posed(V, W, M) for M in matrices)])
    lo, hi = reach.min(axis=0) - ROOM, reach.max(axis=0) + ROOM
    beneath, upon = (
        Beneath(some, matrices, lo, hi, spec["closed"], spec.get("trunk", False)) for some in (under, over)
    )
    costs = {"contact": (CONTACT[0] * PRESS, CONTACT[1]), "volume": spec["volume"], "stands": spec["stands"]}
    costs |= {"fair": rides["fair"], "stay": rides["stay"], "pull": PULL}
    pulled, now = (edge, goes, np.zeros(len(edge))), begin
    for _ in range(rides["rounds"]):
        found = np.zeros_like(W)
        found[:, joints] = Fit(sheet, beneath, matrices, now, joints, held, pulled, upon, 0.0, W, **costs).fitted()
        found[held] = W[held]
        now = found
    return now


def weights(skeleton, spec, parts, W, under, bones, matrices, beside=(), over=(), follows=()):
    sheet = Sheet(parts)
    index = lambda names: [skeleton.index(skeleton.joints(name)[0]) for name in names]  # noqa: E731
    joints = index(spec["joints"])
    if "stay" not in spec:
        joints += [int(j) for j in np.flatnonzero(W.max(axis=0) > 1e-3) if j not in joints]
    held = np.abs(sheet.V[:, 0]) < spec.get("midline", 0.0)
    for end in spec["ends"]:
        on = index(end["joints"])
        there = (strung._near(sheet.V, bones, end["bones"]) < end["within"]) & (W[:, on].sum(axis=1) > MOVES)
        held |= there
    if follows:
        P, by = np.concatenate([V for V, *_ in follows]), np.concatenate([own for *_, own in follows])
        away, nearest = cKDTree(P).query(sheet.V)
        close, last = spec["alike"]
        alike = (away < close) & (strung._near(sheet.V, bones, spec["ends"][-1]["bones"]) < last)
        W, held = np.where(alike[:, None], by[nearest], W), held | alike
        joints += [int(j) for j in np.flatnonzero(W.max(axis=0) > 1e-3) if j not in joints]
    if not held.any():
        raise ValueError("laid: a muscle that nothing holds: no point of it lies on the bones of its ends")
    if begins := spec.get("begins"):
        lies = [meshops.surface_points(P, F, strung.SAMPLING)[0] for sid in begins["from"] for _, P, F in bones[sid]]
        ends = [index(spec["ends"][k]["joints"]) for k in (0, -1)]
        W = turned(sheet.V, W, np.concatenate(lies), there, ends, index(begins["by"]))
    reach = np.concatenate([posed(sheet.V, W, M) for M in matrices])
    lo, hi = reach.min(axis=0) - ROOM, reach.max(axis=0) + ROOM
    beneath = Beneath(under, matrices, lo, hi, spec["closed"], spec.get("trunk", False))
    upon = Beneath(over, matrices, lo, hi, spec["closed"], spec.get("trunk", False)) if over else None
    given = W
    costs = {"contact": CONTACT, "volume": VOLUME, "fair": FAIR}
    costs |= {name: spec[name] for name in (*costs, "stands", "settled", "stay") if name in spec}
    near = None
    if beside:
        P, by = np.concatenate([V for V, *_ in beside]), np.concatenate([own for *_, own in beside])
        length, nearest = cKDTree(P).query(sheet.V)
        own = np.flatnonzero(length < BESIDE)
        P, by = P[nearest[own]], by[nearest[own]]
        near = own, np.stack([posed(P, by, M) for M in matrices], axis=1), length[own]
    of_trunk = [k for k, name in enumerate(skeleton.names) if name.startswith(("pelvis", "spine", "neck"))]
    trunk = W[:, of_trunk].sum(axis=1) ** 2
    for _ in range(spec.get("rounds", ROUNDS)):
        found = np.zeros_like(W)
        found[:, joints] = Fit(sheet, beneath, matrices, W, joints, held, near, upon, trunk, given, **costs).fitted()
        found[held] = given[held]
        W = found
    return W
