import numpy as np

from . import cost, meshops, native, parallel, pose, strung, voxel
from .graph import Rows
from .tree import Tree, pairs

H = 0.004
ROOM = 0.05
SHORT = 0.35
VOLUME = 6.0, 2.0
ASLANT = 0.5
TOGETHER = 2.0
CONTACT = 2e6, 1.2e4
FAIR, OUT = 3.0, 0.004
COSTS = "contact", "volume", "fair", "flat", "stands", "settled", "stay", "pull", "blend", "fills", "deep", "keeps"
LEAST, MOST, SLACK = 0.0005, 0.0015, 0.001
OUTSIDE = 0.6, 0.003
TOUCH = 0.0025
BESIDE = 0.010
LIES = 0.004
ACROSS = 0.03
FACING = -0.2
FLAT, AT_LEAST, AS_FAR, AS_BROAD = 0.01, 14, 2.2, 0.012
MOVES = 0.85
KEPT = 4
STEPS, THOSE_IT_HAS = ((60, 0), (40, KEPT), (40, KEPT)), -1
HARDLY, LEAST_SHARE, ALIKE = 1e-4, 1e-9, 1e-12
SEARCH = {"refresh": 8, "momentum": 0.95, "stride": 0.7, "ridge": 0.001, "unlike": 0.01, "margin": 0.05,
          "taut": 1.5, "tauter": 100.0}  # fmt: skip
EDGE_COLUMN = 0.005
COVER_CLOSED, COVER_FADES, FAR = 0.006, 0.005, 1.0
OF_TRUNK, ALL_BUT_WHOLLY = ("pelvis", "spine", "neck"), 0.98
RAISED = 0.04
MIDDLE = np.full((1, 3), 1 / 3)
SPREAD = np.concatenate([MIDDLE, *(np.eye(3) * (a - b) + b for a, b in ((2 / 3, 1 / 6), (0.1, 0.45)))])


def _in_each(matrices, V, W):
    kept = max(np.count_nonzero(W, axis=1).max(initial=0), 1)
    joints = np.argsort(W == 0, axis=1, kind="stable")[:, :kept]
    shares = np.take_along_axis(W, joints, axis=1)
    return [pose.skin(V, joints, shares, M) for M in matrices]


def posed(V, W, M):
    return _in_each([M], V, W)[0]


class Beneath:
    def __init__(self, meshes, matrices, lo, hi, closed, trunk, hides=None):
        V, F = meshops.merge([(P, faces) for P, faces, _ in meshes])
        W = np.concatenate([W for *_, W in meshes])
        lo, hi = np.array(lo, float), np.array(hi, float)
        if trunk:
            lo[0], hi[0] = min(lo[0], V[:, 0].min() - 2 * H), 0.0
        self.grid = voxel.Grid.around(lo, hi, H, pad=0)
        if trunk:
            self.grid = voxel.Grid(self.grid.lo, (-self.grid.lo[0], *self.grid.shape[1:]), H)

        def field(P):
            shut = voxel.within(voxel.surface(P, F, self.grid), closed, H)
            if trunk:
                middle = np.ones_like(shut[:1])
                shut = voxel.filled(np.concatenate([shut, middle]))[:-1]
            solid = ~voxel.within(~shut, closed, H)
            if hides is not None:
                solid = np.logical_or.accumulate(solid[..., ::-1], axis=2)[..., ::-1]
            off = voxel.sdf(solid, H)
            return np.concatenate([off, off[-1:]]) if trunk else off

        self.fields = np.stack(parallel.tmap(field, _in_each(matrices, V, W)))
        if hides is not None:
            self.fields[~hides] = FAR
        self.held = native.struct(
            "lying", "Field", values=self.fields, shape=self.fields.shape[1:], low=np.array(self.grid.lo) + 0.5,
            cells=1 / H, steep=1 / H,
        )  # fmt: skip

    def at(self, places, pose=0):
        places = np.ascontiguousarray(places, np.float64)
        off, way = np.empty(len(places)), np.empty((len(places), 3))
        native.compiled("laid", "felt")(self.held, pose, places, off, way)
        return off, way


def _from_around(V, area, reach):
    n, tree = len(V), Tree(V)
    reaches = np.maximum(reach, tree.query(V, k=min(AT_LEAST, n - 1) + 1)[0][:, -1] / 2)
    first, near = tree.within(V, AS_FAR * reaches.max())
    own = np.repeat(np.arange(n), np.diff(first))
    way = (V[near] - V[own]) / reaches[own, None]
    far = (way**2).sum(axis=1)
    some = (own != near) & (far <= AS_FAR**2)
    own, near = own[some], near[some]
    plane = np.column_stack([np.ones(len(own)), way[some]])
    much = (area[near] + 1e-7) * np.exp(-far[some] / 2)
    much /= np.bincount(own, much, n)[own]
    square = np.zeros((n, 4, 4))
    np.add.at(square, own, much[:, None, None] * plane[:, :, None] * plane[:, None, :])
    level = np.linalg.solve(square + np.diag([0, FLAT, FLAT, FLAT]), np.eye(4)[:, :1])[..., 0]
    return Rows.listed(own, near, much * np.einsum("ij,ij->i", plane, level[own]), n)


def _as_rows(kind, array):
    return np.ascontiguousarray(array).reshape(-1, kind.itemsize // array.itemsize).view(kind)


def _handed(**given):
    kinds = {int: ctypes.c_int64, float: ctypes.c_double, bool: ctypes.c_bool, np.ndarray: native.Handed}
    fields = [(name, kinds[type(value)]) for name, value in given.items()]
    values = (native.handed(value) if isinstance(value, np.ndarray) else value for value in given.values())
    row = type("Row", (ctypes.Structure,), {"_fields_": fields})(*values)
    row.held = given
    return row


def posed(V, W, M):
    W = sparse.csr_matrix(W)
    if in_rust := native.compiled("laid", "posed"):
        out = np.empty((len(V), 3))
        in_rust(W.indptr, W.indices, W.data, V, M, out)
        return out
    W = W.tocoo()
    moved = np.einsum("nij,nj->ni", M[W.col, :3, :3], V[W.row]) + M[W.col, :3, 3]
    return np.stack([np.bincount(W.row, W.data * moved[:, a], minlength=len(V)) for a in range(3)], axis=1)


def _times(much, ways):
    return ways * np.repeat(much, 3, axis=1).reshape(ways.shape)


class Sheet:
    def __init__(self, parts, touches=MIDDLE, *, edge_stiffness=1.0):
        self.V, self.F = V, F = meshops.merge(parts)
        n = len(V)
        self.normals = meshops.vertex_normals(V, F)
        part = np.repeat(np.arange(len(parts)), [len(P) for P, _ in parts])
        faces = meshops.face_areas(V, F)
        self.surface = faces.sum()
        self.area = np.bincount(F.ravel(), np.repeat(faces / 3, 3), n)
        edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        edges, back = np.unique(edges, axis=0, return_inverse=True)
        along = np.bincount(back.ravel(), np.tile(faces / 3, 3))
        beside = pairs(V, TOUCH)
        beside = beside[part[beside[:, 0]] != part[beside[:, 1]]]
        self.through = through = self._through(tree)
        rows, k = np.arange(len(through)), len(through)
        self.across = sparse.csr_matrix(
            (np.repeat([1.0, -1.0], k), (np.tile(rows, 2), through.T.ravel())), shape=(k, n)
        )
        fan = sparse.csr_matrix((np.ones(3 * len(F)), (F.ravel(), np.repeat(np.arange(len(F)), 3))), shape=(n, len(F)))
        self.incident = fan
        fan = fan[through[:, 0]]
        size = np.linalg.norm(fan @ np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
        self.fan = sparse.diags(1 / np.maximum(size, 1e-12)) @ fan
        self.thick = self.thickness(V[:, None])[0]
        self.stiff = self.area[through[:, 0]][:, None] / np.maximum(self.thick, 0.003) ** 2

        def spring(ends, area, least):
            length = np.linalg.norm(V[ends[:, 0]] - V[ends[:, 1]], axis=1)
            return length, area / np.maximum(length, least) ** 2

        first = lambda ends: self.area[ends[:, 0]]  # noqa: E731
        kinds = [
            (edges, *spring(edges, along, 0.002), SHORT),
            (through, *spring(through, ASLANT * first(through), 0.003), 1.0),
            (beside, spring(beside, 0, 1)[0], TOGETHER * first(beside) / OUT**2, 1.0),
        ]
        self.pairs = np.concatenate([pairs for pairs, *_ in kinds])
        self.length = np.concatenate([length for _, length, *_ in kinds])
        self.cost = np.concatenate([cost for _, _, cost, _ in kinds])
        self.cost[: len(edges)] *= edge_stiffness
        self.short = np.concatenate([np.full(len(pairs), short) for pairs, *_, short in kinds])
        m = len(self.pairs)
        rows = np.tile(np.arange(m), 2)
        self.step = sparse.csr_matrix((np.repeat([1.0, -1.0], m), (rows, self.pairs.T.ravel())), shape=(m, n))
        rows, corners = np.repeat(np.arange(len(F)), 3), F.ravel()
        within = [sparse.csr_matrix((np.tile(at, len(F)), (rows, corners)), shape=(len(F), n)) for at in touches]
        self.places = sparse.vstack([sparse.identity(n), *within]).tocsr()
        self.shares = np.concatenate([self.area, *[faces / len(touches)] * len(touches)]) / 2
        facing = facing / np.maximum(np.linalg.norm(facing, axis=1), 1e-12)[:, None]
        self.facing = np.concatenate([self.normals, *[facing] * len(touches)])
        i, j = np.concatenate([edges, beside]).T
        self.mean = Rows.summed(np.r_[i, j], np.r_[j, i], 1.0, n).over_row_sums()
        self.like, self.weigh = self.mean, self.area
        if even:
            self.like, self.weigh = _from_around(V, self.area, even), _broadly(V, self.area)

    def spots(self, of_points):
        return np.einsum("sk,sk...->s...", self.within, of_points[self.corners])

    def crosses(self, x):
        if x.ndim != 3 or x.shape[0] != len(self.V) or x.shape[2] != 3:
            raise ValueError("the sheet needs three coordinates per vertex and pose")
        a, b, c = (x[self.F[:, k]] for k in range(3))
        (px, py, pz), (qx, qy, qz) = np.moveaxis(b - a, 2, 0), np.moveaxis(c - a, 2, 0)
        faces = np.stack([py * qz - pz * qy, pz * qx - px * qz, px * qy - py * qx], axis=2)
        return faces

    def rest_volume(self):
        a, b = self.F.astype(np.int64).ravel(), np.roll(self.F, -1, axis=1).astype(np.int64).ravel()
        n = len(self.V)
        if len(np.unique(meshops.components(self.F, n))) != 1:
            raise ValueError("the sheet must contain one connected surface")
        if any(meshops.edge_stats(self.F)) or not np.array_equal(np.sort(a * n + b), np.sort(b * n + a)):
            raise ValueError("the sheet must have a closed surface with consistent winding")
        rest = self.V[:, None]
        size = self.volume(rest, self.crosses(rest))[0][0]
        if size <= 0:
            raise ValueError("the resting sheet must enclose positive volume")
        return size

    def volume(self, x, faces):
        gradient = (self.incident @ faces.reshape(len(faces), -1)).reshape(x.shape) / 6
        size = np.einsum("npi,npi->np", x - x[0], gradient).cumsum(axis=0)[-1] / 3
        return size, gradient

    def thickness(self, x, faces=None):
        faces = self.crosses(x) if faces is None else faces
        out = (self.fan @ faces.reshape(len(faces), -1)).reshape(-1, *x.shape[1:])
        way = (self.across @ x.reshape(len(x), -1)).reshape(out.shape)
        return np.einsum("npk,npk->np", way, out), out

    def _through(self):
        distance, near = Tree(self.V).query(self.V, k=min(24, len(self.V)), reach=ACROSS)
        a, b = np.nonzero(np.isfinite(distance))
        other = near[a, b]
        facing = np.einsum("ij,ij->i", self.normals[a], self.normals[other]) < -0.4
        a, first = np.unique(a[facing], return_index=True)
        return np.c_[a, other[facing][first]]


class Fit:
    def __init__(
        self, sheet, beneath, matrices, W, joints, held, beside=None, over=None, trunk=0.0,
        *, contact, volume, fair, stands=np.inf, settled=0.0, stay=0.0, enclosed=0.0, beside_stiffness=TOGETHER,
    ):  # fmt: skip
        self.sheet, self.joints, self.moves, self.beside = sheet, joints, ~held, beside
        self.volume, self.fair, self.stay, self.pull = volume, fair, stay, beside_stiffness
        self.given = self.shares(W)
        self.enclosed = enclosed
        if enclosed:
            self.size = sheet.rest_volume()
        n, self.poses, k = len(sheet.V), len(matrices), len(joints)
        point = np.c_[sheet.V, np.ones(n)]
        self.places = np.einsum("pjab,nb->npaj", np.asarray(matrices)[:, joints, :3], point).reshape(n, -1, k)
        self.alike = self.places.transpose(0, 2, 1) @ self.places / self.poses
        still, rest = (sheet.places @ sheet.V)[:, None], slice(0, 1)
        off, out = (found[:, 0] for found in beneath(still, rest))
        out = out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        self.inner = np.einsum("ij,ij->i", sheet.facing, out) < FACING
        least = np.where(self.inner, np.minimum(off, LEAST), np.minimum(OUTSIDE[0] * off, OUTSIDE[1]))
        most = np.maximum(np.minimum(off, stands), MOST) + SLACK
        none = np.full((len(still), 1), np.inf)
        self.presses = [(beneath, least[:, None], most[:, None], *contact, sheet.shares)]
        self.settles = (settled, sheet.shares * (sheet.places @ trunk)) if settled else None
        if over:
            off = over(still, rest)[0][:, 0]
            least = np.where(self.inner, -np.inf, np.minimum(OUTSIDE[0] * off, OUTSIDE[1]))
            self.presses.append((over, least[:, None], none, contact[0], 0.0, sheet.shares))
        self.in_rust = InRust(self) if native.compiled("laid", "crewed") else None
        if self.in_rust is None:
            self.reach, last = _chained(self.places), 3 * self.poses - 2 + self.poses % 2
            self.lanes = [slice(lane, last, 2) for lane in range(2)]
            self.turns = [_chained(self.places[:, lane].transpose(0, 2, 1)) for lane in self.lanes]
            self.parts = parallel.runs(self.poses, max(parallel.BLOCK // (3 * max(sheet.step.shape[0], len(still))), 1))


def searched(
    sheet, matrices, joints, held, given, start, beneath, above=None, trunk=None, *, contact=CONTACT, volume=VOLUME,
    fair=FAIR, flat=(0.0, AS_BROAD), stands=np.inf, settled=0.0, stay=0.0, pull=TOGETHER, beside=None, rises=None,
    covered=None, blend=0, fills=False, deep=(1.0, 0.0), keeps=LEAST,
):  # fmt: skip
    n, poses, moves = len(sheet.V), len(matrices), ~held
    cost.units(n * poses)
    trunk = np.zeros(n) if trunk is None else trunk
    given, w = (W[:, joints] / W[:, joints].sum(axis=1, keepdims=True) for W in (given, start))
    places = np.einsum("pjab,nb->njpa", np.asarray(matrices)[:, joints, :3], np.c_[sheet.V, np.ones(n)])
    spring, wall = 2 * sheet.cost, 2 * sheet.stiff
    much, reach = flat
    around = _from_around(sheet.V, sheet.area, reach)
    laid = native.struct(
        "laid", "Sheet", poses=poses, joints=len(joints), moves=moves, places=places, pairs=sheet.pairs,
        length=sheet.length, longer=spring, shorter=spring * sheet.short, faces=sheet.F, through=sheet.through,
        thick=sheet.thick, thinner=wall * volume[0], thicker=wall * volume[1], fan_first=sheet.fan.first,
        fan=sheet.fan.to, fan_share=sheet.fan.value, like_first=sheet.like.first, like=sheet.like.to,
        like_share=sheet.like.value, fair=fair / OUT**2 * sheet.weigh, flat=much / OUT**2 * sheet.weigh,
        bent=np.linalg.norm(sheet.V - around @ sheet.V, axis=1), flat_first=around.first, flat_to=around.to,
        flat_share=around.value, stay=stay / OUT**2 * sheet.area, given=given,
    )  # fmt: skip
    none = np.zeros(0, int)
    tied, theirs, away = beside or (none, np.zeros((0, poses, 3)), np.zeros(0))
    rising, axis, least, rate = rises or (none, none, np.zeros((0, poses)), np.zeros(0))
    pulls = native.struct(
        "laid", "Pulls", tied=tied, theirs=theirs, away=away, tie=2 * pull / OUT**2 * sheet.area[tied], rising=rising,
        axis=axis, least=least, rise=2 * rate,
    )  # fmt: skip
    covered = np.ones(n) if covered is None else covered
    touches = _touching(sheet, moves, beneath, above, trunk, contact, stands, settled, covered, deep, keeps)
    w = np.ascontiguousarray(w)

    fields = beneath.held, (above or beneath).held

    def search(*phases):
        how = native.struct("laid", "How", phases=np.array(phases), most=KEPT if fills else 0, **SEARCH)
        native.compiled("laid", "settled")(laid, pulls, touches, *fields, how, w.reshape(-1))

        def at(matrix, values):
            return (matrix @ values.reshape(len(values), -1)).reshape(-1, *values.shape[1:])

        slope = at(sheet.back["step"], self._sprung(at(sheet.step, x)))
        for beneath, least, most, sink, lift, shares in self.presses:
            (off, out), inner = beneath(at(sheet.places, x), part), self.inner[:, None]
            sunk, stands = np.maximum(least - off, 0), np.where(inner, np.maximum(off - most, 0), 0)
            pulls = [2 * shares[:, None] * (lift * stands - sink * sunk)]
            if self.settles and beneath is self.presses[0][0]:
                settled, trunk = self.settles
                pulls.append(2 * trunk[:, None] * (settled * stands))
            for pull in pulls:
                slope += at(sheet.back["places"], _times(pull, out))
        if self.beside:
            own, theirs, length = self.beside
            way = x[own] - theirs[:, part]
            now = np.sqrt((way * way).sum(axis=2) + 1e-12)
            rate = self.pull / OUT**2 * sheet.area[own][:, None]
            slope[own] += (2 * rate * (now - length[:, None]) / now)[..., None] * way
        faces = sheet.crosses(x)
        thick, out = sheet.thickness(x, faces)
        if self.enclosed:
            size, gradient = sheet.volume(x, faces)
            rate = 2 * self.enclosed * sheet.surface / self.size * (size / self.size - 1)
            slope += gradient * rate[None, :, None]
        change = thick - sheet.thick
        rate = sheet.stiff * np.where(change < 0, *self.volume)
        return slope + at(sheet.back["across"], _times(2 * rate * change, out))

    def _sprung(self, way):
        sheet = self.sheet
        a, b, c = np.moveaxis(way, 2, 0)
        now = np.sqrt(a * a + b * b + c * c + 1e-12)
        change = now - sheet.length[:, None]
        rate = sheet.cost[:, None] * np.where(change > 0, 1.0, sheet.short[:, None])
        return _times(2 * rate * change / now, way)

    def slope(self, w, each=map):
        sheet, x = self.sheet, self.at(w)
        slope = np.concatenate(list(each(lambda part: self._pulled(x[:, part], part), self.parts)), axis=1)
        apart = w - sheet.mean @ w
        pulled = self.fair / OUT**2 * sheet.area[:, None] * np.einsum("nkl,nl->nk", self.alike, apart)
        slope = self.turned(slope) / self.poses + 2 * (pulled - sheet.back["mean"] @ pulled)
        if self.stay:
            away = np.einsum("nkl,nl->nk", self.alike, w - self.given)
            slope += 2 * self.stay / OUT**2 * sheet.area[:, None] * away
        return slope

    def descend(self, w, steps, pace, may):
        paces = [(pace * (1 - 0.92 * k / steps) / (1 - 0.9**k), 1 - 0.99**k) for k in range(1, steps + 1)]
        w = np.array(w, order="C")
        if self.in_rust:
            return self.in_rust.descend(w, np.array(paces), may)
        first, second = np.zeros_like(w), np.zeros((len(w), 1))
        with parallel.threads() as pool:
            for rate, seen in paces:
                slope = self.slope(w, pool.map)
                first = 0.9 * first + 0.1 * slope
                second = 0.99 * second + 0.01 * (slope**2).mean(axis=1, keepdims=True)
                new = w - rate * first / (np.sqrt(second / seen) + 1e-10)
                w[self.moves] = _simplex(np.where(may, new, -1e3))[self.moves]
        return w

    def fitted(self, W):
        first, keeps, steps = STEPS
        start = self.shares(W)
        w = self.descend(start, first, PACE[0], np.ones(start.shape, bool))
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
            w = np.where(self.moves[:, None], _simplex(np.where(may, w, -1e3)), start)
            w = self.descend(w, steps, PACE[1], may)
        return w
    search(STEPS[0])
    apart = places - places.mean(axis=1, keepdims=True)
    carries = np.sqrt((apart**2).sum(axis=(2, 3)) / poses)
    for steps, _ in STEPS[1:]:
        w[moves] = _together(w, carries, sheet.mean, blend)[moves]
        search((steps, THOSE_IT_HAS))
    return w


def _chained(blocks):
    many, rows, columns = blocks.shape
    column = np.arange(many)[:, None, None] * columns + np.arange(columns)
    begin = np.arange(many * rows + 1) * columns
    held = blocks.reshape(-1), np.broadcast_to(column, blocks.shape).reshape(-1), begin
    return sparse.csr_matrix(held, shape=(many * rows, many * columns))


class InRust:
    def __init__(self, fit):
        sheet, (n, _, joints) = fit.sheet, fit.places.shape
        blocks = -(-fit.poses // POSES)
        pose = np.minimum(np.arange(POSES * blocks), fit.poses - 1)
        whole = np.ascontiguousarray
        moves = np.flatnonzero(fit.moves)
        springs, walls = (fit.moves[ends].any(axis=1) for ends in (sheet.pairs, sheet.through))
        fan, back = sheet.fan[walls], sheet.back["mean"]
        if fit.enclosed:
            crossed, crossing = np.arange(len(sheet.F)), fan.indices
        else:
            crossed, crossing = np.unique(fan.indices, return_inverse=True)
        presses = self._presses(fit, blocks)
        own, theirs, length = fit.beside or (np.zeros(0, int), np.zeros((0, fit.poses, 3)), np.zeros(0))
        spring = 2 * sheet.cost[springs]
        self.size = min(max(n * fit.poses // WORTH_A_THREAD, 1), blocks)
        self.shape = blocks, n, 3, POSES
        self.sheet = _handed(
            points=n, joints=joints, poses=fit.poses, blocks=blocks, stays=bool(fit.stay > 0), moves=moves,
            places=_as_rows(POSED, fit.places.reshape(n, -1, 3, joints)[:, pose].transpose(0, 3, 1, 2)),
            springs=_rows(
                SPRING, *sheet.pairs[springs].T, sheet.length[springs], spring, spring * sheet.short[springs],
            ),
            cross=_as_rows(CORNERS, sheet.F[crossed].astype(np.int64)),
            walls=_rows(
                WALL, *sheet.through[walls].T, fan.indptr[:-1], fan.indptr[1:], sheet.thick[walls, 0],
                *(2 * sheet.stiff[walls, 0] * volume for volume in fit.volume),
            ),
            fan=_rows(PART, crossing, fan.data),
            presses=presses,
            ties=_rows(TIE, own, length, 2 * (fit.pull / OUT**2) * sheet.area[own]),
            theirs=_as_rows(WAY, theirs[:, pose].reshape(-1, blocks, POSES, 3).transpose(1, 0, 3, 2)),
            beside_first=whole(sheet.mean.indptr, np.int64),
            beside=_rows(PART, sheet.mean.indices, sheet.mean.data),
            back_first=whole(back.indptr, np.int64), back=_rows(PART, back.indices, back.data),
            alike=whole(fit.alike.transpose(0, 2, 1)), given=whole(fit.given),
            fair=fit.fair / OUT**2 * sheet.area, stay=2 * fit.stay / OUT**2 * sheet.area,
            rest=float(fit.size) if fit.enclosed else 0.0,
            bulk=float(2 * fit.enclosed * sheet.surface / fit.size) if fit.enclosed else 0.0,
        )  # fmt: skip

    def _presses(self, fit, blocks):
        places = fit.sheet.places
        faces, much = (held[len(fit.moves) :].reshape(-1, 3) for held in (places.indices, places.data))
        self.held, self.untils, rows, moves = [], [], [], np.r_[fit.moves, fit.moves[faces].any(axis=1)]
        for beneath, least, most, sink, lift, shares in fit.presses:
            settled, trunk = fit.settles if fit.settles and beneath is fit.presses[0][0] else (0.0, fit.sheet.shares)
            sinks, stands = np.isfinite(least[:, 0]) & (sink > 0), fit.inner & (max(lift, settled) > 0)
            points, faced = np.split(moves & (sinks | stands), [len(fit.moves)])
            spots, inner = np.r_[np.flatnonzero(points), len(points) + np.flatnonzero(faced)], fit.inner
            limits = least[:, 0], most[:, 0], 2 * shares, inner * lift, inner * 2 * trunk
            cell = np.zeros((blocks, len(spots)), CELL)
            cell["at"] = -1
            held = _as_rows(CORNERS, faces[faced].astype(np.int64)), _as_rows(SHARES, much[faced])
            until = np.empty((blocks, len(spots)))
            spot = _rows(SPOT, *(limit[spots] for limit in limits))
            arrays = np.flatnonzero(points), *held, beneath.fields, spot, cell, until
            self.held += arrays
            self.untils.append(until)
            slices, grid = [(row.at, row.many) for row in map(native.handed, arrays)], beneath.grid
            rows.append((*slices, grid.h, H, sink, settled, beneath.fields.shape[1:], grid.lo))
        return np.array(rows, PRESSES)

    def descend(self, w, paces, may):
        x = np.zeros((2, *self.shape))
        for until in self.untils:
            until.fill(-np.inf)
        state = _handed(
            pace=_as_rows(PACES, paces), may=np.ascontiguousarray(may), w=w, first=np.zeros_like(w),
            second=np.zeros(len(w)), pulled=np.empty_like(w), x=_as_rows(WAY, x[0]), slope=_as_rows(WAY, x[1]),
            gone=np.zeros(self.shape[:2]),
        )  # fmt: skip
        crewed, work, dismissed = (native.compiled("laid", name) for name in ("crewed", "work", "dismissed"))
        crew = crewed(ctypes.byref(self.sheet), ctypes.byref(state))
        parallel.tmap(lambda _: work(crew), range(min(self.size, parallel.cores())))
        dismissed(crew)
        return w


def _simplex(W):
    ordered = -np.sort(-W, axis=1)
    over = np.cumsum(ordered, axis=1) - 1
    count = (ordered * np.arange(1, W.shape[1] + 1) > over).sum(axis=1)
    return np.maximum(W - (over[np.arange(len(W)), count - 1] / count)[:, None], 0)


def turned(V, W, lies, there, ends, by):
    off = np.maximum(Tree(lies).query(V)[0] - LIES, 0)
    share = np.where(there, 1.0, off / (off + Tree(V[there]).query(V)[0] + 1e-9))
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


def _fading(way, full, none):
    share = np.clip((none - way) / (none - full), 0, 1)
    return share * share * (3 - 2 * share)


def under_the_cover(V, above):
    outmost = np.c_[V[:, :2], np.full(len(V), above.grid.lo[2] * H)]
    return _fading(above.at(outmost)[0], 0, COVER_FADES)


def upright(skeleton, matrices):
    return np.abs(matrices[:, skeleton.index("spine_05"), :3] - np.eye(4)[:3]).max(axis=(1, 2)) < 1e-9


def risen(V, area, moved, below, out, spec, still):
    aside, rise = moved
    rise = rise + spec["outward"] * np.maximum(-aside, 0)
    inner = _fading(-out, *spec["in"])
    up = V[:, 1:2] + (inner * (1 - below / spec["fades"]))[:, None] * rise
    up -= spec["slack"] * np.clip(1 - rise / RAISED, 0, 1)
    rate = spec["pull"] / OUT**2 * area * inner * _fading(out, 0, spec["out"]) * _fading(below, 0, spec["down"])
    own = np.flatnonzero(rate)
    least = np.concatenate([up[own], V[own, :1] + np.minimum(aside, 0)])
    rates = np.concatenate([rate[own], spec["aside"] * rate[own]])
    return np.tile(own, 2), np.repeat([1, 0], len(own)), np.where(still, least, -np.inf), rates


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
    costs |= {"fair": rides["fair"], "stay": rides["stay"], "beside_stiffness": PULL}
    fit, now = Fit(sheet, beneath, matrices, W, joints, held, (edge, goes, np.zeros(len(edge))), upon, **costs), begin
    for _ in range(rides["rounds"]):
        cost.units(len(W) * len(matrices))
        found = np.zeros_like(W)
        found[:, joints] = fit.fitted(now)
        found[held] = W[held]
        now = found
    return now


def weights(skeleton, spec, parts, W, under, bones, matrices, beside=(), over=(), follows=()):
    sheet = Sheet(parts, edge_stiffness=spec.get("edge_stiffness", 1.0))
    index = lambda names: [skeleton.index(skeleton.joints(name)[0]) for name in names]  # noqa: E731
    if instead := spec.get("instead"):
        W = W.copy()
        for gone, to in zip(index(instead), index(instead.values())):
            W[:, to] += W[:, gone]
            W[:, gone] = 0
    joints = index(spec["joints"])
    if "stay" not in spec:
        joints += [int(j) for j in np.flatnonzero(W.max(axis=0) > 1e-3) if j not in joints]
    held = np.abs(sheet.V[:, 0]) < spec.get("midline", 0.0)
    for end in spec["ends"]:
        on = index(end["joints"])
        there = (strung._near(sheet.V, bones, end["bones"]) < end["within"]) & (W[:, on].sum(axis=1) > MOVES)
        for joint, clear in end.get("clear", {}).items():
            there &= np.linalg.norm(sheet.V - skeleton.positions[index([joint])[0]], axis=1) > clear
        held |= there
    if follows:
        P, by = np.concatenate([V for V, *_ in follows]), np.concatenate([own for *_, own in follows])
        away, nearest = Tree(P).query(sheet.V)
        close, last = spec["alike"]
        alike = (away < close) & (strung._near(sheet.V, bones, spec["ends"][-1]["bones"]) < last)
        W, held = np.where(alike[:, None], by[nearest], W), held | alike
        joints += [int(j) for j in np.flatnonzero(W.max(axis=0) > 1e-3) if j not in joints]
    if "even" in spec:
        held &= sheet.mean @ held > 0
    if not held.any():
        raise ValueError("laid: a muscle that nothing holds: no point of it lies on the bones of its ends")
    if begins := spec.get("begins"):
        lies = [meshops.surface_points(P, F, strung.SAMPLING)[0] for sid in begins["from"] for _, P, F in bones[sid]]
        ends = [index(spec["ends"][k]["joints"]) for k in (0, -1)]
        W = turned(sheet.V, W, np.concatenate(lies), there, ends, index(begins["by"]))
    given = W
    if rises := spec.get("rises"):
        (corner,), into = index([rises["with"]]), index(rises["joints"])
        at = skeleton.positions[corner]
        below, out = below_upper_edge(sheet.V), at[0] - sheet.V[:, 0]
        share = rises["share"] * _fading(below, 0, rises["begins"]) * _fading(out, 0, rises["out"]) * ~held
        W = (1 - share[:, None]) * W
        W[:, into] += share[:, None] / len(into)
    reach = np.concatenate(_in_each(matrices, sheet.V, W))
    lo, hi = reach.min(axis=0) - ROOM, reach.max(axis=0) + ROOM
    beneath = Beneath(under, matrices, lo, hi, spec["closed"], spec.get("trunk", False))
    upon = Beneath(over, matrices, lo, hi, spec["closed"], spec.get("trunk", False)) if over else None
    given = W
    costs = {"contact": CONTACT, "volume": VOLUME, "fair": FAIR}
    optional = "stands", "settled", "stay", "enclosed", "beside_stiffness"
    costs |= {name: spec[name] for name in (*costs, *optional) if name in spec}
    near = None
    if beside:
        P, by = np.concatenate([V for V, *_ in beside]), np.concatenate([own for *_, own in beside])
        length, nearest = Tree(P).query(sheet.V)
        own = np.flatnonzero(length < BESIDE)
        theirs = _in_each(matrices, P[nearest[own]], by[nearest[own]])
        costs["beside"] = own, np.stack(theirs, axis=1), length[own]
    of_trunk = [k for k, name in enumerate(skeleton.names) if name.startswith(OF_TRUNK)]
    trunk = W[:, of_trunk].sum(axis=1) ** 2
    if rises:
        on_trunk = given[:, of_trunk].sum(axis=1) > ALL_BUT_WHOLLY
        costs["stay"] = spec["stay"] * on_trunk * (1 - _fading(below, *rises["stays"]))
        moved = ((matrices[:, corner, :3] @ np.append(at, 1))[:, :2] - at[:2]).T
        costs["rises"] = risen(sheet.V, sheet.area, moved, below, out, rises, upright(skeleton, matrices))
        trunk = np.maximum(trunk, _fading(out, *rises["lies"]))
    found = np.zeros_like(W)
    found[:, joints] = searched(sheet, matrices, joints, held, given, W, beneath, above, trunk, **costs)
    found[held] = given[held]
    for to in dict.fromkeys(index(instead.values()) if instead else ()):
        moves_as = np.abs(matrices - matrices[:, [to]]).max(axis=(0, 2, 3)) < ALIKE
        found = to_the_nearest(found, sheet.V, skeleton.positions, [to, *(j for j in index(instead) if moves_as[j])])
    return found


def to_the_nearest(W, V, positions, joints):
    away = np.linalg.norm(V[:, None] - positions[joints], axis=2)
    out = W.copy()
    out[:, joints] = W[:, joints].sum(axis=1, keepdims=True) * (away.argmin(axis=1)[:, None] == np.arange(len(joints)))
    return out
