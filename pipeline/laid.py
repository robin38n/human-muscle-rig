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
COSTS = (
    "contact",
    "volume",
    "fair",
    "flat",
    "stands",
    "settled",
    "stay",
    "pull",
    "blend",
    "fills",
    "deep",
    "enclosed",
    "keeps",
)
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


def _broadly(V, area):
    first, near = Tree(V).within(V, 2.5 * AS_BROAD)
    own = np.repeat(np.arange(len(V)), np.diff(first))
    much = np.exp(-((V[near] - V[own]) ** 2).sum(axis=1) / (2 * AS_BROAD**2))
    return np.maximum(area, np.bincount(own, much * area[near], len(V)) / np.bincount(own, much, len(V)))


class Sheet:
    def __init__(self, parts, touches=MIDDLE, even=None):
        self.V, self.F = V, F = meshops.merge(parts)
        self.ends = np.cumsum([(len(P), len(T)) for P, T in parts], axis=0, dtype=np.int64)
        n = len(V)
        self.normals = meshops.vertex_normals(V, F)
        part = np.repeat(np.arange(len(parts)), [len(P) for P, _ in parts])
        faces = meshops.face_areas(V, F)
        self.area = np.bincount(F.ravel(), np.repeat(faces / 3, 3), n)
        edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        edges, back = np.unique(edges, axis=0, return_inverse=True)
        along = np.bincount(back.ravel(), np.tile(faces / 3, 3))
        beside = pairs(V, TOUCH)
        beside = beside[part[beside[:, 0]] != part[beside[:, 1]]]
        self.through = through = self._through()
        facing = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        fan = Rows.listed(F.ravel(), np.repeat(np.arange(len(F)), 3), 1.0, n, len(F))[through[:, 0]]
        size = np.maximum(np.linalg.norm(fan @ facing, axis=1), 1e-12)
        self.fan = Rows(fan.first, fan.to, fan.value / size[fan.row()], len(F))
        self.thick = self.thickness(V)
        self.stiff = self.area[through[:, 0]] / np.maximum(self.thick, 0.003) ** 2

        def spring(ends, area, least):
            length = np.linalg.norm(V[ends[:, 0]] - V[ends[:, 1]], axis=1)
            return length, area / np.maximum(length, least) ** 2

        first = lambda ends: self.area[ends[:, 0]]  # noqa: E731
        kinds = [
            (edges, *spring(edges, along, 0.002), SHORT),
            (through, *spring(through, ASLANT * first(through), 0.003), 1.0),
            (beside, spring(beside, 0, 1)[0], TOGETHER * first(beside) / OUT**2, 1.0),
        ]
        self.pairs, self.length, self.cost = (np.concatenate(some) for some in list(zip(*kinds))[:3])
        self.short = np.concatenate([np.full(len(ends), short) for ends, *_, short in kinds])
        self.corners = np.concatenate([np.repeat(np.arange(n)[:, None], 3, axis=1), *[F] * len(touches)])
        self.within = np.concatenate([np.tile([1.0, 0, 0], (n, 1)), np.repeat(touches, len(F), axis=0)])
        self.shares = np.concatenate([self.area, *[faces / len(touches)] * len(touches)]) / 2
        facing = facing / np.maximum(np.linalg.norm(facing, axis=1), 1e-12)[:, None]
        self.facing = np.concatenate([self.normals, *[facing] * len(touches)])
        i, j = np.concatenate([edges, beside]).T
        self.mean = Rows.summed(np.r_[i, j], np.r_[j, i], 1.0, n).over_row_sums()
        self.like, self.weigh = self.mean, self.area
        if even:
            self.like, self.weigh = _from_around(V, self.area, even), _broadly(V, self.area)

    def enclosed(self, much):
        if not much:
            return np.empty((0, 2))
        costs = []
        first, face = 0, 0
        for end, stop in self.ends:
            V, F = self.V[first:end], self.F[face:stop] - first
            initial = 6 * meshops.volume(V, F)
            edges, which = meshops.edges_of(F)
            sides = 2 * which + (F < F[:, [1, 2, 0]])
            if not (initial > 0 and (np.bincount(sides.ravel(), minlength=2 * len(edges)) == 1).all()):
                raise ValueError("each part of the sheet must enclose a positive volume")
            costs.append([initial, 2 * much * self.area[first:end].sum() / initial**2])
            first, face = end, stop
        return np.asarray(costs)

    def spots(self, of_points):
        return np.einsum("sk,sk...->s...", self.within, of_points[self.corners])

    def thickness(self, x):
        a, b, c = (x[self.F[:, k]] for k in range(3))
        out = self.fan @ np.cross(b - a, c - a)
        return np.einsum("...k,...k->...", x[self.through[:, 0]] - x[self.through[:, 1]], out)

    def _through(self):
        distance, near = Tree(self.V).query(self.V, k=min(24, len(self.V)), reach=ACROSS)
        a, b = np.nonzero(np.isfinite(distance))
        other = near[a, b]
        facing = np.einsum("ij,ij->i", self.normals[a], self.normals[other]) < -0.4
        a, first = np.unique(a[facing], return_index=True)
        return np.c_[a, other[facing][first]]


def _touching(sheet, moves, beneath, above, trunk, contact, stands, settled, covered, deep, keeps):
    (sink, lift, against), still = (*contact, contact[0])[:3], sheet.spots(sheet.V)
    off, way = beneath.at(still)
    inner = np.einsum("ij,ij->i", sheet.facing, way) < FACING * np.linalg.norm(way, axis=1)
    beside = np.minimum(OUTSIDE[0] * off, OUTSIDE[1])
    least, most = np.where(inner, np.minimum(off, keeps), beside), np.maximum(np.minimum(off, stands), MOST) + SLACK
    lifts = 2 * sheet.shares * inner * (lift + settled * sheet.spots(trunk))
    kinds = [(least, most, 2 * sheet.shares * sink, lifts)]
    if above:
        least = np.minimum(OUTSIDE[0] * above.at(still)[0], OUTSIDE[1])
        sinks = 2 * sheet.shares * ~inner * against * sheet.spots(covered)
        kinds.append((least, np.full(len(least), np.inf), sinks, np.zeros(len(least))))
    rows, names = [], ("corners", "shares", "above", "least", "most", "sink", "lift")
    for which, (least, most, sinks, lifts) in enumerate(kinds):
        some = moves[sheet.corners].any(axis=1) & ((sinks > 0) | (lifts > 0))
        columns = sheet.corners, sheet.within, np.full(len(some), which == 1), least, most, sinks, lifts
        rows.append([column[some] for column in columns])
    columns = dict(zip(names, map(np.concatenate, zip(*rows))))
    return native.struct("lying", "Touches", **columns, deep=deep[0], deeper=deep[1])


def searched(
    sheet, matrices, joints, held, given, start, beneath, above=None, trunk=None, *, contact=CONTACT, volume=VOLUME,
    fair=FAIR, flat=(0.0, AS_BROAD), stands=np.inf, settled=0.0, stay=0.0, pull=TOGETHER, beside=None, rises=None,
    covered=None, blend=0, fills=False, deep=(1.0, 0.0), enclosed=0.0, keeps=LEAST,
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
        "laid", "Sheet", poses=poses, joints=len(joints), ends=sheet.ends, enclosed=sheet.enclosed(enclosed),
        moves=moves, places=places, pairs=sheet.pairs,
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

    if not blend:
        search(*STEPS)
        return w
    search(STEPS[0])
    apart = places - places.mean(axis=1, keepdims=True)
    carries = np.sqrt((apart**2).sum(axis=(2, 3)) / poses)
    for steps, _ in STEPS[1:]:
        w[moves] = _together(w, carries, sheet.mean, blend)[moves]
        search((steps, THOSE_IT_HAS))
    return w


def _together(w, carries, mean, rounds):
    much = w * carries
    for _ in range(rounds):
        much = (much + mean @ much) / 2
    much += LEAST_SHARE * (w > HARDLY)
    rank = np.argsort(np.argsort(-much, axis=1, kind="stable"), axis=1)
    some = np.where(rank < KEPT, np.maximum(w, LEAST_SHARE), 0)
    return some / some.sum(axis=1, keepdims=True)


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


def weights(skeleton, spec, parts, W, under, bones, matrices, beside=(), follows=(), cover=()):
    sheet = Sheet(parts, SPREAD if spec.get("spread") else MIDDLE, spec.get("even"))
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
    above = None
    if cover:
        hides = upright(skeleton, matrices)
        above = Beneath(cover, matrices, lo, hi, COVER_CLOSED, spec.get("trunk", False), hides)
    costs = {name: spec[name] for name in COSTS if name in spec}
    if above:
        costs["covered"] = under_the_cover(sheet.V, above)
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
