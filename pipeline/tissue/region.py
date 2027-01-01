import itertools
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import ClassVar

import numpy as np

from .. import catalog, graph, meshops, parallel, pose, stretch
from ..forms import spec_of
from ..tree import Tree
from . import anatomy, areolar, cage, cells, equilibrium, fibres, law, measure, refine, sheet, touch, wrap

SIDE = 0.008
MU = 1000.0
FIBRE = 5.0
TENDON_MATRIX, TENDON_FIBRE = 5.0, 10000.0
FASCIA, THICK, SUPPLE = 300.0, 0.001, 0.1
BULK = 900.0
LOOSE, FIRM = 0.003, 2048.0
REACH = 0.0003
CLEFT, PARTLY, GIVES = 0.002, 0.3, 0.02
ROUND = 0.008
CRUSH = 0.003
CLEAR = 0.012
JOINED = 0.02
SHUT = 0.002
PARTED, TIGHT = (0.008, 0.25), (0.008, -1.0)
CLOSES, ROOMY = 0.001, 0.02
FINER = 0.003
OPENS = 0.004
SHORTEST, LONGEST = 0.5, 1.6
TONE, WAKING = 0.15, 30.0
MOST, FREE = 0.50, 0.1
LEAST = 0.5
FULL = 0.8
TOUCHING = 0.00005
BRIDGE = 0.03


def poses_of(spec, *kinds):
    return [spec_of(spec["turns"], angles) for kind in kinds for angles in spec[kind]]


@dataclass
class Motion:
    half: anatomy.Half
    bones: list
    turns: list
    active: list
    joints: list

    def matrices(self, angles):
        return self.half.bone_matrices(self.bones, pose.matrices(self.half.skeleton, spec_of(self.turns, angles)))

    def way(self, here, r, there):
        def at(q):
            return self.matrices([(1 - q) * a + q * b for a, b in zip(here[0], there[0])])

        return at

    def clash(self, angles, walls=False):
        T, bones, out = self.matrices(angles), self.half.bones, []
        hard = {s.id for s in catalog.load() if s.layer == "bones"}
        for a, b in self.joints:
            one, other = self.bones[a], self.bones[b]
            if sum(name.partition("/")[0] in hard for name in (one, other)) < 2 - walls:
                continue
            (V, _), (W, G), M = bones[one], bones[other], np.linalg.solve(T[b], T[a])
            at = V @ M[:3, :3].T + M[:3, 3]
            at = at[((at >= W.min(0)) & (at <= W.max(0))).all(1)]
            if len(at) and anatomy.inside(at, W, G).any() and anatomy.away(V, W, G).min() > JOINED:
                out.append((one, other))
        return out


@dataclass
class Region:
    system: equilibrium.System
    names: list
    bones: list
    half: anatomy.Half
    cages: dict
    fibres: dict
    unclear: dict = field(default_factory=dict)
    bridges: dict = field(default_factory=dict)
    wraps: list = field(default_factory=list)
    turns: list = field(default_factory=list)
    evens: dict = field(default_factory=dict)
    tones: dict = field(default_factory=dict)
    held: dict = field(default_factory=dict)
    gives: dict = field(default_factory=dict)
    active: list = field(default_factory=list)
    joints: list = field(default_factory=list)
    tone: float = TONE
    crowded: list = field(default_factory=list)
    parted: float = PARTED[0]
    divided: dict = field(default_factory=dict)
    reinforce: dict = field(default_factory=dict)
    _looked: ClassVar = None, ()

    def __getstate__(self):
        return {key: value for key, value in vars(self).items() if key not in ("_looked", "_along", "motion")}

    @cached_property
    def motion(self):
        meet = {self.bones[k] for joint in self.joints for k in joint}
        bones = {name: mesh for name, mesh in self.half.bones.items() if name in meet}
        return Motion(replace(self.half, bones=bones, soft={}), self.bones, self.turns, self.active, self.joints)

    def matrices(self, angles):
        return self.motion.matrices(angles)

    def clash(self, angles, walls=False):
        return self.motion.clash(angles, walls)

    def shut(self, T):
        out, pose = np.zeros((2, len(self.system.on.faces)), bool), np.asarray(T).tobytes()
        if self._looked[0] != pose:
            self._looked = pose, parallel.tmap(lambda joint: self._facing(T, *joint), self.joints)
        for (a, b), (faces, far, across, size, closes, inside) in zip(self.joints, self._looked[1]):
            walls = self.system.bones[a].name.startswith("beside/") and self.bones[b].startswith("beside/")
            for own, (reach, facing) in zip(out, (TIGHT if walls else (self.parted, PARTED[1]), TIGHT)):
                under = closes & (far < reach)
                if facing > -1:
                    under[under] = across[under] > facing * size[under] * far[under]
                own[faces[under | inside]] = True
        return out

    def _facing(self, T, a, b):
        s, one, (W, G) = self.system, self.system.bones[a], self.half.bones[self.bones[b]]
        reach, M = TIGHT[0], np.linalg.solve(T[b], T[a])
        corners = (one.V @ M[:3, :3].T + M[:3, 3])[one.F]
        at, low, high = (corners[:, 0] + corners[:, 1] + corners[:, 2]) / 3, W.min(0), W.max(0)
        near = np.flatnonzero(((at > low - reach) & (at < high + reach)).all(1))
        if not len(near):
            return near, np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, bool), np.zeros(0, bool)
        at, corners = at[near], corners[near]
        far, place = anatomy.nearest(at, W, G, reach)
        met, room = np.flatnonzero(np.isfinite(far)), np.full(len(near), np.inf)
        if len(met):
            here, there = (one.V[one.F[near[met]]].mean(1), W, G), (place[met], one.V, one.F)
            room[met] = np.min([anatomy.nearest(*spots, ROOMY)[0] for spots in (here, there)], axis=0)
        outward = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        inside = ((at >= low) & (at <= high)).all(1)
        inside[inside] = anatomy.inside(at[inside], W, G)
        across = np.einsum("ni,ni->n", outward, np.where(np.isfinite(place), place, at) - at)
        size, faces = np.linalg.norm(outward, axis=1), s.first_face[len(s.softs) + a] + near
        return faces, far, across, size, far < room - CLOSES, inside

    def none(self):
        return np.ones((int(self.system.first_cell[len(self.names)]), 6))

    @cached_property
    def _along(self):
        out = np.zeros((*self.system.cells.volume.shape, 3))
        for k, name in enumerate(self.names):
            out[self.system.first_cell[k] : self.system.first_cell[k + 1]] = self.fibres[name].direction
        return out

    def reference(self, x, angles):
        s, out, stretched, R = self.system, self.none(), None, self.matrices(angles)[:, :3, :3]
        for k, name in enumerate(self.names):
            ones, others = self.held[name]
            turned = sum(a * b * _apart(R, one, other) for one, a in ones for other, b in others)
            turned = np.minimum(turned / WAKING, 1.0)
            if np.max(turned) < 1e-6:
                continue
            at, way = slice(s.first_cell[k], s.first_cell[k + 1]), self.fibres[name]
            stretched = cells.stretches(s.cells, x, self._along)[1] if stretched is None else stretched
            long = self.evens[name](stretched[at])
            own = np.clip((1 - self.tones[name](turned**2 * (3 - 2 * turned))) * long, LEAST, 1.0)
            out[at] = np.where(way.clear & (way.tendon < 1), own, 1.0)
        return out

    def way(self, here, r, there):
        moved = self.motion.way(here, r, there)
        if there[1] != "passive":
            return moved

        def at(q):
            return moved(q), self.shapes((1 - q) * r + q * self.none())

        return at

    def shapes(self, r):
        s, made = self.system, []
        for k, name in enumerate(self.names):
            own = r[s.first_cell[k] : s.first_cell[k + 1]]
            made.append(_material(self.cages[name], self.fibres[name], own, self.gives[name])[:2])
        return tuple(np.ascontiguousarray(np.concatenate(parts)) for parts in zip(*made))

    def hold(self, r):
        self.system.cells.S, self.system.cells.a = self.shapes(r)


def lost(half, names, ends):
    table = anatomy.table()["ends"]
    return [f"{name} on {partner}" for name in names for end in ("from", "to") for partner in table[name][end]
            if not any(own in ends[name][end] for own in (half.parts(partner) or [partner]))]  # fmt: skip


def _grown(half, names, ends):
    out = {}
    for group in anatomy.table()["grown"].values():
        own = [name for name in group["muscles"] if name in names]
        if len(own) < 2:
            continue
        middle, within = 0.0, group.get("within", np.inf)
        for end in (end for end in ("from", "to") if end in group):
            middle = np.concatenate([half.soft[n][0][p] for n in own for bone, p in ends[n][end].items()
                                     if bone.partition("/")[0] == group[end]]).mean(0)  # fmt: skip
        for one, other in itertools.permutations(own, 2):
            V = half.soft[one][0]
            near = np.flatnonzero(np.linalg.norm(V - middle, axis=1) < within)
            if len(near := near[anatomy.away(V[near], *half.soft[other]) < stretch.CONTACT]):
                out[one, other] = np.union1d(out.get((one, other), near), near)
    return out


def _apart(R, ones, others):
    turn = np.einsum("aji,bjk->abik", R[ones], R[others])
    cosine = (np.trace(turn, axis1=2, axis2=3) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))).max(initial=0.0))


class _Tone:
    def __init__(self, way, cage, tone=TONE):
        self.tone, self.most = tone, 1 - (1 - MOST) ** (tone / TONE)
        flesh = cage.filled * way.clear * (1 - way.tendon)
        level = np.nan_to_num(way.potential)[np.maximum(cage.corners, 0)][:, cells.KUHN].mean(2)
        free = flesh * ((level > FREE) & (level < 1 - FREE))
        mean = (way.slope * free).sum() / max(free.sum(), 1e-300)
        self.steep = np.where(flesh > 0, way.slope / max(mean, 1e-300), 0.0)

    @staticmethod
    def _stress(short):
        long = 1 / (1 - short)
        return FIBRE * law.pull(long - 1)[1] * long + long**2 - 1 / long

    def __call__(self, share):
        short = np.linspace(0, self.most, 201)
        return np.interp(share * self.steep * self._stress(self.tone), self._stress(short), short)


class Taut:
    def __init__(self, own, r, here, there):
        self.own, self.r, self.here, self.there = own, r, np.array(here[0], float), np.array(there[0], float)
        self.told, s = [], own.system
        for k, name in enumerate(own.names if there[1] != "reference" else ()):
            if name in own.active:
                at = slice(s.first_cell[k], s.first_cell[k + 1])
                self.told.append((at, r[at].copy(), 1 - there[1] * (1 - FULL)))

    def __call__(self, x, s, still=0.0):
        r = self.own.reference(x, (1 - s) * self.here + s * self.there)
        for at, before, after in self.told:
            r[at] = (1 - s) * before + s * after
        if np.abs(r - self.r).max() <= still:
            return None
        self.r = r
        return self.own.shapes(r)


def _material(own, way, r=1.0, gives=1.0):
    w, m = way.tendon, way.direction
    m = np.where(way.clear[..., None], m, [1.0, 0.0, 0.0])
    active = np.where(way.clear, r, 1.0)
    k = np.stack([(1 - w) * FIBRE * MU, w * TENDON_FIBRE * MU], axis=2) * way.clear[..., None]
    taut, beside = law.tendon(m, k[..., 1])
    S = law.matrix((1 - w) * MU, m, active) + (w * TENDON_MATRIX * MU)[..., None, None] * np.eye(3) + beside
    a = np.stack([m / active[..., None], taut], axis=2)
    volume, gives = np.maximum(own.filled.sum(1), 1e-300), np.broadcast_to(gives, len(own.filled))
    mu = ((1 - w) + w * TENDON_MATRIX) * MU
    bulk = BULK * (own.filled * mu).sum(1) / volume * gives
    firm = np.where(gives < 1, 0.0, FIRM * bulk)
    return S * gives[:, None, None, None], a, k * gives[:, None, None], bulk, LOOSE * bulk, firm


def _opened(half, bones, alike, placed, room):
    shapes = dict(half.bones)
    for name in half.parts("beside"):
        (V, F), own = shapes.pop(name), name.partition("/")[2]
        others = [other for other, way in zip(bones, alike) if way != alike[bones.index(own)]]
        stays = ~_approaches(half, V, own, others, placed, room)
        if len(F := F[stays[F].all(1)]):
            used, at = np.unique(F, return_inverse=True)
            shapes[name] = V[used], at.reshape(-1, 3)
    return replace(half, bones=shapes)


def _finer(half, bones, alike, placed, within=SHUT):
    out = {}
    for b, name in enumerate(bones):
        (V, F), others = half.bones[name], [other for other, way in zip(bones, alike) if way != alike[b]]
        near = np.ones(len(V), bool)
        while others:
            edges, which = meshops.edges_of(F)
            size = np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1)
            some = np.flatnonzero((size[which] > FINER).any(1) & near[F].any(1))
            wide = size[which[some]].max(1) * (0.5 if within == SHUT else 2 / 3)
            close = _approaches(
                half, V[F[some]].mean(1), name, others, placed, within + wide, wide=within + wide.max(initial=0.0)
            )
            some = some[close]
            split = np.zeros(len(edges), bool)
            split[which[some]] = True
            if not (split := split & (size > FINER)).any():
                break
            near = np.zeros(len(V) + split.sum(), bool)
            near[F[some]], near[len(V) :] = True, True
            V, F = meshops.halved(V, F, edges, which, split)
        out[name] = V, F
    return out


def _squeezed(half, box, bones, alike, placed, crowded=()):
    cube, tet = np.nonzero(box.filled > 0)
    P = box.X[box.corners[cube[:, None], cells.KUHN[tet]]].mean(1)
    far, own = np.full(len(P), ROUND), np.full(len(P), -1)
    for b, name in enumerate(bones):
        V = half.bones[name][0]
        some = np.flatnonzero(((P > V.min(0) - ROUND) & (P < V.max(0) + ROUND)).all(1))
        if len(some):
            d = anatomy.away(P[some], *half.bones[name])
            d[anatomy.inside(P[some], *half.bones[name])] *= -1.0
            nearer = d < far[some]
            far[some[nearer]], own[some[nearer]] = d[nearer], b
    out = np.zeros(len(box.filled))
    for b in np.unique(own[own >= 0]):
        some = np.flatnonzero(own == b)
        others = [name for name, way in zip(bones, alike) if way != alike[b]]
        shut = _approaches(half, P[some], bones[b], others, placed, CLEFT, offset=far[some])
        for *pair, share in crowded:
            mine = bones[b].partition("/")[0]
            them = [name for name in others if {mine, name.partition("/")[0]} == set(pair)]
            at, rest = (half, P[some], bones[b], them), {name: T[:1] for name, T in placed.items()}
            was = np.minimum(_nearest_bone(*at, rest, deep=True, wide=0.04), 0.04)
            limit = share * (far[some] + was)
            shut |= (far[some] + 0.04 < limit) | _approaches(*at, placed, limit, wide=0.04, offset=far[some])
        shut = some[shut]
        out += np.bincount(cube[shut], box.filled[cube[shut], tet[shut]], len(out))
    return out > PARTLY * np.maximum(box.filled.sum(1), 1e-300)


def _relative(placed, own, name):
    ways = (np.linalg.inv(placed[name]) @ placed[own]).reshape(-1, 16)
    return ways[np.unique(np.round(ways, 7), axis=0, return_index=True)[1]].reshape(-1, 4, 4)


def _approaches(half, points, own, others, placed, limit, wide=0.0, offset=None):
    wide = max(wide, 2 * ROUND)
    limit = np.broadcast_to(limit, len(points))
    out = np.zeros(len(points), bool)
    for name in others:
        which = np.flatnonzero(~out & (limit > 0)) if offset is None else np.flatnonzero(~out)
        if not len(which):
            break
        W, F = half.bones[name]
        low, high = W.min(0) - wide, W.max(0) + wide
        T = _relative(placed, own, name)
        at = points[which] @ T[:, :3, :3].transpose(0, 2, 1) + T[:, None, :3, 3]
        pose, close = np.nonzero(((at > low) & (at < high)).all(2))
        if len(close):
            near, index = at[pose, close], which[close]
            if offset is None:
                bound = max(np.sqrt(np.finfo(float).tiny), np.nextafter(limit[index].max(), np.inf))
                far = anatomy.nearest(near, W, F, bound)[0]
                out[index[far < limit[index]]] = True
                test = ~out[index]
                out[index[test][anatomy.inside(near[test], W, F)]] = True
            else:
                inside = anatomy.inside(near, W, F)
                short = offset[index] < limit[index]
                out[index[inside & short]] = True
                test = ~out[index] & (inside | short)
                where = index[test]
                far = anatomy.away(near[test], W, F)
                out[where[offset[where] + np.where(inside[test], -far, far) < limit[where]]] = True
    return out


def _nearest_bone(half, points, own, others, placed, deep=False, wide=0.0):
    out, wide = np.full(len(points), np.inf), max(wide, 2 * ROUND)
    if not len(points):
        return out
    for name in others:
        W, F = half.bones[name]
        low, high = W.min(0) - wide, W.max(0) + wide
        T = _relative(placed, own, name)
        at = points @ T[:, :3, :3].transpose(0, 2, 1) + T[:, None, :3, 3]
        pose, close = np.nonzero(((at > low) & (at < high)).all(2))
        if len(close):
            near = at[pose, close]
            far = anatomy.away(near, W, F)
            far[anatomy.inside(near, W, F)] *= -1.0 if deep else 0.0
            np.minimum.at(out, close, far)
    return out


def _joints(half, bones, matrices):
    alike, out = anatomy.ways(matrices), set()
    corners = [np.array(list(itertools.product(*zip(V.min(0), V.max(0))))) for V, _ in map(half.bones.get, bones)]
    for T in matrices:
        placed = [c @ M[:3, :3].T + M[:3, 3] for c, M in zip(corners, T)]
        low, high = np.array([c.min(0) for c in placed]) - 0.01, np.array([c.max(0) for c in placed]) + 0.01
        for a, b in itertools.permutations(range(len(bones)), 2):
            if alike[a] != alike[b] and (low[a] < high[b]).all() and (low[b] < high[a]).all():
                out.add((a, b))
    return sorted(out)


def _cleared(half, V, ends, bones, placed, short=0.0):
    joint = lambda name: int(half.weights[name].argmax()) if name in half.weights else name  # noqa: E731
    owned = {}
    for end, own in ends.items():
        for name, points in own.items():
            owned.setdefault(joint(name), []).append((end, name, points))
    whole = {j: np.unique(np.concatenate([p for *_, p in parts])) for j, parts in owned.items()}
    kept = dict(whole)
    for j, points in whole.items():
        others = [name for name in bones if joint(name) != j] if not isinstance(j, str) else []
        if others:
            far = _nearest_bone(half, V[points], owned[j][0][1], others, placed, deep=True)
            if short and any(end == "from" for end, *_ in owned[j]):
                gap = np.min([anatomy.away(V[points], *half.bones[name]) for name in others], axis=0)
                far = np.where(gap < short, far - 1.0, far)
            kept[j] = points[(far >= CRUSH) | (far >= np.sort(far)[-min(stretch.MIN_CONTACTS, len(far))])]
    for one, other in itertools.combinations(sorted(whole, key=lambda j: (-len(whole[j]), str(j))), 2):
        if isinstance(one, str) or isinstance(other, str):
            continue
        far = Tree(V[kept[other]]).query(V[kept[one]])[0]
        clear = far >= CLEAR
        if clear.sum() < stretch.MIN_CONTACTS:
            clear = far >= np.sort(far)[-min(stretch.MIN_CONTACTS, len(far))]
        kept[one] = kept[one][clear]
    out = {end: {} for end in ends}
    for j, parts in owned.items():
        for end, name, points in parts:
            if len(points := np.intersect1d(points, kept[j])):
                out[end][name] = points
    return out


def _lasting(half, V, ends, placed, whole=()):
    out = {end: dict(own) for end, own in ends.items()}
    for end, other in (("from", "to"), ("to", "from")):
        far = [(name, points) for name, points in out[other].items() if name in placed]
        if not far:
            continue
        anchor = np.concatenate([V[points] for _, points in far])
        carried = [np.einsum("qij,nj->qni", placed[name][:, :3, :3], V[points]) + placed[name][:, None, :3, 3]
                   for name, points in far]  # fmt: skip
        moved = np.concatenate(carried, axis=1).mean(1)
        for name, points in list(out[end].items()):
            if name not in placed or name.partition("/")[0] in whole:
                continue
            T = placed[name]
            way = np.einsum("qij,nj->qni", T[:, :3, :3], V[points]) + T[:, None, :3, 3] - moved[:, None]
            share = np.linalg.norm(way, axis=2) / np.linalg.norm(V[points] - anchor.mean(0), axis=1)
            over = np.maximum(share.max(0) / LONGEST, SHORTEST / share.min(0))
            enough = np.sort(over)[min(stretch.MIN_CONTACTS, len(over)) - 1]
            out[end][name] = points[over <= max(1.0, enough)]
    return out


def _bridged(V, F, ends, step):
    part = np.zeros(len(V), int)
    part[F.ravel()] = np.repeat(meshops.components(F, len(V)), 3)
    held = {end: set(part[np.concatenate(list(own.values()))].tolist()) for end, own in ends.items()}
    places, gaps = [], []
    for _ in range(int(part.max()) + 1):
        lacking = [p for p in np.unique(part) if not all(p in own for own in held.values())]
        if not lacking or len(np.unique(part)) == 1:
            break
        own = min(lacking, key=lambda p: (part == p).sum())
        ours, theirs = np.flatnonzero(part == own), np.flatnonzero(part != own)
        far, near = Tree(V[theirs]).query(V[ours])
        a, b, gap = V[ours[far.argmin()]], V[theirs[near[far.argmin()]]], float(far.min())
        if gap > BRIDGE:
            raise ValueError(f"a part of it lies {gap * 1e3:.0f} mm from the rest and lacks an end")
        places.append(a + np.linspace(0, 1, int(gap / step) + 2)[:, None] * (b - a))
        gaps.append(gap)
        to = part[theirs[near[far.argmin()]]]
        part[ours] = to
        for own_ends in held.values():
            if own in own_ends:
                own_ends.add(to)
    return np.concatenate(places) if places else np.empty((0, 3)), gaps


def fixed(half, names, bones, poses=()):
    table = anatomy.table()["ends"]
    matrices = [half.bone_matrices(bones, pose.matrices(half.skeleton, spec)) for spec in ({}, *poses)]
    placed = {name: np.array([T[b] for T in matrices]) for b, name in enumerate(bones)}
    ends, joined = {}, {}
    for name in names:
        V = half.soft[name][0]
        lasting = _lasting(half, V, anatomy.ends(half, name, table[name]), placed, table[name].get("whole", ()))
        ends[name] = _cleared(half, V, lasting, bones, placed, table[name].get("short", 0.0))
        for bone, at in anatomy.on_septum(half, name, table[name]).items():
            ends[name]["from"][bone] = np.union1d(ends[name]["from"].get(bone, at), at)
        for partner, at in (item for own in ends[name].values() for item in own.items()):
            if partner not in bones and partner not in names:
                continue
            for p in at:
                joined.setdefault((name, int(p)), set()).add(partner)
            if partner in half.soft:
                its = half.soft[partner][0]
                near = anatomy.away(its, *half.soft[name]) < stretch.CONTACT
                near &= Tree(V[at]).query(its)[0] < CLEAR
                for p in np.flatnonzero(near):
                    joined.setdefault((partner, int(p)), set()).add(name)
    return ends, joined


def _held(half, bones, alike, ends, cages):
    table = anatomy.table()["ends"]

    def at(partner, end):
        parts = half.parts(partner) or [partner]
        found = {k for k, bone in enumerate(bones) if bone in parts}
        return found or set().union(*(at(next_, end) for next_ in table.get(partner, {}).get(end, ())))

    out = {}
    for name, own in ends.items():
        places = []
        for end in ("from", "to"):
            groups = {}
            for partner, points in own[end].items():
                held = at(partner, end)
                group = groups.setdefault(tuple(sorted({int(alike[k]) for k in held})), (set(), []))
                group[0].update(held)
                group[1].append(cages[name].nodes[points].ravel())
            shares = fibres.shares(cages[name], [np.unique(np.concatenate(nodes)) for _, nodes in groups.values()])
            places.append([(sorted(held), share) for (held, _), share in zip(groups.values(), shares)])
        out[name] = tuple(places)
    return out


def _divisions(refine_from, source, half, names, bones, ends):
    divisions = {}
    spec = anatomy.table()["regions"][refine_from]
    use = [n for n in names if n in spec["soft"]]
    source_bones = [p for n in spec["bones"] for p in source.parts(n)]
    other = ends
    if source_bones != bones or names != spec["soft"]:
        other, _ = fixed(source, use, source_bones, poses_of(spec, "pilot", "fit", "held"))
    for n in use:
        points, faces = half.soft[n]
        held = refine.pins(len(points), other[n], source_bones)
        split = refine.finer if n in spec.get("half_side", ()) else refine.cut
        x, f, edge = split(points, faces, held, spec["side"])
        if len(edge):
            divisions[n] = x, f, edge
    return divisions


def _loose(system, names):
    corners = system.cells.corners
    a, b = np.repeat(corners, 8, 1).ravel(), np.tile(corners, (1, 8)).ravel()
    on = (a >= 0) & (b >= 0)
    piece = graph.parts(system.n, a[on], b[on])[1]
    fixed = np.concatenate([np.flatnonzero(~system.free), system.nodes[system.bonds[:, 0]].ravel()])
    free = np.setdiff1d(piece, piece[fixed])
    return [name for name, own in zip(names, system.of_soft) if np.isin(piece[own], free).any()]


def _matching(one, other):
    where = {tuple(q): n for n, q in enumerate(other.X)}
    return [(n, where.get(tuple(q))) for n, q in enumerate(one.X)]


def _joined(both, ours, theirs, shared):
    meet = [(a, b) for a, b in both if b is not None and (a in ours or b in theirs)]
    if shared:
        return [(a, b) for a, b in meet if a in ours and b in theirs] or meet
    return meet


def _reinforce(system, flesh, volume, local, pins):
    skin = sheet.Membrane.of(sheet.Sheet.of(system.rest, flesh, THICK, FASCIA * MU))
    system.membrane = replace(skin, scale=skin.scale * np.where(system.on.gives[flesh].any(1), 1.0, SUPPLE))
    system.cells.support(system.stress)
    system.firmness = (*system.firmness[:2], system.firmness[2] * volume)
    system.straying *= local
    system.firm[system.core] *= pins
    system._hold()


def build(half, names, frame, poses=(), wraps=(), turns=(), side=SIDE, log=print, before=None, active=(), beside=(),
          opens=OPENS, tone=TONE, crowded=(), refine_from=None, shared_pins=False, reinforce=None,
          half_side=(), slide=None, parted=PARTED[0]):  # fmt: skip
    if unknown := set(half_side).difference(names):
        raise ValueError(f"unknown muscles with half the grid spacing: {sorted(unknown)}")
    bones = [part for name in frame for part in half.parts(name)]
    placed = [pose.matrices(half.skeleton, spec) for spec in ({}, *poses)]
    own = [half.bone_matrices(bones, M) for M in placed]
    alike, poses_of_bones = anatomy.ways(own), {name: np.array([T[b] for T in own]) for b, name in enumerate(bones)}
    half = _opened(anatomy.beside(half, beside, bones, own), bones, alike, poses_of_bones, opens)
    solid = {**half.bones, **_finer(half, bones, alike, poses_of_bones)}
    walls = {wall: bones.index(wall.partition("/")[2]) for wall in half.parts("beside")}
    placed_walls = {wall: poses_of_bones[bones[b]] for wall, b in walls.items()}
    solid |= _finer(half, list(walls), alike[list(walls.values())], placed_walls, TIGHT[0])
    hard, sleeves = [*bones, *walls], {}
    for name in wraps:
        spec = anatomy.table()["wraps"][name]
        a, b = (half.skeleton.positions[half.skeleton.index(f"{joint}_r")] for joint in spec["along"])
        inside = np.concatenate([half.soft[n][0] for n in names] + [half.bones[p][0] for p in half.parts(spec["bone"])])
        W, G, held = wrap.sleeve(inside, a + spec["from"] * (b - a), a + spec["to"] * (b - a))
        if spec["held"] == "edge":
            held = wrap.edge(np.min([anatomy.away(W, *half.bones[p]) for p in half.parts(spec["bone"])], axis=0))
        sleeves[name] = W, G, held
    softs_ = [*names, *sleeves]
    every = [*softs_, *hard]
    number = {name: k for k, name in enumerate(every)}
    meshes = [*(half.soft[n] for n in names), *(s[:2] for s in sleeves.values()), *(solid[n] for n in hard)]
    starts = np.cumsum([0, *(len(V) for V, _ in meshes)])
    V, body = np.concatenate([V for V, _ in meshes]), np.repeat(np.arange(len(meshes)), np.diff(starts))
    F = np.concatenate([F + s for (_, F), s in zip(meshes, starts)])
    ends, joined = fixed(before or half, names, bones, poses)
    if gone := lost(before or half, names, ends):
        log(f"ends that nothing holds: {', '.join(gone)}")
    grown = _grown(before or half, names, ends)
    for (name, partner), points in grown.items():
        for p in points:
            joined.setdefault((name, int(p)), set()).add(partner)
    tied, unclear = [set() for _ in V], {}
    for (name, p), others in joined.items():
        tied[starts[number[name]] + p].update(number[other] for other in others)
    for name in sleeves:
        for own in tied[starts[number[name]] : starts[number[name] + 1]]:
            own.update(range(len(every) - len(hard) + len(bones), len(every)))

    def surfaces(X, reach):
        bond = np.full((len(V), touch.TIES), -1)
        for p, own in enumerate(tied):
            own = sorted(own)[: touch.TIES]
            bond[p, : len(own)] = own
        return touch.Surfaces.of(X, F, body, body >= len(softs_), bond, np.broadcast_to(reach, len(V)))

    on = surfaces(V, REACH)
    left = measure.crossings(on, V)
    for edge, face in left:
        ours, theirs = on.edges[edge], on.faces[face]
        a, b = int(body[ours[0]]), int(body[theirs[0]])
        key = tuple(sorted((every[a], every[b])))
        unclear.setdefault(key, set()).update([*ours.tolist(), *theirs.tolist()])
        for p in ours:
            tied[p].add(b)
        for p in theirs:
            tied[p].add(a)
    for kind, pairs in zip((touch.FACE, touch.EDGE), touch.near(on, V, TOUCHING)[:2]):
        for pair in pairs[touch.distances(kind, V, pairs) < TOUCHING]:
            ours, theirs = (pair[:1], pair[1:]) if kind == touch.FACE else (pair[:2], pair[2:])
            a, b = int(body[ours[0]]), int(body[theirs[0]])
            unclear.setdefault(tuple(sorted((every[a], every[b]))), set()).update(pair.tolist())
            for p in ours:
                tied[p].add(b)
            for p in theirs:
                tied[p].add(a)
    on = surfaces(V, REACH)
    own = [p for p in range(len(V)) if body[p] < len(softs_)]
    log(f"{len(names)} soft bodies, {len(bones)} bones, {len(left)} crossings at rest")
    reach = refine.closest(on, V, REACH)
    wide = np.percentile(reach[own] * 1e3, [5, 25, 50])
    log(f"contact begins at {wide[0]:.2f}, {wide[1]:.2f} and {wide[2]:.2f} mm (5, 25, 50 % of the points)")

    divisions = _divisions(refine_from, before or half, half, names, bones, ends) if refine_from else {}
    divided = {n: v[2] for n, v in divisions.items()}
    at_rest, farther = [], []
    softs, cages, ways, bridges, gives = [], {}, {}, {}, {}
    for name in names:
        k = number[name]
        at = slice(starts[k], starts[k + 1])
        X = V[at]
        Z, faces, edge = divisions.get(name, (X, half.soft[name][1], None))
        try:
            h = side / 2 if name in half_side else side
            also, gaps = _bridged(X, half.soft[name][1], ends[name], h / (2 * cage.FINE))
            box = cage.around(Z, half.soft[name][1], h, also=also)
        except ValueError as problem:
            raise ValueError(f"{name}: {problem}") from None
        if gaps:
            bridges[name] = gaps
        held = {end: np.unique(np.concatenate(list(own.values()))) for end, own in ends[name].items()}
        carried = {end: np.unique(box.nodes[points]) for end, points in held.items()}
        stop = np.setdiff1d(carried["to"], carried["from"])
        share = 1.0 if name.endswith("tendon") else 0.0 if name in anatomy.table().get("fleshy", ()) else None
        way = fibres.of(box, carried["from"], stop, tendon=share)
        bound = refine.pins(len(Z), ends[name], bones)
        at_rest.append(bound[: len(X)])
        tags = on.tied[at]
        current = reach[at]
        if edge is not None:
            for pairs in meshops.generations(len(tags), edge):
                tags = refine.links(tags, pairs)
                current = np.concatenate([current, current[pairs].min(1)])
        farther.append(current)
        gives[name] = np.where(_squeezed(half, box, bones, alike, poses_of_bones, crowded), GIVES, 1.0)
        slack = [part for bone in anatomy.table().get("slack", {}).get(name, ()) for part in half.parts(bone)]
        weak = np.isin(bound, [number[part] - len(softs_) for part in slack if part in number])
        body_ = cells.Cells(box.X, box.corners, box.filled, *_material(box, way, gives=gives[name]))
        softs.append(equilibrium.Soft(name, Z, faces, body_, box.nodes, box.share, box.cell,
                                      np.full(len(box.X), -1), bound, weak=weak | (gives[name][box.cell] < 1),
                                      tied=tags))  # fmt: skip
        cages[name], ways[name] = box, way
    for name, (_, F_, held) in sleeves.items():
        at = slice(starts[number[name]], starts[number[name] + 1])
        bone = number[half.parts(anatomy.table()["wraps"][name]["bone"])[0]] - len(softs_)
        softs.append(equilibrium.thin(name, V[at], F_, THICK, FASCIA * MU, np.where(held, bone, -1), on.tied[at]))
    glue, first = [], np.cumsum([0, *(len(s.cells.X) for s in softs)])
    links = [(name, *item) for name in names for own in ends[name].values() for item in own.items()]
    pairs = [*links, *((*pair, points) for pair, points in grown.items())]
    for i, (name, partner, points) in enumerate(pairs):
        if partner not in cages:
            continue
        a, b = number[name], number[partner]
        back = grown.get((partner, name), np.flatnonzero((on.tied[starts[b] : starts[b + 1]] == a).any(1)))
        ours, theirs = np.unique(cages[name].nodes[points]), np.unique(cages[partner].nodes[back])
        both = _matching(cages[name], cages[partner])
        ours, theirs = set(ours.tolist()), set(theirs.tolist())
        meet = _joined(both, ours, theirs, shared_pins and i >= len(links))
        glue += [(first[a] + n, first[b] + m) for n, m in meet]
    bodies = [equilibrium.Bone(n, *solid[n], on.tied[starts[number[n]] : starts[number[n] + 1]]) for n in hard]
    anchors = None
    if divided:
        reach = np.concatenate([*farther, reach[starts[len(names)] :]])
        at_rest.extend(b.bound for b in softs[len(names) :])
        anchors = equilibrium.attachments(on, np.concatenate(at_rest))
    system = equilibrium.System(softs, bodies, MU, reach, glue, anchors)
    if divided:
        refine.release(system, divided, REACH)
    if slide:
        refine.sliding(system, slide, REACH)
    given = np.concatenate([gives.get(body_.name, np.ones(len(body_.cells.corners))) for body_ in softs])
    system.content = cells.Content.of(system.cells, system.first_cell, given)
    system.on.gives[: system.soft_points] = given[system.cell[: system.soft_points]] < 1
    flesh = system.on.faces[: system.first_face[len(names)]]
    system.epimysium = sheet.Epimysium.of(system.rest, flesh, system.on.gives, THICK, FASCIA * MU)
    if reinforce:
        _reinforce(system, flesh, **reinforce)
    drawn = ~system.on.gives
    drawn[system.bonds[:, 0]] = False
    others = [k for k in range(len(every)) if not len(names) <= k < len(softs_)]
    system.areolar = areolar.Areolar(system.on, system.rest, len(names), others, drawn)
    log(f"{system.n} nodes, {int((system.cells.volume > 0).sum())} tetrahedra, {len(glue)} nodes joined, "
        f"{len(system.bonds)} points bound to bones, {system.start[-1]} points on the surfaces")  # fmt: skip
    still = system.state(system.X, system.points(system.X, np.tile(np.eye(4), (len(hard), 1, 1))), stiffness=False)
    if still.count:
        raise AssertionError(f"{still.count} contacts press at rest")
    if hanging := _loose(system, names):
        raise ValueError(f"a part of {', '.join(hanging)} is fixed to nothing")
    unclear = {k: sorted(v) for k, v in unclear.items()}
    evens = {name: fibres.Even(cages[name], ways[name]) for name in names}
    tones = {name: _Tone(ways[name], cages[name], tone) for name in names}
    held = _held(half, bones, alike, ends, cages)
    joints = _joints(half, hard, [half.bone_matrices(hard, M) for M in placed])
    share = {n: 100 * (cages[n].filled.sum(1) * (gives[n] < 1)).sum() / cages[n].filled.sum() for n in names}
    log("in joints: " + ", ".join(f"{q:.1f} % of {n}" for n, q in share.items() if q > 0.05))
    made = cages, ways, unclear, bridges, list(sleeves), list(turns), evens, tones, held, gives, list(active), joints
    made += tone, [list(one) for one in crowded], parted, divided, reinforce or {}
    return Region(system, names, hard, half, *made)
