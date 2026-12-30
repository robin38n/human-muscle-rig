import functools

import numpy as np
import scipy
from scipy import ndimage, sparse

from . import bodies, bp3d, catalog, conjugate, geometry, lattice, meshops, native, parallel, rig, skin, voxel
from .lattice import Body, H
from .paths import BODIES, BUILD, build_of

SIDES = np.array([[1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]])
SHELL = 0.005
FREE = 0.04
END = 0.030
ROUNDS = 8
NEAR = 0.01
THIN = (0.35, 1.6)
AGAIN = 1.5
NOWHERE = 1e6
ROOM = 4


class Segment:
    def __init__(self, start, end, at, length, across, turn):
        self.start, self.at, self.turn = start, np.asarray(at, float), turn
        self.axis = bodies.unit(end - start)
        full, own = np.linalg.norm(end - start), min(END, np.linalg.norm(end - start) / 3)
        knots = [-1.0, 0.0, own, full - own, full, full + 1.0]
        values = [-across, 0.0, across * own, length - across * own, length, length + across]
        self.along, self.across = scipy.interpolate.PchipInterpolator(knots, values), across

    def __call__(self, points):
        v = np.asarray(points, float) - self.start
        t = v @ self.axis
        aside = v - t[:, None] * self.axis
        return self.at + (self.along(t)[:, None] * self.axis + self.across * aside) @ self.turn.T


class Block:
    def __init__(self, start, at, axes, scale, turn=None):
        axes = np.array([bodies.unit(a) for a in axes])
        self.start, self.at, self.axis = start, np.asarray(at, float), axes[0]
        self.matrix = (np.eye(3) if turn is None else turn) @ (axes.T * np.asarray(scale)) @ axes

    def __call__(self, points):
        return self.at + (np.asarray(points, float) - self.start) @ self.matrix.T


class Trunk:
    def __init__(self, heights, column, width, depth, middle):
        self.height, self.column, self.width, self.depth, self.middle = heights, column, width, depth, middle

    def __call__(self, points):
        x, y, z = np.asarray(points, float).T
        return np.stack([self.width(y) * x, self.height(y), self.column(y) + self.depth(y) * (z - self.middle(y))], 1)


class Bent:
    def __init__(self, base, landmarks, targets):
        self.base = base
        self.spline = scipy.interpolate.RBFInterpolator(
            landmarks, targets - base(landmarks), kernel="thin_plate_spline"
        )

    def __call__(self, points):
        points = np.asarray(points, float)
        return self.base(points) + self.spline(points)


def _steady(knots, values):
    curve, low, high = scipy.interpolate.PchipInterpolator(knots, values), knots[0], knots[-1]
    return lambda y: curve(np.clip(y, low, high))


def _onward(knots, values):
    slope = [(values[1] - values[0]) / (knots[1] - knots[0]), (values[-1] - values[-2]) / (knots[-1] - knots[-2])]
    ends = [knots[0] - 1.0, *knots, knots[-1] + 1.0], [values[0] - slope[0], *values, values[-1] + slope[1]]
    return scipy.interpolate.PchipInterpolator(*ends)


def _pelvis(points, hip):
    bone, sacrum = points("hip_bone"), points("sacrum")
    x, y, z = (bone - hip).T
    low = y.min()

    def most(where, score):
        found = bone[where]
        return found[np.argmax(score[where])]

    return {
        "crest_top": most(y > 0, y),
        "crest_side": most(y > 0.07, -x),
        "asis": most(y > 0.045, z),
        "psis": most(y > 0.02, -z),
        "brim": most((np.abs(z) < 0.005) & (y > 0.025) & (y < 0.045), x),
        "ischial_spine": most((np.abs(y) < 0.015) & (z < -0.030), x),
        "tuber_low": most(y < 0, -y),
        "tuber_side": most(y < low + 0.035, -x),
        "tuber_back": most(y < low + 0.05, -z),
        "tuber_medial": most(y < low + 0.008, x),
        "ramus": most((y > low + 0.008) & (y < low + 0.013), x),
        "symphysis_top": most(bone[:, 0] > -0.012, y),
        "symphysis_low": most(bone[:, 0] > -0.012, -y),
        "ala": sacrum[np.argmin(sacrum[:, 0])],
        "coccyx": sacrum[np.argmin(sacrum[:, 1])],
    }


def _ball(radius, n=24):
    i = np.arange(n) + 0.5
    up, round_ = 1 - 2 * i / n, i * np.pi * (3 - np.sqrt(5))
    return radius * np.stack([np.sqrt(1 - up**2) * np.cos(round_), up, np.sqrt(1 - up**2) * np.sin(round_)], 1)


def bone_maps(skeleton, points, skin_points, spec):
    size = spec["stature"]
    at = {name[:-2] if name.endswith("_r") else name: p for name, p in zip(skeleton.names, skeleton.positions)}
    sole, top = skin_points[:, 1].min(), skin_points[:, 1].max()
    hip = at["thigh"]
    middle = hip[2]

    tenth, notch = points("ribs/R10")[:, 1].min(), points("sternum/manubrium")[:, 1].max()
    crest, skull = points("hip_bone")[:, 1].max(), at["head"][1]
    level = {"hip": hip[1], "crest": crest, "waist": (crest + tenth) / 2, "rib_10": tenth}
    level |= {"chest": at["spine_05"][1], "notch": notch, "neck": at["neck_02"][1], "skull": skull}

    def raised(name, y):
        return sole + size * spec["heights"][name] * (y - sole)

    def profile(values):
        knots = [(level[name], size * value) for name, value in values.items()]
        return _steady(*zip(*knots))

    head = np.array(spec["head"]) * size
    skull_at = sole + size * (top - sole) - head[1] * (top - skull)
    heights = [(level[name], raised(name, level[name])) for name in ("hip", "crest", "rib_10", "notch")]
    height = _onward(*zip(*heights, (skull, skull_at)))
    discs = [(points(f"intervertebral_discs/{d}").min(0) + points(f"intervertebral_discs/{d}").max(0)) / 2
             for d in ("L5", "L3", "L1", "T10", "T6", "T2", "C7", "C5", "C3")]  # fmt: skip
    column = [(hip[1], hip[2]), *((d[1], d[2]) for d in discs), (skull, at["head"][2])]
    line = _steady(*zip(*column))
    sacrum, twelfth = discs[0][1], points("thoracic_vertebrae/T12")[:, 1].mean()
    bow = np.radians(spec["trunk"]["lordosis"]) * size * (twelfth - sacrum) / 2

    def carried_line(y):
        t = np.clip((y - sacrum) / (twelfth - sacrum), 0.0, 1.0)
        return middle + size * (line(y) - middle) + bow * t * (1 - t)

    def trunk(width, depth):
        return Trunk(height, carried_line, profile(width), profile(depth), line)

    body = trunk(spec["trunk"]["width"], spec["trunk"]["depth"])
    vertebrae = trunk(spec["trunk"]["vertebrae"], spec["trunk"]["vertebrae"])
    maps = {"spine_01": body, "vertebrae": vertebrae}
    neck = vertebrae(at["head"][None])[0]
    maps["head"] = Block(at["head"], neck, np.eye(3), head)
    if "face" in spec:
        maps["head"] = _faced(maps["head"], spec["face"].values(), size)

    limbs, down = spec["limbs"], at["forearm"] - at["upper_arm"]
    maps["upper_arm"] = Segment(
        at["upper_arm"], at["forearm"], body(at["upper_arm"][None])[0],
        size * limbs["upper_arm"]["length"] * np.linalg.norm(down), size * limbs["upper_arm"]["girth"], np.eye(3),
    )  # fmt: skip
    turn = bodies.about_z(limbs["forearm"]["turn"])
    maps["forearm"] = Segment(
        at["forearm"], at["hand"], maps["upper_arm"](at["forearm"][None])[0],
        size * limbs["forearm"]["length"] * np.linalg.norm(at["hand"] - at["forearm"]),
        size * limbs["forearm"]["girth"], turn,
    )  # fmt: skip
    along = bodies.unit(at["middle_01"] - at["hand"])
    side = bodies.unit(at["little_01"] - at["index_01"])
    side = bodies.unit(side - (side @ along) * along)
    scale = size * np.array([limbs["hand"][k] for k in ("length", "breadth", "depth")])
    wrist = maps["forearm"](at["hand"][None])[0]
    maps["hand"] = Block(at["hand"], wrist, (along, side, np.cross(along, side)), scale, turn)

    pelvis = spec["pelvis"]
    hip_at = np.array([size * pelvis["hip_joint"] * hip[0], raised("hip", hip[1]), middle])

    def leg(name, start, end, origin, tall):
        turn = bodies.about_z(limbs[name].get("turn", 0.0))
        way = turn @ bodies.unit(end - start)
        return Segment(start, end, origin, (tall - origin[1]) / way[1], size * limbs[name]["girth"], turn)

    maps["thigh"] = leg("thigh", hip, at["shin"], hip_at, raised("knee", at["shin"][1]))
    knee = maps["thigh"](at["shin"][None])[0]
    maps["shin"] = leg("shin", at["shin"], at["foot"], knee, raised("ankle", at["foot"][1]))
    ankle = maps["shin"](at["foot"][None])[0]
    ahead = bodies.unit((at["toes"] - at["foot"]) * [1.0, 0.0, 1.0])
    up = np.array([0.0, 1.0, 0.0])
    length, breadth = (size * limbs["foot"][k] for k in ("length", "breadth"))
    scale = [length, (ankle[1] - sole) / (at["foot"][1] - sole), breadth]
    maps["foot"] = Block(at["foot"], ankle, (ahead, up, np.cross(ahead, up)), scale)

    maps["pelvis"] = _pelvic_map(points, hip, hip_at, body, vertebrae, maps["thigh"], pelvis, size)
    return maps


def _faced(base, places, size):
    at = np.array([place["at"] for place in places], float) / 1000
    by = np.array([place.get("by", (0.0, 0.0, 0.0)) for place in places], float) / 1000 * size
    paired = at[:, 0] != 0
    at = np.concatenate([at, at[paired] * [-1.0, 1.0, 1.0]])
    by = np.concatenate([by, by[paired] * [-1.0, 1.0, 1.0]])
    return Bent(base, at, base(at) + by)


def _pelvic_map(points, hip, hip_at, body, vertebrae, thigh, spec, size):
    found = _pelvis(points, hip)
    if set(found) != set(spec["landmarks"]):
        raise ValueError(f"pelvis.landmarks needs exactly {sorted(found)}")
    source, target = [], []
    for name, place in found.items():
        x, y, z = spec["landmarks"][name]
        off = size * np.array([y, z]) * (place - hip)[1:]
        source.append(place)
        target.append([size * x * place[0], *(hip_at[1:] + off)])
    socket = hip + _ball(0.027)
    source, target = [*source, *socket], [*target, *(hip_at + size * spec["socket"] * (socket - hip))]
    base = points("sacrum")
    top = base[base[:, 1] > base[:, 1].max() - 0.010].mean(0) * [0.0, 1.0, 1.0]
    source, target = [*source, top], [*target, vertebrae(top[None])[0]]
    ring = np.array([[np.sin(a), 0.0, np.cos(a)] for a in np.linspace(0, np.pi, 5)]) * [-0.14, 0.0, 0.11]
    for rise in (0.20, 0.26):
        around = ring + hip * [0.0, 1.0, 1.0] + [0.0, rise, 0.0]
        source, target = [*source, *around], [*target, *body(around)]
    for drop in (0.20, 0.30):
        around = hip - [0.0, drop, 0.0] + 0.08 * np.array([[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]])
        source, target = [*source, *around], [*target, *thigh(around)]
    source, target = np.array(source), np.array(target)
    pairs = np.concatenate([source * side for side in SIDES]), np.concatenate([target * side for side in SIDES])
    _, once = np.unique(np.round(pairs[0], 6), axis=0, return_index=True)
    return Bent(body, pairs[0][once], pairs[1][once])


def map_of(skeleton, maps):
    out = []
    for name, parent in zip(skeleton.names, skeleton.parents):
        base = name[:-2] if name.endswith(("_r", "_l")) else name
        out.append(base if base in maps else out[parent] if parent >= 0 else "pelvis")
    return out


def bone_key(skeleton, of, structure, part):
    binding = skeleton.config["binding"]
    if structure.id in binding["along_chain"]["structures"]:
        return "vertebrae"
    joint = rig._rigid_rule(binding["rigid"], structure.id, part.key or structure.id)
    if joint is None:
        return "spine_01"
    return of[joint if joint in of else joint + "_r"]


def _filled(moved, stretch, nearest, centres, cells):
    nx, ny, nz, _ = moved.shape
    moved, stretch, centres = moved.reshape(-1, 3), stretch.reshape(-1, 3, 3), centres.reshape(-1, 3)
    every = np.arange(len(centres))

    def of(limb):
        shift, own = np.zeros((nx + 1, ny, nz, 3), np.float32), every if cells is None else cells[limb]
        for some in (own[part] for part in parallel.runs(len(own), 100_000)):
            near, at = nearest[limb][some], centres[some]
            there = moved[near] + np.einsum("nij,nj->ni", stretch[near], at - centres[near])
            shift[:-1].reshape(-1, 3)[some] = there - at
        shift[-1] = shift[-2] * np.float32([-1, 1, 1])
        return shift

    return parallel.tmap(of, range(len(nearest)))


def _share(values, cells, shape, keys, name):
    out = np.zeros(shape, np.float32)
    out.reshape(-1)[cells] = values[:, [j for j, key in enumerate(keys) if key == name]].sum(-1)
    return out


class Tissue:
    def __init__(self, skeleton, field, body, maps, keys, part_keys, log):
        self.bone, self.owner = field.bone, field.owner
        nx, ny, nz = field.owner.shape
        blocks = lattice.blocks(body.part, skin.FACTOR)[0]
        self.part = blocks.max(axis=(1, 3, 5))
        self.origin, self.spacing = field.origin, field.spacing
        self.centres = bodies.centres((nx, ny, nz), field.origin, field.spacing)

        names = list(dict.fromkeys(keys))
        held = field.values.reshape(-1, len(keys))[field.cells]
        given = functools.partial(_share, held, field.cells, field.owner.shape, keys)
        share = dict(zip(names, parallel.tmap(given, names)))
        del held, given
        self.domain = (sum(share.values()) > 0.5) | self.bone
        deep = ndimage.distance_transform_edt(self.domain)
        shell = deep * self.spacing < SHELL
        shell &= ~self.bone & (share["head"] > 0.97)
        free = self.free = self.domain & ~self.bone & ~shell
        n = int(free.sum())
        at = self.centres[free]
        self.start = np.zeros((n, 3))
        self.slope = np.zeros((n, 3, 3))
        self.bound = np.zeros(n)
        self.axis = np.zeros((n, 3))
        for name in names:
            w = share[name][free]
            some = np.flatnonzero(w > 1e-3)
            self.start[some] += w[some, None] * maps[name](at[some])
            self.slope[some] += w[some, None, None] * bodies.slopes(maps[name], at[some], self.spacing)
            if hasattr(maps[name], "axis") and name != "head":
                self.bound += w
                self.axis += w[:, None] * maps[name].axis
        total = sum(share[name][free] for name in names)
        self.start /= total[:, None]
        self.slope /= total[:, None, None]
        self.axis /= np.maximum(np.linalg.norm(self.axis, axis=1, keepdims=True), 1e-9)
        self.bound = np.clip(self.bound / total, 0, 1)

        self.fixed = np.zeros((nx, ny, nz, 3))
        self.fixed_slope = np.zeros((nx, ny, nz, 3, 3), np.float32)
        for name in dict.fromkeys(part_keys):
            own = self.bone & np.isin(self.part, [i for i, key in enumerate(part_keys, start=1) if key == name])
            self.fixed[own] = maps[name](self.centres[own])
            self.fixed_slope[own] = bodies.slopes(maps[name], self.centres[own], self.spacing)
        self.fixed[shell] = maps["head"](self.centres[shell])
        self.fixed_slope[shell] = bodies.slopes(maps["head"], self.centres[shell], self.spacing)
        way = np.stack(np.gradient(ndimage.gaussian_filter(deep, 2.0)), axis=-1)[free]
        self.way = way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)

        limb_of_joint = skin._limbs(skeleton)
        limb_of_key = {"vertebrae": 0}
        for j, key in enumerate(keys):
            limb_of_key.setdefault(key, limb_of_joint[j])
        self.limb = np.where(free, np.maximum(field.limb, 0), -1)
        of_part = np.array([0, *(limb_of_key[key] for key in part_keys)])
        self.limb[self.bone] = of_part[self.part[self.bone]]
        self.limb[shell] = 0
        self.joined = field.one_piece
        self.limbs = len(skeleton.config["limbs"]) + 1

    def link(self, log):
        index = np.full(self.domain.shape, -1, np.int64)
        index[self.free] = np.arange(self.free.sum())
        weight = np.where(self.domain, np.where((self.owner > 0) | self.bone, 1.0, FREE), 0.0)
        n, diagonal, rows, cols, values = int(self.free.sum()), np.zeros(int(self.free.sum())), [], [], []
        self.pairs = []
        for axis in range(3):
            near, far = [slice(None)] * 3, [slice(None)] * 3
            near[axis], far[axis] = slice(0, -1), slice(1, None)
            near, far = tuple(near), tuple(far)
            own = self.domain[near] & self.domain[far] & (self.free[near] | self.free[far])
            own &= (self.limb[near] == self.limb[far]) | (self.joined[near] & self.joined[far])
            flat = np.arange(self.domain.size).reshape(self.domain.shape)
            i, j, w = flat[near][own], flat[far][own], np.minimum(weight[near], weight[far])[own]
            self.pairs.append((i, j, w))
            a, b = index.ravel()[i], index.ravel()[j]
            for p, q in ((a, b), (b, a)):
                mine = p >= 0
                np.add.at(diagonal, p[mine], w[mine])
                both = mine & (q >= 0)
                rows.append(p[both]), cols.append(q[both]), values.append(-w[both])
        wall = np.zeros(self.domain.shape, bool)
        wall[-1] = self.free[-1] & (self.limb[-1] == 0)
        self.wall = wall[self.free] * weight[self.free]
        self.index, self.n = index.ravel(), n
        own = np.arange(n)
        off = (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols)))
        links = sparse.csr_matrix(off, shape=(n, n))
        lonely = diagonal == 0
        self.diagonal = np.where(lonely, 1.0, diagonal)
        self.lonely = lonely
        across, along = (
            conjugate.System(links + sparse.csr_matrix((diagonal, (own, own))), 1.0 / diagonal)
            for diagonal in (self.diagonal + 2 * self.wall, self.diagonal)
        )
        self.systems = across, along, along
        log(f"tissue: {n / 1e3:.0f}k cells, {int(self.bone.sum()) / 1e3:.0f}k of bone, {int(lonely.sum())} cut off")

    def asked(self, thin):
        rho = thin[self.owner[self.free]]
        bound, less = self.bound, 1 - rho
        along = np.einsum("nij,nj->ni", self.slope, self.axis)
        through = np.einsum("nij,nj->ni", self.slope, self.way)
        out = self.slope * (1 - bound * less)[:, None, None]
        out += (bound * less)[:, None, None] * np.einsum("ni,nj->nij", along, self.axis)
        return out - ((1 - bound) * less)[:, None, None] * np.einsum("ni,nj->nij", through, self.way)

    def _pulls(self, stretch):
        fixed, right, in_c = self.fixed.reshape(-1, 3), np.zeros((self.n, 3)), _pulls()
        for axis, (i, j, w) in enumerate(self.pairs):
            if in_c:
                in_c(len(i), i, j, w, self.index, axis, self.spacing / 2, stretch, fixed, right)
                continue
            step = (stretch[i, :, axis] + stretch[j, :, axis]) * (self.spacing / 2 * w)[:, None]
            a, b = self.index[i], self.index[j]
            for p, q, other, sign in ((a, b, j, -1.0), (b, a, i, 1.0)):
                mine = p >= 0
                np.add.at(right, p[mine], sign * step[mine])
                held = mine & (q < 0)
                np.add.at(right, p[held], w[held, None] * fixed[other[held]])
        return right

    def solve(self, thin, start=None):
        ask = self.asked(thin)
        stretch = self.fixed_slope.reshape(-1, 3, 3).copy()
        stretch[np.flatnonzero(self.free.ravel())] = ask
        right = self._pulls(stretch)
        right[:, 0] -= self.wall * ask[:, 0, 0] * self.spacing
        start = self.start if start is None else start
        right[self.lonely] = self.start[self.lonely]
        out = np.empty_like(right)

        def solve_axis(k):
            sol, failed = self.systems[k].solve(right[:, k], start[:, k], rtol=1e-6, maxiter=4000)
            if failed:
                raise RuntimeError("the tissue's map did not settle")
            return sol

        for k, sol in enumerate(parallel.tmap(solve_axis, (0, 1, 2), max_workers=3)):
            out[:, k] = sol
        return out, ask

    def carried(self, moved, ask, cells=None):
        where, stretch = self.fixed.copy(), self.fixed_slope.copy()
        where[self.free], stretch[self.free] = moved, ask
        return bodies.Carried(_filled(where, stretch, self.nearest, self.centres, cells), self.origin, self.spacing)

    def read_at(self, points):
        low = np.floor((lattice.on_right(points) - self.origin) / self.spacing - 0.5).astype(int)
        corners = np.clip(low[:, None] + list(np.ndindex(2, 2, 2)), 0, np.array(self.domain.shape) - 1)
        return np.unique(np.ravel_multi_index(corners.reshape(-1, 3).T, self.domain.shape))

    @functools.cached_property
    def nearest(self):

        def to(own):
            near = ndimage.distance_transform_edt(~own, return_distances=False, return_indices=True)
            return np.ravel_multi_index(near.reshape(3, -1), own.shape)

        return parallel.tmap(to, self.usable())

    def usable(self):
        return [self.domain & ((self.limb == k) | self.joined) for k in range(self.limbs)]


def _pulls():
    whole, real, wholes, reals = native.WHOLE, native.REAL, native.WHOLES, native.REALS
    singles = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    return native.compiled("carried", "pulls", whole, wholes, wholes, reals, wholes, whole, real, singles, reals, reals)


def targets(structures, spec):
    asked = spec["muscles"]
    muscles = [s for s in structures if s.layer == "muscles"]
    if unknown := set(asked) - {s.id for s in muscles} - {s.group for s in muscles}:
        raise ValueError(f"muscles: {sorted(unknown)} are neither muscles nor groups of them")
    if missing := [s.id for s in muscles if s.id not in asked and s.group not in asked]:
        raise ValueError(f"muscles: nothing for {missing}")
    return {s.id: asked.get(s.id, asked.get(s.group)) for s in muscles}


def _fit(tissue, meshes, number, limb, wanted, log):
    thin = np.ones(max(number.values()) + 1)
    owner = tissue.owner[tissue.free]
    ways = {sid: 1 + tissue.bound[owner == number[sid]].mean() for sid in wanted if (owner == number[sid]).any()}
    before = {sid: meshops.volume(V, F) for sid in wanted for _, V, F in meshes[sid]}
    moved, points = None, [[np.zeros((0, 3))] for _ in range(tissue.limbs)]
    for sid in wanted:
        points[limb[number[sid]]] += [V for _, V, _ in meshes[sid]]
    cells = [tissue.read_at(np.concatenate(of_limb)) for of_limb in points]
    for round_ in range(ROUNDS):
        moved, ask = tissue.solve(thin, moved)
        carried = tissue.carried(moved, ask, cells)
        got = {sid: meshops.volume(carried(V, limb[number[sid]]), F) / before[sid] for sid in wanted
               for _, V, F in meshes[sid]}  # fmt: skip
        off = {sid: got[sid] / wanted[sid] for sid in ways if wanted[sid]}
        worst = max(off, key=lambda sid: abs(np.log(off[sid])))
        log(f"tissue, round {round_ + 1}: {worst} has {got[worst]:.3f} of its volume, asked for {wanted[worst]:g}")
        if abs(np.log(off[worst])) < NEAR:
            break
        for sid, ratio in off.items():
            at = number[sid]
            thin[at] = np.clip(thin[at] * ratio ** (-AGAIN / ways[sid]), *THIN)
    else:
        log(f"tissue: stopped after {ROUNDS} rounds, {worst} {got[worst] / wanted[worst] - 1:+.1%} off its volume")
    del tissue.systems, tissue.pairs
    return tissue.carried(moved, ask), got


def _build(log=print):
    geometry.save(*carry_over(catalog.load(), log))


def carry_over(structures, log=print):
    spec, source, by_id = bodies.load(), build_of(BODIES[0]), {s.id: s for s in structures}
    skeleton = rig.frame(log, BODIES[0])
    his, meshes = lattice.load(source), lattice.load_meshes(source)
    maps = bone_maps(
        skeleton,
        lambda ref: rig._points(by_id, [ref], lattice.source_mesh),
        bp3d.load(*lattice.SKIN)[0],
        spec,
    )
    keys = map_of(skeleton, maps)
    of = dict(zip(skeleton.names, keys))
    key_of = {(s.id, p.key or s.id): bone_key(skeleton, of, s, p) for s in structures if s.layer == "bones"
              for p in s.parts}  # fmt: skip
    field = skin.body_field(log, BODIES[0])
    limb = field.structure_limb
    tissue = Tissue(skeleton, field, his, maps, keys, [key_of[part] for part in his.parts], log)
    del field
    his.part = None
    wanted = {sid: ratio for sid, ratio in targets(structures, spec).items() if sid in meshes}
    BUILD.mkdir(parents=True, exist_ok=True)
    with parallel.threads(1) as beside:
        bones = beside.submit(_store_bones, structures, maps, key_of)
        tissue.link(log)
        carried, got = _fit(tissue, meshes, his.index, limb, wanted, log)
        way = beside.submit(_store_way, carried.coarser(), skeleton, got)
        bones.result()
        out = {}
        for sid, parts in meshes.items():
            soft = by_id[sid].layer != "bones"
            out[sid] = [(key, carried(V, limb[his.index[sid]]) if soft else maps[key_of[sid, key]](V), F)
                        for key, V, F in parts]  # fmt: skip
        body = _lattice(structures, his, carried, tissue, limb, spec["stature"], log)
        way.result()
    return body, out


def _store_bones(structures, maps, key_of):
    bones = {p.element: maps[key_of[s.id, p.key or s.id]](lattice.source_mesh(p)[0])
             for s in structures if s.layer == "bones" for p in s.parts}  # fmt: skip
    lattice.savez(BUILD / "bones.npz", bones)


def _store_way(carried, skeleton, volumes):
    shifts = {f"shift{k}": shift for k, shift in enumerate(carried.shifts)} | {"origin": carried.origin}
    joints = {"joints": np.array(skeleton.names), "places": skeleton.positions, "limbs": skin._limbs(skeleton)}
    muscles = sorted(volumes)
    ratios = {"muscles": np.array(muscles), "volumes": np.array([volumes[sid] for sid in muscles])}
    lattice.savez(BUILD / "shape.npz", shifts | {"spacing": carried.spacing} | joints | ratios, compressed=True)


def _in_c():
    real, wholes, reals = native.REAL, native.WHOLES, native.REALS
    singles, truths = (np.ctypeslib.ndpointer(kind, flags="C_CONTIGUOUS") for kind in (np.float32, bool))
    block = wholes, wholes, reals, singles, wholes, real, singles, wholes
    within = native.compiled("carried", "within", *block, reals, real, reals, truths)
    taken = native.compiled("carried", "taken", *block, wholes, real, real, reals, wholes, singles, wholes)
    return within and (within, taken)


class Back:
    def __init__(self, way, origin, spacing):
        self.way, self.origin, self.spacing = way, origin, spacing
        self.in_c = _in_c()

    def _between(self, grid):
        counts = self.way.shape[:3]
        at = [np.clip((grid.centers(a) - self.origin[a]) / self.spacing - 0.5, 0, counts[a] - 1) for a in range(3)]
        low = [np.minimum(axis.astype(int), count - 2) for axis, count in zip(at, counts)]
        return low, [axis - cell for axis, cell in zip(at, low)]

    def _asked(self, grid, field):
        low, share = (np.concatenate(axes) for axes in self._between(grid))
        counts = np.array(self.way.shape[:3])
        return np.array(grid.shape), low, share, self.way, counts, NOWHERE / 2, field, np.array(field.shape)

    def __call__(self, grid):
        low, share = self._between(grid)
        out = np.moveaxis(self.way[tuple(slice(cell[0], cell[-1] + 2) for cell in low)], -1, 0).astype(float)
        for a in range(3):
            own = low[a] - low[a][0]
            below = out.take(own, a + 1)
            out = below + share[a].reshape(-1, *(1,) * (2 - a)) * (out.take(own + 1, a + 1) - below)
        return out.astype(np.float32)

    def within(self, grid, share, origin, out):
        if self.in_c:
            line = np.empty((self.way.shape[2], 3))
            return self.in_c[0](*self._asked(grid, share), np.asarray(origin, float), self.spacing, line, out)
        there = [(p - o) / self.spacing - 0.5 for p, o in zip(self(grid), origin)]
        out |= ndimage.map_coordinates(share, there, order=1, mode="constant") > 0.5

    def taken(self, grid, distance, lo, reach):
        if self.in_c:
            found, depth = np.empty(np.prod(grid.shape), np.int64), np.empty(np.prod(grid.shape), np.float32)
            line, count = np.empty((self.way.shape[2], 3)), np.zeros(1, np.int64)
            self.in_c[1](*self._asked(grid, distance), np.array(lo), H, reach, line, found, depth, count)
            return found[: count[0]].copy(), depth[: count[0]].copy()
        at = [p / H - o - 0.5 for p, o in zip(self(grid), lo)]
        d = ndimage.map_coordinates(distance, at, order=1, mode="nearest").ravel()
        found = np.flatnonzero(d <= 0)
        return found, d[found]


def _slabs(grid, thick):
    for part in parallel.runs(grid.shape[0], thick):
        yield part, voxel.Grid((grid.lo[0] + part.start, *grid.lo[1:]), (part.stop - part.start, *grid.shape[1:]), H)


def _come_from(lo, occ, block, back, reach=5):
    occ = np.pad(occ, 3)
    lo = tuple(int(v) - 3 for v in lo)
    if lo[0] + occ.shape[0] > 0:
        occ[-3:] = occ[-6:-3][::-1]
    distance = voxel.sdf(occ, H, smooth=0, reach=reach)
    found, depth = zip(*(back.taken(slab, distance, lo, reach) for _, slab in _slabs(block, 16)))
    starts = (part.start * block.shape[1] * block.shape[2] for part, _ in _slabs(block, 16))
    return np.concatenate([at + start for at, start in zip(found, starts)]), np.concatenate(depth)


def _held_by_limb(his, limb, limbs):
    of_label = np.zeros(len(his.index) + 1, np.uint8)
    of_label[1:] = 1 << limb[1 : len(his.index) + 1]
    blocks, pads = lattice.blocks(of_label[his.label], skin.FACTOR)
    held = np.bitwise_or.reduce(blocks, axis=(1, 3, 5))
    for own, mask in his.solid.values():
        at = np.argwhere(mask) + np.subtract(own.lo, his.grid.lo) + [pad[0] for pad in pads]
        held[tuple((at // skin.FACTOR).T)] |= 1
    return [held >> k & 1 == 1 for k in range(limbs)]


def _back(carried, tissue, held, limb, size, shape, origin):
    way, spacing = np.full((*shape, 3), NOWHERE, np.float32), tissue.spacing
    there = np.floor((carried(tissue.centres[held | tissue.usable()[limb]], limb) - origin) / spacing).astype(int)
    near = np.zeros(shape, bool)
    near[tuple(there[((there >= 0) & (there < shape)).all(axis=1)].T)] = True
    near = ndimage.maximum_filter(near, 2 * ROOM + 1)
    way[near] = carried.back(bodies.centres(shape, origin, spacing)[near], limb, size)
    return Back(way, origin, spacing)


def _lattice(structures, his, carried, tissue, limb, size, log):
    grid, label = his.grid, his.label
    landed = carried(tissue.centres[tissue.domain])
    for k, own in enumerate(tissue.usable()):
        landed = np.concatenate([landed, carried(tissue.centres[own], k)])
    landed = landed[landed[:, 0] < 0]
    g = voxel.Grid.around(landed.min(0) - 0.004, landed.max(0) + 0.004, H)
    new = voxel.Grid(g.lo, (-g.lo[0], g.shape[1], g.shape[2]), H)
    log(f"lattice {new.shape} at {H * 1000:.2f} mm, {np.prod(new.shape) / 1e6:.1f} M voxels")

    spacing = tissue.spacing
    shape = tuple(int(np.ceil(n * H / spacing)) + 1 for n in new.shape)
    back = [_back(carried, tissue, held, k, size, shape, new.origin)
            for k, held in enumerate(_held_by_limb(his, limb, tissue.limbs))]  # fmt: skip

    filled = skin.block_mean(his.inside)
    within = np.zeros(new.shape, bool)
    shares = [np.pad(np.where(own, filled, 0.0), ((0, 1), (0, 0), (0, 0)), mode="edge") for own in tissue.usable()]

    def fill(slab):
        for way, share in zip(back, shares):
            way.within(slab[1], share, tissue.origin, within[slab[0]])

    parallel.tmap(fill, _slabs(new, 8))

    body = Body(new, np.zeros(new.shape, np.uint16), np.full(new.shape, np.inf, np.float32), within, None)
    body.part = np.zeros(new.shape, np.uint16)
    body.index = dict(his.index)
    geometry.claim_bones(body, structures)

    soft = [s for s in structures if s.layer != "bones" and s.id in body.index]
    boxes = ndimage.find_objects(label, max_label=len(his.index))
    jobs = []
    for s in soft:
        n = body.index[s.id]
        if boxes[n - 1] is not None:
            jobs.append((s.id, n, int(limb[n]), [b.start for b in boxes[n - 1]], [b.stop for b in boxes[n - 1]]))
    for sid, (own, mask) in his.solid.items():
        lo = np.subtract(own.lo, grid.lo)
        jobs.append((sid, -1, 0, lo.tolist(), (lo + mask.shape).tolist()))

    def block_of(k, lo, hi):
        corners = np.meshgrid(*(np.linspace(a, b, 9) for a, b in zip(lo, hi)), indexing="ij")
        there = carried((np.stack(corners, -1).reshape(-1, 3) + grid.lo) * H, k)
        g = voxel.Grid.around(there.min(0), there.max(0), H, pad=6)
        low = np.maximum(g.lo, new.lo)
        high = np.minimum(np.add(g.lo, g.shape), np.add(new.lo, new.shape))
        return voxel.Grid(tuple(int(v) for v in low), tuple(int(v) for v in np.maximum(high - low, 1)), H)

    def taken(job):
        sid, n, k, lo, hi = job
        block = block_of(k, lo, hi)
        occ = his.solid[sid][1] if n < 0 else label[tuple(slice(a, b) for a, b in zip(lo, hi))] == n
        return block, *_come_from(np.add(grid.lo, lo), occ, block, back[k])

    for (sid, n, *_), (block, at, d) in zip(jobs, parallel.tmap(taken, jobs)):
        at = np.unravel_index(at, block.shape)
        own = block.slices_in(new)
        if n < 0:
            mask = np.zeros(block.shape, bool)
            mask[at] = True
            body.solid[sid] = (block, mask)
            continue
        body.compete(n, own, at, d)
    body.inside |= body.label > 0
    return body
