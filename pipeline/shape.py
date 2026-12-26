"""Carry the male body to the shape of another one (rig/bodies/<body>.yaml, ADR 43).

BodyParts3D is one man. Another body is the same figure, every structure of it, moved by one continuous map of space,
so that ids, joints and the places on the body go along and neighbours keep tiling. The map comes in two steps:

1. The bones. Trunk, pelvis, head and every limb segment have a map of their own (`bone_maps`), smooth and given by
   the ratios of the body's file; two that meet at a joint agree there.
2. The tissue between them (`Carried`). On the lattice of the skin weights every bone cell goes where its bone goes;
   every other cell goes where the map's local stretch comes nearest, by least squares, to the one asked for: that of
   the bones round it, as the weights share them out, made thinner or thicker across the muscle until each muscle has
   its target volume. One linear system, so one map for muscles, fat and skin alike: nothing opens between two
   muscles and none runs into the other, which thinning each by itself does.

The geometry stage then takes the male body's lattice and its finished meshes through that map (`carry_over`), and keeps
the map for the places on the body that are written on the male one (`place`). Motion is carried by carry.py.
"""

import functools

import numpy as np
from scipy import ndimage, sparse
from scipy.interpolate import PchipInterpolator, RBFInterpolator
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from . import bp3d, geometry, meshops, parallel, rig, skin, tables, voxel
from .lattice import Body, H
from .paths import BODIES, BODY, BUILD, RIG, build_of

SIDES = np.array([[1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]])  # a landmark of the right side and its mirror image
SHELL = 0.005  # metres under the skin of the head that go by its map
FREE = 0.04  # what fat and cavities count in the least squares beside muscle: they take up what is left over
END = 0.030  # metres from a joint over which a long bone keeps its shape; the shaft between takes the length
ROUNDS = 8  # solves at most that bring the muscles to their volumes: the stop while a muscle still misses by NEAR
NEAR = 0.01  # share by which a muscle may miss its volume without another round
THIN = (0.35, 1.6)  # how much thinner or thicker than its bones ask a muscle may be made
AGAIN = 1.5  # how much more than it misses a muscle is changed by: its neighbours and its bones hold back part of it
STEP = 0.95  # of what is left, per step of following the map back


def load(body=BODY):
    """The file of a body: its ratios to the male source."""
    return tables.read(RIG / "bodies" / f"{body}.yaml")


# ------------------------------------------------------------------------------------------------- bones


def _unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def _about_z(degrees):
    """Rotation about the front-to-back axis that takes the right side's limbs away from the midline."""
    a = np.radians(-degrees)
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


class Segment:
    """The map of a limb segment: from its first joint on, lengthwise along the bone and crosswise by `across`, turned
    at the joint by `turn`. Near both joints the bone is scaled alike every way, so that a round end stays round and
    meets the next segment's; the shaft between takes the rest of the length."""

    def __init__(self, start, end, at, length, across, turn):
        self.start, self.at, self.turn = start, np.asarray(at, float), turn
        self.axis = _unit(end - start)
        full, own = np.linalg.norm(end - start), min(END, np.linalg.norm(end - start) / 3)
        knots = [-1.0, 0.0, own, full - own, full, full + 1.0]
        values = [-across, 0.0, across * own, length - across * own, length, length + across]
        self.along, self.across = PchipInterpolator(knots, values), across

    def __call__(self, points):
        v = np.asarray(points, float) - self.start
        t = v @ self.axis
        aside = v - t[:, None] * self.axis
        return self.at + (self.along(t)[:, None] * self.axis + self.across * aside) @ self.turn.T


class Block:
    """The map of a hand, a foot or the head: scaled along three axes of its own about a joint, and turned there."""

    def __init__(self, start, at, axes, scale, turn=None):
        axes = np.array([_unit(a) for a in axes])
        self.start, self.at, self.axis = start, np.asarray(at, float), axes[0]
        self.matrix = (np.eye(3) if turn is None else turn) @ (axes.T * np.asarray(scale)) @ axes

    def __call__(self, points):
        return self.at + (np.asarray(points, float) - self.start) @ self.matrix.T


class Trunk:
    """The map of the trunk: every level at its height, as wide and as deep as the profiles say, about the midline and
    the line of the vertebral bodies."""

    def __init__(self, heights, column, width, depth, middle):
        self.height, self.column, self.width, self.depth, self.middle = heights, column, width, depth, middle

    def __call__(self, points):
        x, y, z = np.asarray(points, float).T
        return np.stack([self.width(y) * x, self.height(y), self.column(y) + self.depth(y) * (z - self.middle(y))], 1)


class Bent:
    """A map with a smooth difference on top that its landmarks give (thin-plate spline)."""

    def __init__(self, base, landmarks, targets):
        self.base = base
        self.spline = RBFInterpolator(landmarks, targets - base(landmarks), kernel="thin_plate_spline")

    def __call__(self, points):
        points = np.asarray(points, float)
        return self.base(points) + self.spline(points)


def _steady(knots, values):
    """A smooth curve through the values, constant beyond the first and the last."""
    curve, low, high = PchipInterpolator(knots, values), knots[0], knots[-1]
    return lambda y: curve(np.clip(y, low, high))


def _onward(knots, values):
    """A smooth curve through the values that goes on straight beyond the first and the last."""
    slope = [(values[1] - values[0]) / (knots[1] - knots[0]), (values[-1] - values[-2]) / (knots[-1] - knots[-2])]
    ends = [knots[0] - 1.0, *knots, knots[-1] + 1.0], [values[0] - slope[0], *values, values[-1] + slope[1]]
    return PchipInterpolator(*ends)


def _pelvis(points, hip):
    """{name: place} of the landmarks on the right hip bone and the sacrum of the source, found by their shape; the
    hip joint at `hip`."""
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
    """{joint: map} of the bones of the right side and the midline: a joint that is not in it goes with its parent's;
    `vertebrae` is the column's own. skeleton: the male body's; points(reference): the surface points of bones as
    rig/joints.yaml names them; skin_points: those of its skin."""
    size = spec["stature"]
    at = {name[:-2] if name.endswith("_r") else name: p for name, p in zip(skeleton.names, skeleton.positions)}
    sole, top = skin_points[:, 1].min(), skin_points[:, 1].max()
    hip = at["thigh"]
    middle = hip[2]  # her frontal plane is where his is

    # levels of the trunk, from the hip joints up, and the profiles over them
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
    skull_at = sole + size * (top - sole) - head[1] * (top - skull)  # the top of the head comes to the stature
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
        return middle + size * (line(y) - middle) + bow * t * (1 - t)  # the arc that so many degrees more make

    def trunk(width, depth):
        return Trunk(height, carried_line, profile(width), profile(depth), line)

    body = trunk(spec["trunk"]["width"], spec["trunk"]["depth"])
    vertebrae = trunk(spec["trunk"]["vertebrae"], spec["trunk"]["vertebrae"])
    maps = {"spine_01": body, "vertebrae": vertebrae}
    neck = vertebrae(at["head"][None])[0]
    maps["head"] = Block(at["head"], neck, np.eye(3), head)  # breadth, height, depth
    if "face" in spec:
        maps["head"] = _faced(maps["head"], spec["face"].values(), size)

    # arm: the shoulder goes with the trunk, every joint after it with the segment before
    limbs, down = spec["limbs"], at["forearm"] - at["upper_arm"]
    maps["upper_arm"] = Segment(
        at["upper_arm"], at["forearm"], body(at["upper_arm"][None])[0],
        size * limbs["upper_arm"]["length"] * np.linalg.norm(down), size * limbs["upper_arm"]["girth"], np.eye(3),
    )  # fmt: skip
    turn = _about_z(limbs["forearm"]["turn"])
    maps["forearm"] = Segment(
        at["forearm"], at["hand"], maps["upper_arm"](at["forearm"][None])[0],
        size * limbs["forearm"]["length"] * np.linalg.norm(at["hand"] - at["forearm"]),
        size * limbs["forearm"]["girth"], turn,
    )  # fmt: skip
    along = _unit(at["middle_01"] - at["hand"])
    side = _unit(at["little_01"] - at["index_01"])
    side = _unit(side - (side @ along) * along)
    scale = size * np.array([limbs["hand"][k] for k in ("length", "breadth", "depth")])
    wrist = maps["forearm"](at["hand"][None])[0]
    maps["hand"] = Block(at["hand"], wrist, (along, side, np.cross(along, side)), scale, turn)

    # leg: the hip joint where the pelvis asks for it, knee and ankle at their heights
    pelvis = spec["pelvis"]
    hip_at = np.array([size * pelvis["hip_joint"] * hip[0], raised("hip", hip[1]), middle])

    def leg(name, start, end, origin, tall):
        turn = _about_z(limbs[name].get("turn", 0.0))
        way = turn @ _unit(end - start)
        return Segment(start, end, origin, (tall - origin[1]) / way[1], size * limbs[name]["girth"], turn)

    maps["thigh"] = leg("thigh", hip, at["shin"], hip_at, raised("knee", at["shin"][1]))
    knee = maps["thigh"](at["shin"][None])[0]
    maps["shin"] = leg("shin", at["shin"], at["foot"], knee, raised("ankle", at["foot"][1]))
    ankle = maps["shin"](at["foot"][None])[0]
    ahead = _unit((at["toes"] - at["foot"]) * [1.0, 0.0, 1.0])
    up = np.array([0.0, 1.0, 0.0])
    length, breadth = (size * limbs["foot"][k] for k in ("length", "breadth"))
    scale = [length, (ankle[1] - sole) / (at["foot"][1] - sole), breadth]
    maps["foot"] = Block(at["foot"], ankle, (ahead, up, np.cross(ahead, up)), scale)

    maps["pelvis"] = _pelvic_map(points, hip, hip_at, body, vertebrae, maps["thigh"], pelvis, size)
    return maps


def _faced(base, places, size):
    """The head's map with its own face: every place moves on by its millimetres on the source, made to size."""
    at = np.array([place["at"] for place in places], float) / 1000
    by = np.array([place.get("by", (0.0, 0.0, 0.0)) for place in places], float) / 1000 * size
    paired = at[:, 0] != 0
    at = np.concatenate([at, at[paired] * [-1.0, 1.0, 1.0]])
    by = np.concatenate([by, by[paired] * [-1.0, 1.0, 1.0]])
    return Bent(base, at, base(at) + by)


def _pelvic_map(points, hip, hip_at, body, vertebrae, thigh, spec, size):
    """The pelvis by its landmarks on top of the trunk's map: round at the hip joint, with the trunk above it and the
    thigh below."""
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
    # above the crest the trunk's own map, down the thigh the thigh's
    ring = np.array([[np.sin(a), 0.0, np.cos(a)] for a in np.linspace(0, np.pi, 5)]) * [-0.14, 0.0, 0.11]
    for rise in (0.20, 0.26):
        around = ring + hip * [0.0, 1.0, 1.0] + [0.0, rise, 0.0]
        source, target = [*source, *around], [*target, *body(around)]
    for drop in (0.20, 0.30):
        around = hip - [0.0, drop, 0.0] + 0.08 * np.array([[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]])
        source, target = [*source, *around], [*target, *thigh(around)]
    source, target = np.array(source), np.array(target)
    pairs = np.concatenate([source * side for side in SIDES]), np.concatenate([target * side for side in SIDES])
    _, once = np.unique(np.round(pairs[0], 6), axis=0, return_index=True)  # a landmark on the midline stands once
    return Bent(body, pairs[0][once], pairs[1][once])


def map_of(skeleton, maps):
    """The key of `maps` that every joint's bones and tissue go by: its own, else its parent's."""
    out = []
    for name, parent in zip(skeleton.names, skeleton.parents):  # parents come before their children
        base = name[:-2] if name.endswith(("_r", "_l")) else name
        out.append(base if base in maps else out[parent] if parent >= 0 else "pelvis")
    return out


def bone_key(skeleton, of, structure, part):
    """The key of the map that a bone part of the source goes by; of: {joint: key} (`map_of`)."""
    binding = skeleton.config["binding"]
    if structure.id in binding["along_chain"]["structures"]:
        return "vertebrae"
    joint = rig._rigid_rule(binding["rigid"], structure.id, part.key or structure.id)
    if joint is None:  # ribs, cartilage and sternum, which follow the vertebrae
        return "spine_01"
    return of[joint if joint in of else joint + "_r"]


# ------------------------------------------------------------------------------------------------- tissue


class Carried:
    """Where the source's tissue goes: the shift of every cell of a lattice over its right half, per limb, since arm and
    flank or hand and thigh touch at rest and go different ways."""

    def __init__(self, shifts, origin, spacing):
        self.shifts, self.origin, self.spacing = shifts, origin, spacing

    def __call__(self, points, limb=0):
        """Where points of the source go, as tissue of the given limb; those of the left half as their mirror images."""
        points = np.asarray(points, float)
        side = np.where(points[..., :1] > 0, -1.0, 1.0) * [1.0, 0.0, 0.0] + [0.0, 1.0, 1.0]
        points = points * side
        at = ((points - self.origin) / self.spacing - 0.5).reshape(-1, 3).T
        shift = self.shifts[limb]
        move = [ndimage.map_coordinates(shift[..., k], at, order=1, mode="nearest") for k in range(3)]
        return (points + np.stack(move, axis=-1).reshape(points.shape)) * side

    def back(self, points, limb, size, rounds=24):
        """Where in the source the points (n, 3) of the carried body come from. From the cell that lands nearest the
        map is followed back step by step; points further from the limb than two cells stay at that first guess. The
        map stretches nowhere by less than a third or more than 1.8, and the steps are sized to settle over all that."""
        shift = self.shifts[limb][:-1]  # without the mirrored cells
        centres = _centres(shift.shape[:3], self.origin, self.spacing).reshape(-1, 3)
        landed = centres + shift.reshape(-1, 3)
        distance, nearest = cKDTree(landed).query(points, workers=parallel.cores())
        found = centres[nearest] + (points - landed[nearest]) / size

        def followed(active):
            for _ in range(rounds):
                if not len(active):
                    break
                delta = self(found[active], limb) - points[active]
                found[active] -= STEP * delta
                active = active[np.abs(delta).max(axis=1) > 1e-8]

        near = np.flatnonzero(distance < 2 * self.spacing)
        parallel.tmap(followed, [near[part] for part in parallel.runs(len(near), 50_000)])
        return found

    def coarser(self):
        """The same map by every second cell each way, small enough to keep (`place`)."""
        return Carried([s[::-1][::2, ::2, ::2][::-1] for s in self.shifts], self._origin_of_half(), 2 * self.spacing)

    def _origin_of_half(self):
        first = (len(self.shifts[0]) - 1) % 2  # the cells are counted from the midline, which keeps its mirrored ones
        return self.origin + self.spacing * np.array([first - 0.5, -0.5, -0.5])


def _filled(moved, stretch, nearest, centres):
    """Per limb the shift of every cell, with a layer of mirrored cells beyond the midline, which nothing crosses.

    moved: (nx, ny, nz, 3) where each cell's centre, of `centres`, goes; stretch: (nx, ny, nz, 3, 3) the map's slope
    there, by which it goes on beyond the limb's own cells; nearest: per limb, the one of those nearest to each cell."""

    def of(near):
        there = moved[near] + np.einsum("...ij,...j->...i", stretch[near], centres - centres[near])
        shift = (there - centres).astype(np.float32)
        return np.concatenate([shift, shift[-1:] * np.float32([-1, 1, 1])])

    return parallel.tmap(of, nearest)


def _centres(shape, origin, spacing):
    axes = [origin[a] + (np.arange(shape[a]) + 0.5) * spacing for a in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


def _slopes(one, points, spacing):
    """The slope (n, 3, 3) of a map at points, across a cell each way."""
    columns = [(one(points + step) - one(points - step)) / spacing for step in np.eye(3) * spacing / 2]
    return np.stack(columns, axis=2)


class Tissue:
    """The linear system of the tissue's map on the weights' lattice, and what it is asked for.

    Between two neighbouring cells i and j the map goes by (S_i + S_j) / 2 of the way from one to the other, S the
    stretch asked for in each cell: `slope`, that of the bones round it, with the tissue's own thickness changed by
    `thin` (per structure). In a limb that is the two directions across its bone, on the trunk, where muscles are
    sheets on the ribs and round the belly, the one towards the skin.
    """

    def __init__(self, skeleton, field, lattice, maps, keys, part_keys, log):
        grid, label, _, part, *_ = lattice
        f = skin.FACTOR
        pads = [((-n) % f, 0) if axis == 0 else (0, (-n) % f) for axis, n in enumerate(label.shape)]
        blocks = np.pad(part, pads)
        nx, ny, nz = (n // f for n in blocks.shape)
        fraction = skin._block_mean((part > 0).astype(np.float32), pads)
        self.bone = fraction >= 4 / 27  # as the weights take a cell for bone
        self.part = blocks.reshape(nx, f, ny, f, nz, f).max(axis=(1, 3, 5))  # two bones of a cell agree at their joint
        self.owner = np.pad(label, pads)[f // 2 :: f, f // 2 :: f, f // 2 :: f]
        del blocks
        self.origin, self.spacing = field.origin, field.spacing
        self.centres = _centres((nx, ny, nz), field.origin, field.spacing)

        # each cell's shares of the maps, from the weights of the joints that go by them
        names = list(dict.fromkeys(keys))
        share = {name: field.values[..., [j for j, key in enumerate(keys) if key == name]].sum(-1) for name in names}
        self.domain = (sum(share.values()) > 0.5) | self.bone
        # the skin of the head goes as its bones do: its nose and lips have none beneath them that would lead them
        shell = ndimage.distance_transform_edt(self.domain) * self.spacing < SHELL
        shell &= ~self.bone & (share["head"] > 0.97)
        free = self.free = self.domain & ~self.bone & ~shell
        n = int(free.sum())
        at = self.centres[free]
        self.start = np.zeros((n, 3))
        self.slope = np.zeros((n, 3, 3))
        self.bound = np.zeros(n)  # share of the limbs' maps: there the tissue lies round a bone
        self.axis = np.zeros((n, 3))
        for name in names:
            w = share[name][free]
            some = np.flatnonzero(w > 1e-3)
            self.start[some] += w[some, None] * maps[name](at[some])
            self.slope[some] += w[some, None, None] * _slopes(maps[name], at[some], self.spacing)
            if hasattr(maps[name], "axis") and name != "head":
                self.bound += w
                self.axis += w[:, None] * maps[name].axis
        total = sum(share[name][free] for name in names)
        self.start /= total[:, None]
        self.slope /= total[:, None, None]
        self.axis /= np.maximum(np.linalg.norm(self.axis, axis=1, keepdims=True), 1e-9)
        self.bound = np.clip(self.bound / total, 0, 1)

        # bone cells go where their bone goes
        self.fixed = np.zeros((nx, ny, nz, 3))
        self.fixed_slope = np.zeros((nx, ny, nz, 3, 3), np.float32)
        for name in dict.fromkeys(part_keys):
            own = self.bone & np.isin(self.part, [i for i, key in enumerate(part_keys, start=1) if key == name])
            self.fixed[own] = maps[name](self.centres[own])
            self.fixed_slope[own] = _slopes(maps[name], self.centres[own], self.spacing)
        self.fixed[shell] = maps["head"](self.centres[shell])
        self.fixed_slope[shell] = _slopes(maps["head"], self.centres[shell], self.spacing)
        # the way to the skin: up the depth below it, evened out
        depth = ndimage.gaussian_filter(ndimage.distance_transform_edt(self.domain), 2.0)
        way = np.stack(np.gradient(depth), axis=-1)[free]
        self.way = way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)

        # limbs: a cell's own, a bone's by its joint; cells of two limbs hang together only close to the limb's joint
        limb_of_joint = skin._limbs(skeleton)
        limb_of_key = {"vertebrae": 0}
        for j, key in enumerate(keys):  # the first joint of a map: in-between joints, of no bone, go by their parent's
            limb_of_key.setdefault(key, limb_of_joint[j])
        # the trunk's tissue on the shoulder blade, which the weights give to the bone, has none of its own there
        self.limb = np.where(free, np.maximum(field.limb, 0), -1)
        of_part = np.array([0, *(limb_of_key[key] for key in part_keys)])
        self.limb[self.bone] = of_part[self.part[self.bone]]
        self.limb[shell] = 0
        self.joined = field.one_piece
        self.limbs = len(skeleton.config["limbs"]) + 1
        self._links(log)

    def _links(self, log):
        """The links between neighbouring cells: the matrix, and what each links."""
        index = np.full(self.domain.shape, -1, np.int64)
        index[self.free] = np.arange(self.free.sum())
        weight = np.where(self.domain, np.where((self.owner > 0) | self.bone, 1.0, FREE), 0.0)
        n, diagonal, rows, cols, values = int(self.free.sum()), np.zeros(int(self.free.sum())), [], [], []
        self.pairs = []  # per axis: (cell, its next one) as flat indices, and the link's weight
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
        # the midline: the trunk's last cells and their mirror images, which go the same way but for x
        wall = np.zeros(self.domain.shape, bool)
        wall[-1] = self.free[-1] & (self.limb[-1] == 0)
        self.wall = wall[self.free] * weight[self.free]
        self.index, self.n = index.ravel(), n
        own = np.arange(n)
        off = (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols)))
        links = sparse.csr_matrix(off, shape=(n, n))
        lonely = diagonal == 0  # cut off from everything: it stays where its bones' maps put it
        self.diagonal = np.where(lonely, 1.0, diagonal)
        self.lonely = lonely
        self.matrix = [links + sparse.csr_matrix((self.diagonal + (2 * self.wall if k == 0 else 0), (own, own)))
                       for k in range(3)]  # fmt: skip
        log(f"tissue: {n / 1e3:.0f}k cells, {int(self.bone.sum()) / 1e3:.0f}k of bone, {int(lonely.sum())} cut off")

    def asked(self, thin):
        """The stretch (n, 3, 3) asked for in every free cell; thin: by lattice label, how thick the structure comes out
        beside what its bones ask for."""
        rho = thin[self.owner[self.free]]
        bound, less = self.bound, 1 - rho
        along = np.einsum("nij,nj->ni", self.slope, self.axis)
        through = np.einsum("nij,nj->ni", self.slope, self.way)
        out = self.slope * (1 - bound * less)[:, None, None]
        out += (bound * less)[:, None, None] * np.einsum("ni,nj->nij", along, self.axis)
        return out - ((1 - bound) * less)[:, None, None] * np.einsum("ni,nj->nij", through, self.way)

    def solve(self, thin, start=None):
        """(where every free cell goes (n, 3), the stretch asked for) with the structures as thick as `thin` says."""
        ask = self.asked(thin)
        stretch = self.fixed_slope.reshape(-1, 3, 3).copy()
        free = np.flatnonzero(self.free.ravel())
        stretch[free] = ask
        fixed = self.fixed.reshape(-1, 3)
        right = np.zeros((self.n, 3))
        for axis, (i, j, w) in enumerate(self.pairs):
            step = (stretch[i, :, axis] + stretch[j, :, axis]) * (self.spacing / 2 * w)[:, None]
            a, b = self.index[i], self.index[j]
            for p, q, other, sign in ((a, b, j, -1.0), (b, a, i, 1.0)):
                mine = p >= 0
                np.add.at(right, p[mine], sign * step[mine])
                held = mine & (q < 0)
                np.add.at(right, p[held], w[held, None] * fixed[other[held]])
        right[:, 0] -= self.wall * ask[:, 0, 0] * self.spacing
        start = self.start if start is None else start
        right[self.lonely] = self.start[self.lonely]
        out = np.empty_like(right)

        def solve_axis(k):
            condition = sparse.diags(1.0 / self.matrix[k].diagonal())
            sol, failed = cg(self.matrix[k], right[:, k], x0=start[:, k], rtol=1e-6, maxiter=4000, M=condition)
            if failed:
                raise RuntimeError("the tissue's map did not settle")
            return sol

        for k, sol in enumerate(parallel.tmap(solve_axis, (0, 1, 2), max_workers=3)):
            out[:, k] = sol
        return out, ask

    def carried(self, moved, ask):
        """The map of a solve, to carry points by."""
        where, stretch = self.fixed.copy(), self.fixed_slope.copy()
        where[self.free], stretch[self.free] = moved, ask
        return Carried(_filled(where, stretch, self.nearest, self.centres), self.origin, self.spacing)

    @functools.cached_property
    def nearest(self):
        """Per limb, for every cell the nearest one that is `usable`, as indices."""

        def to(own):
            return tuple(ndimage.distance_transform_edt(~own, return_distances=False, return_indices=True))

        return parallel.tmap(to, self.usable())

    def usable(self):
        """Per limb, the cells that hold its tissue or bones; close to a limb's joint it is one piece with the trunk."""
        return [self.domain & ((self.limb == k) | self.joined) for k in range(self.limbs)]


# ------------------------------------------------------------------------------------------------- the body


def targets(structures, spec):
    """{structure id: volume beside the source's} of the muscles: by structure, else by group. Names that fit neither
    are an error, as is a muscle without a target."""
    asked = spec["muscles"]
    muscles = [s for s in structures if s.layer == "muscles"]
    if unknown := set(asked) - {s.id for s in muscles} - {s.group for s in muscles}:
        raise ValueError(f"muscles: {sorted(unknown)} are neither muscles nor groups of them")
    if missing := [s.id for s in muscles if s.id not in asked and s.group not in asked]:
        raise ValueError(f"muscles: nothing for {missing}")
    return {s.id: asked.get(s.id, asked.get(s.group)) for s in muscles}


def _fit(tissue, meshes, number, limb, wanted, log):
    """The tissue's map at which every muscle has its volume: each made thinner or thicker by what it misses, round
    after round. Returns the map and {structure id: the volume it has beside the source's}."""
    thin = np.ones(max(number.values()) + 1)
    owner = tissue.owner[tissue.free]
    ways = {sid: 1 + tissue.bound[owner == number[sid]].mean() for sid in wanted if (owner == number[sid]).any()}
    before = {sid: meshops.volume(V, F) for sid in wanted for _, V, F in meshes[sid]}
    moved = None
    for round_ in range(ROUNDS):
        moved, ask = tissue.solve(thin, moved)
        carried = tissue.carried(moved, ask)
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
    return carried, got


def carry_over(structures, log=print):
    """(the lattice, {structure id: [(part key, V, F)]}) of this body: the male one's, carried. Writes into its folder
    the bones as carried (bones.npz, which `geometry.part_mesh` reads) and the map (shape.npz, for `place`)."""
    spec, source, by_id = load(), build_of(BODIES[0]), {s.id: s for s in structures}
    skeleton = rig.build(mesh=geometry.source_mesh)
    lattice, meshes = geometry.load_body(source), geometry.load_meshes(source)
    number = {sid: i for i, sid in enumerate(lattice[5], start=1)}
    maps = bone_maps(
        skeleton,
        lambda ref: rig._points(by_id, [ref], geometry.source_mesh),
        bp3d.load(*geometry.SKIN)[0],
        spec,
    )
    keys = map_of(skeleton, maps)
    of = dict(zip(skeleton.names, keys))
    key_of = {(s.id, p.key or s.id): bone_key(skeleton, of, s, p) for s in structures if s.layer == "bones"
              for p in s.parts}  # fmt: skip
    field = skin.body_field(log, BODIES[0])
    limb = field.structure_limb
    tissue = Tissue(skeleton, field, lattice, maps, keys, [key_of[part] for part in lattice[4]], log)
    del field
    wanted = {sid: ratio for sid, ratio in targets(structures, spec).items() if sid in meshes}
    carried, got = _fit(tissue, meshes, number, limb, wanted, log)

    BUILD.mkdir(parents=True, exist_ok=True)
    bones = {p.element: maps[key_of[s.id, p.key or s.id]](geometry.source_mesh(p)[0])
             for s in structures if s.layer == "bones" for p in s.parts}  # fmt: skip
    geometry.savez(BUILD / "bones.npz", bones)
    kept = carried.coarser()
    shifts = {f"shift{k}": shift for k, shift in enumerate(kept.shifts)} | {"origin": kept.origin}
    joints = {"joints": np.array(skeleton.names), "places": skeleton.positions, "limbs": skin._limbs(skeleton)}
    ratios = {"muscles": np.array(sorted(got)), "volumes": np.array([got[sid] for sid in sorted(got)])}
    geometry.savez(BUILD / "shape.npz", shifts | {"spacing": kept.spacing} | joints | ratios, compressed=True)

    out = {}
    for sid, parts in meshes.items():
        soft = by_id[sid].layer != "bones"
        out[sid] = [(key, carried(V, limb[number[sid]]) if soft else maps[key_of[sid, key]](V), F)
                    for key, V, F in parts]  # fmt: skip
    return _lattice(structures, lattice, geometry.load_solids(source), carried, tissue, limb, spec["stature"], log), out


def _source_of(grid, way, origin, spacing):
    """The points of the source that the voxels of a block of the carried lattice come from, (3, nx, ny, nz), by the
    `way` back into it of a limb: linear between its cells, along one axis after the other."""
    at = [np.clip((grid.centers(a) - origin[a]) / spacing - 0.5, 0, way.shape[a] - 1) for a in range(3)]
    low = [np.minimum(axis.astype(int), count - 2) for axis, count in zip(at, way.shape)]
    out = np.moveaxis(way[tuple(slice(cell[0], cell[-1] + 2) for cell in low)], -1, 0).astype(float)
    for a in range(3):
        share, own = (at[a] - low[a]).reshape(-1, *(1,) * (2 - a)), low[a] - low[a][0]
        below = out.take(own, a + 1)
        out = below + share * (out.take(own + 1, a + 1) - below)
    return out.astype(np.float32)


def _come_from(lo, occ, block, back):
    """The voxels of a block of the carried lattice that a structure takes: (flat indices into it, distances).
    `occ`: its solid in the source's lattice from the cell `lo` on, `back` (of a grid) where in the source its voxels
    come from. `_lattice` gives each voxel to the structure it lies deepest in, as the source's were given."""
    own = voxel.Grid(tuple(int(v) for v in lo), occ.shape, H)
    occ = np.pad(occ, 3)
    own = voxel.Grid(tuple(v - 3 for v in own.lo), occ.shape, H)
    if own.lo[0] + own.shape[0] > 0:  # up to the midline the solid goes on into its mirror image
        occ[-3:] = occ[-6:-3][::-1]
    distance = voxel.sdf(occ, H, smooth=0, reach=3)
    found, depth, plane = [], [], block.shape[1] * block.shape[2]
    for part in parallel.runs(block.shape[0], 16):  # a few planes at a time stay in a core's cache
        slab = voxel.Grid((block.lo[0] + part.start, *block.lo[1:]), (part.stop - part.start, *block.shape[1:]), H)
        at = [p / H - o - 0.5 for p, o in zip(back(slab), own.lo)]
        d = ndimage.map_coordinates(distance, at, order=1, mode="nearest").ravel()
        found.append(np.flatnonzero(d <= 0))
        depth.append(d[found[-1]])
        found[-1] += part.start * plane
    return np.concatenate(found), np.concatenate(depth)


def _lattice(structures, lattice, solids, carried, tissue, limb, size, log):
    """The carried body on a lattice of its own (lattice.Body), as `geometry.build_body` makes the male one."""
    grid, label, inside, _, parts, ids = lattice
    landed = carried(tissue.centres[tissue.domain])
    for k, own in enumerate(tissue.usable()):
        landed = np.concatenate([landed, carried(tissue.centres[own], k)])
    landed = landed[landed[:, 0] < 0]
    g = voxel.Grid.around(landed.min(0) - 0.004, landed.max(0) + 0.004, H)
    new = voxel.Grid(g.lo, (-g.lo[0], g.shape[1], g.shape[2]), H)
    log(f"lattice {new.shape} at {H * 1000:.2f} mm, {np.prod(new.shape) / 1e6:.1f} M voxels")

    # the way back on a coarse lattice over the new one, per limb
    spacing = tissue.spacing
    shape = tuple(int(np.ceil(n * H / spacing)) + 1 for n in new.shape)
    at = _centres(shape, new.origin, spacing).reshape(-1, 3)
    back = [carried.back(at, k, size).reshape(*shape, 3).astype(np.float32) for k in range(tissue.limbs)]

    # inside the skin: every limb's own share of it
    f = skin.FACTOR
    pads = [((-n) % f, 0) if axis == 0 else (0, (-n) % f) for axis, n in enumerate(label.shape)]
    filled = skin._block_mean(inside.astype(np.float32), pads)
    within = np.zeros(new.shape, bool)
    shares = [np.pad(np.where(own, filled, 0.0), ((0, 1), (0, 0), (0, 0)), mode="edge") for own in tissue.usable()]

    def fill(part):
        tall = part.stop - part.start
        slab = voxel.Grid((new.lo[0], new.lo[1] + part.start, new.lo[2]), (new.shape[0], tall, new.shape[2]), H)
        for way, share in zip(back, shares):
            points = _source_of(slab, way, new.origin, spacing)
            there = [(p - o) / spacing - 0.5 for p, o in zip(points, tissue.origin)]
            within[:, part] |= ndimage.map_coordinates(share, there, order=1, mode="constant") > 0.5

    parallel.tmap(fill, parallel.runs(new.shape[1], 50))

    body = Body(new, np.zeros(new.shape, np.uint16), np.full(new.shape, np.inf, np.float32), within, None)
    body.part = np.zeros(new.shape, np.uint16)
    for sid in ids:
        body.number(str(sid))  # the source's numbers
    geometry.claim_bones(body, structures)

    soft = [s for s in structures if s.layer != "bones" and s.id in body.index]
    boxes = ndimage.find_objects(label, max_label=len(ids))
    jobs = []  # (structure, its number or -1, its limb, the first of its cells in the source's lattice, past the last)
    for s in soft:
        n = body.index[s.id]
        if boxes[n - 1] is not None:
            jobs.append((s.id, n, int(limb[n]), [b.start for b in boxes[n - 1]], [b.stop for b in boxes[n - 1]]))
    for sid, (own, mask) in solids.items():  # the head's solid, meshed whole and kept beside the labels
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
        occ = solids[sid][1] if n < 0 else label[tuple(slice(a, b) for a, b in zip(lo, hi))] == n
        source_of = functools.partial(_source_of, way=back[k], origin=new.origin, spacing=spacing)
        return block, *_come_from(np.add(grid.lo, lo), occ, block, source_of)

    for (sid, n, *_), (block, at, d) in zip(jobs, parallel.tmap(taken, jobs)):
        at = np.unravel_index(at, block.shape)
        own = block.slices_in(new)
        if n < 0:
            mask = np.zeros(block.shape, bool)
            mask[at] = True
            body.solid[sid] = (block, mask)
            continue
        win = d < body.dist[own][at]
        at = tuple(a[win] for a in at)
        body.label[own][at] = n
        body.dist[own][at] = d[win]
    body.inside |= body.label > 0
    return body


# ------------------------------------------------------------------------------------------------- places on the body


@functools.cache
def _kept(body):
    """What `carry_over` left of a body: the map, {joint: its place on the male body} and {joint: its limb}."""
    data = np.load(build_of(body) / "shape.npz")
    shifts = [data[f"shift{k}"] for k in range(sum(name.startswith("shift") for name in data.files))]
    names = [str(name) for name in data["joints"]]
    places, limbs = dict(zip(names, data["places"])), dict(zip(names, data["limbs"].tolist()))
    return Carried(shifts, data["origin"], float(data["spacing"])), places, limbs


def carry_points(body, points, limb=0):
    """Where points of the source go on a carried body, as tissue of the given limb (0 trunk and head, 1 arm, 2 leg)."""
    return _kept(body)[0](points, limb)


def place(skeleton, joint, offset, facing=None, proud=0.0):
    """(offset, facing) on this body of a place that the male rest pose has at `offset` metres from a joint (its name)
    with the skin facing `facing` there, skeleton being this body's. `proud`: so far out of the skin along `facing`
    lies the place itself, the middle of a bar in the hand: the skin is carried, the bar stays as thick."""
    offset = np.asarray(offset, float)
    if skeleton.body == BODIES[0]:
        return offset, facing
    carried, joints, limbs = _kept(skeleton.body)
    limb, facing = limbs[joint], None if facing is None else np.asarray(facing, float)
    at = joints[joint] + offset - (0.0 if facing is None else proud * facing)
    if facing is not None:  # the skin's normal goes by the inverse of the map's slope
        facing = _unit(np.linalg.solve(_slopes(lambda p: carried(p, limb), at[None], 0.01)[0].T, facing))
    there = carried(at[None], limb)[0] + (0.0 if facing is None else proud * facing)
    if abs(at[0]) < 1e-9:  # a place on the midline stays there
        there[0] = 0.0
    return there - skeleton.positions[skeleton.index(joint)], facing


def turns(body):
    """{joint: rotation} of the limb segments of a body that stand another way at rest than the male one's, from each on
    down to the next one named."""
    limbs = load(body)["limbs"]
    return {joint: _about_z(limbs[joint].get("turn", 0.0)) for joint in ("forearm", "thigh", "shin") if joint in limbs}
