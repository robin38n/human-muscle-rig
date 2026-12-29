from dataclasses import dataclass

import numpy as np

from . import bodies, tables
from .paths import RIG
from .rig import MIRROR_AXIS, MIRROR_POINT

TABLE = RIG / "muscles.yaml"
PAST = "past"
SIDES = {"front": (0.0, 0.0, 1.0), "back": (0.0, 0.0, -1.0)}
ON_THE_CHEST = {"scapula"}
LEAST = 0.005
INSET = 0.9


@dataclass(frozen=True)
class Line:
    muscle: str
    newtons: float | None
    points: tuple
    around: dict


@dataclass(frozen=True)
class Wind:
    joint: int
    radius: float
    side: np.ndarray
    axis: np.ndarray | None = None
    rest: float = 0.0

    def mirrored(self, skeleton):
        axis = None if self.axis is None else self.axis * MIRROR_AXIS
        return Wind(int(skeleton.mirror[self.joint]), self.radius, self.side * MIRROR_POINT, axis, self.rest)


@dataclass(frozen=True)
class Place:
    joint: int
    offset: np.ndarray
    winds: tuple = ()

    def mirrored(self, skeleton):
        winds = tuple(w.mirrored(skeleton) for w in self.winds)
        return Place(int(skeleton.mirror[self.joint]), self.offset * MIRROR_POINT, winds)


def unit(v):
    return v / np.linalg.norm(v)


def closest(c, p, q):
    d = q - p
    return p + np.clip((c - p) @ d / max(d @ d, 1e-12), 0, 1) * d


def tree_path(parents, a, b):

    def up(j):
        out = [j]
        while parents[out[-1]] >= 0:
            out.append(parents[out[-1]])
        return out

    ua, ub = up(a), up(b)
    common = next(j for j in ua if j in ub)
    return ua[: ua.index(common) + 1] + ub[: ub.index(common)][::-1]


def crossed(parents, a, b):
    way = tree_path(parents, a, b)
    return [here if parents[here] == there else there for here, there in zip(way, way[1:])]


def joint(skeleton, bone):
    return skeleton.index(bone if bone in skeleton.names else f"{bone}_r")


def bone(skeleton, joint):
    return skeleton.names[joint].removesuffix("_r").removesuffix("_l")


def load(skeleton, muscles=None, path=TABLE):
    size = 1.0 if skeleton.body == bodies.BODIES[0] else bodies.load(skeleton.body)["stature"]

    def point(bone, place):
        j = joint(skeleton, bone)
        name = skeleton.names[j]
        return j, bodies.place(skeleton, name, np.asarray(place, float) - bodies.his(skeleton, name))[0]

    def wound(given):
        if given == PAST:
            return PAST
        side = given.get("side")
        side = None if side is None else np.array(SIDES[side] if isinstance(side, str) else side, float)
        return given["radius"] * size, side, given.get("axis")

    return [
        Line(
            muscle,
            float(line["newtons"]) if "newtons" in line else None,
            tuple(point(*place) for place in line["path"]),
            {bone: wound(given) for bone, given in line.get("round", {}).items()},
        )
        for muscle, lines in tables.read(path)["muscles"].items()
        if muscles is None or muscle in muscles
        for line in lines
    ]


def does(path=TABLE):
    out = {}
    for muscle, entries in tables.read(path)["does"].items():
        own = out[muscle] = {}
        for entry in entries:
            name, over = next(iter(entry.items())) if isinstance(entry, dict) else (entry, None)
            own[name.removeprefix("-")] = -1 if name.startswith("-") else 1, over
    return out


def right(skeleton, table=None):
    out = []
    for line in load(skeleton) if table is None else table:
        winds = [(), *(tuple(_winds(skeleton, line, a, b)) for a, b in zip(line.points, line.points[1:]))]
        out.append((line, [Place(j, offset, w) for (j, offset), w in zip(line.points, winds, strict=True)]))
    return out


def _winds(skeleton, line, before, here):
    (i, a), (j, b) = before, here
    a, b = a + skeleton.positions[i], b + skeleton.positions[j]
    for c in crossed(skeleton.parents, i, j):
        name, axes = bone(skeleton, c), skeleton.axes[skeleton.names[c]]
        given, centre = line.around.get(name), skeleton.positions[c]
        hinge = len(axes) < 3
        held = hinge or name in ON_THE_CHEST or {i, j} & set(skeleton.eases.get(c, ()))
        if given == PAST or given is None and held:
            continue
        if given is None:
            nearest = np.linalg.norm(closest(centre, a, b) - centre)
            ends = min(np.linalg.norm(a - centre), np.linalg.norm(b - centre))
            given = min(nearest, INSET * ends), None, None
            if given[0] < LEAST:
                continue
        radius, side, about = given
        side = unit(unit(a - centre) + unit(b - centre) if side is None else side)
        if hinge or about:
            axis, rest, side = _way(unit(axes[about or next(iter(axes))]), a - centre, b - centre, side)
            yield Wind(c, float(radius), side, axis, rest)
        else:
            yield Wind(c, float(radius), side)


def _way(axis, a, b, ahead):
    square = np.eye(3) - np.outer(axis, axis)
    a, b, ahead = unit(square @ a), unit(square @ b), square @ ahead
    angle = np.arctan2(np.cross(a, b) @ axis, a @ b)
    ways = []
    for sense in (1.0, -1.0):
        way = float(sense * angle % (2 * np.pi))
        middle = np.cos(way / 2) * a + np.sin(way / 2) * sense * np.cross(axis, a)
        ways.append((float(middle @ ahead), sense * axis, way, middle))
    return max(ways, key=lambda w: w[0])[1:]
