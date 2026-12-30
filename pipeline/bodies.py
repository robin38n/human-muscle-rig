import functools

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import native, parallel, tables
from .paths import BODIES, BODY, RIG, build_of

STEP = 0.95
SETTLED = 1e-8


def load(body=BODY):
    return tables.read(RIG / "bodies" / f"{body}.yaml")


def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def about_z(degrees):
    a = np.radians(-degrees)
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


class Carried:
    def __init__(self, shifts, origin, spacing):
        self.shifts, self.origin, self.spacing = shifts, origin, spacing

    def __call__(self, points, limb=0):
        points = np.asarray(points, float)
        side = np.where(points[..., :1] > 0, -1.0, 1.0) * [1.0, 0.0, 0.0] + [0.0, 1.0, 1.0]
        points = points * side
        at = ((points - self.origin) / self.spacing - 0.5).reshape(-1, 3).T
        shift = self.shifts[limb]
        move = [ndimage.map_coordinates(shift[..., k], at, order=1, mode="nearest") for k in range(3)]
        return (points + np.stack(move, axis=-1).reshape(points.shape)) * side

    def back(self, points, limb, size, rounds=24):
        shift = self.shifts[limb][:-1]
        cells = centres(shift.shape[:3], self.origin, self.spacing).reshape(-1, 3)
        landed = cells + shift.reshape(-1, 3)
        distance, nearest = _nearest(landed, points, 4 * self.spacing)
        found = cells[nearest] + (points - landed[nearest]) / size
        in_c, whole = _followed(), np.ascontiguousarray(self.shifts[limb], np.float32)
        grid = np.array(whole.shape[:3]), np.asarray(self.origin, float), self.spacing

        def followed(active):
            if in_c:
                there = found[active]
                in_c(len(active), points[active], rounds, STEP, SETTLED, whole, *grid, there)
                found[active] = there
                return
            for _ in range(rounds):
                if not len(active):
                    break
                delta = self(found[active], limb) - points[active]
                found[active] -= STEP * delta
                active = active[np.abs(delta).max(axis=1) > SETTLED]

        near = np.flatnonzero(distance < 2 * self.spacing)
        parallel.tmap(followed, [near[part] for part in parallel.runs(len(near), 50_000)])
        return found

    def coarser(self):
        return Carried([s[::-1][::2, ::2, ::2][::-1] for s in self.shifts], self._origin_of_half(), 2 * self.spacing)

    def _origin_of_half(self):
        first = (len(self.shifts[0]) - 1) % 2
        return self.origin + self.spacing * np.array([first - 0.5, -0.5, -0.5])


def _followed():
    whole, real, wholes, reals = native.WHOLE, native.REAL, native.WHOLES, native.REALS
    singles = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    takes = whole, reals, whole, real, real, singles, wholes, reals, real, reals
    return native.compiled("carried", "followed", *takes)


def _nearest(points, asked, reach):
    around = asked.min(axis=0) - reach, asked.max(axis=0) + reach
    near = np.flatnonzero(((points > around[0]) & (points < around[1])).all(axis=1))
    distance, nearest = _tree(points[near]).query(asked, workers=parallel.cores())
    nearest = near[nearest]
    if (lone := distance > reach).any():
        distance[lone], nearest[lone] = _tree(points).query(asked[lone], workers=parallel.cores())
    return distance, nearest


def _tree(points):
    return cKDTree(points, balanced_tree=False, compact_nodes=False)


def centres(shape, origin, spacing):
    axes = [origin[a] + (np.arange(shape[a]) + 0.5) * spacing for a in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


def slopes(one, points, spacing):
    def slope(step):
        return (one(points + step) - one(points - step)) / spacing

    some = 1 + len(points) // 1000
    return np.stack(parallel.tmap(slope, np.eye(3) * spacing / 2, max_workers=some), axis=2)


@functools.cache
def _kept(body):
    data = np.load(build_of(body) / "shape.npz")
    shifts = [data[f"shift{k}"] for k in range(sum(name.startswith("shift") for name in data.files))]
    names = [str(name) for name in data["joints"]]
    places, limbs = dict(zip(names, data["places"])), dict(zip(names, data["limbs"].tolist()))
    return Carried(shifts, data["origin"], float(data["spacing"])), places, limbs


def his(skeleton, joint):
    return skeleton.positions[skeleton.index(joint)] if skeleton.body == BODIES[0] else _kept(skeleton.body)[1][joint]


def place(skeleton, joint, offset, facing=None, proud=0.0):
    offset = np.asarray(offset, float)
    if skeleton.body == BODIES[0]:
        return offset, facing
    carried, joints, limbs = _kept(skeleton.body)
    limb, facing = limbs[joint], None if facing is None else np.asarray(facing, float)
    at = joints[joint] + offset - (0.0 if facing is None else proud * facing)
    if facing is not None:
        facing = unit(np.linalg.solve(slopes(lambda p: carried(p, limb), at[None], 0.01)[0].T, facing))
    there = carried(at[None], limb)[0] + (0.0 if facing is None else proud * facing)
    if abs(at[0]) < 1e-9:
        there[0] = 0.0
    return there - skeleton.positions[skeleton.index(joint)], facing


def turns(body):
    limbs = load(body)["limbs"]
    return {joint: about_z(limbs[joint].get("turn", 0.0)) for joint in ("forearm", "thigh", "shin") if joint in limbs}
