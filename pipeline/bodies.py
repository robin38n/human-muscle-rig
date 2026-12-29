"""The bodies beside the source's (rig/bodies/<body>.yaml, ADR 43): the numbers of each, and where the map that carried
the male body to it (shape.py) takes a point.
"""

import functools

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import parallel, tables
from .paths import BODIES, BODY, RIG, build_of

STEP = 0.95  # of what is left, per step of following the map back


def load(body=BODY):
    """The file of a body: its ratios to the male source."""
    return tables.read(RIG / "bodies" / f"{body}.yaml")


def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def about_z(degrees):
    """Rotation about the front-to-back axis that takes the right side's limbs away from the midline."""
    a = np.radians(-degrees)
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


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
        cells = centres(shift.shape[:3], self.origin, self.spacing).reshape(-1, 3)
        landed = cells + shift.reshape(-1, 3)
        distance, nearest = cKDTree(landed).query(points, workers=parallel.cores())
        found = cells[nearest] + (points - landed[nearest]) / size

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


def centres(shape, origin, spacing):
    axes = [origin[a] + (np.arange(shape[a]) + 0.5) * spacing for a in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


def slopes(one, points, spacing):
    """The slope (n, 3, 3) of a map at points, across a cell each way."""
    columns = [(one(points + step) - one(points - step)) / spacing for step in np.eye(3) * spacing / 2]
    return np.stack(columns, axis=2)


@functools.cache
def _kept(body):
    """What `carry_over` left of a body: the map, {joint: its place on the male body} and {joint: its limb}."""
    data = np.load(build_of(body) / "shape.npz")
    shifts = [data[f"shift{k}"] for k in range(sum(name.startswith("shift") for name in data.files))]
    names = [str(name) for name in data["joints"]]
    places, limbs = dict(zip(names, data["places"])), dict(zip(names, data["limbs"].tolist()))
    return Carried(shifts, data["origin"], float(data["spacing"])), places, limbs


def his(skeleton, joint):
    """Where the male body has a joint (its name) of the skeleton at rest."""
    return skeleton.positions[skeleton.index(joint)] if skeleton.body == BODIES[0] else _kept(skeleton.body)[1][joint]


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
        facing = unit(np.linalg.solve(slopes(lambda p: carried(p, limb), at[None], 0.01)[0].T, facing))
    there = carried(at[None], limb)[0] + (0.0 if facing is None else proud * facing)
    if abs(at[0]) < 1e-9:  # a place on the midline stays there
        there[0] = 0.0
    return there - skeleton.positions[skeleton.index(joint)], facing


def turns(body):
    """{joint: rotation} of the limb segments of a body that stand another way at rest than the male one's, from each on
    down to the next one named."""
    limbs = load(body)["limbs"]
    return {joint: about_z(limbs[joint].get("turn", 0.0)) for joint in ("forearm", "thigh", "shin") if joint in limbs}
