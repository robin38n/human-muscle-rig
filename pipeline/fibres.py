import numpy as np

from . import bodies, pose, tables
from .paths import BODIES, RIG

PARTS = {
    "leg": ("thigh", "shin", "foot", "toes"),
    "arm": ("clavicle", "scapula", "upper_arm", "forearm", "radius", "hand"),
    "neck": ("neck", "head"),
}
ACTIVE = ((0.815, 1.055, 0.162, 0.063), (0.433, 0.717, -0.030, 0.200), (0.1, 1.0, 0.354, 0.0))
SPAN = 0.4, 1.8
MOVING = -0.3211, -8.149, -0.374, 0.8825


def part_of(bones):
    return next((part for part, own in PARTS.items() if any(bone.startswith(own) for bone in bones)), "trunk")


def by_length(length):
    length = np.clip(length, *SPAN)
    return sum(top * np.exp(-(((length - at) / (wide + wider * length)) ** 2) / 2) for top, at, wide, wider in ACTIVE)


def by_speed(speed):
    size, steep, shift, level = MOVING
    return size * np.arcsinh(steep * speed + shift) + level


def paces(lengths, loop, beside=3):
    last, frames = len(lengths) - 1, np.arange(len(lengths))
    near = (frames + way for way in (beside, -beside))
    ahead, behind = (at % last if loop and last > 1 else np.clip(at, 0, last) for at in near)
    return (lengths[ahead] - lengths[behind]) * pose.FPS / (2 * beside)


class Fibres:
    def __init__(self, body, strength, path=RIG / "fibres.yaml"):
        sk = body.skeleton
        table, size = tables.read(path), 1.0 if sk.body == BODIES[0] else bodies.load(sk.body)["stature"]
        self.least, self.fastest, self.right = table["least"], table["fastest"], body.strand_side == "r"
        bones = [set() for _ in body.strength]
        for strand, *ends in body.segments:
            bones[strand] |= {sk.names[body.point_joint[end]] for end in ends}
        self.strength = np.array([strength[part_of(own)] for own in bones])
        self.newtons = body.strength * self.strength
        self.best, self.reach, self.fibre = (np.full(body.strength.shape, given) for given in (np.nan, np.inf, np.inf))
        motion = pose.Motion(sk, [])
        for muscle, own in table["muscles"].items():
            on, fibre = body.strand_muscle == muscle, own["fibre"] * size
            assert on.any(), f"rig/fibres.yaml: {muscle} has no line"
            self.fibre[on] = fibre
            if "best" not in own:
                continue
            world = np.asarray(pose.world_matrices(sk, motion.solve(own["best"], muscle), np.zeros(3)))
            self.best[on] = body.lengths(world)[on]
            self.reach[on] = np.hypot(fibre, table["give"] * (self.best[on] - fibre))

        at_rest = np.asarray(pose.world_matrices(sk, np.tile(pose.IDENTITY, (len(sk.names), 1)), np.zeros(3)))
        long = np.where(np.isfinite(self.fibre), self.fibre, table["of_a_line"] * body.lengths(at_rest))
        self.volumes = body.strength * long / table["volume"]

    def force(self, lengths, pace=None):
        share = np.where(np.isfinite(self.reach), by_length(1 + (lengths - self.best) / self.reach), 1.0)
        if pace is not None:
            share = share * by_speed(pace / (self.fastest * self.fibre))
        return self.newtons * np.maximum(share, self.least)

    def describe(self):
        given = {"strength": self.strength, "fibre": self.fibre, "best": self.best, "reach": self.reach}
        return [
            {name: round(float(values[k]), 6) for name, values in given.items() if np.isfinite(values[k])}
            for k in np.flatnonzero(self.right)
        ]
