"""The masses of the body (ADR 20): ten segments (sixteen with the sides) of rig/balance.yaml, whose centres joints of
the skeleton carry. Their mean, weighted by the masses, is the centre of mass.
"""

import functools

import numpy as np

from . import bodies, pose, tables
from .paths import BODIES, RIG

SIDES = ("_r", "_l")


def _table(path, body):
    """The table of segments, with the numbers of a body (`balance` in rig/bodies/<body>.yaml) in place of a man's, and
    the way from a place on him, (skeleton, joint, offset), to the offset of that place on the skeleton's body."""
    data = tables.read(path)
    if body == BODIES[0]:
        return data, lambda skeleton, joint, offset: offset
    own = bodies.load(body)["balance"]
    for name in ("waist", "chest"):
        data["points"][name]["line"][2] = own[name]
    if set(own["segments"]) != set(data["segments"]):
        raise ValueError(f"balance of the {body} body: its segments are not those of {path.name}")
    for name, (mass, com) in own["segments"].items():
        data["segments"][name] |= {"mass": mass, "com": com}
    return data, lambda skeleton, joint, offset: bodies.place(skeleton, joint, offset)[0]


class Mass:
    """The segments of a table (rig/balance.yaml) on a skeleton: for each its mass, its joint and its centre in that
    joint's frame at rest."""

    def __init__(self, skeleton, path=RIG / "balance.yaml"):
        data, carried = _table(path, skeleton.body)
        sk = skeleton
        names = set(sk.names)

        def joint(name, side):
            return name if name in names else name + side

        def point(name, side):
            spec = data["points"].get(name)
            if spec is None:
                return np.array(sk.positions[sk.index(joint(name, side))], float)
            if "joint" in spec:
                x, y, z = carried(sk, joint(spec["joint"], "_r"), spec["at"])
                return sk.positions[sk.index(joint(spec["joint"], side))] + [-x if side == "_l" else x, y, z]
            if "mean" in spec:
                return np.mean([point(n, side) for n in spec["mean"]], axis=0)
            a, b, t = spec["line"]
            return point(a, side) + t * (point(b, side) - point(a, side))

        mass, carrier, offset, rod = [], [], [], []
        for seg in data["segments"].values():
            for side in SIDES if seg["joint"] not in names else ("",):
                j = sk.index(joint(seg["joint"], side))
                a, b = (point(e, side or "_r") for e in seg["ends"])
                mass.append(seg["mass"])
                carrier.append(j)
                offset.append(a + seg["com"] / 100 * (b - a) - sk.positions[j])  # joints rest unrotated
                rod.append((b - a) / (2 * np.sqrt(3)))
        self.mass = np.array(mass) / sum(mass)
        self.joint = np.array(carrier)
        self.offset = np.array(offset)
        self.rod = np.array(rod)
        self.segments = [
            f"{n}{s}" for n, seg in data["segments"].items() for s in (SIDES if seg["joint"] not in names else ("",))
        ]

    def centre(self, world):
        """The centre of mass (3,) of a posed figure; world: pose.world_matrices."""
        W = world[self.joint]
        return self.mass @ (np.einsum("nij,nj->ni", W[:, :3, :3], self.offset) + W[:, :3, 3])

    def spread(self, world):
        """Two points (2n, 3) per segment, each with half its mass, either side of its centre along its length: as far
        apart as a thin rod of the segment's length needs them to turn as it does (L / √3)."""
        W = world[self.joint]
        centre = np.einsum("nij,nj->ni", W[:, :3, :3], self.offset) + W[:, :3, 3]
        along = np.einsum("nij,nj->ni", W[:, :3, :3], self.rod)
        return np.concatenate([centre + along, centre - along])


def segments(skeleton):
    """The `Mass` of a skeleton with the table of rig/balance.yaml, worked out once for it."""
    return _segments(pose.Own(skeleton))


@functools.lru_cache(maxsize=8)
def _segments(skeleton):
    return Mass(skeleton.it)


def describe(skeleton, path=RIG / "balance.yaml"):
    """The segments of the table on a skeleton as the metadata lists them (`masses`): each one's share of the body's
    mass, the joint that carries its centre, that centre's offset from the joint in the rest pose, so that a runtime
    finds the centre of mass as `Mass.centre` does, and the way from there to the points of `Mass.spread`."""
    mass = Mass(skeleton, path)
    return [
        {"segment": name, "joint": skeleton.names[j], "share": round(float(s), 6),
         "offset": pose.rounded(offset), "rod": pose.rounded(rod)}
        for name, j, s, offset, rod in zip(mass.segments, mass.joint, mass.mass, mass.offset, mass.rod)
    ]  # fmt: skip


GRAVITY = np.array([0.0, -9.81, 0.0])  # metres per second squared: what carries a body that nothing holds
