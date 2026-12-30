import functools

import numpy as np

from . import bodies, native, pose, tables
from .paths import BODIES, RIG

SIDES = ("_r", "_l")


def _table(path, body):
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
                offset.append(a + seg["com"] / 100 * (b - a) - sk.positions[j])
                rod.append((b - a) / (2 * np.sqrt(3)))
        self.mass = np.array(mass) / sum(mass)
        self.joint = np.array(carrier)
        self.offset = np.array(offset)
        self.rod = np.array(rod)
        self.laid = native.struct("figure", "Masses", joints=carrier, shares=self.mass, offsets=self.offset)
        self.segments = [
            f"{n}{s}" for n, seg in data["segments"].items() for s in (SIDES if seg["joint"] not in names else ("",))
        ]

    def centre(self, world):
        W = world[..., self.joint, :, :]
        return self.mass @ (np.einsum("...nij,nj->...ni", W[..., :3, :3], self.offset) + W[..., :3, 3])

    def spread(self, world):
        W = world[self.joint]
        centre = np.einsum("nij,nj->ni", W[:, :3, :3], self.offset) + W[:, :3, 3]
        along = np.einsum("nij,nj->ni", W[:, :3, :3], self.rod)
        return np.concatenate([centre + along, centre - along])


def segments(skeleton):
    return _segments(pose.Own(skeleton))


@functools.cache
def weightless():
    return native.struct("figure", "Masses", joints=(), shares=(), offsets=())


@functools.lru_cache(maxsize=8)
def _segments(skeleton):
    return Mass(skeleton.it)


def describe(skeleton, path=RIG / "balance.yaml"):
    mass = Mass(skeleton, path)
    return [
        {"segment": name, "joint": skeleton.names[j], "share": round(float(s), 6),
         "offset": pose.rounded(offset), "rod": pose.rounded(rod)}
        for name, j, s, offset, rod in zip(mass.segments, mass.joint, mass.mass, mass.offset, mass.rod)
    ]  # fmt: skip


GRAVITY = np.array([0.0, -9.81, 0.0])
