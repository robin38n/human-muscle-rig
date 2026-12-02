"""Balance (docs/DESIGN.md §20, §28): the centre of mass of a posed figure against the support of what it rests on.

The centre of mass is the mean of the centres of ten body segments (sixteen with the sides), weighted by the masses
of rig/balance.yaml; each centre is carried by a joint of the skeleton. The support is the convex hull, on the floor,
of the points of the body within TOUCH of it: the soles of a standing figure, and the seat, knees, shins, hands, back,
front or side of one that sits, kneels or lies. `check` judges every pose and clip frame that rests on the floor alone.
"""

import numpy as np
import yaml
from scipy.spatial import ConvexHull, QhullError

from . import anchors, pose, props
from .paths import RIG

TOUCH = 0.01  # a point of the body this near the floor touches it, as in the check "stance"
STAND = 0.005  # a body with a point this near the floor rests on it: the 5 mm an anchor may miss it by (stance)
MARGIN = 0.01  # metres the centre of mass lies inside the support at least (DESIGN §20)
SIDES = ("_r", "_l")


class Mass:
    """The segments of a table (rig/balance.yaml) on a skeleton: for each its mass, its joint and its centre in that
    joint's frame at rest."""

    def __init__(self, skeleton, path=RIG / "balance.yaml"):
        data = yaml.safe_load(open(path, encoding="utf-8"))
        sk = skeleton
        names = set(sk.names)

        def joint(name, side):
            return name if name in names else name + side

        def point(name, side):
            spec = data["points"].get(name)
            if spec is None:
                return np.array(sk.positions[sk.index(joint(name, side))], float)
            if "joint" in spec:
                x, y, z = spec["at"]
                return sk.positions[sk.index(joint(spec["joint"], side))] + [-x if side == "_l" else x, y, z]
            if "mean" in spec:
                return np.mean([point(n, side) for n in spec["mean"]], axis=0)
            a, b, t = spec["line"]
            return point(a, side) + t * (point(b, side) - point(a, side))

        mass, carrier, offset = [], [], []
        for seg in data["segments"].values():
            for side in SIDES if seg["joint"] not in names else ("",):
                j = sk.index(joint(seg["joint"], side))
                a, b = (point(e, side or "_r") for e in seg["ends"])
                mass.append(seg["mass"])
                carrier.append(j)
                offset.append(a + seg["com"] / 100 * (b - a) - sk.positions[j])  # joints rest unrotated
        self.mass = np.array(mass) / sum(mass)
        self.joint = np.array(carrier)
        self.offset = np.array(offset)
        self.segments = [
            f"{n}{s}" for n, seg in data["segments"].items() for s in (SIDES if seg["joint"] not in names else ("",))
        ]

    def centre(self, world):
        """The centre of mass (3,) of a posed figure; world: pose.world_matrices."""
        W = world[self.joint]
        return self.mass @ (np.einsum("nij,nj->ni", W[:, :3, :3], self.offset) + W[:, :3, 3])


def describe(skeleton, path=RIG / "balance.yaml"):
    """The segments of the table on a skeleton as the metadata lists them (`masses`): each one's share of the body's
    mass, the joint that carries its centre, and that centre's offset from the joint in the rest pose, so that a
    runtime finds the centre of mass as `Mass.centre` does."""
    mass = Mass(skeleton, path)
    return [
        {"segment": name, "joint": skeleton.names[j], "share": round(float(s), 6),
         "offset": [round(float(v), 6) + 0.0 for v in offset]}
        for name, j, s, offset in zip(mass.segments, mass.joint, mass.mass, mass.offset)
    ]  # fmt: skip


def hull(points):
    """Corners of the convex hull of 2-D points, counterclockwise; none when the points have no area."""
    try:
        return points[ConvexHull(points).vertices]
    except (QhullError, ValueError):
        return points[:0]


def inside(corners, p):
    """How far point p lies inside the polygon (metres; negative: outside it by that much, to its nearest edge line);
    -inf when the polygon has no area."""
    if len(corners) < 3:
        return -np.inf
    edge = np.roll(corners, -1, axis=0) - corners
    side = edge[:, 0] * (p[1] - corners[:, 1]) - edge[:, 1] * (p[0] - corners[:, 0])
    return float((side / np.linalg.norm(edge, axis=1)).min())


class Support:
    """The surface of a model near the floor, for any pose."""

    def __init__(self, shown):
        layers = list(shown.layers.values())
        self.V = np.concatenate([la.V for la in layers]).astype(np.float64)
        self.joints = np.concatenate([la.joints for la in layers])
        self.weights = np.concatenate([la.weights for la in layers]).astype(np.float64)

    def near_floor(self, matrices):
        """(points of the body within TOUCH of the floor, on it (x, z), whether one lies within STAND of it). A body
        nearer than TOUCH but not than STAND leaves or comes down."""
        V = pose.skin(self.V, self.joints, self.weights, matrices)
        return V[V[:, 1] < TOUCH][:, [0, 2]], bool(V[:, 1].min() < STAND)


def on_floor(entries):
    """Whether the holds of a pose or frame leave the figure resting on the floor alone: whatever is held is held on
    the floor or by a pin. entries: {anchor name: (Target, prop id or None for a pin)}."""
    return all(prop in (props.FLOOR, None) for _, prop in entries.values())


def judge(m, named, poses, clips, shown, keys=frozenset()):
    """How far inside the support the centre of mass lies in every pose and clip frame that rests on the floor alone.

    m: the model whose skeleton and anchors place the figure; poses: [(where, q, root, setup name, hold)] and clips:
    [(name, rotations, root, holds, setup, loops)] as verify.check_anchors takes them; shown: the model whose surface
    gives the support; keys: the poses (by where) that are keys of clips, of which one without a hold of its own is
    judged in its clips' frames, where their holds place it, and not alone. Returns (inside, where, counts): the least
    distance (metres) and its frame, and how many frames were judged and how many left out, by reason.
    """
    mass, support = Mass(m.skeleton), Support(shown)
    least, where_least = np.inf, ""
    counts = dict.fromkeys(
        ("judged", "in the air", "in flight", "held by a prop", "keys of clips without a hold of their own"), 0
    )

    def one(where, q, root, entries):
        nonlocal least, where_least
        if not on_floor(entries):
            counts["held by a prop"] += 1
            return
        world = pose.world_matrices(m.skeleton, q, root)
        touching, resting = support.near_floor(pose.skin_matrices(m.skeleton, world))
        if not resting:
            counts["in the air"] += 1
        else:
            counts["judged"] += 1
            d = inside(hull(touching), mass.centre(world)[[0, 2]])
            if d < least:
                least, where_least = d, where

    for where, q, root, _, hold in poses:
        if where in keys and not hold:  # alone, the floor rule sets it down anyhow: push_up_top stood on its toes
            counts["keys of clips without a hold of their own"] += 1
            continue
        hold = {a: h for a, h in (hold or {}).items() if h["kind"] != anchors.PIN}
        targets = anchors.held(hold, named)
        one(where, q, root, {a.name: (t, hold[a.name].get("prop")) for a, t in targets.items()})
    for name, rotations, root, holds, _, _ in clips:
        frames = anchors.held_frames(m.skeleton, m.layers, rotations, root, holds, named)
        for f, air in enumerate(anchors.flying(holds, len(rotations))):
            if air:  # nothing holds it, not even the floor: no support to judge
                counts["in flight"] += 1
                continue
            one(f"{name} frame {f}", rotations[f], root[f], {a.name: (t, prop) for a, t, prop in frames[f]})
    return least, where_least, counts


def keyed(motion, clips):
    """The poses that the clips (names) of motion take as keys, by where: "pose <name>"."""
    return {f"pose {key[1]}" for name in clips for key in motion.clips[name]["keys"]}


def check(m, named, setups, poses, clips, shown, keys=frozenset()):
    """(ok, detail): in every pose and frame that rests on the floor alone the centre of mass lies inside the support of
    what touches the floor by MARGIN, lying on the trunk too. Frames in the air, in a clip's flight (`anchors.flying`)
    or held by a prop are not judged."""
    least, where, counts = judge(m, named, poses, clips, shown, keys)
    left = ", ".join(f"{n} {k}" for k, n in counts.items() if k != "judged" and n)
    detail = f"{counts['judged']} poses and frames judged" + (f"; not judged: {left}" if left else "")
    if counts["judged"]:
        detail += f"; centre of mass at least {least * 1000:.1f} mm inside the support ({where})"
    if least < MARGIN:
        return (
            False,
            f"{where}: centre of mass {least * 1000:.1f} mm inside the support (at least {MARGIN * 1000:g}); {detail}",
        )
    return True, detail
