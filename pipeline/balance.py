"""Balance (ADR 20, 28, 41): the centre of mass of a posed figure against the support of what holds it.

The centre of mass is the mean of the centres of ten body segments (sixteen with the sides), weighted by the masses
of rig/balance.yaml; each centre is carried by a joint of the skeleton. What holds the figure answers gravity with
forces at the places it holds and with no turn: each place carries a share of the weight, so the centre of mass lies
over the support, the convex hull seen from above of the floor's, a box's or a wall's points within TOUCH of the body,
the hands' places on the axis of a bar they close round and the tops of the straps of rings held; hands round bars at
different heights also push and pull across and so hold a turn in the directions they span, and a hand round a bar with
a place pushed against an upright face at another height holds one in the direction the face pushes. A clip's frame
may lean on its movement instead: the point where the holds have to push then takes the place of the centre of mass;
or the body's momentum may carry its centre of mass over the edge of the support, as a throw onto the hands does.
`check` judges every pose and clip frame that something holds.
"""

import functools

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from . import anchors, pose, props, tables
from .paths import BODIES, RIG

TOUCH = 0.01  # a point of the body this near the floor touches it, as in the check "stance"
STAND = 0.005  # a body with a point this near the floor rests on it: the 5 mm an anchor may miss it by (stance)
MARGIN = 0.01  # metres the centre of mass lies inside the support at least (ADR 20)
HELD = 0.075  # metres it may lie outside the support where a bar or ring holds the figure (ADR 41)
SIDES = ("_r", "_l")
GRAVITY = anchors.GRAVITY
STILL = np.zeros(3)  # no acceleration, no change of angular momentum: a body at rest
KINDS = ("on surfaces", "on a bar or ring")  # what holds a judged frame: the floor, a box or a wall alone, or more
# the body's axes at rest, in which a direction off the support is named: the pelvis turns them with the body
TOWARD = (("to the left", "to the right"), ("towards the head", "towards the feet"), ("in front", "behind"))


def _table(path, body):
    """The table of segments, with the numbers of a body (`balance` in rig/bodies/<body>.yaml) in place of a man's, and
    the way from a place on him, (skeleton, joint, offset), to the offset of that place on the skeleton's body."""
    data = tables.read(path)
    if body == BODIES[0]:
        return data, lambda skeleton, joint, offset: offset
    from . import shape

    own = shape.load(body)["balance"]
    for name in ("waist", "chest"):
        data["points"][name]["line"][2] = own[name]
    if set(own["segments"]) != set(data["segments"]):
        raise ValueError(f"balance of the {body} body: its segments are not those of {path.name}")
    for name, (mass, com) in own["segments"].items():
        data["segments"][name] |= {"mass": mass, "com": com}
    return data, lambda skeleton, joint, offset: shape.place(skeleton, joint, offset)[0]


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


class Base:
    """The support of 2-D points: their convex hull, stretched without end along the unit directions `across` (none,
    one, or two that leave it no bounds: inf) and one way along each of `ways` (`pushes`). A frame asks one several
    times, at rest and as it moves; its hull is looked for once."""

    def __init__(self, points, across=(), ways=()):
        self.across, self.boundless = across, len(across) > 1 or _everywhere(across, ways)
        if len(ways) and not self.boundless:
            points = np.concatenate([points, *(points + FAR * np.asarray(w) for w in ways)])
        self.points = points

    @functools.cached_property
    def _edges(self):
        """(a corner of each edge of the hull, the direction out over it), or None where it has no area."""
        corners = hull(self.points)
        if len(corners) < 3:
            return None
        edge = np.roll(corners, -1, axis=0) - corners
        return corners, np.column_stack([edge[:, 1], -edge[:, 0]]) / np.linalg.norm(edge, axis=1)[:, None]

    def within(self, p):
        """(how far p lies inside the support, the direction from it out of the support nearest p). A support without
        area (the line between two hands, the point under one) holds nothing inside it: p lies outside by its distance
        from it."""
        if self.boundless:
            return np.inf, None
        points = self.points
        if len(self.across) == 1:
            normal = np.array([-self.across[0][1], self.across[0][0]])
            s, low, high = p @ normal, (points @ normal).min(), (points @ normal).max()
            if high - low < 1e-9:
                return -abs(float(s - low)), normal if s > low else -normal
            return (float(s - low), -normal) if s - low < high - s else (float(high - s), normal)
        if self._edges:
            corners, out = self._edges
            side = ((corners - p) * out).sum(axis=1)
            return float(side.min()), out[np.argmin(side)]
        # the nearest point of the segment between the two points furthest apart (or of the one point)
        a = points[np.argmin(points @ (points[-1] - points[0]))] if len(points) > 1 else points[0]
        b = points[np.argmax(((points - a) ** 2).sum(axis=1))]
        t = float(np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-18), 0.0, 1.0))
        off = p - (a + t * (b - a))
        d = float(np.linalg.norm(off))
        return -d, off / d if d > 0 else None


def within(points, p, across=(), ways=()):
    """`Base.within` of one point p."""
    return Base(points, across, ways).within(p)


def toward(world, pelvis, direction):
    """The way a horizontal direction (x, z) points, named in the body's terms (TOWARD): the axis of the pelvis that
    lies most along it seen from above."""
    if direction is None:
        return ""
    axes = world[pelvis, :3, :3][[0, 2]]  # rows: x and z of the body's left, head and front
    k = int(np.argmax(np.abs(direction @ axes)))
    return TOWARD[k][0 if direction @ axes[:, k] > 0 else 1]


class Support:
    """The surface of a model near the floor, for any pose."""

    def __init__(self, shown, surface=None):
        self.surface = surface = surface or pose.Surface(shown)
        # how far from each joint its vertices lie at rest: no posed vertex lies lower than a joint less that
        reach = np.zeros(len(shown.skeleton.names))
        for joints, weights in zip(surface.joints.T, surface.weights.T):
            far = np.linalg.norm(surface.V - shown.skeleton.positions[joints], axis=1)
            np.maximum.at(reach, joints, np.where(weights > 0, far, 0.0))
        self.reach = reach

    def near_floor(self, matrices):
        """(points of the body within TOUCH of the floor, on it (x, z), whether one lies within STAND of it). A body
        nearer than TOUCH but not than STAND leaves or comes down."""
        V = self.surface.skinned(self.surface.along(matrices, (0, 1, 0)) < 2 * TOUCH, matrices)
        return V[V[:, 1] < TOUCH][:, [0, 2]], bool(V[:, 1].min(initial=np.inf) < STAND)

    def off_floor(self, world):
        """Whether no point of the body can lie within TOUCH of the floor: every joint higher than its reach."""
        return bool((world[:, 1, 3] - self.reach).min() > TOUCH)


def on_floor(entries):
    """Whether the holds of a pose or frame leave the figure resting on the floor alone: whatever is held is held on
    the floor or by a pin. entries: {anchor name: (Target, prop id or None for a pin)}."""
    return all(prop in (props.FLOOR, None) for _, prop in entries.values())


def grip(anchor):
    """Whether an anchor is a hand closed round a bar or a ring's tube (props.RING_GRIPS)."""
    return anchor.name.removesuffix("_r").removesuffix("_l") in props.RING_GRIPS


def holding(skeleton, layers, world, held, setup):
    """What holds a posed figure besides the floor: (places (n, 3) that carry its weight, the hands round bars as
    (point, height of the hold), the places on a box's upright face as (point, the face's normal (x, z)), whether a
    bar or ring holds it).

    held: [(Anchor, Target, prop id)], the floor and pins left out. A bar carries at the hand's place on its axis, a
    ring at the top of its strap (the strap pulls along itself), a box or wall at the points of the place held within
    TOUCH of its face and not beyond its edges, where nothing is under them. The height of a hold on a level bar is the
    bar's, so that two hands on it never span a turn.
    """
    places, bars, upright, hung = [], [], [], False
    for anchor, target, on in held:
        prop = setup.get(on)
        if prop is None:
            continue
        if prop.kind == "ring":
            places.append(np.array(prop.at, float))
            hung = True
        elif prop.kind == "cylinder":
            point = anchor.at(skeleton, layers, world, target)
            places.append(point)
            hung = True
            if grip(anchor):
                level = target.kind == "line" and abs(target.direction[1]) < 1e-9
                bars.append((point, target.point[1] if level else point[1]))
        elif prop.kind == "box":
            point = anchor.at(skeleton, layers, world, target)
            P = anchor.surface(skeleton, layers, world) if anchor.region else point[None]
            P = P[(P - point) @ target.direction < TOUCH]
            P = P[((np.abs(P - prop.at) - prop.half)[:, np.abs(target.direction) < 0.5] <= 0).all(axis=1)]
            places.extend(P if len(P) else [point])
            if abs(target.direction[1]) < 1e-9:  # a wall or an upright: it pushes the body off along its normal
                upright.append((point, target.direction[[0, 2]]))
    return np.reshape(places, (-1, 3)), bars, upright, hung


def spans(bars):
    """The horizontal directions (unit (x, z)) in which hands round bars at different heights hold a turn: along the
    line between two hands, or every way where one is above the other (a pole); at most two."""
    out = []
    for i, (a, ha) in enumerate(bars):
        for b, hb in bars[i + 1 :]:
            if abs(ha - hb) <= TOUCH:
                continue
            d = (b - a)[[0, 2]]
            if np.linalg.norm(d) <= TOUCH:
                return [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
            d = d / np.linalg.norm(d)
            if not out:
                out.append(d)
            elif abs(out[0][0] * d[1] - out[0][1] * d[0]) > 1e-3:
                return [out[0], d]
    return out


def pushes(bars, upright):
    """The horizontal directions (unit (x, z)) in which a hand round a bar and a place held on an upright face at
    another height hold a turn, one way each: the face pushes the place off it along its normal and the hand pulls the
    other way, which carries the centre of mass beyond the support along the normal where the face's place lies below
    the hand, against it where above. A face only pushes: the other way the pair holds no turn."""
    out = []
    for point, normal in upright:
        for _, height in bars:
            if abs(height - point[1]) > TOUCH:
                way = normal if height > point[1] else -normal
                if not any(np.allclose(way, w) for w in out):
                    out.append(way)
    return out


def _everywhere(across, ways):
    """Whether lines along `across` and rays along `ways` (unit (x, z)) reach every way: no half-plane holds them."""
    turns = np.sort([np.arctan2(d[1], d[0]) for d in (*across, *(-a for a in across), *ways)])
    return len(turns) > 2 and np.diff(np.append(turns, turns[0] + 2 * np.pi)).max() < np.pi - 1e-9


FAR = 100.0  # metres: points this far along a way of `pushes` stand for the support stretched without end that way


SMOOTH = 2  # frames each side over which an acceleration is averaged: a passed key's spline bends its path at once


def _rate(P, loop, second=True):
    """Per frame, the second difference of positions P (F, ...) per second squared, or the central first difference
    per second, averaged over SMOOTH frames each side. A clip that does not loop rests before its first frame and
    after its last; one that loops ends where it began."""
    n = SMOOTH + 1
    if loop and len(P) > 2:
        Q = P[:-1]
        padded = np.concatenate([Q[-n:], Q, Q[:n]])
    else:
        padded = np.concatenate([P[:1].repeat(n, axis=0), P, P[-1:].repeat(n, axis=0)])
    if second:
        out = (padded[2:] - 2 * padded[1:-1] + padded[:-2]) * pose.FPS**2
    else:
        out = (padded[2:] - padded[:-2]) * pose.FPS / 2
    out = sum(out[k : len(out) - 2 * SMOOTH + k] for k in range(2 * SMOOTH + 1)) / (2 * SMOOTH + 1)
    return np.concatenate([out, out[:1]]) if loop and len(P) > 2 else out


def moving(mass, worlds, loop):
    """Per frame of a clip: the acceleration of the centre of mass (F, 3) and the rate of change of the body's angular
    momentum about it per unit of mass (F, 3), both from second differences of where the segments are (`_rate`)."""
    C = np.array([mass.centre(w) for w in worlds])
    X = np.array([mass.spread(w) for w in worlds])
    w = np.concatenate([mass.mass, mass.mass]) / 2
    return _rate(C, loop), np.einsum("k,fki->fi", w, np.cross(X - C[:, None], _rate(X, loop)))


def momentum(mass, worlds, loop):
    """Per frame of a clip: the points of `Mass.spread` (F, 2n, 3) and their velocities (F, 2n, 3), from central
    differences of where they are (`_rate`)."""
    X = np.array([mass.spread(w) for w in worlds])
    return X, _rate(X, loop, second=False)


def pushed(centre, accel, turning, low, high, base):
    """How far inside the support `base` the point where the holds have to push lies, the most over where the horizontal
    part of their force acts (any height from `low` to `high`), and the direction out of the support there.

    The holds give the body its acceleration against gravity, force a - g per unit of mass, and the change of its
    angular momentum about the centre of mass, `turning`; a share of the vertical part at each place and the
    horizontal part at height y meet that where the shares' mean place lies at
    c + ((y - c_y) (a - g)_h + (L'_z, -L'_x)) / (a - g)_y. At rest it is the centre of mass.
    """
    force = accel - GRAVITY
    if force[1] <= 0:  # the holds would have to pull it down
        return -np.inf, None
    best = (-np.inf, None)
    for y in np.linspace(low, high, 9) if high - low > TOUCH else [low]:
        p = centre[[0, 2]] + ((y - centre[1]) * force[[0, 2]] + [turning[2], -turning[0]]) / force[1]
        best = max(best, base.within(p), key=lambda e: e[0])
    return best


def carried(mass, centre, points, speeds, low, base):
    """How far inside the support `base` the body's momentum carries its centre of mass, and the direction out of the
    support there (as `within`): the centre of mass lies d inside the support seen from above (negative outside) and h
    over its lowest place; turning as one body about the nearest edge of the support there, with the angular momentum L
    towards the support and the moment of inertia I about that edge per unit of mass (the points of `Mass.spread`
    at their `speeds`), the turn's energy lifts the centre of mass by up to k = L² / (2 I g), which takes it over an
    edge that lies up to √((h + k)² - h²) beyond it at its height: d plus that. Turning away from the support, not at
    all, or under the edge, d. For a body small against its height that is the centre of mass ahead by its speed
    times √(h / g)."""
    d, out = base.within(centre[[0, 2]])
    h = centre[1] - low
    if out is None or not np.isfinite(d) or h <= 0:
        return d, out
    edge = np.array([centre[0] + d * out[0], low, centre[2] + d * out[1]])
    axis = np.array([-out[1], 0.0, out[0]])  # the edge's direction: a turn about it takes the top towards the support
    r = points - edge
    w = np.concatenate([mass.mass, mass.mass]) / 2
    L = float(w @ (np.cross(r, speeds) @ axis))
    if L <= 0:
        return d, out
    k = L * L / (2 * float(w @ ((r * r).sum(axis=1) - (r @ axis) ** 2)) * -GRAVITY[1])
    return d + float(np.sqrt(k * k + 2 * h * k)), out


def judge(
    m, named, poses, clips, shown, keys=frozenset(), setups=None, still=False, mass=None, support=None, per_example=None
):
    """How far inside the support the centre of mass lies in every pose and clip frame that something holds, by kind
    (KINDS): where the floor, a box or a wall alone holds it, and where a bar or ring holds it as well.

    m: the model whose skeleton and anchors place the figure; poses: [(where, q, root, setup name, hold)] and clips:
    [(name, rotations, root, holds, setup, loops)] as verify.check_anchors takes them; shown: the model whose surface
    gives the support; keys: the poses (by where) that are keys of clips, of which one without a hold of its own is
    judged in its clips' frames, where their holds place it, and not alone; setups: {name: {id: Prop}}. A clip's frame
    counts at rest, as it moves (`pushed`) or as its momentum carries it (`carried`), whichever leaves it further
    inside; still: at rest only. Returns ({kind: (inside, where, way)}, counts): the least distance (metres; negative
    outside), its pose or frame and the way out of the support named in the body's terms (TOWARD); and how many frames
    were judged, how many of them on a bar or ring, and how many left out, by reason.
    """
    sk = m.skeleton
    mass = segments(sk) if mass is None else mass
    support = Support(shown) if support is None else support
    setups, pelvis = setups or {}, sk.index("pelvis")
    least = dict.fromkeys(KINDS, (np.inf, "", ""))
    counts = dict.fromkeys(
        ("judged", KINDS[1], "in the air", "in flight", "keys of clips without a hold of their own"), 0
    )

    def one(ex_least, where, world, held, setup, accel=STILL, turning=STILL, points=None, speeds=None):
        floor = any(p in (props.FLOOR, None) for _, _, p in held)
        places, bars, upright, hung = holding(sk, shown.layers, world, held, setup)
        if floor or not len(places) or not support.off_floor(world):
            touching, resting = support.near_floor(pose.skin_matrices(sk, world))
            if resting:
                on = np.column_stack([touching[:, 0], np.zeros(len(touching)), touching[:, 1]])
                places = np.concatenate([places, on])
        if not len(places):
            counts["in the air"] += 1
            return
        counts["judged"] += 1
        counts[KINDS[1]] += hung
        kind = KINDS[hung]
        centre, low, high = mass.centre(world), places[:, 1].min(), places[:, 1].max()
        base = Base(places[:, [0, 2]], spans(bars), pushes(bars, upright))
        d, out = pushed(centre, STILL, STILL, low, high, base)
        if accel.any() or turning.any():  # at rest, or carried there by the movement
            d, out = max((d, out), pushed(centre, accel, turning, low, high, base), key=lambda e: e[0])
        if speeds is not None:  # or by its momentum
            d, out = max((d, out), carried(mass, centre, points, speeds, low, base), key=lambda e: e[0])
        if d < least[kind][0]:
            least[kind] = (d, where, toward(world, pelvis, out))
        if d < ex_least[kind][0]:
            ex_least[kind] = (d, where, toward(world, pelvis, out))

    for where, q, root, setup, hold in poses:
        ex_least = dict.fromkeys(KINDS, (np.inf, "", ""))
        if where in keys and not hold:  # alone, the floor rule sets it down anyhow: push_up_top stood on its toes
            counts["keys of clips without a hold of their own"] += 1
        else:
            held = anchors.pose_frame(hold, named).targets
            one(ex_least, where, pose.world_matrices(sk, q, root), held, setups.get(setup, {}))
        if per_example is not None:
            per_example[where] = ex_least
    for name, rotations, root, holds, setup, loops in clips:
        ex_least = dict.fromkeys(KINDS, (np.inf, "", ""))
        frames = anchors.clip_frames(sk, rotations, root, holds, named, setups.get(setup, {}))
        worlds = pose.world_matrices(sk, rotations, root)
        accel, turning = (np.zeros((len(worlds), 3)),) * 2 if still else moving(mass, worlds, loops)
        points, speeds = (None, [None] * len(worlds)) if still else momentum(mass, worlds, loops)
        for f, frame in enumerate(frames):
            if frame.flying:  # nothing holds it, not even the floor: no support to judge
                counts["in flight"] += 1
                continue
            moved = (accel[f], turning[f], None if still else points[f], speeds[f])
            one(ex_least, f"{name} frame {f}", worlds[f], frame.targets, setups.get(setup, {}), *moved)
        if per_example is not None:
            per_example[f"clip {name}"] = ex_least
    return least, counts


def keyed(motion, clips):
    """The poses that the clips (names) of motion take as keys, by where: "pose <name>"."""
    return {f"pose {key[1]}" for name in clips for key in motion.clips[name]["keys"]}


def said(d):
    """A distance off or inside the support as a report says it."""
    return f"{abs(d) * 1000:.1f} mm {'inside' if d >= 0 else 'off'}"


def check(m, named, setups, poses, clips, shown, keys=frozenset(), mass=None, support=None, per_example=None):
    """(ok, detail): in every pose and frame the floor, a box or a wall alone holds, the centre of mass lies inside the
    support by MARGIN, and where a bar or ring holds it, at most HELD outside; a clip's frame at rest, as it moves or
    as its momentum carries it (`judge`). Frames in the air or in a clip's flight (`anchors.HeldFrame`) are not
    judged."""
    least, counts = judge(
        m, named, poses, clips, shown, keys, setups, mass=mass, support=support, per_example=per_example
    )
    left = ", ".join(f"{n} {k}" for k, n in counts.items() if k not in ("judged", KINDS[1]) and n)
    detail = f"{counts['judged']} poses and frames judged"
    detail += f", {counts[KINDS[1]]} of them on a bar or ring" if counts[KINDS[1]] else ""
    detail += f"; not judged: {left}" if left else ""
    problems = []
    for kind, limit in zip(KINDS, (MARGIN, -HELD)):
        d, where, way = least[kind]
        if d == np.inf:  # none judged, or answered anywhere (hands at different heights on a pole)
            continue
        place = "the support" if kind == KINDS[0] else "what holds it"
        detail += f"; {kind}: centre of mass {'at least' if d >= 0 else 'at most'} {said(d)} {place}"
        detail += f" ({where}{', ' + way if way else ''})"
        if d < limit:
            bound = f"at least {limit * 1000:g}" if limit > 0 else f"at most {-limit * 1000:g} off"
            problems.append(f"{where}: centre of mass {said(d)} {place} ({bound}){', ' + way if way else ''}")
    return not problems, "; ".join(problems + [detail])
