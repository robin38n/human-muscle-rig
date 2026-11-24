"""Where muscles and tendons attach to bone, and how far a pose lengthens them.

A structure attaches where it lies on bone in the rest pose: its vertices within `CONTACT` of a bone surface,
grouped by the joint that bone follows. Its path runs through those groups in the order of the skeleton,
from the group at one end of the structure to the group at the other. On each bone the path enters where
the structure comes from the bone before and leaves where it goes on to the next. Between two points it
wraps round every joint it crosses once that joint bends away from it, on the side it passes the joint at
rest and at least as far from it; on the inside of a bend it goes straight. The stretch of a pose is the
length of the path, posed, over its length at rest. `viewer/src/engine/stretch.ts` computes the same at
runtime from the metadata.
"""

import json
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from . import pose
from .rig import MIRROR_POINT

CONTACT = 0.003  # metres between a vertex and a bone surface that count as lying on it
REACH = (0.006, 0.009)  # wider contact distances, tried for a structure that spans no joint at CONTACT
SAMPLING = 0.002  # spacing of the points that stand for a bone surface
MIN_CONTACTS = 3  # vertices a structure needs on a bone before that bone is an attachment
END = 0.015  # metres: the vertices this close to the nearest (or furthest) one make up a point
MERGE = 0.02  # two points on one bone closer than this become one
UNIT = 0.03  # a tendon's muscles touch it at least this far from where it lies on bone
MIN_WRAP = 0.005  # a path that passes a joint closer than this at rest goes straight past it
# A path wraps round a joint at no more than this share of its points' distance from it: one that passes
# the joint at its own end then clears the sphere at rest and lengthens smoothly as the bend opens.
INSET = 0.9
# Default for "stretched": halfway between the most a structure lengthens in the neutral poses (1.039,
# supinator with the forearm turned in `stand`) and the least the known stretches need (1.050, psoas of
# the back leg in `deep_lunge`).
STRETCHED = 1.045
# From this ratio on the stretched colour is at its full strength: the hamstrings of the front leg in `front_split`
# (1.25 to 1.28) and the latissimus in `arms_overhead` reach it, the psoas of the back leg in `deep_lunge` barely
# passes the threshold.
FULL = 1.2
LAYERS = ("muscles", "connective")
NOT_SPANNING = {"larynx"}
# Bones a structure lies on without attaching to them, which the contact test cannot tell apart: the
# rib cage under the shoulder blade, femur and tibia where muscles pass behind the knee, the collarbone
# where it meets the sternum and the acromion.
NOT_ATTACHED = {
    "soleus": ("thigh",),
    "semimembranosus": ("thigh",),
    "gastrocnemius_medial": ("shin",),
    "gastrocnemius_lateral": ("shin",),
    "subscapularis": ("spine",),
    "infraspinatus": ("spine",),
    "serratus_anterior": ("clavicle",),
    "trapezius_middle": ("clavicle",),
    "infrahyoid_muscles": ("clavicle",),
}


@dataclass(frozen=True)
class Wrap:
    """A joint the path turns round between two points, keeping at least `radius` from it. At rest it passes
    the joint in the unit direction `side`, and the two points lie `angle` radians apart seen from the
    joint, round that side."""

    joint: int
    radius: float
    side: np.ndarray
    angle: float


@dataclass(frozen=True)
class Point:
    """A point of the path, `offset` metres from its joint in the rest pose, moving with it; `wraps` are the
    joints the path turns round on its way here from the point before."""

    joint: int
    offset: np.ndarray
    wraps: tuple = ()


# ---- finding the attachments


def _surface_points(V, F, spacing=SAMPLING):
    """Points on every triangle, at most `spacing` apart, and the triangle each lies on."""
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    longest = np.max([np.linalg.norm(B - A, axis=1), np.linalg.norm(C - B, axis=1), np.linalg.norm(A - C, axis=1)], 0)
    steps = np.maximum(np.ceil(longest / spacing).astype(int), 1)
    points, triangles = [], []
    for n in np.unique(steps):
        pick = np.flatnonzero(steps == n)
        u, v = (np.array([(i, j) for i in range(n + 1) for j in range(n + 1 - i)], float) / n).T
        P = A[pick, None] * (1 - u - v)[:, None] + B[pick, None] * u[:, None] + C[pick, None] * v[:, None]
        points.append(P.reshape(-1, 3))
        triangles.append(np.repeat(pick, len(u)))
    return np.concatenate(points), np.concatenate(triangles)


def tree_path(parents, a, b):
    """Joints from a to b through the skeleton, both included."""

    def up(j):
        out = [j]
        while parents[out[-1]] >= 0:
            out.append(parents[out[-1]])
        return out

    ua, ub = up(a), up(b)
    common = next(j for j in ua if j in ub)
    return ua[: ua.index(common) + 1] + ub[: ub.index(common)][::-1]


def crossed(parents, a, b):
    """Joints a path from a bone of joint a to a bone of joint b turns about: the child in each link."""
    way = tree_path(parents, a, b)
    return [here if parents[here] == there else there for here, there in zip(way, way[1:])]


class Bones:
    """The bone surfaces of a model, each point with the joint its bone follows."""

    def __init__(self, m):
        bones = m.layers["bones"]
        main = bones.joints[np.arange(len(bones.V)), bones.weights.argmax(1)]  # spine parts blend: take the main one
        P, T = _surface_points(bones.V.astype(np.float64), bones.F)
        self.joint = main[bones.F[T, 0]]
        self.tree = cKDTree(P)

    def contacts(self, V, reach=CONTACT):
        """{joint: (n, 3) vertices of V that lie on a bone following that joint}."""
        d, k = self.tree.query(V, distance_upper_bound=reach)
        hit = d < reach
        return {int(j): V[hit][self.joint[k[hit]] == j] for j in np.unique(self.joint[k[hit]])}


def _groups(contacts):
    return {j: P for j, P in contacts.items() if len(P) >= MIN_CONTACTS}


def chain(skeleton, contacts):
    """Joints of the attachments in the order of the path: from the two that lie furthest apart in the
    skeleton, through those between them. Attachments off that way are left out (the erector spinae lies
    against the shoulder blade, but runs from the pelvis to the head)."""
    groups = _groups(contacts)
    if len(groups) < 2:
        return []
    joints = sorted(groups)
    a, b = max(
        ((a, b) for i, a in enumerate(joints) for b in joints[i + 1 :]),
        key=lambda ab: (
            len(tree_path(skeleton.parents, *ab)),
            np.linalg.norm(groups[ab[0]].mean(0) - groups[ab[1]].mean(0)),
        ),
    )
    return [j for j in tree_path(skeleton.parents, a, b) if j in groups]


def rest_points(skeleton, contacts):
    """[(joint, rest point)] through the attachments, from one end of the structure to the other; empty when
    it lies on the bones of one joint only."""
    groups, joints = _groups(contacts), chain(skeleton, contacts)
    out = []
    for n, j in enumerate(joints):
        P = groups[j]
        before = joints[n - 1] if n > 0 else None
        after = joints[n + 1] if n + 1 < len(joints) else None
        enter = _end(P, groups[after], far=True) if before is None else _end(P, groups[before], far=False)
        leave = _end(P, groups[before], far=True) if after is None else _end(P, groups[after], far=False)
        points = [(enter + leave) / 2] if np.linalg.norm(leave - enter) < MERGE else [enter, leave]
        out += [(j, p) for p in points]
    return out


def _end(P, other, far):
    """Middle of the vertices of P nearest to the group `other`, or furthest from it."""
    d = cKDTree(other).query(P)[0]
    pick = d > d.max() - END if far else d < d.min() + END
    return P[pick].mean(0)


def _units(m, contacts):
    """Muscles and tendons that only together reach from bone to bone take each other's attachments.

    A tendon that lies on bone at one end only runs on in the muscle that ends in it and reaches furthest
    from that bone (the calcaneal tendon in the gastrocnemius, to the femur); every muscle that ends in
    it takes its bone. A muscle on the bone of one joint only continues in a connective structure it
    touches, to that structure's far end (tensor fasciae latae in the iliotibial tract, to the shin).
    """
    sk = m.skeleton
    soft = {inst.id: inst for inst in m.instances if inst.id in contacts}

    def vertices(sid):
        layer = m.layers[soft[sid].structure.layer]
        return layer.V[layer.cell == soft[sid].cell].astype(np.float64)

    def touch(A, B):
        return (cKDTree(A).query(B, distance_upper_bound=CONTACT)[0] < CONTACT).sum() >= MIN_CONTACTS

    def layer(sid):
        return soft[sid].structure.layer

    out = {sid: dict(c) for sid, c in contacts.items()}
    for sid in soft:
        if layer(sid) != "connective" or not contacts[sid] or len(_groups(contacts[sid])) > 1:
            continue
        V = vertices(sid)
        free = V[cKDTree(np.concatenate(list(contacts[sid].values()))).query(V)[0] > UNIT]
        if not len(free):
            continue
        bone = max(contacts[sid], key=lambda j: len(contacts[sid][j]))
        ends = []  # (links from the tendon's bone, metres from its free part, joint, muscle)
        for other in soft:
            if layer(other) == "muscles" and touch(free, vertices(other)):
                _join(out[other], contacts[sid])
                for j, P in _groups(contacts[other]).items():
                    far = np.linalg.norm(P.mean(0) - free.mean(0))
                    ends.append((len(tree_path(sk.parents, bone, j)), far, j, other))
        if ends:
            _, _, j, other = max(ends, key=lambda e: e[:2])
            _join(out[sid], {j: contacts[other][j]})
    for sid in soft:
        own = _groups(out[sid])
        if layer(sid) != "muscles" or len(own) != 1:
            continue
        (j,) = own
        for other in soft:
            ends = chain(sk, contacts[other])
            if layer(other) == "connective" and ends and touch(vertices(sid), vertices(other)):
                far = max((ends[0], ends[-1]), key=lambda e: len(tree_path(sk.parents, j, e)))
                _join(out[sid], {far: contacts[other][far]})
    return out


def _join(into, more):
    for j, P in more.items():
        into[j] = np.concatenate([into[j], P]) if j in into else P


def _closest(c, p, q):
    """Point of the segment p-q nearest to c."""
    d = q - p
    return p + np.clip((c - p) @ d / max(d @ d, 1e-12), 0, 1) * d


def _round_side(p, q, c, side):
    """Angle between p and q seen from c, measured round `side`, and whether that is the long way round."""
    u, v = (p - c) / np.linalg.norm(p - c), (q - c) / np.linalg.norm(q - c)
    angle = float(np.arccos(np.clip(u @ v, -1, 1)))
    long = bool((u + v) @ side < 0)
    return (2 * np.pi - angle if long else angle), long


def _angle(p, q, c, side):
    return _round_side(p, q, c, side)[0]


def _with_wraps(skeleton, points):
    """Points of a path from (joint, rest point), with the joints each segment turns round.

    A joint that only turns about its own bone (the radius) has nothing to wrap round.
    """
    out = []
    for n, (j, p) in enumerate(points):
        wraps = []
        if n:
            i, o = points[n - 1]
            for joint in crossed(skeleton.parents, i, j):
                if joint in skeleton.twists:
                    continue
                c = skeleton.positions[joint]
                away = _closest(c, o, p) - c
                passing = float(np.linalg.norm(away))
                radius = min(passing, INSET * np.linalg.norm(o - c), INSET * np.linalg.norm(p - c))
                if radius >= MIN_WRAP:
                    side = away / passing
                    wraps.append(Wrap(joint, float(radius), side, _angle(o, p, c, side)))
        out.append(Point(j, p - skeleton.positions[j], tuple(wraps)))
    return out


def attachments(m):
    """{structure id: [Point]} for every muscle and tendon that spans a joint; the left side mirrors the right."""
    bones = Bones(m)
    sk = m.skeleton
    own = [
        inst
        for inst in m.instances
        if inst.structure.layer in LAYERS and inst.structure.id not in NOT_SPANNING and inst.side != "l"
    ]

    def found(inst, reach=CONTACT):
        layer = m.layers[inst.structure.layer]
        out = bones.contacts(layer.V[layer.cell == inst.cell].astype(np.float64), reach)
        for target in NOT_ATTACHED.get(inst.structure.id, ()):
            for name in sk.joints(target):
                out.pop(sk.index(name), None)  # the right twin or the midline; the left is mirrored below
        return out

    contacts = _units(m, {inst.id: found(inst) for inst in own})
    for inst in own:
        for reach in REACH:
            if len(_groups(contacts[inst.id])) < 2:
                contacts[inst.id] = found(inst, reach)
    out = {}
    for inst in own:
        points = rest_points(sk, contacts[inst.id])
        if not points:
            continue
        out[inst.id] = _with_wraps(sk, points)
        if inst.side == "r":
            out[f"{inst.structure.id}_l"] = [
                Point(
                    int(sk.mirror[p.joint]),
                    p.offset * MIRROR_POINT,
                    tuple(Wrap(int(sk.mirror[w.joint]), w.radius, w.side * MIRROR_POINT, w.angle) for w in p.wraps),
                )
                for p in out[inst.id]
            ]
    return out


# ---- the metadata


def _round(values):
    return [round(float(v), 6) + 0.0 for v in values]


def describe(skeleton, paths):
    """{structure id: the path as `structures[].attachments` of the metadata lists it}."""
    out = {}
    for sid, points in paths.items():
        entries = []
        for p in points:
            entry = {"joint": skeleton.names[p.joint], "offset": _round(p.offset)}
            if p.wraps:
                entry["wraps"] = [
                    {
                        "joint": skeleton.names[w.joint],
                        "radius": round(w.radius, 6),
                        "side": _round(w.side),
                        "angle": round(w.angle, 6),
                    }
                    for w in p.wraps
                ]
            entries.append(entry)
        out[sid] = entries
    return out


def listed(skeleton, structures):
    """{structure id: [Point]} from the `structures` of the metadata."""
    index = {name: j for j, name in enumerate(skeleton.names)}
    return {
        s["id"]: [
            Point(
                index[a["joint"]],
                np.array(a["offset"], float),
                tuple(
                    Wrap(index[w["joint"]], w["radius"], np.array(w["side"], float), w["angle"])
                    for w in a.get("wraps", ())
                ),
            )
            for a in s["attachments"]
        ]
        for s in structures
        if "attachments" in s
    }


# ---- stretch of a pose


def wrapped(p, q, c, radius, side, rest_angle):
    """Length from p to q round a sphere at c on `side` of it, once the bend has opened on that side beyond
    `rest_angle`; straight on the inside of a bend and where the segment clears the sphere on that side. A point
    nearer to c than `radius` shrinks the sphere to itself, so the length does not jump to the straight one."""
    straight = float(np.linalg.norm(q - p))
    a, b = float(np.linalg.norm(p - c)), float(np.linalg.norm(q - c))
    radius = min(radius, a, b)
    angle, long = _round_side(p, q, c, side)
    if angle <= rest_angle or (not long and np.linalg.norm(_closest(c, p, q) - c) >= radius):
        return straight
    arc = angle - np.arccos(min(radius / a, 1.0)) - np.arccos(min(radius / b, 1.0))
    tangents = np.sqrt(max(a * a - radius * radius, 0.0)) + np.sqrt(max(b * b - radius * radius, 0.0))
    return max(straight, float(tangents + radius * arc))


def length(skeleton, points, local_q=None):
    """Length of a path for local joint rotations (J, 4); at rest without them."""
    if local_q is None:
        local_q = np.tile(pose.IDENTITY, (len(skeleton.names), 1))
    world = pose.world_matrices(skeleton, local_q)
    P = [world[p.joint, :3, :3] @ p.offset + world[p.joint, :3, 3] for p in points]
    total = 0.0
    for before, here, point in zip(P, P[1:], points[1:]):
        straight = float(np.linalg.norm(here - before))
        total += straight
        for w in point.wraps:
            # the side turns with the joint by half its rotation, as the tissue round it does
            half = pose.qmat(pose.slerp(pose.IDENTITY, local_q[w.joint], 0.5))
            side = world[skeleton.parents[w.joint], :3, :3] @ half @ w.side
            total += wrapped(before, here, world[w.joint, :3, 3], w.radius, side, w.angle) - straight
    return total


def ratios(skeleton, paths, local_q):
    """{structure id: posed length / rest length} for local joint rotations (J, 4)."""
    return {sid: length(skeleton, points, local_q) / length(skeleton, points) for sid, points in paths.items()}


def stretched(by_id, threshold=STRETCHED):
    """Ids of the structures at least `threshold` times their rest length, sorted."""
    return sorted(sid for sid, ratio in by_id.items() if ratio >= threshold)


def intensity(ratio, threshold=STRETCHED, full=FULL):
    """How far a stretch lies beyond the threshold: 0 there, 1 from `full` on; None below the threshold."""
    if ratio < threshold:
        return None
    return min((ratio - threshold) / (full - threshold), 1.0)


def write_fixture(path, skeleton, paths, motion):
    """The stretch of every shipped pose, from the paths as the metadata lists them, for the viewer's tests."""
    poses = {}
    for name in motion.public:
        by_id = ratios(skeleton, paths, motion.local(name)[0])
        poses[name] = {sid: round(ratio, 6) for sid, ratio in sorted(by_id.items())}
    path.write_text(json.dumps({"threshold": STRETCHED, "full": FULL, "poses": poses}, indent=1) + "\n")
