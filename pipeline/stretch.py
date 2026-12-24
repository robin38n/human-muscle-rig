"""Where muscles and tendons attach to bone, and how far a pose lengthens them.

A structure attaches where it lies on bone in the rest pose: its vertices within `CONTACT` of a bone surface,
grouped by the joint that bone follows. Its path runs through those groups in the order of the skeleton,
from the group at one end of the structure to the group at the other. On each bone the path enters where
the structure comes from the bone before and leaves where it goes on to the next. Between two points it
passes every joint it crosses at least as far from it as at rest, on the side it passes it at rest, which
turns with half the joint's rotation: the short way while that side lies towards the short way, round the
side once it has turned behind, blended in between, so the length changes continuously with the pose. The
stretch of a pose is the length of the path, posed, over its length at rest. `viewer/src/engine/stretch.ts`
computes the same at runtime from the metadata.
"""

import json
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from . import kept, pose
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
# Where the side lies within this cosine of square to the middle of the short way, the path passes between the
# short way and the way round the side, so that it turns from one to the other without a jump (ADR 11)
BLEND = 0.1
# Default for "stretched": halfway between the most a structure lengthens in the neutral poses (1.039,
# supinator with the forearm turned in `stand`) and the least the known stretches need (1.050, psoas of
# the back leg in `deep_lunge`).
STRETCHED = 1.045
# From this ratio on the stretched colour is at its full strength: the hamstrings of the front leg in `front_split`
# (1.25 to 1.28) and the latissimus in `arms_overhead` reach it, the psoas of the back leg in `deep_lunge` barely
# passes the threshold.
FULL = 1.2
LAYERS = ("muscles", "connective")
NOT_SPANNING = {"larynx", "pelvic_floor"}  # the pelvic floor closes the pelvis, whose bones do not move apart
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

# Structures one end of which lies on its bone with fewer vertices than MIN_CONTACTS at `CONTACT`, and the distance
# that finds it: without the tenth rib the internal oblique would lengthen where the trunk bends forward.
FURTHER = {"internal_oblique": 0.006}


@dataclass(frozen=True)
class Wrap:
    """A joint the path passes between two points, keeping at least `radius` from it, on the side `side`: the
    unit direction halfway between the two points seen from the joint at rest."""

    joint: int
    radius: float
    side: np.ndarray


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


def _norm(v):
    return np.sqrt(np.vecdot(v, v))


def _between(x, y):
    return np.arccos(np.clip(np.vecdot(x, y), -1.0, 1.0))


def _round_side(u, v, side):
    """Angle between the unit directions u and v along the way the path takes: the short way while `side` lies towards
    it, from u via the side to v once the side has turned behind it, and in between, where the side lies square to the
    middle of the short way within BLEND, a linear blend of the two."""
    short = _between(u, v)
    via = _between(u, side) + _between(side, v)
    middle = _norm(u + v)
    apart = middle <= 1e-12  # opposite points: every way is half a turn
    towards = np.where(apart, 0.0, np.vecdot(u + v, side) / np.where(apart, 1.0, middle))
    held = np.clip((BLEND - towards) / (2 * BLEND), 0.0, 1.0)
    return short + held * (via - short)


def _with_wraps(skeleton, points):
    """Points of a path from (joint, rest point), with the joints each segment passes.

    A joint that only turns about its own bone (the radius) has nothing to wrap round, nor have those of the shoulder
    girdle that the rhythm turns: what passes the blade passes the joint its own rotations have.
    """
    out = []
    for n, (j, p) in enumerate(points):
        wraps = []
        if n:
            i, o = points[n - 1]
            for joint in crossed(skeleton.parents, i, j):
                if joint in skeleton.twists or skeleton.names[joint] in skeleton.driven:
                    continue
                c = skeleton.positions[joint]
                away = _closest(c, o, p) - c
                passing = float(np.linalg.norm(away))
                radius = min(passing, INSET * np.linalg.norm(o - c), INSET * np.linalg.norm(p - c))
                if radius >= MIN_WRAP:
                    halfway = (o - c) / np.linalg.norm(o - c) + (p - c) / np.linalg.norm(p - c)
                    wraps.append(Wrap(joint, float(radius), halfway / np.linalg.norm(halfway)))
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

    contacts = _units(m, {inst.id: found(inst, FURTHER.get(inst.structure.id, CONTACT)) for inst in own})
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
                    tuple(Wrap(int(sk.mirror[w.joint]), w.radius, w.side * MIRROR_POINT) for w in p.wraps),
                )
                for p in out[inst.id]
            ]
    return out


def cached_attachments(m):
    """`attachments(m)`, kept while the model and what works them out are as they were (kept.result)."""
    return kept.result("attachments", lambda: attachments(m), m, body=m.skeleton.body)


# ---- the metadata


def describe(skeleton, paths):
    """{structure id: the path as `structures[].attachments` of the metadata lists it}."""
    out = {}
    for sid, points in paths.items():
        entries = []
        for p in points:
            entry = {"joint": skeleton.names[p.joint], "offset": pose.rounded(p.offset)}
            if p.wraps:
                entry["wraps"] = [
                    {"joint": skeleton.names[w.joint], "radius": round(w.radius, 6), "side": pose.rounded(w.side)}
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
                tuple(Wrap(index[w["joint"]], w["radius"], np.array(w["side"], float)) for w in a.get("wraps", ())),
            )
            for a in s["attachments"]
        ]
        for s in structures
        if "attachments" in s
    }


def model_paths(m):
    """{structure id: [Point]} of the model as the build writes them to the metadata (build.py), without dist/."""
    described = describe(m.skeleton, cached_attachments(m))
    return listed(m.skeleton, [{"id": sid, "attachments": path} for sid, path in described.items()])


# ---- stretch of a pose


def wrapped(p, q, c, radius, side):
    """Length from p to q past a sphere at c on `side` of it (points and directions (..., 3)): the two points
    `_round_side` apart round c, the straight line between them while it clears the sphere, else the tangents and the
    arc between them. On the short way that is the segment, straight or round the sphere where it cuts it; held to the
    side, the path bends at the side. A point nearer to c than `radius` shrinks the sphere to itself, so the length
    does not jump."""
    a, b = _norm(p - c), _norm(q - c)
    at_centre = np.minimum(a, b) < 1e-9
    a, b = np.where(at_centre, 1.0, a), np.where(at_centre, 1.0, b)
    radius = np.minimum(np.minimum(radius, a), b)
    angle = _round_side((p - c) / a[..., None], (q - c) / b[..., None], side)
    touching = np.arccos(np.minimum(radius / a, 1.0)) + np.arccos(np.minimum(radius / b, 1.0))
    clear = np.sqrt(np.maximum(a * a + b * b - 2 * a * b * np.cos(angle), 0.0))
    tangents = np.sqrt(np.maximum(a * a - radius * radius, 0.0)) + np.sqrt(np.maximum(b * b - radius * radius, 0.0))
    round_it = np.where(angle <= touching, clear, tangents + radius * (angle - touching))
    return np.where(at_centre, _norm(q - p), round_it)


class Frames:
    """Local joint rotations (..., J, 4) as the many paths measured in them take them: posed once, and the axes of what
    surrounds a joint turned once for all that pass it."""

    def __init__(self, skeleton, local_q, world=None):
        self.local_q = local_q
        self.world = pose.world_matrices(skeleton, local_q) if world is None else world
        self._parents, self._turned = skeleton.parents, {}

    def turned(self, joint):
        """The axes round a joint (..., 3, 3): they turn with it by half its rotation, as the tissue there does."""
        if joint not in self._turned:
            half = pose.qmat(pose.slerp(pose.IDENTITY, self.local_q[..., joint, :], 0.5))
            self._turned[joint] = self.world[..., self._parents[joint], :3, :3] @ half
        return self._turned[joint]


def length(skeleton, points, local_q=None, world=None, frames=None, rows=...):
    """Length of a path in each frame of the local joint rotations (..., J, 4); at rest without them. `world`: their
    pose.world_matrices, where they are at hand. In place of both, for many paths: `frames` (Frames) and the `rows` of
    them that this path is measured in."""
    if frames is None:
        frames = Frames(skeleton, _still(skeleton) if local_q is None else local_q, world)
    world = frames.world
    P = [world[rows, p.joint, :3, :3] @ p.offset + world[rows, p.joint, :3, 3] for p in points]
    total = 0.0
    for before, here, point in zip(P, P[1:], points[1:]):
        straight = _norm(here - before)
        total = total + straight
        for w in point.wraps:
            side = frames.turned(w.joint)[rows] @ w.side
            total = total + (wrapped(before, here, world[rows, w.joint, :3, 3], w.radius, side) - straight)
    return total


def _still(skeleton):
    return np.tile(pose.IDENTITY, (len(skeleton.names), 1))


def lengths_at_rest(skeleton, paths):
    """The length of each path in the rest pose."""
    rest = Frames(skeleton, _still(skeleton))
    return [length(skeleton, points, frames=rest) for points in paths.values()]


def ratios(skeleton, paths, local_q):
    """{structure id: posed length / rest length} for local joint rotations (..., J, 4)."""
    frames = Frames(skeleton, local_q)
    return {
        sid: length(skeleton, points, frames=frames) / rest
        for (sid, points), rest in zip(paths.items(), lengths_at_rest(skeleton, paths))
    }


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
    by_id = sorted(ratios(skeleton, paths, np.array([motion.local(name)[0] for name in motion.public])).items())
    poses = {name: {sid: round(ratio[k], 6) for sid, ratio in by_id} for k, name in enumerate(motion.public)}
    path.write_text(json.dumps({"threshold": STRETCHED, "full": FULL, "poses": poses}, indent=1) + "\n")
