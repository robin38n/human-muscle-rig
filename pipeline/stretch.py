import json
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from . import kept, lines, meshops, pose
from .lines import INSET, LEAST, closest, crossed, tree_path
from .rig import MIRROR_POINT

CONTACT = 0.003
REACH = (0.006, 0.009)
SAMPLING = 0.002
MIN_CONTACTS = 3
END = 0.015
MERGE = 0.02
UNIT = 0.03
BLEND = 0.1
RELAXED = "stand"
STRETCHED = 1.045
FULL = 1.2
LAYERS = ("muscles", "connective")
NOT_SPANNING = {"larynx", "pelvic_floor"}
NOT_ATTACHED = {
    "soleus": ("thigh",),
    "gastrocnemius_medial": ("shin",),
    "gastrocnemius_lateral": ("shin",),
    "infrahyoid_muscles": ("clavicle",),
}


@dataclass(frozen=True)
class Wrap:
    joint: int
    radius: float
    side: np.ndarray


@dataclass(frozen=True)
class Point:
    joint: int
    offset: np.ndarray
    wraps: tuple = ()


class Bones:
    def __init__(self, m):
        bones = m.layers["bones"]
        main = bones.joints[np.arange(len(bones.V)), bones.weights.argmax(1)]
        P, T = meshops.surface_points(bones.V, bones.F, SAMPLING)
        self.joint = main[bones.F[T, 0]]
        self.tree = cKDTree(P)

    def contacts(self, V, reach=CONTACT):
        d, k = self.tree.query(V, distance_upper_bound=reach)
        hit = d < reach
        return {int(j): V[hit][self.joint[k[hit]] == j] for j in np.unique(self.joint[k[hit]])}


def _groups(contacts):
    return {j: P for j, P in contacts.items() if len(P) >= MIN_CONTACTS}


def chain(skeleton, contacts):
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
    d = cKDTree(other).query(P)[0]
    pick = d > d.max() - END if far else d < d.min() + END
    return P[pick].mean(0)


def _units(m, contacts):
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
        ends = []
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


def _norm(v):
    return np.sqrt(np.vecdot(v, v))


def _between(x, y):
    return np.arccos(np.clip(np.vecdot(x, y), -1.0, 1.0))


def _round_side(u, v, side):
    short = _between(u, v)
    via = _between(u, side) + _between(side, v)
    middle = _norm(u + v)
    apart = middle <= 1e-12
    towards = np.where(apart, 0.0, np.vecdot(u + v, side) / np.where(apart, 1.0, middle))
    held = np.clip((BLEND - towards) / (2 * BLEND), 0.0, 1.0)
    return short + held * (via - short)


def _with_wraps(skeleton, points):
    out = []
    for n, (j, p) in enumerate(points):
        wraps = []
        if n:
            i, o = points[n - 1]
            for joint in crossed(skeleton.parents, i, j):
                if joint in skeleton.twists or skeleton.names[joint] in skeleton.driven:
                    continue
                c = skeleton.positions[joint]
                away = closest(c, o, p) - c
                passing = float(np.linalg.norm(away))
                radius = min(passing, INSET * np.linalg.norm(o - c), INSET * np.linalg.norm(p - c))
                if radius >= LEAST:
                    halfway = (o - c) / np.linalg.norm(o - c) + (p - c) / np.linalg.norm(p - c)
                    wraps.append(Wrap(joint, float(radius), halfway / np.linalg.norm(halfway)))
        out.append(Point(j, p - skeleton.positions[j], tuple(wraps)))
    return out


def _drawn(skeleton, muscles):
    first = {}
    for line in lines.load(skeleton, muscles):
        first.setdefault(line.muscle, line)
    return {
        line.muscle: [
            Point(
                p.joint,
                p.offset,
                tuple(Wrap(w.joint, w.radius, w.side) for w in p.winds if w.joint not in skeleton.twists),
            )
            for p in path
        ]
        for line, path in lines.right(skeleton, first.values())
    }


def _whole(skeleton, path, held):

    def beyond(place, next_one):
        here, there = (skeleton.positions[p.joint] + p.offset for p in (place, next_one))
        out = lines.unit(here - there)
        reach = max(((p - here) @ out for j, p in held if j == place.joint), default=0.0)
        return [Point(place.joint, place.offset + reach * out, ())] if reach > 0 else []

    return beyond(path[0], path[1]) + path + beyond(path[-1], path[-2])


def attachments(m):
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
                out.pop(sk.index(name), None)
        return out

    contacts = _units(m, {inst.id: found(inst) for inst in own})
    for inst in own:
        for reach in REACH:
            if len(_groups(contacts[inst.id])) < 2:
                contacts[inst.id] = found(inst, reach)
    out, drawn = {}, _drawn(sk, {inst.structure.id for inst in own})
    for inst in own:
        path, held = drawn.get(inst.structure.id), rest_points(sk, contacts[inst.id])
        path = _whole(sk, path, held) if path else _with_wraps(sk, held)
        if not path:
            continue
        out[inst.id] = path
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
    return kept.result("attachments", lambda: attachments(m), m, body=m.skeleton.body)


def describe(skeleton, paths):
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
    described = describe(m.skeleton, cached_attachments(m))
    return listed(m.skeleton, [{"id": sid, "attachments": path} for sid, path in described.items()])


def wrapped(p, q, c, radius, side):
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
    def __init__(self, skeleton, local_q, world=None):
        self.local_q = local_q
        self.world = pose.world_matrices(skeleton, local_q) if world is None else world
        self._parents, self._turned = skeleton.parents, {}

    def turned(self, joint):
        if joint not in self._turned:
            half = pose.qmat(pose.slerp(pose.IDENTITY, self.local_q[..., joint, :], 0.5))
            self._turned[joint] = self.world[..., self._parents[joint], :3, :3] @ half
        return self._turned[joint]


def length(skeleton, points, local_q=None, frames=None, rows=...):
    if frames is None:
        frames = Frames(skeleton, _still(skeleton) if local_q is None else local_q)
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
    rest = Frames(skeleton, _still(skeleton))
    return [length(skeleton, points, frames=rest) for points in paths.values()]


def ratios(skeleton, paths, local_q):
    frames = Frames(skeleton, local_q)
    return {
        sid: length(skeleton, points, frames=frames) / rest
        for (sid, points), rest in zip(paths.items(), lengths_at_rest(skeleton, paths))
    }


def intensity(ratio):
    if ratio < STRETCHED:
        return None
    return min((ratio - STRETCHED) / (FULL - STRETCHED), 1.0)


def stretched(skeleton, paths, local_q, motion):
    relaxed = ratios(skeleton, paths, motion.local(RELAXED)[0])
    found = {sid: intensity(r / max(relaxed[sid], 1.0)) for sid, r in ratios(skeleton, paths, local_q).items()}
    return {sid: round(float(far), 4) for sid, far in found.items() if far is not None}


def write_fixture(path, skeleton, paths, placed):
    by_id = sorted(ratios(skeleton, paths, np.array(list(placed.values()))).items())
    poses = {name: {sid: round(ratio[k], 6) for sid, ratio in by_id} for k, name in enumerate(placed)}
    path.write_text(json.dumps({"threshold": STRETCHED, "full": FULL, "poses": poses}, indent=1) + "\n")
