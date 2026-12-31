import functools
import json
from dataclasses import dataclass

import numpy as np

from . import kept, lines, meshops, native, pose, tree
from .lines import INSET, LEAST, closest, crossed, tree_path
from .rig import MIRROR_POINT

CONTACT = 0.003
REACH = (0.006, 0.009)
SAMPLING = 0.002
MIN_CONTACTS = 3
END = 0.015
MERGE = 0.02
UNIT = 0.03
RELAXED = "stand"
STRETCHED = 1.045
FULL = 1.2
LAYERS = ("muscles", "connective")
NOT_SPANNING = {"larynx", "pelvic_floor"}
ATTACHED = {"adductor_hallucis": "toes_r"}
NOT_ATTACHED = {
    "soleus": ("thigh",),
    "gastrocnemius_medial": ("shin",),
    "gastrocnemius_lateral": ("shin",),
    "infrahyoid_muscles": ("clavicle",),
    "palmaris_longus": ("radius", "index_01"),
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
        for glider, share in m.skeleton.glides.items():
            main[main == glider] = share.of
        P, T = meshops.surface_points(bones.V, bones.F, SAMPLING)
        self.points, self.joint = P, main[bones.F[T, 0]]
        self.tree = tree.Tree(P)

    def contacts(self, V, reach=CONTACT):
        d, k = self.tree.query(V, reach=reach)
        hit = d < reach
        return {int(j): V[hit][self.joint[k[hit]] == j] for j in np.unique(self.joint[k[hit]])}

    def closest(self, V, joint):
        off = tree.Tree(self.points[self.joint == joint]).query(V)[0]
        return V[np.argsort(off, kind="stable")[:MIN_CONTACTS]]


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
    d = tree.Tree(other).query(P)[0]
    pick = d > d.max() - END if far else d < d.min() + END
    return P[pick].mean(0)


def _units(m, contacts):
    sk = m.skeleton
    soft = {inst.id: inst for inst in m.instances if inst.id in contacts}

    def vertices(sid):
        layer = m.layers[soft[sid].structure.layer]
        return layer.V[layer.cell == soft[sid].cell].astype(np.float64)

    def touch(A, B):
        return (tree.Tree(A).query(B, reach=CONTACT)[0] < CONTACT).sum() >= MIN_CONTACTS

    def layer(sid):
        return soft[sid].structure.layer

    out = {sid: dict(c) for sid, c in contacts.items()}
    for sid in soft:
        if layer(sid) != "connective" or not contacts[sid] or len(_groups(contacts[sid])) > 1:
            continue
        V = vertices(sid)
        free = V[tree.Tree(np.concatenate(list(contacts[sid].values()))).query(V)[0] > UNIT]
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

    def found(inst, reach=CONTACT, between=False):
        layer = m.layers[inst.structure.layer]
        mine = layer.cell == inst.cell
        V = meshops.surface_points(layer.V, layer.F[mine[layer.F[:, 0]]], SAMPLING)[0] if between else layer.V[mine]
        out = bones.contacts(V.astype(np.float64), reach)
        if inst.structure.id in ATTACHED:
            joint = sk.index(ATTACHED[inst.structure.id])
            out[joint] = bones.closest(V.astype(np.float64), joint)
        for target in NOT_ATTACHED.get(inst.structure.id, ()):
            for name in sk.joints(target):
                out.pop(sk.index(name), None)
        return out

    def spanning(inst):
        first = found(inst)
        if len(_groups(first)) > 1:
            return first
        wider = found(inst, REACH[0], between=inst.structure.layer == "muscles")
        return wider if len(_groups(wider)) > 1 else first

    contacts = _units(m, {inst.id: spanning(inst) for inst in own})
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


class Paths:
    def __init__(self, skeleton, paths):
        points = [point for path in paths for point in path]
        wraps = [wrap for point in points for wrap in point.wraps]
        self.skeleton, self.many = skeleton, len(paths)
        self.laid = native.struct(
            "strained",
            "Paths",
            first=np.cumsum([0, *map(len, paths)]),
            joints=[point.joint for point in points],
            offsets=[point.offset for point in points],
            first_wrap=np.cumsum([0, *(len(point.wraps) for point in points)]),
            wraps=[wrap.joint for wrap in wraps],
            radii=[wrap.radius for wrap in wraps],
            sides=[wrap.side for wrap in wraps],
        )
        self.rest = self.lengths(np.tile(pose.IDENTITY, (1, len(skeleton.names), 1)))[0]

    def lengths(self, Q):
        out = np.empty((len(Q), self.many))
        self._measure(Q, np.empty((0, 2), np.int64), out)
        return out

    def lengths_of(self, Q, rows, paths):
        order, out = np.argsort(rows, kind="stable"), np.empty(len(rows))
        if len(rows):
            self._measure(Q, np.stack([rows, paths], axis=1).astype(np.int64)[order], out)
        return out[np.argsort(order)]

    def _measure(self, Q, pairs, out):
        given = pose.figure(self.skeleton), self.laid, np.ascontiguousarray(Q, np.float64), pairs, out
        native.compiled("strained", "lengths")(*given)


@functools.lru_cache(maxsize=8)
def _paths(skeleton, paths):
    return Paths(skeleton.it, list(paths.it.values()))


def laid(skeleton, paths):
    return _paths(pose.Own(skeleton), pose.Own(paths))


def length(skeleton, points, local_q=None):
    along = Paths(skeleton, [points])
    return float(along.rest[0] if local_q is None else along.lengths(local_q[None])[0, 0])


def ratios(skeleton, paths, local_q):
    along = laid(skeleton, paths)
    found = along.lengths(np.reshape(local_q, (-1, *np.shape(local_q)[-2:]))) / along.rest
    return dict(zip(paths, found[0] if np.ndim(local_q) == 2 else found.T))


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
