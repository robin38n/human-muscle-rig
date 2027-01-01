import copy
import functools
import threading

import numpy as np

from . import forms, motionfile, native, props
from .paths import BODIES
from .tree import Tree

FPS = 30
IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])
DIGITS = 4


def quat(axis, degrees):
    half = np.radians(degrees) / 2
    return np.append(np.asarray(axis, float) * np.sin(half), np.cos(half))


def qmul(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ax, ay, az, aw = (a[..., k] for k in range(4))
    bx, by, bz, bw = (b[..., k] for k in range(4))
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    out[..., 0] = aw * bx + ax * bw + ay * bz - az * by
    out[..., 1] = aw * by - ax * bz + ay * bw + az * bx
    out[..., 2] = aw * bz + ax * by - ay * bx + az * bw
    out[..., 3] = aw * bw - ax * bx - ay * by - az * bz
    return out


def ease(s):
    return s * s * (3 - 2 * s)


def slerp(a, b, t):
    a, b = np.asarray(a, float), np.asarray(b, float)
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    dot = np.clip(np.abs(dot), 0, 1)
    theta = np.arccos(dot)
    near = theta < 1e-5
    s = np.where(near, 1.0, np.sin(theta))
    out = np.where(near, a + t * (b - a), (np.sin((1 - t) * theta) * a + np.sin(t * theta) * b) / s)
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def qmat(q):
    q = np.asarray(q, float)
    x, y, z, w = (q[..., k] for k in range(4))
    out = np.empty((*q.shape[:-1], 3, 3))
    out[..., 0, 0], out[..., 0, 1], out[..., 0, 2] = 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)
    out[..., 1, 0], out[..., 1, 1], out[..., 1, 2] = 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)
    out[..., 2, 0], out[..., 2, 1], out[..., 2, 2] = 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)
    return out


def qconj(q):
    return np.asarray(q, float) * np.array([-1.0, -1.0, -1.0, 1.0])


def qrotate(q, v):
    return qmat(q) @ np.asarray(v, float)


def mat_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], 4 * w * w]) / (4 * w)
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    r = np.sqrt(max(0.0, 1 + R[i, i] - R[j, j] - R[k, k]))
    out = np.zeros(4)
    out[i], out[j], out[k], out[3] = r / 2, (R[j, i] + R[i, j]) / (2 * r), (R[k, i] + R[i, k]) / (2 * r), 0.0
    return out


def rows(skeleton, poses, more=0):
    out, column = np.zeros((len(poses), len(columns(skeleton)) + more)), columns(skeleton)
    for own, angles in zip(out, poses):
        for joint, rotations in angles.items():
            for rotation, degrees in rotations.items():
                own[column[joint, rotation]] = degrees
    return out


def split(rule):
    out = {}
    for target, part in rule["split"].items():
        joint, _, name = target.partition(".")
        out.setdefault(joint, {})[name] = part
    return out


def brought(skeleton):
    out = []
    for target, sources in (skeleton.config or {}).get("drivers", {}).get("with", {}).items():
        joint, _, name = target.partition(".")
        for source, share in sources.items():
            other, _, by = source.partition(".")
            out += [(joint + side, name, other + side, by, share) for side in ("_r", "_l")]
    return out


def girdle(skeleton, rule, side):
    turned, chain = {skeleton.index(joint + side) for joint in split(rule)}, []
    joint = skeleton.parents[skeleton.index(rule["arm"] + side)]
    while turned:
        chain.append(joint)
        turned.discard(joint)
        joint = skeleton.parents[joint]
    return chain[::-1]


def humerus_axis(skeleton, arm):
    along = skeleton.bone(arm)
    axis = skeleton.axes[skeleton.names[arm]].get("rotation", along)
    return axis if axis @ along > 0 else -axis


def columns(skeleton):
    return _columns(Own(skeleton))


@functools.lru_cache(maxsize=8)
def _columns(own):
    named = ((joint, rotation) for joint in own.it.names for rotation in own.it.axes.get(joint, ()))
    return {key: k for k, key in enumerate(named)}


def figure(skeleton):
    return _figure(Own(skeleton))


@functools.lru_cache(maxsize=8)
def _figure(own):
    sk, column = own.it, _columns(own)
    joints, axes = range(len(sk.names)), [list(sk.axes.get(name, {}).values()) for name in sk.names]
    with_ = brought(sk)
    rule = (sk.config or {}).get("drivers", {}).get("shoulder_rhythm")
    sides = ("_r", "_l") if rule else ()
    arms = [sk.index(rule["arm"] + side) for side in sides]
    lifted = [
        [(sk.index(joint + side), column[joint + side, name], part) for joint, parts in split(rule).items()
         for name, part in parts.items()]
        for side in sides
    ]  # fmt: skip
    leading = [_leading(sk, joint, leader) for joint, (leader, _) in sk.follows.items()]
    shares = sorted(sk.shares.items(), key=lambda own: own[1].of)
    leaders = {joint: [own for own in shares if own[1].of == joint] for joint in sorted({s.of for _, s in shares})}
    ways = [_way(sk.parents, sk.parents[rider], kept) for rider, kept in sk.keeps.items()]
    return native.struct(
        "figure",
        "Figure",
        parents=sk.parents,
        offsets=sk.offsets,
        positions=sk.positions,
        first_axis=_first(axes),
        axes=_flat(axes),
        first_below=_first(below := [sorted(sk.below(joint)) for joint in joints]),
        below=_flat(below),
        brought=[(sk.index(joint), column[joint, name], column[other, by]) for joint, name, other, by, _ in with_],
        brought_share=[share for *_, share in with_],
        rhythm=[rule[name] for name in ("from", "share", "limit")] if rule else [0.0] * 3,
        arms=arms,
        arm_bones=[humerus_axis(sk, arm) for arm in arms],
        first_carrying=_first(carrying := [girdle(sk, rule, side) for side in sides]),
        carrying=_flat(carrying),
        first_lifted=_first(lifted),
        lifted=[(joint, name) for own in lifted for joint, name, _ in own],
        lifted_part=[part for own in lifted for *_, part in own],
        followers=list(sk.follows),
        follower_points=[point for _, point in sk.follows.values()],
        first_leading=_first(leading),
        leading=_flat(leading),
        eased=list(leaders),
        first_helper=_first(leaders.values()),
        helpers=[helper for helper, _ in shares],
        helper_shares=[share.part for _, share in shares],
        riders=list(sk.keeps),
        first_way=_first(ways),
        way=[joint for own in ways for joint, _ in own],
        way_back=[back for own in ways for _, back in own],
    )


def _first(rows):
    return np.cumsum([0, *map(len, rows)])


def _flat(rows):
    return [x for row in rows for x in row]


def _leading(skeleton, joint, leader):
    way, above = [], leader
    while above != skeleton.parents[joint]:
        if above < 0:
            raise ValueError(f"{skeleton.names[joint]} can only follow a joint below its own parent")
        way.append(above)
        above = skeleton.parents[above]
    return way


class Motion:
    def __init__(self, skeleton, path=None, body=None, anchors=None):
        self.skeleton = skeleton
        self.body = body
        self.anchors = anchors or {}
        data = {section: {} for section in motionfile.SECTIONS}
        path = motionfile.examples(skeleton.body) if path is None else path
        for part in path if isinstance(path, (list, tuple)) else [path]:
            part = motionfile.short_form(part) if isinstance(part, dict) else motionfile.load(part)
            if (on := part.get("body", BODIES[0])) != skeleton.body:
                raise ValueError(f"a motion file of the {on} body on the {skeleton.body} one: carry it first")
            for section in motionfile.SECTIONS:
                data[section].update(part.get(section, {}))
        self.written = data["poses"]
        self.poses = {name: motionfile.based(data["poses"], name) for name in data["poses"]}
        self.clips = data["clips"]
        self.setups = props.load(data["setups"])
        self.own_anchors = data["anchors"]
        if self.own_anchors:
            from . import anchors as places

            if taken := sorted(set(places.parse(skeleton, self.own_anchors)) & set(self.anchors)):
                raise ValueError(
                    f"anchor {taken[0]!r} is the rig's: an anchor of a motion file needs a name of its own"
                )
            self.anchors = {**self.anchors, **places.parse(skeleton, self.own_anchors)}
        self._solved = {}

    @property
    def mark(self):
        return {} if self.skeleton.body == BODIES[0] else {"body": self.skeleton.body}

    @property
    def public(self):
        return [name for name, spec in self.poses.items() if spec.get("public")]

    @classmethod
    def of(cls, m):
        from . import anchors

        return cls(m.skeleton, body=Body(m), anchors=anchors.load(m.skeleton))

    def only(self, poses=(), clips=()):
        keyed = {key[1] for name in clips for key in self.clips[name]["keys"]}
        kept = {name: spec for name, spec in self.poses.items() if name in {*poses, *keyed}}
        return self._with(kept, {name: spec for name, spec in self.clips.items() if name in set(clips)}, self._solved)

    def replaced(self, poses=None, clips=None):
        out = self._with({**self.poses, **(poses or {})}, {**self.clips, **(clips or {})}, {})
        out.written = {**self.written, **(poses or {})}
        return out

    def _with(self, poses, clips, solved):
        out = copy.copy(self)
        out.poses, out.clips, out._solved = poses, clips, solved
        return out

    def resolved(self, name):
        sk = self.skeleton
        spec = self.poses[name]
        angles, q, hung = self._given(spec, f"pose {name}")
        for j in hung:
            angles[sk.names[j]] = decompose(sk.axes[sk.names[j]], q[j])
        out = {key: spec[key] for key in (*motionfile.MARKS, "setup", "hold", "reach", "lift", "plumb") if key in spec}
        for joint in sk.names:
            if joint in angles:
                out[joint] = {rotation: _tidy(v) for rotation, v in angles[joint].items()}
        alike = np.abs(np.sum(self.solve(out) * self.local(name)[0], axis=1))
        if (worst := float(np.degrees(2 * np.arccos(np.clip(alike.min(), 0, 1))))) > 1e-3:
            raise ValueError(f"pose {name}: resolved, a joint turns {worst:.4f} degrees off")
        return out

    def angles(self, spec, label="pose"):
        sk = self.skeleton
        angles = {}
        for target, rotations in spec.items():
            if target in motionfile.NOT_ANGLES:
                continue
            try:
                joints = sk.joints(target)
            except KeyError as problem:
                raise ValueError(f"{label}: {problem.args[0]}") from None
            for name, value in rotations.items():
                values = [value] * len(joints) if np.isscalar(value) else value
                if len(values) != len(joints):
                    raise ValueError(f"{label}: {target}.{name} needs {len(joints)} angles")
                for joint, v in zip(joints, values):
                    if name not in sk.axes[joint] or joint in sk.driven:
                        raise ValueError(f"{label}: {joint} has no rotation {name!r}")
                    angles.setdefault(joint, {})
                    angles[joint][name] = angles[joint].get(name, 0.0) + float(v)
        return angles

    def _composed(self, angles):
        q = np.empty((len(self.skeleton.names), 4))
        native.compiled("jointed", "composed")(figure(self.skeleton), rows(self.skeleton, [angles]), q)
        return q

    def _compose(self, joint, angles):
        return self._composed({joint: angles})[self.skeleton.index(joint)]

    def _hang(self, q, joints):
        sk, twins = self.skeleton, [int(self.skeleton.mirror[joint]) for joint in joints]
        bones = np.array([sk.positions[sk.child(joint)] - sk.positions[joint] for joint in joints])
        given = np.array(joints, np.int64), np.array(twins, np.int64), bones
        body = _laid(Own(self.body)) if self.body else points(*np.zeros((3, 0, 4)))
        native.compiled("hung")(figure(sk), body, *given, Body.MARGIN, Body.TOUCHING, Body.PROBES, q)

    def _given(self, spec, label):
        sk = self.skeleton
        angles = self.angles(spec, label)
        q = self._composed(angles)
        hung = [sk.index(j) for target in spec.get("hang", ()) for j in sk.joints(target)]
        if hung:
            self._hang(q, hung)
        return angles, q, hung

    def solve(self, spec, label="pose"):
        angles, q, _ = self._given(spec, label)
        return self.driven(angles, q)

    def driven(self, angles, q):
        return self.all_driven([(angles, q)])[0]

    def all_driven(self, given):
        q = np.array([q for _, q in given], float)
        native.compiled("jointed", "driven")(figure(self.skeleton), rows(self.skeleton, [a for a, _ in given]), q)
        return q

    def local(self, pose_name):
        if pose_name not in self._solved:
            spec = self.poses[pose_name]
            self._solved[pose_name] = (self.solve(spec, f"pose {pose_name}"), float(spec.get("lift", 0.0)))
        q, lift = self._solved[pose_name]
        return q.copy(), lift

    def sample(self, clip_name):
        cached = ("sample", clip_name)
        if cached in self._solved:
            times, frames, lift = self._solved[cached]
            return times.copy(), frames.copy(), lift.copy()
        keys = self.clips[clip_name]["keys"]
        key_times = np.array([key[0] for key in keys], float)
        if key_times[0] != 0 or (np.diff(key_times) <= 0).any():
            raise ValueError(f"clip {clip_name}: the keys begin at 0 s and follow each other in time")
        if missing := [f"{key[1]!r} at {key[0]} s" for key in keys if key[1] not in self.poses]:
            raise ValueError(f"clip {clip_name}: no pose {', '.join(missing)}")
        duration = keys[-1][0]
        times = np.arange(int(round(duration * FPS)) + 1) / FPS
        poses = [self.local(key[1]) for key in keys]
        hops = [options.get("hop", 0.0) for *_, options in keys]
        stops = [k for k, (*_, options) in enumerate(keys) if not options.get("pass")]
        if stops[0] != 0 or stops[-1] != len(keys) - 1:
            raise ValueError(f"clip {clip_name}: the motion stops at its first and last key; they cannot pass")
        frames, lift = np.empty((len(times), len(self.skeleton.names), 4)), np.empty(len(times))
        turns, lifts = (np.array(given, float) for given in zip(*poses))
        own = [list(self.skeleton.axes.get(joint, {}).values()) for joint in self.skeleton.names]
        hinges = np.array([axes[0] / np.linalg.norm(axes[0]) if len(axes) == 1 else np.zeros(3) for axes in own])
        given = key_times, np.array(stops, np.int64), turns.reshape(-1, 4), hinges, lifts, np.array(hops, float)
        native.compiled("sampled")(float(FPS), *given, frames, lift)
        self._solved[cached] = (times, frames, lift)
        return times.copy(), frames.copy(), lift.copy()


class Body:
    MARGIN = 0.01
    TOUCHING = 3
    PROBES = 1500

    def __init__(self, m, step=3, probes=1500):
        self.skeleton = m.skeleton
        self.probes = probes
        self._targets = {}
        self._obstacles = {}
        layers = [(la, thinned(la.cell, step)) for la in m.layers.values()]
        self.surface = None
        if any(getattr(la, "shapes", None) is not None for la, _ in layers):
            self.surface = Skinned.of(m.skeleton, layers)
            self.V, self.joints, self.weights = self.surface.V, self.surface.joints, self.surface.weights
            return
        self.V, self.joints, self.weights = (
            np.concatenate([getattr(la, name)[own] for la, own in layers]) for name in ("V", "joints", "weights")
        )
        self.V = self.V.astype(np.float64, copy=False)

    def obstacle(self, q, limbs):
        key = frozenset(limbs)
        if key not in self._obstacles:
            self._obstacles[key] = self._parts(key)
        fixed, moving = self._obstacles[key]
        matrices = skin_matrices(self.skeleton, world_matrices(self.skeleton, q))
        return Tree(fixed.posed(matrices)), moving

    def _parts(self, limbs):
        own = set().union(*(self.skeleton.limb(j) for j in limbs))
        outside = ~np.isin(self.joints[:, 0], list(own))
        turns = own.copy()
        for rider, kept in self.skeleton.keeps.items():
            way = _way(self.skeleton.parents, self.skeleton.parents[rider], kept)
            if any(j in turns for j, _ in way):
                turns.update(self.skeleton.below(rider))
        moving = (np.isin(self.joints, list(turns)) & (self.weights > 0)).any(axis=1)
        if self.surface is not None:
            for _, moves in self.surface.shaped:
                for rows, _ in moves:
                    moving[rows] = True
        still = np.flatnonzero(outside & ~moving)
        fixed = Skinned(self.skeleton, self.V[still], self.joints[still], self.weights[still])
        pick = np.flatnonzero(outside & moving)
        return fixed, self._subset(pick) if len(pick) else None

    def _subset(self, pick):
        if self.surface is not None:
            return self.surface.subset(self.skeleton, pick)
        return Skinned(self.skeleton, self.V[pick], self.joints[pick], self.weights[pick])

    def _target(self, joint):
        below = {*self.skeleton.below(joint)} - {joint, *self.skeleton.helpers(joint)}
        pick = np.flatnonzero(np.isin(self.joints[:, 0], list(below)))
        return self._subset(pick[:: max(1, len(pick) // self.probes)])

    def touches(self, q, joint, obstacle):
        if joint not in self._targets:
            self._targets[joint] = self._target(joint)
        fixed, moving = obstacle
        matrices = skin_matrices(self.skeleton, world_matrices(self.skeleton, q))
        P = self._targets[joint].posed(matrices)
        near = fixed.query(P, reach=self.MARGIN)[0] < self.MARGIN
        if moving is not None and len(P) and near.sum() < self.TOUCHING:
            Q = moving.posed(matrices)
            for axis, points in enumerate(P.T):
                x = Q[:, axis]
                Q = Q[(x >= points.min() - self.MARGIN) & (x <= points.max() + self.MARGIN)]
                if not len(Q):
                    return False
            near |= Tree(Q).query(P, reach=self.MARGIN)[0] < self.MARGIN
        return int(near.sum()) >= self.TOUCHING


def thinned(cell, step):
    begins = np.flatnonzero(np.r_[True, cell[1:] != cell[:-1]][: len(cell)])
    return (np.arange(len(cell)) - np.repeat(begins, np.diff(begins, append=len(cell)))) % step == 0


@functools.lru_cache(maxsize=4)
def _laid(own):
    body = own.it
    return points(body.V, body.joints, body.weights, body.surface.shaped if body.surface else ())


def points(V, joints, weights, shaped=()):
    held = weights != 0
    first = np.cumsum([0, *held.sum(axis=1)])
    return native.struct(
        "points",
        "Points",
        places=V,
        first=first,
        joints=joints[held],
        weights=weights[held],
        forms=forms.driven(shaped),
    )


def _tidy(value):
    value = round(float(value), DIGITS) + 0.0
    return int(value) if value.is_integer() else value


def rounded(values, digits=6):
    return [round(float(v), digits) + 0.0 for v in values]


def decompose(axes, q, limits=None):
    ends = np.array([(limits or {}).get(name, (-np.inf, np.inf)) for name in axes], float)
    given = np.array(list(axes.values()), float), ends, np.array(q, float).reshape(1, 4)
    found = np.empty(len(axes))
    native.compiled("jointed", "decomposed")(*given, found)
    needed = slice(int(len(axes) > 3 and found[0] == 0), None)
    return dict(zip([*axes][needed], found[needed].tolist()))


class Own:
    def __init__(self, it):
        self.it = it

    def __hash__(self):
        return id(self.it)

    def __eq__(self, other):
        return self.it is other.it


def world_matrices(skeleton, local_q, root_translation=(0.0, 0.0, 0.0)):
    q = np.ascontiguousarray(local_q, np.float64)
    root = np.ascontiguousarray(np.broadcast_to(root_translation, (*q.shape[:-2], 3)), np.float64)
    world = np.empty((*q.shape[:-1], 4, 4))
    native.compiled("jointed", "worlds")(figure(skeleton), q, root, world)
    return world


def moved(skeleton, world, local_q, joint):
    world, q = np.array(world, np.float64, order="C"), np.ascontiguousarray(local_q, np.float64)
    native.compiled("jointed", "moved")(figure(skeleton), joint, q, world)
    return world


def skin_matrices(skeleton, world):
    world = np.ascontiguousarray(world, np.float64)
    out = np.empty(world.shape)
    native.compiled("jointed", "unbound")(figure(skeleton), world, out)
    return out


def matrices(skeleton, spec):
    return skin_matrices(skeleton, world_matrices(skeleton, Motion(skeleton, []).solve(spec)))


def skin(V, joints, weights, matrices):
    given = (V, np.float64), (joints, np.int64), (weights, np.float64), (matrices[:, :3], np.float64)
    out = np.empty((len(V), 3))
    native.compiled("posed", "skinned")(*(np.ascontiguousarray(array, kind) for array, kind in given), out)
    return out


BLOCK = 8


def skinned(layer, matrices, points=slice(None)):
    return skin(forms.moved(layer, matrices, points), layer.joints[points], layer.weights[points], matrices)


def shapes(layers):
    start, out = 0, []
    for layer in layers:
        if getattr(layer, "shapes", None) is not None:
            out.append(
                (layer.drive, [Skinned._moves(layer.shapes[:, k, :3], start) for k in range(layer.shapes.shape[1])])
            )
        start += len(layer.V)
    return out


class Skinned:
    shaped = ()

    def __init__(self, skeleton, V, joints, weights):
        assert joints.max(initial=0) < len(skeleton.names), "a point hangs on a joint the skeleton lacks"
        self.V, self.joints, self.weights = V.astype(np.float64), joints, weights.astype(np.float64)
        homogeneous = np.concatenate([self.V, np.ones((len(V), 1))], axis=1)
        columns = joints[:, :, None].astype(np.int32) * 4 + np.arange(4, dtype=np.int32)
        values = self.weights[:, :, None] * homogeneous[:, None, :]
        carried = values != 0
        ends = np.cumsum(np.count_nonzero(carried, axis=(1, 2)))
        self.carried = np.append(0, ends).astype(np.int32), columns[carried], values[carried]

    @classmethod
    def of(cls, skeleton, picks):
        picks = list(picks)
        points = [la.V[own] for la, own in picks]
        parts = (np.concatenate([getattr(la, k)[own] for la, own in picks]) for k in ("joints", "weights"))
        out = cls(skeleton, np.concatenate(points), *parts)
        start = 0
        for (layer, own), P in zip(picks, points):
            if getattr(layer, "shapes", None) is not None and len(P):
                out._add_shapes(layer, own, start)
            start += len(P)
        return out

    def _add_shapes(self, layer, points, start):
        moves = [self._moves(layer.shapes[points, k, :3], start) for k in range(layer.shapes.shape[1])]
        if any(len(rows) for rows, _ in moves):
            self.shaped = (*self.shaped, (layer.drive, moves))

    @staticmethod
    def _moves(moves, start):
        own = np.flatnonzero(np.abs(moves).max(axis=1) > 0)
        return start + own, np.ascontiguousarray(moves[own], np.float64)

    @staticmethod
    def _selected(rows, chosen):
        if not len(rows):
            return rows, rows
        at = np.searchsorted(rows, chosen).clip(max=len(rows) - 1)
        found = np.flatnonzero(rows[at] == chosen)
        return found, at[found]

    def _indices(self, points):
        if isinstance(points, slice):
            return np.arange(*points.indices(len(self.V)))
        points = np.asarray(points)
        if points.dtype == bool:
            return np.flatnonzero(points)
        return points % len(self.V) if np.any(points < 0) else points

    def subset(self, skeleton, points):
        out = Skinned(skeleton, self.V[points], self.joints[points], self.weights[points])
        if not self.shaped:
            return out
        points = self._indices(points)
        for drive, moves in self.shaped:
            selected = []
            for rows, shifted in moves:
                own, at = self._selected(rows, points)
                selected.append((own, shifted[at]))
            if any(len(rows) for rows, _ in selected):
                out.shaped = (*out.shaped, (drive, selected))
        return out

    def _apply(self, P, stack, points=None):
        joints, weights = self.joints, self.weights
        if points is not None:
            joints, weights = joints[points], weights[points]
        columns = np.ascontiguousarray(joints, np.int32)
        frames = np.ascontiguousarray(stack[:, :, :3], np.float64)
        for drive, moves in self.shaped:
            shares = drive.of_matrices(stack)
            shares[np.abs(shares) <= 1e-9] = 0
            for share, (rows, moved) in zip(shares.T, moves):
                if not len(rows) or not share.any():
                    continue
                if points is not None:
                    rows, at = self._selected(rows, points)
                    if not len(rows):
                        continue
                    moved = moved[at]
                native.compiled("posed", "shifted")(
                    np.ascontiguousarray(rows, np.int64),
                    moved,
                    np.ascontiguousarray(share),
                    columns,
                    weights,
                    frames,
                    P,
                )

    def posed(self, matrices):
        return next(self.each(matrices[None]))

    def each(self, stack):
        posed, start = native.compiled("posed"), 0
        while start < len(stack):
            count = BLOCK if len(stack) - start >= BLOCK else 1
            matrices = stack[start : start + count, :, :3].transpose(1, 3, 0, 2)
            P = np.empty((count, len(self.V), 3))
            posed(*self.carried, np.ascontiguousarray(matrices, float).reshape(-1, 3), P)
            if self.shaped:
                self._apply(P, stack[start : start + count])
            yield from P
            start += count

    def skinned(self, some, matrices):
        P = skin(self.V[some], self.joints[some], self.weights[some], matrices)
        if not self.shaped:
            return P
        points = None if isinstance(some, slice) and some == slice(None) else self._indices(some)
        self._apply(P[None], matrices[None], points)
        return P

    def along(self, matrices, direction):
        return self.posed(matrices) @ np.asarray(direction, float)

    def lowest(self, matrices, direction):
        P = self.posed(matrices)
        return P[np.argmin(P @ np.asarray(direction, float))]


class Surface(Skinned):
    def __init__(self, m):
        layers = list(m.layers.values())
        V, joints, weights = (np.concatenate([getattr(la, a) for la in layers]) for a in ("V", "joints", "weights"))
        super().__init__(m.skeleton, V, joints, weights)
        self.cell = np.concatenate([la.cell for la in layers])
        starts = np.cumsum([0] + [len(la.V) for la in layers[:-1]])
        for la, start in zip(layers, starts):
            if getattr(la, "shapes", None) is not None:
                self._add_shapes(la, slice(None), start)
        self.faces = np.asfortranarray(np.concatenate([la.F.astype(np.int64) + s for la, s in zip(layers, starts)]))
        self.faces.flags.writeable = False
        self._bound = {}
        self._lock = threading.Lock()

    def __getstate__(self):
        return {name: value for name, value in vars(self).items() if name != "_lock"}

    def __setstate__(self, state):
        vars(self).update(state, _lock=threading.Lock())

    def bound(self, joints):
        with self._lock:
            found = self._bound.get(joints)
        if found is None:
            found = (self.weights * np.isin(self.joints, joints)).sum(axis=1) > 0.5
            with self._lock:
                self._bound[joints] = found
        return found


def eased(skeleton, q, joints=None):
    joints = np.array([*({s.of for s in skeleton.shares.values()} if joints is None else joints)], np.int64)
    native.compiled("jointed", "eased")(figure(skeleton), joints, q)
    return q


def _way(parents, a, b):
    ups, downs = [], []
    while a != b:
        if a > b:
            ups.append((a, True))
            a = parents[a]
        else:
            downs.append((b, False))
            b = parents[b]
    return ups + downs[::-1]


def turned(local_q, turn):
    if np.array_equal(turn, IDENTITY):
        return local_q
    out = np.array(local_q, float)
    out[0] = qmul(turn, out[0])
    return out
