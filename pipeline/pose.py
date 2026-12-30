import copy
import functools
import itertools
import math
import threading

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from . import fit, motionfile, native, props
from .paths import BODIES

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


def arc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    axis = np.cross(a, b)
    length = np.linalg.norm(axis)
    if length < 1e-12:
        return IDENTITY.copy()
    return quat(axis / length, np.degrees(np.arctan2(length, a @ b)))


def rows(skeleton, poses, more=0):
    out, column = np.zeros((len(poses), len(columns(skeleton)) + more)), columns(skeleton)
    for own, angles in zip(out, poses):
        for joint, rotations in angles.items():
            for rotation, degrees in rotations.items():
                own[column[joint, rotation]] = degrees
    return out


def _through(poses, times, k, first, last, t):
    p1, p2, t1, t2 = poses[k], poses[k + 1], times[k], times[k + 1]
    p0, t0 = (poses[k - 1], times[k - 1]) if k > first else (p1, 2 * t1 - t2)
    p3, t3 = (poses[k + 2], times[k + 2]) if k + 1 < last else (p2, 2 * t2 - t1)
    a1 = slerp(p0, p1, (t - t0) / (t1 - t0))
    a2 = slerp(p1, p2, (t - t1) / (t2 - t1))
    a3 = slerp(p2, p3, (t - t2) / (t3 - t2))
    b1 = slerp(a1, a2, (t - t0) / (t2 - t0))
    b2 = slerp(a2, a3, (t - t1) / (t3 - t1))
    return slerp(b1, b2, (t - t1) / (t2 - t1))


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
        arm_bones=[sk.bone(arm) for arm in arms],
        first_carrying=_first(carrying := [girdle(sk, rule, side) for side in sides]),
        carrying=_flat(carrying),
        first_lifted=_first(lifted),
        lifted=[(joint, name) for own in lifted for joint, name, _ in own],
        lifted_part=[part for own in lifted for *_, part in own],
        followers=list(sk.follows),
        follower_points=[point for _, point in sk.follows.values()],
        first_leading=_first(leading),
        leading=_flat(leading),
        eased=list(sk.eases),
        first_helper=_first(helpers := list(sk.eases.values())),
        helpers=_flat(helpers),
        helper_shares=[step / (len(own) + 1) for own in helpers for step in range(1, len(own) + 1)],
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

    def _compose(self, joint, angles):
        q = fit.IDENTITY
        for name, axis in self.skeleton.axes[joint].items():
            if angles.get(name):
                q = fit.multiply(q, quat(axis, angles[name]).tolist())
        return q

    def _hang(self, q, joints):
        sk = self.skeleton
        down = np.array([0.0, -1.0, 0.0])
        world = world_matrices(sk, q)
        limbs = [j for joint in joints for j in (joint, int(sk.mirror[joint]))]
        blocked = self.body.obstacle(eased(sk, q.copy()), limbs) if self.body else None
        for joint in joints:
            twin = int(sk.mirror[joint])
            bone = sk.positions[sk.child(joint)] - sk.positions[joint]
            from_world = qconj(mat_quat(world[sk.parents[joint], :3, :3]))
            given = q[joint].copy()
            out = (world[joint, :3, 3] - world[twin, :3, 3]) * [1.0, 0.0, 1.0]

            def swung(tilt, given=given, bone=bone, from_world=from_world, out=out):
                t = np.radians(tilt)
                direction = np.cos(t) * down + np.sin(t) * out / max(np.linalg.norm(out), 1e-9)
                return qmul(arc(bone, qrotate(from_world, direction)), given)

            def touches(tilt, joint=joint):
                trial = q.copy()
                trial[joint] = swung(tilt)
                return self.body.touches(eased(sk, trial), joint, blocked)

            tilt = 0.0
            if blocked is not None and twin != joint:
                steps = np.arange(90.0, -1.0, -3.0)
                hit = next((k for k, a in enumerate(steps) if touches(a)), None)
                if hit:
                    inside, tilt = steps[hit], steps[hit - 1]
                    for _ in range(5):
                        middle = (inside + tilt) / 2
                        inside, tilt = (middle, tilt) if touches(middle) else (inside, middle)
            q[joint] = swung(tilt)

    def _given(self, spec, label):
        sk = self.skeleton
        angles = self.angles(spec, label)
        q = np.empty((len(sk.names), 4))
        native.compiled("jointed", "composed")(figure(sk), rows(sk, [angles]), q)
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
        frames = np.empty((len(times), len(self.skeleton.names), 4))
        lift = np.empty(len(times))
        for f, t in enumerate(times):
            run = int(np.clip(np.searchsorted(key_times[stops], t, side="right") - 1, 0, len(stops) - 2))
            a, b = stops[run], stops[run + 1]
            s = np.clip((t - key_times[a]) / (key_times[b] - key_times[a]), 0, 1)
            u = ease(s)
            if b == a + 1:
                k, v = a, u
                frames[f] = slerp(poses[k][0], poses[k + 1][0], u)
            else:
                clock = key_times[a] + u * (key_times[b] - key_times[a])
                k = a + int(np.clip(np.searchsorted(key_times[a : b + 1], clock, side="right") - 1, 0, b - a - 1))
                v = (clock - key_times[k]) / (key_times[k + 1] - key_times[k])
                frames[f] = _through([p for p, _ in poses], key_times, k, a, b, clock)
            s = np.clip((t - key_times[k]) / (key_times[k + 1] - key_times[k]), 0, 1)
            lift[f] = (1 - v) * poses[k][1] + v * poses[k + 1][1] + hops[k + 1] * 4 * s * (1 - s)
        self._solved[cached] = (times, frames, lift)
        return times.copy(), frames.copy(), lift.copy()


class Body:
    MARGIN = 0.01
    TOUCHING = 3

    def __init__(self, m, step=3, probes=1500):
        self.skeleton = m.skeleton
        layers = list(m.layers.values())
        self.V = np.concatenate([la.V[::step] for la in layers]).astype(np.float64)
        self.joints = np.concatenate([la.joints[::step] for la in layers])
        self.weights = np.concatenate([la.weights[::step] for la in layers])
        self.probes = probes

    def _posed(self, q, pick):
        matrices = skin_matrices(self.skeleton, world_matrices(self.skeleton, q))
        return skin(self.V[pick], self.joints[pick], self.weights[pick], matrices)

    def obstacle(self, q, limbs):
        own = set().union(*(self.skeleton.limb(j) for j in limbs))
        return cKDTree(self._posed(q, ~np.isin(self.joints[:, 0], list(own))))

    def touches(self, q, joint, obstacle):
        below = {*self.skeleton.below(joint)} - {joint, *self.skeleton.helpers(joint)}
        pick = np.flatnonzero(np.isin(self.joints[:, 0], list(below)))
        pick = pick[:: max(1, len(pick) // self.probes)]
        near = obstacle.query(self._posed(q, pick), distance_upper_bound=self.MARGIN)[0]
        return int((near < self.MARGIN).sum()) >= self.TOUCHING


def _tidy(value):
    value = round(float(value), DIGITS) + 0.0
    return int(value) if value.is_integer() else value


def rounded(values):
    return [round(float(v), 6) + 0.0 for v in values]


def decompose(axes, q, limits=None):
    plain = tuple(tuple(map(float, axis)) for axis in axes.values())
    ends = tuple(tuple(map(float, (limits or {}).get(name, (-np.inf, np.inf)))) for name in axes)
    names, theta = list(axes), _decomposed(plain, tuple(map(float, q)), ends)
    return dict(zip(names[len(names) - len(theta) :], theta))


ROUNDED = 1e-6
LEAST = math.degrees(ROUNDED)


def _near(angle, low, high):
    angle = (angle + 180.0) % 360.0 - 180.0
    return angle + 360.0 if angle < low and angle + 360.0 <= high + LEAST else angle


@functools.lru_cache(maxsize=4096)
def _decomposed(axes, q, ends):
    size, found = fit.norm(q), []
    q = tuple(v / size for v in q)
    least = fit.least(axes, q) if len(axes) == 2 else 0.0
    for used in (3, 4) if len(axes) > 3 else (len(axes),):
        for seed in itertools.product((0.0, -90.0, 90.0), repeat=used):
            theta = [_near(angle, *end) for angle, end in zip(fit.angles(axes[-used:], q, seed), ends[-used:])]
            error = fit.norm(fit.off(axes[-used:], q, theta))
            if error < ROUNDED and all(lo - LEAST <= v <= hi + LEAST for v, (lo, hi) in zip(theta, ends[-used:])):
                return theta
            if not found and least > 2 * ROUNDED and error < least + ROUNDED / 2:
                return theta
            found.append((error, theta))
    least = min(error for error, _ in found)
    return next(theta for error, theta in found if error < least + ROUNDED)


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


SKINNED = 10_000


def matrices(skeleton, spec):
    return skin_matrices(skeleton, world_matrices(skeleton, Motion(skeleton, []).solve(spec)))


def skin(V, joints, weights, matrices):
    out, rows = np.zeros((len(V), 3)), matrices[:, :3]
    if in_rust := native.compiled("posed", "skinned"):
        given = (V, np.float64), (joints, np.int64), (weights, np.float64), (rows, np.float64)
        in_rust(*(np.ascontiguousarray(array, kind) for array, kind in given), out)
        return out
    for start in range(0, len(V), SKINNED):
        some = slice(start, start + SKINNED)
        homogeneous = np.concatenate([V[some], np.ones((len(V[some]), 1))], axis=1)
        for k in range(joints.shape[1]):
            out[some] += weights[some, k : k + 1] * np.einsum("nij,nj->ni", rows[joints[some, k]], homogeneous)
    return out


BLOCK = 8


def skinned(layer, matrices, points=slice(None)):
    return skin(layer.V[points].astype(np.float64), layer.joints[points], layer.weights[points], matrices)


class Skinned:
    def __init__(self, skeleton, V, joints, weights):
        self.V, self.joints, self.weights = V.astype(np.float64), joints, weights.astype(np.float64)
        n, k = joints.shape
        homogeneous = np.concatenate([self.V, np.ones((n, 1))], axis=1)
        columns = joints[:, :, None].astype(np.int64) * 4 + np.arange(4)
        values = self.weights[:, :, None] * homogeneous[:, None, :]
        shape = (n, 4 * len(skeleton.names))
        self.blend = sparse.csr_matrix((values.ravel(), columns.ravel(), np.arange(n + 1) * 4 * k), shape=shape)
        self.blend.eliminate_zeros()

    def posed(self, matrices):
        return next(self.each(matrices[None]))

    def each(self, stack):
        blend, start = self.blend, 0
        compiled = native.compiled("posed") if blend.indices.dtype == np.int32 else None
        while start < len(stack):
            count = min(BLOCK, len(stack) - start)
            if compiled and count < BLOCK:
                count = 1
            matrices = stack[start : start + count, :, :3].transpose(1, 3, 0, 2).reshape(-1, 3 * count)
            if compiled:
                P = np.empty((count, len(self.V), 3))
                compiled(blend.indptr, blend.indices, blend.data, matrices.reshape(-1, 3), P)
                yield from P
            else:
                P = blend @ matrices
                yield from (P[:, 3 * f : 3 * f + 3] for f in range(count))
            start += count

    def skinned(self, some, matrices):
        return skin(self.V[some], self.joints[some], self.weights[some], matrices)

    def along(self, matrices, direction):
        return self.blend @ (np.asarray(direction, float) @ matrices[:, :3]).ravel()

    def lowest(self, matrices, direction):
        reach = self.along(matrices, direction)
        P = self.skinned(np.flatnonzero(reach <= reach.min() + 1e-9), matrices)
        return P[np.argmin(P @ direction)]


class Surface(Skinned):
    def __init__(self, m):
        layers = list(m.layers.values())
        V, joints, weights = (np.concatenate([getattr(la, a) for la in layers]) for a in ("V", "joints", "weights"))
        super().__init__(m.skeleton, V, joints, weights)
        self.cell = np.concatenate([la.cell for la in layers])
        starts = np.cumsum([0] + [len(la.V) for la in layers[:-1]])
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
    joints = np.array([*(skeleton.eases if joints is None else joints)], np.int64)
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
