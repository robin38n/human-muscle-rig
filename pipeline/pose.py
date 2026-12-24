"""Poses and clips from rig/motion/ (motionfile.py): anatomical angles -> joint rotations -> skinned positions.

Quaternions are (x, y, z, w). The named rotations of a joint compose in the order joints.yaml lists
them, the first being the outermost.
"""

import copy
import functools
import itertools
import math
import threading

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from . import fit, motionfile, props
from .paths import BODIES

FPS = 30
IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])
DIGITS = 4  # decimals of the angles the pipeline works out for a resolved pose (hanging limbs)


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
    """The share of the way gone when the share `s` of the time is: slow at both ends."""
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
    """Quaternion of a rotation matrix."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], 4 * w * w]) / (4 * w)
    i = int(np.argmax(np.diag(R)))  # a half turn: take the axis from the largest diagonal entry
    j, k = (i + 1) % 3, (i + 2) % 3
    r = np.sqrt(max(0.0, 1 + R[i, i] - R[j, j] - R[k, k]))
    out = np.zeros(4)
    out[i], out[j], out[k], out[3] = r / 2, (R[j, i] + R[i, j]) / (2 * r), (R[k, i] + R[i, k]) / (2 * r), 0.0
    return out


def arc(a, b):
    """Rotation that turns direction a into direction b by the shortest way."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    axis = np.cross(a, b)
    length = np.linalg.norm(axis)
    if length < 1e-12:
        return IDENTITY.copy()
    return quat(axis / length, np.degrees(np.arctan2(length, a @ b)))


def _through(poses, times, k, first, last, t):
    """Rotations (J, 4) at time t between keys k and k + 1 on the Catmull-Rom curve through the keys first..last.

    Barry and Goldman's form, with slerps in place of straight lines, so that it holds for rotations. Beyond the
    first and the last key the curve sees a key with the same pose, mirrored in time.
    """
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
    """{joint: {rotation: degrees for a degree of the shoulder rhythm}} of the rule (drivers in joints.yaml)."""
    out = {}
    for target, part in rule["split"].items():
        joint, _, name = target.partition(".")
        out.setdefault(joint, {})[name] = part
    return out


def brought(skeleton):
    """[(joint, rotation, joint, rotation, share)]: rotations of driven joints that another of the same side brings with
    it (`with` under `drivers` in joints.yaml), so many degrees for each of its degrees."""
    out = []
    for target, sources in (skeleton.config or {}).get("drivers", {}).get("with", {}).items():
        joint, _, name = target.partition(".")
        for source, share in sources.items():
            other, _, by = source.partition(".")
            out += [(joint + side, name, other + side, by, share) for side in ("_r", "_l")]
    return out


@functools.lru_cache(maxsize=8)
def _brought(own):
    """`brought` of a skeleton, asked for in every pose."""
    return brought(own.it)


def girdle(skeleton, rule, side):
    """Indices of the joints between the trunk and an upper arm, from the trunk outwards: from the first on that the
    shoulder rhythm turns."""
    turned, chain = {skeleton.index(joint + side) for joint in split(rule)}, []
    joint = skeleton.parents[skeleton.index(rule["arm"] + side)]
    while turned:
        chain.append(joint)
        turned.discard(joint)
        joint = skeleton.parents[joint]
    return chain[::-1]


def rhythm(rule, bone, direction):
    """Degrees by which the shoulder rhythm (`rule`, drivers in joints.yaml) turns the blade up under an arm that points
    along `bone` in the rest pose and along `direction` (..., 3) now; below 0 it turns down, for an arm behind."""

    def share(degrees):
        return np.clip((degrees - rule["from"]) * rule["share"], 0, rule["limit"])

    lifted = np.degrees(np.arccos(np.clip(direction @ bone, -1, 1)))
    behind = np.degrees(np.arcsin(np.clip(-direction[..., 2], 0, 1)))  # behind the plane of the shoulders
    return share(lifted) - 2 * share(behind)  # once to cancel the lift, once to turn the blade down


@functools.lru_cache(maxsize=8)
def _shoulders(own):
    """What the shoulder rhythm turns on a skeleton, per side: [(its rule, the arm, the direction of its bone at rest,
    [(joint of the girdle, its name, degrees of each rotation for a degree)], the joints between trunk and arm)]."""
    sk, out = own.it, []
    rule = sk.config.get("drivers", {}).get("shoulder_rhythm")
    for side in ("_r", "_l") if rule else ():
        arm = sk.index(rule["arm"] + side)
        bone = sk.positions[sk.child(arm)] - sk.positions[arm]
        bone /= np.linalg.norm(bone)
        turned = [(sk.index(joint + side), joint + side, parts) for joint, parts in split(rule).items()]
        out.append((rule, arm, bone, turned, girdle(sk, rule, side)))
    return out


class Motion:
    """Poses, clips and equipment setups for one skeleton.

    path: a motion file or a folder of them, what `load` made of one, or a list of such; a name in a later one replaces
    the same name in those before it (files of one folder may use a name once). Default: the examples. All of them are
    written on the skeleton's body (`carry.motion` makes one of another body's).
    """

    def __init__(self, skeleton, path=None, body=None, anchors=None):
        self.skeleton = skeleton
        self.body = body  # with a body, hanging limbs rest against it instead of passing through
        self.anchors = anchors or {}  # {name: anchors.Anchor}: what the holds of poses and clips may name
        data = {section: {} for section in motionfile.SECTIONS}
        path = motionfile.examples(skeleton.body) if path is None else path
        for part in path if isinstance(path, (list, tuple)) else [path]:
            part = motionfile.short_form(part) if isinstance(part, dict) else motionfile.load(part)
            if (on := part.get("body", BODIES[0])) != skeleton.body:
                raise ValueError(f"a motion file of the {on} body on the {skeleton.body} one: carry it first (ADR 43)")
            for section in motionfile.SECTIONS:
                data[section].update(part.get(section, {}))
        self.written = data["poses"]  # as the files write them, before `base` is filled in
        self.poses = {name: motionfile.based(data["poses"], name) for name in data["poses"]}
        self.clips = data["clips"]
        self.setups = props.load(data["setups"])
        self.own_anchors = data["anchors"]  # as the files write them; their places join `anchors` (ADR 28)
        if self.own_anchors:
            from . import anchors as places  # it needs this module

            if taken := sorted(set(places.parse(skeleton, self.own_anchors)) & set(self.anchors)):
                raise ValueError(
                    f"anchor {taken[0]!r} is the rig's: an anchor of a motion file needs a name of its own"
                )
            self.anchors = {**self.anchors, **places.parse(skeleton, self.own_anchors)}
        self._solved = {}

    @property
    def mark(self):
        """What a motion file of this skeleton's body says of it (`body`): nothing for the male one."""
        return {} if self.skeleton.body == BODIES[0] else {"body": self.skeleton.body}

    @property
    def public(self):
        """Names of the poses that ship in the metadata; the others are keys of clips or bases."""
        return [name for name, spec in self.poses.items() if spec.get("public")]

    @classmethod
    def of(cls, m):
        """The poses and clips of the project for a built model."""
        from . import anchors  # it needs this module

        return cls(m.skeleton, body=Body(m), anchors=anchors.load(m.skeleton))

    def only(self, poses=(), clips=()):
        """The same motion with only these poses and clips and the poses that the clips' keys name. Their entries are
        the same, so what either has solved holds for both."""
        keyed = {key[1] for name in clips for key in self.clips[name]["keys"]}
        kept = {name: spec for name, spec in self.poses.items() if name in {*poses, *keyed}}
        return self._with(kept, {name: spec for name, spec in self.clips.items() if name in set(clips)}, self._solved)

    def replaced(self, poses=None, clips=None):
        """The same motion with these poses ({name: entry}, without `base`) and clips in place of those of the same
        names or beside them, solved anew."""
        out = self._with({**self.poses, **(poses or {})}, {**self.clips, **(clips or {})}, {})
        out.written = {**self.written, **(poses or {})}
        return out

    def _with(self, poses, clips, solved):
        out = copy.copy(self)
        out.poses, out.clips, out._solved = poses, clips, solved
        return out

    def resolved(self, name):
        """A pose as an entry of a motion file (short form) that needs nothing else: no `base`, every joint by its own
        name (chains and twins spelled out, in the order of the skeleton) and, in place of `hang`, the angles the
        pipeline found for the hanging limbs. `Rig.solve` in viewer/src/engine/rig.ts takes it as it is and gives the
        same rotations."""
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
        """{joint: {rotation name: degrees}} as written in a pose, with chains and twins spelled out."""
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
        """The rotation (x, y, z, w) that a joint's named angles give."""
        q = fit.IDENTITY
        for name, axis in self.skeleton.axes[joint].items():
            if angles.get(name):
                q = fit.multiply(q, quat(axis, angles[name]).tolist())
        return q

    def _shoulder_rhythm(self, angles, q):
        """Turn the shoulder girdle with a raised arm: up, or down for an arm behind the trunk.

        The arm keeps the direction it was given, whatever the joints between it and the trunk do.
        """
        for rule, arm, bone, turned, between in _shoulders(Own(self.skeleton)):
            turn = float(rhythm(rule, bone, qrotate(q[arm], bone)))
            for joint, name_of, parts in turned:
                driven = dict(angles.get(name_of, {}))
                for name, part in parts.items():
                    driven[name] = driven.get(name, 0.0) + turn * part
                q[joint] = self._compose(name_of, driven)
            carried = IDENTITY
            for joint in between:
                carried = qmul(carried, q[joint])
            q[arm] = qmul(qconj(carried), q[arm])

    def _follow(self, q):
        """Turn the joints that only follow another one: by the shortest way to the point they keep pointing at."""
        sk = self.skeleton
        for joint, (leader, point) in sk.follows.items():
            moved, above = point, leader
            while above != sk.parents[joint]:
                if above < 0:
                    raise ValueError(f"{sk.names[joint]} can only follow a joint below its own parent")
                moved = qrotate(q[above], moved - sk.positions[above]) + sk.positions[above]
                above = sk.parents[above]
            q[joint] = arc(point - sk.positions[joint], moved - sk.positions[joint])

    def _hang(self, q, joints):
        """Let limbs hang: straight down from their joint, swung out just far enough to clear the body.

        The rotations the pose gives such a joint apply on top (a twist, for instance).
        """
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
            out = (world[joint, :3, 3] - world[twin, :3, 3]) * [1.0, 0.0, 1.0]  # away from the body, level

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
                steps = np.arange(90.0, -1.0, -3.0)  # from well clear of the body inwards
                hit = next((k for k, a in enumerate(steps) if touches(a)), None)
                if hit:
                    inside, tilt = steps[hit], steps[hit - 1]
                    for _ in range(5):
                        middle = (inside + tilt) / 2
                        inside, tilt = (middle, tilt) if touches(middle) else (inside, middle)
            q[joint] = swung(tilt)

    def _given(self, spec, label):
        """Named angles of a pose, the joint rotations they give with the hanging limbs let down, and those joints."""
        sk = self.skeleton
        angles = self.angles(spec, label)
        q = np.array([self._compose(joint, angles.get(joint, {})) for joint in sk.names])
        hung = [sk.index(j) for target in spec.get("hang", ()) for j in sk.joints(target)]
        if hung:
            self._hang(q, hung)
        return angles, q, hung

    def solve(self, spec, label="pose"):
        """Local joint rotations (J, 4) of a pose given as in rig/motion/, with everything the sampler adds."""
        angles, q, _ = self._given(spec, label)
        return self.driven(angles, q)

    def driven(self, angles, q):
        """The rotations `q` that the named `angles` give, with those of the joints that other joints drive."""
        angles = {joint: dict(rotations) for joint, rotations in angles.items()}
        for joint, name, other, by, share in _brought(Own(self.skeleton)):
            own = angles.setdefault(joint, {})
            own[name] = own.get(name, 0.0) + share * angles.get(other, {}).get(by, 0.0)
            q[self.skeleton.index(joint)] = self._compose(joint, own)
        self._shoulder_rhythm(angles, q)
        self._follow(q)
        return eased(self.skeleton, q)

    def local(self, pose_name):
        """Local joint rotations (J, 4) of a pose and the height at which its lowest point rests."""
        if pose_name not in self._solved:
            spec = self.poses[pose_name]
            self._solved[pose_name] = (self.solve(spec, f"pose {pose_name}"), float(spec.get("lift", 0.0)))
        q, lift = self._solved[pose_name]
        return q.copy(), lift

    def sample(self, clip_name):
        """Baked clip: times (F,), local rotations (F, J, 4), lift (F,).

        From key to key every joint is slerped with an ease in and out, so the motion stops at each key. A key
        written with {pass: true} does not stop it: from the key before it that stops to the next that stops, the
        keys share one ease, and the joints follow a smooth curve through them (Catmull-Rom, built from slerps).
        The figure is in a passed key's pose where that shared, eased clock shows the key's time.
        """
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
            # a hop is a throw: a parabola in time
            s = np.clip((t - key_times[k]) / (key_times[k + 1] - key_times[k]), 0, 1)
            lift[f] = (1 - v) * poses[k][1] + v * poses[k + 1][1] + hops[k + 1] * 4 * s * (1 - s)
        self._solved[cached] = (times, frames, lift)
        return times.copy(), frames.copy(), lift.copy()


class Body:
    """Surface points of a model, for the one contact rule of the poses: what hangs rests against the body."""

    MARGIN = 0.01  # metres a hanging limb keeps from the rest of the body
    TOUCHING = 3  # points that have to come closer than that before it counts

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
        """The posed body without the given limbs, ready for distance queries."""
        own = set().union(*(self.skeleton.limb(j) for j in limbs))
        return cKDTree(self._posed(q, ~np.isin(self.joints[:, 0], list(own))))

    def touches(self, q, joint, obstacle):
        """Whether what hangs below a joint (the forearm and hand of an arm) comes too close to the obstacle."""
        below = {*self.skeleton.below(joint)} - {joint, *self.skeleton.helpers(joint)}
        pick = np.flatnonzero(np.isin(self.joints[:, 0], list(below)))
        pick = pick[:: max(1, len(pick) // self.probes)]
        near = obstacle.query(self._posed(q, pick), distance_upper_bound=self.MARGIN)[0]
        return int((near < self.MARGIN).sum()) >= self.TOUCHING


def _tidy(value):
    value = round(float(value), DIGITS) + 0.0  # + 0.0: no -0.0
    return int(value) if value.is_integer() else value


def rounded(values):
    """Values as the files hold a point or a direction: to six decimals, a micrometre, and without -0.0."""
    return [round(float(v), 6) + 0.0 for v in values]


def decompose(axes, q, limits=None):
    """Named angles in degrees whose rotations, composed in order, give the rotation q: the exact solution nearest to
    the rest pose that a fit from there or from a coarse grid finds, one within `limits` ({name: (low, high)}) before
    any other, else the closest found.

    axes: {name: unit axis}, the first outermost. With four rotations for three degrees of freedom (the upper arm's
    `horizontal`) the first is left out, at 0, where the other three give q, as `Rig.decompose` in the viewer reads an
    arm.
    """
    plain = tuple(tuple(map(float, axis)) for axis in axes.values())
    ends = tuple(tuple(map(float, (limits or {}).get(name, (-np.inf, np.inf)))) for name in axes)
    names, theta = list(axes), _decomposed(plain, tuple(map(float, q)), ends)
    return dict(zip(names[len(names) - len(theta) :], theta))  # a rotation left out stays 0


ROUNDED = 1e-6  # of a unit quaternion: solutions this alike differ by the seven decimals that files give a rotation
LEAST = math.degrees(ROUNDED)  # so far past its end an angle is still at it


def _near(angle, low, high):
    """An angle between -180 and 180 degrees; at an end at 180 it is 180, not -180."""
    angle = (angle + 180.0) % 360.0 - 180.0
    return angle + 360.0 if angle < low and angle + 360.0 <= high + LEAST else angle


@functools.lru_cache(maxsize=4096)  # a limb that reaches is read anew where it is solved together with the root
def _decomposed(axes, q, ends):
    size, found = fit.norm(q), []
    q = tuple(v / size for v in q)
    for used in (3, 4) if len(axes) > 3 else (len(axes),):
        for seed in itertools.product((0.0, -90.0, 90.0), repeat=used):
            theta = [_near(angle, *end) for angle, end in zip(fit.angles(axes[-used:], q, seed), ends[-used:])]
            error = fit.norm(fit.off(axes[-used:], q, theta))
            if error < ROUNDED and all(lo - LEAST <= v <= hi + LEAST for v, (lo, hi) in zip(theta, ends[-used:])):
                return theta
            found.append((error, theta))
    least = min(error for error, _ in found)
    return next(theta for error, theta in found if error < least + ROUNDED)  # the first: from nearest to the rest pose


class Own:
    """An object as the key of a cache: itself, whatever it holds."""

    def __init__(self, it):
        self.it = it

    def __hash__(self):
        return id(self.it)

    def __eq__(self, other):
        return self.it is other.it


@functools.lru_cache(maxsize=8)
def _tree(own):
    """Of a skeleton: the offsets of its joints, the joints by how far they hang from the root, those of each step with
    their parents, and the inverse bind matrices."""
    skeleton = own.it
    depth = []
    for parent in skeleton.parents:  # parents come before their children
        depth.append(0 if parent < 0 else depth[parent] + 1)
    steps = [np.flatnonzero(np.array(depth) == d) for d in range(1, max(depth) + 1)]
    inverse_bind = np.tile(np.eye(4), (len(skeleton.names), 1, 1))
    inverse_bind[:, :3, 3] = -skeleton.positions
    return skeleton.offsets, [(js, np.array(skeleton.parents)[js]) for js in steps], inverse_bind


def world_matrices(skeleton, local_q, root_translation=(0.0, 0.0, 0.0)):
    """Joint world matrices (..., J, 4, 4) for local rotations (..., J, 4) and the root translations (..., 3) that go
    with them; joints keep their rest offsets."""
    offsets, steps, _ = _tree(Own(skeleton))
    R = qmat(local_q)
    local = np.zeros((*R.shape[:-2], 4, 4))
    local[..., :3, :3], local[..., :3, 3], local[..., 3, 3] = R, offsets, 1.0
    local[..., 0, :3, 3] = offsets[0] + np.asarray(root_translation)
    world = local.copy()
    for joints, parents in steps:
        world[..., joints, :, :] = world[..., parents, :, :] @ local[..., joints, :, :]
    return world


@functools.lru_cache(maxsize=64)
def _below(own, joint):
    """Of the joints from `joint` down: all in the order of their steps, and per step where it lies among them, its
    joints and their parents."""
    below = own.it.below(joint)
    steps = [(np.array([joint]), np.array([own.it.parents[joint]]))]
    steps += [(js[np.isin(ps, below)], ps[np.isin(ps, below)]) for js, ps in _tree(own)[1]]
    steps = [(js, ps) for js, ps in steps if len(js)]
    ends = np.cumsum([0, *(len(js) for js, _ in steps)])
    return np.concatenate([js for js, _ in steps]), [(slice(a, b), *s) for a, b, s in zip(ends, ends[1:], steps)]


def moved(skeleton, world, local_q, joint):
    """`world_matrices` of the local rotations (J, 4), from those of a pose that differs only at `joint` and below."""
    own = Own(skeleton)
    joints, steps = _below(own, joint)
    local = np.zeros((len(joints), 4, 4))
    local[:, :3, :3], local[:, :3, 3], local[:, 3, 3] = qmat(local_q[joints]), _tree(own)[0][joints], 1.0
    world = world.copy()
    for at, js, parents in steps:
        world[js] = world[parents] @ local[at]
    return world


def skin_matrices(skeleton, world):
    """World matrix times inverse bind matrix for every joint."""
    return world @ _tree(Own(skeleton))[2]


SKINNED = 10_000  # vertices skinned at once: what they gather of the matrices stays in the cache


def skin(V, joints, weights, matrices):
    """Linear blend skinning: positions (n, 3) with (n, k) joint indices and weights."""
    out, rows = np.zeros((len(V), 3)), matrices[:, :3]
    for start in range(0, len(V), SKINNED):
        some = slice(start, start + SKINNED)
        homogeneous = np.concatenate([V[some], np.ones((len(V[some]), 1))], axis=1)
        for k in range(joints.shape[1]):
            out[some] += weights[some, k : k + 1] * np.einsum("nij,nj->ni", rows[joints[some, k]], homogeneous)
    return out


BLOCK = 8  # frames posed in one product: enough to share its cost, few enough to stay in the cache


def morph_weights(rules, matrices):
    """How much of each morph of a layer a pose takes, by its rule (model.Morph) and skin matrices (..., J, 4, 4):
    (..., morphs)."""
    out = []
    for joint, other, row, column in rules:
        a, b = matrices[..., other, :3, row], matrices[..., joint, :3, column]
        out.append((a * b).sum(axis=-1) - (row == column))
    return np.stack(out, axis=-1)


def clip_weights(skeleton, clip, morphs):
    """How much every frame of a sampled clip takes of each of these morphs: (frames, morphs)."""
    world = world_matrices(skeleton, clip["rotations"], clip["root_translation"])
    return morph_weights([morph.rule for morph in morphs], skin_matrices(skeleton, world))


def morphed(layer, matrices):
    """(positions, normals) of a layer at rest with what its morphs add in a pose of skin matrices (J, 4, 4)."""
    V, N = layer.V.astype(np.float64), layer.N.astype(np.float64)
    if layer.morphs:
        for morph, much in zip(layer.morphs, morph_weights([morph.rule for morph in layer.morphs], matrices)):
            V[morph.points] += much * morph.moves
            N[morph.points] += much * morph.turns
    return V, N


def skinned(layer, matrices, points=slice(None)):
    """Positions of a layer's points, or some of them, for skin matrices (J, 4, 4)."""
    return skin(morphed(layer, matrices)[0][points], layer.joints[points], layer.weights[points], matrices)


class Skinned:
    """Vertices that move with joints of a skeleton (`joints` and `weights`, (n, k) each), set up to be posed in many
    frames: as one sparse product (`blend`), their weighted rest positions times the stacked skin matrices; and as
    another (`gains`) what they go at rest by `morphs` (model.Morph)."""

    def __init__(self, skeleton, V, joints, weights, morphs=()):
        self.V, self.joints, self.weights = V.astype(np.float64), joints, weights.astype(np.float64)
        n, k = joints.shape
        homogeneous = np.concatenate([self.V, np.ones((n, 1))], axis=1)
        columns = joints[:, :, None].astype(np.int64) * 4 + np.arange(4)
        values = self.weights[:, :, None] * homogeneous[:, None, :]
        shape = (n, 4 * len(skeleton.names))
        self.blend = sparse.csr_matrix((values.ravel(), columns.ravel(), np.arange(n + 1) * 4 * k), shape=shape)
        self.blend.eliminate_zeros()
        self.rules, self.gains = [morph.rule for morph in morphs], None
        if morphs:
            rows, columns, values, width = [], [], [], 3 * len(skeleton.names)
            for number, morph in enumerate(morphs):
                rows.append(np.repeat(morph.points.astype(np.int64), 3 * k))
                joint = joints[morph.points].astype(np.int64)
                columns.append((joint[:, :, None] * 3 + np.arange(3) + number * width).ravel())
                values.append((self.weights[morph.points][:, :, None] * morph.moves[:, None, :]).ravel())
            at = np.concatenate(rows), np.concatenate(columns)
            self.gains = sparse.csr_matrix((np.concatenate(values), at), shape=(n, width * len(morphs)))

    def posed(self, matrices):
        """Positions (n, 3) for skin matrices (J, 4, 4)."""
        return next(self.each(matrices[None]))

    def each(self, stack):
        """Positions (n, 3) in each frame of skin matrices (F, J, 4, 4), one after the other."""
        for k in range(0, len(stack), BLOCK):
            block = stack[k : k + BLOCK]
            P = self.blend @ block[:, :, :3].transpose(1, 3, 0, 2).reshape(-1, 3 * len(block))
            if self.gains is not None:
                much = morph_weights(self.rules, block)
                turned = np.einsum("fk,fjab->kjbfa", much, block[:, :, :3, :3])
                P = P + self.gains @ turned.reshape(-1, 3 * len(block))
            for f in range(len(block)):
                yield P[:, 3 * f : 3 * f + 3]

    def skinned(self, some, matrices):
        """Positions of some of the vertices for skin matrices (J, 4, 4), each summed by itself (`skin`)."""
        return skin(self.V[some], self.joints[some], self.weights[some], matrices)

    def along(self, matrices, direction):
        """How far (n,) each vertex reaches along `direction` for skin matrices (J, 4, 4)."""
        return self.blend @ (np.asarray(direction, float) @ matrices[:, :3]).ravel()

    def lowest(self, matrices, direction):
        """Position of the vertex that reaches least far along `direction`, the first of those that do."""
        reach = self.along(matrices, direction)
        P = self.skinned(np.flatnonzero(reach <= reach.min() + 1e-9), matrices)
        return P[np.argmin(P @ direction)]


class Surface(Skinned):
    """Every vertex of a model, its layers in their order: a sample of every third saw 3 mm of a muscle that stood 9 mm
    into a wall."""

    def __init__(self, m):
        layers = list(m.layers.values())
        V, joints, weights = (np.concatenate([getattr(la, a) for la in layers]) for a in ("V", "joints", "weights"))
        super().__init__(m.skeleton, V, joints, weights)
        self.cell = np.concatenate([la.cell for la in layers])
        starts = np.cumsum([0] + [len(la.V) for la in layers[:-1]])
        # column by column, as the faces are read; the same in every frame, which who looks at many can go by (gpu.py)
        self.faces = np.asfortranarray(np.concatenate([la.F.astype(np.int64) + s for la, s in zip(layers, starts)]))
        self.faces.flags.writeable = False
        self._bound = {}
        self._lock = threading.Lock()

    def __getstate__(self):  # for a worker process: a lock stays where it is
        return {name: value for name, value in vars(self).items() if name != "_lock"}

    def __setstate__(self, state):
        vars(self).update(state, _lock=threading.Lock())

    def bound(self, joints):
        """Which vertices follow the joints (a tuple) with more than half their weight: an anchor's region, worked
        out once for every frame that holds it."""
        with self._lock:
            found = self._bound.get(joints)
        if found is None:
            found = (self.weights * np.isin(self.joints, joints)).sum(axis=1) > 0.5
            with self._lock:
                self._bound[joints] = found
        return found


def eased(skeleton, q, joints=None):
    """`q` with the in-between joints of `joints` (of all, without them) at equal shares of their joint's rotation, and
    with the joints that ride on a bone turned back to the orientation they keep."""
    (of, helpers, shares), riders = _helpers(Own(skeleton))
    if joints is not None:
        own = np.isin(of, list(joints))
        of, helpers, shares = of[own], helpers[own], shares[own]
    q[helpers] = slerp(IDENTITY, q[of], shares[:, None])
    turns = q.tolist()  # and one by one in plain numbers: for four of them NumPy takes longer to begin than to work
    for rider, way in riders:
        out = fit.IDENTITY
        for joint, back in way:
            x, y, z, w = turns[joint]
            out = fit.multiply(out, (-x, -y, -z, w) if back else (x, y, z, w))
        q[rider] = turns[rider] = out
    return q


@functools.lru_cache(maxsize=8)
def _helpers(own):
    """Of a skeleton: its in-between joints, as (the joint each has a share of, itself, the share), and its riders, each
    with the way from the bone it rides on to the joint it keeps the orientation of (`_way`)."""
    skeleton = own.it
    shared = [
        (joint, helper, step / (len(between) + 1))
        for joint, between in skeleton.eases.items()
        for step, helper in enumerate(between, start=1)
    ]
    of, helpers, shares = np.array(shared, float).reshape(-1, 3).T
    riders = [(rider, _way(skeleton.parents, skeleton.parents[rider], kept)) for rider, kept in skeleton.keeps.items()]
    return (of.astype(int), helpers.astype(int), shares), riders


def _way(parents, a, b):
    """The joints whose local rotations, multiplied in this order, lead from the axes of joint `a` to those of joint
    `b`: [(joint, whether it is turned back)]."""
    ups, downs = [], []  # parents come before their children: the later of the two hangs lower
    while a != b:
        if a > b:
            ups.append((a, True))
            a = parents[a]
        else:
            downs.append((b, False))
            b = parents[b]
    return ups + downs[::-1]


def turned(local_q, turn):
    """Local rotations with the root's turned by `turn` (applied on top of it, about the root)."""
    if np.array_equal(turn, IDENTITY):
        return local_q
    out = np.array(local_q, float)
    out[0] = qmul(turn, out[0])
    return out
