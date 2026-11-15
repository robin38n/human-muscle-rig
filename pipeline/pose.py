"""Poses and clips from rig/motion.yaml: anatomical angles -> joint rotations -> skinned positions.

Quaternions are (x, y, z, w). The named rotations of a joint compose in the order joints.yaml lists
them, the first being the outermost.
"""

import numpy as np
import yaml

from .paths import RIG

FPS = 30
IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])


def quat(axis, degrees):
    half = np.radians(degrees) / 2
    return np.append(np.asarray(axis, float) * np.sin(half), np.cos(half))


def qmul(a, b):
    ax, ay, az, aw = np.moveaxis(np.asarray(a), -1, 0)
    bx, by, bz, bw = np.moveaxis(np.asarray(b), -1, 0)
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        axis=-1,
    )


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
    x, y, z, w = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def qconj(q):
    return np.asarray(q, float) * np.array([-1.0, -1.0, -1.0, 1.0])


def qrotate(q, v):
    return qmat(q) @ np.asarray(v, float)


class Motion:
    """Poses and clips for one skeleton."""

    def __init__(self, skeleton, path=RIG / "motion.yaml"):
        self.skeleton = skeleton
        data = yaml.safe_load(open(path, encoding="utf-8"))
        self.poses, self.clips = data["poses"], data["clips"]

    def _angles(self, pose_name):
        """{joint: {rotation name: degrees}} as written in the pose, with chains and twins spelled out."""
        sk = self.skeleton
        angles = {}
        for target, spec in self.poses[pose_name].items():
            if target == "lift":
                continue
            joints = sk.joints(target)
            for name, value in spec.items():
                values = [value] * len(joints) if np.isscalar(value) else value
                if len(values) != len(joints):
                    raise ValueError(f"pose {pose_name}: {target}.{name} needs {len(joints)} angles")
                for joint, v in zip(joints, values):
                    if name not in sk.axes[joint]:
                        raise ValueError(f"pose {pose_name}: {joint} has no rotation {name!r}")
                    angles.setdefault(joint, {})
                    angles[joint][name] = angles[joint].get(name, 0.0) + float(v)
        return angles

    def _compose(self, joint, angles):
        q = IDENTITY
        for name, axis in self.skeleton.axes[joint].items():
            if angles.get(name):
                q = qmul(q, quat(axis, angles[name]))
        return q

    def _child(self, joint):
        """First child of a joint that is not an in-between joint."""
        sk = self.skeleton
        helpers = {h for between in sk.eases.values() for h in between}
        return next(j for j, p in enumerate(sk.parents) if p == joint and j not in helpers)

    def _shoulder_rhythm(self, angles, q):
        """Turn shoulder blade and collarbone up with a raised arm; the arm keeps the direction it was given."""
        sk = self.skeleton
        rule = sk.config.get("drivers", {}).get("shoulder_rhythm")
        if not rule:
            return
        for side in ("_r", "_l"):
            arm = sk.index(rule["arm"] + side)
            bone = sk.positions[self._child(arm)] - sk.positions[arm]
            bone /= np.linalg.norm(bone)
            lifted = np.degrees(np.arccos(np.clip(bone @ qrotate(q[arm], bone), -1, 1)))
            turn = float(np.clip((lifted - rule["from"]) * rule["share"], 0, rule["limit"]))
            girdle = []
            for target, part in rule["split"].items():
                joint, name = target.split(".")
                joint += side
                driven = dict(angles.get(joint, {}))
                driven[name] = driven.get(name, 0.0) + turn * part
                q[sk.index(joint)] = self._compose(joint, driven)
                girdle.append(sk.index(joint))
            carried = IDENTITY  # rotation of the girdle joints, from the trunk outwards
            for joint in sorted(girdle):
                carried = qmul(carried, q[joint])
            q[arm] = qmul(qconj(carried), q[arm])

    def local(self, pose_name):
        """Local joint rotations (J, 4) of a pose and the height at which its lowest point rests."""
        sk = self.skeleton
        angles = self._angles(pose_name)
        q = np.array([self._compose(joint, angles.get(joint, {})) for joint in sk.names])
        self._shoulder_rhythm(angles, q)
        for joint, between in sk.eases.items():  # in-between joints take equal shares of the rotation
            for step, helper in enumerate(between, start=1):
                q[helper] = slerp(IDENTITY, q[joint], step / (len(between) + 1))
        return q, float(self.poses[pose_name].get("lift", 0.0))

    def sample(self, clip_name):
        """Baked clip: times (F,), local rotations (F, J, 4), lift (F,)."""
        keys = self.clips[clip_name]["keys"]
        duration = keys[-1][0]
        times = np.arange(int(round(duration * FPS)) + 1) / FPS
        poses = [self.local(key[1]) for key in keys]
        hops = [key[2].get("hop", 0.0) if len(key) > 2 else 0.0 for key in keys]
        key_times = np.array([key[0] for key in keys], float)
        frames = np.empty((len(times), len(self.skeleton.names), 4))
        lift = np.empty(len(times))
        for f, t in enumerate(times):
            k = int(np.clip(np.searchsorted(key_times, t, side="right") - 1, 0, len(keys) - 2))
            s = np.clip((t - key_times[k]) / (key_times[k + 1] - key_times[k]), 0, 1)
            u = s * s * (3 - 2 * s)  # ease in and out
            frames[f] = slerp(poses[k][0], poses[k + 1][0], u)
            # a hop is a throw: a parabola in time
            lift[f] = (1 - u) * poses[k][1] + u * poses[k + 1][1] + hops[k + 1] * 4 * s * (1 - s)
        return times, frames, lift


def world_matrices(skeleton, local_q, root_translation=(0.0, 0.0, 0.0)):
    """Joint world matrices (J, 4, 4) for local rotations; joints keep their rest offsets."""
    offsets = skeleton.offsets.copy()
    offsets[0] = offsets[0] + np.asarray(root_translation)
    R = qmat(local_q)
    world = np.zeros((len(skeleton.names), 4, 4))
    for j, parent in enumerate(skeleton.parents):
        local = np.eye(4)
        local[:3, :3] = R[j]
        local[:3, 3] = offsets[j]
        world[j] = local if parent < 0 else world[parent] @ local
    return world


def skin_matrices(skeleton, world):
    """World matrix times inverse bind matrix for every joint."""
    inverse_bind = np.tile(np.eye(4), (len(skeleton.names), 1, 1))
    inverse_bind[:, :3, 3] = -skeleton.positions
    return world @ inverse_bind


def skin(V, joints, weights, matrices):
    """Linear blend skinning: positions (n, 3) with (n, k) joint indices and weights."""
    homogeneous = np.concatenate([V, np.ones((len(V), 1))], axis=1)
    out = np.zeros((len(V), 3))
    for k in range(joints.shape[1]):
        M = matrices[joints[:, k]]
        out += weights[:, k : k + 1] * np.einsum("nij,nj->ni", M[:, :3, :], homogeneous)
    return out


def floor_offset(skeleton, layers, local_q, lift=0.0, step=3):
    """Root translation that rests the lowest point of the posed figure `lift` metres above the floor."""
    matrices = skin_matrices(skeleton, world_matrices(skeleton, local_q))
    low = min(
        skin(la.V[::step].astype(np.float64), la.joints[::step], la.weights[::step], matrices)[:, 1].min()
        for la in layers.values()
    )
    return np.array([0.0, lift - low, 0.0])
