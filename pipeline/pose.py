"""Poses and clips from rig/motion.yaml: anatomical angles -> joint rotations -> skinned positions.

Quaternions are (x, y, z, w). Several rotations on one joint compose as
flexion * side_bend * rotation, i.e. the twist is applied first.
"""

import numpy as np
import yaml

from .paths import RIG

FPS = 30
DOF_ORDER = ("flexion", "side_bend", "rotation")
GROUND = {"standing": (1.0, 0.0, 0.0, 0.0), "supine": (1.0, 0.0, 0.0, -90.0)}  # axis x, y, z and angle in degrees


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


class Motion:
    """Poses and clips for one skeleton."""

    def __init__(self, skeleton, path=RIG / "motion.yaml"):
        self.skeleton = skeleton
        data = yaml.safe_load(open(path, encoding="utf-8"))
        self.poses, self.clips = data["poses"], data["clips"]

    def local(self, pose_name):
        """Local joint rotations (J, 4) and the ground name of a pose. The root carries the ground rotation."""
        sk = self.skeleton
        pose = dict(self.poses[pose_name])
        ground = pose.pop("ground", "standing")
        q = np.tile([0.0, 0.0, 0.0, 1.0], (len(sk.names), 1))
        q[0] = quat(GROUND[ground][:3], GROUND[ground][3])
        for target, angles in pose.items():
            joints = sk.chains.get(target, [target])
            for dof in DOF_ORDER:
                if dof not in angles:
                    continue
                values = (
                    np.broadcast_to(np.atleast_1d(angles[dof]), (len(joints),))
                    if np.isscalar(angles[dof])
                    else angles[dof]
                )
                if len(values) != len(joints):
                    raise ValueError(f"pose {pose_name}: {target}.{dof} needs {len(joints)} angles")
                for joint, value in zip(joints, values):
                    j = sk.index(joint)
                    q[j] = qmul(q[j], quat(sk.dof[dof], value))
            unknown = set(angles) - set(DOF_ORDER)
            if unknown:
                raise ValueError(f"pose {pose_name}: unknown rotations {sorted(unknown)}")
        return q, ground

    def sample(self, clip_name):
        """Baked clip: times (F,), local rotations (F, J, 4), ground name."""
        keys = self.clips[clip_name]["keys"]
        duration = keys[-1][0]
        times = np.arange(int(round(duration * FPS)) + 1) / FPS
        poses = [self.local(name) for _, name in keys]
        grounds = {g for _, g in poses}
        if len(grounds) != 1:
            raise ValueError(f"clip {clip_name} mixes ground orientations {sorted(grounds)}")
        key_times = np.array([t for t, _ in keys], float)
        frames = np.empty((len(times), len(self.skeleton.names), 4))
        for f, t in enumerate(times):
            k = int(np.clip(np.searchsorted(key_times, t, side="right") - 1, 0, len(keys) - 2))
            u = np.clip((t - key_times[k]) / (key_times[k + 1] - key_times[k]), 0, 1)
            u = u * u * (3 - 2 * u)  # ease in and out
            frames[f] = slerp(poses[k][0], poses[k + 1][0], u)
        return times, frames, grounds.pop()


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


def ground_offset(skeleton, layers, ground):
    """Root translation that puts the lowest point of the unposed figure on the floor."""
    if ground == "standing":
        return np.zeros(3)
    q = np.tile([0.0, 0.0, 0.0, 1.0], (len(skeleton.names), 1))
    q[0] = quat(GROUND[ground][:3], GROUND[ground][3])
    matrices = skin_matrices(skeleton, world_matrices(skeleton, q))
    low = min(skin(layer.V, layer.joints, layer.weights, matrices)[:, 1].min() for layer in layers.values())
    return np.array([0.0, -low, 0.0])
