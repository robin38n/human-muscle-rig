import numpy as np

from pipeline import pose, rig, strapped

WITHIN = 0.004
SPEC = {"along": [["near_01", "near_02"], ["far_01", "far_02"]], "within": WITHIN}


def hand():
    names = ["arm_r", "hand_r", "near_01_r", "near_02_r", "far_01_r", "far_02_r"]
    positions = np.array(
        [[0, 0.2, 0], [0, 0, 0], [0.02, -0.08, 0], [0.02, -0.12, 0], [-0.02, -0.08, 0], [-0.02, -0.12, 0]]
    )
    axes = {name: {"flexion": np.array([-1.0, 0.0, 0.0])} for name in names}
    return rig.Skeleton(names, [-1, 0, 1, 2, 1, 4], positions, axes, {}, np.arange(6), {})


def cord(x, height=0.006, half=0.001):
    y = -np.arange(0.02, 0.156, 0.002)
    sides = [(x + a, h) for a in (-half, half) for h in (height - half, height + half)]
    return np.array([[a, at, h] for at in y for a, h in sides])


def bent(sk, V, W, **angles):
    q = pose.Motion(sk, []).solve({name: {"flexion": angle} for name, angle in angles.items()})
    M = pose.skin_matrices(sk, pose.world_matrices(sk, q))
    return pose.skin(V, np.tile(np.arange(W.shape[1]), (len(V), 1)), W, M), M


def given(n):
    return np.tile([0.1, 0.4, 0.2, 0.1, 0.1, 0.1], (n, 1))


def test_a_tendon_follows_the_bone_it_lies_along_up_to_the_joint():
    sk, V = hand(), cord(0.02)
    W = strapped.weights(sk, SPEC, V, given(len(V)))
    P, M = bent(sk, V, W, near_01_r=80, near_02_r=90)
    for joint, first, last in ((1, -0.02, -0.08), (2, -0.08, -0.12), (3, -0.12, -0.16)):
        lying = (V[:, 1] < first - 1.5 * WITHIN) & (V[:, 1] > last + 1.5 * WITHIN)
        rigid = 0.1 * V[lying] + 0.9 * (V[lying] @ M[joint][:3, :3].T + M[joint][:3, 3])
        assert lying.sum() > 20 and np.allclose(P[lying], rigid)


def test_each_finger_has_its_own_tendon_and_no_other_finger_moves_it():
    sk, V = hand(), np.concatenate([cord(0.02), cord(-0.02)])
    near = V[:, 0] > 0
    W = strapped.weights(sk, SPEC, V, given(len(V)))
    P, _ = bent(sk, V, W, near_01_r=80, near_02_r=90)
    assert np.allclose(P[~near], V[~near])
    assert np.linalg.norm(P[near] - V[near], axis=1).max() > 0.05


def test_the_joints_above_the_hand_keep_their_share_of_a_tendon():
    sk, V = hand(), cord(0.02)
    W = strapped.weights(sk, SPEC, V, given(len(V)))
    assert np.allclose(W[:, 0], 0.1) and np.allclose(W.sum(axis=1), 1) and (W >= 0).all()
    assert (np.diff(W[:, 1].reshape(-1, 4), axis=0) <= 1e-12).all()
