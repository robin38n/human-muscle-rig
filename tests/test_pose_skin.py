import numpy as np
import pytest

from pipeline import pose, skin
from tests.shapes import chain_skeleton


def test_quaternion_product_matches_matrix_product():
    a, b = pose.quat((1, 0, 0), 30), pose.quat((0, 0, 1), 50)
    assert np.allclose(pose.qmat(pose.qmul(a, b)), pose.qmat(a) @ pose.qmat(b))


def test_slerp_hits_both_ends_and_the_middle():
    a, b = pose.quat((1, 0, 0), 0), pose.quat((1, 0, 0), 90)
    assert np.allclose(pose.slerp(a, b, 0.0), a) and np.allclose(pose.slerp(a, b, 1.0), b)
    assert np.allclose(pose.slerp(a, b, 0.5), pose.quat((1, 0, 0), 45))


def test_flexion_moves_a_point_above_the_joint_forward():
    sk = chain_skeleton()
    q = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
    q[1] = pose.quat(sk.dof["flexion"], 90)
    matrices = pose.skin_matrices(sk, pose.world_matrices(sk, q))
    point = np.array([[0.0, 0.5, 0.0]])  # 0.2 above joint 1
    moved = pose.skin(point, np.array([[1, 0, 0, 0]]), np.array([[1.0, 0, 0, 0]]), matrices)
    assert np.allclose(moved, [[0.0, 0.3, 0.2]])
    # a point bound to the parent stays where it is
    still = pose.skin(point, np.array([[0, 0, 0, 0]]), np.array([[1.0, 0, 0, 0]]), matrices)
    assert np.allclose(still, point)


def test_rest_pose_leaves_everything_in_place():
    sk = chain_skeleton()
    q = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
    matrices = pose.skin_matrices(sk, pose.world_matrices(sk, q))
    assert np.allclose(matrices, np.eye(4))


def test_influences_are_capped_normalised_and_padded_with_joint_zero():
    rng = np.random.default_rng(1)
    W = rng.random((200, 7))
    W[W < 0.3] = 0
    W[:, 0] += 1e-3
    W /= W.sum(1, keepdims=True)
    joints, weights = skin.top_influences(W, [-1, 0, 1, 2, 3, 4, 5])
    assert joints.shape == weights.shape == (200, 4)
    assert np.allclose(weights.sum(1), 1.0, atol=1e-6)
    assert (joints[weights == 0] == 0).all()


def test_dropped_weight_goes_to_neighbouring_joints():
    # six joints in a chain, the weakest in the middle: its weight must go to its neighbours,
    # not be smeared over the far ends as plain renormalisation would do
    W = np.array([[0.25, 0.25, 0.05, 0.05, 0.2, 0.2]])
    joints, weights = skin.top_influences(W, [-1, 0, 1, 2, 3, 4])
    dense = np.zeros(6)
    dense[joints[0]] = weights[0]
    assert dense[2] == 0 and dense[3] == 0
    assert np.isclose(dense[0], 0.25) and np.isclose(dense[5], 0.2)
    assert dense[1] > 0.25 and dense[4] > 0.2
    position = np.arange(6)
    assert abs(dense @ position - W[0] @ position) < 0.1  # mean position along the chain barely moves


def test_unknown_rotation_in_a_pose_is_an_error(tmp_path):
    sk = chain_skeleton()
    path = tmp_path / "motion.yaml"
    path.write_text("poses:\n  bad:\n    j1: {twirl: 10}\nclips: {}\n")
    with pytest.raises(ValueError, match="unknown rotations"):
        pose.Motion(sk, path).local("bad")


def test_clip_sampling_starts_and_ends_on_its_key_poses(tmp_path):
    sk = chain_skeleton()
    path = tmp_path / "motion.yaml"
    path.write_text(
        "poses:\n  rest: {}\n  bent:\n    j1: {flexion: 40}\n"
        "clips:\n  nod:\n    keys:\n      - [0.0, rest]\n      - [1.0, bent]\n"
    )
    times, frames, ground = pose.Motion(sk, path).sample("nod")
    assert len(times) == 31 and ground == "standing"
    assert np.allclose(frames[0, 1], [0, 0, 0, 1]) and np.allclose(frames[-1, 1], pose.quat((1, 0, 0), 40))
    assert np.allclose(frames[15, 1], pose.quat((1, 0, 0), 20))  # eased motion is symmetric around its middle
