import numpy as np

from pipeline import rig
from tests.shapes import armed_skeleton, sphere


def test_ball_finds_the_centre_of_a_rounded_bone_end():
    head, _ = sphere(radius=0.02, center=(0.1, 0.5, 0.0))
    socket = head[head[:, 1] > 0.51] * [1, 1, 1] + [0, 0.002, 0]  # a cap just above the head
    assert np.allclose(rig._ball(head, socket), [0.1, 0.5, 0.0], atol=1e-4)


def test_between_is_the_middle_of_the_gap():
    lower = np.array([[x, 0.0, z] for x in np.linspace(-0.01, 0.01, 9) for z in np.linspace(-0.01, 0.01, 9)])
    upper = lower + [0, 0.004, 0]
    assert np.allclose(rig._between(lower, upper), [0, 0.002, 0], atol=1e-9)


def test_positive_hint_orients_the_axis():
    position, bound = np.zeros(3), np.array([0.0, -0.3, 0.0])  # a limb hanging below its joint
    forward = rig._axis({"axis": [1, 0, 0], "positive": [0, 0, 1]}, position, None, bound, {})
    backward = rig._axis({"axis": [1, 0, 0], "positive": [0, 0, -1]}, position, None, bound, {})
    assert np.allclose(forward, [-1, 0, 0]) and np.allclose(backward, [1, 0, 0])


def test_pose_targets_resolve_to_chains_joints_and_twins():
    sk = armed_skeleton()
    assert sk.joints("arm") == ["arm_r", "arm_l"] and sk.joints("trunk") == ["trunk"]


def test_most_specific_binding_rule_wins():
    rules = {"hand_bones": "hand", "hand_bones/PP[2-5]": "fingers_01"}
    assert rig._rigid_rule(rules, "hand_bones", "PP3") == "fingers_01"
    assert rig._rigid_rule(rules, "hand_bones", "capitate") == "hand"
    assert rig._rigid_rule(rules, "femur", "femur") is None
