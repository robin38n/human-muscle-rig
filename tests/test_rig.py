import os
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from pipeline import rig
from pipeline.paths import BUILD, ROOT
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


def test_most_specific_binding_rule_wins():
    rules = {"hand_bones": "hand", "hand_bones/PP[2-5]": "fingers_01"}
    assert rig._rigid_rule(rules, "hand_bones", "PP3") == "fingers_01"
    assert rig._rigid_rule(rules, "hand_bones", "capitate") == "hand"
    assert rig._rigid_rule(rules, "femur", "femur") is None


def test_glide_puts_the_joint_behind_the_part_of_a_flat_bone_that_lies_on_the_others():
    # a plate behind a vertical drum of radius 0.09 round the body axis; only its inner half lies on the drum
    plate = np.array([[x, y, -0.10] for x in np.linspace(-0.08, -0.02, 13) for y in np.linspace(1.0, 1.1, 5)])
    drum = np.array([[0.09 * np.cos(a), y, 0.09 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 400)
                     for y in np.linspace(0.9, 1.2, 31)])  # fmt: skip
    joint = rig._glide(plate, drum)
    assert abs(joint[2]) < 1e-9 and np.isclose(joint[1], 1.05)  # on the plate's normal, level with the body axis
    assert -0.045 < joint[0] < -0.02  # behind the part near the drum, not behind the middle of the plate (-0.05)


def test_a_joint_that_bends_about_one_axis_is_a_hinge_whatever_it_turns_about_its_own_bone():
    def leg(**axes):
        # hip above a knee with one in-between joint, and the ankle below
        names, parents = ["hip", "knee", "knee_ease1", "ankle"], [-1, 0, 0, 1]
        positions = np.array([[0.0, 1.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0]])
        joints = {"hip": {}, "knee": axes, "knee_ease1": {}, "ankle": {}}
        return rig.Skeleton(names, parents, positions, joints, {}, np.arange(4), {}, {1: [2]})

    flexion, across = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    assert leg(flexion=flexion).hinges == [1]
    assert leg(flexion=flexion, rotation=np.array([0.0, -1.0, 0.0])).hinges == [1]
    assert leg(flexion=flexion, abduction=across).hinges == []
    twisting = leg(flexion=flexion)
    twisting.twists[1] = (0.1, 0.7)
    assert twisting.hinges == []


def test_the_skeleton_is_stored_in_the_same_bytes_by_every_process():
    """Python orders the names in a set anew in each process. The stored models held one: with the same content they
    came out in other bytes than before, and all that is made from them was made again."""
    if not (BUILD / "meshes.npz").exists():
        pytest.skip("build the geometry first")
    script = "import hashlib, pickle\nfrom pipeline import rig\n"
    script += "print(hashlib.sha256(pickle.dumps(rig.build())).hexdigest())"
    said = [
        subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=os.environ | {"PYTHONHASHSEED": seed},
                       capture_output=True, text=True, check=True).stdout
        for seed in ("1", "2")
    ]  # fmt: skip
    assert said[0] == said[1]


def test_the_frame_stays_as_it_is_through_an_edit_of_what_the_first_stages_do_not_ask_for(monkeypatch, tmp_path):
    monkeypatch.setattr(rig, "BUILD", tmp_path)

    def stored(drivers, **binding):
        made = replace(armed_skeleton(), config={"limbs": {"arm": {}}, "binding": binding, "drivers": drivers})
        monkeypatch.setattr(rig, "build", lambda: made)
        rig._store_frame()
        return (tmp_path / "frame.pkl").read_bytes()

    assert stored({}, rigid={"bone": "arm"}, held={"muscle": 1}) == stored({"with": {}}, rigid={"bone": "arm"}, laid={})
    assert stored({}, rigid={"bone": "arm"}) != stored({}, rigid={"bone": "trunk"})


def test_limits_spell_out_twins_and_reject_ranges_that_do_not_nest(tmp_path):
    import pytest

    from pipeline import limits

    sk = armed_skeleton()
    path = tmp_path / "limits.yaml"
    path.write_text("limits:\n  arm:\n    flexion: {limit: [-60, 180], easy: [-40, 150]}\n")
    ranges = limits.load(sk, path)
    assert ranges["arm_r"] == ranges["arm_l"] == {"flexion": {"limit": [-60, 180], "easy": [-40, 150]}}
    path.write_text("limits:\n  arm:\n    flexion: {limit: [-60, 180], easy: [-70, 150]}\n")
    with pytest.raises(ValueError, match="limit <= easy"):
        limits.load(sk, path)
    path.write_text("limits:\n  arm:\n    twirl: {limit: [-1, 1], easy: [0, 0]}\n")
    with pytest.raises(ValueError, match="no rotation 'twirl'"):
        limits.load(sk, path)
