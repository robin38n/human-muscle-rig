import os
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from pipeline import catalog, lattice, limits, meshops, pose, rig, tables
from pipeline.paths import BUILD, RIG, ROOT
from pipeline.tissue import anatomy, measure
from tests.shapes import armed_skeleton, box, sphere


def test_ball_finds_the_centre_of_a_rounded_bone_end():
    head, _ = sphere(radius=0.02, center=(0.1, 0.5, 0.0))
    socket = head[head[:, 1] > 0.51] * [1, 1, 1] + [0, 0.002, 0]
    assert np.allclose(rig._ball(head, socket), [0.1, 0.5, 0.0], atol=1e-4)


def _spool(wider=0.0, turns=2 * np.pi):
    x, a = np.linspace(-0.014, 0.014, 15), np.linspace(0, turns, 49)
    r = 0.008 + 0.005 * (x / 0.014) ** 2 + wider
    V = np.stack([np.repeat(x, len(a)), np.outer(r, np.cos(a)).ravel(), np.outer(r, np.sin(a)).ravel()], axis=1)
    at = (np.arange(14)[:, None] * 49 + np.arange(48)).ravel()
    return V, np.concatenate([np.stack([at, at + 1, at + 50], 1), np.stack([at, at + 50, at + 49], 1)])


def test_a_spool_rolls_about_its_own_middle_and_not_about_that_of_a_sphere_through_it():
    (end, faces), (notch, _) = _spool(), _spool(0.002, turns=np.pi)
    shaft = [0.0, 0.1, 0.02]
    found = rig._roll(end + shaft, faces, notch + shaft)
    assert np.allclose(found[1:], shaft[1:], atol=2e-4)


def test_a_spool_needs_enough_facing_points():
    (end, faces), (notch, _) = _spool(), _spool(0.002, turns=np.pi)
    with pytest.raises(ValueError, match="facing points"):
        rig._roll(end, faces, notch, reach=0)


def test_a_plate_rolls_about_the_middle_of_the_ball_it_lies_on():
    ball, plate = sphere(radius=0.02), box([-0.03, -0.033, -0.03], [0.03, -0.023, 0.03])
    given = ball, plate, np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.004, -0.006]), range(0, 121, 10), 0.003
    assert np.allclose(rig._rolling(*given)[1:], 0, atol=2e-4)
    with pytest.raises(ValueError, match="no place"):
        rig._rolling(*given, rounds=1)


def test_the_ulna_rolls_round_the_humerus_and_does_not_sink_into_it():
    if not (BUILD / "meshes.npz").exists():
        pytest.skip("build the geometry first")
    skeleton, structures = rig.build(), {s.id: s for s in catalog.load()}
    (V, F), (W, _) = (
        meshops.merge([lattice.part_mesh(p) for p in structures[name].parts]) for name in ("humerus", "ulna")
    )
    elbow = skeleton.positions[skeleton.index("forearm_r")]
    axis = skeleton.axes["forearm_r"]["flexion"]
    near = W[np.linalg.norm(W - elbow, axis=1) < 0.05]
    assert len(near)

    def depth(centre, direction, degrees):
        bent = (near - centre) @ pose.qmat(pose.quat(direction, degrees)).T + centre
        inside = bent[measure.winding(bent, V, F) > 0.5]
        return anatomy.away(inside, V, F).max(initial=0) if len(inside) else 0.0

    for degrees in (60, 90, 120):
        deep = depth(elbow, axis, degrees)
        assert deep < 0.0015, f"{deep * 1e3:.1f} mm at {degrees} degrees"

    end = limits.spans(skeleton)["forearm"]["flexion"]["limit"][1]
    joint = next(j for j in tables.read(RIG / "joints.yaml")["joints"] if j["name"] == "forearm")
    sphere = rig._ball(V, W)
    former = rig._axis(joint["dof"]["flexion"], sphere, None, W.mean(0), structures)
    assert depth(elbow, axis, end) < depth(sphere, former, end)


def test_the_elbow_hinge_changes_neither_the_axis_of_upper_arm_rotation_nor_where_the_bone_ends():
    if not (BUILD / "meshes.npz").exists():
        pytest.skip("build the geometry first")
    skeleton, structures = rig.build(), {s.id: s for s in catalog.load()}
    distal = rig._position({"ball": ["humerus", "ulna"]}, structures)
    shoulder = skeleton.positions[skeleton.index("upper_arm_r")]
    expected = rig._unit(distal - shoulder)
    for side, sign in (("r", 1), ("l", -1)):
        mirrored = expected * [1, sign, sign]
        assert np.allclose(skeleton.axes[f"upper_arm_{side}"]["rotation"], mirrored, rtol=0, atol=1e-12)
        end = skeleton.end(skeleton.index(f"upper_arm_{side}"))
        assert np.allclose(end, distal * [sign, 1, 1], rtol=0, atol=1e-12)
        assert np.linalg.norm(end - skeleton.positions[skeleton.index(f"forearm_{side}")]) > 0.004
    shin = skeleton.child(thigh := skeleton.index("thigh_r"))
    assert np.array_equal(skeleton.end(thigh), skeleton.positions[shin])


def test_forearm_direction_uses_both_bones_at_each_end(monkeypatch):
    proximal = np.array([[-0.03, 0.3, 0.0], [0.03, 0.3, 0.0]])
    distal = np.array([[-0.01, 0.0, 0.04], [0.01, 0.0, 0.02]])
    mesh = dict(humerus=proximal, hand_bones=distal, ulna=[proximal[0], distal[0]], radius=[proximal[1], distal[1]])
    monkeypatch.setattr(rig, "_points", lambda structures, names, get: np.repeat(mesh[names[0]], 12, axis=0))
    direction = distal.mean(0) - proximal.mean(0)
    np.testing.assert_allclose(rig._forearm_direction(None, None), direction / np.linalg.norm(direction), atol=1e-12)


def test_between_is_the_middle_of_the_gap():
    lower = np.array([[x, 0.0, z] for x in np.linspace(-0.01, 0.01, 9) for z in np.linspace(-0.01, 0.01, 9)])
    upper = lower + [0, 0.004, 0]
    assert np.allclose(rig._between(lower, upper), [0, 0.002, 0], atol=1e-9)


def test_positive_hint_orients_the_axis():
    position, bound = np.zeros(3), np.array([0.0, -0.3, 0.0])
    forward = rig._axis({"axis": [1, 0, 0], "positive": [0, 0, 1]}, position, None, bound, {})
    backward = rig._axis({"axis": [1, 0, 0], "positive": [0, 0, -1]}, position, None, bound, {})
    assert np.allclose(forward, [-1, 0, 0]) and np.allclose(backward, [1, 0, 0])


def test_most_specific_binding_rule_wins():
    rules = {"hand_bones": "hand", "hand_bones/PP[2-5]": "fingers_01"}
    assert rig._rigid_rule(rules, "hand_bones", "PP3") == "fingers_01"
    assert rig._rigid_rule(rules, "hand_bones", "capitate") == "hand"
    assert rig._rigid_rule(rules, "femur", "femur") is None


def test_glide_puts_the_joint_behind_the_part_of_a_flat_bone_that_lies_on_the_others():
    plate = np.array([[x, y, -0.10] for x in np.linspace(-0.08, -0.02, 13) for y in np.linspace(1.0, 1.1, 5)])
    drum = np.array([[0.09 * np.cos(a), y, 0.09 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 400)
                     for y in np.linspace(0.9, 1.2, 31)])  # fmt: skip
    joint = rig._glide(plate, drum)
    assert abs(joint[2]) < 1e-9 and np.isclose(joint[1], 1.05)
    assert -0.045 < joint[0] < -0.02


def test_a_joint_that_bends_about_one_axis_is_a_hinge_whatever_it_turns_about_its_own_bone():
    def leg(**axes):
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
