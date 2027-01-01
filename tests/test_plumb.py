import copy

import numpy as np
import pytest
import yaml

from pipeline import anchors, masses, placing, pose
from tests.baked import DATA, failed, judged, motion_of

CLIP = "legs_raised_and_lowered"


def as_written(motion):
    clips = copy.deepcopy(motion.clips)
    for spec in clips.values():
        for key in spec["keys"]:
            key[2].pop("plumb", None)
    poses = {name: {k: v for k, v in spec.items() if k != "plumb"} for name, spec in motion.poses.items()}
    return motion.replaced(poses, clips)


def about_x(q):
    return float(np.degrees(2 * np.arctan2(q[0], q[3])))


def test_a_pose_placed_by_gravity_hangs_under_the_bar_or_stands_over_it_without_a_turn_by_hand(m):
    sk = m.skeleton
    motion = motion_of(m, DATA / "plumb.yaml")
    mass = masses.Mass(sk)
    cases = {"hang_legs_forward": (-1, 0.12, 8.4), "support_leaning_back": (1, -0.10, 43.6)}
    for name, (side, written_z, turn) in cases.items():
        q0, root0 = placing.place_pose(m, as_written(motion), name)
        q, root = placing.place_pose(m, motion, name)
        before, world = pose.world_matrices(sk, q0, root0), pose.world_matrices(sk, q, root)
        c0, c = mass.centre(before), mass.centre(world)
        assert c0[2] * np.sign(written_z) > abs(written_z), (name, c0)
        assert abs(c[2]) < 1e-9 and np.sign(c[1] - 2.3) == side, (name, c)
        spin = pose.qmul(q[0], pose.qconj(q0[0]))
        assert np.abs(spin[1:3]).max() < 1e-9 and abs(about_x(spin)) == pytest.approx(turn, abs=0.1), name
        for anchor, target in anchors.held(anchors.pose_hold(motion, name)[1], motion.anchors).items():
            p0, p = anchor.at(sk, m.layers, before, target), anchor.at(sk, m.layers, world, target)
            assert np.linalg.norm(target.fixes @ (p - target.point)) < 1e-9 and np.linalg.norm(p - p0) < 1e-9, name
        if side < 0:
            pelvis = sk.index("pelvis")
            assert world[pelvis, 2, 3] < -0.18 and before[pelvis, 2, 3] == pytest.approx(-0.0215, abs=0.001)


REFUSED = """
setups:
  low_bar:
    props: [{id: bar, kind: cylinder, at: [0.0, 1.0, 0.6], axis: x, radius: 0.014, length: 1.2}]
poses:
  hands_and_feet_by_gravity: {base: stand, setup: low_bar, hold: {palm: bar, heel: floor, ball: floor}, plumb: true}
  one_hand_by_gravity: {base: chin_up_hang, hold: {palm_r: bar}, plumb: true}
  standing_by_gravity: {base: stand, hold: {heel: floor, ball: floor}, plumb: true}
  unheld_by_gravity: {base: stand, plumb: true}
clips:
  passed_by_gravity:
    setup: pullup_bar
    keys: [[0.0, chin_up_hang], [0.3, chin_up_hang, {pass: true, plumb: true}], [0.6, chin_up_hang]]
  unheld_clip_by_gravity:
    keys: [[0.0, stand, {plumb: true}], [0.3, stand]]
"""


def test_holds_that_leave_no_turn_free_more_than_one_or_one_about_an_upright_axis_are_refused_by_name(m, tmp_path):
    (tmp_path / "refused.yaml").write_text(REFUSED)
    motion = motion_of(m, tmp_path / "refused.yaml")
    for name, problem in {
        "hands_and_feet_by_gravity": "its holds leave no turn free",
        "one_hand_by_gravity": "its holds leave more than one turn free",
        "standing_by_gravity": "about an upright axis",
        "unheld_by_gravity": "plumb needs a hold",
    }.items():
        with pytest.raises(ValueError, match=f"pose {name}: .*{problem}"):
            placing.place_pose(m, motion, name)
    for name, problem in {
        "passed_by_gravity": " at 0.3 s: a key passed is not at rest",
        "unheld_clip_by_gravity": ": plumb needs a hold",
    }.items():
        _, q, lift = motion.sample(name)
        with pytest.raises(ValueError, match=f"clip {name}{problem}"):
            placing.place_clip(m, motion, name, q, lift)


def test_a_clip_places_the_keys_that_stop_by_gravity_and_eases_the_turn_between_them(m):
    sk = m.skeleton
    motion = motion_of(m, DATA / "plumb.yaml").only(clips=(CLIP,))
    mass = masses.Mass(sk)
    _, q, lift = motion.sample(CLIP)
    q0, root0 = placing.place_clip(m, as_written(motion), CLIP, q, lift)
    placed, root = placing.place_clip(m, motion, CLIP, q, lift)
    turns = [about_x(pose.qmul(placed[f, 0], pose.qconj(q0[f, 0]))) for f in range(len(q))]
    for f in (0, 36, 72):
        before = pose.world_matrices(sk, q0[f], root0[f])
        bar = motion.anchors["palm_r"].point(before)
        _, y, z = mass.centre(before) - bar
        assert turns[f] == pytest.approx(np.degrees(np.arctan2(z, -y)), abs=1e-9), f
        assert abs(mass.centre(pose.world_matrices(sk, placed[f], root[f]))[2]) < 1e-9, f
    assert turns[36] - turns[0] == pytest.approx(8.24, abs=0.01)
    assert turns[72] == pytest.approx(turns[0], abs=1e-9)
    for f in (9, 18, 27):
        s = f / 36
        u = s * s * (3 - 2 * s)
        assert turns[f] == pytest.approx((1 - u) * turns[0] + u * turns[36], abs=1e-9), f
    clip = copy.deepcopy(motion.clips[CLIP])
    clip["keys"][2][2]["plumb"] = False
    off = motion.replaced(clips={CLIP: clip})
    eased, _ = placing.place_clip(m, off, CLIP, q, lift)
    assert np.allclose(eased[72], q0[72]) and about_x(pose.qmul(eased[54, 0], pose.qconj(q0[54, 0]))) == pytest.approx(
        turns[36] / 2, abs=1e-9
    )


def test_a_file_placed_by_gravity_passes_every_check_and_fails_by_the_balance_alone_without_it(models, tmp_path):
    _, results = judged(DATA / "plumb.yaml", tmp_path / "plumb")
    assert not failed(results), results
    data = yaml.safe_load((DATA / "plumb.yaml").read_text())
    for spec in data["poses"].values():
        spec.pop("plumb", None)
    for spec in data["clips"].values():
        spec["keys"] = [key[:2] for key in spec["keys"]]
    (tmp_path / "written.yaml").write_text(yaml.safe_dump(data))
    _, results = judged(tmp_path / "written.yaml", tmp_path / "written", rays=False)
    assert failed(results) == ["balance"], results
