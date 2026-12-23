"""The stance check (ADR 12) on squats and on feet that carry nothing."""

import json

import pytest

from pipeline import anchors, bake, placing, verify
from pipeline.checks import holds
from tests.baked import DATA, held, motion_of, quiet

# two squats that look wrong: feet that nothing holds, which turn out and slide; and feet planted, fitted key by key,
# with the knees fallen inside them
FREE_FEET = {
    "poses": {
        "squat_bottom": {"base": "stand", "angles": {
            "thigh": {"flexion": 105, "abduction": 12, "rotation": 8}, "shin": {"flexion": 120},
            "foot": {"dorsiflexion": 25}, "pelvis": {"flexion": 15}, "spine": {"flexion": 4},
            "upper_arm": {"flexion": 85}, "forearm": {"flexion": 10}}},
        "squat_top": {"base": "stand", "angles": {"upper_arm": {"flexion": 85}, "forearm": {"flexion": 10}}},
    },
    "clips": {"squat": {"loop": True, "keys": [
        {"time": 0.0, "pose": "squat_top"}, {"time": 1.5, "pose": "squat_bottom"},
        {"time": 1.8, "pose": "squat_bottom"}, {"time": 3.0, "pose": "squat_top"}]}},
}  # fmt: skip


PLANTED = {"heel": {"prop": "floor"}, "ball": {"prop": "floor"}}


PLANTED_FEET = {
    "poses": {
        name: {"hold": PLANTED, "angles": {
            "thigh": dict(zip(("flexion", "abduction", "rotation"), thigh)), "shin": {"flexion": shin},
            "foot": dict(zip(("dorsiflexion", "inversion"), foot)), "upper_arm": {"flexion": arm},
            "forearm": {"flexion": 10}, "radius": {"supination": -75}, **({"neck": {"flexion": neck}} if neck else {})}}
        for name, thigh, shin, foot, arm, neck in [
            ("squat_top", (0.0, 3.9, 2.6), 0.0, (0.0, 2.8), 85.0, 0.0),
            ("squat_25", (49.2, 1.4, -1.3), 47.0, (8.0, 9.1), 95.0, -1.8),
            ("squat_50", (77.2, -1.3, -3.6), 72.9, (15.8, 15.5), 105.0, -3.5),
            ("squat_75", (102.2, -4.1, -5.0), 95.7, (23.2, 22.3), 115.0, -5.2),
            ("squat_bottom", (126.2, -7.2, -6.3), 117.4, (30.2, 29.5), 125.0, -7.0)]
    },
    "clips": {"squat": {"loop": True, "keys": [
        {"time": 0.0, "pose": "squat_top", "hold": {"heel": {"pin": True}, "ball": {"pin": True}}},
        {"time": 0.2, "pose": "squat_top"}, {"time": 0.733, "pose": "squat_25", "pass": True},
        {"time": 1.0, "pose": "squat_50", "pass": True}, {"time": 1.267, "pose": "squat_75", "pass": True},
        {"time": 1.8, "pose": "squat_bottom"}, {"time": 2.1, "pose": "squat_bottom"},
        {"time": 2.533, "pose": "squat_75", "pass": True}, {"time": 2.75, "pose": "squat_50", "pass": True},
        {"time": 2.967, "pose": "squat_25", "pass": True}, {"time": 3.4, "pose": "squat_top"}]}},
}  # fmt: skip


def stance_of(m, path, out, not_bearing=None):
    """verify.stance of the poses and clips of a motion file, read on top of the examples and placed."""
    solved, *_ = bake.solve(path, out, quiet)
    motion = solved.motion
    return verify.stance(m, motion.anchors, motion.setups, *held(solved), not_bearing=not_bearing)


def test_the_stance_check_passes_a_squat_of_two_poses_on_feet_that_reach(m, tmp_path):
    worst, judged = stance_of(m, DATA / "squat_of_two.yaml", tmp_path)
    ok, detail = verify.stance_detail(worst, judged)
    assert ok and judged > 150, detail  # both feet in every frame and in the held poses


@pytest.mark.parametrize("data, fails", [(FREE_FEET, "slide"), (PLANTED_FEET, "inside")])
def test_the_stance_check_fails_the_squats_the_owner_rejected(m, tmp_path, data, fails):
    (tmp_path / "rejected.json").write_text(json.dumps(data))
    worst, judged = stance_of(m, tmp_path / "rejected.json", tmp_path / "out")
    ok, detail = verify.stance_detail(worst, judged)
    assert not ok and worst[fails][0] > 1.5 * verify.STANCE_LIMITS[fails], detail


SEATED = DATA / "seated_knees_aside.yaml"


@pytest.fixture(scope="module")
def seated(m):
    motion = motion_of(m, SEATED)
    return m, motion, holds.Feet(m, motion.anchors)


def test_the_stance_check_leaves_out_the_knees_of_feet_that_the_seat_and_hands_carry(seated, tmp_path):
    m, motion, feet = seated
    not_bearing = []
    worst, judged = stance_of(m, SEATED, tmp_path, not_bearing)
    ok, detail = verify.stance_detail(worst, judged, not_bearing)
    assert ok and judged == 2 and len(not_bearing) == 2 and "2 of them bearing no weight" in detail, detail
    q, root = placing.place_pose(m, motion, "seated_knees_aside")
    right, left = (feet.measure(q, root, side)["knee"] for side in holds.Feet.SIDES)
    assert -right > verify.STANCE_LIMITS["outside"] and left > verify.STANCE_LIMITS["inside"]  # judged, they would fail


@pytest.mark.parametrize(
    "name, bears",
    [("squat_bottom", True), ("deep_lunge", True), ("half_kneeling_stretch", True), ("glute_bridge", True),
     ("seated_knees_aside", False)],
)  # fmt: skip
def test_feet_held_flat_bear_weight_unless_the_other_places_held_on_the_floor_carry_the_body(seated, name, bears):
    m, motion, feet = seated
    q, root = placing.place_pose(m, motion, name)
    hold = anchors.pose_hold(motion, name)[1]
    entries = {a.name: (t, on) for a, t, on in anchors.pose_frame(hold, motion.anchors).targets}
    sides = [side for side in holds.Feet.SIDES if holds.flat_on_floor(entries, side)]
    assert sides and feet.bears(q, root, entries, sides) == bears
