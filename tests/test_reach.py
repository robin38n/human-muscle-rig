"""Legs that reach their held feet and arms that reach their held hands (ADR 27, 30), placed on the built model, and
what a limb says that cannot reach."""

import copy

import numpy as np
import pytest

from pipeline import (
    anchors,
    limbs,
    limits,
    masses,
    placing,
    pose,
    props,
)
from tests.baked import DATA, motion_of, turned_by

X, Y = np.eye(3)[:2]


# ---- legs


@pytest.fixture(scope="module")
def squat(m):
    return m, motion_of(m, DATA / "squat_of_two.yaml")


def feet(m, motion, q, root):
    """Heel and ball points of both feet (4, 3) and how far each sole is rolled off level (2,), in degrees."""
    sk, A = m.skeleton, motion.anchors
    world = pose.world_matrices(sk, q, root)
    points = [
        world[A[a].joint, :3, :3] @ A[a].offset + world[A[a].joint, :3, 3]
        for a in ("heel_r", "ball_r", "heel_l", "ball_l")
    ]
    rolls = []
    for side in ("_r", "_l"):
        across = limbs.across(sk, A["heel" + side], A["ball" + side])
        rolls.append(np.degrees(np.arcsin(abs((world[sk.index("foot" + side), :3, :3] @ across)[1]))))
    return np.array(points), np.array(rolls)


def test_legs_that_reach_keep_heels_and_balls_on_their_pins_and_the_soles_flat(squat):
    m, motion = squat
    sk = m.skeleton
    assert [r["reach"] for r in anchors.clip_reach(motion, "two")] == [[sk.index("thigh_r"), sk.index("thigh_l")]]
    _, rotations, lift = motion.sample("two")
    q, root = placing.place_clip(m, motion, "two", rotations, lift)
    placed = [feet(m, motion, a, b) for a, b in zip(q, root)]
    pinned = placed[0][0]  # held on the floor, a foot that reaches is pinned where it comes down
    # to the micrometre; a straight knee that the root leaves a hair too high for the pins stays straight (0.01 mm)
    assert max(np.abs(p - pinned).max() for p, _ in placed) < 2e-5
    assert max(r.max() for _, r in placed) < 1e-4
    # within the limits, the shin turning only as far as the knee is bent
    ranges = limits.load(sk)
    for frame in q:
        for joint in ("thigh_r", "shin_r", "foot_r", "thigh_l", "shin_l", "foot_l"):
            angles = pose.decompose(sk.axes[joint], frame[sk.index(joint)])
            for name, angle in angles.items():
                low, high = ranges[joint][name]["limit"]
                if joint.startswith("shin") and name == "rotation":
                    share = min(1.0, max(0.0, angles["flexion"]) / limbs.KNEE_LOCK)
                    low, high = low * share, high * share
                assert low - 1e-6 <= angle <= high + 1e-6, (joint, name, angle)
    # moved by the root alone, feet held on the floor slide on it between the keys and at the bottom
    timeline = [
        (round(h["time"] * pose.FPS), anchors.held(h["hold"], motion.anchors))
        for h in anchors.clip_holds(motion, "two")[1]
    ]
    stiff = placing.roots(sk, m.layers, rotations, lift, timeline)
    assert max(np.abs(feet(m, motion, a, b)[0] - pinned).max() for a, b in zip(*stiff)) > 0.01


@pytest.mark.parametrize("name", ["low", "squat_bottom"])
def test_a_pose_that_reaches_stands_on_flat_feet_however_its_legs_are_written(squat, name):
    m, motion = squat
    q, root = placing.place_pose(m, motion, name)
    world = pose.world_matrices(m.skeleton, q, root)
    floor = props.floor()
    for anchor in ("heel_r", "ball_r", "heel_l", "ball_l"):
        assert abs(motion.anchors[anchor].at(m.skeleton, m.layers, world, floor)[1]) < 1e-6, anchor
    assert feet(m, motion, q, root)[1].max() < 1e-4


def test_without_reach_the_same_pose_rolls_its_feet(squat):
    m, motion = squat
    q, root = placing.place_pose(m, motion, "low_stiff")
    assert feet(m, motion, q, root)[1].max() > 0.5  # degrees: 0.7, the turn of the root meets heels and balls


# ---- arms

ARMS = """
poses:
  plank_reach: {base: plank, reach: [upper_arm], upper_arm_r: {flexion: 6}}
  plank_straight: {base: plank, reach: [upper_arm], forearm: {flexion: 1}}
  bar_far: {base: stand, setup: pullup_bar, hold: {palm: bar, heel: floor, ball: floor}, reach: [upper_arm]}
  legs_far: {base: stand, setup: pullup_bar, hold: {palm: bar, heel: floor, ball: floor}, reach: [thigh]}
clips:
  push_reach:
    keys:
      - [0.0, push_up_top, {hold: {flat_palm: floor, ball: floor}, reach: [upper_arm]}]
      - [1.0, push_up_bottom]
      - [2.0, push_up_top]
  push_pins:                        # the push-up's keys, hands and balls pinned, the arms reaching
    keys:
      - [0.0, plank, {reach: [upper_arm]}]
      - [0.2, push_up_top, {hold: {flat_palm: pin, ball: pin}}]
      - [1.2, push_up_bottom]
  push_stiff:
    keys:
      - [0.0, plank]
      - [0.2, push_up_top, {hold: {flat_palm: pin, ball: pin}}]
      - [1.2, push_up_bottom]
  chin_reach:
    setup: pullup_bar
    keys:
      - [0.0, chin_up_hang, {reach: [upper_arm]}]
      - [0.6, chin_up_mid, {pass: true}]
      - [1.2, chin_up_top]
"""


@pytest.fixture(scope="module")
def armed(m, tmp_path_factory):
    path = tmp_path_factory.mktemp("arms") / "arms.yaml"
    path.write_text(ARMS)
    return m, motion_of(m, path)


def test_an_arm_that_reaches_lays_its_palm_on_the_floor_and_keeps_its_tilt(armed):
    m, motion = armed
    sk, A = m.skeleton, motion.anchors
    assert anchors.pose_reach(motion, "plank_reach") == [sk.index("upper_arm_r"), sk.index("upper_arm_l")]
    q, lift = motion.local("plank_reach")
    fixed = list(anchors.held(anchors.pose_hold(motion, "plank_reach")[1], A).items())
    soft = {"flat_palm_r", "flat_palm_l"}  # the root meets the balls first, which no limb reaches
    turn, root = placing.placement(sk, m.layers, q, lift, fixed, soft=soft)
    rigid = pose.world_matrices(sk, pose.turned(q, turn), root)
    placed, at = placing.place_pose(m, motion, "plank_reach")
    assert np.array_equal(at, root)  # the arms bend; the root stays where the placement put it
    world = pose.world_matrices(sk, placed, at)
    for side in ("_r", "_l"):
        palm, hand = A["flat_palm" + side], sk.index("hand" + side)
        assert abs(palm.at(sk, m.layers, rigid)[1]) > 2e-4  # the right arm raised: the figure alone leaves them off
        assert abs(palm.at(sk, m.layers, world)[1]) < 1e-9
        assert np.allclose(world[hand, :3, :3].T @ Y, rigid[hand, :3, :3].T @ Y, atol=1e-9)  # as tilted as it was


def test_an_elbow_that_is_nearly_straight_does_not_bend_back_to_its_hand(armed):
    m, motion = armed
    sk = m.skeleton
    q, root = placing.place_pose(m, motion, "plank_straight")
    fixed = list(anchors.held(anchors.pose_hold(motion, "plank_straight")[1], motion.anchors).items())
    arms = placing.legs(sk, anchors.pose_reach(motion, "plank_straight"), fixed, pose.world_matrices(sk, q, root))
    # the body 3 mm higher than the arms are written for: at the nearest angles the elbows were bent back 1.5
    q = limbs.reach(sk, m.layers, q, root + 0.003 * Y, arms, limits.load(sk))
    for side in ("_r", "_l"):
        elbow = "forearm" + side
        assert pose.decompose(sk.axes[elbow], q[sk.index(elbow)])["flexion"] == pytest.approx(0, abs=1e-6)


def test_a_turn_that_moves_nothing_held_but_for_rounding_stays_out_of_a_step():
    """A straight arm turned about itself with its hand kept: by the rounded axes of the metadata that moves the hand by
    6e-9 of what other turns do. Taken for a way to the target, it went to the ends of every joint."""
    J = np.array([[1.0, 1.0, 0.0], [0.0, 6e-9, 0.0], [0.0, 0.0, 0.02]])
    free = np.full(3, 5.0)
    step = limbs._bounded_step(J, np.array([0.2, 0.1, 0.001]), np.zeros(3), -free, free)
    assert np.allclose(step, [-0.1, -0.1, -0.05])


def test_the_root_meets_the_holds_no_limb_reaches_and_the_arms_make_up_the_rest(armed):
    m, motion = armed
    sk = m.skeleton
    worst = {}
    for name in ("push_pins", "push_stiff"):
        _, rotations, lift = motion.sample(name)
        q, root = placing.place_clip(m, motion, name, rotations, lift)
        setup, holds = anchors.clip_holds(motion, name)
        frames = anchors.clip_frames(sk, q, root, holds, motion.anchors, motion.setups.get(setup, {}))
        for f, frame in enumerate(frames):
            world = pose.world_matrices(sk, q[f], root[f])
            for anchor, target, _ in frame.targets:
                off = np.linalg.norm(target.fixes @ (anchor.at(sk, m.layers, world, target) - target.point))
                key = (name, anchor.name[:-2])
                worst[key] = max(worst.get(key, 0.0), off)
    # moved and turned alone, the figure leaves the palms a millimetre off their pins between the keys
    assert worst["push_stiff", "flat_palm"] > 1e-3
    # the arms bend to the palms; the root keeps the balls, as near as the keys keep the distance between them
    assert worst["push_pins", "flat_palm"] < 1e-6
    assert worst["push_pins", "ball"] < 0.5 * worst["push_stiff", "flat_palm"]


def test_hands_that_reach_stay_where_they_came_down_on_the_floor_with_their_whole_turn(armed):
    m, motion = armed
    sk = m.skeleton
    _, rotations, lift = motion.sample("push_reach")
    q, root = placing.place_clip(m, motion, "push_reach", rotations, lift)
    for side in ("_r", "_l"):
        palm, hand = motion.anchors["flat_palm" + side], sk.index("hand" + side)
        first = pose.world_matrices(sk, q[0], root[0])
        for f in range(len(q)):
            world = pose.world_matrices(sk, q[f], root[f])
            assert np.linalg.norm(palm.at(sk, m.layers, world) - palm.at(sk, m.layers, first)) < 1e-6, f
            assert turned_by(world[hand, :3, :3], first[hand, :3, :3]) < 1e-4, f


def test_a_hand_that_reaches_a_bar_stays_where_it_came_down_and_only_rolls_about_the_bar(armed):
    m, motion = armed
    sk = m.skeleton
    _, rotations, lift = motion.sample("chin_reach")
    q, root = placing.place_clip(m, motion, "chin_reach", rotations, lift)
    for side in ("_r", "_l"):
        palm, hand = motion.anchors["palm" + side], sk.index("hand" + side)
        first = pose.world_matrices(sk, q[0], root[0])
        along = first[hand, :3, :3].T @ X  # the bar's axis in the hand at the start
        rolled = 0.0
        for f in range(len(q)):
            world = pose.world_matrices(sk, q[f], root[f])
            assert np.linalg.norm(palm.at(sk, m.layers, world) - palm.at(sk, m.layers, first)) < 1e-6, f
            assert np.allclose(world[hand, :3, :3] @ along, X, atol=1e-8), f
            rolled = max(rolled, turned_by(world[hand, :3, :3], first[hand, :3, :3]))
        assert rolled > 20  # degrees: from the hang to the top the hand turns about the bar


def test_arms_that_reach_the_end_of_their_range_on_a_bar_hold_the_figure_still_where_the_keys_stop(armed, monkeypatch):
    # the fixture's turn into the hang behind the body, held a second (ADR 41): the root and the arms are solved
    # together in every frame of that second; turned about the root joint, the figure crept 91 mm off the bar in it
    m, motion = armed
    sk = m.skeleton
    path = DATA / "shoulder_behind.yaml"
    # with the end of the range at 118 behind the trunk, 12 short of the pose, the arms alone no longer reach the bar
    ranges = copy.deepcopy(limits.load(sk))
    for joint in ("upper_arm_r", "upper_arm_l"):
        ranges[joint]["flexion"]["limit"][0] = -118
    monkeypatch.setattr(limits, "load", lambda *_: ranges)
    behind = motion_of(m, path)
    solves, whole = [], limbs._whole
    monkeypatch.setattr(limbs, "_whole", lambda *a: solves.append(1) or whole(*a))
    _, rotations, lift = behind.sample("into_hang_behind")
    q, root = placing.place_clip(m, behind, "into_hang_behind", rotations, lift)
    keys = [key[0] for key in behind.clips["into_hang_behind"]["keys"]]
    held = round(keys[-2] * pose.FPS)
    assert len(q) - held == 31 and len(solves) > 31
    mass = masses.Mass(sk)
    centre = np.array([mass.centre(pose.world_matrices(sk, q[f], root[f])) for f in range(held, len(q))])
    # a micrometre: each frame of the hold solves to where the one before lay (it crept 91 mm in that second before)
    assert np.linalg.norm(root[held:] - root[held], axis=1).max() < 1e-6
    assert np.linalg.norm(centre - centre[0], axis=1).max() < 1e-6


@pytest.mark.parametrize(
    "name, problem",
    [
        ("bar_far", r"pose bar_far: upper_arm_r cannot reach: palm_r ends \d+\.\d mm off its target within the limits"),
        ("legs_far", r"pose legs_far: thigh_r cannot reach: (heel|ball)_r ends \d+\.\d mm off its target"),
    ],
)
def test_a_limb_that_cannot_reach_says_so_instead_of_bending_anywhere(armed, name, problem):
    m, motion = armed
    with pytest.raises(ValueError, match=problem):
        placing.place_pose(m, motion, name)
