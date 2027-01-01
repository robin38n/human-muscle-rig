import copy
import functools
from dataclasses import replace

import numpy as np
import pytest

from pipeline import (
    anchors,
    jsontext,
    limbs,
    limits,
    masses,
    native,
    placing,
    pose,
    props,
)
from pipeline.paths import BUILD
from tests.baked import DATA, motion_of, turned_by

X, Y = np.eye(3)[:2]


@pytest.fixture(scope="module")
def squat(m):
    return m, motion_of(m, DATA / "squat_of_two.yaml")


def feet(m, motion, q, root):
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
    pinned = placed[0][0]
    assert max(np.abs(p - pinned).max() for p, _ in placed) < 2e-5
    assert max(r.max() for _, r in placed) < 1e-4
    ranges = limits.load(sk)
    for frame in q:
        for joint in ("thigh_r", "shin_r", "foot_r", "thigh_l", "shin_l", "foot_l"):
            angles = pose.decompose(sk.axes[joint], frame[sk.index(joint)])
            for name, angle in angles.items():
                low, high = ranges[joint][name]["limit"]
                if joint.startswith("shin") and name == "rotation":
                    share = min(1.0, max(0.0, angles["flexion"]) / 90)
                    low, high = low * share, high * share
                assert low - 1e-6 <= angle <= high + 1e-6, (joint, name, angle)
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
    assert feet(m, motion, q, root)[1].max() > 0.5


CROUCHED = """
poses:
  crouched:
    hold: {heel: floor, ball: floor}
    reach: [thigh]
    upper_arm: {flexion: 90}
    thigh: {flexion: 129, abduction: 24.6, rotation: 7}
    shin: {flexion: 148, rotation: 22}
    foot: {dorsiflexion: 17.6, inversion: 10.5}
  twisted:
    base: crouched
    thigh: {flexion: 120, abduction: 15}
    shin: {flexion: 140, rotation: 40}
    foot: {dorsiflexion: 40, inversion: -15}
  sinking:
    base: crouched
    thigh: {flexion: 120, abduction: 25, rotation: 10}
    shin: {flexion: 135, rotation: 25}
    foot: {dorsiflexion: 15, inversion: 10}
"""


def test_a_leg_bent_right_up_finds_the_floor_without_turning_its_shin_into_the_thigh_bone(m, tmp_path):
    path = tmp_path / "crouched.yaml"
    path.write_text(CROUCHED)
    motion, together = motion_of(m, path), limits.Together(m.skeleton)
    for name in ("crouched", "sinking"):
        q, root = placing.place_pose(m, motion, name)
        assert feet(m, motion, q, root)[1].max() < 1e-4, name
        past = together.breaches(together.excess_of(q[None])[0], slack=1e-3)
        assert not [breach for breach in past if breach.rule == "knee_rotation"], name
    with pytest.raises(ValueError, match="thigh_r cannot reach"):
        placing.place_pose(m, motion, "twisted")


ARMS = """
poses:
  plank_reach: {base: plank, reach: [upper_arm], upper_arm_r: {flexion: 6}}
  plank_straight:
    base: flat_hand
    hold: {flat_palm: floor, ball: floor}
    root: {flexion: 72}
    scapula: {protraction: 5}
    upper_arm: {flexion: 69.1, abduction: 4.6, rotation: -31.4}
    radius: {supination: -144.5}
    hand: {flexion: -91.1, deviation: -2.5}
    thigh: {rotation: -25}
    toes: {extension: 69.1}
    reach: [upper_arm]
    forearm: {flexion: 1}
  arms_up:
    base: stand
    setup: pullup_bar
    hold: {palm: bar, heel: floor, ball: floor}
    reach: [upper_arm]
    upper_arm: {flexion: 160}
    forearm: {flexion: 20}
  bar_far: {base: stand, setup: pullup_bar, hold: {palm: bar, heel: floor, ball: floor}, reach: [upper_arm]}
  legs_far: {base: stand, setup: pullup_bar, hold: {palm: bar, heel: floor, ball: floor}, reach: [thigh]}
clips:
  push_reach:
    keys:
      - [0.0, push_up_top, {hold: {flat_palm: floor, ball: floor}, reach: [upper_arm]}]
      - [1.0, push_up_bottom]
      - [2.0, push_up_top]
  push_pins:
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
    turn, root = placing.placement(sk, m.layers, q, lift, fixed, reach=anchors.pose_reach(motion, "plank_reach"))
    rigid = pose.world_matrices(sk, pose.turned(q, turn), root)
    placed, at = placing.place_pose(m, motion, "plank_reach")
    assert np.array_equal(at, root)
    world = pose.world_matrices(sk, placed, at)
    for side in ("_r", "_l"):
        palm, hand = A["flat_palm" + side], sk.index("hand" + side)
        assert abs(palm.at(sk, m.layers, rigid)[1]) > 2e-4
        assert abs(palm.at(sk, m.layers, world)[1]) < 1e-9
        assert np.allclose(world[hand, :3, :3].T @ Y, rigid[hand, :3, :3].T @ Y, atol=1e-9)


def test_the_angles_read_from_limbs_that_reach_make_the_turns_they_were_bent_to(armed):
    m, motion = armed
    sk, held = m.skeleton, anchors.held(anchors.pose_hold(motion, "plank_reach")[1], motion.anchors)
    q, _ = placing.place_pose(m, motion, "plank_reach")
    reach = anchors.pose_reach(motion, "plank_reach")
    read = placing.bent(sk, q, reach, held)
    assert [*read] == [joint + side for side in ("_r", "_l") for joint in ("upper_arm", "forearm", "radius", "hand")]
    for joint, angles in read.items():
        own = [q[sk.index(joint)]]
        if joint.startswith("upper_arm"):
            girdle = pose.girdle(sk, sk.config["drivers"]["shoulder_rhythm"], joint[-2:])
            own = [*(q[above] for above in girdle), *own]
        assert abs(motion._compose(joint, angles) @ functools.reduce(pose.qmul, own)) == pytest.approx(1, abs=1e-12)
    assert placing.bent(sk, q, reach, [anchor for anchor in held if anchor.name.startswith("ball")]) == {}


def test_an_elbow_straightens_as_the_bar_goes_up_and_never_bends_back(armed):
    m, motion = armed
    sk, motion = m.skeleton, copy.copy(motion)
    bar, bent = motion.setups["pullup_bar"]["bar"], []
    with pytest.raises(ValueError, match="arms_up: upper_arm_[rl] cannot reach"):
        for up in np.arange(1.8, 2.3, 0.005):
            motion.setups = {"pullup_bar": {"bar": replace(bar, at=(0.0, up, -0.03))}}
            q, _ = placing.place_pose(m, motion, "arms_up")
            bent.append([pose.decompose(sk.axes[e], q[sk.index(e)])["flexion"] for e in ("forearm_r", "forearm_l")])
    assert len(bent) > 10 and bent[0][0] > 5
    assert np.min(bent) > -1e-6 and np.allclose(bent[-1], 0, atol=1e-6)


def _higher_bars(m, motion):
    sk, motion = m.skeleton, copy.copy(motion)
    bar = motion.setups["pullup_bar"]["bar"]
    hands = [motion.anchors["palm_" + side] for side in ("r", "l")]
    turns, bends, grips, targets = [], [], [], []
    for up in np.arange(1.8, 1.94, 0.005):
        motion.setups = {"pullup_bar": {"bar": replace(bar, at=(0.0, up, -0.03))}}
        q, root = placing.place_pose(m, motion, "arms_up")
        setup, hold = anchors.pose_hold(motion, "arms_up")
        held = anchors.held(hold, motion.anchors, motion.setups[setup])
        timeline = [(0, held, anchors.pose_reach(motion, "arms_up"))]
        local, lift = motion.local("arms_up")
        clip, roots = placing.roots(
            sk, m.layers, np.stack([local, local]), np.repeat(lift, 2), timeline, limits.load(sk)
        )
        assert np.allclose(clip, q, rtol=0, atol=1e-10)
        assert np.allclose(roots, root, rtol=0, atol=1e-10)
        world = pose.world_matrices(sk, q, root)
        right, left = [palm.at(sk, m.layers, world) for palm in hands]
        assert right[0] < 0 < left[0]
        grips.append([right[0], left[0]])
        for hand in (right, left):
            assert np.linalg.norm(hand[1:] - [up, -0.03]) < limbs.REACH_MISS
        turns.append(q)
        targets.append({"height": float(up), "root": np.round(root, 7), "placed": np.round(q, 7)})
        bends.append([pose.decompose(sk.axes[e], q[sk.index(e)])["flexion"] for e in ("forearm_r", "forearm_l")])
    together = limits.Together(sk)
    assert not together.breaches(together.excess_of(np.stack(turns)).max(axis=0))
    assert np.all(np.diff(bends, axis=0) <= 1e-6)
    assert np.ptp(grips, axis=0).max() < limbs.REACH_MISS
    return targets


def test_a_higher_bar_keeps_the_hands_apart_and_the_bend_within_the_arm_and_wrist_limits(armed):
    _, motion = armed
    targets = _higher_bars(*armed)
    fixture = {"rotations": np.round(motion.local("arms_up")[0], 7), "targets": targets}
    (BUILD / "verify").mkdir(parents=True, exist_ok=True)
    (BUILD / "verify" / "higher-bars.json").write_text(jsontext.dumps(fixture) + "\n", encoding="utf-8")


def test_a_free_initial_grip_keeps_the_hands_steady_as_the_bar_rises(armed):
    m, motion = armed
    free = {name: v for name, v in motion.poses["arms_up"].items() if name != "hang"}
    _higher_bars(m, motion.replaced(poses={"arms_up": free}))


STEP = """mod algebra;
mod figure;
mod handed;
mod holding;
mod morphs;
mod points;
mod reaching;
mod regions;
mod resting;
mod shapes;
mod tiles;

use handed::{Filled, Given};

#[unsafe(no_mangle)]
pub extern "C" fn step(
    columns: Given<f64>,
    off: Given<f64>,
    toward: Given<f64>,
    ends: Given<f64>,
    mut out: Filled<f64>,
) {
    let (low, high) = ends.split_at(out.len());
    out.copy_from_slice(&reaching::step(&columns, &off, &toward, low, high));
}
"""


def test_a_turn_that_moves_nothing_held_but_for_rounding_stays_out_of_a_step(tmp_path):
    (tmp_path / "asked.rs").write_text(STEP)
    moved = np.array([[1.0, 1.0, 0.0], [0.0, 6e-9, 0.0], [0.0, 0.0, 0.02]])
    given = np.ascontiguousarray(moved.T), np.array([0.2, 0.1, 0.001]), np.zeros(3), np.repeat([-5.0, 5.0], 3)
    native.compiled("asked", "step", tmp_path)(*given, step := np.empty(3))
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
    assert worst["push_stiff", "flat_palm"] > 1e-3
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
        along = first[hand, :3, :3].T @ X
        rolled = 0.0
        for f in range(len(q)):
            world = pose.world_matrices(sk, q[f], root[f])
            assert np.linalg.norm(palm.at(sk, m.layers, world) - palm.at(sk, m.layers, first)) < 1e-6, f
            assert np.allclose(world[hand, :3, :3] @ along, X, atol=1e-8), f
            rolled = max(rolled, turned_by(world[hand, :3, :3], first[hand, :3, :3]))
        assert rolled > 5


@pytest.mark.parametrize(
    "shoulder, elbow, rule",
    [
        ({"flexion": 90, "rotation": 90}, 90, "arm_turn"),
        ({"flexion": 178, "abduction": -10.5}, 150, "triceps"),
    ],
)
def test_a_palm_already_on_its_pin_still_needs_a_possible_arm(armed, shoulder, elbow, rule):
    m, motion = armed
    sk, palm = m.skeleton, motion.anchors["palm_r"]
    q = motion.solve({"upper_arm_r": shoulder, "forearm_r": {"flexion": elbow}})
    world = pose.world_matrices(sk, q)
    fixed = [(palm, props.Target("point", palm.at(sk, m.layers, world)))]
    timeline = [(0, dict(fixed), [sk.index("upper_arm_r")])]
    with pytest.raises(ValueError, match=f"upper_arm_r cannot reach: the arm exceeds {rule}"):
        placing.roots(sk, m.layers, q[None], [0.0], timeline, limits.load(sk))


def test_reaching_both_palms_on_a_bar_cannot_take_a_shoulder_past_its_lift(armed):
    m, motion = armed
    sk = m.skeleton
    hang = {
        f"{joint}_{side}": turns
        for side in ("r", "l")
        for joint, turns in {
            "upper_arm": {"flexion": 168.4, "abduction": -5.3},
            "radius": {"supination": -3.3},
            "hand": {"flexion": 2.9, "deviation": -18.8},
            "foot": {"dorsiflexion": -20},
        }.items()
    }
    bent = {**hang, "upper_arm_r": {"flexion": 240, "rotation": 60}, "forearm_r": {"flexion": 150}}
    bar = props.Target("line", np.array([0.0, 2.3, 0.0]), X)
    held = {motion.anchors["palm_r"]: bar, motion.anchors["palm_l"]: bar}
    timeline = [(0, held, [sk.index("upper_arm_r"), sk.index("upper_arm_l")])]
    q = np.stack([motion.solve(hang), motion.solve(bent)])
    with pytest.raises(ValueError, match=r"frame 1\): upper_arm_l cannot reach: the arm exceeds arm_lift"):
        placing.roots(sk, m.layers, q, [0.0, 0.0], timeline, limits.load(sk))


def test_arms_that_reach_the_end_of_their_range_on_a_bar_hold_the_figure_still_where_the_keys_stop(armed, monkeypatch):
    m, motion = armed
    sk = m.skeleton
    path = DATA / "shoulder_behind.yaml"
    ranges = copy.deepcopy(limits.load(sk))
    for joint in ("upper_arm_r", "upper_arm_l"):
        ranges[joint]["flexion"]["limit"][0] = -95
    monkeypatch.setattr(limits, "load", lambda *_: ranges)
    behind = motion_of(m, path)
    _, rotations, lift = behind.sample("into_hang_behind")
    q, root = placing.place_clip(m, behind, "into_hang_behind", rotations, lift)
    keys = [key[0] for key in behind.clips["into_hang_behind"]["keys"]]
    held = round(keys[-2] * pose.FPS)
    assert len(q) - held == 31
    mass = masses.Mass(sk)
    centre = np.array([mass.centre(pose.world_matrices(sk, q[f], root[f])) for f in range(held, len(q))])
    assert np.linalg.norm(root[held:] - root[held], axis=1).max() < 1e-6
    assert np.linalg.norm(centre - centre[0], axis=1).max() < 1e-6
    monkeypatch.undo()
    free, _ = placing.place_clip(m, behind, "into_hang_behind", rotations, lift)
    assert np.abs(q[held:] - free[held:]).max(axis=(1, 2)).min() > 1e-2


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
