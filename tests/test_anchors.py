import json

import jsonschema
import numpy as np
import pytest

from pipeline import anchors, check_run, motionfile, placing, pose, props, verify
from pipeline.anchors import PIN, Anchor
from pipeline.paths import ROOT
from pipeline.props import Target
from tests.shapes import armed_model, armed_skeleton, tiny_model

X, Y = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
REST = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
HAND = Anchor("hand", joint=2, offset=(0.0, 0.3, 0.0))  # the top of the column, at y = 0.9
FOOT = Anchor("foot", joint=0)  # the root joint, at the origin
BASE = Anchor("base", region=(0,))  # the lower part of the column, bound to the root joint


def place(q=REST, **more):
    m = tiny_model()  # a column from y = 0 to 0.9 on joints at y = 0, 0.3 and 0.6
    turn, root = placing.placement(m.skeleton, m.layers, q, **more)
    assert np.array_equal(turn, pose.IDENTITY)  # a translation meets these holds, or no turn would meet them better
    return root


def bent(degrees):
    q = REST.copy()
    q[1] = pose.quat((1, 0, 0), degrees)
    return q


def test_without_a_hold_the_figure_is_set_on_the_floor():
    m = tiny_model()
    q = REST.copy()
    q[0] = pose.quat((0, 0, 1), 180)
    assert np.allclose(place(q), placing.floor_offset(m.skeleton, m.layers, q))
    assert np.allclose(place(q, lift=0.2), [0, 1.1, 0], atol=1e-3)


def test_a_point_brings_the_anchor_there():
    assert np.allclose(place(held=[(HAND, Target("point", np.array([0.2, 2.0, -0.1])))]), [0.2, 1.1, -0.1])


def test_on_a_bar_the_figure_hangs_at_its_height_and_keeps_its_place_along_it():
    bar = Target("line", np.array([0.5, 2.0, 0.1]), X)
    assert np.allclose(place(held=[(HAND, bar)]), [0, 1.1, 0.1])
    assert np.allclose(place(held=[(HAND, bar)], near=(0.3, 9.0, 9.0)), [0.3, 1.1, 0.1])


def test_a_plane_holds_a_point_or_the_lowest_part_of_a_region():
    top = Target("plane", np.array([5.0, 0.5, 5.0]), Y)  # the top of a box at y = 0.5
    assert np.allclose(place(held=[(HAND, top)]), [0, -0.4, 0])
    assert np.allclose(place(held=[(BASE, top)]), [0, 0.5, 0])
    # bent over at the middle joint, the root's part of the column still stands on it
    assert np.allclose(place(bent(120), held=[(BASE, top)]), [0, 0.5, 0])
    wall = Target("plane", np.array([0.0, 0.0, -0.3]), np.array([0.0, 0.0, 1.0]))
    assert np.allclose(place(held=[(BASE, wall), (BASE, top)]), [0, 0.5, -0.25])  # its back against the wall


def test_a_point_with_within_rests_on_a_plane_with_the_part_of_its_region_near_it():
    lying = REST.copy()
    lying[0] = pose.quat((1, 0, 0), 90)  # the column lies along z, 5 cm either side of the floor's level
    top = Target("plane", np.zeros(3), Y)
    point = Anchor("top", joint=2, offset=(0.0, 0.3, 0.0), region=(2,))  # the middle of the top face
    near = Anchor("top", joint=2, offset=(0.0, 0.3, 0.0), region=(2,), within=0.1)  # its corners are 7 cm away
    assert np.allclose(place(lying, held=[(point, top)]), [0, 0, 0])
    assert np.allclose(place(lying, held=[(near, top)]), [0, 0.05, 0])  # the lowest corner on the floor
    on_a_point = Target("point", np.array([0.0, 1.0, 0.0]))
    assert np.allclose(place(lying, held=[(near, on_a_point)]), place(lying, held=[(point, on_a_point)]))


def test_a_region_rests_only_on_a_plane():
    with pytest.raises(ValueError, match="only rest on a plane"):
        place(held=[(BASE, Target("line", np.zeros(3), X))])


def test_holds_that_a_translation_cannot_all_meet_share_what_is_left():
    m = tiny_model()
    held = [(HAND, Target("point", np.array([0.0, 2.0, 0.0]))), (FOOT, Target("point", np.array([0.0, 1.0, 0.0])))]
    root = place(held=held)  # hand and foot are 0.9 apart, their targets 1.0
    assert np.allclose(root, [0, 1.05, 0])
    world = pose.world_matrices(m.skeleton, REST, root)
    for anchor, target in held:
        assert np.isclose(target.miss(anchor.at(m.skeleton, m.layers, world)), 0.05)


FLOOR = Target("plane", np.zeros(3), Y)
MET = placing.MET  # the turn is solved until every hold is met this closely


def lying(degrees=80.0, turn=pose.IDENTITY):
    """The column tipped forward about its foot, `turn` on top."""
    q = REST.copy()
    q[0] = pose.qmul(turn, pose.quat((1, 0, 0), degrees))
    return q


def placed(q, held, **more):
    m = tiny_model()
    turn, root = placing.placement(m.skeleton, m.layers, q, held=held, **more)
    world = pose.world_matrices(m.skeleton, pose.turned(q, turn), root)
    return turn, root, {anchor.name: anchor.at(m.skeleton, m.layers, world) for anchor, _ in held}


def same_rotation(a, b):
    return np.isclose(abs(np.dot(a, b)), 1.0)


def test_held_at_two_places_the_figure_turns_about_its_root_until_both_are_met():
    # tipped 80 degrees, the top of the column is 16 cm above the floor; no translation puts both ends on it
    turn, root, at = placed(lying(80), [(HAND, FLOOR), (FOOT, FLOOR)])
    assert same_rotation(turn, pose.quat((1, 0, 0), 10))
    assert np.allclose(root, 0, atol=MET)
    assert np.allclose(at["hand"], [0, 0, 0.9], atol=MET) and np.allclose(at["foot"], 0, atol=MET)


def test_pins_that_a_translation_cannot_meet_are_met_by_a_turn():
    target = np.array([0.9 * np.sin(np.radians(30)), 0.05, 0.9 * np.cos(np.radians(30))])
    held = [(HAND, Target("point", target)), (FOOT, Target("point", np.array([0.0, 0.05, 0.0])))]
    turn, root, at = placed(lying(80), held)
    assert np.allclose(at["hand"], target, atol=MET) and np.allclose(at["foot"], [0, 0.05, 0], atol=MET)
    assert np.allclose(root, [0, 0.05, 0], atol=MET)  # the foot is the root joint: it does not move with the turn


def test_no_turn_about_the_line_through_its_holds_wins_a_hair():
    # the column upright on three points; the middle one, 0.1 mm off its axis, is held on the other side of it
    middle = Anchor("middle", joint=1, offset=(1e-4, 0.0, 0.0))
    held = [(HAND, Target("point", 0.9 * Y)), (FOOT, Target("point", 0 * Y))]
    turn, _, _ = placed(REST, [*held, (middle, Target("point", np.array([0.0, 0.3, 1e-4])))])
    assert 2 * np.degrees(np.linalg.norm(turn[:3])) < 0.1


def test_in_directions_no_hold_fixes_the_figure_keeps_the_turn_it_was_given():
    # lying on the floor fixes the tilt, not where the column points across the floor
    yaw = pose.quat((0, 1, 0), 30)
    turn, _, at = placed(lying(80), [(HAND, FLOOR), (FOOT, FLOOR)], turn=yaw)
    assert np.allclose(at["hand"], 0.9 * np.array([np.sin(np.radians(30)), 0, np.cos(np.radians(30))]), atol=MET)
    assert same_rotation(turn, pose.qmul(yaw, pose.quat((1, 0, 0), 10)))


def test_a_turn_applies_on_top_of_the_roots_own_rotation_and_none_leaves_the_rotations_as_they_are():
    q = lying(80)
    assert pose.turned(q, pose.IDENTITY) is q
    got = pose.turned(q, pose.quat((1, 0, 0), 10))
    assert same_rotation(got[0], pose.quat((1, 0, 0), 90)) and np.array_equal(got[1:], q[1:]) and got is not q


def test_the_turn_stops_when_the_worst_hold_comes_no_closer(monkeypatch):
    # a held point that jumps by 10 um from one look to the next, as a lowest point flipping between two vertices
    translation, looks = placing._translation, []

    def flipping(*args):
        root, points, *rest = translation(*args)
        looks.append(0)
        points[0] += [0, 1e-5 * (len(looks) % 2), 0]
        return root, points, *rest

    held = [(HAND, FLOOR), (FOOT, FLOOR)]
    steady = placed(lying(80), held)
    monkeypatch.setattr(placing, "_translation", flipping)
    turn, root, _ = placed(lying(80), held)
    assert len(looks) < 10 < placing.TURNS
    assert same_rotation(turn, steady[0]) and np.allclose(root, steady[1], atol=1e-4)


def test_pinned_hands_and_feet_keep_the_figure_in_place_however_the_pose_tips_it():
    m = tiny_model()
    rotations = np.array([lying(a) for a in (80, 80, 85, 70, 80)])
    timeline = [(0, {HAND: FLOOR, FOOT: FLOOR}), (1, {HAND: PIN, FOOT: PIN})]
    turned, root = placing.roots(m.skeleton, m.layers, rotations, np.zeros(5), timeline)
    for q, t in zip(turned, root):
        world = pose.world_matrices(m.skeleton, q, t)
        assert np.allclose(HAND.at(m.skeleton, m.layers, world), [0, 0, 0.9], atol=MET)
        assert np.allclose(FOOT.at(m.skeleton, m.layers, world), 0, atol=MET)
        assert same_rotation(q[0], pose.quat((1, 0, 0), 90))  # the root, whatever the pose said, lies flat


def clip(angles):
    m = tiny_model()
    return m, np.array([bent(a) for a in angles])


def test_a_clip_without_holds_is_set_on_the_floor_frame_by_frame():
    m, rotations = clip([0, 90, 180])
    lift = np.array([0.0, 0.1, 0.0])
    turned, got = placing.roots(m.skeleton, m.layers, rotations, lift)
    assert turned is rotations
    want = [placing.floor_offset(m.skeleton, m.layers, q, h) for q, h in zip(rotations, lift)]
    assert np.array_equal(got, want)


def test_a_hand_on_a_bar_stays_there_while_the_figure_bends():
    m, rotations = clip([0, 30, 60])
    bar = Target("line", np.array([0.0, 2.0, 0.0]), X)
    turned, got = placing.roots(m.skeleton, m.layers, rotations, np.zeros(3), [(0, {HAND: bar})])
    assert np.array_equal(turned, rotations)  # one hand on a bar: the translation alone holds it
    for q, root in zip(rotations, got):
        hand = HAND.at(m.skeleton, m.layers, pose.world_matrices(m.skeleton, q, root))
        assert np.allclose(hand, [0, 2.0, 0])
    assert got[2, 1] > got[0, 1]  # the bent column is shorter, so its root hangs higher


def test_a_pin_keeps_an_anchor_where_it_was_when_its_hold_began():
    m, rotations = clip([0, 30, 60, 30])
    bar = Target("line", np.array([0.0, 2.0, 0.0]), X)

    def hand(f, root):
        return HAND.at(m.skeleton, m.layers, pose.world_matrices(m.skeleton, rotations[f], root))

    # pinned from the start: the hand stays where the floor rule put it in the first frame
    got = placing.roots(m.skeleton, m.layers, rotations, np.zeros(4), [(0, {HAND: PIN})])[1]
    assert np.allclose(got[0], [0, 0, 0])
    assert all(np.allclose(hand(f, got[f]), [0, 0.9, 0]) for f in range(4))
    # on the bar first, pinned from frame 2 on: the pin takes the place the bar had left the hand in
    got = placing.roots(m.skeleton, m.layers, rotations, np.zeros(4), [(0, {HAND: bar}), (2, {HAND: PIN})])[1]
    assert all(np.allclose(hand(f, got[f]), [0, 2.0, 0]) for f in range(4))
    # a pin that goes on into the next hold is not taken anew
    again = placing.roots(m.skeleton, m.layers, rotations, np.zeros(4), [(0, {HAND: PIN}), (2, {HAND: PIN})])[1]
    assert np.allclose(again, placing.roots(m.skeleton, m.layers, rotations, np.zeros(4), [(0, {HAND: PIN})])[1])
    # the foot let go and pinned anew stays where the hand's pin had brought it
    got = placing.roots(m.skeleton, m.layers, rotations, np.zeros(4), [(0, {HAND: PIN}), (2, {FOOT: PIN})])[1]
    assert np.allclose(got[3], got[2]) and not np.allclose(got[2], got[0])


def test_a_baked_clip_is_held_to_its_holds_frame_by_frame_and_to_two_where_they_change():
    m, rotations = clip([0, 30, 60, 30])
    sk, named = m.skeleton, {"hand": HAND, "foot": FOOT}
    line = {"kind": "line", "prop": "bar", "point": [0.0, 2.0, 0.0], "axis": [1.0, 0.0, 0.0]}
    holds = [{"time": 0.0, "hold": {"hand": line}}, {"time": 2 / 30, "hold": {"hand": {"kind": "pin"}}}]
    bar = Target("line", np.array([0, 2.0, 0]), X)
    root = placing.roots(sk, m.layers, rotations, np.zeros(4), [(0, {HAND: bar})])[1]
    held = anchors.clip_frames(sk, rotations, root, holds, named, {})
    assert [[(a.name, t.kind, on) for a, t, on in frame.targets] for frame in held] == [
        [("hand", "line", "bar")],
        [("hand", "line", "bar")],
        [("hand", "line", "bar"), ("hand", "point", None)],  # the bar still counts where the pin begins
        [("hand", "point", None)],
    ]
    assert np.allclose(held[3].targets[0][1].point, [0, 2.0, 0])  # the pin is where the baked clip had the hand
    assert [frame.hold for frame in held] == [holds[0]["hold"]] * 2 + [holds[1]["hold"]] * 2  # the last begun
    assert anchors.clip_frames(sk, rotations, root, [], named, {}) == [anchors.HeldFrame()] * 4


ANCHORS = """
anchors:
  grip:
    joint: forearm
    at: [-0.05, -0.3, 0.0]
    region: [forearm]
  chest: {joint: trunk, at: [0.0, 0.1, 0.1]}
  arms: {region: [arm, forearm]}
  seat: {region: [trunk, arm]}
"""
SETUPS = """
setups:
  rack:
    props:
      - {id: bar, kind: cylinder, axis: x, radius: 0.02, length: 1.0, at: [0.0, 2.0, 0.1]}
      - {id: box, kind: box, size: [0.4, 0.5, 0.4], at: [0.0, 0.25, 0.0]}
"""


def rig_anchors(tmp_path, sk):
    path = tmp_path / "anchors.yaml"
    path.write_text(ANCHORS)
    return anchors.load(sk, path)


def test_anchors_exist_for_both_sides_of_a_paired_joint_as_mirror_images(tmp_path):
    sk = armed_skeleton()
    found = rig_anchors(tmp_path, sk)
    assert list(found) == ["body", "grip_r", "grip_l", "chest", "arms_r", "arms_l", "seat"]
    assert found["grip_r"] == Anchor("grip_r", sk.index("forearm_r"), (-0.05, -0.3, 0.0), (sk.index("forearm_r"),))
    assert found["grip_l"] == Anchor("grip_l", sk.index("forearm_l"), (0.05, -0.3, 0.0), (sk.index("forearm_l"),))
    assert found["arms_l"].joint is None and found["arms_l"].region == (sk.index("arm_l"), sk.index("forearm_l"))
    # a region that mixes midline and paired joints is one anchor with both twins
    assert found["seat"].region == (sk.index("trunk"), sk.index("arm_r"), sk.index("arm_l"))
    assert found["body"].region == tuple(range(len(sk.names)))
    listed = anchors.describe(sk, found)
    assert listed["grip_l"] == {"joint": "forearm_l", "offset": [0.05, -0.3, 0.0], "region": ["forearm_l"]}
    assert listed["arms_r"] == {"region": ["arm_r", "forearm_r"]}
    assert anchors.listed(sk, listed) == found


def test_within_is_read_listed_and_needs_a_point_and_a_region(tmp_path):
    sk = armed_skeleton()
    path = tmp_path / "anchors.yaml"
    path.write_text("anchors:\n  tip: {joint: forearm, at: [0.0, -0.3, 0.0], region: [forearm], within: 0.05}\n")
    found = anchors.load(sk, path)
    assert found["tip_l"] == Anchor("tip_l", sk.index("forearm_l"), (0.0, -0.3, 0.0), (sk.index("forearm_l"),), 0.05)
    listed = anchors.describe(sk, found)
    assert listed["tip_r"]["within"] == 0.05 and "within" not in anchors.describe(sk, {"body": found["body"]})["body"]
    assert anchors.listed(sk, listed) == found
    for spec in (
        "{joint: forearm, within: 0.05}",
        "{region: [forearm], within: 0.05}",
        "{joint: forearm, region: [arm], within: 0}",
    ):
        path.write_text(f"anchors:\n  bad: {spec}\n")
        with pytest.raises(ValueError, match="`within` takes a point, a region and a distance"):
            anchors.load(sk, path)


FACING = """
anchors:
  grip:
    joint: forearm
    at: [-0.03, -0.15, 0.0]
    facing: [-2.0, 0.0, 0.0]
    region: [forearm]
    within: 0.05
  side:
    joint: trunk
    at: [-0.35, -0.45, 0.0]
    facing: [-1.0, 0.0, 0.0]
    region: [trunk]
    within: 0.05
"""


def test_a_facing_is_a_unit_direction_mirrored_for_the_left_twin_and_a_point_off_the_middle_has_twins(tmp_path):
    sk = armed_skeleton()
    path = tmp_path / "anchors.yaml"
    path.write_text(FACING)
    found = anchors.load(sk, path)
    assert found["grip_r"].facing == (-1.0, 0.0, 0.0) and found["grip_l"].facing == (1.0, 0.0, 0.0)
    # the trunk has no twins, but a point off its middle does (the sit bones on the pelvis)
    assert found["side_r"].joint == found["side_l"].joint == sk.index("trunk")
    assert found["side_l"].offset == (0.35, -0.45, 0.0) and found["side_l"].facing == (1.0, 0.0, 0.0)
    listed = anchors.describe(sk, found)
    assert listed["grip_r"]["facing"] == [-1.0, 0.0, 0.0] and "facing" not in listed["body"]
    assert anchors.listed(sk, listed) == found
    for spec in ("{region: [forearm], facing: [1, 0, 0]}", "{joint: forearm, facing: [0, 0, 0]}"):
        path.write_text(f"anchors:\n  bad: {spec}\n")
        with pytest.raises(ValueError, match="`facing` takes a point and a direction"):
            anchors.load(sk, path)


def test_a_place_held_on_another_of_the_body_moves_nothing_and_the_check_measures_how_far_off_it_is(tmp_path):
    m = armed_model()
    sk = m.skeleton
    (tmp_path / "anchors.yaml").write_text(FACING)
    (tmp_path / "motion.yaml").write_text("poses: {free: {}, touching: {hold: {grip: {anchor: side}}}}\n")
    motion = pose.Motion(sk, tmp_path / "motion.yaml", anchors=anchors.load(sk, tmp_path / "anchors.yaml"))
    hold = anchors.pose_hold(motion, "touching")[1]
    assert hold == {"grip_r": {"kind": "body", "anchor": "side_r"}, "grip_l": {"kind": "body", "anchor": "side_l"}}
    frame = anchors.pose_frame(hold, motion.anchors)
    assert frame.targets == ()  # the root does not move for it
    assert frame.touches == ((motion.anchors["grip_r"], motion.anchors["side_r"]),) + (
        (motion.anchors["grip_l"], motion.anchors["side_l"]),
    )
    q, root = placing.place_pose(m, motion, "touching")
    assert np.allclose(root, placing.place_pose(m, motion, "free")[1])
    world = pose.world_matrices(sk, q, root)
    grip, side = motion.anchors["grip_r"], motion.anchors["side_r"]
    off = np.linalg.norm(side.surface(sk, m.layers, world) - grip.at(sk, m.layers, world), axis=1).min()
    ok, detail = verify.check_anchors(m, motion.anchors, {}, *check_run.held(motion, {"touching": (q, root)}, []))
    assert not ok and f"grip_r off side_r by {off * 1000:.1f} mm (limit 5)" in detail
    assert "grip_r faces away from side_r" in detail  # both face the body's right


def test_a_region_takes_the_in_between_joints_of_its_joints_along():
    from tests.test_pose_skin import eased_skeleton

    sk = eased_skeleton(2)  # trunk, limb, limb_ease1, limb_ease2, tip
    assert anchors._region(sk, ["limb"], "") == (1, 2, 3)


def written(tmp_path, sk, poses, clips="{}"):
    path = tmp_path / "motion.yaml"
    path.write_text(f"{SETUPS}\nposes: {poses}\nclips: {clips}\n")
    return pose.Motion(sk, path, anchors=rig_anchors(tmp_path, sk))


def test_a_hold_names_anchors_and_where_the_setup_holds_them(tmp_path):
    sk = armed_skeleton()
    hold = "{grip: bar, chest: {prop: bar, at: 0.25}, arms_r: {prop: box, face: front}, seat: floor}"
    motion = written(tmp_path, sk, f"{{hang: {{setup: rack, hold: {hold}}}}}")
    setup, described = anchors.pose_hold(motion, "hang")
    line = {"kind": "line", "prop": "bar", "point": [0.0, 2.0, 0.1], "axis": [1.0, 0.0, 0.0]}
    assert setup == "rack"
    assert described == {
        "grip_r": line,
        "grip_l": line,
        "chest": {"kind": "point", "prop": "bar", "point": [0.25, 2.0, 0.1]},
        "arms_r": {"kind": "plane", "prop": "box", "point": [0.0, 0.25, 0.2], "normal": [0.0, 0.0, 1.0]},
        "seat": {"kind": "plane", "prop": "floor", "point": [0.0, 0.0, 0.0], "normal": [0.0, 1.0, 0.0]},
    }
    targets = anchors.held(described, motion.anchors)
    assert [a.name for a in targets] == list(described)
    on_bar = targets[motion.anchors["grip_l"]]
    assert on_bar.kind == "line" and np.allclose(on_bar.point, [0, 2.0, 0.1]) and np.allclose(on_bar.direction, X)
    assert anchors.held({"chest": {"kind": "pin"}}, motion.anchors) == {motion.anchors["chest"]: PIN}
    assert anchors.pose_hold(written(tmp_path, sk, "{free: {}}"), "free") == (None, None)


@pytest.mark.parametrize(
    "spec, problem",
    [
        ("{setup: gym}", "no setup 'gym'"),
        ("{setup: rack, hold: {hand: bar}}", "no anchor 'hand'"),
        ("{setup: rack, hold: {grip: rope}}", "no prop 'rope'"),
        ("{hold: {grip: bar}}", "no prop 'bar'"),
        ("{setup: rack, hold: {grip: bar, grip_r: bar}}", "grip_r is held twice"),
        ("{setup: rack, hold: {arms: bar}}", "arms_r is a region"),
        ("{setup: rack, hold: {arms: pin}}", "a pin takes a point anchor"),
        ("{setup: rack, hold: {grip: {prop: bar, face: top}}}", "bar is a cylinder"),
        ("{setup: rack, hold: {grip: {prop: box, face: lid}}}", "no face 'lid'"),
        ("{setup: rack, hold: {grip: {prop: bar, near: 1}}}", "unknown entries"),
        ("{setup: rack, lift: 0.1, hold: {grip: bar}}", "`lift` belongs to the floor rule"),
        ("{hold: {grip: {anchor: grip}}}", "a point on the point of another anchor"),
        ("{hold: {grip: {anchor: arms}}}", "a point on the point of another anchor"),
        ("{hold: {chest: {anchor: grip}}}", "no anchor 'grip' to hold it on"),
        ("{hold: {grip: {anchor: chest, prop: floor}}}", "takes `anchor` alone"),
    ],
)
def test_a_hold_that_cannot_be_meant_is_an_error(tmp_path, spec, problem):
    motion = written(tmp_path, armed_skeleton(), f"{{bad: {spec}}}")
    with pytest.raises(ValueError, match=problem):
        anchors.pose_hold(motion, "bad")


def test_a_pose_hangs_where_its_hold_puts_it_and_stands_on_the_floor_without_one(tmp_path):
    m = armed_model()  # the forearm joints are at y = 0.7, the hip block reaches down to y = 0.3
    motion = written(tmp_path, m.skeleton, "{hang: {setup: rack, hold: {grip: bar}}, pinned: {hold: {grip: pin}}}")
    q, root = placing.place_pose(m, motion, "hang")
    assert np.allclose(root, [0, 1.6, 0.1])  # the grips, at y = 0.4, on the bar
    assert np.array_equal(q, motion.local("hang")[0])  # both grips at one height: not turned
    assert np.allclose(placing.place_pose(m, motion, "pinned")[1], [0, -0.3, 0])  # a pin holds nothing in a pose


CLIP = """
  pull:
    setup: rack
    keys:
      - [0.0, hang]
      - [0.1, bent]
      - [0.2, bent, {hold: {grip_r: pin}}]
      - [0.3, hang]
"""


def test_a_clip_takes_its_holds_from_its_keys_their_poses_or_the_key_before(tmp_path):
    m = armed_model()
    poses = "{hang: {setup: rack, hold: {grip: bar}}, bent: {arm: {abduction: 40}}}"
    motion = written(tmp_path, m.skeleton, poses, CLIP)
    setup, holds = anchors.clip_holds(motion, "pull")
    assert setup == "rack" and [h["time"] for h in holds] == [0.0, 0.2, 0.3]
    assert list(holds[0]["hold"]) == ["grip_r", "grip_l"] and holds[1]["hold"] == {"grip_r": {"kind": "pin"}}
    assert holds[2]["hold"]["grip_r"] == {"kind": "pin"}  # the pose's hold at 0.3 s keeps the pin before it
    _, rotations, lift = motion.sample("pull")
    turned, got = placing.place_clip(m, motion, "pull", rotations, lift)
    grip = motion.anchors["grip_r"]
    hands = [grip.at(m.skeleton, m.layers, pose.world_matrices(m.skeleton, q, t)) for q, t in zip(turned, got)]
    assert np.allclose(np.array(hands)[:, 1:], [2.0, 0.1])  # on the bar's axis throughout, pinned or not
    assert np.allclose(hands[6:9], hands[6])  # and pinned, it does not slide along it either
    assert got[3, 1] < got[0, 1]  # arms spread: the hands come up, so the figure hangs lower


def test_a_clip_has_holds_from_its_first_key_on_and_then_no_hop(tmp_path):
    sk = armed_skeleton()
    poses = "{hang: {setup: rack, hold: {grip: bar}}, free: {}, other: {setup: gym}}"

    def holds(keys):
        clips = f"{{c: {{setup: rack, keys: {keys}}}}}"
        return anchors.clip_holds(written(tmp_path, sk, poses, clips), "c")

    assert holds("[[0, free], [1, free, {hop: 0.1}]]") == ("rack", [])
    with pytest.raises(ValueError, match="from its first key on"):
        holds("[[0, free], [1, hang]]")
    with pytest.raises(ValueError, match="`hop` and `lift` belong to the floor rule"):
        holds("[[0, hang], [1, hang, {hop: 0.1}]]")
    with pytest.raises(ValueError, match="belongs to the setup 'gym'"):
        holds("[[0, hang], [1, other]]")


LET_GO = """
  swing:
    setup: rack
    keys:
      - [0.0, hang, {let_go: [grip_r]}]
      - [0.5, bent, {hold: {grip_l: bar}}]
      - [1.0, hang]
"""


def test_a_key_lets_go_of_anchors_from_the_frame_after_it_and_a_later_key_takes_them_again(tmp_path):
    m = armed_model()
    sk = m.skeleton
    poses = "{hang: {setup: rack, hold: {grip: bar}}, bent: {arm_r: {abduction: 40}}}"
    motion = written(tmp_path, sk, poses, LET_GO)
    _, holds = anchors.clip_holds(motion, "swing")
    assert [h["time"] for h in holds] == [0.0, 0.0, 1.0]  # held at the first key, let go at it; 0.5 s holds the rest
    assert list(holds[1]["hold"]) == ["grip_l"] and holds[2]["hold"] == holds[0]["hold"]
    _, rotations, lift = motion.sample("swing")
    q, root = placing.place_clip(m, motion, "swing", rotations, lift)
    grip_r, grip_l = motion.anchors["grip_r"], motion.anchors["grip_l"]
    world = [pose.world_matrices(sk, a, b) for a, b in zip(q, root)]
    right = np.array([grip_r.at(sk, m.layers, w) for w in world])
    left = np.array([grip_l.at(sk, m.layers, w) for w in world])
    off = np.linalg.norm(right[:, 1:] - [2.0, 0.1], axis=1)
    assert off[0] < 1e-9 and off[30] < 1e-9 and off[15] > 0.05  # on the bar, off it, on it again
    assert np.allclose(left[:, 1:], [2.0, 0.1])  # the other hand holds on throughout
    steps = np.linalg.norm(np.diff(right, axis=0), axis=1)
    assert steps.max() < 3 * np.median(steps[steps > 1e-9])  # no jump where the hand lets go or comes down
    held = anchors.clip_frames(sk, q, root, holds, motion.anchors, motion.setups["rack"])
    names = [{a.name for a, _, _ in frame.targets} for frame in held]
    assert (
        "grip_r" in names[0] and "grip_r" not in names[1] and "grip_r" in names[30]
    )  # judged by the hold of each frame


def test_a_key_lets_go_only_of_what_it_holds_and_not_at_the_last_key_and_a_clip_that_lets_go_of_all_lands(tmp_path):
    sk = armed_skeleton()
    poses = "{hang: {setup: rack, hold: {grip: bar}}, one: {setup: rack, hold: {grip_r: bar}}, free: {}}"

    def holds(keys):
        return anchors.clip_holds(written(tmp_path, sk, poses, f"{{c: {{setup: rack, keys: {keys}}}}}"), "c")[1]

    assert [h["time"] for h in holds("[[0, hang], [1, hang, {let_go: [grip_l]}], [2, one], [3, hang]]")] == [0, 1, 3]
    with pytest.raises(ValueError, match="lets go of grip_l, which it does not hold"):
        holds("[[0, one, {let_go: [grip_l]}], [1, hang]]")
    with pytest.raises(ValueError, match="a later key has to follow"):
        holds("[[0, hang], [1, hang, {let_go: [grip_l]}]]")
    flight = holds("[[0, hang, {let_go: [grip]}], [0.5, free], [1, hang, {hold: {grip: pin}}]]")
    assert [h["time"] for h in flight] == [0, 0, 1, 1] and flight[1]["hold"] == {}  # flies from the first key's frame
    assert flight[2]["hold"] == flight[0]["hold"]  # and lands as a clip begins: the pose's hold places the pins
    with pytest.raises(ValueError, match="flies to its end"):
        holds("[[0, hang, {let_go: [grip]}], [1, free]]")
    with pytest.raises(ValueError, match="comes down on pins alone"):
        holds("[[0, hang, {let_go: [grip]}], [1, free, {hold: {grip: pin}}]]")
    short = {"clips": {"c": {"keys": [[0, "hang", {"let_go": ["grip_l"]}], [1, "hang", {}]]}}}
    public = motionfile.public_form(short)
    assert public["clips"]["c"]["keys"][0] == {"time": 0, "pose": "hang", "letGo": ["grip_l"]}
    assert motionfile.short_form(public) == short


def test_pins_go_on_where_a_key_takes_its_poses_hold_and_end_where_a_key_writes_one(tmp_path):
    sk = armed_skeleton()
    poses = "{hang: {setup: rack, hold: {grip: bar}}, bent: {arm: {abduction: 40}}}"

    def holds(keys):
        return anchors.clip_holds(written(tmp_path, sk, poses, f"{{c: {{setup: rack, keys: {keys}}}}}"), "c")[1]

    pinned = {"grip_r": {"kind": "pin"}, "grip_l": {"kind": "pin"}}
    kept = holds("[[0, hang, {hold: {grip: pin}}], [0.2, bent], [0.4, hang]]")
    assert kept[1:] == [{"time": 0.0, "hold": pinned}]  # after the first key's pose's hold, which places the frame
    assert kept[0]["time"] == 0.0 and kept[0]["hold"]["grip_r"]["kind"] == "line"
    written_hold = holds("[[0, hang, {hold: {grip: pin}}], [0.2, bent], [0.4, hang, {hold: {grip: bar}}]]")
    assert [h["time"] for h in written_hold] == [0.0, 0.0, 0.4] and written_hold[2]["hold"]["grip_r"]["kind"] == "line"


def test_holds_and_anchors_are_listed_in_the_form_the_metadata_schema_asks_for(tmp_path):
    schema = json.load(open(ROOT / "schema" / "metadata.schema.json", encoding="utf-8"))
    hold_schema = {"$ref": "#/$defs/hold", "$defs": schema["$defs"]}
    sk = armed_skeleton()
    hold = "{grip_r: bar, grip_l: pin, chest: {prop: bar, at: 0.25}, seat: {prop: box, face: front}}"
    motion = written(tmp_path, sk, f"{{hang: {{setup: rack, hold: {hold}}}}}")
    jsonschema.validate(anchors.pose_hold(motion, "hang")[1], hold_schema)
    listed = anchors.describe(sk, motion.anchors)
    jsonschema.validate(listed, {**schema["properties"]["anchors"], "$defs": schema["$defs"]})
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"chest": {"kind": "line", "prop": "bar", "point": [0, 0, 0]}}, hold_schema)


def test_reach_takes_legs_whose_heel_and_ball_are_held_and_arms_whose_hand_is(tmp_path):
    motion = written(tmp_path, armed_skeleton(), "{bad: {setup: rack, hold: {grip: bar}, reach: [arm]}}")
    with pytest.raises(
        ValueError, match=r"reach takes legs and arms \(none\), and arm_r has no heel and ball below it"
    ):
        anchors.pose_reach(motion, "bad")  # without a shoulder rhythm the skeleton names no upper arm
    rhythm = {"shoulder_rhythm": {"arm": "arm", "from": 30, "share": 0.36, "limit": 55, "split": {"girdle.upward": 1}}}
    sk = armed_skeleton(rhythm)
    poses = (
        "{good: {setup: rack, hold: {grip: bar}, reach: [arm]}, bad: {setup: rack, hold: {chest: bar}, reach: [arm]}}"
    )
    motion = written(tmp_path, sk, poses)
    assert anchors.pose_reach(motion, "good") == [sk.index("arm_r"), sk.index("arm_l")]
    with pytest.raises(ValueError, match=r"arm_r reaches, so one anchor of its hand needs a hold, not \[\]"):
        anchors.pose_reach(motion, "bad")
    motion = written(tmp_path, armed_skeleton(), "{bad: {reach: [wing]}}")
    with pytest.raises(ValueError, match="reach names no joint 'wing'"):
        anchors.pose_reach(motion, "bad")


# ---- a body lying on its trunk (ADR 34)


def test_the_hull_of_what_touches_and_where_a_figure_tips_over_it():
    square = np.array([[1.0, 1.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.0, 0.0]])
    corners = placing._hull(square)
    assert [tuple(c) for c in corners] == [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]  # counterclockwise
    assert placing._tip(corners, np.array([0.5, 0.5])) is None
    at, along = placing._tip(corners, np.array([0.5, -1.0]))  # beyond an edge: over the edge
    assert np.allclose(at, [0.5, 0.0]) and np.allclose(np.abs(along), [1.0, 0.0])
    at, along = placing._tip(corners, np.array([2.0, -1.0]))  # beyond a corner: over the corner
    assert np.allclose(at, [1.0, 0.0]) and along is None
    line = placing._hull(np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 0.0]]))
    assert [tuple(c) for c in line] == [(0.0, 0.0), (2.0, 0.0)]
    assert np.allclose(placing._tip(line, np.array([1.5, 1.0]))[0], [1.5, 0.0])
    assert placing._tip(placing._hull(np.array([[0.3, 0.4]])), np.array([1.0, 1.0]))[1] is None


def test_only_the_whole_surface_alone_on_a_level_plane_lies():
    sk = armed_skeleton()
    whole = Anchor("body", region=tuple(range(len(sk.names))))
    floor, wall = props.floor(), Target("plane", np.zeros(3), np.array([0.0, 0.0, 1.0]))
    assert placing.lying(sk, [(whole, floor)])
    assert not placing.lying(sk, [(whole, wall)]) and not placing.lying(sk, [(BASE, floor)])
    assert not placing.lying(sk, [(whole, floor), (HAND, floor)])
