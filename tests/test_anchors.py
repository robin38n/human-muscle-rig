import copy
import json
import re

import jsonschema
import numpy as np
import pytest

from pipeline import anchors, check_run, limbs, limits, masses, motionfile, placing, pose, props, rig, verify
from pipeline.anchors import PIN, Anchor
from pipeline.checks import holds
from pipeline.paths import BODIES, BUILD, DIST, PROJECT, ROOT, dist_of
from pipeline.props import Target
from pipeline.rig import MIRROR_POINT
from tests.shapes import armed_model, armed_skeleton, tiny_model

_has_model = pytest.mark.skipif(not (BUILD / "model.pkl").exists(), reason="build the model first")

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


@_has_model
def test_the_rigs_places_lie_on_the_skin_and_face_out_of_it():
    from pipeline import model

    m = model.build(lambda *_: None)
    found = anchors.load(m.skeleton)
    for name in ("seat", "forearm", "foot_edge", "shin", "instep", "ankle", "hand_back", "fist", "upper_arm_back"):
        assert {f"{name}_r", f"{name}_l"} <= set(found), name
    assert found["seat_r"].joint == found["seat_l"].joint == m.skeleton.index("pelvis")
    assert "forehead" in found and "crown" in found and "hips_front" in found and found["hips_front"].joint is None
    rest = pose.world_matrices(m.skeleton, np.tile(pose.IDENTITY, (len(m.skeleton.names), 1)))
    for name in (
        *("forearm_r", "foot_edge_l", "shin_r", "instep_l", "ankle_r", "forehead", "hand_back_r", "fist_r"),
        *("crown", "upper_arm_back_r", "upper_arm_back_l"),
    ):
        anchor = found[name]
        point, skin = anchor.at(m.skeleton, m.layers, rest), anchor.surface(m.skeleton, m.layers, rest)
        nearest = skin[np.argmin(np.linalg.norm(skin - point, axis=1))]
        assert np.linalg.norm(nearest - point) < 0.004, name  # on the skin
        assert np.isclose(np.linalg.norm(anchor.facing), 1.0)
        middle = skin.mean(axis=0)  # the facing points out: from the middle of the region's part near it to the point
        assert (point - middle) @ np.asarray(anchor.facing) > 0, name


@_has_model
def test_the_back_of_the_upper_arm_stays_on_the_skin_with_the_elbow_bent_to_90():
    from pipeline import model

    m = model.build(lambda *_: None)
    sk, back = m.skeleton, anchors.load(m.skeleton)["upper_arm_back_r"]
    moves = pose.Motion(sk, path=[])
    for degrees in (0, 90):  # the triceps bulges with the bend: 2.4 mm off the point at 90
        world = pose.world_matrices(sk, moves.solve({"forearm": {"flexion": degrees}}))
        skin = back.surface(sk, m.layers, world)
        assert np.linalg.norm(skin - back.at(sk, m.layers, world), axis=1).min() < 0.003, degrees


@_has_model
@pytest.mark.parametrize(
    "name, flexion", [("palm_heel", 0), ("palm_heel", -35), ("palm_heel", -60), ("false_grip", 45), ("false_grip", 55)]
)
def test_a_bar_through_a_hand_on_top_of_it_lies_against_the_heel_of_the_hand(name, flexion, tmp_path):
    # `palm` is the middle of a bar in the hollow of the closed fingers; on top of a bar and in the false grip the bar
    # lies against the heel of the hand: one of 14 mm radius through the anchor, across the hand, touches hand and
    # forearm there and enters them by at most 1.3 mm, as `palm` enters the closed hand
    from pipeline import model
    from pipeline.paths import RIG

    m = model.build(lambda *_: None)
    sk = m.skeleton
    anchor = anchors.load(sk)[name + "_r"]
    path = tmp_path / "hand.yaml"
    path.write_text(f"poses:\n  held: {{base: bar_grip, hand: {{flexion: {flexion}}}}}\n")
    world = pose.world_matrices(sk, pose.Motion(sk, [RIG / "motion", path]).local("held")[0])
    hand = sk.index("hand_r")
    along = sk.positions[sk.index("middle_01_r")] - sk.positions[hand]
    out = np.asarray(anchor.facing) - (np.asarray(anchor.facing) @ along) * along / (along @ along)
    across = world[hand, :3, :3] @ np.cross(along, out) / np.linalg.norm(np.cross(along, out))
    parts = ("hand", "forearm", "radius")
    near = [j for j, joint in enumerate(sk.names) if joint.endswith("_r") and joint.startswith(parts)]
    matrices, deepest = pose.skin_matrices(sk, world), -1.0
    for layer in m.layers.values():
        own = anchors.bound_to(layer, near)
        P = pose.skin(layer.V[own].astype(np.float64), layer.joints[own], layer.weights[own], matrices)
        P -= anchor.at(sk, m.layers, world)
        P -= np.outer(P @ across, across)
        deepest = max(deepest, 0.014 - np.linalg.norm(P, axis=1).min(initial=1.0))
    assert 0.0003 < deepest < 0.0013, deepest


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


# ---- the built model: palms flat on the floor

META = DIST / "human-muscle-rig.json"
PALM = np.array([0.162, 0.26, 0.952]) / np.linalg.norm([0.162, 0.26, 0.952])  # out of the right palm: rig/anchors.yaml
built = pytest.mark.skipif(not META.exists(), reason="build the model first")


@pytest.fixture(scope="module")
def shipped():
    return _skeleton_from(META)


def _skeleton_from(path):
    meta = json.loads(path.read_text(encoding="utf-8"))
    names = [j["name"] for j in meta["joints"]]
    parents = [names.index(j["parent"]) if j["parent"] else -1 for j in meta["joints"]]
    sk = rig.Skeleton(names, parents, np.array([j["position"] for j in meta["joints"]]), {}, {}, None, {})
    return meta, sk


def palms_off_the_floor(sk, q, root):
    """Degrees by which the right and the left palm are off lying flat on the floor."""
    world = pose.world_matrices(sk, q, root)
    off = []
    for side, flip in (("_r", 1.0), ("_l", MIRROR_POINT)):
        normal = world[sk.index("hand" + side), :3, :3] @ (PALM * flip)
        off.append(np.degrees(np.arccos(np.clip(-normal[1], -1, 1))))
    return off


@built
def test_a_hand_bent_back_lies_square_to_the_forearm(shipped):
    meta, sk = shipped
    hand = next(j for j in meta["joints"] if j["name"] == "hand_r")
    forearm = sk.positions[sk.index("hand_r")] - sk.positions[sk.index("forearm_r")]
    axis = np.array(hand["dof"]["flexion"])
    assert abs(axis @ forearm / np.linalg.norm(forearm)) < np.sin(np.radians(0.5))
    assert abs(axis @ PALM) < np.sin(np.radians(0.5))


@built
def test_the_palms_lie_flat_in_the_floor_poses_and_in_every_frame_of_the_push_up(shipped):
    meta, sk = shipped
    for name in ("plank", "handstand", "planche"):
        q = np.tile(pose.IDENTITY, (len(sk.names), 1))
        for joint, rotation in meta["poses"][name]["rotations"].items():
            q[sk.index(joint)] = rotation
        assert max(palms_off_the_floor(sk, q, meta["poses"][name]["rootTranslation"])) < 3, name
    rotations, root = verify.glb_clips(DIST / "human-muscle-rig.glb")["push_up"]
    assert max(max(palms_off_the_floor(sk, q, t)) for q, t in zip(rotations, root)) < 3


def filled_body(spacing=0.008):
    """The rest body of the shipped GLB filled on a lattice, each cell bound like its nearest vertex.

    Points (n, 3), joints and weights (n, 4): enough for the centre of mass of a posed figure of uniform density.
    """
    from scipy import ndimage
    from scipy.spatial import cKDTree

    from pipeline import voxel

    gltf, accessor = verify.read_glb(DIST / "human-muscle-rig.glb")
    V, J, W, F = [], [], [], []
    for primitive in gltf["meshes"][0]["primitives"]:
        attributes = primitive["attributes"]
        F.append(accessor(primitive["indices"]).reshape(-1, 3).astype(np.int64) + sum(len(v) for v in V))
        V.append(accessor(attributes["POSITION"]).astype(np.float64))
        J.append(accessor(attributes["JOINTS_0"]).astype(np.int64))
        W.append(accessor(attributes["WEIGHTS_0"]).astype(np.float64))
    V, J, W, F = np.concatenate(V), np.concatenate(J), np.concatenate(W), np.concatenate(F)
    grid = voxel.Grid.around(V.min(0), V.max(0), spacing, pad=2)
    cells = grid.world(np.argwhere(ndimage.binary_fill_holes(voxel.voxelize(V, F, grid))))
    nearest = cKDTree(V).query(cells)[1]
    return cells, J[nearest], W[nearest]


@built
def test_the_handstand_push_up_keeps_the_palms_flat_and_the_weight_over_them(shipped):
    meta, sk = shipped
    rotations, root = verify.glb_clips(DIST / "human-muscle-rig.glb")["handstand_push_up"]
    cells, joints, weights = filled_body()
    palm = meta["anchors"]["flat_palm_r"], meta["anchors"]["flat_palm_l"]
    fingers = []
    for q, t in zip(rotations, root):
        assert max(palms_off_the_floor(sk, q, t)) < 3
        world = pose.world_matrices(sk, q, t)
        on = [world[sk.index(a["joint"]), :3, :3] @ a["offset"] + world[sk.index(a["joint"]), :3, 3] for a in palm]
        centre = pose.skin(cells, joints, weights, pose.skin_matrices(sk, world)).mean(0)
        assert np.linalg.norm((centre - np.mean(on, axis=0))[[0, 2]]) < 0.03  # nothing else holds the figure
        reach = world[sk.index("middle_01_r"), :3, 3] - world[sk.index("hand_r"), :3, 3]
        fingers.append(np.degrees(np.arctan2(reach[0], reach[2])))
    assert np.ptp(np.unwrap(fingers, period=360)) < 6  # the hands do not turn on the floor


# ---- the built model: the hands round the bar


def finger_joints_along_the_bar(sk, q, root, side):
    """Places along the bar (world x, metres) of the knuckle and the next two joints of each finger: (4, 3)."""
    world = pose.world_matrices(sk, q, root)
    fingers = ("index", "middle", "ring", "little")
    return np.array([[world[sk.index(f"{f}_0{k}{side}"), 0, 3] for k in (1, 2, 3)] for f in fingers])


@built
def test_the_fingers_close_round_the_bar_side_by_side(shipped):
    # a row of four fingers turned about the line of the knuckles, to which the fingers are not square,
    # wound them along the bar: the index finger's last joint lay 31 mm beside its knuckle
    meta, sk = shipped
    hang = meta["poses"]["chin_up_hang"]
    held = np.tile(pose.IDENTITY, (len(sk.names), 1))
    for joint, rotation in hang["rotations"].items():
        held[sk.index(joint)] = rotation
    rotations, roots = verify.glb_clips(DIST / "human-muscle-rig.glb")["chin_up"]
    top = slice(36, 46)  # 1.2 to 1.5 s: the chin over the bar
    for q, root in [(held, hang["rootTranslation"]), *zip(rotations[top], roots[top])]:
        for side in ("_r", "_l"):
            along = finger_joints_along_the_bar(sk, q, root, side)
            assert np.abs(along[:, 1:] - along[:, :1]).max() < 0.012  # each finger stays where its knuckle is
            last = along[:, 2] * np.sign(along[-1, 0] - along[0, 0])
            assert np.all(np.diff(last) > 0.008)  # side by side, in the order of the knuckles
            assert np.ptp(along[:, 2]) - np.ptp(along[:, 0]) < 0.005  # and not fanned out (by 26 mm in a row)


@built
def test_through_the_chin_up_the_hands_keep_their_place_and_only_turn_about_the_bar(shipped):
    # shoulder blade and arm interpolated each by itself swung the elbows out: halfway up the hands slid 49 mm
    # outward and turned 17 degrees off the bar
    meta, sk = shipped
    rotations, roots = verify.glb_clips(DIST / "human-muscle-rig.glb")["chin_up"]
    for side in ("_r", "_l"):
        palm = meta["anchors"]["palm" + side]
        hand = sk.index(palm["joint"])
        places, turns = [], []
        for q, root in zip(rotations, roots):
            world = pose.world_matrices(sk, q, root)
            places.append(world[hand, :3, :3] @ palm["offset"] + world[hand, :3, 3])
            turns.append(world[hand, :3, :3])
        assert np.abs(np.array(places)[:, 0] - places[0][0]).max() < 0.003
        for R in turns:
            off = (R @ turns[0].T) @ X  # a turn about the bar keeps its axis where it is
            assert np.degrees(np.arccos(np.clip(off @ X, -1, 1))) < 0.1  # the arms reach it


@pytest.fixture(scope="module", params=BODIES)
def chin_up(request):
    folder = dist_of(request.param)
    suffix = "" if request.param == BODIES[0] else f".{request.param}"
    path = folder / f"{PROJECT}{suffix}.json"
    if not path.exists():
        pytest.skip(f"build the {request.param} model first")
    meta, sk = _skeleton_from(path)
    bar = next(p for p in meta["setups"]["pullup_bar"]["props"] if p["id"] == "bar")
    file = folder / meta["files"]["glb"]
    meshes = {False: verify.read_glb(file), True: verify.read_glb(folder / meta["cover"]["files"]["glb"])}
    return sk, bar, meshes, verify.glb_clips(file)["chin_up"]


def skinned_vertices(meshes, skin):
    """Rest positions (n, 3), joints and weights (n, 4) of the skin, or of the full model's layers beneath it: the
    grip of the hand beneath and that of the visible skin are tested apart."""
    gltf, accessor = meshes[skin]
    V, J, W = [], [], []
    for primitive in gltf["meshes"][0]["primitives"]:
        if skin and primitive["extras"]["layer"] != "skin":  # beside it in its file: the fat
            continue
        V.append(accessor(primitive["attributes"]["POSITION"]).astype(np.float64))
        J.append(accessor(primitive["attributes"]["JOINTS_0"]).astype(np.int64))
        W.append(accessor(primitive["attributes"]["WEIGHTS_0"]).astype(np.float64))
    return np.concatenate(V), np.concatenate(J), np.concatenate(W)


@pytest.mark.parametrize("skin", [False, True])
def test_through_the_chin_up_no_finger_or_thumb_is_pressed_into_the_bar(chin_up, skin):
    sk, bar, meshes, (rotations, roots) = chin_up
    V, J, W = skinned_vertices(meshes, skin)
    digits = [j for j, name in enumerate(sk.names) if name.startswith(("index", "middle", "ring", "little", "thumb"))]
    if skin:
        digits.extend([sk.index("hand_r"), sk.index("hand_l")])  # the palm touches the bar too
    own = (W * np.isin(J, digits)).sum(axis=1) > 0.5
    V, J, W = V[own], J[own], W[own]
    for q, root in zip(rotations, roots):
        P = pose.skin(V, J, W, pose.skin_matrices(sk, pose.world_matrices(sk, q, root))) - bar["at"]
        depth = bar["radius"] - np.linalg.norm(P[:, 1:], axis=1)  # the bar lies along x
        assert depth.max() < (0.003 if skin else 0.002)  # the pads of the fingers, 4 mm of fat, give way
        if skin:
            for side in (-1, 1):
                assert depth[side * V[:, 0] > 0].max() > -0.0005  # still holding the bar


@pytest.mark.parametrize("skin", [False, True])
def test_the_thumb_closes_beneath_the_bar_and_comes_up_its_far_side(chin_up, skin):
    # with one rotation at its base and the last two bones as one piece, the thumb ran up the far side beside
    # the index finger, its tip 11 mm above the top of the bar
    sk, bar, meshes, (rotations, roots) = chin_up
    V, J, W = skinned_vertices(meshes, skin)
    for side in ("_r", "_l"):
        last = sk.index("thumb_03" + side)
        own = np.flatnonzero((W * (J == last)).sum(axis=1) > 0.5)
        tip = own[np.argmax(np.linalg.norm(V[own] - sk.positions[last], axis=1))]
        for q, root in zip(rotations, roots):
            world = pose.world_matrices(sk, q, root)
            at = pose.skin(V[[tip]], J[[tip]], W[[tip]], pose.skin_matrices(sk, world))[0] - bar["at"]
            joint = world[last, :3, 3] - bar["at"]
            assert joint[1] < 0 and joint[2] < 0  # the last joint beneath the bar, on the side away from the palm
            assert at[1] < bar["radius"] - 0.002 and at[2] < -bar["radius"]  # the tip below its top, beyond it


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


# ---- the built model: legs that reach their held feet

pickled = pytest.mark.skipif(not (BUILD / "model.pkl").exists(), reason="build the model first")
# a squat of two poses on the example's stance, its bottom written in round angles that do not fit the feet
TWO = """
poses:
  low: {base: squat_bottom, thigh: {flexion: 90, abduction: 12, rotation: 8}, shin: {flexion: 92, rotation: -20},
        foot: {dorsiflexion: 30, inversion: 10}}
  low_stiff: {base: low, reach: []}
clips:
  two:
    keys:
      - [0.0, squat_stand]
      - [1.6, low]
      - [3.0, squat_stand]
"""


@pytest.fixture(scope="module")
def squat(tmp_path_factory):
    from pipeline import model

    m = model.build(lambda *_: None)
    path = tmp_path_factory.mktemp("squat") / "two.yaml"
    path.write_text(TWO)
    return m, pose.Motion(m.skeleton, [ROOT / "rig" / "motion", path], anchors=anchors.load(m.skeleton))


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


@pickled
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
@pickled
def test_a_pose_that_reaches_stands_on_flat_feet_however_its_legs_are_written(squat, name):
    m, motion = squat
    q, root = placing.place_pose(m, motion, name)
    world = pose.world_matrices(m.skeleton, q, root)
    floor = props.floor()
    for anchor in ("heel_r", "ball_r", "heel_l", "ball_l"):
        assert abs(motion.anchors[anchor].at(m.skeleton, m.layers, world, floor)[1]) < 1e-6, anchor
    assert feet(m, motion, q, root)[1].max() < 1e-4


@pickled
def test_without_reach_the_same_pose_rolls_its_feet(squat):
    m, motion = squat
    q, root = placing.place_pose(m, motion, "low_stiff")
    assert feet(m, motion, q, root)[1].max() > 0.5  # degrees: 0.7, the turn of the root meets heels and balls


# ---- the built model: arms that reach their held hands

ARMS = """
poses:
  plank_reach: {base: plank, reach: [upper_arm], upper_arm_r: {flexion: 6}}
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
def armed(tmp_path_factory):
    from pipeline import model

    m = model.build(lambda *_: None)
    path = tmp_path_factory.mktemp("arms") / "arms.yaml"
    path.write_text(ARMS)
    return m, pose.Motion(
        m.skeleton, [ROOT / "rig" / "motion", path], body=pose.Body(m), anchors=anchors.load(m.skeleton)
    )


def turned_by(a, b):
    """Degrees between two rotation matrices."""
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


@pickled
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


@pickled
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


@pickled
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


def _bake(path, tmp_path, monkeypatch):
    """`pipeline motion` on a file (bake.run) and the clips it placed, by name: the test reads the frames that were
    baked and checked instead of placing them again."""
    from pipeline import bake, build

    clips, sample = {}, build.sample_clips
    monkeypatch.setattr(build, "sample_clips", lambda *args: [clips.setdefault(c["name"], c) for c in sample(*args)])
    return bake.run(path, tmp_path, log=lambda *_: None), clips


@pickled
def test_the_pike_push_up_passes_every_check_of_pipeline_motion_its_palms_kept_on_their_pins(
    armed, tmp_path, monkeypatch
):
    results, baked = _bake(ROOT / "rig" / "motion" / "pike.yaml", tmp_path, monkeypatch)  # an example (ADR 27)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    m, _ = armed
    sk = m.skeleton
    motion = pose.Motion(sk, [ROOT / "rig" / "motion"], body=pose.Body(m), anchors=anchors.load(sk))
    q, root = baked["pike_push_up"]["rotations"], baked["pike_push_up"]["root_translation"]
    first = pose.world_matrices(sk, q[0], root[0])  # pinned from the first frame (ADR 37)
    for side in ("_r", "_l"):
        palm, ball, hand = motion.anchors["flat_palm" + side], motion.anchors["ball" + side], sk.index("hand" + side)
        for f in range(len(q)):
            world = pose.world_matrices(sk, q[f], root[f])
            assert np.linalg.norm(palm.at(sk, m.layers, world) - palm.at(sk, m.layers, first)) < 1e-6, f
            assert turned_by(world[hand, :3, :3], first[hand, :3, :3]) < 1e-4, f
            # the legs do not reach: the root keeps the balls as near as the keys keep the distance between them
            assert np.linalg.norm(ball.at(sk, m.layers, world) - ball.at(sk, m.layers, first)) < 2e-3, f


@pickled
def test_the_bottom_of_the_pike_push_up_as_a_pose_passes_every_check_of_pipeline_motion(armed, tmp_path):
    from pipeline import bake

    path = ROOT / "tests" / "data" / "pike_push_up.yaml"  # a fixture, not an example: a hand on a plane, not pinned
    results = bake.run(path, tmp_path, log=lambda *_: None)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]


@pickled
def test_a_foot_let_go_in_a_plank_steps_out_and_back_and_passes_every_check_of_pipeline_motion(armed, tmp_path):
    from pipeline import bake

    path = ROOT / "tests" / "data" / "plank_step_out.yaml"  # a fixture, not an example (ADR 33)
    results = bake.run(path, tmp_path, log=lambda *_: None)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    m, _ = armed
    sk = m.skeleton
    motion = pose.Motion(sk, [ROOT / "rig" / "motion", path], body=pose.Body(m), anchors=anchors.load(sk))
    _, rotations, lift = motion.sample("plank_step_out")
    q, root = placing.place_clip(m, motion, "plank_step_out", rotations, lift)
    world = [pose.world_matrices(sk, a, b) for a, b in zip(q, root)]
    ball, *still = (
        np.array([motion.anchors[name].at(sk, m.layers, w) for w in world])
        for name in ("ball_r", "flat_palm_r", "flat_palm_l", "ball_l")
    )
    assert ball[18, 1] > 0.15 and abs(ball[54, 1]) < 1e-3  # up behind at 0.6 s, on the floor again at 1.8 s
    assert np.linalg.norm(ball[54] - ball[0]) > 0.2 and np.linalg.norm(ball[-1] - ball[0]) < 1e-3  # a step out, back
    assert all(np.abs(s - s[0]).max() < 1e-3 for s in still)  # the palms and the left ball stay where they are
    steps = np.linalg.norm(np.diff(ball, axis=0), axis=1)
    assert steps[[0, 53, 54, 72, 125]].max() < 2e-3  # no jump where the foot is let go or taken


def _degrees(a, b):
    """Degrees between quaternions, including turns too small to resolve from the cosine alone."""
    relative = pose.qmul(a, pose.qconj(b))
    return np.degrees(2 * np.arctan2(np.linalg.norm(relative[..., :3], axis=-1), np.abs(relative[..., 3])))


def _fixture(m, path, clip, baked):
    sk = m.skeleton
    motion = pose.Motion(sk, [ROOT / "rig" / "motion", path], body=pose.Body(m), anchors=anchors.load(sk))
    _, rotations, _ = motion.sample(clip)
    return motion, rotations, baked[clip]["rotations"], baked[clip]["root_translation"]


@pickled
def test_a_clip_pinned_from_its_first_key_starts_where_its_poses_hold_puts_it_and_passes_every_check(
    armed, tmp_path, monkeypatch
):
    path = ROOT / "tests" / "data" / "push_up_pinned.yaml"  # a fixture, not an example (ADR 37)
    results, baked = _bake(path, tmp_path, monkeypatch)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    m, _ = armed
    motion, _, q, root = _fixture(m, path, "push_up_pinned", baked)
    _, holds = anchors.clip_holds(motion, "push_up_pinned")
    assert [h["time"] for h in holds] == [0.0, 0.0] and holds[0]["hold"] == anchors.pose_hold(motion, "plank")[1]
    assert {e["kind"] for e in holds[1]["hold"].values()} == {PIN}
    alone, at = placing.place_pose(m, motion, "plank")  # the first frame is the plank as it is shown by itself
    assert np.abs(root[0] - at).max() < 1e-5 and _degrees(q[0], alone).max() < 1e-3
    # before, the floor rule set it down on its lowest point: 822 mm off balance in the first frame
    assert "least 223" in next(r["detail"] for r in results if r["name"] == "balance")


@pickled
def test_an_arm_let_go_reaches_in_that_frame_and_lets_its_bend_go_by_the_next_key(armed, tmp_path, monkeypatch):
    path = ROOT / "tests" / "data" / "pike_hand_lift.yaml"  # a fixture, not an example (ADR 37)
    results, baked = _bake(path, tmp_path, monkeypatch)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    m, _ = armed
    sk = m.skeleton
    motion, rotations, q, root = _fixture(m, path, "pike_hand_lift", baked)
    arm = [sk.index(j) for j in ("upper_arm_r", "forearm_r", "hand_r")]
    bent = _degrees(q[:, arm], rotations[:, arm])  # each joint off the frame's own rotation
    turn = _degrees(q[1:, arm], q[:-1, arm]) - _degrees(rotations[1:, arm], rotations[:-1, arm])
    assert bent[24].max() > 2  # let go at 0.8 s (frame 24) with the hand bent 2.1 degrees
    assert turn.max() < 0.5  # which it dropped in that frame before
    assert bent[42].max() < 1e-6  # and let go of by the next key, at 1.4 s
    setup, holds = anchors.clip_holds(motion, "pike_hand_lift")
    held = anchors.clip_frames(sk, q, root, holds, motion.anchors, motion.setups.get(setup, {}))
    palm = [(a, t) for a, t, _ in held[24].targets if a.name == "flat_palm_r"]  # judged by the hold before there
    world = pose.world_matrices(sk, q[24], root[24])
    assert palm and all(t.miss(a.at(sk, m.layers, world, t)) < 1e-4 for a, t in palm)


BENT_ELBOWS = """
poses:
  pike_bent_elbows:                 # the frame's own arms put the palms 48 mm closer together than their pins
    base: pike_folded
    forearm: {flexion: 20}
  pike_bent_elbows_hand_up:
    base: pike_folded_hand_up
    forearm_l: {flexion: 20}
    forearm_r: {flexion: 40}
clips:
  bent_hand_lift:
    keys:
      - [0.0, pike_wide]
      - [0.8, pike_bent_elbows, {let_go: [flat_palm_r]}]
      - [1.4, pike_bent_elbows_hand_up]
"""


@pickled
def test_the_root_eases_out_the_shift_an_anchor_let_go_gave_it(armed, tmp_path):
    m, _ = armed
    sk = m.skeleton
    own = tmp_path / "bent.yaml"
    own.write_text(BENT_ELBOWS)
    paths = [ROOT / "rig" / "motion", ROOT / "tests" / "data" / "pike_hand_lift.yaml", own]
    motion = pose.Motion(sk, paths, body=pose.Body(m), anchors=anchors.load(sk))
    _, rotations, lift = motion.sample("bent_hand_lift")
    _, root = placing.place_clip(m, motion, "bent_hand_lift", rotations, lift)
    # with both palms the root's side lies between where each palm alone would put it; the left alone puts it 48 mm
    # over, which the root reaches by the next key instead of in the frame the right is let go
    step = np.linalg.norm(np.diff(root, axis=0), axis=1)
    assert abs(root[42, 0] - root[24, 0]) > 0.04 and step[23] < 0.002 and step.max() < 0.005


REACH_ENDS = """
clips:
  reach_ends:                       # the arms bent by their reach as the hips fold, until a key ends their reach
    keys:
      - [0.0, pike_wide]
      - [0.8, pike_folded]
      - [1.4, pike_folded, {reach: []}]
      - [2.0, pike_wide]
"""


@pickled
def test_an_arm_whose_reach_a_key_ends_keeps_its_bend_in_that_frame_and_lets_it_go_by_the_next_key(armed, tmp_path):
    m, _ = armed
    sk = m.skeleton
    own = tmp_path / "ends.yaml"
    own.write_text(REACH_ENDS)
    paths = [ROOT / "rig" / "motion", ROOT / "tests" / "data" / "pike_hand_lift.yaml", own]
    motion = pose.Motion(sk, paths, body=pose.Body(m), anchors=anchors.load(sk))
    _, rotations, lift = motion.sample("reach_ends")
    q, _ = placing.place_clip(m, motion, "reach_ends", rotations, lift)
    arm = [sk.index(j) for j in ("upper_arm_r", "forearm_r", "radius_r", "hand_r")]
    bent = _degrees(q[:, arm], rotations[:, arm])  # each joint off the frame's own rotation
    turn = _degrees(q[1:, arm], q[:-1, arm]) - _degrees(rotations[1:, arm], rotations[:-1, arm])
    assert bent[42].max() > 2  # the reach ends at 1.4 s (frame 42) with the hand bent 2.1 degrees
    assert turn.max() < 0.5  # which it dropped in that frame before
    assert bent[60].max() < 1e-6  # and let go of by the next key, at 2.0 s


@pickled
def test_a_hand_taken_again_by_an_arm_that_reaches_comes_down_on_its_target_and_a_pause_after_stays(armed):
    from pipeline import ports

    m, _ = armed
    sk = m.skeleton
    data = ports.cases(pose.Motion.of(m))
    keys = data["clips"]["let_go_reaching"]["keys"]  # the right palm let go at 0.2 s and taken again at 0.6 s
    last = keys[-1]
    keys += [{"time": last["time"] + 0.2, "pose": last["pose"]}, {"time": last["time"] + 1.2, "pose": last["pose"]}]
    motion = ports._motion(sk, data)
    _, rotations, lift = motion.sample("let_go_reaching")
    q, root = placing.place_clip(m, motion, "let_go_reaching", rotations, lift)
    taken, still = round(last["time"] * pose.FPS), round((last["time"] + 0.2) * pose.FPS)
    palm = motion.anchors["flat_palm_r"]
    heights = [palm.at(sk, m.layers, pose.world_matrices(sk, q[f], root[f]))[1] for f in range(taken, len(q))]
    assert np.abs(heights).max() < 1e-6  # on the floor from where it is taken again: pinned 53.9 mm above it before
    # the second held once the root has eased out the shift of the hand taken again: it crept 8.7 mm before
    assert np.linalg.norm(root[still:] - root[still], axis=1).max() < 1e-6


@pickled
def test_a_hop_flies_on_a_throw_under_gravity_and_lands_where_it_left_passing_every_check(armed, tmp_path, monkeypatch):

    path = ROOT / "tests" / "data" / "hop.yaml"  # a fixture, not an example (ADR 37)
    results, baked = _bake(path, tmp_path, monkeypatch)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    assert "8 in flight" in next(r["detail"] for r in results if r["name"] == "balance")
    m, _ = armed
    sk = m.skeleton
    motion, _, q, root = _fixture(m, path, "hop", baked)
    _, holds = anchors.clip_holds(motion, "hop")
    assert [h["time"] for h in holds] == [0.0, 0.8, 1.1] and holds[1]["hold"] == {}
    up, down = 24, 33  # the last frame on the floor and the first again, at 0.8 and 1.1 s
    frames = anchors.clip_frames(sk, q, root, holds, motion.anchors, {})
    assert [frame.flying for frame in frames] == [up < f < down for f in range(len(q))]
    assert [frame.hold for frame in frames[up : down + 1 : down - up]] == [{}, holds[2]["hold"]]  # it lands on its hold
    mass = masses.Mass(sk)
    centre = np.array([mass.centre(pose.world_matrices(sk, a, b)) for a, b in zip(q, root)])
    pulled = np.diff(centre[up : down + 1], 2, axis=0) * pose.FPS**2
    assert np.abs(pulled - masses.GRAVITY).max() < 1e-6  # in the air gravity alone moves the centre of mass
    assert np.abs(root[down] - root[up]).max() < 1e-4  # it comes down where it left
    assert 0.105 < centre[up:down, 1].max() - centre[up, 1] < 0.115  # g (0.3 s)^2 / 8 = 110 mm up


LOW_LANDING = """
clips:
  low_landing:                      # a hop off the straight legs that lands with the knees bent halfway
    keys:
      - [0.0, squat_stand]
      - [0.4, squat_50]
      - [0.6, squat_stand, {let_go: [heel, ball]}]
      - [0.9, squat_50]
      - [1.3, squat_stand]
"""


@pickled
def test_a_hop_comes_down_with_its_centre_of_mass_where_it_left_whatever_pose_it_lands_in(armed, tmp_path):

    m, _ = armed
    sk = m.skeleton
    own = tmp_path / "low.yaml"
    own.write_text(LOW_LANDING)
    motion = pose.Motion(sk, [ROOT / "rig" / "motion", own], body=pose.Body(m), anchors=anchors.load(sk))
    _, rotations, lift = motion.sample("low_landing")
    q, root = placing.place_clip(m, motion, "low_landing", rotations, lift)
    up, down = 18, 27  # the last frame on the floor and the first again, at 0.6 and 0.9 s
    mass = masses.Mass(sk)
    centre = [mass.centre(pose.world_matrices(sk, q[f], root[f])) for f in (up, down)]
    # the root kept its place before, and the bent knees put the feet and the centre of mass 623 mm further on
    assert np.linalg.norm((centre[1] - centre[0])[[0, 2]]) < 1e-4
    heel = motion.anchors["heel_r"]
    feet = [heel.at(sk, m.layers, pose.world_matrices(sk, q[f], root[f])) for f in (up, down)]
    assert np.linalg.norm((feet[1] - feet[0])[[0, 2]]) < 0.02


@pickled
def test_the_muscle_up_passes_every_check_of_pipeline_motion_its_hands_rolling_over_the_bar_in_the_false_grip(
    armed, tmp_path, monkeypatch
):
    path = ROOT / "tests" / "data" / "muscle_up.yaml"  # a fixture, not an example (ADR 30)
    results, baked = _bake(path, tmp_path, monkeypatch)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    m, _ = armed
    sk = m.skeleton
    motion = pose.Motion(sk, [ROOT / "rig" / "motion", path], body=pose.Body(m), anchors=anchors.load(sk))
    q, root = baked["muscle_up"]["rotations"], baked["muscle_up"]["root_translation"]
    for side in ("_r", "_l"):
        grip, hand = motion.anchors["false_grip" + side], sk.index("hand" + side)
        first = pose.world_matrices(sk, q[0], root[0])
        along = first[hand, :3, :3].T @ X  # the bar's axis in the hand at the hang
        rolled = 0.0
        for f in range(len(q)):
            world = pose.world_matrices(sk, q[f], root[f])
            assert np.linalg.norm(grip.at(sk, m.layers, world) - grip.at(sk, m.layers, first)) < 1e-6, f
            assert np.allclose(world[hand, :3, :3] @ along, X, atol=1e-5), f
            rolled = max(rolled, turned_by(world[hand, :3, :3], first[hand, :3, :3]))
        assert rolled > 90  # degrees: from the hang to the support the hand rolls over the bar


@pickled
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


@pickled
def test_arms_that_reach_the_end_of_their_range_on_a_bar_hold_the_figure_still_where_the_keys_stop(armed, monkeypatch):
    # the fixture's turn into the hang behind the body, held a second (ADR 41): the root and the arms are solved
    # together in every frame of that second; turned about the root joint, the figure crept 91 mm off the bar in it
    m, motion = armed
    sk = m.skeleton
    path = ROOT / "tests" / "data" / "shoulder_behind.yaml"
    # with the end of the range at 118 behind the trunk, 12 short of the pose, the arms alone no longer reach the bar
    ranges = copy.deepcopy(limits.load(sk))
    for joint in ("upper_arm_r", "upper_arm_l"):
        ranges[joint]["flexion"]["limit"][0] = -118
    monkeypatch.setattr(limits, "load", lambda *_: ranges)
    behind = pose.Motion(sk, [ROOT / "rig" / "motion", path], body=pose.Body(m), anchors=motion.anchors)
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


@pickled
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


# ---- the built model: the stance check on squats

# the two squats the owner rejected (ADR 12): feet that nothing holds, which turn out and slide; and feet planted,
# fitted key by key, with the knees fallen inside them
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


def stance_of(m, path, not_bearing=None):
    """verify.stance of the poses and clips of a motion file, read on top of the examples and placed."""
    from pipeline import build

    sk = m.skeleton
    motion = pose.Motion(sk, [ROOT / "rig" / "motion", path], body=pose.Body(m), anchors=anchors.load(sk))
    own = motionfile.load(path)
    motion = motion.only(own["poses"], own["clips"])
    placed = {name: placing.place_pose(m, motion, name) for name in own["poses"]}
    poses, clips = check_run.held(motion, placed, build.sample_clips(m, motion))
    return verify.stance(m, motion.anchors, motion.setups, poses, clips, not_bearing=not_bearing)


@pickled
def test_the_stance_check_passes_a_squat_of_two_poses_on_feet_that_reach(squat, tmp_path):
    m, _ = squat
    (tmp_path / "two.yaml").write_text(TWO)
    worst, judged = stance_of(m, tmp_path / "two.yaml")
    ok, detail = verify.stance_detail(worst, judged)
    assert ok and judged > 150, detail  # both feet in every frame and in the held poses


@pytest.mark.parametrize("data, fails", [(FREE_FEET, "slide"), (PLANTED_FEET, "inside")])
@pickled
def test_the_stance_check_fails_the_squats_the_owner_rejected(squat, tmp_path, data, fails):
    m, _ = squat
    (tmp_path / "rejected.json").write_text(json.dumps(data))
    worst, judged = stance_of(m, tmp_path / "rejected.json")
    ok, detail = verify.stance_detail(worst, judged)
    assert not ok and worst[fails][0] > 1.5 * verify.STANCE_LIMITS[fails], detail


SEATED = ROOT / "tests" / "data" / "seated_knees_aside.yaml"


@pytest.fixture(scope="module")
def seated(squat):
    m, _ = squat
    sk = m.skeleton
    motion = pose.Motion(sk, [ROOT / "rig" / "motion", SEATED], body=pose.Body(m), anchors=anchors.load(sk))
    return m, motion, holds.Feet(m, motion.anchors)


@pickled
def test_the_stance_check_leaves_out_the_knees_of_feet_that_the_seat_and_hands_carry(seated):
    m, motion, feet = seated
    not_bearing = []
    worst, judged = stance_of(m, SEATED, not_bearing)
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
@pickled
def test_feet_held_flat_bear_weight_unless_the_other_places_held_on_the_floor_carry_the_body(seated, name, bears):
    m, motion, feet = seated
    q, root = placing.place_pose(m, motion, name)
    hold = anchors.pose_hold(motion, name)[1]
    entries = {a.name: (t, on) for a, t, on in anchors.pose_frame(hold, motion.anchors).targets}
    sides = [side for side in holds.Feet.SIDES if holds.flat_on_floor(entries, side)]
    assert sides and feet.bears(q, root, entries, sides) == bears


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


@pickled
def test_a_body_held_by_its_whole_surface_rolls_to_rest_on_its_front_and_side_and_its_clip_passes_every_check(
    armed, tmp_path, monkeypatch
):

    path = ROOT / "tests" / "data" / "lying.yaml"  # a fixture, not an example (ADR 34)
    results, baked = _bake(path, tmp_path, monkeypatch)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    m, _ = armed
    sk = m.skeleton
    motion = pose.Motion(sk, [ROOT / "rig" / "motion", path], body=pose.Body(m), anchors=anchors.load(sk))
    mass, body = masses.Mass(sk), motion.anchors["body"]
    for name in ("front_rest", "side_rest"):
        q, root = placing.place_pose(m, motion, name)
        world = pose.world_matrices(sk, q, root)
        P = body.surface(sk, m.layers, world)
        assert abs(P[:, 1].min()) < 1e-8, name  # on the floor and not in it
        touching = P[P[:, 1] < placing.REST_TOUCH][:, [0, 2]]
        assert len(touching) >= 3 and placing._tip(placing._hull(touching), mass.centre(world)[[0, 2]]) is None, name
        assert np.allclose(root[[0, 2]], 0.0), name  # the root stays above where it was set down
    # every frame rests from its own tilt: the clip's first frame is the pose alone, and the loop closes
    q, root = baked["side_leg_lift"]["rotations"], baked["side_leg_lift"]["root_translation"]
    alone, root_alone = placing.place_pose(m, motion, "side_rest")
    assert np.allclose(root[0], root_alone, atol=1e-9) and np.allclose(q[0], alone, atol=1e-9)
    assert np.allclose(root[-1], root[0], atol=1e-9) and np.allclose(q[-1], q[0], atol=1e-9)


@pickled
def test_a_headstand_on_the_crown_and_a_tripod_with_the_knees_on_the_upper_arms_pass_every_check_of_pipeline_motion(
    armed, tmp_path
):
    from pipeline import bake, lite
    from pipeline.checks import holds

    path = ROOT / "tests" / "data" / "headstand.yaml"  # a fixture, not an example (ADR 28)
    results = bake.run(path, tmp_path, log=lambda *_: None)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    m, _ = armed
    sk = m.skeleton
    motion = pose.Motion(sk, [ROOT / "rig" / "motion", path], body=pose.Body(m), anchors=anchors.load(sk))
    crown, floor = motion.anchors["crown"], props.floor()
    for name in ("headstand", "tripod"):
        q, root = placing.place_pose(m, motion, name)
        world = pose.world_matrices(sk, q, root)
        assert abs(crown.at(sk, m.layers, world, floor)[1]) < 1e-6, name  # the head rests on the floor ...
        assert world[sk.index("pelvis"), 1, 3] > 0.7 > world[sk.index("head"), 1, 3], name  # ... upside down
        assert anchors.touches(anchors.pose_hold(motion, name)[1], motion.anchors) == (
            [(motion.anchors[f"knee{s}"], motion.anchors[f"upper_arm_back{s}"]) for s in ("_r", "_l")]
            if name == "tripod"
            else []
        )
    # the knees lie on the backs of the arms in both models: the point within 5 mm of the arm's surface
    q, root = placing.place_pose(m, motion, "tripod")
    world = pose.world_matrices(sk, q, root)
    touches = anchors.touches(anchors.pose_hold(motion, "tripod")[1], motion.anchors)
    for layers in (m.layers, lite.build(lambda *_: None).layers):
        worst, away = holds.against_body(m, layers, world, touches)
        assert worst["miss"][0] < holds.HOLD_LIMITS["miss"] and not away, worst


# ---- rings (ADR 40)

RINGS = """
poses:
  both_on_one: {base: ring_hang, hold: {palm: ring_r}}
  flat_on_ring: {base: ring_hang, hold: {flat_palm_r: ring_r, palm_l: ring_l}}
clips:
  let_go_of_a_ring:
    setup: rings
    keys:
      - [0.0, ring_support]
      - [0.5, ring_support, {let_go: [palm_l]}]
      - [1.0, ring_support]
  ring_moved:
    setup: rings
    keys:
      - [0.0, ring_support, {reach: [upper_arm]}]
      - [0.5, ring_support, {hold: {palm_r: {prop: ring_r, tilt: 10},
                                    palm_l: {prop: ring_l, swing: [-0.04, 0], tilt: 20}}}]
"""


@pickled
@pytest.mark.parametrize(
    "kind, name, problem",
    [
        ("pose", "both_on_one", "a ring holds one hand, not palm_r and palm_l"),
        ("pose", "flat_on_ring", "a ring is held by a hand, by palm, false_grip, palm_heel"),
        ("clip", "let_go_of_a_ring", "clip let_go_of_a_ring at 0.5 s: a ring is held from the first key to the last"),
    ],
)
def test_a_ring_holds_one_hand_by_a_grip_and_in_a_clip_from_the_first_key_to_the_last(tmp_path, kind, name, problem):
    from pipeline import model

    m = model.build(lambda *_: None)
    path = tmp_path / "rings.yaml"
    path.write_text(RINGS)
    motion = pose.Motion(m.skeleton, [ROOT / "rig" / "motion", path], anchors=anchors.load(m.skeleton))
    with pytest.raises(ValueError, match=re.escape(problem)):
        (anchors.pose_hold if kind == "pose" else anchors.clip_holds)(motion, name)


@pickled
def test_a_ring_held_at_another_place_or_tilt_moves_there_between_the_keys_on_its_taut_strap(tmp_path):
    from pipeline import model

    m = model.build(lambda *_: None)
    path = tmp_path / "rings.yaml"
    path.write_text(RINGS)
    motion = pose.Motion(m.skeleton, [ROOT / "rig" / "motion", path], anchors=anchors.load(m.skeleton))
    setup, holds = anchors.clip_holds(motion, "ring_moved")
    rings = motion.setups[setup]
    strap = rings["ring_r"].strap
    assert [h["time"] for h in holds] == [0.0, 0.5]  # the right ring moves from the first key, the left stays
    assert holds[1]["hold"]["palm_r"]["from"] == 0.0 and "from" not in holds[1]["hold"]["palm_l"]
    tilts = []
    for f in range(16):
        moved = anchors.ring_targets(holds, rings, f)
        assert set(moved) == {"palm_r"}
        tilt, point = moved["palm_r"]["tilt"], np.array(moved["palm_r"]["point"])
        phi = np.radians(tilt)  # as far from the strap's top as the taut strap and the leaning ring reach
        reach = 2 * 0.104 * np.cos(phi) + np.sqrt(strap**2 - (2 * 0.104 * np.sin(phi)) ** 2)
        assert np.isclose(np.linalg.norm(point - rings["ring_r"].at), reach)
        tilts.append(tilt)
    s = np.arange(16) / 15
    assert np.allclose(tilts, 20 - 10 * s * s * (3 - 2 * s))  # eased as the keys ease
    assert np.allclose(anchors.ring_targets(holds, rings, 15)["palm_r"]["point"], holds[1]["hold"]["palm_r"]["point"])
    times, q, lift = motion.sample("ring_moved")
    placed, root = placing.place_clip(m, motion, "ring_moved", q, lift)
    frames = anchors.clip_frames(m.skeleton, placed, root, holds, motion.anchors, rings)
    for f, held in enumerate(frame.targets for frame in frames):  # the hand on the ring where it is, the strap taut
        world = pose.world_matrices(m.skeleton, placed[f], root[f])
        assert max(t.miss(a.at(m.skeleton, m.layers, world)) for a, t, _ in held) < 1e-4, f
        assert all(abs(r.length - strap) < 1e-4 for r in anchors.rings(rings, held, world).values()), f


@pickled
def test_a_ring_hold_is_a_point_with_its_tilt_and_the_hands_lines_are_in_the_anchors(tmp_path):
    from pipeline import model

    m = model.build(lambda *_: None)
    motion = pose.Motion.of(m)
    setup, hold = anchors.pose_hold(motion, "ring_support")
    assert setup == "rings" and hold["palm_r"] == {"kind": "point", "prop": "ring_r", "point": hold["palm_r"]["point"],
                                                   "tilt": 20.0}  # fmt: skip
    assert np.allclose(hold["palm_r"]["point"], motion.setups["rings"]["ring_r"].grip((0.04, 0.0), 20), atol=1e-6)
    listed = anchors.describe(m.skeleton, motion.anchors)
    assert set(a for a, e in listed.items() if "along" in e) == {
        f"{g}{s}" for g in ("palm", "false_grip", "palm_heel") for s in ("_r", "_l")
    }
    assert listed["false_grip_l"]["along"] == [-1.0, 0.0, 0.0]
    assert listed["palm_r"]["back"] == [-0.161988, -0.259981, -0.95193]
    q, root = placing.place_pose(m, motion, "ring_support")
    held = anchors.pose_frame(hold, anchors.listed(m.skeleton, listed)).targets
    rings = motion.setups["rings"]
    drawn = anchors.rings(rings, held, pose.world_matrices(m.skeleton, q, root))
    assert set(drawn) == {"ring_r", "ring_l"} and all(abs(d.length - rings[r].strap) < 1e-3 for r, d in drawn.items())


# ---- a band (ADR 40)


@pickled
@pytest.mark.parametrize("anchor", ["upper_back", "instep", "no_such_place"])
def test_a_band_ends_at_a_point_anchor_of_the_body_with_its_side(tmp_path, anchor):
    from pipeline import model

    m = model.build(lambda *_: None)
    path = tmp_path / "band.yaml"
    path.write_text(f"""
setups:
  tied:
    props:
      - {{id: bar, kind: cylinder, axis: x, radius: 0.014, length: 1.2, at: [0.0, 2.3, 0.0]}}
      - {{id: band, kind: band, at: [-0.08, 2.29, 0.01], anchor: {anchor}, length: 1.0, longest: 2.5, radius: 0.006}}
poses:
  tied_hang: {{base: chin_up_hang, setup: tied}}
""")
    motion = pose.Motion(m.skeleton, [ROOT / "rig" / "motion", path], anchors=anchors.load(m.skeleton))
    with pytest.raises(ValueError, match=re.escape(f"band band ends at a point anchor with its side, not {anchor!r}")):
        anchors.pose_hold(motion, "tied_hang")


@pickled
def test_bands_that_are_slack_overstretched_or_run_through_the_body_or_a_prop_fail_by_name(tmp_path):
    import json

    from pipeline import bake

    with pytest.raises(SystemExit, match=r"check\(s\) failed"):
        bake.run(ROOT / "tests" / "data" / "bands_wrong.yaml", tmp_path, log=lambda *_: None)
    results = {r["name"]: r for r in json.loads((tmp_path / "report.json").read_text())}
    detail = results["bands"]["detail"]
    assert not results["bands"]["ok"]
    for problem in (
        "pose band_slack: band slack by 177.6 mm: a band is drawn taut only",
        "pose band_too_short: band stretched 122.4 mm past its longest",
        "pose band_through_body: band through the body by 79.",
        "pose band_through_post: band through post_r by 32.",
    ):
        assert problem in detail, detail
    assert all(r["ok"] for name, r in results.items() if name != "bands"), [r for r in results.values() if not r["ok"]]


@pickled
def test_a_bar_through_a_limb_or_a_thumb_fails_where_the_body_s_points_read_it_clear(tmp_path):
    import json

    from pipeline import bake, lite, model
    from pipeline.paths import RIG

    data = ROOT / "tests" / "data"
    results = bake.run(data / "against_the_body.yaml", tmp_path / "against", log=lambda *_: None)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    with pytest.raises(SystemExit, match=r"check\(s\) failed"):
        bake.run(data / "through_the_body.yaml", tmp_path / "through", log=lambda *_: None)
    report = {r["name"]: r for r in json.loads((tmp_path / "through" / "report.json").read_text())}
    assert [name for name, r in report.items() if not r["ok"]] == ["anchors and props", "anchors and props, lite"]
    for name in ("anchors and props", "anchors and props, lite"):
        detail = report[name]["detail"]
        assert detail.startswith("pose thigh_through_bar: bar into thigh_r by 56."), detail
        assert "pose thumb_through_bar: bar into thumb_0" in detail and "where it holds by 20." in detail, detail
    # each by itself, on both models: the body's points alone read it clear, as the check did before (ADR 42)
    m, light = model.build(lambda *_: None), lite.build(lambda *_: None)
    sk = m.skeleton
    motion = pose.Motion(
        sk, [RIG / "motion", data / "through_the_body.yaml"], body=pose.Body(m), anchors=anchors.load(sk)
    )
    closed = pose.Surface(light)
    for name, measure in (
        ("forearms_through_bar", "sunk"),
        ("thigh_through_bar", "sunk"),
        ("thumb_through_bar", "pressed"),
    ):
        setup, hold = anchors.pose_hold(motion, name)
        q, root = placing.place_pose(m, motion, name)
        held = anchors.pose_frame(hold, motion.anchors).targets
        world = pose.world_matrices(sk, q, root)
        matrices = pose.skin_matrices(sk, world)
        for shown in (m, light):
            body = pose.Surface(shown)
            judged = m, body, world, body.posed(matrices), motion.setups[setup], held
            before = verify.against_props(*judged)[0][measure][0]
            inside = holds.props_inside(closed, closed.posed(matrices), motion.setups[setup])
            after = verify.against_props(*judged, closed, inside)[0][measure][0]
            assert before < holds.HOLD_LIMITS[measure] < after, (name, before, after)
