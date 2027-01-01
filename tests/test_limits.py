import json
import pickle
import types
from dataclasses import replace

import numpy as np
import pytest

from pipeline import limits, motionfile, pose
from pipeline.checks import body
from pipeline.paths import BODIES, ROOT, build_of
from pipeline.tissue import measure
from tests.shapes import armed_skeleton, chain_skeleton

CASES = json.loads((ROOT / "tests" / "data" / "joint_rules.json").read_text(encoding="utf-8"))
ARM = """limits:
  arm:
    flexion: {limit: [-60, 180], easy: [-40, 150]}
    abduction: {limit: [-40, 160], easy: [-20, 90]}
"""


def bare(skeleton):
    return pose.Motion(
        skeleton, {**{section: {} for section in motionfile.SECTIONS}, "body": skeleton.body}, anchors={}
    )


def yaml_file(tmp_path, text):
    path = tmp_path / "limits.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_limits_load_invalidates_on_fast_same_size_rewrite(tmp_path):
    sk = armed_skeleton()
    path = tmp_path / "limits.yaml"
    for _ in range(20):
        path.write_text("limits:\n  arm:\n    flexion: {limit: [-60, 180], easy: [-40, 150]}\n", encoding="utf-8")
        assert limits.load(sk, path)["arm_r"]["flexion"]["easy"] == [-40, 150]
        path.write_text("limits:\n  arm:\n    flexion: {limit: [-60, 180], easy: [-70, 150]}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="limit <= easy"):
            limits.load(sk, path)


def test_what_a_joint_has_of_its_own_goes_before_what_its_chain_gives_it(tmp_path):
    sk = armed_skeleton()
    sk.chains["arms"] = ["arm_r", "arm_l"]
    own = "  arm_r:\n    flexion: {limit: [-10, 20], easy: [0, 5]}\n"
    chain = "  arms:\n    flexion: {limit: [-60, 180], easy: [-40, 150]}\n"
    for text in (chain + own, own + chain):
        ranges = limits.load(sk, yaml_file(tmp_path, "limits:\n" + text))
        assert ranges["arm_r"]["flexion"] == {"limit": [-10, 20], "easy": [0, 5]}
        assert ranges["arm_l"]["flexion"] == {"limit": [-60, 180], "easy": [-40, 150]}
    with pytest.raises(ValueError, match="given twice"):
        limits.load(sk, yaml_file(tmp_path, "limits:\n" + chain + chain.replace("arms", "arm")))


def test_a_range_counts_between_the_bones_and_each_body_has_its_own(tmp_path):
    sk = armed_skeleton()
    sk.chains["arms"] = ["arm_r", "arm_l"]
    given = "rest: [12], limit: [-10, 150], easy: [0, 145], female: {limit: [-14, 154]}"
    path = yaml_file(tmp_path, f"limits:\n  arms:\n    flexion: {{{given}}}\n")
    for arm in ("arm_r", "arm_l"):
        assert limits.load(sk, path)[arm]["flexion"] == {"limit": [-22, 138], "easy": [-12, 133], "rest": 12}
        hers = limits.load(replace(sk, body="female"), path)
        assert hers[arm]["flexion"] == {"limit": [-26, 142], "easy": [-12, 133], "rest": 12}
    for wrong, problem in (
        (given.replace("female", "male_"), "unknown entry 'male_'"),
        (given.replace("{limit", "{limti"), "unknown entry 'limti'"),
        (given.replace("[12]", "[12, 5]"), "arm_r.flexion needs one `rest` for each pair of its 2 joints"),
        (given.replace("[12]", "[]"), "needs one `rest` for each pair"),
    ):
        with pytest.raises(ValueError, match=problem):
            limits.load(sk, yaml_file(tmp_path, f"limits:\n  arms:\n    flexion: {{{wrong}}}\n"))


@pytest.mark.parametrize(
    "rule, problem",
    [
        ("{of: arm.flexion, max: {limit: 10}, twirl: 3}", "unknown entry 'twirl'"),
        ("{max: {limit: 10}}", "needs `of` or `oval`"),
        ("{of: arm.flexion}", "needs `min` or `max`"),
        ("{of: leg.flexion, max: {limit: 10}}", "no joint or chain called 'leg'"),
        ("{of: arm.twirl, max: {limit: 10}}", "arm_r has no rotation 'twirl'"),
        ("{of: arm.flexion, max: {easy: 10}}", "needs `limit`"),
        ("{of: arm.flexion, max: {easy: 20, limit: 10}}", "the easy end lies outside the limit"),
        ("{of: arm.flexion, by: arm.abduction, at: [0, 0], max: {limit: [1, 2]}}", "`at` has to grow"),
        ("{of: arm.flexion, by: arm.abduction, at: [0, 9], max: {limit: [1, 2, 3]}}", "`limit` needs 2"),
        ("{oval: [arm.flexion, forearm.flexion]}", "forearm_r has no rotation 'flexion'"),
        ("{oval: [arm.flexion, girdle.upward]}", "girdle_r.upward has no range"),
    ],
)
def test_a_rule_that_cannot_be_read_is_refused_by_its_name(tmp_path, rule, problem):
    path = yaml_file(tmp_path, f"{ARM}together:\n  odd: {rule}\n")
    with pytest.raises(ValueError, match="together: odd") as refused:
        limits.rules(armed_skeleton(), path)
    assert problem.replace("`", "") in str(refused.value).replace("`", "")


def test_a_section_nobody_reads_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown section 'togther'"):
        limits.load(armed_skeleton(), yaml_file(tmp_path, ARM + "togther: {}\n"))


def ruled(tmp_path, together, skeleton=None, more=ARM):
    return limits.Together(skeleton or armed_skeleton(), yaml_file(tmp_path, f"{more}together:\n{together}"))


def test_a_rule_holds_on_each_side_by_itself_and_moves_with_the_rotations_it_names(tmp_path):
    together = ruled(tmp_path, "  odd: {of: arm.flexion, max: {easy: 20, limit: 50, per: {arm.abduction: 0.5}}}\n")
    assert [rule["name"] for rule in together.rules] == ["odd", "odd"]
    pose_ = {"arm_r": {"flexion": 60}, "arm_l": {"flexion": 60, "abduction": 20}}
    assert together.outside(pose_) == [("odd", ("arm_r.flexion",), pytest.approx(10))]
    assert [b.by for b in together.outside(pose_, "easy")] == [pytest.approx(40), pytest.approx(30)]
    below = {"arm_r": {"flexion": 45, "abduction": -30}}
    assert together.outside(below) == []


def test_an_oval_shares_out_two_ranges_and_shrinks_with_a_third(tmp_path):
    sk = chain_skeleton(3)
    x, y, z = np.eye(3)
    for name in sk.names:
        sk.axes[name] = {"bend": z, "turn": y, "bow": x}
    sk.chains["column"] = list(sk.names)
    ranges = "limits:\n  column:\n" + "".join(
        f"    {name}: {{limit: [-{end}, {end}], easy: [-{end / 2:g}, {end / 2:g}]}}\n"
        for name, end in (("bend", 10), ("turn", 20), ("bow", 30))
    )
    less = "{column.turn: {by: column.bow, at: [0, 1], lost: [0, 0.5]}}"
    together = ruled(tmp_path, f"  odd: {{oval: [column.bend, column.turn], less: {less}}}\n", sk, ranges)
    first, second = sk.names[:2]
    assert len(together.rules) == 3
    assert together.outside({first: {"bend": 10}}) == together.outside({first: {"turn": -20}}) == []
    both = together.outside({first: {"bend": 10, "turn": 20}})
    assert both == [("odd", (f"{first}.bend", f"{first}.turn"), pytest.approx(np.hypot(10, 20) * (1 - np.sqrt(0.5))))]
    bowed = {name: {"bow": 30} for name in sk.names}
    assert together.outside({**bowed, second: {"bow": 30, "turn": 10}}) == []
    assert together.outside({**bowed, second: {"bow": 30, "turn": 11}})[0].by == pytest.approx(1)
    assert together.outside({first: {"bow": 30}, second: {"bow": 15, "turn": 15.5}})[0].by == pytest.approx(0.5)


@pytest.fixture(scope="module", params=BODIES)
def built(request):
    path = build_of(request.param) / "model.pkl"
    if not path.exists():
        pytest.skip(f"build the {request.param} model first")
    with open(path, "rb") as f:
        skeleton = pickle.load(f).skeleton
    skeleton.body = request.param
    return types.SimpleNamespace(body=request.param, skeleton=skeleton, together=limits.Together(skeleton))


def bent(sk, joint, degrees):
    M = pose.matrices(sk, {joint: {"flexion": degrees}})
    k = sk.index(joint)
    line = [sk.parents[k], k, sk.child(k)]
    above, at, below = ((M[j] @ np.append(sk.positions[j], 1))[:3] for j in line)
    axis = M[sk.parents[k]][:3, :3] @ sk.axes[joint]["flexion"]
    one, other = (way - way @ axis * axis for way in (at - above, below - at))
    return np.degrees(np.arctan2(np.cross(one, other) @ axis, one @ other))


@pytest.mark.parametrize("joint", ["forearm_r", "index_02_r", "middle_02_r", "ring_02_r", "little_02_r"])
def test_elbow_and_fingers_are_bent_at_rest_as_the_ranges_say_and_can_be_straightened(built, joint):
    own = limits.load(built.skeleton)[joint]["flexion"]
    assert bent(built.skeleton, joint, 0) == pytest.approx(own["rest"], abs=2)
    assert bent(built.skeleton, joint, own["limit"][0]) < 2


def test_no_rule_keeps_a_range_short_of_its_end_in_every_pose(built):
    ranges, seen = limits.load(built.skeleton), 0
    for rule in limits.rules(built.skeleton):
        for part in rule["parts"]:
            joint, _, rotation = next(iter(part["of"])).rpartition(".")
            own = ranges[joint].get(rotation) if len(part["of"]) == 1 else None
            for k, (end, widest) in enumerate(zip(limits.ENDS, (min, max))):
                for level in limits.LEVELS if own else ():
                    tables = [table[level] for table in part.get(end, ()) if level in table]
                    far = sum(widest(np.ravel(values)) for values in tables)
                    assert not tables or widest(far, own[level][k]) == far, (rule["name"], joint, rotation, level)
                    seen += bool(tables)
    assert seen > 40


def test_a_joint_with_one_axis_is_read_back_next_to_its_range(built):
    sk, q = built.skeleton, np.tile(pose.IDENTITY, (1, len(built.skeleton.names), 1)).astype(float)
    q[0, sk.index("radius_r")] = pose.quat(sk.axes["radius_r"]["supination"], -180.5)
    (past,) = built.together.breaches(built.together.excess_of(q)[0])
    low, _ = limits.load(sk)["radius_r"]["supination"]["limit"]
    assert past.rule == "range" and past.by == pytest.approx(low + 180.5)


def test_what_one_angle_moves_together_goes_as_far_as_each_of_it(built, monkeypatch):
    sk, ranges = built.skeleton, limits.load(built.skeleton)
    own = [ranges[joint]["flexion"]["limit"] for joint in sk.chains["fingers_01"]]
    assert len(own) == 8
    assert limits.spans(sk)["fingers_01"]["flexion"]["limit"] == [max(a for a, _ in own), min(b for _, b in own)]
    stiff = {"limit": [-5, 60], "easy": [0, 50]}
    monkeypatch.setattr(limits, "load", lambda _: ranges | {j: {"flexion": stiff} for j in ("index_01_l", "forearm_l")})
    for target in ("fingers_01", "forearm"):
        assert limits.spans(sk)[target]["flexion"] == stiff


@pytest.mark.parametrize("case", CASES["allowed"], ids=lambda c: c["name"])
def test_what_a_body_can_do_is_allowed(built, case):
    assert built.together.outside(case["angles"]) == []


@pytest.mark.parametrize("case", CASES["refused"], ids=lambda c: c["name"])
def test_what_no_body_can_do_is_refused_by_the_rule_that_knows_why(built, case):
    outside = built.together.outside(case["angles"])
    found = {" ".join((b.rule, *b.of)) if b.rule == limits.CONTACT else b.rule for b in outside}
    where = case["by"]
    assert set(where[built.body] if isinstance(where, dict) else where) <= found


def test_hand_on_the_other_elbow_intersects_the_skull_and_the_other_humerus(built):
    name = "hand on the other elbow, bent behind the head"
    case = next(c for c in CASES["refused"] if c["name"] == name)
    with (build_of(built.body) / "model.pkl").open("rb") as f:
        model = pickle.load(f)
    bones = model.layers["bones"]
    cell = {part.id: part.cell for part in model.instances}
    points = pose.skinned(bones, pose.matrices(built.skeleton, case["angles"]))
    hand = points[bones.cell == cell["hand_bones_r"]]
    for other in ("skull", "humerus_l"):
        faces = bones.F[(bones.cell[bones.F] == cell[other]).all(axis=1)]
        assert np.any(measure.winding(hand, points, faces) > 0.5), other


@pytest.mark.parametrize("case", CASES["room"], ids=lambda c: c["name"])
def test_how_far_a_rotation_may_go_with_the_others_as_they_are(built, case):
    low, high = built.together.room(case["joint"], case["rotation"], case["angles"])
    assert case["low"][0] - 0.01 <= low <= case["low"][1] + 0.01
    assert case["high"][0] - 0.01 <= high <= case["high"][1] + 0.01


def test_the_arms_own_angles_say_where_it_points(built):
    def arm(side="_r", **angles):
        joint = "upper_arm" + side
        row = built.together.rows([{joint: angles}])[0]
        return [float(row[built.together.column[f"{joint}.{what}"]]) for what in limits.ARM]

    lift, plane, turn, rhythm = arm(abduction=80)
    assert (lift, plane, turn) == (pytest.approx(90, abs=1), pytest.approx(0, abs=3), pytest.approx(0, abs=6))
    assert rhythm == pytest.approx(0.36 * (80 - 30), abs=0.5)
    assert arm(flexion=90)[1] == pytest.approx(90, abs=12)
    assert arm(abduction=80, horizontal=90)[1] == pytest.approx(90, abs=3)
    assert arm(flexion=-60)[1] == pytest.approx(-90, abs=20)
    assert arm(abduction=80, rotation=40)[2] - turn == pytest.approx(40, abs=0.01)
    for angles in ({"flexion": 70, "horizontal": 20}, {"abduction": 110, "rotation": -30}, {"flexion": -50}):
        assert arm(**angles) == pytest.approx(arm("_l", **angles), abs=1e-3)
    assert arm(flexion=-80)[3] < 0


@pytest.mark.parametrize("side", ["_r", "_l"])
def test_axial_rotation_changes_neither_the_arm_direction_nor_the_shoulder_rhythm(built, side):
    arm, together = "upper_arm" + side, built.together
    poses = [{arm: {"flexion": 70, "rotation": turn}} for turn in (0, 40)]
    rows = together.rows(poses)
    columns = [together.column[f"{arm}.{angle}"] for angle in ("lift", "plane", "rhythm")]
    np.testing.assert_allclose(rows[0, columns], rows[1, columns], rtol=0, atol=1e-10)
    motion = bare(built.skeleton)
    before, after = (motion.solve(angles) for angles in poses)
    girdle = pose.girdle(built.skeleton, built.skeleton.config["drivers"]["shoulder_rhythm"], side)
    np.testing.assert_allclose(before[girdle], after[girdle], rtol=0, atol=1e-12)


@pytest.mark.parametrize("side", ["_r", "_l"])
def test_arm_turn_tracks_the_axis_of_both_forearm_bones_as_the_elbow_bends(built, side):
    sk = built.skeleton
    arm, joint = "upper_arm" + side, "forearm" + side
    bone, fore = limits.arm_bones(sk, arm)
    direction = sk.forearm_direction * ([-1, 1, 1] if side == "_l" else 1)
    q = bare(sk).solve({joint: {"flexion": 90}})
    pointed = pose.world_matrices(sk, q)[sk.index(joint), :3, :3] @ direction
    square = pointed - (pointed @ bone) * bone
    np.testing.assert_allclose(fore, square / np.linalg.norm(square), atol=1e-10)


def random_poses(together, n):
    rng = np.random.default_rng(5)

    def some(r):
        return float(rng.uniform(*r["limit"]) * rng.choice([0, 0.4, 0.8]))

    return [
        {joint: {rotation: some(r) for rotation, r in turns.items()} for joint, turns in together.ranges.items()}
        for _ in range(n)
    ]


def test_many_poses_at_once_read_as_each_by_itself(built):
    poses = random_poses(built.together, 20)
    for level in limits.LEVELS:
        together = built.together.excess(poses, level)
        for row, one in zip(together, poses):
            assert np.allclose(row, built.together.excess([one], level)[0], atol=1e-9)


def test_frames_are_read_back_from_the_joints_rotations(built):
    together, motion = (
        built.together,
        bare(built.skeleton),
    )
    poses = random_poses(together, 40)
    q = np.array([motion.solve(angles) for angles in poses])
    named, read = together.excess(poses), together.excess_of(q)
    contact = [k for k, (rule, _) in enumerate(together.terms) if rule == limits.CONTACT]
    assert np.allclose(named[:, contact], read[:, contact], atol=1e-6)
    ranges = [k for k, (rule, _) in enumerate(together.terms) if rule == limits.RANGE]
    assert (read[:, ranges] < 0.05).all()
    X = together.named(q)
    for n in range(len(poses)):
        again = {}
        for key, column in together.column.items():
            joint, _, rotation = key.rpartition(".")
            if rotation not in limits.ARM and joint not in built.skeleton.driven:
                again.setdefault(joint, {})[rotation] = float(X[n, column])
        alike = np.abs(np.sum(motion.solve(again) * q[n], axis=1))
        assert np.degrees(2 * np.arccos(np.clip(alike.min(), 0, 1))) < 0.1


def test_a_pose_settles_inside_everything_and_keeps_what_it_is_told_to(built):
    together = built.together
    for joint, rotation, degrees, others in (
        ("thigh_r", "flexion", -55, {}),
        ("shin_r", "rotation", 40, {}),
        ("thigh_l", "flexion", 143, {}),
        ("upper_arm_r", "rotation", 130, {"abduction": 40}),
        ("upper_arm_r", "abduction", -15, {}),
    ):
        angles = {joint: {**others, rotation: degrees}}
        assert together.outside(angles)
        settled = together.settled(angles, [(joint, rotation)])
        assert settled[joint][rotation] == degrees and together.outside(settled) == []
    allowed = CASES["allowed"][0]["angles"]
    assert together.settled(allowed) == allowed


def test_the_shapes_overlap_by_what_a_limb_lies_in_the_body(built):
    path = build_of(built.body) / "release.pkl"
    if not path.exists():
        pytest.skip(f"build the {built.body} release first")
    with open(path, "rb") as f:
        release = pickle.load(f)
    together, solid = built.together, body.Limbs(release.rigged, release.lite)
    motion = bare(release.rigged.skeleton)
    trunk = ("pelvis", "waist", "lower_chest", "chest", "girdle")
    lower = [k for k, (rule, of) in enumerate(together.terms) if rule == limits.CONTACT and of[0] in trunk]
    lower = [k for k in lower if together.terms[k][1][1] in ("forearm_r", "hand_r", "fingers_r", "fingertips_r")]
    rng = np.random.default_rng(2)
    poses = [
        {
            "upper_arm_r": {"flexion": flexion, "abduction": abduction, "rotation": rotation},
            "forearm_r": {"flexion": bend},
        }
        for flexion, abduction, rotation, bend in rng.uniform((-30, -20, -60, 0), (80, 10, 0, 110), (3000, 4))
    ]
    forearm_may_sink = 0.012
    overlap = together.excess(poses)[:, lower].max(axis=1) + forearm_may_sink
    close = np.flatnonzero((overlap > -0.015) & (overlap < 0.05))[:120]
    depth = np.array([np.where(solid.parts["lower"], solid.depth(motion.solve(poses[n])), 0).max() for n in close])
    off = (overlap[close] - depth)[(depth > 0.002) & (depth < 0.04)]
    assert len(off) > 40
    assert abs(np.median(off)) < 0.008 and np.abs(off).max() < 0.04
    assert np.percentile(np.abs(off), 80) < 0.018
    assert np.percentile(overlap[close][depth == 0], 90) < 0.012
