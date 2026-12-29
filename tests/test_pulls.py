"""The lines along which the muscles pull (pulls.py) on the skeletons of both bodies."""

import json
import pickle
import types

import jsonschema
import numpy as np
import pytest

from pipeline import bodies, limits, lines, pose, pulls, stretch, tables
from pipeline.checks import lengths
from pipeline.checks.lengths import mirrored
from pipeline.paths import BODIES, ROOT, build_of

LINES = tables.read(lines.TABLE)["muscles"]


@pytest.fixture(scope="module", params=BODIES)
def body(request):
    """A body's skeleton, its Pulls and a few poses that bend every joint as far as it goes easily."""
    path = build_of(request.param) / "model.pkl"
    if not path.exists():
        pytest.skip(f"build the {request.param} model first")
    skeleton = pickle.loads(path.read_bytes()).skeleton
    skeleton.body = request.param
    motion, spans, poses = pose.Motion(skeleton, []), limits.spans(skeleton), []
    for share in np.random.default_rng(0).uniform(size=(4, len(spans), 3)):
        spec = {}
        for (joint, rotations), at in zip(spans.items(), share, strict=True):
            for (rotation, ends), k in zip(rotations.items(), at):
                angle = float(ends["easy"][0] + k * np.ptp(ends["easy"]))
                spec.setdefault(joint, {})[rotation] = limits.shared(skeleton, joint, rotation, angle)
        poses.append(motion.solve(spec))
    pull = pulls.Pulls(types.SimpleNamespace(skeleton=skeleton))
    return types.SimpleNamespace(skeleton=skeleton, pull=pull, poses=np.array(poses), motion=motion)


def worlds(skeleton, q):
    return np.asarray(pose.world_matrices(skeleton, q, np.zeros(3)))


def turned(skeleton, q, joint, axis, angle):
    """The pose q with a joint turned on about an axis of its parent; what goes a share of its way goes with it."""
    out = q.copy()
    out[joint] = pose.qmul(pose.quat(axis, np.degrees(angle)), q[joint])
    for k, between in enumerate(skeleton.eases.get(joint, ()), start=1):
        out[between] = pose.slerp(pose.IDENTITY, out[joint], k / (len(skeleton.eases[joint]) + 1))
    return out


def test_a_lever_arm_is_how_far_the_line_shortens_as_the_joint_turns(body):
    pull, step = body.pull, 1e-5
    for q in body.poses:
        world = worlds(body.skeleton, q)
        U, C = pull.axes(world)
        arms = pull.arms(world, U, C)
        for i, turn in enumerate(pull.turns):
            if turn.kind in ("fingers", "slide") or turn.part in ("blade", "body"):
                continue
            axis = world[pull.parents[turn.joint], :3, :3].T @ U[i]
            ahead, back = (
                pull.lengths(worlds(body.skeleton, turned(body.skeleton, q, turn.joint, axis, a)))
                for a in (step, -step)
            )
            assert np.allclose(arms[i], (back - ahead) / (2 * step), atol=1e-6), turn


def test_the_collarbone_follows_the_blade_in_its_lever_arms(body):
    """A turn of the blade alone, with the collarbone turned on to where the two meet."""
    pull, sk, step = body.pull, body.skeleton, 1e-5
    q = body.poses[0]
    world = worlds(sk, q)
    U, C = pull.axes(world)
    arms = pull.arms(world, U, C)
    blade, collar = pull.index["scapula_r"], pull.index["clavicle_r"]
    below = pull.below[blade]
    for what in "xyz":
        i, found = pull.at["blade", "r", what], []
        for a in (step, -step):
            R, moved = pose.qmat(pose.quat(U[i], np.degrees(a))), world.copy()
            moved[below, :3, :3] = R @ world[below, :3, :3]
            moved[below, :3, 3] = (world[below, :3, 3] - C[i]) @ R.T + C[i]
            root = world[collar, :3, 3]
            meet = [
                w[blade, :3, :3] @ (pull.acromion["r"] - sk.positions[blade]) + w[blade, :3, 3] for w in (world, moved)
            ]
            along, there = (p - root for p in meet)
            across = np.cross(along, there)
            size = np.linalg.norm(across)
            turn = pose.quat(across / size, np.degrees(np.arctan2(size, along @ there)))
            moved[collar, :3, :3] = pose.qmat(turn) @ world[collar, :3, :3]
            found.append(pull.lengths(moved))
        # what winds round a joint goes with half its turn: the lines that pass the blade keep their side in this pose
        assert np.allclose(arms[i], (found[1] - found[0]) / (2 * step), atol=2e-4), what


def test_the_left_side_pulls_in_a_pose_as_the_right_one_does_in_its_mirror_image(body):
    pull, sk = body.pull, body.skeleton
    right, left = pull.strand_side == "r", pull.strand_side == "l"
    for q in body.poses:
        here, there = (worlds(sk, p) for p in (q, mirrored(sk, q)))
        assert np.allclose(pull.lengths(here)[right], pull.lengths(there)[left], atol=1e-9)
        a, b = pull.arms(here, *pull.axes(here)), pull.arms(there, *pull.axes(there))
        for (part, side, what), i in pull.at.items():
            if (
                side == "r"
            ):  # the twin of a turn about y or z of the parent runs the other way round, a slide along x too
                other = b[pull.at[part, "l", what]]
                assert np.allclose(np.abs(a[i][right]), np.abs(other[left]), atol=1e-9), (part, what)


def test_no_line_jumps_as_a_joint_turns_from_end_to_end(body):
    """No more than 5 mm for each degree, in steps of a degree or less: a lever arm of 29 cm."""
    sk = body.skeleton
    for joint, rotations in limits.spans(sk).items():
        for rotation, ends in rotations.items():
            angles = np.linspace(*ends["limit"], 16)
            Q = [body.motion.solve({joint: {rotation: limits.shared(sk, joint, rotation, float(a))}}) for a in angles]
            steps = np.linspace(0, 1, 21)[:-1, None, None]
            fine = np.concatenate([pose.slerp(a, b, steps) for a, b in zip(Q, Q[1:])])
            lengths = body.pull.lengths(np.asarray(pose.world_matrices(sk, fine, np.zeros((len(fine), 3)))))
            assert np.abs(np.diff(lengths, axis=0)).max() < 0.005 * np.ptp(angles) / 300, (joint, rotation)


def test_the_metadata_has_every_line_in_the_form_its_schema_asks_for(body):
    block = json.loads(json.dumps(pulls.describe(body.skeleton)))
    schema = json.loads((ROOT / "schema" / "metadata.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(block, {**schema["properties"]["muscles"], "$defs": schema["$defs"]})
    working = [name for name, own in LINES.items() for line in own if "newtons" in line]
    assert [line["muscle"] for line in block["lines"]] == working
    for entry, (_, path) in zip(block["lines"], pulls.works(body.skeleton), strict=True):
        assert [body.skeleton.index(p["joint"]) for p in entry["path"]] == [p.joint for p in path]
        assert np.allclose([p["offset"] for p in entry["path"]], [p.offset for p in path], atol=1e-6)
        assert [len(p.get("winds", ())) for p in entry["path"]] == [len(p.winds) for p in path]


def test_another_body_has_its_places_where_its_tissue_went_and_winds_round_what_is_as_much_smaller():
    if not (build_of("female") / "model.pkl").exists():
        pytest.skip("build the female model first")
    his, hers = (pickle.loads((build_of(b) / "model.pkl").read_bytes()).skeleton for b in BODIES)
    his.body, hers.body = BODIES
    size = bodies.load("female")["stature"]
    for a, b in zip(lines.load(his), lines.load(hers), strict=True):
        assert (a.muscle, a.newtons) == (b.muscle, b.newtons)
        for (i, p), (j, q) in zip(a.points, b.points, strict=True):
            assert i == j
            carried, _ = bodies.place(hers, his.names[i], p)
            assert np.allclose(q, carried)
        for bone, given in a.around.items():
            if given != lines.PAST:
                assert b.around[bone][0] == pytest.approx(given[0] * size)


# ---- the check of which way they pull

ELBOW = {"forearm.flexion": (1, None)}


@pytest.fixture
def bending(body, monkeypatch):
    """The check over the bend of the elbow alone, of these stretch paths, with the brachialis alone said to bend it."""
    spans = {"forearm": limits.spans(body.skeleton)["forearm"]}
    monkeypatch.setattr(lengths.limits, "spans", lambda skeleton: spans)

    def check(paths, **does):
        does = {muscle: {} for muscle in body.pull.muscles} | {"brachialis": ELBOW} | does
        return lengths.check_pulling(body, [], body.motion, paths, does)

    return check


def drawn(skeleton):
    return {"brachialis_r": stretch._drawn(skeleton, {"brachialis"})["brachialis"]}


def test_a_path_held_where_the_muscle_lies_on_bone_right_above_the_elbow_fails_the_check(body, bending):
    """The brachialis as it was taken from the mesh (1.2.0): the bend brought the forearm's place behind the last one on
    the upper arm, so that the muscle that bends the elbow lengthened."""
    ok, detail = bending(drawn(body.skeleton))
    assert ok and detail.startswith("2 directions of 1 paths of the stretch"), detail
    points = [("upper_arm_r", (-0.0335, -0.1019, 0.0066)), ("upper_arm_r", (-0.0532, -0.2714, 0.0031)),
              ("forearm_r", (-0.0013, -0.0306, 0.0105)), ("radius_r", (0.0027, -0.0083, 0.0096))]  # fmt: skip
    old = [(body.skeleton.index(j), np.array(p) + body.skeleton.positions[body.skeleton.index(j)]) for j, p in points]
    ok, detail = bending({"brachialis_r": stretch._with_wraps(body.skeleton, old)})
    assert not ok and detail.startswith("brachialis at forearm.flexion"), detail
    assert "(stretch) turns it the wrong way by" in detail


def test_a_stretch_along_one_edge_of_a_muscle_that_fans_out_fails_the_check(body, monkeypatch):
    """The subscapularis along its upper part alone, which slackens as the arm goes up while the whole is stretched."""
    sk, table = body.skeleton, lines.load(body.skeleton, {"subscapularis"})
    ok, detail = lengths.check_pulling(body, [], body.motion, stretch._drawn(sk, {"subscapularis"}))
    assert ok, detail
    with monkeypatch.context() as patch:
        patch.setattr(lines, "load", lambda *given: table[1:])
        upper = stretch._drawn(sk, {"subscapularis"})
    ok, detail = lengths.check_pulling(body, [], body.motion, upper)
    assert not ok and detail.startswith("subscapularis at upper_arm."), detail
    assert "is stretched otherwise than it pulls by" in detail


def test_a_line_whose_length_jumps_and_names_the_table_lacks_fail_the_check(body, bending, monkeypatch):
    ok, detail = bending(drawn(body.skeleton), brachialis=ELBOW | {"elbow.flexion": (1, None)})
    assert not ok and detail.startswith("rig/muscles.yaml has rotations that the rig has not: elbow.flexion of brach")
    ok, detail = bending(drawn(body.skeleton) | {"scarf_r": drawn(body.skeleton)["brachialis_r"]})
    assert not ok and detail.startswith("rig/muscles.yaml does not say what scarf does;")
    smooth, elbow = pulls.Pulls.lengths, body.skeleton.index("forearm_r")

    def stepped(self, worlds):  # 5 % longer at once past 50 degrees of bend
        upper, lower = (worlds[..., j, :3, :3] for j in (self.parents[elbow], elbow))
        cosine = (np.trace(np.swapaxes(upper, -1, -2) @ lower, axis1=-2, axis2=-1) - 1) / 2
        far = (cosine < np.cos(np.radians(50)))[..., None] & (self.strand_muscle == "soleus")
        return smooth(self, worlds) * np.where(far, 1.05, 1.0)

    monkeypatch.setattr(pulls.Pulls, "lengths", stepped)
    ok, detail = bending(drawn(body.skeleton))
    assert not ok and detail.startswith("jump: soleus +0.050 at forearm.flexion step"), detail


def test_a_muscle_that_turns_over_is_asked_for_each_way_on_its_side_of_the_angle_and_for_none_near_it():
    angles = np.linspace(-30, 150, 37)
    turning = 0.02 * np.abs(np.radians(angles - 60))  # bends with 2 cm up to 60 degrees, then straightens with as much
    assert lengths.against(angles, turning, 1, 60)[0] == pytest.approx(0, abs=1e-12)
    arm, angle = lengths.against(angles, turning, -1, 60)
    assert arm == pytest.approx(0.02) and abs(angle - 60) > lengths.TURNING
    arm, angle = lengths.against(angles, turning, 1, None)
    assert arm == pytest.approx(0.02) and angle > 60
    late = 0.02 * np.abs(np.radians(angles - 75))  # turns over 15 degrees later than it is said to
    assert lengths.against(angles, late, 1, 60)[0] == pytest.approx(0, abs=1e-12)


# ---- what a line winds round, on one hinge


def wound(u, v, way, radius=0.02, drum=False, rest=0.0):
    """(length, how it grows with u, with v, with the side) past one ball or drum."""
    one = pulls.Pulls.__new__(pulls.Pulls)
    one.drum, one.radius = np.array([drum]), np.array([radius])
    past = one._wound(*(np.array([x], float) for x in (u, v, way, rest)))
    return [np.asarray(x)[0] for x in past]


def at(degrees, distance=0.2):
    """A point round the x axis, from the front (0) up (90)."""
    return distance * np.array([0.0, np.sin(np.radians(degrees)), np.cos(np.radians(degrees))])


def around(angle, radius=0.02, distance=0.2):
    """The length round something of a radius from one place to another so far round it, both as far from its middle."""
    r = radius * ((radius / distance) ** pulls.NEAR * 2 + 1) ** (-1 / pulls.NEAR)
    return 2 * np.sqrt(distance**2 - r**2) + r * (np.radians(angle) - 2 * np.arccos(r / distance))


@pytest.mark.parametrize("drum", [False, True])
def test_a_line_keeps_to_its_side_also_past_half_a_turn_and_runs_straight_where_it_clears_what_lies_there(drum):
    """From a place above a hinge to one below it, before it at the front, which opens as the joint bends back."""
    way = {"way": [1.0, 0, 0] if drum else at(0, 1.0), "drum": drum, "rest": np.radians(150)}
    assert wound(at(40), at(-40), **way)[0] == pytest.approx(np.linalg.norm(at(40) - at(-40)))
    for half in (85, 95, 120):
        assert wound(at(half), at(-half), **way)[0] == pytest.approx(around(2 * half))


def test_a_line_runs_along_a_drum_as_it_winds_round_it():
    aside = np.array([0.05, 0, 0])
    flat = wound(at(95), at(-95), [1.0, 0, 0], drum=True, rest=np.radians(150))[0]
    along = wound(at(95) - aside, at(-95) + aside, [1.0, 0, 0], drum=True, rest=np.radians(150))[0]
    assert along == pytest.approx(np.hypot(flat, 0.1))


def test_nothing_jumps_as_a_place_comes_nearer_than_what_the_line_winds_round():
    lengths = [wound(at(120, d), at(-120), at(0, 1.0))[0] for d in np.linspace(0.05, 0.001, 200)]
    assert np.all(np.diff(lengths) < 0) and np.diff(lengths).min() > -0.001
