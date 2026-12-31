import json

import numpy as np
import pytest

from pipeline import catalog, model, pose, rig, stretch
from pipeline.checks import lengths
from pipeline.paths import DIST
from tests.shapes import box, chain_skeleton


def turn(v, degrees):
    t = np.radians(degrees)
    return np.array([v[0], v[1] * np.cos(t) - v[2] * np.sin(t), v[1] * np.sin(t) + v[2] * np.cos(t)])


def wrapped(p, q, c, radius, side):
    path = [stretch.Point(0, p - c), stretch.Point(0, q - c, (stretch.Wrap(1, radius, side),))]
    return stretch.length(chain_skeleton(2, 0.0), path)


def test_a_bend_away_from_the_path_wraps_it_round_the_joint_and_a_bend_towards_it_does_not():
    c, side, r = np.zeros(3), np.array([0.0, 0.0, 1.0]), 0.02
    p, q = np.array([0.0, 0.2, r]), np.array([0.0, -0.2, r])
    rest = np.pi - 2 * np.arctan2(r, 0.2)
    assert wrapped(p, q, c, r, side) == pytest.approx(0.4)
    a = np.hypot(0.2, r)
    tangents = 2 * np.sqrt(a * a - r * r)
    arc = rest + np.pi / 2 - 2 * np.arccos(r / a)
    assert wrapped(p, turn(q, 90), c, r, turn(side, 45)) == pytest.approx(tangents + r * arc)
    q2 = turn(q, -90)
    assert wrapped(p, q2, c, r, turn(side, -45)) == pytest.approx(np.linalg.norm(q2 - p))


def test_a_point_nearer_to_the_joint_than_the_sphere_shrinks_it_and_the_length_does_not_jump():
    c, side, r = np.zeros(3), np.array([0.0, 0.0, 1.0]), 0.02
    p = np.array([0.0, 0.2, 0.0])
    beyond = np.array([0.0, np.cos(np.radians(200)), np.sin(np.radians(200))])

    def length(distance):
        return wrapped(p, beyond * distance, c, r, side)

    outside, inside = length(r * (1 + 1e-7)), length(r * (1 - 1e-7))
    assert inside == pytest.approx(outside, abs=1e-6) and outside > np.linalg.norm(beyond * r - p) + 0.01
    assert length(r / 2) > np.linalg.norm(beyond * r / 2 - p)


def test_the_path_turns_from_the_short_way_to_round_its_side_without_a_jump_as_the_side_turns_behind():
    c, r = np.zeros(3), 0.02
    p, q = np.array([0.0, 0.2, 0.0]), 0.2 * turn(np.array([0.0, 1.0, 0.0]), 100)
    middle, normal = (p + q) / np.linalg.norm(p + q), np.array([1.0, 0.0, 0.0])
    sides = np.radians(np.arange(0, 180.01, 0.25))
    lengths = np.array([wrapped(p, q, c, r, np.cos(t) * middle + np.sin(t) * normal) for t in sides])
    touching = 2 * np.arccos(r / 0.2)
    assert lengths[0] == pytest.approx(np.linalg.norm(q - p))
    assert lengths[-1] == pytest.approx(2 * np.sqrt(0.04 - r * r) + r * (np.radians(260) - touching))
    assert np.all(np.diff(lengths) >= -1e-12)
    assert np.abs(np.diff(lengths)).max() < 0.05 * (lengths[-1] - lengths[0])
    square = lengths[np.abs(sides - np.pi / 2).argmin()]
    assert square == pytest.approx(0.4 * np.sin(np.radians(70)))


def test_a_structure_counts_as_stretched_against_the_longer_of_its_lengths_at_rest_and_at_ease(tmp_path):
    m, path = hinged_model(), tmp_path / "motion.yaml"
    paths = stretch.attachments(m)

    def found(stand):
        path.write_text(f"poses:\n  stand: {stand}\n")
        return stretch.stretched(m.skeleton, paths, bend(m.skeleton, -60), pose.Motion(m.skeleton, path))

    straight = found("{public: true}")
    assert 0 < straight["front"] < 1
    assert found("{j1: {flexion: -60}}") == {}
    assert found("{j1: {flexion: 60}}") == straight


def test_crossed_joints_are_those_the_path_turns_about():
    parents = [-1, 0, 1, 1, 3]
    assert stretch.crossed(parents, 2, 4) == [2, 3, 4]
    assert stretch.crossed(parents, 4, 0) == [4, 3, 1]
    assert stretch.crossed(parents, 1, 1) == []


def _layer(name, V, F, joint, cell):
    n = len(V)
    joints = np.zeros((n, 4), np.uint16)
    joints[:, 0] = joint
    weights = np.zeros((n, 4), np.float32)
    weights[:, 0] = 1.0
    cells = np.asarray(cell, np.uint16) * np.ones(n, np.uint16)
    shade = np.ones(n, np.float32)
    return model.Layer(name, V.astype(np.float32), V.astype(np.float32), model.uv_for(cells, shade), joints, weights,
                       F.astype(np.uint32), cells, shade)  # fmt: skip


def _grid(lo, hi, n=9):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    t = np.linspace(0, 1, n)
    face = np.array([[a, b] for a in t for b in t])
    out = []
    for axis in range(3):
        for end in (0.0, 1.0):
            uvw = np.insert(face, axis, end, axis=1)
            out.append(lo + uvw * (hi - lo))
    return np.unique(np.concatenate(out).round(9), axis=0)


def hinged_model():
    sk = chain_skeleton()
    lower = box((-0.02, 0.02, -0.02), (0.02, 0.28, 0.02))
    upper = box((-0.02, 0.32, -0.02), (0.02, 0.58, 0.02))
    V = np.concatenate([lower[0], upper[0]])
    F = np.concatenate([lower[1], upper[1] + 8])
    joint = np.repeat([0, 1], 8)
    bones = _layer("bones", V, F, 0, 0)
    bones.joints[:, 0] = joint
    muscle = _grid((-0.01, 0.1, 0.0201), (0.01, 0.5, 0.03))
    muscles = _layer("muscles", muscle, np.zeros((0, 3)), 0, 128)
    s = catalog.Structure("front", 128, "muscles", "midline", "test", {"en": "front"})
    m = model.Model(sk, {"muscles": muscles, "bones": bones}, [model.Instance("front", s, 128, "m")])
    return m


def bend(sk, degrees):
    q = np.tile(pose.IDENTITY, (len(sk.names), 1))
    q[1] = pose.quat((1, 0, 0), degrees)
    return q


def test_a_muscle_on_two_bones_attaches_to_both_and_lengthens_on_the_outside_of_the_bend():
    m = hinged_model()
    paths = stretch.attachments(m)
    assert [p.joint for p in paths["front"]][:: len(paths["front"]) - 1] == [0, 1]
    assert stretch.length(m.skeleton, paths["front"]) == pytest.approx(0.4, abs=0.02)
    longer = stretch.ratios(m.skeleton, paths, bend(m.skeleton, -60))["front"]
    shorter = stretch.ratios(m.skeleton, paths, bend(m.skeleton, 60))["front"]
    assert 1.04 < longer < 1.09
    assert shorter < 0.98
    assert longer >= stretch.STRETCHED


def test_a_muscle_with_few_points_attaches_where_its_surface_lies_on_the_bones():
    m = hinged_model()
    m.layers["muscles"] = _layer("muscles", *box((-0.01, 0.1, 0.0201), (0.01, 0.5, 0.03)), 0, 128)
    path = stretch.attachments(m)["front"]
    assert [path[0].joint, path[-1].joint] == [0, 1]
    assert stretch.length(m.skeleton, path) == pytest.approx(0.4, abs=0.02)


def test_a_path_along_a_line_is_as_long_as_the_muscle_and_lengthens_as_the_line_does(monkeypatch):
    m = hinged_model()
    line = stretch._with_wraps(m.skeleton, [(0, np.array([0.0, 0.2, 0.025])), (1, np.array([0.0, 0.4, 0.025]))])
    monkeypatch.setattr(stretch, "_drawn", lambda skeleton, muscles: {"front": line})
    whole = stretch.attachments(m)["front"]
    assert [p.joint for p in whole] == [0, 0, 1, 1]
    rest, own = stretch.length(m.skeleton, whole), stretch.length(m.skeleton, line)
    assert rest == pytest.approx(0.4, abs=0.02) and own == pytest.approx(0.2)
    bent = bend(m.skeleton, -60)
    assert stretch.length(m.skeleton, whole, bent) - rest == pytest.approx(stretch.length(m.skeleton, line, bent) - own)


def test_the_stretch_check_measures_of_all_paths_what_a_path_alone_does_and_of_some_the_same():
    sk = chain_skeleton()
    paths = {
        f"m{i}": [
            stretch.Point(0, np.array([0.01 * i, 0.05, 0.02])),
            stretch.Point(2, np.array([0.0, 0.1, 0.03 + 0.001 * i])),
        ]
        for i in range(40)
    }
    frames = np.stack([bend(sk, degrees) for degrees in (-40, 0, 25, 70)])
    rest = [stretch.length(sk, p) for p in paths.values()]
    got = lengths.measured(sk, paths, frames)
    alone = [[stretch.length(sk, p, q) / r for p, r in zip(paths.values(), rest)] for q in frames]
    assert np.array_equal(got, alone)
    rows, of = np.array([3, 0, 2, 0, 3]), np.array([5, 39, 0, 5, 5])
    some = stretch.laid(sk, paths).lengths_of(frames, rows, of)
    assert np.array_equal(some / np.array(rest)[of], got[rows, of])
    assert len(stretch.laid(sk, paths).lengths_of(frames, rows[:0], of[:0])) == 0


def test_the_metadata_lists_the_paths_as_the_pipeline_measures_them():
    m = hinged_model()
    paths = stretch.attachments(m)
    described = stretch.describe(m.skeleton, paths)
    again = stretch.listed(m.skeleton, [{"id": sid, "attachments": a} for sid, a in described.items()])
    q = bend(m.skeleton, -60)
    expected = stretch.ratios(m.skeleton, paths, q)["front"]
    assert stretch.ratios(m.skeleton, again, q)["front"] == pytest.approx(expected, abs=1e-5)


META = DIST / "human-muscle-rig.json"
built = pytest.mark.skipif(not META.exists(), reason="build the model first")


@pytest.fixture(scope="module")
def shipped():
    meta = json.loads(META.read_text())
    names = [j["name"] for j in meta["joints"]]
    parents = [names.index(j["parent"]) if j["parent"] else -1 for j in meta["joints"]]
    positions = np.array([j["position"] for j in meta["joints"]])
    mirror = np.array([names.index(j["mirror"]) for j in meta["joints"]])
    sk = rig.Skeleton(names, parents, positions, {}, {}, mirror, {})
    paths = stretch.listed(sk, meta["structures"])

    def posed(pose_name):
        q = np.tile(pose.IDENTITY, (len(names), 1))
        for joint, rotation in meta["poses"][pose_name]["rotations"].items():
            q[names.index(joint)] = rotation
        return stretch.ratios(sk, paths, q)

    relaxed = posed(stretch.RELAXED)

    def of(pose_name, at_rest=False):
        return {sid: r if at_rest else r / max(relaxed[sid], 1.0) for sid, r in posed(pose_name).items()}

    return meta, of


def stretched(ratios, threshold=stretch.STRETCHED):
    return {sid for sid, ratio in ratios.items() if ratio >= threshold}


@built
def test_the_metadata_carries_the_default_threshold_and_a_path_for_most_muscles(shipped):
    meta, _ = shipped
    assert meta["stretch"]["threshold"] == stretch.STRETCHED
    apart = {sid for g in meta["groups"] if g["id"] in ("face_muscles", "eyes") for sid in g["structures"]}
    muscles = [s for s in meta["structures"] if s["layer"] == "muscles"]
    jaw = {"temporalis", "masseter", "medial_pterygoid", "lateral_pterygoid"}
    apart |= {s["id"] for s in muscles if s["base"] in jaw}
    assert not any("attachments" in s for s in muscles if s["id"] in apart)
    spanning = [s for s in muscles if s["id"] not in apart]
    assert sum("attachments" in s for s in spanning) >= 0.95 * len(spanning)
    ends = {
        s["base"]: [s["attachments"][k]["joint"] for k in (0, -1)]
        for s in spanning
        if s["side"] == "right" and "attachments" in s
    }
    assert ends["palmaris_longus"] == ["upper_arm_r", "hand_r"] and ends["adductor_hallucis"] == ["foot_r", "toes_r"]


@built
def test_front_split_stretches_the_hamstrings_in_front_and_the_hip_flexors_behind(shipped):
    _, of = shipped
    r = of("front_split")
    front_hamstrings = {"semitendinosus_r", "semimembranosus_r", "biceps_femoris_long_r"}
    back_hip_flexors = {"psoas_major_l", "pectineus_l"}
    assert front_hamstrings | back_hip_flexors <= stretched(r)
    assert not {"semitendinosus_l", "iliacus_r", "psoas_major_r", "sartorius_r"} & stretched(r)
    assert {"rectus_abdominis_r", "rectus_abdominis_l"} <= stretched(r)


@built
def test_pancake_stretches_adductors_and_hamstrings_on_both_sides(shipped):
    _, of = shipped
    r = stretched(of("pancake"))
    for side in ("_r", "_l"):
        for base in ("adductor_longus", "adductor_brevis", "adductor_magnus", "gracilis", "pectineus",
                     "semitendinosus", "semimembranosus", "biceps_femoris_long"):  # fmt: skip
            assert base + side in r


@built
def test_deep_lunge_stretches_the_hip_flexors_of_the_back_leg(shipped):
    _, of = shipped
    r = stretched(of("deep_lunge"))
    assert {"rectus_femoris_l", "pectineus_l"} <= r
    assert not {"iliacus_r", "psoas_major_r", "sartorius_r"} & r


@built
def test_half_kneeling_stretches_rectus_femoris_of_the_back_leg_with_its_knee_bent(shipped):
    _, of = shipped
    r = of("half_kneeling_stretch")
    assert r["rectus_femoris_l"] >= stretch.STRETCHED
    assert r["rectus_femoris_r"] < stretch.STRETCHED


@built
def test_side_bend_stretches_the_flank_it_bends_away_from(shipped):
    _, of = shipped
    r = stretched(of("side_bend_left"))
    flank = {"external_oblique", "internal_oblique", "intercostals"}
    assert {b + "_r" for b in flank} <= r
    assert not {b + "_l" for b in flank | {"quadratus_lumborum"}} & r
    assert of("side_bend_left")["quadratus_lumborum_r"] > 1.03


@built
def test_a_crunch_stretches_nothing_that_bends_the_trunk_forward(shipped):
    _, of = shipped
    belly = {"rectus_abdominis", "external_oblique", "internal_oblique", "transversus_abdominis", "pelvic_floor"}
    assert not {b + side for b in belly for side in ("_r", "_l")} & stretched(of("crunch_top"))


@built
def test_arms_overhead_stretch_the_lats_and_the_long_head_of_the_triceps(shipped):
    _, of = shipped
    r = stretched(of("arms_overhead"))
    assert {"latissimus_dorsi_r", "latissimus_dorsi_l", "triceps_long_r", "triceps_long_l"} <= r


@built
def test_both_sides_agree_in_a_symmetric_pose(shipped):
    _, of = shipped
    r = of("arms_overhead", at_rest=True)
    for sid, ratio in r.items():
        if sid.endswith("_r"):
            assert r[sid[:-2] + "_l"] == pytest.approx(ratio, abs=1e-6), sid
