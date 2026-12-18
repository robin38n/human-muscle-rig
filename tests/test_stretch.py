import json

import numpy as np
import pytest

from pipeline import cache, catalog, model, pose, rig, stretch
from pipeline.checks import lengths
from pipeline.paths import DIST
from tests.shapes import box, chain_skeleton, tiny_model

# ---- the method, on shapes


def turn(v, degrees):
    """v turned about the x axis (a hinge); positive takes the lower point of the shapes below back."""
    t = np.radians(degrees)
    return np.array([v[0], v[1] * np.cos(t) - v[2] * np.sin(t), v[1] * np.sin(t) + v[2] * np.cos(t)])


def test_a_bend_away_from_the_path_wraps_it_round_the_joint_and_a_bend_towards_it_does_not():
    c, side, r = np.zeros(3), np.array([0.0, 0.0, 1.0]), 0.02
    p, q = np.array([0.0, 0.2, r]), np.array([0.0, -0.2, r])  # straight down the front of a hinge
    rest = np.pi - 2 * np.arctan2(r, 0.2)
    assert stretch.wrapped(p, q, c, r, side) == pytest.approx(0.4)
    # bent back by 90 degrees, the front opens: two tangents and the arc between them (the side turns half as far)
    a = np.hypot(0.2, r)
    tangents = 2 * np.sqrt(a * a - r * r)
    arc = rest + np.pi / 2 - 2 * np.arccos(r / a)
    assert stretch.wrapped(p, turn(q, 90), c, r, turn(side, 45)) == pytest.approx(tangents + r * arc)
    # bent forward, the path is on the inside of the bend and goes straight
    q2 = turn(q, -90)
    assert stretch.wrapped(p, q2, c, r, turn(side, -45)) == pytest.approx(np.linalg.norm(q2 - p))


def test_a_point_nearer_to_the_joint_than_the_sphere_shrinks_it_and_the_length_does_not_jump():
    c, side, r = np.zeros(3), np.array([0.0, 0.0, 1.0]), 0.02
    p = np.array([0.0, 0.2, 0.0])
    beyond = np.array([0.0, np.cos(np.radians(200)), np.sin(np.radians(200))])  # 200 degrees round the front from p

    def length(distance):
        return stretch.wrapped(p, beyond * distance, c, r, side)

    outside, inside = length(r * (1 + 1e-7)), length(r * (1 - 1e-7))
    assert inside == pytest.approx(outside, abs=1e-6) and outside > np.linalg.norm(beyond * r - p) + 0.01
    assert length(r / 2) > np.linalg.norm(beyond * r / 2 - p)  # still round the joint, not straight


def test_the_path_turns_from_the_short_way_to_round_its_side_without_a_jump_as_the_side_turns_behind():
    c, r = np.zeros(3), 0.02
    p, q = np.array([0.0, 0.2, 0.0]), 0.2 * turn(np.array([0.0, 1.0, 0.0]), 100)  # 100 degrees apart, both 0.2 away
    middle, normal = (p + q) / np.linalg.norm(p + q), np.array([1.0, 0.0, 0.0])
    sides = np.radians(np.arange(0, 180.01, 0.25))  # from the middle of the short way, square to it, to behind it
    lengths = np.array([stretch.wrapped(p, q, c, r, np.cos(t) * middle + np.sin(t) * normal) for t in sides])
    touching = 2 * np.arccos(r / 0.2)
    assert lengths[0] == pytest.approx(np.linalg.norm(q - p))  # the side towards the short way: straight
    assert lengths[-1] == pytest.approx(2 * np.sqrt(0.04 - r * r) + r * (np.radians(260) - touching))  # the long way
    assert np.all(np.diff(lengths) >= -1e-12)  # longer the further the side turns behind
    assert np.abs(np.diff(lengths)).max() < 0.05 * (lengths[-1] - lengths[0])  # in small steps, no jump
    # square to the short way, halfway between it (100 degrees) and the way via the side (180): 140 apart, straight
    square = lengths[np.abs(sides - np.pi / 2).argmin()]
    assert square == pytest.approx(0.4 * np.sin(np.radians(70)))


def test_crossed_joints_are_those_the_path_turns_about():
    parents = [-1, 0, 1, 1, 3]  # 0 - 1 - 2, and 1 - 3 - 4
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
    """Points over the faces of a box."""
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
    """Two bones on a chain of three joints, the hinge at y = 0.3, and a muscle down the front of both."""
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
    q[1] = pose.quat((1, 0, 0), degrees)  # positive tips the upper bone forward, over the muscle
    return q


def test_a_muscle_on_two_bones_attaches_to_both_and_lengthens_on_the_outside_of_the_bend():
    m = hinged_model()
    paths = stretch.attachments(m)
    assert [p.joint for p in paths["front"]][:: len(paths["front"]) - 1] == [0, 1]
    assert stretch.length(m.skeleton, paths["front"]) == pytest.approx(0.4, abs=0.02)
    longer = stretch.ratios(m.skeleton, paths, bend(m.skeleton, -60))["front"]
    shorter = stretch.ratios(m.skeleton, paths, bend(m.skeleton, 60))["front"]
    # round the hinge at about 2.5 cm: some 2.6 cm longer for 60 degrees
    assert 1.04 < longer < 1.09
    assert shorter < 0.98
    assert stretch.stretched({"front": longer}) == ["front"]


def test_the_stretch_check_poses_each_frame_once_for_all_its_paths_and_measures_what_a_path_alone_does(monkeypatch):
    sk = chain_skeleton()
    paths = {
        f"m{i}": [
            stretch.Point(0, np.array([0.01 * i, 0.05, 0.02])),
            stretch.Point(2, np.array([0.0, 0.1, 0.03 + 0.001 * i])),
        ]
        for i in range(40)
    }
    frames = np.stack([bend(sk, degrees) for degrees in (-40, 0, 25, 70)])
    lengths._stretch_setup(sk, paths)
    posed, world_matrices = [], pose.world_matrices
    monkeypatch.setattr(pose, "world_matrices", lambda *a, **k: posed.append(1) or world_matrices(*a, **k))
    got = lengths._stretch_ratios(frames)
    assert len(posed) == len(frames)  # the work of a frame does not grow with the paths
    alone = [[stretch.length(sk, p, q) / r for p, r in zip(paths.values(), lengths._stretch["rest"])] for q in frames]
    assert np.array_equal(got, alone)


def test_the_metadata_lists_the_paths_as_the_pipeline_measures_them():
    m = hinged_model()
    paths = stretch.attachments(m)
    described = stretch.describe(m.skeleton, paths)
    again = stretch.listed(m.skeleton, [{"id": sid, "attachments": a} for sid, a in described.items()])
    q = bend(m.skeleton, -60)
    expected = stretch.ratios(m.skeleton, paths, q)["front"]
    assert stretch.ratios(m.skeleton, again, q)["front"] == pytest.approx(expected, abs=1e-5)


# ---- the built model: what an app gets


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

    def of(pose_name):
        q = np.tile(pose.IDENTITY, (len(names), 1))
        for joint, rotation in meta["poses"][pose_name]["rotations"].items():
            q[names.index(joint)] = rotation
        return stretch.ratios(sk, paths, q)

    return meta, of


def stretched(ratios, threshold=stretch.STRETCHED):
    return set(stretch.stretched(ratios, threshold))


@built
def test_the_metadata_carries_the_default_threshold_and_a_path_for_most_muscles(shipped):
    meta, _ = shipped
    assert meta["stretch"]["threshold"] == stretch.STRETCHED
    muscles = [s for s in meta["structures"] if s["layer"] == "muscles"]
    assert sum("attachments" in s for s in muscles) >= 0.95 * len(muscles)


@built
def test_nothing_is_stretched_in_the_rest_pose_or_standing(shipped):
    _, of = shipped
    for name in ("rest", "stand"):
        assert not stretched(of(name)), name


@built
def test_front_split_stretches_the_hamstrings_in_front_and_the_hip_flexors_behind(shipped):
    _, of = shipped
    r = of("front_split")  # right leg forward
    front_hamstrings = {"semitendinosus_r", "semimembranosus_r", "biceps_femoris_long_r"}
    back_hip_flexors = {"iliacus_l", "psoas_major_l", "sartorius_l"}
    assert front_hamstrings | back_hip_flexors <= stretched(r)
    assert not {"semitendinosus_l", "iliacus_r", "psoas_major_r", "sartorius_r"} & stretched(r)
    assert {"rectus_abdominis_r", "rectus_abdominis_l"} <= stretched(r)  # the back arches, as in "cow"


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
    r = stretched(of("deep_lunge"))  # left leg back
    assert {"iliacus_l", "psoas_major_l", "sartorius_l"} <= r
    assert not {"iliacus_r", "psoas_major_r", "sartorius_r"} & r


@built
def test_half_kneeling_stretches_rectus_femoris_of_the_back_leg_with_its_knee_bent(shipped):
    _, of = shipped
    r = of("half_kneeling_stretch")  # left knee down
    assert r["rectus_femoris_l"] >= stretch.STRETCHED
    assert r["rectus_femoris_r"] < stretch.STRETCHED


@built
def test_side_bend_stretches_the_flank_it_bends_away_from(shipped):
    _, of = shipped
    r = stretched(of("side_bend_left"))
    flank = {"external_oblique", "internal_oblique", "quadratus_lumborum", "intercostals"}
    assert {b + "_r" for b in flank} <= r
    assert not {b + "_l" for b in flank} & r


@built
def test_arms_overhead_stretch_the_lats_and_the_long_head_of_the_triceps(shipped):
    _, of = shipped
    r = stretched(of("arms_overhead"))
    assert {"latissimus_dorsi_r", "latissimus_dorsi_l", "triceps_long_r", "triceps_long_l"} <= r


@built
def test_both_sides_agree_in_a_symmetric_pose(shipped):
    _, of = shipped
    r = of("arms_overhead")
    for sid, ratio in r.items():
        if sid.endswith("_r"):
            assert r[sid[:-2] + "_l"] == pytest.approx(ratio, abs=1e-6), sid


def test_stretch_ratios_caches_incrementally_per_frame(monkeypatch, tmp_path):
    from tests.test_verify import bent, bent_path

    sk, points = bent_path()
    paths = {"m": points}
    computed = []
    real_ratios = lengths._stretch_ratios
    monkeypatch.setenv("PIPELINE_JOBS", "1")
    monkeypatch.setattr(lengths, "BUILD", tmp_path)
    monkeypatch.setattr(lengths, "_stretch_ratios", lambda qs: computed.append(len(qs)) or real_ratios(qs))

    series_a = {"clip": np.array([bent(0), bent(30), bent(60)])}
    r1 = lengths.stretch_ratios(sk, paths, series_a, log=lambda *_: None)
    assert sum(computed) == 3

    # Adding 1 new frame only computes that 1 new frame
    series_b = {"clip": np.array([bent(0), bent(30), bent(60), bent(90)])}
    r2 = lengths.stretch_ratios(sk, paths, series_b, log=lambda *_: None)
    assert sum(computed) == 4
    assert np.allclose(r2["clip"][:3], r1["clip"])

    # Repeated call hits cache completely
    r3 = lengths.stretch_ratios(sk, paths, series_b, log=lambda *_: None)
    assert sum(computed) == 4
    assert np.allclose(r3["clip"], r2["clip"])


def test_cached_attachments_reuses_result_and_invalidates_on_change(monkeypatch, tmp_path):
    m = tiny_model()
    calls = []
    monkeypatch.setattr(stretch, "attachments", lambda mod: calls.append(1) or {"m": []})
    store = tmp_path / "attachments.pkl"

    first = stretch.cached_attachments(m, path=store)
    assert len(calls) == 1 and store.exists() and first == {"m": []}

    second = stretch.cached_attachments(m, path=store)
    assert len(calls) == 1 and second == first

    # Mutating geometry invalidates
    m.layers["muscles"].V = m.layers["muscles"].V + np.float32(0.01)
    stretch.cached_attachments(m, path=store)
    assert len(calls) == 2

    # --fresh recomputes
    monkeypatch.setattr(cache, "enabled", False)
    stretch.cached_attachments(m, path=store)
    assert len(calls) == 3
