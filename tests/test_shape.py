"""The female body (ADR 43): the maps of its bones, its proportions and muscles beside the male source's, the places
on it, and that the two bodies' models are cut from the same faces."""

import functools
import json
import pickle

import numpy as np
import pytest
import yaml

from pipeline import anchors, balance, catalog, geometry, meshops, rig, shape
from pipeline.paths import BODIES, DIST, RIG, build_of, dist_of

from .shapes import built_whole, needs_cover

HIS, HERS = (build_of(body) for body in BODIES)
both = pytest.mark.skipif(
    not all((folder / "model.pkl").exists() for folder in (HIS, HERS)),
    reason="run `uv run python -m pipeline all`, plain and with --body female, first",
)
SPEC = yaml.safe_load((RIG / "bodies" / "female.yaml").read_text(encoding="utf-8"))


@functools.cache
def models():
    return tuple(pickle.loads((folder / "model.pkl").read_bytes()) for folder in (HIS, HERS))


@functools.cache
def meshes():
    return tuple(geometry.load_meshes(folder) for folder in (HIS, HERS))


# ---- the maps


def test_a_limb_segment_keeps_its_round_ends_and_takes_its_length_in_the_shaft():
    start, end, at = np.zeros(3), np.array([0.0, -0.4, 0.0]), np.array([0.1, 1.0, 0.0])
    moved = shape.Segment(start, end, at, 0.30, 0.9, np.eye(3))
    assert moved(start[None])[0] == pytest.approx(at)
    assert moved(end[None])[0] == pytest.approx(at + [0.0, -0.30, 0.0])
    for joint in (start, end):  # within 1 cm of either joint every way is scaled alike, so a ball stays a ball
        ball = joint + 0.01 * np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, -1, 0]], float)
        assert np.linalg.norm(moved(ball) - moved(joint[None]), axis=1) == pytest.approx(0.009, rel=0.03)
    down = moved(np.column_stack([np.zeros(50), -np.linspace(0, 0.4, 50), np.zeros(50)]))[:, 1]
    assert (np.diff(down) < 0).all()


def test_a_turned_segment_turns_about_its_first_joint():
    turn = shape._about_z(10.0)  # the right side's limbs, away from the midline
    moved = shape.Segment(np.zeros(3), np.array([0.0, -0.3, 0.0]), np.zeros(3), 0.3, 1.0, turn)
    end = moved(np.array([[0.0, -0.3, 0.0]]))[0]
    assert end == pytest.approx([-0.3 * np.sin(np.radians(10)), -0.3 * np.cos(np.radians(10)), 0.0])


def test_every_muscle_has_a_volume_and_the_body_names_no_structure_that_is_not_there():
    structures = catalog.load()
    asked = shape.targets(structures, SPEC)
    assert set(asked) == {s.id for s in structures if s.layer == "muscles"}
    # the pelvic floor, the face, the eyes and the tongue go with the bones
    with_bones = {s.id for s in structures if s.layer == "muscles" and s.group in ("face_muscles", "eyes")}
    assert {sid for sid, ratio in asked.items() if ratio is None} == with_bones | {"pelvic_floor", "tongue"}
    assert all(0.4 < ratio < 1 for ratio in asked.values() if ratio is not None)
    wrong = {**SPEC, "muscles": {**SPEC["muscles"], "no_such_group": 0.5}}
    with pytest.raises(ValueError, match="no_such_group"):
        shape.targets(structures, wrong)


# ---- the body


@both
def test_her_proportions_are_his_times_the_ratios_of_the_body_file():
    his, hers = (m.skeleton for m in models())

    def at(sk, name):
        return sk.positions[sk.index(name)]

    def apart(sk, a, b):
        return np.linalg.norm(at(sk, a) - at(sk, b))

    size = SPEC["stature"]
    tall = [max(layer.V[:, 1].max() for layer in m.layers.values()) for m in models()]
    low = [min(layer.V[:, 1].min() for layer in m.layers.values()) for m in models()]
    assert (tall[1] - low[1]) / (tall[0] - low[0]) == pytest.approx(size, abs=0.004)
    for (a, b), ratio in {
        ("thigh_r", "thigh_l"): SPEC["pelvis"]["hip_joint"],
        ("upper_arm_r", "forearm_r"): SPEC["limbs"]["upper_arm"]["length"],
        ("forearm_r", "hand_r"): SPEC["limbs"]["forearm"]["length"],
        ("hand_r", "middle_01_r"): SPEC["limbs"]["hand"]["length"],
    }.items():
        assert apart(hers, a, b) / apart(his, a, b) == pytest.approx(size * ratio, rel=0.02), (a, b)
    # the joints of the limbs lie mirrored, as his do
    assert hers.positions[hers.mirror] == pytest.approx(hers.positions * [-1, 1, 1], abs=1e-9)


@both
def test_her_muscles_have_the_volumes_the_body_file_asks_for():
    asked = shape.targets(catalog.load(), SPEC)
    his, hers = ({sid: sum(meshops.volume(V, F) for _, V, F in parts) for sid, parts in m.items()} for m in meshes())
    off = {
        sid: hers[sid] / his[sid] / ratio - 1
        for sid, ratio in asked.items()
        if ratio and sid in hers and his[sid] > 20e-6  # over 20 ml: a thin sheet's mesh is no measure of its volume
    }
    assert max(map(abs, off.values())) < 0.12, {k: round(v, 3) for k, v in off.items() if abs(v) > 0.08}
    region = {g["id"]: g["region"] for g in catalog.groups()}
    sums = {}
    for s in catalog.load():
        if s.layer == "muscles" and s.id in hers:
            both_ = sums.setdefault(region[s.group], [0.0, 0.0])
            both_[0] += his[s.id]
            both_[1] += hers[s.id]
    assert sums["upper_body"][1] / sums["upper_body"][0] == pytest.approx(0.57, abs=0.02)
    assert sums["lower_body"][1] / sums["lower_body"][0] == pytest.approx(0.71, abs=0.02)


@both
def test_her_map_turns_no_face_over():
    def normals(V, F):
        return np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])

    his, hers = meshes()
    over = sum(((normals(a[1], a[2]) * normals(b[1], b[2])).sum(1) < 0).sum()
               for sid in hers for a, b in zip(his[sid], hers[sid]))  # fmt: skip
    assert over <= 5, f"{over} faces"


@both
def test_both_full_models_have_the_same_faces_in_the_same_cells():
    releases = [folder / "release.pkl" for folder in (HIS, HERS)]
    if not all(path.exists() for path in releases):
        pytest.skip("build both bodies first")
    his, hers = (pickle.loads(path.read_bytes()).full for path in releases)
    assert list(his.layers) == list(hers.layers)
    for name, layer in his.layers.items():
        assert np.array_equal(layer.F, hers.layers[name].F), name
        assert np.array_equal(layer.cell, hers.layers[name].cell), name


# ---- places on it


@both
def test_her_anchors_lie_on_her_skin_and_a_bar_as_proud_of_her_palm_as_of_his():
    far = []
    for m in models():
        sk, named = m.skeleton, anchors.load(m.skeleton)
        V = np.concatenate([layer.V for layer in m.layers.values()])
        far.append({
            name: float(np.linalg.norm(V - (sk.positions[a.joint] + a.offset), axis=1).min())
            for name, a in named.items()
            if a.joint is not None
        })  # fmt: skip
    his, hers = far
    assert set(his) == set(hers)
    for name in his:
        assert hers[name] == pytest.approx(his[name], abs=0.003), name
    assert hers["palm_r"] > 0.020  # more than the radius of a bar of 28 mm: the layers lack the palm's soft tissue


@both
@needs_cover
def test_a_bar_in_her_palm_lies_as_far_from_her_skin_as_its_radius():
    _, m = models()
    palm = anchors.load(m.skeleton)["palm_r"]
    skin = pickle.loads((HERS / "cover.pkl").read_bytes()).layers["skin"].V
    assert 0.010 < np.linalg.norm(skin - (m.skeleton.positions[palm.joint] + palm.offset), axis=1).min() < 0.020


@both
def test_her_segments_are_a_womans():
    his, hers = (balance.Mass(m.skeleton) for m in models())
    assert his.segments == hers.segments and hers.mass.sum() == pytest.approx(1.0)
    share = dict(zip(hers.segments, hers.mass))
    assert share["thigh_r"] == pytest.approx(0.1478, abs=0.001)
    heights = []
    for m, mass in zip(models(), (his, hers)):
        world = np.tile(np.eye(4), (len(m.skeleton.names), 1, 1))
        world[:, :3, 3] = m.skeleton.positions
        V = np.concatenate([layer.V[:, 1] for layer in m.layers.values()])
        heights.append((mass.centre(world)[1] - V.min()) / (V.max() - V.min()))
    assert 0.54 < heights[1] < 0.57, heights  # of her height, as measured in women; his is a man with short legs


@both
def test_the_skeleton_says_whose_it_is_and_the_male_one_is_the_plain_one():
    assert [m.skeleton.body for m in models()] == list(BODIES)
    assert rig.Skeleton([], [], np.zeros((0, 3)), {}, {}, np.zeros(0), {}).body == BODIES[0]


def test_her_files_are_marked_and_named_after_her():
    folder = dist_of("female")
    if not folder.exists():
        pytest.skip("build the female body first")
    assert all(path.name.startswith("human-muscle-rig.female.") for path in folder.iterdir())
    meta = json.loads((folder / "human-muscle-rig.female.json").read_text())
    motion = json.loads((folder / meta["files"]["motion"]).read_text())
    assert meta["body"] == motion["body"] == "female"
    male = json.loads((DIST / "human-muscle-rig.json").read_text())
    assert "body" not in male and "body" not in json.loads((DIST / male["files"]["motion"]).read_text())
    if built_whole(folder) != built_whole(DIST):
        pytest.skip("one of the two bodies was built with --no-cover")
    assert meta["compatibility"] != male["compatibility"]
    for key in ("poses", "setups", "anchors"):
        assert set(meta[key]) == set(male[key]), key
    assert [c["name"] for c in meta["clips"]] == [c["name"] for c in male["clips"]]
    assert [j["name"] for j in meta["joints"]] == [j["name"] for j in male["joints"]]
    hers = [(s["id"], s["cell"]) for s in meta["structures"]]
    his = [(s["id"], s["cell"]) for s in male["structures"]]
    assert [s for s in hers if s[0] != "mammary_gland"] == his  # her breasts' gland is hers alone, a part of the cover
    assert ("mammary_gland" in dict(hers)) == built_whole(folder) and "mammary_gland" not in dict(his)
