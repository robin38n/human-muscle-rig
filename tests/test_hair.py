"""The hair on the skin (pipeline/hair.py) and where the skin lies in the shades of its colours (detail.tones)."""

import pickle

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pipeline import catalog, detail, hair, meshops, model, motionfile, pose
from pipeline.paths import BODIES, build_of

from .shapes import sphere

CELL = {s.id: s.cell for s in catalog.load() if s.layer in catalog.COVER}


# ------------------------------------------------------------------------------- on made-up shapes


def _fan(**turned):
    """Ways from a ring round the crown of a ball down to its equator, some of them turned aside by an angle."""
    down = np.linspace(0.3, np.pi / 2, 40)
    ways = []
    for k in range(60):
        round_ = 2 * np.pi * k / 60 + turned.get(f"way_{k}", 0) * detail.smooth((down - 0.5) / 0.4)
        way = np.column_stack([np.sin(down) * np.cos(round_), np.cos(down), np.sin(down) * np.sin(round_)]) * 0.1
        ways.append((way, down))
    return ways


def test_ways_of_the_hair_that_cross_others_are_left_out():
    assert len(hair._uncrossed(_fan())) == 60
    ways = _fan(way_20=0.5, way_41=-0.7)
    kept = hair._uncrossed(ways)
    assert [k for k, way in enumerate(ways) if not any(way is other for other in kept)] == [20, 41]
    assert hair._folds(hair._rows(kept)).max() == 0


def test_a_sheet_faces_out_whichever_way_it_was_made():
    V, F = sphere(0.1)
    for given in (F, F[:, ::-1]):
        assert meshops.volume(V, hair._facing(V, given, V)) > 0


def test_a_coarse_form_gets_a_round_outline_not_only_more_faces():
    V, F = sphere(0.1)
    finer, more = hair._rounded(V, F)
    flat = meshops.refine(V, F, np.ones(len(V), bool))[0]
    assert len(more) == 4 * len(F) and np.array_equal(finer[: len(V)], V)
    off = [np.abs(np.linalg.norm(P[len(V) :], axis=1) - 0.1).max() for P in (finer, flat)]
    assert off[0] < 0.1 * off[1]


def test_a_structure_passes_into_the_colour_of_another_in_its_upper_shades():
    image = model.palette_image()[:, :: model.CELL_PX, :3].astype(float)
    colors = {s.id: s.color or model.LAYER_COLOR[s.layer] for s in catalog.load()}
    for s in catalog.load():
        if not s.fades:
            continue
        into, start = s.fades
        row = round(start * (model.PALETTE_ROWS - 1))
        assert row == pytest.approx(start * (model.PALETTE_ROWS - 1), abs=0.01), s.id  # a row of the picture
        assert np.allclose(image[row, s.cell], colors[s.id], atol=1), s.id
        assert np.allclose(image[-1, s.cell], colors[into], atol=1), s.id
    darkest = image[0, CELL["skin"]] / image[-1, CELL["skin"]]
    assert np.allclose(darkest, next(s.shade for s in catalog.load() if s.id == "skin"), atol=0.01)
    assert darkest[0] > darkest[1:].max() + 0.2  # skin reddens in the shade


# ------------------------------------------------------------------------------- as it is built


@pytest.fixture(scope="module", params=BODIES)
def built(request):
    path = build_of(request.param) / "cover.pkl"
    if not path.exists():
        pytest.skip(f"build the {request.param} cover first")
    return pickle.loads(path.read_bytes())


def _of(layer, sid):
    """The points of a structure in a layer."""
    return layer.V[layer.cell == CELL[sid]].astype(np.float64)


def test_the_hair_is_a_light_part_of_its_own(built):
    layer = built.layers["hair"]
    assert set(np.unique(layer.cell)) == {CELL[sid] for sid in ("hair", "eyebrows", "eyelashes")}
    assert 4000 < len(layer.F) < 16000  # triangles
    assert len(np.unique(layer.F)) == len(layer.V)  # a packed file has no points beside theirs
    assert (meshops.face_areas(layer.V.astype(float), layer.F.astype(np.int64)) > 0).mean() > 0.995
    assert layer.occlusion.min() >= 0 and layer.occlusion.max() <= 1


def test_the_hairline_lies_where_people_have_it(built):
    """From between the brows to the hair 6.1 to 6.7 cm in men along the skin and 5.8 to 6.2 in women, a twentieth less
    straight up; from temple to temple 15.8 and 14.9 (catalog/skin.yaml). Set a little under these."""
    skin, tall = built.layers["skin"], np.ptp(built.layers["skin"].V[:, 1])
    scalp, brows = _of(skin, "scalp"), _of(skin, "eyebrows")
    brow = np.median(brows[np.abs(brows[:, 0]) < np.quantile(np.abs(brows[:, 0]), 0.2), 1])
    middle = scalp[(np.abs(scalp[:, 0]) < 0.004) & (scalp[:, 2] > np.median(scalp[:, 2]))]
    high = (middle[:, 1].min() - brow) / tall
    assert 0.030 < high < 0.036, high
    level = np.abs(scalp[:, 1] - brow - 0.025) < 0.004
    front = scalp[level & (scalp[:, 2] > np.median(scalp[:, 2]))]
    assert 0.10 < 2 * np.abs(front[:, 0]).min() < 0.14


def test_lips_brows_and_scalp_have_no_hard_border(built):
    skin = built.layers["skin"]
    same = np.unique(skin.V, axis=0, return_inverse=True)[1].reshape(-1)
    face = same[skin.cell == CELL["skin_head"]]
    for sid in ("lips", "eyebrows", "scalp"):
        mine = skin.cell == CELL[sid]
        border = mine & np.isin(same, face)
        assert border.sum() > 40 and skin.occlusion[border].min() > 0.9, sid
        assert np.quantile(skin.occlusion[mine], 0.05) < next(s.fades[1] for s in catalog.load() if s.id == sid) + 0.05
    other = np.isin(same, same[np.isin(skin.cell, [CELL[sid] for sid in ("lips", "eyebrows", "scalp")])])
    assert skin.occlusion[(skin.cell == CELL["skin_head"]) & other].min() > 0.9


def test_both_halves_of_the_skin_are_shaded_alike(built):
    skin = built.layers["skin"]
    key = np.c_[skin.V.astype(np.float64), skin.cell]
    off, twin = cKDTree(key).query(key * [-1, 1, 1, 1])
    assert np.quantile(off, 0.999) < 1e-5 and np.allclose(skin.occlusion, skin.occlusion[twin], atol=0.02)


def test_the_hair_is_held_by_the_head_and_a_tail_by_neck_and_back(built):
    layer, sk = built.layers["hair"], built.skeleton
    share = (layer.weights * (layer.joints == sk.index("head"))).sum(axis=1)
    above = layer.V[:, 1] > sk.positions[sk.index("head"), 1] + 0.04
    assert share[above].min() > 0.99
    if (~above).any() and built.skeleton.body == "female":
        limbs = [j for j, name in enumerate(sk.names) if name.startswith(("upper_arm", "forearm", "hand"))]
        assert (layer.weights * np.isin(layer.joints, limbs)).sum(axis=1).max() < 0.02


@pytest.mark.parametrize("name", ["supine_rest", "glute_bridge", "wall_sit"])
def test_the_hair_goes_no_deeper_than_the_skin_where_the_body_rests(built, name):
    """What rests on floor or wall is worked out without the hair, so it may not go on into them."""
    model_, sk = build_of(built.skeleton.body) / "model.pkl", built.skeleton
    if not model_.exists() or not motionfile.examples(sk.body).exists():
        pytest.skip("build the underlying model and the example poses first")
    q, _ = pose.Motion.of(pickle.loads(model_.read_bytes())).local(name)
    matrices = pose.skin_matrices(sk, pose.world_matrices(sk, q))
    skin, over = (
        pose.skin(la.V, la.joints, la.weights, matrices) for la in (built.layers[k] for k in ("skin", "hair"))
    )
    axis = 2 if name == "wall_sit" else 1
    assert over[:, axis].min() > skin[:, axis].min() - 0.0015


def test_the_edge_of_the_hair_is_drawn_from_measured_places():
    for body in BODIES:
        assert all(kind in ("front", "ear", "nape") and fade > 0 for *_, fade, kind in hair.own(body)["line"])
    crown, nape, chin, brow = hair.share(
        np.array([[0, 1.64, 0.085], [0, 1.50, -0.02], [0, 1.43, 0.18], [-0.03, 1.55, 0.175]])
    )
    assert min(crown, nape) >= 1 and max(chin, brow) <= 0
