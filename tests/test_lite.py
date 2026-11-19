import pickle

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pipeline import catalog, lite, meshops, verify
from pipeline.paths import BUILD

BUDGET = 45_000  # triangles of the lighter model (DESIGN D5)


@pytest.fixture(scope="module")
def built():
    path = BUILD / "lite.pkl"
    if not path.exists():
        pytest.skip("no build/lite.pkl: run `uv run python -m pipeline.lite`")
    return pickle.loads(path.read_bytes())


def test_one_closed_surface(built):
    layer = built.layers["body"]
    V, F = meshops.weld(layer.V.astype(np.float64), layer.F.astype(np.int64))  # the copies at cell borders
    assert meshops.edge_stats(F) == (0, 0)
    assert len(np.unique(meshops.components(F, len(V)))) == 1
    assert meshops.volume(V, F) > 0


def test_triangle_budget(built):
    assert list(built.layers) == ["body"]
    assert len(built.layers["body"].F) <= BUDGET


def test_every_cell_is_a_structure_of_the_lighter_model(built):
    structures = catalog.load()
    known = {cell for s in structures if "lite" in s.variants for _, cell, _ in s.instances}
    layer = built.layers["body"]
    cells = set(np.unique(layer.cell).tolist())
    assert cells <= known
    assert {i.cell for i in built.instances} == cells
    assert (layer.cell[layer.F] == layer.cell[layer.F[:, :1]]).all()  # a face carries one cell
    for sid in ("hand", "foot"):
        (s,) = (s for s in structures if s.id == sid)
        assert {s.cell, s.cell + 1} <= cells


def test_weights_sum_to_one_with_four_influences(built):
    layer = built.layers["body"]
    assert layer.joints.shape[1] == layer.weights.shape[1] == 4
    assert np.allclose(layer.weights.sum(axis=1), 1, atol=1e-5)
    assert (layer.weights >= 0).all()
    assert layer.joints.max() < len(built.skeleton.names)


def test_left_is_the_mirror_image_of_right(built):
    ok, detail = verify.check_symmetry(built)
    assert ok, detail
    layer, sk = built.layers["body"], built.skeleton
    twin = {s.cell + 1: s.cell for s in catalog.load() if s.paired}
    twin.update({right: left for left, right in twin.items()})
    mirrored = np.concatenate([layer.V * [-1, 1, 1], [[twin.get(int(c), int(c))] for c in layer.cell]], axis=1)
    distance, partner = cKDTree(np.concatenate([layer.V, layer.cell[:, None]], axis=1)).query(mirrored)
    assert distance.max() < 1e-6
    weights = np.zeros((len(layer.V), len(sk.names)))
    np.add.at(weights, (np.arange(len(layer.V))[:, None], layer.joints), layer.weights)
    assert np.abs(weights[partner][:, sk.mirror] - weights).max() < 1e-6


def test_holes_open_only_to_the_midline_are_filled():
    occ = np.zeros((6, 7, 7), bool)
    occ[1:, 1:6, 1:6] = True
    occ[3:, 3, 3] = False  # a tunnel to the midline (the last x slice): closed by the left side
    occ[1:3, 2, 2] = False  # a pocket open to the outside at x = 0
    occ[0, 2, 2] = False
    filled = lite._fill_holes(occ)
    assert filled[3:, 3, 3].all()
    assert not filled[1:3, 2, 2].any()


def test_split_orders_the_left_copies_like_the_right():
    # two triangles mirrored across x = 0 sharing the midline edge: vertices 0 and 1 on it, 2 right, 3 left
    F = np.array([[0, 2, 1], [0, 1, 3]])
    mirror = np.array([0, 1, 3, 2])
    source, cell, faces = lite.split(F, np.array([10, 11]), mirror)
    right, left = source[cell == 10], source[cell == 11]
    assert (mirror[left] == right).all()
    assert (source[faces] == F).all() and (cell[faces] == [[10], [11]]).all()


VARIANTS = """
structures:
  - id: a
    cell: 480
    layer: shell
    side: paired
    group: g
    names: {{la: A, en: A, de: A}}
    {extra}
"""


def test_variants_default_to_both_and_lite_only_needs_no_source(tmp_path):
    path = tmp_path / "structures.yaml"
    path.write_text(VARIANTS.format(extra="generate: x"))
    assert catalog.load(path)[0].variants == ("full", "lite")
    path.write_text(VARIANTS.format(extra="variants: [lite]"))
    assert catalog.load(path)[0].variants == ("lite",)
    for bad in ("variants: [full]", "variants: [phone]", "variants: []"):
        path.write_text(VARIANTS.format(extra=bad))
        with pytest.raises(ValueError):
            catalog.load(path)


def test_a_fingertip_ends_round_as_wide_as_its_last_bone_at_the_base_and_no_further_than_its_tip():
    from types import SimpleNamespace

    from pipeline import voxel

    h = 0.0005
    body = SimpleNamespace(grid=voxel.Grid((0, -20, -20), (100, 40, 40), h), parts=[("hand_bones", "DP2")])
    body.sub = lambda block: lite.Body.sub(body, block)
    x, y, z = (body.grid.centers(a) for a in range(3))
    across = np.hypot(y[None, :, None], z[None, None, :])
    bone = across <= 0.004 - 0.1 * (x[:, None, None] - 0.005)  # tapers from 4 mm to 1 mm, from x = 5 to 35 mm
    bone &= (x[:, None, None] > 0.005) & (x[:, None, None] < 0.035)
    body.part = bone.astype(np.uint16)
    tissue = bone.copy()
    lite._fingertips(body, tissue, tuple(slice(0, n) for n in tissue.shape), np.array([-0.05, 0.0, 0.0]))
    width = [across[0][tissue[np.argmin(np.abs(x - at))]].max() for at in (0.010, 0.030)]
    assert 0.0035 < width[0] and abs(width[1] - width[0]) < h  # as wide 5 mm before the tip as near the base
    assert not tissue[x > 0.035 + h].any()  # the last bone keeps its length
    assert across[0][tissue[np.argmin(np.abs(x - 0.0345))]].max() < 0.0025  # and round there


def test_a_face_no_ray_reaches_shows_the_cell_of_the_nearest_face_one_does():
    from tests.shapes import box

    V, F = box((-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))
    W, G = box((-0.02, -0.02, -0.02), (0.02, 0.02, 0.02))  # inside the first: no ray reaches it
    V, F = np.concatenate([V, W]), np.concatenate([F, G + 8])
    seen = lite.seen_at_rest(V, F, lite.mirror_map(V))
    assert seen[:12].all() and not seen[12:].any()
    found = np.r_[np.full(6, 3), np.full(6, 4), np.full(12, 9)]
    shown = lite.seen_structures(V, F, found, seen)
    assert (shown[:12] == found[:12]).all() and set(shown[12:].tolist()) <= {3, 4}


def test_structures_only_in_the_gaps_between_limb_and_trunk_have_no_cell_of_their_own(built):
    import json

    from pipeline.paths import DIST

    gone = {"scapula", "supraspinatus", "subscapularis", "gluteus_minimus"}
    assert not gone & {i.structure.id for i in built.instances}
    meta = DIST / "human-muscle-rig.json"
    if meta.exists():
        data = json.loads(meta.read_text())
        assert all(s["variants"] == ["full"] for s in data["structures"] if s["base"] in gone)
        shown = {d[:-2] for p in data["patches"] if "lite" in p["variants"] for d in p["deep"]}
        assert {"supraspinatus", "gluteus_minimus"} <= shown  # those show on the lighter model through patches
