import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from pipeline import catalog, closed, lattice, lite, meshops, verify, voxel
from pipeline.paths import BUILD

BUDGET = 45_000  # triangles of the lighter model (ADR 2, D5)


@pytest.fixture(scope="module")
def built():
    path = BUILD / "lite.pkl"
    if not path.exists():
        pytest.skip("no build/lite.pkl: run `uv run python -m pipeline all`")
    return pickle.loads(path.read_bytes())


def _touching(shift):
    """Two tetrahedra that share an edge, or at the midline one that shares it with its mirror image."""

    def tetrahedron(c, d):
        V = np.array([[shift, 0, 0], [shift, 1, 0], c, d], float)
        F = np.array([[0, 1, 2], [0, 3, 1], [1, 3, 2], [0, 2, 3]])
        return V, F if meshops.volume(V, F) > 0 else F[:, ::-1]

    V, F = tetrahedron([shift - 1, 0.5, 1], [shift - 1, 0.5, -1])
    if shift:
        V2, F2 = tetrahedron([shift + 1, 0.5, 3], [shift + 1, 0.5, 2.5])
        V, F = meshops.weld(np.concatenate([V, V2]), np.concatenate([F, F2 + len(V)]), tol=1e-9)
    return V, F


@pytest.mark.parametrize("shift", [-5.0, 0.0])
def test_folds_that_met_at_an_edge_part_again(shift):
    V, F = _touching(shift)
    both = meshops.symmetrize_x(V, F)
    assert meshops.edge_stats(both[1])[1] > 0
    parted, faces = closed.repaired(V, F)
    assert meshops.edge_stats(faces) == (0, 0)
    assert np.isclose(meshops.volume(parted, faces), meshops.volume(*both), rtol=1e-3)


def test_a_slit_cuts_a_solid_with_a_round_edge():
    a, b = np.array([-3.0, -1.0, 0.0, 2.0]), np.array([-1.0, -1.0, -5.0, -9.0])
    cut = closed.either(a, b, 1.0)
    assert (cut >= np.maximum(a, b)).all() and np.allclose(cut[[0, 2, 3]], np.maximum(a, b)[[0, 2, 3]])
    assert cut[1] == -0.75  # where the two are alike by a quarter of the blend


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
    filled = closed.fill_holes(occ)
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


def _lattice(h, lo, shape, parts, bones):
    """A body of bone parts on a lattice for the hand and foot construction: `bones` gives each part's mask."""
    from types import SimpleNamespace

    from pipeline import voxel

    body = SimpleNamespace(grid=voxel.Grid(lo, shape, h), parts=parts)
    body.sub = lambda block: lite.Body.sub(body, block)
    centres = np.meshgrid(*(body.grid.centers(a) for a in range(3)), indexing="ij", sparse=True)
    body.part = np.zeros(shape, np.uint16)
    for k, (_, key) in enumerate(parts, start=1):
        body.part[bones(key, *centres)] = k
    return body, centres


def test_a_finger_is_as_wide_as_its_bones_and_more_and_ends_round_at_the_tip_of_its_last_bone():
    h = 0.0005
    spans = {"PP2": (0.005, 0.030, 0.004), "MP2": (0.031, 0.050, 0.003), "DP2": (0.051, 0.065, 0.0025)}

    def bones(key, x, y, z):  # along x, from the wrist at x = -50 mm
        start, end, r = spans[key]
        return (x > start) & (x < end) & (np.hypot(y, z) <= r)

    parts = [("hand_bones", key) for key in spans]
    body, (x, y, z) = _lattice(h, (0, -30, -30), (150, 60, 60), parts, bones)
    fingers = lite._fingers(body, tuple(slice(0, n) for n in body.part.shape), np.array([-0.05, 0.0, 0.0]))
    across = np.hypot(y, z)[0]

    def radius(at):
        return across[fingers[np.argmin(np.abs(x.ravel() - at))]].max()

    for start, end, r in spans.values():  # as wide as the bone and FINGER_SOFT more, within a voxel
        assert abs(radius((start + end) / 2) - r - lite.FINGER_SOFT) < h + 0.0005
    assert not fingers[x.ravel() > 0.065 + h].any()  # the last bone keeps its length
    assert radius(0.0645) < radius(0.055) / 2  # and ends round


def test_the_front_of_the_foot_hints_at_the_toes_above_a_flat_sole():
    h = 0.001
    toes = {i: -0.01 - 0.018 * i for i in range(1, 6)}  # x of each toe, the big toe innermost; toes along z
    ends = {i: 0.045 if i == 1 else 0.038 for i in toes}

    def bones(key, x, y, z):
        r = (0.007 if key[2] == "1" else 0.004) if key.startswith("PP") else 0.003
        start, end = (0.0, 0.025) if key.startswith("PP") else (0.027, ends[int(key[2])])
        return (z > start) & (z < end) & (np.hypot(x - toes[int(key[2])], y - 0.012) <= r)

    parts = [("foot_bones", f"{b}{i}") for i in range(1, 6) for b in ("PP", "DP")]
    body, (x, y, z) = _lattice(h, (-120, -10, -40), (130, 50, 110), parts, bones)
    tissue = body.part > 0
    tissue |= (z < 0) & (z > -0.03) & (x < -0.01) & (x > -0.11) & (y > 0.003) & (y < 0.02)  # the ball and beyond
    lite._toe_box(body, tissue, tuple(slice(0, n) for n in tissue.shape), np.array([-0.05, 0.01, -0.2]))
    xs, ys, zs = (c.ravel() for c in (x, y, z))
    i, j = np.argmin(np.abs(ys - 0.012)), np.argmin(np.abs(zs - 0.012))
    assert tissue[(xs < toes[1]) & (xs > toes[5]), i, j].all()  # no gap between the toes: one solid
    assert not tissue[:, ys < 0.003].any()  # nothing below the sole
    # five toes show from above: between two of them the top lies TOE_GROOVE under the lower one
    solid = tissue[:, :, j]
    top = ys[solid.shape[1] - 1 - np.argmax(solid[:, ::-1], axis=1)][solid.any(axis=1)]
    ridges = find_peaks(top, prominence=h)[0]
    assert len(ridges) == 5
    for a, b in zip(ridges, ridges[1:]):
        assert abs(min(top[a], top[b]) - top[a:b].min() - lite.TOE_GROOVE) < 1.5 * h
    # and from the front: five tips, each where its last bone ends, the front between two of them behind both
    seen = tissue.any(axis=1)
    ahead = zs[seen.shape[1] - 1 - np.argmax(seen[:, ::-1], axis=1)][seen.any(axis=1)]
    tips = find_peaks(ahead, prominence=lite.TOE_NOTCH / 2)[0]
    assert np.allclose(ahead[tips], [ends[i] for i in (5, 4, 3, 2, 1)], atol=1.5 * h)
    # the sole has no groove: between two toes it does not rise
    sole = ys[np.argmax(solid, axis=1)][(xs < toes[1]) & (xs > toes[5])]
    assert not len(find_peaks(sole, prominence=1.5 * h)[0])


def test_a_limb_parts_from_the_trunk_where_they_touch_and_where_what_filled_the_space_between_them_joined_them():
    shape, h = (60, 96, 24), 0.00125
    label = np.zeros(shape, np.uint16)  # an arm beside a trunk: 5 mm apart below, touching above, a leg at the bottom
    label[4:28], label[32:], label[28:32, 40:], label[44:, :10] = 1, 2, 2, 3
    inside = np.ones(shape, bool)
    inside[0] = False
    body = SimpleNamespace(label=label, inside=inside, grid=voxel.Grid((-60, 0, 0), shape, h), number={"head": 9})
    skeleton = SimpleNamespace(
        config={"limbs": {"upper_arm": {"joined": 0.06}, "thigh": {"joined": 0.1}}},
        positions=np.full((2, 3), 1.0),  # the joints far off
        index=["upper_arm_r", "thigh_r"].index,
    )
    occ = np.zeros(shape, bool)
    occ[4:] = True  # the space between them filled, as the crevices are
    cavity, carve = lite._cavities_and_contacts(body, occ, skeleton, np.array([0, 1, 0, 2]), lambda _: None)
    solid = (occ | cavity) & ~carve
    parts, _ = ndimage.label(voxel.sdf(solid, h, closed.SMOOTH) < lattice.SURFACE_OFFSET)
    arm, trunk = (set(parts[(label == k) & solid].tolist()) - {0} for k in (1, 2))
    assert arm and trunk and not arm & trunk
    for k in (1, 2):  # nothing is taken from them but what lies by the other
        away = ndimage.distance_transform_edt(np.isin(label, (0, k))) * h > 0.004
        assert solid[(label == k) & away].all()


def test_a_structure_no_ray_reaches_shows_the_cells_of_the_nearest_faces_one_does():
    from tests.shapes import box

    V, F = box((-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))
    W, G = box((-0.02, -0.02, -0.02), (0.02, 0.02, 0.02))  # inside the first: no ray reaches it
    V, F = np.concatenate([V, W]), np.concatenate([F, G + 8])
    seen = lite.seen_at_rest(V, F, closed.mirror_map(V))
    assert seen[:12].all() and not seen[12:].any()
    found = np.r_[np.full(6, 3), np.full(6, 4), np.full(6, 9), np.full(6, 3)]
    shown = lite.seen_structures(V, F, found, seen)
    assert (shown[:12] == found[:12]).all() and set(shown[12:18].tolist()) <= {3, 4}
    assert (shown[18:] == 3).all()  # a part no ray reaches of a structure seen elsewhere stays its own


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
