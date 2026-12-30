import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from pipeline import catalog, closed, lattice, lite, meshops, verify, voxel
from pipeline.paths import BUILD

BUDGET = 45_000


def test_lite_takes_each_sheet_and_fitted_muscle_from_the_right_side():
    def muscle(name, side, cell):
        return SimpleNamespace(side=side, cell=cell, structure=SimpleNamespace(id=name, layer="muscles"))

    binding = {"laid": {"sheets": {"sheet": {}}}}
    layer = SimpleNamespace(
        V=np.arange(9).reshape(3, 3),
        cell=np.array([1, 2, 3]),
        joints=np.array([[0, 1], [1, 0], [1, 1]]),
        weights=np.array([[0.5, 0.5], [0.25, 0.75], [0.5, 0.5]]),
    )
    full = SimpleNamespace(
        skeleton=SimpleNamespace(names=["a", "b"], config={"binding": binding}),
        layers={"muscles": layer},
        instances=[muscle("sheet", "r", 1), muscle("fitted", "r", 2), muscle("fitted", "l", 3)],
        plain={"fitted": None},
        not_ridden={"sheet": (layer.V[:1] + 1, layer.joints[:1], np.array([[0.125, 0.875]]))},
    )
    taken = lite._strung(full)
    assert set(taken) == {"sheet", "fitted"}
    assert np.array_equal(taken["sheet"][0], layer.V[:1] + 1)
    assert np.array_equal(taken["sheet"][1], [[0.125, 0.875]])
    assert np.array_equal(taken["fitted"][0], layer.V[1:2])
    assert np.array_equal(taken["fitted"][1], [[0.75, 0.25]])


@pytest.fixture(scope="module")
def built():
    path = BUILD / "lite.pkl"
    if not path.exists():
        pytest.skip("no build/lite.pkl: run `uv run python -m pipeline all`")
    return pickle.loads(path.read_bytes())


def _touching(shift):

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


def test_one_closed_surface(built):
    layer = built.layers["body"]
    V, F = meshops.weld(layer.V.astype(np.float64), layer.F.astype(np.int64))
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
    assert (layer.cell[layer.F] == layer.cell[layer.F[:, :1]]).all()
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
    occ[3:, 3, 3] = False
    occ[1:3, 2, 2] = False
    occ[0, 2, 2] = False
    filled = closed.fill_holes(occ)
    assert filled[3:, 3, 3].all()
    assert not filled[1:3, 2, 2].any()


def test_only_what_lies_near_the_middle_of_two_limbs_parts():
    rng, f, spacing = np.random.default_rng(4), lite.COARSE, 0.0025
    x, y, z = np.meshgrid(np.arange(14), np.arange(16), np.arange(12), indexing="ij")
    ahead = (x + 0.6 * y - 14 + np.sin(z)).astype(np.float32)
    where, label = rng.random((27, 32, 24)) < 0.9, rng.integers(0, 2, (27, 32, 24))
    even = ndimage.zoom(voxel.smoothed(ahead, 1.0), f, order=1, grid_mode=True, mode="nearest")[1:]
    asked = np.where(label > 0, lite.GAP / 2, lite.GAP) / spacing
    near = lite._near_middle(ahead, where, label, spacing)
    assert np.array_equal(near, where & (np.abs(even) < asked)) and 1000 < near.sum() < where.sum() / 2


def _sight_step_by_step(at, way, reach, shape, tissue, inside, seen):
    todo, point = np.arange(len(at)), at.copy()
    for _ in range(reach):
        point += way
        i = np.round(point).astype(int)
        i[:, 0] = np.where(i[:, 0] >= shape[0], 2 * shape[0] - 1 - i[:, 0], i[:, 0])
        left = (i < 0).any(axis=1) | (i >= shape).any(axis=1)
        i = np.clip(i, 0, np.array(shape) - 1)
        reached = left | ~inside[tuple(i.T)]
        seen[todo[reached]] += 1
        keep = ~reached & ~tissue[tuple(i.T)]
        todo, point = todo[keep], point[keep]
    seen[todo] += 1


def test_the_skin_is_seen_as_stepped_to_by_hand(monkeypatch):
    rng = np.random.default_rng(5)
    tissue, inside = rng.random((14, 20, 16)) < 0.03, np.zeros((14, 20, 16), bool)
    inside[3:, 2:-2, 3:-3] = True
    fast = lite._skin_in_sight(tissue, inside, inside & ~tissue, reach=12)
    monkeypatch.setattr(lite, "native", SimpleNamespace(compiled=lambda *_: _sight_step_by_step))
    assert np.array_equal(fast, lite._skin_in_sight(tissue, inside, inside & ~tissue, reach=12))
    assert len(np.unique(fast)) > 20


def test_split_orders_the_left_copies_like_the_right():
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

    def bones(key, x, y, z):
        start, end, r = spans[key]
        return (x > start) & (x < end) & (np.hypot(y, z) <= r)

    parts = [("hand_bones", key) for key in spans]
    body, (x, y, z) = _lattice(h, (0, -30, -30), (150, 60, 60), parts, bones)
    fingers = lite._fingers(body, tuple(slice(0, n) for n in body.part.shape), np.array([-0.05, 0.0, 0.0]))
    across = np.hypot(y, z)[0]

    def radius(at):
        return across[fingers[np.argmin(np.abs(x.ravel() - at))]].max()

    for start, end, r in spans.values():
        assert abs(radius((start + end) / 2) - r - lite.FINGER_SOFT) < h + 0.0005
    assert not fingers[x.ravel() > 0.065 + h].any()
    assert radius(0.0645) < radius(0.055) / 2


def test_the_front_of_the_foot_hints_at_the_toes_above_a_flat_sole():
    h = 0.001
    toes = {i: -0.01 - 0.018 * i for i in range(1, 6)}
    ends = {i: 0.045 if i == 1 else 0.038 for i in toes}

    def bones(key, x, y, z):
        r = (0.007 if key[2] == "1" else 0.004) if key.startswith("PP") else 0.003
        start, end = (0.0, 0.025) if key.startswith("PP") else (0.027, ends[int(key[2])])
        return (z > start) & (z < end) & (np.hypot(x - toes[int(key[2])], y - 0.012) <= r)

    parts = [("foot_bones", f"{b}{i}") for i in range(1, 6) for b in ("PP", "DP")]
    body, (x, y, z) = _lattice(h, (-120, -10, -40), (130, 50, 110), parts, bones)
    tissue = body.part > 0
    tissue |= (z < 0) & (z > -0.03) & (x < -0.01) & (x > -0.11) & (y > 0.003) & (y < 0.02)
    lite._toe_box(body, tissue, tuple(slice(0, n) for n in tissue.shape), np.array([-0.05, 0.01, -0.2]))
    xs, ys, zs = (c.ravel() for c in (x, y, z))
    i, j = np.argmin(np.abs(ys - 0.012)), np.argmin(np.abs(zs - 0.012))
    assert tissue[(xs < toes[1]) & (xs > toes[5]), i, j].all()
    assert not tissue[:, ys < 0.003].any()
    solid = tissue[:, :, j]
    top = ys[solid.shape[1] - 1 - np.argmax(solid[:, ::-1], axis=1)][solid.any(axis=1)]
    ridges = find_peaks(top, prominence=h)[0]
    assert len(ridges) == 5
    for a, b in zip(ridges, ridges[1:]):
        assert abs(min(top[a], top[b]) - top[a:b].min() - lite.TOE_GROOVE) < 1.5 * h
    seen = tissue.any(axis=1)
    ahead = zs[seen.shape[1] - 1 - np.argmax(seen[:, ::-1], axis=1)][seen.any(axis=1)]
    tips = find_peaks(ahead, prominence=lite.TOE_NOTCH / 2)[0]
    assert np.allclose(ahead[tips], [ends[i] for i in (5, 4, 3, 2, 1)], atol=1.5 * h)
    sole = ys[np.argmax(solid, axis=1)][(xs < toes[1]) & (xs > toes[5])]
    assert not len(find_peaks(sole, prominence=1.5 * h)[0])


def test_a_limb_parts_from_the_trunk_where_they_touch_and_where_what_filled_the_space_between_them_joined_them():
    shape, h = (60, 96, 24), 0.00125
    label = np.zeros(shape, np.uint16)
    label[4:28], label[32:], label[28:32, 40:], label[44:, :10] = 1, 2, 2, 3
    inside = np.ones(shape, bool)
    inside[0] = False
    body = SimpleNamespace(label=label, inside=inside, grid=voxel.Grid((-60, 0, 0), shape, h), number={"head": 9})
    skeleton = SimpleNamespace(
        config={"limbs": {"upper_arm": {"joined": 0.06}, "thigh": {"joined": 0.1}}},
        positions=np.full((2, 3), 1.0),
        index=["upper_arm_r", "thigh_r"].index,
    )
    occ = np.zeros(shape, bool)
    occ[4:] = True
    cavity, carve = lite._cavities_and_contacts(
        body, occ, skeleton, lite.limbs_of(body, skeleton, np.array([0, 1, 0, 2])), lambda _: None
    )
    solid = (occ | cavity) & ~carve
    parts, _ = ndimage.label(voxel.sdf(solid, h, closed.SMOOTH) < lattice.SURFACE_OFFSET)
    arm, trunk = (set(parts[(label == k) & solid].tolist()) - {0} for k in (1, 2))
    assert arm and trunk and not arm & trunk
    for k in (1, 2):
        away = ndimage.distance_transform_edt(np.isin(label, (0, k))) * h > 0.004
        assert solid[(label == k) & away].all()


def test_a_structure_no_ray_reaches_shows_the_cells_of_the_nearest_faces_one_does():
    from tests.shapes import box

    V, F = box((-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))
    W, G = box((-0.02, -0.02, -0.02), (0.02, 0.02, 0.02))
    V, F = np.concatenate([V, W]), np.concatenate([F, G + 8])
    seen = lite.seen_at_rest(V, F, closed.mirror_map(V))
    assert seen[:12].all() and not seen[12:].any()
    found = np.r_[np.full(6, 3), np.full(6, 4), np.full(6, 9), np.full(6, 3)]
    shown = lite.seen_structures(V, F, found, seen)
    assert (shown[:12] == found[:12]).all() and set(shown[12:18].tolist()) <= {3, 4}
    assert (shown[18:] == 3).all()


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
        assert {"supraspinatus", "gluteus_minimus"} <= shown
