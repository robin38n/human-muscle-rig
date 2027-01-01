import numpy as np
import pytest

from pipeline import catalog, meshops, shaping, voxel
from pipeline.lattice import Body, H, bounds
from tests import shapes
from tests.test_laid import plate

MUSCLE = dict(id="m", cell=128, layer="muscles", side="paired", group="g", names={})
SHAPE = (40, 60, 40)


def _body(**regions):
    grid, nothing = voxel.Grid((-SHAPE[0], 0, 0), SHAPE, H), np.zeros(SHAPE, np.float32)
    label, index = np.zeros(SHAPE, np.uint16), {}
    for number, (name, at) in enumerate(regions.items(), start=1):
        label[at], index[name] = number, number
    return Body(grid, label, nothing.copy(), np.ones(SHAPE, bool), nothing, index, part=np.zeros_like(label))


def test_a_window_is_laid_round_the_cells_of_the_structures_that_are_there():
    body = _body(m=np.s_[5:15, 20:40, 13:18], n=np.s_[20:35, 10:50, 3:8])
    body.index["gone"] = 3
    for ids in (["m"], ["m", "n", "gone", "unknown"]):
        assert np.array_equal(shaping.extent(body, *ids), bounds(body.mask(*ids)))
    lo, hi = shaping.window(body, ["m"], 4 * H)
    assert lo.tolist() == [1, 16, 9] and hi.tolist() == [19, 44, 22]


def test_the_step_between_two_parts_of_a_muscle_is_filled_and_nothing_else():
    body = _body(m=np.s_[5:35, 10:30, 10:16], n=np.s_[5:35, 28:50, 10:26])
    before = body.label.copy()
    shaping.flush(body, catalog.Structure(**MUSCLE, flush={"with": ["n"], "round": 40, "reach": 12}))
    added = (body.label == 1) & (before == 0)
    assert added[10:30, 24:28, 16:19].all()
    assert not added[:, :10].any() and not added[:, :, :10].any() and not added[:, :, 26:].any()
    assert (body.label[before > 0] == before[before > 0]).all()


def test_a_part_reaches_under_the_next_one_and_never_shows_through_it():
    own, over = np.zeros(SHAPE, bool), np.zeros(SHAPE, bool)
    own[5:35, 10:30, 10:22], over[5:35, 30:50, 10:22] = True, True
    added = shaping.lapped(own, over, 3) & ~own
    assert added[10:30, 30:33, 13:19].all() and not added[:, 33:].any()
    assert not added[:, :, :12].any() and not added[:, :, 20:].any()


def test_an_edge_in_the_middle_keeps_back_beneath_the_part_that_covers_it():
    V = np.array([[0, 1.30, 0.01], [0, 1.36, 0.01], [-0.02, 1.30, 0.01], [-0.0025, 1.31, 0.01]])
    over = np.array([[0, 1.10, 0], [0, 1.34, 0], [-0.05, 1.38, 0]])
    out = shaping.tucked(V, over, 0.001)
    assert np.array_equal(out[0], [-0.001, 1.30, 0.01]) and np.array_equal(out[1:], V[1:])
    with pytest.raises(ValueError, match="covers none of it"):
        shaping.tucked(V, over - [0, 0.5, 0], 0.001)


def test_the_hidden_edge_of_a_muscle_is_lifted_to_a_line_and_stays_beneath_what_covers_it():
    body = _body(m=np.s_[4:36, 5:25, 14:19], cover=np.s_[4:36, 15:55, 6:11], floor=np.s_[4:36, 0:60, 24:36])
    before = body.label.copy()
    x = body.grid.centers(0) * 1000
    line = [[x[4], 50.0], [x[20], 52.0], [x[36], 50.0]]
    shaping.hemmed(body, catalog.Structure(**MUSCLE, hem={"line": line, "mm": 2.5, "beneath": ["cover"], "over": []}))
    added = (body.label == 1) & (before == 0)
    height = body.grid.centers(1) * 1000
    assert added[8:32, 26:39].any(axis=2).all() and not added[:, height > 52.5].any()
    assert added[8:32, 38, 22:24].all() and (added[8:32, 26:39].sum(axis=2) == 2).all()
    assert (body.label[before > 0] == before[before > 0]).all()
    seen = np.argmax(added[20], axis=1)[26:39]
    assert np.abs(np.diff(seen)).max() <= 1


def test_a_muscle_spreads_over_the_back_of_its_bone_and_not_over_the_front():
    body = _body(m=np.s_[5:15, 20:40, 13:18], bone=np.s_[5:35, 10:50, 18:22], o=np.s_[20:35, 10:50, 10:18])
    s = catalog.Structure(**MUSCLE, clings={"to": "bone", "mm": 12, "behind": True, "over": ["o"]})
    shaping.cling(body, s)
    own = body.label == 1
    assert own[16:20, 25:35, 16:18].all() and own[20:23, 25:35, 16:18].all()
    assert not own[:, :, 23:].any() and not own[33:].any()
    assert (body.label[20:35, 10:50, 10:15] == 3).all()


def test_the_end_of_a_tendon_comes_down_to_the_bone_with_its_thickness():
    bone = shapes.box(np.array([0, 0, 0.0]), np.array([0.03, 0.10, 0.01]))
    y = np.linspace(0, 0.1, 41)
    x, y, z = (a.ravel() for a in np.meshgrid(np.linspace(0.005, 0.025, 9), y, [0.018, 0.021], indexing="ij"))
    V = np.stack([x, y, z], axis=1)
    out, _ = shaping.laid(V, np.zeros((0, 3), int), [bone], (40, 70))
    low, high = V[:, 1] < 0.040, V[:, 1] >= 0.070
    assert np.allclose(out[low & (z < 0.02), 2], 0.01, atol=0.0006)
    assert np.allclose(out[low & (z > 0.02), 2], 0.013, atol=0.0006)
    assert np.array_equal(out[high], V[high])


def test_hollows_that_two_skins_enclose_are_filled():
    occ = np.zeros((20, 20, 12), bool)
    occ[2:18, 2:18, 3:9] = True
    occ[6:14, 6:14, 5:7] = False
    assert shaping.sealed(occ)[2:18, 2:18, 3:9].all()
    assert not shaping.sealed(occ)[:, :, :3].any()


def test_a_notch_in_the_middle_is_bridged_and_the_rest_stays():
    occ = np.zeros((60, 30, 20), bool)
    occ[5:55, 5:25, 8:14] = True
    occ[28:32, 12:16, 8:11] = False
    occ[10:14, 12:16, 8:11] = False
    whole = shaping.bridged(occ)
    assert whole[28:32, 12:16, 9:14].all()
    assert np.array_equal(whole[:26], occ[:26]) and np.array_equal(whole[34:], occ[34:])


def test_a_fold_opens_while_both_attachments_stay_and_the_source_volume_returns():
    source, F = shapes.sphere(0.012, rings=12, segments=12)
    volume = meshops.volume(source, F)
    V = source.copy()
    middle = np.abs(V[:, 1]) < 0.001
    V[middle] *= 0.4
    held = np.abs(V[:, 1]) > 0.009
    before = V.copy()
    W = shaping.unfolded(V, F, held, volume, 0.008, 8)
    np.testing.assert_array_equal(W[held], V[held])
    np.testing.assert_array_equal(V, before)
    assert np.linalg.norm(W[middle], axis=1).min() > np.linalg.norm(V[middle], axis=1).max()
    assert meshops.volume(W, F) == pytest.approx(volume, rel=1e-8, abs=0)
    assert meshops.volume(V, F) < volume


def test_a_round_muscle_and_one_held_everywhere_keep_their_points():
    V, F = shapes.sphere(0.015, rings=10, segments=10)
    volume = meshops.volume(V, F)
    assert shaping.unfolded(V, F, np.zeros(len(V), bool), volume, 0.01, 4) is V
    V[np.abs(V[:, 1]) < 0.001] *= 0.4
    assert shaping.unfolded(V, F, np.ones(len(V), bool), meshops.volume(V, F), 0.01, 4) is V
    with pytest.raises(ValueError, match="volume"):
        shaping.unfolded(V, F, np.ones(len(V), bool), volume, 0.01, 4)


STANDS_OUT = {"mm": 3, "fades": 25, "beneath": 1.5, "with": ["cover"]}


def test_a_muscle_stands_out_but_for_its_rim_and_the_middle_and_takes_along_the_edge_of_what_hides_it():
    s = catalog.Structure(**MUSCLE, stands_out=STANDS_OUT)
    (V, F), (C, G) = plate((-0.1, -0.05, 0.3), (0.1, 0.05, 0.306)), plate((0.045, -0.02, 0.308), (0.07, 0.02, 0.35))
    out = shaping.standing_out({"m": [("m", V, F)], "cover": [("cover", C, G)], "other": [("other", C, G)]}, s)
    went, along = (np.linalg.norm(out[sid][0][1] - was, axis=1) for sid, was in (("m", V), ("cover", C)))
    (x, _, _), y = V.T, np.abs(V[:, 1])
    assert np.allclose(went[(x < -0.041) & (x > -0.07) & (y < 0.022)], 0.003, atol=1e-4)
    assert along[(C[:, 2] < 0.31) & (C[:, 0] < 0.046)].min() > 0.0025 and along[C[:, 2] > 0.34].max() == 0
    assert went[(np.abs(x) > 0.099) | (y > 0.049) | (np.abs(x) < 0.004)].max() < 3e-4
    assert out["other"][0][1] is C


def test_a_muscle_goes_inwards_only_where_another_hides_it_and_takes_nothing_inwards():
    s = catalog.Structure(**MUSCLE, stands_out=STANDS_OUT)
    (V, F), (C, G) = plate((-0.1, -0.05, 0.002), (0.1, 0.05, 0.008)), plate((0.045, -0.05, -0.006), (0.1, 0.05, -0.001))
    out = shaping.standing_out({"m": [("m", V, F)], "cover": [("cover", C, G)]}, s)
    inwards, along = (out[sid][0][1][:, 2] - was[:, 2] for sid, was in (("m", V), ("cover", C)))
    x, within = V[:, 0], np.abs(V[:, 1]) < 0.022
    assert np.allclose(inwards[(x < -0.041) & (x > -0.07) & within], -0.003, atol=1e-4)
    assert np.allclose(inwards[(x > 0.056) & (x < 0.08) & within], 0.0015, atol=1e-4)
    assert max(inwards[x < 0.041].max(), along.max()) < 1e-6
