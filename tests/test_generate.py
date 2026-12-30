from types import SimpleNamespace

import numpy as np

from pipeline import generate, lattice, voxel

H = lattice.H


def test_rectus_has_the_muscles_outline_and_thickness_and_the_sheets_front():
    shape = (72, 24, 80)
    grid = voxel.Grid((-72, 0, 0), shape, H)
    sheet = np.zeros(shape, dtype=bool)
    sheet[:, :, 70:72] = True
    sheet[8:24, :, 8:10] = True
    muscle = np.zeros(shape, dtype=bool)
    muscle[32:68, :, 55:63] = True
    body = lattice.Body(
        grid,
        np.zeros(shape, dtype=np.int32),
        np.zeros(shape),
        np.ones(shape, dtype=bool),
        np.zeros(shape),
        raw={"external_oblique": sheet, "rectus_abdominis": muscle},
        edge={"rectus_abdominis": np.full(shape[1], 40 * H)},
    )
    region = generate.rectus_abdominis(body, SimpleNamespace(id="rectus_abdominis"))
    expected = np.zeros(shape, dtype=bool)
    expected[32:68, :, 64:72] = True
    expected[68:, :, 70:72] = True
    assert np.array_equal(region, expected)


def test_the_belly_begins_at_the_rectus_edge_and_the_latissimus_beside_a_line_from_t7_to_the_iliac_crest():
    body = _half_body((160, 400, 8))
    body.label[:80, :100], body.label[:80, 280:320] = body.number("hip_bone"), body.number("scapula")
    heights = np.arange(120.5, 200, 0.5) * H
    rectus = np.stack([-0.05 - 0.02 * (heights > 0.2), heights, np.zeros_like(heights)], axis=1)
    edge = generate.edges(body, rectus)
    belly, back = edge["rectus_abdominis"], edge["thoracolumbar_fascia"]
    assert np.allclose(belly[:140], 0.05) and np.allclose(belly[180:], 0.07)
    assert np.allclose(back[:116], 0.072) and (back[288:] == 0).all() and (np.diff(back) <= 0).all()


def _half_body(shape):
    grid = voxel.Grid((-shape[0], 0, 0), shape, H)
    free, inside = np.zeros(shape, dtype=np.int32), np.ones(shape, dtype=bool)
    return lattice.Body(grid, free, np.zeros(shape), inside, np.zeros(shape))


def test_a_voxel_goes_to_the_structure_that_lies_deepest_in_it():
    body = _half_body((8, 8, 8))
    block, whole = (slice(2, 6),) * 3, np.indices((4, 4, 4)).reshape(3, -1)
    first, second = body.number("first"), body.number("second")
    body.compete(first, block, tuple(whole), np.full(64, -2 * H))
    body.compete(second, block, tuple(whole), np.where(whole[0] < 2, -3 * H, -H))
    assert (body.label[2:4, 2:6, 2:6] == second).all() and (body.label[4:6, 2:6, 2:6] == first).all()
    assert (body.label > 0).sum() == 64 and np.isclose(body.dist[2:4, 2:6, 2:6], -3 * H).all()


def test_the_fascia_lies_on_the_back_of_the_muscles_and_takes_what_of_them_comes_out_behind_it():
    shape = (80, 160, 40)
    body = _half_body(shape)
    body.label[:10, :60, 20:30], body.label[75:, :40, 20:30] = body.number("hip_bone"), body.number("sacrum")
    muscle = body.number("erector_spinae")
    body.label[30:70, 20:140, 12:30] = muscle
    body.label[40:50, 90:100, 8:12] = muscle
    body.raw["thoracolumbar_fascia"] = np.zeros(shape, dtype=bool)
    body.raw["thoracolumbar_fascia"][20:, 25:150, 10:13] = True
    body.edge["thoracolumbar_fascia"] = np.full(shape[1], 0.07)
    generate.thoracolumbar_fascia(body, SimpleNamespace(id="thoracolumbar_fascia"))
    sheet = body.mask("thoracolumbar_fascia")
    assert sheet[40:50, 90:100, 8:12].all() and body.mask("erector_spinae")[30:70, 20:140, 15:30].all()
    behind = np.logical_or.accumulate(sheet[:, :, ::-1], axis=2)[:, :, ::-1]
    assert not (behind & body.mask("erector_spinae")).any()
    assert not sheet[:, :, 35:].any()


def test_convex_hull_fills_gaps_and_reaches_the_mirror_image():
    shape = (40, 30, 30)
    blocks = np.zeros(shape, dtype=bool)
    blocks[10:20, 5:10, 10:20] = True
    blocks[10:20, 20:25, 10:20] = True
    hull = generate._convex(_half_body(shape), blocks)
    box = np.zeros(shape, dtype=bool)
    box[10:, 5:25, 10:20] = True
    assert np.array_equal(hull, box)


def test_convex_hull_of_a_convex_region_is_the_region():
    shape = (16, 32, 32)
    body = _half_body(shape)
    x, y, z = (body.coords(a) / H for a in range(3))
    ball = x**2 + (y - 16) ** 2 + (z - 16) ** 2 < 12**2
    assert np.array_equal(generate._convex(body, ball), ball)


def test_the_edge_of_latissimus_rises_over_the_blades_corner_beneath_the_trapezius_through_free_voxels():
    body = _half_body((120, 160, 30))
    latissimus, blade, trapezius = (body.number(sid) for sid in ("latissimus_dorsi", "scapula", "trapezius_lower"))
    body.label[:, :, 20:24] = body.number("erector_spinae")
    body.label[20:50, 80:140, 14:18] = blade
    body.label[5:115, 10:78, 8:13] = latissimus
    body.label[60:, 60:150, 2:5] = trapezius
    before = body.label.copy()
    generate.raised_edge(body, SimpleNamespace(id="latissimus_dorsi", rise_mm=32))
    sheet = body.label == latissimus
    assert sheet[30:44, 78:98].any(axis=2).all()
    assert not sheet[:, 106:].any() and not sheet[105:, 82:].any()
    assert (body.label[before > 0] == before[before > 0]).all()
    assert not sheet[:, :, :5].any() and not (sheet & (before == 0))[20:50, 80:, 14:].any()
