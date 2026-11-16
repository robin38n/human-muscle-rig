from types import SimpleNamespace

import numpy as np

from pipeline import generate, lattice, voxel

H = lattice.H


def test_rectus_is_only_the_front_strap():
    # external-oblique sheet: across the front, and a rear border at the loin within the strap's width
    shape = (72, 24, 80)
    grid = voxel.Grid((-72, 0, 0), shape, H)
    sheet = np.zeros(shape, dtype=bool)
    sheet[:, :, 70:72] = True
    sheet[8:24, :, 8:10] = True
    k = np.arange(shape[2])
    depth = np.broadcast_to(np.minimum(k, shape[2] - 1 - k) * H, shape)
    body = lattice.Body(
        grid,
        np.zeros(shape, dtype=np.int32),
        np.zeros(shape),
        np.ones(shape, dtype=bool),
        depth,
        raw={"external_oblique": sheet},
    )
    region = generate.rectus_abdominis(body, SimpleNamespace(id="rectus_abdominis"))
    assert region[:, :, 60:].any()
    assert not region[:, :, :40].any()


def _half_body(shape):
    """An empty right half-body whose lattice ends at the midline."""
    grid = voxel.Grid((-shape[0], 0, 0), shape, H)
    free, inside = np.zeros(shape, dtype=np.int32), np.ones(shape, dtype=bool)
    return lattice.Body(grid, free, np.zeros(shape), inside, np.zeros(shape))


def test_convex_hull_fills_gaps_and_reaches_the_mirror_image():
    shape = (40, 30, 30)
    blocks = np.zeros(shape, dtype=bool)
    blocks[10:20, 5:10, 10:20] = True
    blocks[10:20, 20:25, 10:20] = True
    hull = generate._convex(_half_body(shape), blocks)
    box = np.zeros(shape, dtype=bool)
    box[10:, 5:25, 10:20] = True  # between the blocks and on to the midline, facets included
    assert np.array_equal(hull, box)


def test_convex_hull_of_a_convex_region_is_the_region():
    shape = (16, 32, 32)
    body = _half_body(shape)
    x, y, z = (body.coords(a) / H for a in range(3))
    ball = x**2 + (y - 16) ** 2 + (z - 16) ** 2 < 12**2  # the right half of a ball centred on the midline
    assert np.array_equal(generate._convex(body, ball), ball)
