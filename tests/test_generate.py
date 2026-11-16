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
