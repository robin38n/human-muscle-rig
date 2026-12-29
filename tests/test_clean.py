import json

import numpy as np
import pytest

from pipeline import catalog, fixtures, patches
from pipeline.checks.regions import Regions, _alike, oklab
from pipeline.paths import BUILD, DIST
from tests.test_patches import CELL, entry, scene

GREY, RED = (150, 150, 150), (214, 48, 38)


def regions(chosen):
    m, lattice = scene()
    layer = m.layers["body"]
    C = layer.V[layer.F].mean(1).astype(np.float64)
    cell = layer.cell[layer.F[:, 0]].astype(int)
    front = np.isclose(C[:, 2], 0.02) & np.isin(cell, [CELL["cover"], CELL["cover"] + 1])
    pick = front & chosen(np.c_[-np.abs(C[:, 0]), C[:, 1:]])
    cell[pick] = np.where(C[pick, 0] < 0, 334, 335)
    m.layers["body"] = patches.cut(layer, cell)
    return Regions(m, "lite", lattice, [entry(["deep"], [("cover", 334)])])


def palette(patch=RED):
    colours = np.tile(np.array(GREY, float), (catalog.PALETTE_CELLS, 1))
    colours[[334, 335]] = patch
    return colours


def disc(C):
    return (C[:, 0] + 0.08) ** 2 + (C[:, 1] - 0.05) ** 2 < 0.025**2


def test_a_whole_region_with_a_smooth_outline_reads_clean():
    found = regions(disc).judge(palette())
    assert set(found) == {"cover_r", "cover_l"}
    assert all(not islands and not len(out) for islands, out in found.values())


def test_a_spot_apart_from_the_region_is_an_island():
    def chosen(C):
        return disc(C) | ((C[:, 0] > -0.03) & (C[:, 0] < -0.02) & (C[:, 1] > 0.10) & (C[:, 1] < 0.11))

    islands, out = regions(chosen).judge(palette())["cover_r"]
    assert len(islands) == 1 and islands[0][0] == pytest.approx(1e-4)
    assert len(out) == len(islands[0][1])


def test_a_tooth_sticks_out_of_the_outline():
    def chosen(C):
        return disc(C) | ((C[:, 0] > -0.055) & (C[:, 0] < -0.035) & (C[:, 1] > 0.045) & (C[:, 1] < 0.05))

    reg = regions(chosen)
    islands, out = reg.judge(palette())["cover_r"]
    assert not islands
    assert len(out) and (reg.centre[out][:, 0] > -0.06).all()


def test_colours_that_read_as_one_make_one_region():
    assert regions(disc).judge(palette(np.array(GREY) + 1)) == {}
    assert _alike(oklab([GREY, np.array(GREY) + 1, RED])) == (0, 0, 1)


@pytest.mark.parametrize("variant", ["full", "lite"])
def test_a_structure_shows_one_colour_while_deep_muscles_work_under_it(release, variant):
    m, lattice = getattr(release, variant), patches.Lattice.load()
    meta = json.load(open(DIST / "human-muscle-rig.json"))
    spec = json.load(open(BUILD / "verify" / "shots.json"))
    cell_of = {s["id"]: s["cell"] for s in meta["structures"]}
    surfaces = catalog.surfaces(catalog.load())
    colours = np.zeros((catalog.PALETTE_CELLS, 3))
    for layer in meta["layers"]:
        colours[layer["cells"][0] : layer["cells"][1] + 1] = layer["defaultColor"]
    use = meta["poses"]["squat_bottom"]["use"]
    for cell, rgb in fixtures.role_paint(use, spec["roleColors"], meta["patches"], cell_of, surfaces).items():
        colours[cell] = rgb
    assert Regions(m, variant, lattice).judge(colours) == {}
