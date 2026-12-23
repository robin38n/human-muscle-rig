"""Colours that read clean (ADR 19): the regions a palette paints on a structure and their islands and teeth."""

import json
import pickle

import numpy as np
import pytest

from pipeline import catalog, fixtures, patches
from pipeline.checks.regions import Regions, _alike, oklab
from pipeline.paths import BUILD, DIST
from tests.test_patches import CELL, entry, scene

GREY, RED = (150, 150, 150), (214, 48, 38)


def regions(chosen):
    """The test scene's slab with the front faces whose centres `chosen` picks in its patch cell, both sides."""
    m, lattice = scene()
    layer = m.layers["body"]
    C = layer.V[layer.F].mean(1).astype(np.float64)
    cell = layer.cell[layer.F[:, 0]].astype(int)
    front = np.isclose(C[:, 2], 0.02) & np.isin(cell, [CELL["cover"], CELL["cover"] + 1])
    pick = front & chosen(np.c_[-np.abs(C[:, 0]), C[:, 1:]])  # chosen on the right, mirrored to the left
    cell[pick] = np.where(C[pick, 0] < 0, 334, 335)
    m.layers["body"] = patches.cut(layer, cell)
    return Regions(m, "lite", lattice, [entry(["deep"], [("cover", 334)])])


def palette(patch=RED):
    colours = np.tile(np.array(GREY, float), (catalog.PALETTE_CELLS, 1))
    colours[[334, 335]] = patch
    return colours


def disc(C):
    """A round region 50 mm across; a square one's corners would stick out."""
    return (C[:, 0] + 0.08) ** 2 + (C[:, 1] - 0.05) ** 2 < 0.025**2


def test_a_whole_region_with_a_smooth_outline_reads_clean():
    found = regions(disc).judge(palette())
    assert set(found) == {"cover_r", "cover_l"}
    assert all(not islands and not len(out) for islands, out in found.values())


def test_a_spot_apart_from_the_region_is_an_island():
    def chosen(C):
        return disc(C) | ((C[:, 0] > -0.03) & (C[:, 0] < -0.02) & (C[:, 1] > 0.10) & (C[:, 1] < 0.11))

    islands, out = regions(chosen).judge(palette())["cover_r"]
    assert len(islands) == 1 and islands[0][0] == pytest.approx(1e-4)  # 10 x 10 mm
    assert len(out) == len(islands[0][1])  # all of it sticks out, too


def test_a_tooth_sticks_out_of_the_outline():
    def chosen(C):
        return disc(C) | ((C[:, 0] > -0.055) & (C[:, 0] < -0.035) & (C[:, 1] > 0.045) & (C[:, 1] < 0.05))

    reg = regions(chosen)
    islands, out = reg.judge(palette())["cover_r"]
    assert not islands  # it joins the region
    assert len(out) and (reg.centre[out][:, 0] > -0.06).all()  # 20 x 5 mm off its side: only the tooth


def test_colours_that_read_as_one_make_one_region():
    assert regions(disc).judge(palette(np.array(GREY) + 1)) == {}
    assert _alike(oklab([GREY, np.array(GREY) + 1, RED])) == (0, 0, 1)


built = pytest.mark.skipif(
    not all(p.exists() for p in (BUILD / "model.pkl", BUILD / "lite.pkl", DIST / "human-muscle-rig.json")),
    reason="build the models first",
)


@built
@pytest.mark.parametrize("variant", ["full", "lite"])
def test_the_flank_in_the_bottom_of_the_squat_in_use_reads_clean(variant):
    # the owner's case: the transversus abdominis holds under the external oblique, which has no role
    m = pickle.loads((BUILD / ("model.pkl" if variant == "full" else "lite.pkl")).read_bytes())
    lattice = patches.Lattice.load()
    patches.apply(m, variant, lattice=lattice)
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
    of = Regions(m, variant, lattice)
    found = of.judge(colours)
    assert "external_oblique_r" in found  # the deep muscle shows through it
    # but for a splinter of 4 mm2 where three muscles of the belly wall meet, 2 mm across
    assert all(not islands and of.area[out].sum() < 5e-6 for islands, out in found.values()), {
        name: (len(islands), len(out)) for name, (islands, out) in found.items() if islands or len(out)
    }
