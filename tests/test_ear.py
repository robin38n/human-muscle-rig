"""The cartilage of the ears (ear.py): the form of their skin drawn in, without the lobule."""

from unittest.mock import patch

import numpy as np
import pytest

from pipeline import bp3d, ear, geometry, meshops, sheets
from pipeline.paths import BODIES, build_of

from .shapes import box, needs_source, with_blender

OWN = sheets.load()["ear"]
SKIN, LOBULE = OWN["skin"] / 1000, OWN["lobule_below"] / 1000


def _one_closed_piece(V, F):
    return meshops.edge_stats(F) == (0, 0) and len(np.unique(meshops.components(F, len(V)))) == 1


@with_blender
def test_the_cartilage_is_the_right_ear_drawn_in_on_all_sides_and_cut_over_the_lobule():
    lo, hi = np.array([-0.09, LOBULE - 0.03, 0.06]), np.array([-0.08, LOBULE + 0.03, 0.09])
    right = box(lo, hi)
    with patch.object(ear.bp3d, "load", lambda *_: meshops.merge([meshops.mirror_x(*right), right])):
        V, F = ear.cartilage()
    assert _one_closed_piece(V, F)
    lo, hi = np.array([lo[0] + SKIN, LOBULE, lo[2] + SKIN]), hi - SKIN
    assert np.allclose(V.min(axis=0), lo, atol=0.0001) and np.allclose(V.max(axis=0), hi, atol=0.0001)
    assert 0.95 < meshops.volume(V, F) / np.prod(hi - lo) < 1  # its edges are rounded


@needs_source
@with_blender
def test_the_cartilage_lies_as_far_under_the_skin_as_the_skin_is_thick():
    V, F = ear.cartilage()
    assert _one_closed_piece(V, F) and V[:, 0].max() < 0 and V[:, 1].min() > LOBULE - 0.0001
    skin, faces = bp3d.load(*ear.SKIN)
    find = meshops.triangle_tree(skin, faces).find_nearest
    way, normal, _, off = (np.array(part) for part in zip(*map(find, V)))
    assert (np.einsum("ij,ij->i", V - way, normal) < 0).all()  # all of it inside
    rim = V[:, 1] < LOBULE + 0.003  # where it is cut the skin lies further off
    assert np.median(off) == pytest.approx(SKIN, abs=0.0001) and off.min() > SKIN - 0.0002
    assert np.percentile(off[~rim], 95) < SKIN + 0.0003


@pytest.mark.parametrize("body", BODIES)
def test_the_cartilage_is_built_as_one_piece(body):
    if not (build_of(body) / "meshes.npz").exists():
        pytest.skip(f"build the {body} geometry first")
    ((_, V, F),) = geometry.load_meshes(build_of(body))["auricle"]
    assert _one_closed_piece(V, F) and V[:, 0].max() < 0
