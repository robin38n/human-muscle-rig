"""What a structure's parts claim on the lattice (geometry._candidates), on boxes instead of the source's meshes."""

from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import catalog, geometry, voxel
from pipeline.lattice import H
from tests import shapes

SHAPE = (64, 40, 40)
MUSCLE = dict(id="m", cell=128, layer="muscles", side="paired", group="g", names={})


@pytest.fixture
def lattice(monkeypatch):
    """A body that is skin interior throughout, and `meshes` of its parts in place of the source's."""
    body = SimpleNamespace(grid=voxel.Grid((-SHAPE[0], 0, 0), SHAPE, H), inside=np.ones(SHAPE, bool),
                           depth=np.full(SHAPE, 0.02, np.float32), edge={}, meshes={})  # fmt: skip
    monkeypatch.setattr(geometry, "part_mesh", lambda part: body.meshes[part.element])
    return body


def _claimed(lattice, meshes, **settings):
    """(voxels claimed, source occupancy) of a muscle with one box per part."""
    parts = tuple(catalog.Part(f"FMA{k}", f"part {k}") for k in range(len(meshes)))
    s = catalog.Structure(**MUSCLE, parts=parts, **settings)
    lattice.meshes.update(
        {p.element: shapes.box(np.array(lo) * H, np.array(hi) * H) for p, (lo, hi) in zip(parts, meshes)}
    )
    g, at, _, raw = geometry._candidates(lattice, s)
    out = np.zeros(g.shape, bool)
    out.ravel()[at] = True
    on_grid = [voxel.crop(m, g, lattice.grid) if m is not None else None for m in (out, raw)]
    return on_grid


def test_a_muscle_beside_another_leaves_out_what_lies_nearer_the_midline(lattice):
    lattice.edge["n"] = np.full(SHAPE[1], 30 * H)
    box = ((-50, 10, 10), (-5, 30, 20))
    whole, _ = _claimed(lattice, [box])
    beside, _ = _claimed(lattice, [box], beside="n")
    x = np.flatnonzero(whole.any(axis=(1, 2)))
    assert x[0] <= 14 and x[-1] >= 58
    x = np.flatnonzero(beside.any(axis=(1, 2)))
    assert x[0] <= 14 and x[-1] in (33, 34)  # the edge at 34, and no more than the growth into free space beyond it


def test_parts_near_each_other_are_joined_by_what_lies_between_them(lattice):
    boxes = [((-50, 10, 10), (-40, 30, 20)), ((-34, 10, 10), (-28, 30, 20))]
    apart, _ = _claimed(lattice, boxes)
    joined, _ = _claimed(lattice, boxes, join_mm=8 * H * 1000)
    too_far, _ = _claimed(lattice, boxes, join_mm=4 * H * 1000)
    between = np.s_[26:28, 12:28, 12:18]
    assert joined[between].all() and not apart[between].any() and not too_far[between].any()
    assert not joined[:12].any() and not joined[38:].any()  # nothing beyond the two


def test_parts_a_generator_makes_a_structure_from_claim_nothing_themselves(lattice):
    claimed, source = _claimed(lattice, [((-50, 10, 10), (-40, 30, 20))], generate="x")
    assert not claimed.any() and source.sum() == 10 * 20 * 10
