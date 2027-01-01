from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import catalog, geometry, voxel
from pipeline.lattice import Body, H
from tests import shapes

SHAPE = (64, 40, 40)
MUSCLE = dict(id="m", cell=128, layer="muscles", side="paired", group="g", names={})


@pytest.fixture
def lattice(monkeypatch):
    body = SimpleNamespace(grid=voxel.Grid((-SHAPE[0], 0, 0), SHAPE, H), inside=np.ones(SHAPE, bool),
                           depth=np.full(SHAPE, 0.02, np.float32), edge={}, meshes={})  # fmt: skip
    monkeypatch.setattr(geometry, "part_mesh", lambda part: body.meshes[part.element])
    return body


def _claimed(lattice, meshes, **settings):
    parts = tuple(catalog.Part(f"FMA{k}", f"part {k}") for k in range(len(meshes)))
    s = catalog.Structure(**MUSCLE, parts=parts, **settings)
    lattice.meshes.update(
        {p.element: shapes.box(np.array(lo) * H, np.array(hi) * H) for p, (lo, hi) in zip(parts, meshes)}
    )
    g, at, _, raw = geometry._candidates(lattice, s)
    out = np.zeros(g.shape, bool)
    out.ravel()[at] = True
    return [voxel.crop(m, g, lattice.grid) if m is not None else None for m in (out, raw)]


def test_a_muscle_beside_another_leaves_out_what_lies_nearer_the_midline(lattice):
    lattice.edge["n"] = np.full(SHAPE[1], 30 * H)
    box = ((-50, 10, 10), (-5, 30, 20))
    whole, _ = _claimed(lattice, [box])
    beside, _ = _claimed(lattice, [box], beside="n")
    x = np.flatnonzero(whole.any(axis=(1, 2)))
    assert x[0] <= 14 and x[-1] >= 58
    x = np.flatnonzero(beside.any(axis=(1, 2)))
    assert x[0] <= 14 and x[-1] in (33, 34)


def test_parts_near_each_other_are_joined_by_what_lies_between_them(lattice):
    boxes = [((-50, 10, 10), (-40, 30, 20)), ((-34, 10, 10), (-28, 30, 20))]
    apart, _ = _claimed(lattice, boxes)
    joined, _ = _claimed(lattice, boxes, join_mm=8 * H * 1000)
    too_far, _ = _claimed(lattice, boxes, join_mm=4 * H * 1000)
    between = np.s_[26:28, 12:28, 12:18]
    assert joined[between].all() and not apart[between].any() and not too_far[between].any()
    assert not joined[:12].any() and not joined[38:].any()


def test_a_severed_tendon_recovers_the_section_lost_to_a_neighbour():
    raw = np.zeros(SHAPE, bool)
    raw[14:59, 10:30, 10:20] = True
    held = raw.copy()
    held[26:31] = False
    held[18:21, 14:17, 15:18] = False
    path = geometry._strand(held, raw)
    want = np.zeros_like(held)
    want[26:31, 10:30, 10:20] = True
    assert np.array_equal(path, want)
    assert not geometry._strand(held | path, raw).any()
    raw[28] = False
    assert not geometry._strand(held, raw).any()
    assert not geometry._strand(held, held).any()


def test_only_a_tie_or_a_neighbours_extra_cover_can_yield_to_an_interrupted_tendon():
    label = np.ones((8, 2, 1), np.uint16)
    label[2:6] = 2
    cover = np.array([0, 0, 3 * H], np.float32)
    dist = np.full(label.shape, -H, np.float32)
    dist[2:6] -= cover[2]
    dist[2, 1] = -np.inf
    dist[3, 1] -= H
    dist[4, 1] = -H
    dist[5, 1] = -2 * H
    d = np.full(label.shape, -H, np.float32)
    d[3, 1] = -3 * H
    d[4, 1] = H
    at = np.arange(label.size)[::-1]
    before, owner = dist.copy(), label.copy()
    solid, kept = geometry._restore(label, dist, cover, 1, at, d.flat[at])
    assert kept == 5
    assert solid[:, 0].all()
    assert not solid[2:5, 1].any() and solid[5, 1, 0]
    assert np.array_equal(dist, before)
    assert np.array_equal(label, owner)


def test_restoring_a_tendon_leaves_the_crossing_sheet_in_one_piece():
    label = np.zeros((9, 9, 1), np.uint16)
    label[:, 4] = 1
    label[4, :] = 2
    weights = np.full(label.shape, -H)
    at = np.flatnonzero(np.indices(label.shape)[1] == 4)
    solid, kept = geometry._restore(label, weights, np.zeros(3), 1, at, weights.flat[at])
    assert kept == 1 and solid[:, 4].all()
    assert (label[4, :] == 2).all()
    assert solid.sum() == np.count_nonzero(label == 2) == 9


def test_a_strand_can_follow_a_bend_but_cannot_cut_across_a_bone():
    held = np.zeros((9, 6, 3), bool)
    held[[1, 7], 1, 1] = True
    allowed = held.copy()
    allowed[1:8, 4, 1] = True
    allowed[[1, 7], 1:5, 1] = True
    allowed[4, 5, 1] = True
    path = geometry._strand(held, allowed)
    assert np.array_equal(path, allowed & ~held)
    assert path[1:8, 4, 1].all() and path[[1, 7], 2:5, 1].all()
    assert not (path & (held | ~allowed)).any()
    allowed[4, 4, 1] = False
    assert not geometry._strand(held, allowed).any()


def test_parts_a_generator_makes_a_structure_from_claim_nothing_themselves(lattice):
    claimed, source = _claimed(lattice, [((-50, 10, 10), (-40, 30, 20))], generate="x")
    assert not claimed.any() and source.sum() == 10 * 20 * 10


def test_a_muscle_that_grows_fills_the_space_it_reaches_but_no_cleft_and_nothing_behind_another():
    grid = voxel.Grid((-40, 0, 0), (40, 30, 30), H)
    label = np.zeros(grid.shape, np.uint16)
    label[10:14], label[18:20] = 1, 2
    label[:10, :, 15:] = 3
    label[:10, 14, 15:] = 0
    nothing = np.zeros(grid.shape, np.float32)
    index = {"m": 1, "n": 2, "o": 3}
    body = Body(grid, label, nothing.copy(), np.ones(grid.shape, bool), nothing, index, part=np.zeros_like(label))
    geometry._spread(body, catalog.Structure(**MUSCLE, grow_mm=10))
    inner = slice(3, 12)
    assert (label[3:18, inner, inner] == 1).all()
    assert (label[:2, inner, inner] == 0).all()
    assert (label[20:] == 0).all()
    assert (label[:8, 14, 18:27] == 0).all()
