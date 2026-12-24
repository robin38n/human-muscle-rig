import numpy as np
import pytest
from scipy import ndimage

from pipeline import meshops, parallel, voxel
from tests.shapes import box, sphere

H = 0.002


def pieces(seed, share=0.3, shape=(23, 31, 40)):
    """A solid in many pieces, with holes and hollows, that touches the rim of its lattice."""
    field = ndimage.gaussian_filter(np.random.default_rng(seed).normal(size=shape), 2.0)
    return field > np.quantile(field, 1 - share)


def test_voxelize_matches_mesh_volume():
    V, F = sphere(radius=0.05)
    grid = voxel.Grid.around(V.min(0), V.max(0), H)
    occ = voxel.voxelize(V, F, grid)
    assert abs(occ.sum() * H**3 / meshops.volume(V, F) - 1) < 0.02


def test_overlapping_components_count_as_union():
    a, b = box((0, 0, 0), (0.04, 0.04, 0.04)), box((0.02, 0, 0), (0.06, 0.04, 0.04))
    V, F = meshops.merge([a, b])
    grid = voxel.Grid.around(V.min(0), V.max(0), H)
    occ = voxel.voxelize(V, F, grid)
    assert abs(occ.sum() * H**3 / (0.06 * 0.04 * 0.04) - 1) < 0.03


def test_mesh_from_sdf_is_closed_and_keeps_volume():
    V, F = sphere(radius=0.05)
    grid = voxel.Grid.around(V.min(0), V.max(0), H)
    Vm, Fm = voxel.mesh(voxel.sdf(voxel.voxelize(V, F, grid), H), grid)
    assert meshops.edge_stats(Fm) == (0, 0)
    assert abs(meshops.volume(Vm, Fm) / meshops.volume(V, F) - 1) < 0.03
    assert np.abs(np.linalg.norm(Vm, axis=1) - 0.05).max() < 1.5 * H


def test_grids_share_one_lattice():
    a = voxel.Grid.around((0.0, 0.0, 0.0), (0.01, 0.01, 0.01), H)
    b = voxel.Grid.around((0.004, 0.004, 0.004), (0.02, 0.02, 0.02), H)
    u = voxel.Grid.union([a, b])
    block = np.ones(b.shape, bool)
    target = np.zeros(u.shape, bool)
    voxel.paste(target, u, block, b)
    assert target[b.slices_in(u)].all() and target.sum() == block.sum()
    assert np.allclose(u.world(np.subtract(b.lo, u.lo)), b.world((0, 0, 0)))


@pytest.mark.parametrize(("seed", "share"), [(0, 0.3), (1, 0.3), (2, 0.02), (3, 0.9)])
def test_distances_and_nearest_voxels_are_those_of_scipy_to_the_last_bit(monkeypatch, seed, share):
    monkeypatch.setattr(parallel, "jobs", lambda: 3)
    monkeypatch.setattr(voxel, "BLOCK", 3000)  # so that the work is divided
    solid = pieces(seed, share)
    expected, nearest = ndimage.distance_transform_edt(~solid, return_indices=True)
    assert np.array_equal(voxel.distance(solid), expected)
    near, close = voxel.distance(solid, 4), expected <= 4  # further off only that it is more
    assert np.array_equal(near[close], expected[close]) and (near[~close] > 4).all()
    for radius in (0.0021, 0.004, 0.0075):  # the second is two voxels: those right on it count
        assert np.array_equal(voxel.within(solid, radius, H), expected * H <= radius)
    at = np.argwhere(np.ones(solid.shape, bool))  # of several as near scipy names one: the same
    assert np.array_equal(voxel.Nearest(solid)(at), nearest.reshape(3, -1).T)


def test_what_is_worked_out_in_slabs_is_what_scipy_gives_for_the_whole(monkeypatch):
    monkeypatch.setattr(parallel, "jobs", lambda: 3)
    solid, ball = pieces(4), voxel.ball(2)
    field = np.random.default_rng(5).normal(size=solid.shape).astype(np.float32)
    for mode in ("reflect", "nearest"):
        assert np.array_equal(voxel.smoothed(field, 1.3, mode), ndimage.gaussian_filter(field, 1.3, mode=mode))
    assert np.array_equal(voxel.grown(solid, 2), ndimage.binary_dilation(solid, iterations=2))
    assert np.array_equal(voxel.opened(solid, ball), ndimage.binary_opening(solid, ball))
    assert np.array_equal(voxel.filled(solid, levels=False), ndimage.binary_fill_holes(solid))
    levels = [ndimage.binary_fill_holes(solid[:, y]) for y in range(solid.shape[1])]
    assert np.array_equal(voxel.filled(solid), np.stack(levels, axis=1)) and (voxel.filled(solid) != solid).any()


def test_a_field_cut_off_where_it_is_felt_no_more_has_the_same_surface():
    at = np.stack(np.meshgrid(*3 * [np.arange(-30, 31)], indexing="ij"))
    solid = (np.linalg.norm(at, axis=0) < 14) & (np.abs(at[0]) > 1)  # a ball in two halves
    for sigma in (0.8, 1.2):
        off = voxel.felt(sigma)
        whole, cut = voxel.sdf(solid, H, sigma), voxel.sdf(solid, H, sigma, reach=off, depth=off)
        near = np.abs(whole) < 5 * H
        assert np.array_equal(whole[near], cut[near]) and not np.array_equal(whole, cut)
        assert np.array_equal(whole < 0, cut < 0)


def test_surface_voxels_cover_a_sheet_thinner_than_a_voxel():
    h = 0.01
    V, F = box((-0.1, -0.1, 0.0211), (0.1, 0.1, 0.0239))  # 2.8 mm thick, between two layers of voxel centres
    grid = voxel.Grid.around(V.min(0), V.max(0), h)
    assert not voxel.voxelize(V, F, grid).any()
    sheet = voxel.surface(V, F, grid)
    assert sheet.any(axis=2)[5:-5, 5:-5].all()  # no hole anywhere under the sheet
