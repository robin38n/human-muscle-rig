import numpy as np
import pytest
from scipy import ndimage

from pipeline import meshops, native, parallel, voxel
from tests.shapes import box, sphere

H = 0.002


def pieces(seed, share=0.3):
    field = ndimage.gaussian_filter(np.random.default_rng(seed).normal(size=(23, 31, 40)), 2.0)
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
    b = voxel.Grid.around((0.004, 0.004, 0.004), (0.02, 0.02, 0.02), H)
    u = voxel.Grid.around((0.0, 0.0, 0.0), (0.02, 0.02, 0.02), H)
    block = np.ones(b.shape, bool)
    target = np.zeros(u.shape, bool)
    voxel.paste(target, u, block, b)
    assert target[b.slices_in(u)].all() and target.sum() == block.sum()
    assert np.allclose(u.world(np.subtract(b.lo, u.lo)), b.world((0, 0, 0)))


@pytest.mark.parametrize(("seed", "share"), [(0, 0.3), (2, 0.02), (3, 0.9)])
def test_distances_and_nearest_voxels_are_those_of_scipy_to_the_last_bit(monkeypatch, seed, share):
    monkeypatch.setattr(parallel, "jobs", lambda: 3)
    monkeypatch.setattr(voxel, "BLOCK", 3000)
    solid = pieces(seed, share)
    expected, nearest = ndimage.distance_transform_edt(~solid, return_indices=True)
    assert np.array_equal(voxel.distance(solid), expected)
    assert np.array_equal(voxel.distance(solid, 4), np.minimum(expected, 5))
    for radius in (0.0021, 0.004, 0.0075):
        assert np.array_equal(voxel.within(solid, radius, H), expected * H <= radius)
    assert np.array_equal(voxel.nearest(solid), np.ravel_multi_index(tuple(nearest), solid.shape))
    with pytest.raises(ValueError, match="no cell is solid"):
        voxel.nearest(solid & False)


@pytest.mark.parametrize("shape", [(700, 2, 21), (2, 700, 21), (2, 3, 700), (1, 1, 5), (64, 48, 16)])
def test_distances_are_exact_however_long_the_grid_and_however_few_its_voxels(shape):
    rng = np.random.default_rng(shape[0])
    for share in (0.0003, 0.004, 0.5):
        solid = rng.random(shape) < share
        solid[tuple(rng.integers(0, shape))] = True
        expected, nearest = ndimage.distance_transform_edt(~solid, return_indices=True)
        assert np.array_equal(voxel.distance(solid), expected)
        assert np.array_equal(voxel.nearest(solid), np.ravel_multi_index(tuple(nearest), shape))
        assert np.array_equal(voxel.distance(solid, 13.4), np.minimum(expected, 15))


@pytest.mark.parametrize("share", [0.0, 0.1, 0.35, 0.6, 1.0])
def test_connected_parts_have_the_numbers_that_scipy_gives_them(share):
    rng = np.random.default_rng(3)
    for shape in ((9, 14, 37), (1, 40, 3), (30, 1, 1)):
        solid = rng.random(shape) < share
        (labels, count), (expected, expected_count) = voxel.labelled(solid), ndimage.label(solid)
        assert count == expected_count and np.array_equal(labels, expected)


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
    solid = (np.linalg.norm(at, axis=0) < 14) & (np.abs(at[0]) > 1)
    for sigma in (0.8, 1.2):
        off = voxel.felt(sigma)
        whole, cut = voxel.sdf(solid, H, sigma), voxel.sdf(solid, H, sigma, reach=off, depth=off)
        near = np.abs(whole) < 5 * H
        assert np.array_equal(whole[near], cut[near]) and not np.array_equal(whole, cut)
        assert np.array_equal(whole < 0, cut < 0)


def test_surface_voxels_cover_a_sheet_thinner_than_a_voxel():
    h = 0.01
    V, F = box((-0.1, -0.1, 0.0211), (0.1, 0.1, 0.0239))
    grid = voxel.Grid.around(V.min(0), V.max(0), h)
    assert not voxel.voxelize(V, F, grid).any()
    sheet = voxel.surface(V, F, grid)
    assert sheet.any(axis=2)[5:-5, 5:-5].all()


@pytest.mark.skipif(native.RUSTC is None, reason="needs Rust")
@pytest.mark.parametrize("seed", range(6))
def test_the_kernels_give_the_bits_of_numpy_and_scipy(monkeypatch, seed):
    rng = np.random.default_rng(seed)
    solid = pieces(seed, (0.0, 0.001, 0.05, 0.3, 0.98, 1.0)[seed])[:, :: rng.choice([-1, 1]), : rng.integers(1, 41)]
    field = rng.normal(size=solid.shape)
    V, F = sphere(radius=0.03)
    onto_edges = np.round(V / (H / 2)) * (H / 2)
    whole = voxel.Grid.around(V.min(0), V.max(0), H)
    part = voxel.Grid(tuple(np.add(whole.lo, (4, 9, 0))), (11, 7, 40), H)

    def all_of_them():
        for reach in (np.inf, 0, 3.5, 9):
            yield voxel.distance(solid, reach)
            yield voxel.sdf(solid, H, reach=reach, depth=9 - min(reach, 9))
        for radius in (0.0021, 0.004, 0.0075, 0.03):
            yield voxel.within(solid, radius, H)
        yield voxel.filled(solid)
        yield voxel.labelled(solid)[0]
        if solid.any():
            yield voxel.nearest(solid)
        for sigma in (0.6, 1.3, 2.1, 3.0, 5.1):
            for mode in ("reflect", "nearest"):
                yield voxel.smoothed(field, sigma, mode)
                yield voxel.smoothed(field.astype(np.float32), sigma, mode)
        for grid in (whole, part):
            for P in (V, onto_edges):
                yield voxel.surface(P, F, grid)
                yield voxel.voxelize(P, F, grid)
        for shape in ((0, 3, 4), (3, 0, 4), (3, 4, 0)):
            yield voxel.distance(np.zeros(shape, bool))
            yield voxel.labelled(np.zeros(shape, bool))[0]
            yield voxel.voxelize(V, F, voxel.Grid(whole.lo, shape, H))

    fast = list(all_of_them())
    monkeypatch.setattr(native, "compiled", lambda *_: None)
    for a, b in zip(fast, all_of_them(), strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
