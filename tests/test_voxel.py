import itertools
import math

import numpy as np
import pytest
from scipy import ndimage
from skimage import measure

from pipeline import lattice, meshops, parallel, voxel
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


@pytest.mark.parametrize("level", [0.0, 0.1, -0.25])
def test_the_cells_passed_over_change_nothing_of_the_surface(monkeypatch, level):
    monkeypatch.setattr(parallel, "jobs", lambda: 3)
    monkeypatch.setattr(voxel, "BLOCK", 300)
    rng = np.random.default_rng(7)
    smooth = ndimage.gaussian_filter(rng.normal(size=(19, 14, 23)), 1.5)
    on_the_level = np.float32(level) + rng.integers(-1, 2, (12, 9, 17)) * np.float32(0.5)
    islands = np.where(smooth > 0.3, smooth, -1.0)
    for field in (smooth, on_the_level, islands.astype(np.float32)):
        for given in ({}, {"allow_degenerate": False}, {"gradient_direction": "ascent"}):
            expected = measure.marching_cubes(field.astype(np.float32), level=level, **given)
            for found, whole in zip(voxel.marched(field, level, **given), expected):
                assert found.dtype == whole.dtype and found.tobytes() == whole.tobytes()


def test_a_surface_is_cut_to_the_bits_of_scikit_image_and_by_it_where_a_cube_can_be_read_in_two_ways(monkeypatch):
    whole, unclear, noise = voxel.marched, [], np.random.default_rng(0).normal(size=(30, 27, 41))
    monkeypatch.setattr(voxel, "marched", lambda *given, **more: unclear.append(given) or whole(*given, **more))
    layers = np.indices((9, 8, 7))[0] % 2 - 0.4
    for field, asked in (
        (ndimage.gaussian_filter(noise, 5) * 50, 0),
        (layers, 0),
        (ndimage.gaussian_filter(noise, 1), 1),
    ):
        V, F, _, _ = measure.marching_cubes(field.astype(np.float32), level=0.1, gradient_direction="ascent")
        found = voxel._cut(field, 0.1)
        assert np.array_equal(found[0], V) and np.array_equal(found[1], F) and len(F) > 100
        assert found[0].dtype == V.dtype and len(unclear) == asked


def test_the_cells_marched_are_those_with_corners_on_both_sides_of_the_level(monkeypatch):
    masks, march = [], measure.marching_cubes
    monkeypatch.setattr(voxel.measure, "marching_cubes", lambda *a, **k: masks.append(k["mask"]) or march(*a, **k))
    field = np.random.default_rng(8).choice(np.float32([0.0, 0.1, 0.2]), (7, 2, 33), p=[0.8, 0.1, 0.1])
    voxel.marched(field, float(np.float32(0.1)))
    above = np.lib.stride_tricks.sliding_window_view(field > np.float32(0.1), (2, 2, 2))
    expected = np.zeros(field.shape, bool)
    expected[1:, 1:, 1:] = above.any(axis=(3, 4, 5)) & ~above.all(axis=(3, 4, 5))
    assert np.array_equal(masks[0], expected) and expected.any() and not expected[1:, 1:, 1:].all()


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
    for radius in (0.0, 0.0021, 0.0035, 0.004, 0.0075, 0.016, 0.0162, 0.021):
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


@pytest.mark.skipif(native.RUSTC is None, reason="needs Rust")
@pytest.mark.parametrize("shape", [(1, 1, 1), (17, 7, 65), (3, 81, 5), (76, 17, 64)])
def test_squared_distances_match_in_every_cell_even_beyond_the_search_radius(monkeypatch, shape):
    monkeypatch.setattr(parallel, "jobs", lambda: 3)
    monkeypatch.setattr(voxel, "BLOCK", 3000)
    expected = voxel._squares_of_numpy
    monkeypatch.setattr(voxel, "_squares_of_numpy", lambda *_: pytest.fail("the compiled distance kernel was not used"))
    rng = np.random.default_rng(42)
    for share in (0, 0.003, 0.4, 1):
        solid = (rng.random(shape) < share)[:, :, ::-1]
        for reach in (0, 1, 2.5, 9, np.inf):
            limit = np.ceil(reach)
            reference = np.minimum(expected(solid, limit), (limit + 1) ** 2)
            assert np.array_equal(voxel._squares(solid, reach), reference)


@pytest.mark.parametrize("shape", [(0, 2, 2), (2, 0, 2), (2, 2, 0)])
def test_distances_on_an_empty_grid_keep_the_shape(shape):
    result = voxel.distance(np.empty(shape, bool))
    assert result.dtype == float and result.shape == shape


def test_grid_distances_without_a_compiler(monkeypatch):
    monkeypatch.setattr(voxel.native, "compiled", lambda *args: None)
    solid = pieces(9)
    assert np.array_equal(voxel.distance(solid), ndimage.distance_transform_edt(~solid))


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


@pytest.mark.parametrize("tall", [1, 7, 8, 63, 64, 65, 130, 200])
def test_opening_closing_and_growing_are_those_of_scipy_however_many_words_a_line_takes(tall):
    rng = np.random.default_rng(tall)
    for share, radius in itertools.product((0.05, 0.6, 0.97, 1.0), (0, 1, 1.2, 1.5, 2.4, 3)):
        solid, ball = rng.random((7, 8, tall)) < share, voxel.ball(radius)
        assert np.array_equal(voxel.opened(solid, ball), ndimage.binary_opening(solid, ball))
        assert np.array_equal(voxel.closed(solid, ball), ndimage.binary_closing(solid, ball))
    for steps in (1, 3):
        assert np.array_equal(voxel.grown(solid, steps), ndimage.binary_dilation(solid, iterations=steps))
    assert voxel.grown(solid, 0) is solid
    for shape in EMPTY:
        assert voxel.opened(np.zeros(shape, bool), voxel.ball(1)).shape == shape


@pytest.mark.parametrize("shape", [(9, 11, 13), (3, 4, 70), (1, 1, 140)])
def test_around_a_solid_each_cell_has_the_nearest_solid_cell_and_among_equals_the_lowest(shape):
    solid = np.random.default_rng(shape[2]).random(shape) < 0.04
    solid.flat[0] = True
    cells = np.argwhere(solid)
    for radius in (0.0, H, 1.5 * H, 1.75 * H, 2.5 * H, 3.2 * H):
        expected = []
        for at in np.argwhere(~solid):
            squares = ((cells - at) ** 2).sum(axis=1)
            x, y, z = cells.T
            nearest = np.lexsort((x, y, z, squares))[0]
            if np.sqrt(squares[nearest]) * H <= radius:
                expected.append([np.ravel_multi_index(at, shape), np.ravel_multi_index(cells[nearest], shape),
                                 squares[nearest]])  # fmt: skip
        found = voxel.around(solid, radius, H)
        assert sorted(found.T.tolist()) == sorted(np.array(expected, int).reshape(-1, 3).tolist())


def test_a_solid_grows_only_toward_cells_that_lie_deeper():
    occ = np.zeros((9, 9, 9), bool)
    occ[4, 4, 4] = True
    depth = np.broadcast_to(np.arange(9, dtype=np.float32) * H, occ.shape)
    at = np.indices(occ.shape) - 4
    off = np.linalg.norm(at, axis=0)
    expected = (off > 0) & (off <= 2) & (at[2] >= off / 2)
    assert np.array_equal(lattice.grow_inward(occ, depth, 2 * H, H), expected)
    assert not lattice.grow_inward(occ & False, depth, 2 * H, H).any()


@pytest.mark.parametrize(("reach", "depth"), [(np.inf, np.inf), (1.8, np.inf), (12, 12), (np.inf, 3)])
def test_a_signed_distance_field_is_that_of_the_exact_distances(monkeypatch, reach, depth):
    monkeypatch.setattr(parallel, "jobs", lambda: 3)
    monkeypatch.setattr(voxel, "BLOCK", 3000)
    solid = pieces(6)
    outside, inside = (ndimage.distance_transform_edt(of) for of in (~solid, solid))
    away = np.where(solid, -(np.minimum(inside, depth + 1) - 0.5), np.minimum(outside, reach + 1) - 0.5)
    for given in (solid, np.asfortranarray(solid)):
        _same([voxel.sdf(given, H, 0, reach, depth)], [(away * H).astype(np.float32)])
    _same([voxel.sdf(solid, H, 0.8, reach, depth)], [(ndimage.gaussian_filter(away, 0.8) * H).astype(np.float32)])


def test_numbers_are_among_those_asked_for_as_numpy_says():
    numbers = np.random.default_rng(9).integers(0, 1 << 16, (5, 6, 7)).astype(np.uint16)
    numbers[0] = numbers[1] % 4
    for values in ([], [0], [3, 1, 65535], numbers[2, 3]):
        _same([voxel.among(numbers, values)], [np.isin(numbers, values)])
    _same([voxel.among(numbers[:, ::2], [2])], [np.isin(numbers[:, ::2], [2])])
    _same([voxel.among(numbers.astype(np.int32) - 2, [-1, 1])], [np.isin(numbers.astype(np.int32) - 2, [-1, 1])])


@pytest.mark.parametrize("shape", [(2, 2, 2), (7, 9, 33), (40, 2, 3)])
def test_the_way_up_a_field_is_its_gradient_at_length_one(shape):
    field = np.random.default_rng(shape[0]).normal(size=shape)
    field[:2, :2] = 1.5
    way = np.stack(np.gradient(field, H))
    _same([voxel.uphill(field, H, 1e-9)], [way / np.maximum(np.linalg.norm(way, axis=0), 1e-9)])
    with pytest.raises(ValueError, match="no slope"):
        voxel.uphill(field[:1], H, 1e-9)


@pytest.mark.parametrize(("by", "ahead"), [(2, (0, 0, 0)), (2, (1, 0, 0)), (3, (2, 1, 0))])
def test_the_fine_cells_wanted_read_the_coarse_field_at_their_centres(by, ahead):
    field = np.random.default_rng(by).normal(size=(5, 6, 7)).astype(np.float32)
    wanted = np.random.default_rng(ahead[0]).random((5 * by - ahead[0], 6 * by, 7 * by)) < 0.3
    places = ((np.argwhere(wanted) + ahead).T + 0.5) / by - 0.5
    _same([voxel.zoomed(field, by, wanted, ahead)], [voxel.interpolated(field, places)])


@pytest.mark.parametrize("many", [4, 5, 8, 31])
def test_the_points_enclosed_are_those_on_the_inner_side_of_every_plane(many):
    rng = np.random.default_rng(many)
    normals = rng.normal(size=(many, 3))
    planes = np.column_stack([normals / np.linalg.norm(normals, axis=1)[:, None], -0.3 - rng.random(many)])
    points = rng.random((4000, 3)) * 3 - 1.5
    low, high = np.full(3, -1.0), np.full(3, 1.2)
    expected = ((points >= low) & (points <= high)).all(axis=1)
    expected &= (points @ planes[:, :3].T + planes[:, 3] <= 1e-12).all(axis=1)
    assert np.array_equal(voxel.enclosed(points, planes, low, high, 1e-12), expected) and expected.any()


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


EMPTY = (0, 3, 4), (3, 0, 4), (3, 4, 0)


def _squares_by_scipy(solid, reach):
    far = ndimage.distance_transform_edt(~solid) if solid.any() else np.full(solid.shape, np.inf)
    return np.minimum(np.rint(far**2), (np.ceil(reach) + 1) ** 2).astype(np.float32)


def _voxelized_by_hand(V, F, grid):
    P, (nx, ny, nz) = grid.index(V), grid.shape
    P[:, :2] += voxel.OFF_EDGES
    turns = np.zeros((nx, ny, nz + 1), int)
    for a, b, c in P[F].tolist():
        twice = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        across = [
            range(max(math.ceil(min(of)), 0), min(math.floor(max(of)) + 1, many))
            for of, many in zip(zip(a[:2], b[:2], c[:2]), (nx, ny))
        ]
        for x, y in itertools.product(*across):
            of_a = (b[0] - x) * (c[1] - y) - (c[0] - x) * (b[1] - y)
            of_b = (c[0] - x) * (a[1] - y) - (a[0] - x) * (c[1] - y)
            of_c = twice - of_a - of_b
            if twice and min(of_a * np.sign(twice), of_b * np.sign(twice), of_c * np.sign(twice)) >= 0:
                depth = (of_a * a[2] + of_b * b[2] + of_c * c[2]) / twice
                turns[x, y, min(max(math.ceil(depth), 0), nz)] -= int(np.sign(twice))
    return np.cumsum(turns, axis=2)[:, :, :nz] > 0


def _surface_by_hand(V, F, grid):
    out = np.zeros(grid.shape, bool)
    index = np.round(meshops.surface_points(grid.index(V), F, voxel.SPACING)[0]).astype(int)
    out[tuple(index[((index >= 0) & (index < grid.shape)).all(axis=1)].T)] = True
    return out


def _same(found, expected):
    for a, b in zip(found, expected, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


@pytest.mark.parametrize("seed", range(6))
def test_the_kernels_give_the_bits_of_scipy_and_of_a_reference_in_python(monkeypatch, seed):
    rng = np.random.default_rng(seed)
    solid = pieces(seed, (0.0, 0.001, 0.05, 0.3, 0.98, 1.0)[seed])[:, :: rng.choice([-1, 1]), : rng.integers(1, 41)]
    field = rng.normal(size=solid.shape)

    def measured():
        for reach in (np.inf, 0, 3.5, 9):
            yield voxel.distance(solid, reach)
            yield voxel.sdf(solid, H, reach=reach, depth=9 - min(reach, 9))
        for radius in (0.0021, 0.004, 0.0075, 0.03):
            yield voxel.within(solid, radius, H)
        for shape in EMPTY:
            yield voxel.distance(np.zeros(shape, bool))

    found = list(measured())
    with monkeypatch.context() as patched:
        patched.setattr(voxel, "_squares", _squares_by_scipy)
        _same(found, measured())
    levels = [ndimage.binary_fill_holes(solid[:, y]) for y in range(solid.shape[1])]
    for given in (solid, np.asfortranarray(solid)):
        _same([voxel.filled(given)], [np.stack(levels, axis=1)])
    for own in (solid, *(np.zeros(shape, bool) for shape in EMPTY)):
        _same([voxel.labelled(own)[0]], [ndimage.label(own)[0]])
    if solid.any():
        at = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
        _same([voxel.nearest(solid)], [np.ravel_multi_index(tuple(at), solid.shape)])
    for sigma, mode in itertools.product((0.6, 1.3, 2.1, 3.0, 5.1), ("reflect", "nearest")):
        for own in (field, field.astype(np.float32)):
            _same([voxel.smoothed(own, sigma, mode)], [ndimage.gaussian_filter(own, sigma, mode=mode)])


def test_the_voxels_of_a_surface_and_of_what_it_holds_are_those_found_by_hand():
    V, F = sphere(radius=0.03)
    whole = voxel.Grid.around(V.min(0), V.max(0), H)
    part = voxel.Grid(tuple(np.add(whole.lo, (4, 9, 0))), (11, 7, 40), H)
    for grid, P in itertools.product((whole, part), (V, np.round(V / (H / 2)) * (H / 2))):
        _same([voxel.surface(P, F, grid)], [_surface_by_hand(P, F, grid)])
        _same([voxel.voxelize(P, F, grid)], [_voxelized_by_hand(P, F, grid)])
    for shape in EMPTY:
        assert voxel.voxelize(V, F, voxel.Grid(whole.lo, shape, H)).shape == shape


def test_cells_below_a_level_are_those_of_numpy():
    field = np.random.default_rng(0).normal(size=(9, 8, 31)).astype(np.float32)
    for level in (0.1, float(field[4, 4, 4])):
        for some in (field, field[:, :, ::2]):
            assert np.array_equal(voxel.below(some, level), some < level)


@pytest.mark.parametrize("mode, truncate", [("reflect", 4), ("nearest", 3)])
@pytest.mark.parametrize("shape", [(30, 21, 40), (3, 50, 17)])
def test_a_field_smoothed_near_some_cells_has_there_the_bits_of_the_whole(shape, mode, truncate):
    rng = np.random.default_rng(0)
    field, near = rng.normal(size=shape).astype(np.float32), voxel.smoothed(rng.normal(size=shape), 2) > 0.1
    found = voxel.smoothed_near(field, 1.6, near, mode, truncate)
    whole = ndimage.gaussian_filter(field, 1.6, mode=mode, truncate=truncate)
    assert np.array_equal(found[near], whole[near]) and 0 < near.sum() < np.isfinite(found).sum() < field.size
    assert np.isnan(voxel.smoothed_near(field, 1.6, np.zeros(shape, bool))).all()


def test_only_fields_of_floats_are_smoothed():
    with pytest.raises(TypeError, match="int64 is not a float32 or float64 field"):
        voxel.smoothed(np.zeros((3, 4, 5), np.int64), 1.0)


@pytest.mark.parametrize("shape", [(23, 31, 40), (23, 31)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_field_is_read_between_its_cells_as_scipy_reads_it(shape, dtype):
    rng = np.random.default_rng(len(shape))
    field = rng.normal(size=shape).astype(dtype)
    at = rng.random((len(shape), 50, 20)) * (np.array(shape)[:, None, None] + 3) - 2
    for mode, outside in (("nearest", None), ("constant", 7.0), ("constant", np.nan)):
        expected = ndimage.map_coordinates(field, at, order=1, mode=mode, cval=0.0 if outside is None else outside)
        found = voxel.interpolated(field, at, outside)
        assert found.dtype == field.dtype
        assert np.allclose(found, expected, rtol=0, atol=1e-6 if dtype is np.float32 else 1e-14, equal_nan=True)


def test_a_field_of_several_numbers_a_cell_is_read_number_by_number():
    rng = np.random.default_rng(1)
    field, at = rng.normal(size=(6, 7, 8, 3)).astype(np.float32), rng.random((3, 100)) * 9 - 1
    each = [ndimage.map_coordinates(field[..., k], at, order=1, mode="nearest") for k in range(3)]
    assert np.array_equal(voxel.interpolated(field, at), np.stack(each, axis=-1))


@pytest.mark.parametrize("shape", [(23, 31, 40), (23, 31)])
@pytest.mark.parametrize("size", [1, 3, 9, 25, 81])
def test_the_highest_and_lowest_of_a_box_are_those_of_scipy(shape, size):
    field = np.random.default_rng(size).normal(size=shape)
    assert np.array_equal(voxel.highest(field, size), ndimage.maximum_filter(field, size))
    assert np.array_equal(voxel.lowest(field, size), ndimage.minimum_filter(field, size))
    assert np.array_equal(voxel.highest(field > 1, size), ndimage.maximum_filter(field > 1, size))
    assert np.array_equal(voxel.lowest(voxel.highest(field, size), size), ndimage.grey_closing(field, size))


@pytest.mark.parametrize("shape", [(23, 31, 40), (23, 31), (50, 3), (7, 3), (50,)])
@pytest.mark.parametrize("mode", ["reflect", "nearest", "wrap"])
def test_a_field_of_any_shape_is_smoothed_to_the_bits_of_scipy(shape, mode):
    field = np.random.default_rng(len(shape)).normal(size=shape)
    for sigma in (0.6, 2.0, 7.3):
        assert np.array_equal(voxel.smoothed(field, sigma, mode), ndimage.gaussian_filter(field, sigma, mode=mode))
        first = ndimage.gaussian_filter1d(field, sigma, axis=0, mode=mode)
        assert np.array_equal(voxel.smoothed(field, sigma, mode, axes=(0,)), first)


def test_the_boxes_of_the_labels_are_those_of_scipy():
    label = np.random.default_rng(2).integers(0, 40, (13, 17, 19)).astype(np.uint16)
    label[(label == 3) | (label % 7 == 0)] = 0
    assert voxel.boxes(label, 45) == ndimage.find_objects(label, max_label=45)
