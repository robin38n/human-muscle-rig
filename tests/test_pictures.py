import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial import ConvexHull

from pipeline import native, pictures

from .shapes import crossings_of, sphere


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _soup(seed, points=60, faces=90):
    rng = np.random.default_rng(seed)
    return rng.random((points, 3)), rng.integers(0, points, (faces, 3))


def _masks(count=40, shape=(23, 31)):
    rng = np.random.default_rng(4)
    for sigma in np.linspace(0.3, 2.0, count):
        yield ndimage.gaussian_filter(rng.random(shape), sigma) > 0.5


def test_normals_lean_to_each_face_by_the_angle_it_takes_at_the_vertex():
    V, F = _soup(0)
    faces, expected = _unit(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])), np.zeros_like(V)
    for k in range(3):
        a, b = (_unit(V[F[:, (k + n) % 3]] - V[F[:, k]]) for n in (1, 2))
        np.add.at(expected, F[:, k], faces * np.arccos(np.clip((a * b).sum(1), -1, 1))[:, None])
    assert np.allclose(pictures.angle_normals(V, F), _unit(expected), rtol=0, atol=1e-12)
    V, F = sphere()
    assert np.allclose((pictures.angle_normals(V, F) * V).sum(1), 1.0, atol=0.02)


def test_the_normal_on_a_line_is_that_of_its_corners_as_near_as_the_line_is_to_each():
    places = np.array([[0.0, 0], [4, 0], [0, 4], [4, 4]])
    F, normals = np.array([[0, 1, 2], [1, 3, 2]]), np.eye(3)[[0, 1, 2, 2]]
    spots = np.array([[0.0, 0], [4, 0], [0, 4], [1, 1], [9, 0]])
    got = pictures.between_corners(places, F, np.zeros(5, int), spots, normals)
    assert np.allclose(got, _unit(np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [2, 1, 1], [0, 1, 0]])))


def test_the_sides_of_the_faces_are_as_long_as_their_ends_are_apart():
    V, F = _soup(1)
    expected = [np.linalg.norm(V[F[:, a]] - V[F[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))]
    assert np.allclose(pictures.side_lengths(V, F), expected, rtol=0, atol=1e-15)


def test_faces_reach_a_box_when_their_own_box_does_and_touching_counts():
    V, F = _soup(2, 40, 300)
    V = np.round(V, 1)
    wanted = np.arange(len(F)) % 7 > 0
    low, high = (0.3, 0.2, -np.inf), (0.5, 0.2, np.inf)
    own = V[F]
    expected = wanted & (own.max(1) >= low).all(1) & (own.min(1) <= high).all(1)
    assert 0 < expected.sum() < len(F)
    assert np.array_equal(pictures.reaching(V, F, low, high, wanted), np.flatnonzero(expected))


def test_every_line_has_its_nearest_face_and_the_nearest_of_the_marked_ones():
    V, F = _soup(3, 90, 80)
    T = V * (20, 30, 1) - (5, 7, 0)
    marked = np.arange(len(F)) % 3 == 0
    least, low, nearest, of_the_marked = pictures.layered(np.ascontiguousarray(T.T), F, marked)
    found = crossings_of(T, F)
    depth = np.rint(found.depth * 1e7).astype(np.int64)
    assert least == depth.min() and low.tolist() == [found.i.min(), found.j.min()]
    size = found.i.max() - low[0] + 1, found.j.max() - low[1] + 1
    expected, among = np.full(size, native.NONE), np.full(size, native.NONE)
    at = found.i - low[0], found.j - low[1]
    np.minimum.at(expected, at, (depth << len(F).bit_length()) + found.face)
    held = marked[found.face]
    np.minimum.at(among, tuple(k[held] for k in at), depth[held])
    assert np.array_equal(nearest, expected) and np.array_equal(of_the_marked, among)


@pytest.mark.parametrize("sigma, truncate", [(0.6, 4.0), (2.3, 2.5), (5.0, 4.0)])
@pytest.mark.parametrize("mode", list(pictures.PADDED))
def test_a_picture_is_softened_as_scipy_softens_it(mode, sigma, truncate):
    image = np.random.default_rng(5).random((17, 29))
    expected = ndimage.gaussian_filter(image, sigma, truncate=truncate, mode=mode)
    assert np.allclose(pictures.gaussian(image, sigma, truncate, mode), expected, rtol=0, atol=1e-13)
    expected = ndimage.gaussian_filter1d(image, sigma, axis=0, truncate=truncate, mode=mode)
    got = pictures.gaussian(image, sigma, truncate, mode, axes=(0,))
    assert np.allclose(got, expected, rtol=0, atol=1e-13)


def test_the_form_round_a_spot_is_the_weighted_fit_that_a_solver_finds():
    rng = np.random.default_rng(6)
    x = np.arange(-6, 7) / 3.0
    weights = np.stack([np.exp(-(x**2) / 2) * x**p for p in range(5)])
    sheet = ndimage.binary_opening(rng.random((31, 22)) > 0.2)
    sheet[3, :] = True
    held = np.where(sheet, rng.random(sheet.shape), 0.0)
    at = np.nonzero(sheet)

    def round_about(values, p, q):
        rows = ndimage.correlate1d(values, weights[p], axis=0, mode="constant")
        return ndimage.correlate1d(rows, weights[q], axis=1, mode="constant")[at]

    terms = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
    A = np.stack(
        [np.stack([round_about(sheet.astype(float), a + c, b + d) for c, d in terms], -1) for a, b in terms], -2
    )
    A += 1e-6 * A[:, :1, :1] * np.eye(6)
    expected = np.linalg.solve(A, np.stack([round_about(held, *term) for term in terms], -1)[..., None])[..., 0]
    got = pictures.local_forms(sheet.astype(float), held, weights, np.stack(at, 1), 1e-6)
    assert np.allclose(got, expected, rtol=1e-7, atol=1e-7) and np.allclose(got[:, 0], expected[:, 0], atol=1e-10)


def test_masks_grow_shrink_and_measure_as_scipy_has_them():
    for mask in _masks():
        for steps in (1, 3):
            assert np.array_equal(pictures.grown(mask, steps), ndimage.binary_dilation(mask, iterations=steps))
            assert np.array_equal(pictures.shrunk(mask, steps), ndimage.binary_erosion(mask, iterations=steps))
        line = mask[7]
        assert np.array_equal(pictures.shrunk(pictures.grown(line, 2), 2), ndimage.binary_closing(line, np.ones(5)))
        assert np.array_equal(pictures.grown(pictures.shrunk(line)), ndimage.binary_opening(line, np.ones(3)))
        if mask.any():
            assert np.array_equal(pictures.distance(mask), ndimage.distance_transform_edt(~mask))
        assert np.array_equal(pictures.filled_holes(mask), ndimage.binary_fill_holes(mask))


def test_the_parts_of_a_mask_have_the_numbers_and_boxes_that_scipy_gives_them():
    for mask in _masks():
        for given in (mask, mask[5]):
            (labels, count), (expected, expected_count) = pictures.labelled(given), ndimage.label(given)
            assert count == expected_count and np.array_equal(labels, expected)
        labels, count = pictures.labelled(mask)
        assert pictures.boxes(labels, count) == ndimage.find_objects(labels)


def _cracks(mask):
    padded = np.pad(mask, 1)
    found = set()
    for way in ((1, 0), (0, 1)):
        a, b = np.nonzero(padded != np.roll(padded, -1, axis=way[1]))
        found |= {(i - 1 + way[0] / 2, j - 1 + way[1] / 2) for i, j in zip(a, b)}
    return found


def _turned_round(ring):
    after = np.roll(ring, -1, axis=0)
    return (ring[:, 0] * after[:, 1] - ring[:, 1] * after[:, 0]).sum() / 2


def test_the_outline_of_a_mask_walks_once_along_its_border_from_its_lowest_rightmost_point():
    one = np.zeros((3, 4), bool)
    one[1, 2] = True
    assert pictures.outline(one).tolist() == [[1.5, 2], [1, 1.5], [0.5, 2], [1, 2.5]]
    for mask in _masks():
        labels, count = ndimage.label(mask)
        if not count:
            continue
        whole = ndimage.binary_fill_holes(labels == np.bincount(labels.ravel())[1:].argmax() + 1)
        ring = pictures.outline(whole)
        assert set(map(tuple, ring.tolist())) == _cracks(whole) and len(ring) == len(_cracks(whole))
        steps = np.linalg.norm(ring - np.roll(ring, -1, axis=0), axis=1)
        assert np.isin(np.round(steps**2, 9), (0.5, 1.0)).all()
        assert ring[0].tolist() == max(ring.tolist())
        assert _turned_round(ring) < 0


def test_the_outline_is_the_longest_of_a_mask_and_parts_that_touch_at_a_corner_alone_stay_apart():
    mask = np.zeros((12, 12), bool)
    mask[1:9, 1:9] = True
    mask[3:5, 3:5] = False
    mask[9, 9] = True
    ring = pictures.outline(mask)
    assert len(ring) == 32 and ring.min() == 0.5 and ring.max() == 8.5
    assert len(pictures.outline(mask[:0])) == 0 and len(pictures.outline(np.zeros((4, 4), bool))) == 0


def test_the_deepest_point_lies_as_far_inside_the_hull_as_its_sides_say():
    rng = np.random.default_rng(7)
    for count in (3, 8, 200):
        points = np.round(rng.random((count, 2)), 2 if count > 3 else 6)
        asked = rng.random((50, 2))
        sides = ConvexHull(points).equations
        expected = max(-(asked @ sides[:, :2].T + sides[:, 2]).max(axis=1).min(), 0.0)
        assert np.isclose(pictures.deepest(points, asked), expected, rtol=0, atol=1e-12)
    assert pictures.deepest(points, points) > 0.1
