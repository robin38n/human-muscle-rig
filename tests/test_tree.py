import numpy as np
import pytest
from scipy.spatial import cKDTree

from pipeline import shade, tree

from .shapes import blender_tree, sphere, with_blender


def _by_hand(points, asked, k, reach):
    squared = ((asked[:, None] - points[None]) ** 2).sum(axis=2)
    order = np.argsort(squared, axis=1, kind="stable")[:, :k]
    found = np.take_along_axis(squared, order, axis=1)
    order = np.pad(order, ((0, 0), (0, k - order.shape[1])), constant_values=len(points))
    found = np.pad(found, ((0, 0), (0, k - found.shape[1])), constant_values=np.inf)
    order[found >= reach**2], found[found >= reach**2] = len(points), np.inf
    shape = (len(asked), k) if k > 1 else len(asked)
    return np.sqrt(found).reshape(shape), order.reshape(shape)


def _lattice(seed, count, width=3):
    rng = np.random.default_rng(seed)
    points = rng.integers(0, 6, (count, width)) * 0.25
    asked = np.concatenate([rng.integers(-2, 14, (150, width)) * 0.125, rng.random((150, width)) * 2 - 0.25])
    return points, asked


@pytest.mark.parametrize("count", [0, 1, 8, 9, 100, 1000])
@pytest.mark.parametrize("width", [2, 3])
def test_the_nearest_points_are_those_by_hand_and_the_lowest_of_those_equally_near(count, width):
    points, asked = _lattice(count, count, width)
    found = tree.Tree(points)
    for k in (1, 2, 13):
        for reach in (0.125, 0.25, 0.4, np.inf):
            for expected, got in zip(_by_hand(points, asked, k, reach), found.query(asked, k, reach), strict=True):
                assert np.array_equal(expected, got), (k, reach)


@pytest.mark.parametrize("count", [0, 1, 8, 9, 100, 1000])
def test_sampling_returns_the_original_coordinates_without_keeping_the_input(count):
    points, asked = _lattice(count, count)
    original = points.copy()
    samples = tree.Tree(points)
    points[:] = -1
    for reach in (0.125, 0.25, 0.4, np.inf):
        expected, which = _by_hand(original, asked, 1, reach)
        distance, at = samples.sampled(asked.reshape(3, -1, 3), reach)
        assert np.array_equal(distance.ravel(), expected)
        expected_at = np.vstack([original, np.full(3, np.nan)])[which]
        assert np.array_equal(at.reshape(-1, 3), expected_at, equal_nan=True)


def test_distances_are_those_of_scipy_and_the_points_where_none_is_as_near():
    rng = np.random.default_rng(3)
    points, asked = rng.random((5000, 3)), rng.random((4000, 3)) * 1.2 - 0.1
    for k in (1, 16):
        for reach in (0.05, np.inf):
            expected, index = cKDTree(points).query(asked, k=k, distance_upper_bound=reach)
            distance, found = tree.Tree(points).query(asked, k, reach)
            assert np.array_equal(found, index) and np.allclose(distance, expected, rtol=1e-15, atol=0)


def test_the_answers_do_not_depend_on_what_was_asked_before():
    points, asked = _lattice(5, 400)
    found = tree.Tree(points)
    whole = found.query(asked)
    order = np.random.default_rng(0).permutation(len(asked))
    for expected, got in zip(whole, found.query(asked[order]), strict=True):
        assert np.array_equal(expected[order], got)
    assert np.array_equal(np.stack([found.query(one)[1] for one in asked]), whole[1])


@pytest.mark.parametrize("count", [0, 1, 9, 300])
def test_all_within_a_reach_and_all_pairs_are_those_by_hand_in_their_order(count):
    points, asked = _lattice(count, count)
    for reach in (0.0, 0.25, 0.5, 9.0):
        near = ((asked[:, None] - points[None]) ** 2).sum(axis=2) <= reach**2
        first, found = tree.Tree(points).within(asked, reach)
        assert np.array_equal(first, np.concatenate([[0], np.cumsum(near.sum(axis=1))]))
        assert np.array_equal(found, np.nonzero(near)[1])
        own = np.triu(((points[:, None] - points[None]) ** 2).sum(axis=2) <= reach**2, 1)
        assert np.array_equal(tree.pairs(points, reach), np.argwhere(own))


def test_the_order_of_a_tree_holds_every_point_once_and_neighbours_together():
    points = np.random.default_rng(1).random((3000, 3))
    order = tree.Tree(points).order()
    assert np.array_equal(np.sort(order), np.arange(len(points)))
    apart = np.linalg.norm(np.diff(points[order], axis=0), axis=1)
    assert np.median(apart) < 0.1


def test_points_that_are_not_finite_are_refused():
    points = np.zeros((20, 3))
    points[7, 1] = np.nan
    with pytest.raises(ValueError, match="must be finite"):
        tree.Tree(points)
    with pytest.raises(ValueError, match="must be finite"):
        tree.Tree(np.zeros((20, 3))).query(points)


def _struck_by_every_face(V, F, starts, ways, reach):
    ways = ways / np.linalg.norm(ways, axis=1, keepdims=True)
    a, b, c = V[F].transpose(1, 0, 2)
    e1, e2 = b - a, c - a
    out = np.full(len(starts), np.inf)
    for n, (start, way) in enumerate(zip(starts, ways, strict=True)):
        p, t = np.cross(way, e2), start - a
        q, whole = np.cross(t, e1), (e1 * p).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v, along = (t * p).sum(axis=1) / whole, (q @ way) / whole, (e2 * q).sum(axis=1) / whole
        met = (u >= -1e-12) & (v >= -1e-12) & (u + v <= 1 + 1e-12) & (along >= 0) & (along < reach)
        out[n] = along[met].min(initial=np.inf)
    return out


@pytest.mark.parametrize("reach", [0.05, 0.4, 3.0])
def test_a_ray_is_struck_by_the_nearest_face_of_all_within_the_reach(reach):
    rng = np.random.default_rng(2)
    V = (rng.random((700, 1, 3)) + 0.15 * rng.standard_normal((700, 3, 3))).reshape(-1, 3)
    F = np.arange(len(V)).reshape(-1, 3)
    starts, ways = rng.random((500, 3)) * 1.4 - 0.2, rng.standard_normal((500, 3))
    ways[:60] = np.eye(3)[rng.integers(0, 3, 60)] * rng.choice([-1.0, 1.0], (60, 1))
    expected = _struck_by_every_face(V, F, starts, ways, reach)
    got = tree.Surface(V, F).struck(starts, ways, reach)
    assert np.array_equal(np.isfinite(got), np.isfinite(expected)) and np.isfinite(got).any()
    assert np.allclose(got[np.isfinite(got)], expected[np.isfinite(got)], rtol=1e-9, atol=1e-12)


def test_no_ray_slips_between_the_faces_of_a_closed_surface():
    V, F = sphere(0.1)
    through = np.concatenate([V, (V[F] + V[np.roll(F, 1, axis=1)]).reshape(-1, 3) / 2])
    met = tree.Surface(V, F).struck(np.zeros_like(through), through, 1.0)
    assert np.isfinite(met).all()


def _off_face(a, b, c, p):
    ways = np.stack([b - a, c - a])
    share = np.linalg.lstsq(ways.T, p - a, rcond=None)[0]
    if (share >= 0).all() and share.sum() <= 1:
        return np.linalg.norm(p - a - share @ ways)
    best = np.inf
    for u, v in ((a, b), (b, c), (c, a)):
        along = np.clip(np.dot(p - u, v - u) / np.dot(v - u, v - u), 0, 1)
        best = min(best, np.linalg.norm(p - u - along * (v - u)))
    return best


def test_the_nearest_place_is_on_the_nearest_face_of_all_and_the_lowest_of_those_equally_near():
    rng = np.random.default_rng(4)
    V, F = sphere(0.1)
    asked = np.concatenate([rng.random((150, 3)) * 0.3 - 0.15, 1.2 * V[::5], 0.8 * V[::5]])
    place, face, distance, height = tree.Surface(V, F).nearest(asked)
    for n, p in enumerate(asked):
        off = np.array([_off_face(*V[f], p) for f in F])
        assert distance[n] == pytest.approx(off.min(), abs=1e-12)
        assert face[n] == np.flatnonzero(off <= off.min() + 1e-12)[0]
    assert np.allclose(np.linalg.norm(asked - place, axis=1), distance, rtol=0, atol=1e-15)
    radius = np.linalg.norm(asked, axis=1)
    off_the_skin = (radius > 0.1) | (radius < 0.095)
    assert np.array_equal(height[off_the_skin] > 0, radius[off_the_skin] > 0.1)
    assert (np.abs(height) <= distance + 1e-12).all()


def test_outside_a_sharp_edge_is_outside_whichever_face_comes_first():
    V = np.array([[0.0, 0, 0], [0, 0, 1], [1, 0.05, 0], [1, -0.05, 0]])
    F = np.array([[0, 1, 2], [1, 0, 3]])
    asked = np.array([[-0.02, 0.01, 0.3], [-0.02, -0.01, 0.3], [-0.3, 0.002, 0.3]])
    for faces in (F, F[::-1]):
        _, face, _, height = tree.Surface(V, faces).nearest(asked)
        assert (face == 0).all() and (height > 0).all()


def test_the_places_do_not_depend_on_what_was_asked_before():
    V, F = sphere(0.1)
    asked = np.random.default_rng(5).random((300, 3)) * 0.3 - 0.15
    surface = tree.Surface(V, F)
    order = np.random.default_rng(0).permutation(len(asked))
    for whole, shuffled in zip(surface.nearest(asked), surface.nearest(asked[order]), strict=True):
        assert np.array_equal(whole[order], shuffled)


@pytest.mark.parametrize("reach", [0.4, 3.0])
def test_the_face_a_ray_strikes_is_the_nearest_of_all(reach):
    rng = np.random.default_rng(6)
    V = (rng.random((200, 1, 3)) + 0.15 * rng.standard_normal((200, 3, 3))).reshape(-1, 3)
    F = np.arange(len(V)).reshape(-1, 3)
    starts, ways = rng.random((200, 3)) * 1.4 - 0.2, rng.standard_normal((200, 3))
    surface = tree.Surface(V, F)
    along, face = surface.struck_which(starts, ways, reach)
    assert np.array_equal(along, surface.struck(starts, ways, reach))
    met = np.isfinite(along)
    assert met.any()
    for n in np.flatnonzero(met):
        alone = _struck_by_every_face(V, F[[face[n]]], starts[[n]], ways[[n]], reach)
        assert alone[0] == pytest.approx(along[n], rel=1e-9)


def test_the_normal_of_a_face_of_a_sphere_points_out_of_it():
    V, F = sphere(0.1)
    surface = tree.Surface(V, F)
    middles = V[F].mean(axis=1)
    assert (np.einsum("ij,ij->i", surface.normals(np.arange(len(F))), middles) > 0).all()


class _Blender:
    def __init__(self, V, F):
        self.tree = blender_tree(V, F)

    def struck(self, starts, ways, reach):
        met = (self.tree.ray_cast(o, way, reach)[3] for o, way in zip(starts.tolist(), ways.tolist(), strict=True))
        return np.array([np.inf if distance is None else distance for distance in met])


@with_blender
def test_what_lies_about_a_point_shades_it_as_blender_finds_it():
    V, F = sphere(0.02)
    points, normals = V * 0.6, -V / np.linalg.norm(V, axis=1, keepdims=True)
    expected = shade.among(points, normals, _Blender(V, F))
    got = shade.among(points, normals, tree.Surface(V, F))
    assert expected.min() < 0.9
    assert np.allclose(got, expected, rtol=0, atol=1e-5)
