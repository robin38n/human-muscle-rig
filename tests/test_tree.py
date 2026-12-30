import numpy as np
import pytest
from scipy.spatial import cKDTree

from pipeline import tree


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
