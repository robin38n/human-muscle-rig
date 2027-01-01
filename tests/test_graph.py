import numpy as np
import pytest
from scipy import sparse
from scipy.sparse import csgraph

from pipeline import graph


def _random(seed, count, edges):
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, count, (2, edges))
    return rng, a[a != b], b[a != b]


def _symmetric(a, b, value, count):
    return graph.Rows.listed(np.r_[a, b], np.r_[b, a], np.r_[value, value], count)


@pytest.mark.parametrize("edges", [0, 40, 600, 3000])
def test_balls_and_spread_go_the_shortest_ways_of_scipy(monkeypatch, edges):
    rng, a, b = _random(edges, 300, edges)
    value = rng.random(len(a))
    matrix = sparse.coo_matrix((value, (a, b)), (300, 300)).tocsr()
    once = matrix.tocoo()
    rows = _symmetric(once.row, once.col, once.data, 300)
    for limit in (0.0, 0.6, np.inf):
        way = csgraph.dijkstra(matrix, directed=False, limit=limit)
        for room in (1, graph.ROOM):
            monkeypatch.setattr(graph, "ROOM", room)
            i, j, far = graph.balls(rows, limit)
            assert np.array_equal(np.stack([i, j]), np.stack(np.nonzero(np.isfinite(way))))
            assert np.array_equal(far, way[i, j])
    for sources in ([0], [5, 17, 5], rng.integers(0, 300, 30)):
        expected = csgraph.dijkstra(matrix, directed=False, indices=np.unique(sources), min_only=True)
        assert np.array_equal(graph.spread(rows, sources), expected)


@pytest.mark.parametrize("edges", [0, 40, 250, 900])
def test_parts_are_numbered_as_scipy_numbers_them(edges):
    _, a, b = _random(edges, 300, edges)
    matrix = sparse.coo_matrix((np.ones(len(a)), (a, b)), (300, 300))
    many, part = graph.parts(300, a, b)
    expected, numbered = csgraph.connected_components(matrix, directed=False)
    assert many == expected and np.array_equal(part, numbered)


def _merged_step_by_step(a, b, area, least, label):
    label, kept = label.copy(), set()
    while True:
        same = label[a] == label[b]
        many, part = graph.parts(len(label), a[same], b[same])
        size = np.bincount(part, weights=area, minlength=many)
        first = np.full(many, len(label))
        np.minimum.at(first, part, np.arange(len(label)))
        small = [p for p in np.argsort(size, kind="stable") if size[p] < least and first[p] not in kept]
        if not small:
            return label
        inside = part == small[0]
        around = np.r_[label[b[inside[a] & ~inside[b]]], label[a[inside[b] & ~inside[a]]]]
        if not len(around):
            kept.add(first[small[0]])
            continue
        values, counts = np.unique(around, return_counts=True)
        label[inside] = values[np.argmax(counts)]


@pytest.mark.parametrize("seed", range(8))
def test_small_parts_take_the_label_most_beside_them_the_smallest_first(seed):
    rng = np.random.default_rng(seed)
    wide = 14
    at = np.arange(wide * wide).reshape(wide, wide)
    a = np.r_[at[:-1].ravel(), at[:, :-1].ravel(), at[:-1, :-1].ravel()[:: seed + 1]]
    b = np.r_[at[1:].ravel(), at[:, 1:].ravel(), at[1:, 1:].ravel()[:: seed + 1]]
    keep = rng.random(len(a)) > 0.1
    a, b = a[keep], b[keep]
    label = rng.integers(0, 2 + seed % 3, wide * wide)
    area = rng.random(wide * wide) if seed % 2 else np.full(wide * wide, 0.1)
    beside = _symmetric(a, b, np.ones(len(a)), wide * wide)
    for least in (0.0, 0.25, 2.0, 9.0, 1e9):
        expected = _merged_step_by_step(a, b, area, least, label)
        assert np.array_equal(graph.merged(beside, area, least, label), expected), least


@pytest.mark.parametrize("columns", [(), (1,), (7,)])
def test_rows_times_values_are_those_of_scipy_to_the_last_bit(columns):
    rng, i, j = _random(1, 400, 5000)
    value = rng.random(len(i))
    x = rng.normal(size=(400, *columns))
    matrix = sparse.coo_matrix((value, (i, j)), (400, 400)).tocsr()
    rows = graph.Rows.summed(i, j, value, 400)
    assert np.array_equal(rows @ x, matrix @ x)
    ones = graph.Rows.summed(i, j, 1.0, 400).over_row_sums()
    plain = sparse.coo_matrix((np.ones(len(i)), (i, j)), (400, 400)).tocsr()
    share = sparse.diags(1 / np.maximum(np.asarray(plain.sum(axis=1)).ravel(), 1)) @ plain
    assert np.allclose(ones @ x, share @ x, rtol=0, atol=1e-14)


@pytest.mark.parametrize("width", [1, 3, 5])
def test_rows_and_their_transpose_keep_empty_ends_gaps_and_repeated_destinations(width):
    a = np.arange(6 * width).reshape(6, width) - 7
    b = np.arange(9 * width).reshape(9, width) + 1
    for i, j in [([], []), ([2, 2, 2, 5, 6, 6], [1, 1, 3, 2, 3, 3])]:
        rows = graph.Rows.listed(i, j, np.arange(len(i)) + 1, 9, 6)
        reference = np.zeros(rows.shape)
        np.add.at(reference, (i, j), np.arange(len(i)) + 1)
        assert rows.T is rows.T
        assert np.array_equal(rows.toarray(), reference)
        assert np.array_equal(rows @ a, reference @ a)
        assert np.array_equal(rows.T @ b, reference.T @ b)
