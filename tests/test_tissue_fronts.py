import os
import subprocess
import sys

import numpy as np
import pytest

from pipeline.tissue import cells, device, fronts
from pipeline.tissue.elements import Matrix, Vector

from .evaluated import elements, gathered, spread
from .test_tissue_cells import block


def _plain(free):
    nodes = np.repeat(np.arange(len(free))[:, None], 4, 1)
    return fronts.Unknowns(free, nodes, np.tile([1.0, 0, 0, 0], (len(free), 1)))


def _whole(count, pairs, H):
    out = np.zeros((3 * count, 3 * count))
    for own, part in zip(pairs, H):
        at = (own[:, None] * 3 + np.arange(3)).ravel()
        np.add.at(out, np.ix_(at, at), part)
    return out


def _system(shape, seed=0):
    body = block(shape, m=(0.6, 0.0, 0.8), k=5, move=0.15)
    x = body.X + 0.05 * np.random.default_rng(seed).uniform(-1, 1, body.X.shape)
    free = body.X[:, 0] > 1e-9
    K = elements(body, x)[2]
    matrix = gathered(fronts.Factor(_plain(free), body.corners), body.corners, [K, K])
    return body, free, matrix, _whole(len(x), body.corners, K)


def _values(matrix, change=None):
    values = matrix.blocks.values.numpy().copy()
    if change is not None:
        change(values)
        matrix.blocks.values.assign(device.given(values, Matrix))
    return values


def _spoil(at, by):
    def change(values):
        values[at] -= by * np.eye(3)

    return change


def _dense(matrix):
    n = len(matrix.order)
    out, column = np.zeros((3 * n, 3 * n)), np.repeat(np.arange(n), np.diff(matrix.start))
    for row, col, value in zip(matrix.rows, column, _values(matrix)):
        out[3 * row : 3 * row + 3, 3 * col : 3 * col + 3] = value
        out[3 * col : 3 * col + 3, 3 * row : 3 * row + 3] = value.T
    return out


def _own(matrix):
    return (matrix.order[:, None] * 3 + np.arange(3)).ravel()


def _loads(body, many, seed=3):
    rng = np.random.default_rng(seed)
    nodes = rng.integers(-1, len(body.X), (many, 16))
    return nodes, rng.normal(size=(many, 16, 3))


def _spread_loads(nodes, forces, count):
    out = np.zeros((len(nodes), count, 3))
    for load, own, force in zip(out, nodes, forces):
        np.add.at(load, own[own >= 0], force[own >= 0])
    return out.reshape(len(nodes), -1)


@pytest.mark.parametrize("wide", [False, True])
def test_the_factor_solves_what_a_dense_matrix_does(wide):
    body, free, matrix, whole = _system((9, 4, 3))
    at, rng = np.flatnonzero(np.repeat(free, 3)), np.random.default_rng(1)
    own = _own(matrix)
    assert np.allclose(_dense(matrix), whole[np.ix_(own, own)], atol=1e-9 * np.abs(whole).max())
    matrix.factorize()
    if wide:
        firm, slopes = rng.uniform(1, 9, 4), rng.normal(size=(4, *body.X.shape))
        matrix.widen(firm, device.given(slopes, Vector))
        whole = whole + np.einsum("k,ki,kj->ij", firm, slopes.reshape(4, -1), slopes.reshape(4, -1))
    b = rng.normal(size=body.X.shape)
    x = matrix.solve(b)
    inverse = np.linalg.inv(whole[np.ix_(at, at)])
    expected = inverse @ b.ravel()[at]
    assert np.allclose(x.ravel()[at], expected, atol=1e-9 * np.abs(expected).max()) and not x[~free].any()
    nodes, forces = _loads(body, 11)
    loads = _spread_loads(nodes, forces, len(body.X))[:, at]
    asked = loads @ inverse @ loads.T
    matrix.release()
    first = matrix.press(nodes[:4], forces[:4])
    both = matrix.press(nodes[4:], forces[4:])
    assert np.allclose(first, asked[:4, :4], atol=1e-9 * np.abs(asked).max())
    assert np.allclose(both, asked, atol=1e-9 * np.abs(asked).max())
    matrix.release()
    assert matrix.press(nodes[:2], forces[:2]).shape == (2, 2)


def test_a_matrix_that_is_not_positive_is_refused():
    _, _, matrix, _ = _system((9, 4, 3))
    _values(matrix, _spoil(matrix.start[len(matrix.order) // 2], 1e6))
    with pytest.raises(fronts.NotPositive):
        matrix.factorize()


def test_fixed_nodes_do_not_contribute_to_the_volume_pressure_correction():
    body, free, matrix, _ = _system((4, 2, 2))
    rng, found = np.random.default_rng(16), []
    wide, b = rng.normal(size=(4, *body.X.shape)), rng.normal(size=body.X.shape)
    for slopes in (wide, np.where(free[:, None], wide, 0)):
        matrix.factorize()
        matrix.widen(np.ones(4), device.given(slopes, Vector))
        found.append(matrix.solve(b))
    assert wide[:, ~free].any()
    np.testing.assert_array_equal(*found)


def test_the_factor_and_its_answers_are_the_same_to_the_last_digit_however_many_threads_there_are(monkeypatch):
    body, _, matrix, _ = _system((14, 11, 9))
    assert matrix.total > 3e8 and len(matrix.branches) > 3 and matrix.trunk > 1
    b, found = np.random.default_rng(7).normal(size=body.X.shape), []
    nodes, forces = _loads(body, 9)
    for jobs in ("1", "3", "4"):
        monkeypatch.setenv("PIPELINE_JOBS", jobs)
        matrix.factorize()
        matrix.release()
        found.append((matrix._lu.copy(), matrix.solve(b), matrix.press(nodes, forces)))
    assert all(np.array_equal(a, b) for other in found[1:] for a, b in zip(found[0], other))


def test_a_front_whose_children_all_end_in_it_is_worked_out_by_all_threads_as_by_one(monkeypatch):
    inner, middle, root = np.split(np.arange(510), [150, 210])
    sets = [np.concatenate([inner, middle])[None], np.concatenate([middle, root])[None]]
    for k in range(12):
        sets.append(np.concatenate([510 + 60 * k + np.arange(60), 10 * k + np.arange(40)])[None])
    matrix = fronts.Factor(_plain(np.ones(510 + 12 * 60, bool)), sets[0], sets[1:])
    trunk = matrix.branch[matrix.branches[-1]]
    kids = matrix.child[matrix.children[trunk] : matrix.children[trunk + 1]]
    assert len(kids) == 12 and matrix.reach[trunk + 1] > matrix.reach[trunk]
    assert all((matrix.bound[matrix.reach[k] : matrix.reach[k + 1]] < matrix.first[trunk + 1]).all() for k in kids)

    def change(values):
        values[:] = -1.0
        values[matrix.start[:-1]] = 1e4 * np.eye(3)

    _values(matrix, change)
    monkeypatch.setenv("PIPELINE_JOBS", "1")
    matrix.factorize()
    alone = matrix._lu.copy()
    monkeypatch.setenv("PIPELINE_JOBS", "6")
    for _ in range(20):
        matrix.factorize()
        assert np.array_equal(matrix._lu, alone)


def test_what_no_factor_asks_for_any_more_is_given_back():
    script = "from tests.test_tissue_fronts import _check_reuse; _check_reuse()"
    subprocess.run([sys.executable, "-c", script], env=os.environ | {"PIPELINE_JOBS": "1"}, check=True)


def _check_reuse():
    spared = fronts._kernel("spared")
    large, small = (_system(shape)[2] for shape in ((16, 7, 6), (4, 2, 2)))
    large.factorize()
    kept = spared()
    large.factorize()
    assert 0 < spared() <= kept
    for _ in range(300):
        small.factorize()
    assert spared() < kept / 4


def test_a_factor_that_ends_in_the_trunk_leaves_no_block_behind():
    lent, matrix = fronts._kernel("lent"), _system((14, 11, 9))[2]
    matrix.factorize()
    front = matrix.branch[-matrix.trunk]
    assert matrix.trunk > 1 and matrix.reach[front + 1] > matrix.reach[front] and lent() == 0
    _values(matrix, _spoil(matrix.start[matrix.first[front + 1] - 1], 1e6))
    for _ in range(3):
        with pytest.raises(fronts.NotPositive):
            matrix.factorize()
        assert lent() == 0


def test_a_share_of_one_stiffness_and_the_rest_of_another_is_added():
    body, free, *_ = _system((3, 3, 3))
    rng = np.random.default_rng(9)
    K, exact, H, sharp = (q + np.swapaxes(q, 1, 2) for q in (rng.normal(size=(n, k, k)) for n, k in (
        (len(body.corners), 24), (len(body.corners), 24), (5, 12), (5, 12))))  # fmt: skip
    pairs = rng.integers(0, len(body.X), (5, 4))
    matrix = fronts.Factor(_plain(free), body.corners, [pairs])
    for cubes, layers in ((0.0, 0.0), (0.15, 0.6), (1.0, 1.0)):
        gathered(matrix, body.corners, [exact, K], [(pairs, sharp, H)], (cubes, layers))
        whole = _whole(len(body.X), body.corners, exact + cubes * (K - exact))
        whole += _whole(len(body.X), pairs, sharp + layers * (H - sharp))
        own = _own(matrix)
        assert np.allclose(_dense(matrix), whole[np.ix_(own, own)], atol=1e-12)


@pytest.mark.parametrize("width", [2, 3, 4])
def test_pairs_of_points_act_on_the_nodes_that_carry_them(width):
    body, free, *_ = _system((3, 3, 3))
    rng = np.random.default_rng(3)
    nodes = np.array([body.corners[rng.integers(len(body.corners)), cells.KUHN[rng.integers(6)]] for _ in range(30)])
    share = rng.dirichlet(np.ones(4), 30)
    nodes[-1], share[-1], share[::4, :2] = -1, 0, 0
    pairs = rng.integers(30, size=(9, 4))
    pairs[:, width:] = pairs[:, width - 1 : width]
    A = rng.normal(size=(9, 12, 12))
    H = A @ np.swapaxes(A, 1, 2)
    H[:, 3 * width :] = H[:, :, 3 * width :] = 0
    unknowns, none = fronts.Unknowns(free, nodes, share), (body.corners[:0], np.zeros((2, 0, 24, 24)))
    matrix = gathered(fronts.Factor(unknowns, body.corners[:0], [pairs]), *none, [(pairs, H, H)])
    W = np.zeros((90, body.X.size))
    for p, (own, part) in enumerate(zip(nodes, share)):
        for node, w in zip(own, part):
            if node >= 0:
                W[3 * p : 3 * p + 3, 3 * node : 3 * node + 3] += w * np.eye(3)
    own = _own(matrix)
    whole = W.T @ _whole(30, pairs, H) @ W
    assert np.allclose(_dense(matrix), whole[np.ix_(own, own)], atol=1e-9)
    with pytest.raises(KeyError, match="outside the pattern"):
        gathered(fronts.Factor(unknowns, body.corners[:1]), *none, [(pairs, H, H)])


def test_every_block_outside_the_pattern_is_reported():
    unknowns = _plain(np.ones(3, bool))
    matrix = fronts.Factor(unknowns, np.array([[0, 1], [1, 2]]))
    pairs, H = np.array([[0, 2, 2, 2]]), np.zeros((1, 12, 12))
    H[0, :3, 3:6], H[0, 3:6, :3] = 1.0, 1.0
    with pytest.raises(KeyError, match="1 blocks"):
        gathered(matrix, np.zeros((0, 8), int), np.zeros((2, 0, 24, 24)), [(pairs, H, H)])


def test_a_cube_whose_corners_are_one_node_adds_all_its_blocks_there():
    free = np.array([True, False, True, True])
    corners = np.array([[0] * 8, [1] * 8, [3, 0, 3, 2, 1, 0, 3, 1]])
    matrix, rng = fronts.Factor(_plain(free), corners), np.random.default_rng(180)
    for _ in range(2):
        K = rng.normal(size=(3, 24, 24))
        K = K + np.swapaxes(K, 1, 2)
        own = _own(gathered(matrix, corners, [K, K]))
        assert np.allclose(_dense(matrix), _whole(4, corners, K)[np.ix_(own, own)], atol=1e-12)


@pytest.mark.parametrize("low", [False, True])
def test_the_pattern_holds_every_two_that_meet_and_no_others(low):
    rng = np.random.default_rng(5)
    sets = [rng.integers(-1, 50, (30, 4)), rng.integers(-1, 50, (9, 7))]
    begin, rows = fronts.beside(50, *_plain(np.ones(50, bool)).members(sets[0], sets[1:]), low)
    beside = {(i, int(j)) for i in range(50) for j in rows[begin[i] : begin[i + 1]]}
    pairs = {(int(a), int(b)) for own in sets for row in own for a in row for b in row if a >= 0 <= b}
    assert beside == {(a, b) for a, b in pairs | {(i, i) for i in range(50)} if b >= a or not low}


def test_the_order_takes_every_node_once_and_little_work():
    for shape in ((24, 2, 2), (12, 9, 2), (7, 6, 6)):
        body, free, matrix, _ = _system(shape)
        assert np.array_equal(np.sort(np.concatenate(matrix.fronts)), np.arange(free.sum()))
        rows = np.array_split(np.arange(free.sum()), len(matrix.fronts))
        row_by_row = fronts.Factor(_plain(free), body.corners, order=rows)
        assert matrix.total <= row_by_row.total
    assert matrix.total < 0.8 * row_by_row.total


def test_retry_starts_with_the_branch_that_failed_and_keeps_the_same_solution():
    body, _, matrix, _ = _system((12, 8, 6))
    b = np.random.default_rng(42).normal(size=body.X.shape)
    matrix.factorize()
    expected, before = matrix.solve(b), _values(matrix)
    last = matrix.branches[-2]
    slot = matrix.start[matrix.first[matrix.branch[last]]]
    _values(matrix, _spoil(slot, 1e6))
    for _ in range(2):
        with pytest.raises(fronts.NotPositive):
            matrix.factorize()
        branch, branches = matrix._retry
        assert np.array_equal(branch[: branches[1]], matrix.branch[last : matrix.branches[-1]])
    _values(matrix, lambda values: np.copyto(values, before))
    matrix.factorize()
    assert np.array_equal(expected, matrix.solve(b))


def test_a_blas_caller_puts_the_thread_count_back_after_failure(monkeypatch):
    from types import SimpleNamespace

    threads = [3]
    fake = SimpleNamespace(get=lambda: threads[-1], put=threads.append)
    monkeypatch.setattr(fronts.blas, "provider", lambda: fake)
    with pytest.raises(ArithmeticError), fronts.blas.undivided():
        assert threads[-1] == 1
        raise ArithmeticError
    assert threads == [3, 1, 3]


def test_a_stiffness_times_a_move_is_the_same_as_its_blocks():
    body, *_ = _system((3, 2, 2))
    rng = np.random.default_rng(1)
    K, d = rng.normal(size=(len(body.corners), 24, 24)), rng.normal(size=body.X.shape)
    K = K + np.swapaxes(K, 1, 2)
    expected = (_whole(len(body.X), body.corners, K) @ d.ravel()).reshape(-1, 3)
    assert np.allclose(spread(body.corners, K, d), expected, atol=1e-12)
