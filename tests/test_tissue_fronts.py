import os
import subprocess
import sys

import numpy as np
import pytest

from pipeline.tissue import cells, fronts

from .test_tissue_cells import block


def _system(shape, seed=0):
    body = block(shape, m=(0.6, 0.0, 0.8), k=5, move=0.15)
    x = body.X + 0.05 * np.random.default_rng(seed).uniform(-1, 1, body.X.shape)
    free = body.X[:, 0] > 1e-9
    K = cells.evaluate(body, x)[2]
    matrix = fronts.Matrix(free, [body.corners])
    matrix.add_cells(body.corners, K)
    whole = np.zeros((body.X.size, body.X.size))
    for own, part in zip(body.corners, K):
        at = (own[:, None] * 3 + np.arange(3)).ravel()
        whole[np.ix_(at, at)] += part
    return body, free, matrix, whole


@pytest.mark.parametrize("compiled", [True, False])
def test_the_factor_solves_what_a_dense_matrix_does(compiled, monkeypatch):
    if not compiled:
        monkeypatch.setattr(fronts, "_kernel", lambda name: None)
    elif fronts._kernel("factorize") is None:
        pytest.skip("needs Rust")
    body, free, matrix, whole = _system((9, 4, 3))
    at = np.flatnonzero(np.repeat(free, 3))
    own = (matrix.order[:, None] * 3 + np.arange(3)).ravel()
    assert np.allclose(matrix.whole().toarray(), whole[np.ix_(own, own)], atol=1e-9 * np.abs(whole).max())
    b = np.random.default_rng(1).normal(size=body.X.shape)
    matrix.factorize()
    x = matrix.solve(b)
    expected = np.linalg.solve(whole[np.ix_(at, at)], b.ravel()[at])
    assert np.allclose(x.ravel()[at], expected, atol=1e-9 * np.abs(expected).max()) and not x[~free].any()
    many = np.random.default_rng(2).normal(size=(11, *body.X.shape))
    many[3:] *= np.random.default_rng(4).random((8, len(body.X), 1)) < 0.05
    alone = np.stack([matrix.solve(one) for one in many])
    assert np.allclose(matrix.solve_all(many), alone, atol=1e-12 * np.abs(alone).max())
    asked = many[:5].reshape(5, -1) @ alone.reshape(11, -1).T
    assert np.allclose(matrix.across(matrix.half(many[:5]), matrix.half(many)), asked, atol=1e-9 * np.abs(asked).max())
    matrix.values[matrix.start[len(matrix.order) // 2]] -= 1e6 * np.eye(3)
    with pytest.raises(fronts.NotPositive):
        matrix.factorize()


@pytest.mark.parametrize("compiled", [True, False])
def test_fixed_nodes_do_not_contribute_to_the_volume_pressure_correction(compiled, monkeypatch):
    if not compiled:
        monkeypatch.setattr(fronts, "_kernel", lambda name: None)
    body, free, matrix, _ = _system((4, 2, 2))
    matrix.factorize()
    rng = np.random.default_rng(16)
    wide = rng.normal(size=(4, *body.X.shape))
    force = matrix.half(rng.normal(size=(1, *body.X.shape)))

    def corrected(values):
        half = matrix.half(values)
        small = np.linalg.inv(np.eye(len(values)) + matrix.across(half, half))
        return matrix.back(force - np.tensordot(matrix.across(force, half) @ small, half, 1))

    assert wide[:, ~free].any()
    np.testing.assert_array_equal(corrected(wide), corrected(np.where(free[:, None], wide, 0)))


@pytest.mark.parametrize("compiled", [True, False])
def test_the_half_ways_add_up_and_lead_on_to_the_answer(compiled, monkeypatch):
    if not compiled:
        monkeypatch.setattr(fronts, "_kernel", lambda name: None)
    body, _, matrix, _ = _system((9, 4, 3))
    matrix.factorize()
    b = np.random.default_rng(6).normal(size=(3, *body.X.shape))
    expected = matrix.solve_all(b[:1] - 2 * b[1:2] + b[2:])
    first, second, third = (matrix.half(one[None]) for one in b)
    kept = first.copy()
    assert np.allclose(matrix.back(first - 2 * second + third), expected, atol=1e-12 * np.abs(expected).max())
    assert np.array_equal(first, kept)


def test_the_factor_and_its_answers_are_the_same_to_the_last_digit_however_many_threads_there_are(monkeypatch):
    if fronts._kernel("factorize") is None:
        pytest.skip("needs Rust")
    body, _, matrix, _ = _system((14, 11, 9))
    assert matrix.total > 10 * fronts.ALONE and len(matrix.branches) > 3 and matrix.trunk > 1
    b, found = np.random.default_rng(7).normal(size=(9, *body.X.shape)), []
    b[4:] *= np.random.default_rng(8).random((5, len(body.X), 1)) < 0.01
    for jobs in ("1", "3", "4"):
        monkeypatch.setenv("PIPELINE_JOBS", jobs)
        matrix.factorize()
        found.append((matrix._lu.copy(), matrix.solve_all(b[:1]), matrix.solve_all(b), matrix.half(b)))
    assert all(np.array_equal(a, b) for other in found[1:] for a, b in zip(found[0], other))


def test_a_front_whose_children_all_end_in_it_is_worked_out_by_all_threads_as_by_one(monkeypatch):
    if fronts._kernel("factorize") is None:
        pytest.skip("needs Rust")
    inner, middle, root = np.split(np.arange(510), [150, 210])
    sets = [np.concatenate([inner, middle])[None], np.concatenate([middle, root])[None]]
    for k in range(12):
        sets.append(np.concatenate([510 + 60 * k + np.arange(60), 10 * k + np.arange(40)])[None])
    matrix = fronts.Matrix(np.ones(510 + 12 * 60, bool), sets)
    trunk = matrix.branch[matrix.branches[-1]]
    kids = matrix.child[matrix.children[trunk] : matrix.children[trunk + 1]]
    assert len(kids) == 12 and matrix.reach[trunk + 1] > matrix.reach[trunk]
    assert all((matrix.bound[matrix.reach[k] : matrix.reach[k + 1]] < matrix.first[trunk + 1]).all() for k in kids)
    matrix.values[:] = -1.0
    matrix.values[matrix.start[:-1]] = 1e4 * np.eye(3)
    monkeypatch.setenv("PIPELINE_JOBS", "1")
    matrix.factorize()
    alone = matrix._lu.copy()
    monkeypatch.setenv("PIPELINE_JOBS", "6")
    for _ in range(20):
        matrix.factorize()
        assert np.array_equal(matrix._lu, alone)


def test_what_no_factor_asks_for_any_more_is_given_back():
    if fronts._kernel("spared") is None:
        pytest.skip("needs Rust")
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
    if (lent := fronts._kernel("lent")) is None:
        pytest.skip("needs Rust")
    matrix = _system((14, 11, 9))[2]
    matrix.factorize()
    front = matrix.branch[-matrix.trunk]
    assert matrix.trunk > 1 and matrix.reach[front + 1] > matrix.reach[front] and lent() == 0
    matrix.values[matrix.start[matrix.first[front + 1] - 1]] -= 1e6 * np.eye(3)
    for _ in range(3):
        with pytest.raises(fronts.NotPositive):
            matrix.factorize()
        assert lent() == 0


@pytest.mark.parametrize("compiled", [True, False])
def test_a_share_of_one_stiffness_and_the_rest_of_another_is_added(compiled, monkeypatch):
    if not compiled:
        monkeypatch.setattr(fronts, "_kernel", lambda name: None)
    body, free, matrix, _ = _system((3, 3, 3))
    rng = np.random.default_rng(9)
    K, exact, H, sharp = (q + np.swapaxes(q, 1, 2) for q in (rng.normal(size=(n, k, k)) for n, k in (
        (len(body.corners), 24), (len(body.corners), 24), (5, 12), (5, 12))))  # fmt: skip
    pairs, nodes = rng.integers(0, len(body.X), (5, 4)), np.repeat(np.arange(len(body.X))[:, None], 4, 1)
    shares, found = np.tile([1.0, 0, 0, 0], (len(body.X), 1)), []
    for at_once in (True, False):
        own = fronts.Matrix(free, [body.corners, pairs])
        if at_once:
            own.add_cells(body.corners, K, exact, 0.15)
            own.add_pairs(pairs, H, nodes, shares, sharp, 0.15)
        else:
            own.add_cells(body.corners, exact + 0.15 * (K - exact))
            own.add_pairs(pairs, sharp + 0.15 * (H - sharp), nodes, shares)
        found.append(own.values)
    assert np.allclose(*found, atol=1e-13 * np.abs(found[0]).max())


def test_cells_reuse_the_pattern_when_only_the_stiffness_changes():
    corners = np.arange(1, 281).reshape(-1, 7)
    corners = np.column_stack((np.zeros(len(corners), np.int64), corners))
    free = np.arange(281) < 280
    order = [np.arange(free.sum())]
    matrix = fronts.Matrix(free, [corners], order)
    rng = np.random.default_rng(59)
    for share in (1.0, 0.15):
        for _ in range(2):
            K, exact = rng.normal(size=(2, len(corners), 24, 24))
            fresh = fronts.Matrix(free, [corners], order)
            fresh.add_cells(corners, K, exact, share)
            matrix.clear()
            matrix.add_cells(corners, K, exact, share)
            assert matrix.values.tobytes() == fresh.values.tobytes()
        corners[:] = corners[::-1]
    corners[0, 1] = 9
    with pytest.raises(KeyError, match="outside the pattern"):
        matrix.add_cells(corners, K)


def test_pairs_of_points_act_on_the_nodes_that_carry_them():
    body, free, matrix, _ = _system((3, 3, 3))
    rng = np.random.default_rng(3)
    nodes = np.array([body.corners[rng.integers(len(body.corners)), cells.KUHN[rng.integers(6)]] for _ in range(30)])
    share = rng.dirichlet(np.ones(4), 30)
    nodes[-1], share[-1] = -1, 0
    pairs = rng.permutation(30)[:28].reshape(7, 4)
    A = rng.normal(size=(7, 12, 12))
    H = A @ np.swapaxes(A, 1, 2)
    matrix = fronts.Matrix(free, [nodes[pairs].reshape(7, 16)])
    matrix.add_pairs(pairs, H, nodes, share)
    W = np.zeros((90, body.X.size))
    for p, (own, part) in enumerate(zip(nodes, share)):
        for node, w in zip(own, part):
            if node >= 0:
                W[3 * p : 3 * p + 3, 3 * node : 3 * node + 3] += w * np.eye(3)
    whole = np.zeros((90, 90))
    for pair, h in zip(pairs, H):
        at = (pair[:, None] * 3 + np.arange(3)).ravel()
        whole[np.ix_(at, at)] += h
    own = (matrix.order[:, None] * 3 + np.arange(3)).ravel()
    assert np.allclose(matrix.whole().toarray(), (W.T @ whole @ W)[np.ix_(own, own)], atol=1e-9)
    with pytest.raises(KeyError, match="outside the pattern"):
        fronts.Matrix(free, [body.corners[:1]]).add_pairs(pairs, H, nodes, share)


@pytest.mark.parametrize("low", [False, True])
def test_the_pattern_and_what_the_fronts_reach_are_the_same_compiled_and_by_hand(low, monkeypatch):
    if fronts._kernel("beside") is None:
        pytest.skip("needs Rust")
    rng = np.random.default_rng(5)
    sets = [rng.integers(-1, 50, (30, 4)), rng.integers(-1, 50, (9, 7))]
    body, _, matrix, _ = _system((7, 4, 3))
    names, of_it = ("start", "rows", "reach", "bound", "children", "child", "panel"), matrix.fronts
    compiled = fronts.beside(50, sets, low), [getattr(matrix, name) for name in names]
    monkeypatch.setattr(fronts, "_kernel", lambda name: None)
    by_hand = fronts.beside(50, sets, low)
    assert all(np.array_equal(a, b) for a, b in zip(compiled[0], by_hand))
    beside = {(i, int(j)) for i in range(50) for j in by_hand[1][by_hand[0][i] : by_hand[0][i + 1]]}
    pairs = {(int(a), int(b)) for own in sets for row in own for a in row for b in row if a >= 0 <= b}
    assert beside == {(a, b) for a, b in pairs | {(i, i) for i in range(50)} if b >= a or not low}
    again = fronts.Matrix(body.X[:, 0] > 1e-9, [body.corners], of_it)
    assert all(np.array_equal(a, getattr(again, name)) for a, name in zip(compiled[1], names))


def test_the_order_takes_every_node_once_and_little_work():
    if fronts._kernel("ordered") is None:
        pytest.skip("needs Rust")
    for shape in ((24, 2, 2), (12, 9, 2), (7, 6, 6)):
        body, free, matrix, _ = _system(shape)
        assert np.array_equal(np.sort(np.concatenate(matrix.fronts)), np.arange(free.sum()))
        row_by_row = fronts.Matrix(free, [body.corners], np.array_split(np.arange(free.sum()), len(matrix.fronts)))
        assert matrix.work.sum() <= row_by_row.work.sum()
    assert matrix.work.sum() < 0.8 * row_by_row.work.sum()


def test_gathering_for_the_factor_keeps_the_inputs_and_the_order_of_every_force():
    if fronts._kernel("factorize") is None:
        pytest.skip("needs Rust")
    body, _, matrix, _ = _system((4, 2, 2))
    matrix.factorize()
    b = np.random.default_rng(8).normal(size=(7, *body.X.shape)).astype(np.float32)
    before = b.copy()
    for forces in (b, b[::-2], b[:1], b[:0]):
        ordered = np.ascontiguousarray(forces[:, matrix.order], np.float64)
        assert np.array_equal(matrix.half(forces), matrix._substituted(ordered, 1))
    assert np.array_equal(b, before)


@pytest.mark.parametrize("compiled", [True, False])
def test_adding_contacts_in_one_pass_keeps_each_pair_in_order(compiled, monkeypatch):
    if not compiled:
        monkeypatch.setattr(fronts, "_kernel", lambda name: None)
    elif fronts._kernel("gather") is None:
        pytest.skip("needs Rust")
    rng = np.random.default_rng(42)
    nodes = rng.integers(10, size=(12, 4))
    nodes[-1] = -1
    shares = rng.dirichlet(np.ones(4), len(nodes))
    shares[-1] = 0
    contacts = [(rng.integers(len(nodes), size=(n, 4)), rng.normal(size=(n, 12, 12))) for n in (6, 0, 3)]
    sharp = [rng.normal(size=H.shape) for _, H in contacts]
    sets = [nodes[pairs].reshape(len(pairs), 16) for pairs, _ in contacts]
    matrix = fronts.Matrix(np.arange(10) > 0, sets)
    for (pairs, H), exact in zip(contacts, sharp):
        matrix.add_pairs(pairs, H, nodes, shares, exact, 0.15)
    expected = matrix.values.copy()
    matrix.clear()
    matrix.add_contacts(contacts, nodes, shares, sharp, 0.15)
    assert np.array_equal(matrix.values, expected)


@pytest.mark.parametrize("width", [2, 3, 4])
@pytest.mark.parametrize("mix", [0.0, 0.35, 1.0])
def test_gathering_by_column_preserves_repeated_vertices_and_the_order_of_addition(width, mix):
    if fronts._kernel("gather") is None:
        pytest.skip("needs Rust")
    rng = np.random.default_rng(16)
    nodes = rng.integers(13, size=(11, 4))
    shares = rng.dirichlet(np.ones(4), len(nodes))
    shares[::2, :2] = 0
    pairs = rng.integers(len(nodes), size=(9, 4))
    pairs[:, width:] = pairs[:, width - 1 : width]
    matrix = fronts.Matrix(np.arange(13) % 3 != 0, [nodes[pairs].reshape(len(pairs), 16)])
    at = matrix.place[nodes]
    K, E = rng.normal(size=(2, len(pairs), 12, 12))
    for H in K, E:
        H[:, 3 * width :] = H[:, :, 3 * width :] = 0
    for exact in K, E, E.copy():
        if exact is not K and exact is not E:
            exact[0, -1, 0] = 3.0
            exact[1, 0, -1] = -2.0
        matrix.clear()
        expected = np.zeros_like(matrix.values)
        H = K if mix == 1 else exact + mix * (K - exact)
        for k, pair in enumerate(pairs):
            where = at[pair].ravel()
            weights = shares[pair].ravel()
            for n, col in enumerate(where):
                for m, row in enumerate(where):
                    if col < 0 or row < col or weights[n] * weights[m] == 0:
                        continue
                    lo, hi = matrix.start[col : col + 2]
                    (slot,) = np.flatnonzero(matrix.rows[lo:hi] == row)
                    i, j = 3 * (m // 4), 3 * (n // 4)
                    expected[lo + slot] += weights[n] * weights[m] * H[k, i : i + 3, j : j + 3]
        matrix.add_pairs(pairs, K, nodes, shares, exact, mix)
        assert np.array_equal(matrix.values, expected)


def test_padded_contacts_still_report_every_block_outside_the_pattern():
    if fronts._kernel("gather") is None:
        pytest.skip("needs Rust")
    matrix = fronts.Matrix(np.ones(3, bool), [np.array([[0, 1], [1, 2]])])
    nodes = np.repeat(np.arange(3)[:, None], 4, axis=1)
    shares = np.zeros((3, 4))
    shares[:, 0] = 1.0
    with pytest.raises(KeyError, match="3 blocks"):
        matrix.add_pairs(np.array([[0, 2, 2, 2]]), np.zeros((1, 12, 12)), nodes, shares)


def test_retry_starts_with_the_branch_that_failed_and_keeps_the_same_solution():
    if fronts._kernel("factorize") is None:
        pytest.skip("needs Rust")
    body, _, matrix, _ = _system((12, 8, 6))
    b = np.random.default_rng(42).normal(size=body.X.shape)
    matrix.factorize()
    expected = matrix.solve(b)
    last = matrix.branches[-2]
    first = matrix.first[matrix.branch[last]]
    slot = matrix.start[first]
    old = matrix.values[slot].copy()
    matrix.values[slot] = -np.eye(3)
    for _ in range(2):
        with pytest.raises(fronts.NotPositive):
            matrix.factorize()
        branch, branches = matrix._retry
        assert np.array_equal(branch[: branches[1]], matrix.branch[last : matrix.branches[-1]])
    matrix.values[slot] = old
    matrix.factorize()
    assert np.array_equal(expected, matrix.solve(b))


def test_a_solver_without_a_native_blas_still_solves_the_same_block_system(monkeypatch):
    body, free, matrix, whole = _system((3, 2, 1))
    monkeypatch.setattr(fronts.blas, "provider", lambda: None)
    matrix.factorize()
    right = np.random.default_rng(0).normal(size=(2, *body.X.shape))
    found = matrix.solve_all(right)
    held = np.repeat(free, 3)
    assert np.array_equal(found[:, ~free], np.zeros_like(found[:, ~free]))
    for load, x in zip(right, found):
        np.testing.assert_allclose((whole @ x.ravel())[held], load.ravel()[held], rtol=2e-9, atol=2e-9)


def test_a_blas_caller_puts_the_thread_count_back_after_failure(monkeypatch):
    from types import SimpleNamespace

    threads = [3]
    fake = SimpleNamespace(get=lambda: threads[-1], put=threads.append)
    monkeypatch.setattr(fronts.blas, "provider", lambda: fake)
    with pytest.raises(ArithmeticError), fronts.blas.undivided():
        assert threads[-1] == 1
        raise ArithmeticError
    assert threads == [3, 1, 3]


def test_all_64_blocks_of_a_cell_can_share_one_slot_in_their_original_order():
    if fronts._kernel("gather") is None:
        pytest.skip("needs Rust")
    free = np.array([True, False, True, True])
    corners = np.array([[0] * 8, [1] * 8, [3, 0, 3, 2, 1, 0, 3, 1]], dtype=np.int64)
    matrix = fronts.Matrix(free, [corners])
    for _ in range(2):
        matrix.add_cells(corners[:0], np.empty((0, 24, 24)))
        assert not matrix.values.any()
    rng = np.random.default_rng(180)
    for _ in range(2):
        K = rng.normal(size=(len(corners), 24, 24))
        want = np.zeros_like(matrix.values)
        for nodes, blocks in zip(matrix.place[corners], K.reshape(-1, 8, 3, 8, 3)):
            for b, column in enumerate(nodes):
                for a, row in enumerate(nodes):
                    if row >= column >= 0:
                        first, end = matrix.start[column : column + 2]
                        at = np.searchsorted(matrix.rows[first:end], row)
                        want[first + at] += blocks[a, :, b]
        matrix.clear()
        matrix.add_cells(corners, K)
        assert np.array_equal(matrix.values, want)
