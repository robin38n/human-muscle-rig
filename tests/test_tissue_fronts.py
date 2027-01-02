import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from pipeline.tissue import card, cells, device, fronts
from pipeline.tissue.elements import Matrix, Vector

from .evaluated import elements, gathered, spread
from .test_tissue_cells import block


@pytest.fixture(params=["cpu", "cuda:0"])
def factor(request):
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("no graphics card")
    with device.on(request.param):
        yield fronts.Factor if request.param == "cpu" else card.Factor


@pytest.fixture(autouse=True)
def processor():
    with device.on("cpu"):
        yield


def _factor(unknowns, cubes, pairs=(), order=None, kind=fronts.Factor):
    return kind(fronts.Pattern(unknowns, cubes, pairs, kind.TOGETHER, order))


def _plain(free):
    nodes = np.repeat(np.arange(len(free))[:, None], 4, 1)
    return fronts.Unknowns(free, nodes, np.tile([1.0, 0, 0, 0], (len(free), 1)))


def _whole(count, pairs, H):
    out = np.zeros((3 * count, 3 * count))
    for own, part in zip(pairs, H):
        at = (own[:, None] * 3 + np.arange(3)).ravel()
        np.add.at(out, np.ix_(at, at), part)
    return out


def _system(shape, seed=0, factor=fronts.Factor):
    body = block(shape, m=(0.6, 0.0, 0.8), k=5, move=0.15)
    x = body.X + 0.05 * np.random.default_rng(seed).uniform(-1, 1, body.X.shape)
    free = body.X[:, 0] > 1e-9
    K = elements(body, x)[2]
    matrix = gathered(_factor(_plain(free), body.corners, kind=factor), body.corners, [K, K])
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
    n = matrix.pattern.unknowns.count
    out, column = np.zeros((3 * n, 3 * n)), np.repeat(np.arange(n), np.diff(matrix.pattern.start))
    for row, col, value in zip(matrix.pattern.rows, column, _values(matrix)):
        out[3 * row : 3 * row + 3, 3 * col : 3 * col + 3] = value
        out[3 * col : 3 * col + 3, 3 * row : 3 * row + 3] = value.T
    return out


def _own(matrix):
    order = np.flatnonzero(np.diff(matrix.pattern.unknowns.nodes[0]))[np.concatenate(matrix.pattern.fronts)]
    return (order[:, None] * 3 + np.arange(3)).ravel()


def _loads(body, many, seed=3):
    rng = np.random.default_rng(seed)
    nodes = rng.integers(-1, len(body.X), (many, 16))
    return nodes, rng.normal(size=(many, 16, 3))


def _spread_loads(nodes, forces, count):
    out = np.zeros((len(nodes), count, 3))
    for load, own, force in zip(out, nodes, forces):
        np.add.at(load, own[own >= 0], force[own >= 0])
    return out.reshape(len(nodes), -1)


@pytest.mark.parametrize("shape", [(1, 1, 1), (4, 3, 3), (9, 4, 3), (12, 7, 7)])
@pytest.mark.parametrize("wide", [0, 4, 51])
def test_the_factor_solves_what_a_dense_matrix_does(factor, shape, wide):
    body, free, matrix, whole = _system(shape, factor=factor)
    at, rng = np.flatnonzero(np.repeat(free, 3)), np.random.default_rng(1)
    own = _own(matrix)
    assert np.allclose(_dense(matrix), whole[np.ix_(own, own)], atol=1e-9 * np.abs(whole).max())
    matrix.factorize()
    if wide:
        firm, slopes = rng.uniform(1, 9, wide), rng.normal(size=(wide, *body.X.shape))
        matrix.widen(firm, device.given(slopes, Vector))
        whole = whole + np.einsum("k,ki,kj->ij", firm, slopes.reshape(wide, -1), slopes.reshape(wide, -1))
    b = rng.normal(size=body.X.shape)
    x = matrix.solve(b)
    inverse = np.linalg.inv(whole[np.ix_(at, at)])
    expected = inverse @ b.ravel()[at]
    assert np.allclose(x.ravel()[at], expected, atol=1e-9 * np.abs(expected).max()) and not x[~free].any()
    nodes, forces = _loads(body, 71)
    loads = _spread_loads(nodes, forces, len(body.X))[:, at]
    asked, exact = loads @ inverse @ loads.T, 1e-9 if factor is fronts.Factor else 1e-6
    matrix.release()
    first = matrix.press(nodes[:50], forces[:50])
    both = matrix.press(nodes[50:], forces[50:])
    assert np.allclose(first, asked[:50, :50], atol=exact * np.abs(asked).max())
    assert np.allclose(both, asked, atol=exact * np.abs(asked).max())
    matrix.release()
    assert matrix.press(nodes[:2], forces[:2]).shape == (2, 2)


def test_a_matrix_that_is_not_positive_is_refused_and_the_next_one_is_not(factor):
    body, _, matrix, whole = _system((9, 4, 3), factor=factor)
    before = _values(matrix, _spoil(matrix.pattern.start[matrix.pattern.unknowns.count // 2], 1e6))
    for _ in range(2):
        with pytest.raises(fronts.NotPositive):
            matrix.factorize()
    matrix.blocks.values.assign(device.given(before + 0.0, Matrix))
    b = np.ones_like(body.X)
    _values(matrix, _spoil(matrix.pattern.start[matrix.pattern.unknowns.count // 2], -1e6))
    matrix.factorize()
    assert np.isfinite(matrix.solve(b)).all()


def test_points_held_by_stiff_bonds_get_unknowns_of_their_own():
    body, free, *_ = _system((4, 3, 3))
    rng = np.random.default_rng(12)
    nodes = np.array([body.corners[rng.integers(len(body.corners)), cells.KUHN[rng.integers(6)]] for _ in range(40)])
    share, held = rng.dirichlet(np.ones(4), 40), np.arange(0, 40, 2)
    plain, turned = (fronts.Unknowns(free, nodes, share, own) for own in ((), held))
    count = np.diff(turned.points[0])[held]
    assert np.mean(count == 1) > 0.5 and count.mean() < np.diff(plain.points[0])[held].mean() / 2
    assert plain.count == turned.count == free.sum()
    first, to, much = turned.nodes
    X = np.zeros((len(free), turned.count))
    X[np.repeat(np.arange(len(free)), np.diff(first)), to] = much
    assert np.linalg.matrix_rank(X) == turned.count and np.linalg.cond(X[free]) < 1e4
    first, to, much = turned.points
    W = np.zeros((40, turned.count))
    W[np.repeat(np.arange(40), np.diff(first)), to] = much
    assert np.allclose(W, np.einsum("pk,pkn->pn", share, X[nodes]), atol=1e-11)


def test_a_bond_a_billion_times_as_stiff_as_the_tissue_is_solved_in_single_precision():
    if not wp.is_cuda_available():
        pytest.skip("no graphics card")
    body, free, _, whole = _system((9, 4, 3))
    rng = np.random.default_rng(4)
    nodes = np.array([body.corners[rng.integers(len(body.corners)), cells.KUHN[rng.integers(6)]] for _ in range(30)])
    share, pairs, H = rng.dirichlet(np.ones(4), 30), np.arange(30)[:, None] + [[0, 0, 0, 0]], np.zeros((30, 12, 12))
    H[:, :3, :3] = 1e9 * np.eye(3)
    K = elements(body, body.X + 0.05 * np.random.default_rng(0).uniform(-1, 1, body.X.shape))[2]
    with device.on("cuda:0"):
        unknowns = fronts.Unknowns(free, nodes, share, np.arange(30))
        matrix = gathered(
            _factor(unknowns, body.corners, [pairs], kind=card.Factor), body.corners, [K, K], [(pairs, H, H)]
        )
        matrix.factorize()
        b = rng.normal(size=body.X.shape)
        x = matrix.solve(b)
    W = np.zeros((30, len(body.X)))
    np.add.at(W, (np.arange(30)[:, None], nodes), share)
    whole, at = whole + 1e9 * np.kron(W.T @ W, np.eye(3)), np.flatnonzero(np.repeat(free, 3))
    left = b.ravel()[at] - whole[np.ix_(at, at)] @ x.ravel()[at]
    expected = np.linalg.solve(whole[np.ix_(at, at)], b.ravel()[at])
    assert np.abs(x.ravel()[at] - expected).max() < 1e-6 * np.abs(expected).max() and np.abs(left).max() < 1e-3


@pytest.mark.parametrize("wide", [0, 3])
def test_what_is_too_stiff_for_single_precision_the_processor_solves_from_the_same_blocks(wide):
    if not wp.is_cuda_available():
        pytest.skip("no graphics card")
    body, free, *_ = _system((9, 4, 3))
    rng, count, moving = np.random.default_rng(5), len(free), np.flatnonzero(free)
    bonds = np.array([body.corners[rng.integers(len(body.corners)), cells.KUHN[rng.integers(6)]] for _ in range(30)])
    nodes = np.concatenate([bonds, np.repeat(np.arange(count)[:, None], 4, 1)])
    share = np.concatenate([rng.dirichlet(np.ones(4), 30), np.tile([1.0, 0, 0, 0], (count, 1))])
    close, ways = np.stack([rng.choice(moving, 4, replace=False) for _ in range(20)]), rng.normal(size=(20, 3))
    push = (np.array([1, -0.2, -0.3, -0.5])[:, None] * ways[:, None]).reshape(20, 12)
    K = elements(body, body.X + 0.05 * rng.uniform(-1, 1, body.X.shape))[2]
    B, H = np.zeros((30, 12, 12)), 1e9 * np.abs(K).max() * np.einsum("pi,pj->pij", push, push)
    B[:, :3, :3] = 1e9 * np.eye(3)
    families = [(np.repeat(np.arange(30)[:, None], 4, 1), B, B), (30 + close, H, H)]
    with device.on("cuda:0"):
        unknowns = fronts.Unknowns(free, nodes, share, np.arange(30))
        matrix = _factor(unknowns, body.corners, [pairs for pairs, *_ in families], kind=card.Factor)
        gathered(matrix, body.corners, [K, K], families)
        with pytest.raises(fronts.NotPositive):
            matrix.factorize()
        exact = matrix.doubled
        exact.factorize()
        firm, slopes = np.full(wide, 3.0), rng.normal(size=(wide, count, 3))
        if wide:
            exact.widen(firm, device.given(slopes, Vector))
        b = rng.normal(size=body.X.shape)
        x = exact.solve(b)
        exact.release()
        felt = exact.press(*(loads := _loads(body, 7)))
    W = np.zeros((30, count))
    np.add.at(W, (np.arange(30)[:, None], bonds), share[:30])
    whole = _whole(count, body.corners, K) + 1e9 * np.kron(W.T @ W, np.eye(3)) + _whole(count, close, H)
    whole += np.einsum("k,ki,kj->ij", firm, slopes.reshape(wide, 3 * count), slopes.reshape(wide, 3 * count))
    at = np.flatnonzero(np.repeat(free, 3))
    expected = np.linalg.solve(whole[np.ix_(at, at)], b.ravel()[at])
    assert not x[~free].any() and np.abs(x.ravel()[at] - expected).max() < 1e-4 * np.abs(expected).max()
    asked = _spread_loads(*loads, count)[:, at]
    asked = asked @ np.linalg.solve(whole[np.ix_(at, at)], asked.T)
    assert np.allclose(felt, asked, atol=1e-4 * np.abs(asked).max())


def test_an_exact_answer_ends_the_descent_of_the_card_at_its_first_look_at_it():
    if not wp.is_cuda_available():
        pytest.skip("no graphics card")
    with device.on("cuda:0"):
        body, free, *_ = _system((1, 1, 1))
        K = np.tile(4 * np.eye(24), (len(body.corners), 1, 1))
        matrix = gathered(_factor(_plain(free), body.corners, kind=card.Factor), body.corners, [K, K])
        matrix.factorize()
        b = np.arange(3.0 * len(free)).reshape(-1, 3)
        with np.errstate(all="raise"):
            x = matrix.solve(b)
    assert len(matrix.descents[0].rounds) == card.ROUNDS and np.array_equal(4 * x[free], b[free])


def test_an_answer_of_a_queue_of_the_card_that_stood_still_is_refused(monkeypatch):
    if not wp.is_cuda_available():
        pytest.skip("no graphics card")
    begun = np.array([0, -9, 0, 0], np.int32)
    with device.on("cuda:0"):
        body, _, matrix, _ = _system((9, 4, 3), factor=card.Factor)
        b, loads, zeros = np.ones_like(body.X), _loads(body, 3), device.zeros
        matrix.factorize()
        matrix.solve(b)
        descent = matrix.descents[0]
        monkeypatch.setattr(descent, "counters", _Begun(descent.counters, begun))
        with pytest.raises(RuntimeError, match="stood still"):
            matrix.solve(b)
        monkeypatch.setattr(
            device, "zeros", lambda n, kind: device.given(begun, kind) if kind is wp.int32 else zeros(n, kind)
        )
        matrix.release()
        with pytest.raises(RuntimeError, match="stood still"):
            matrix.press(*loads)


class _Begun:
    def __init__(self, counters, begun):
        self.counters, self.begun = counters, begun

    def zero_(self):
        self.counters.assign(np.tile(self.begun, (len(self.counters), 1)))

    def __getitem__(self, k):
        return self.counters[k]


def test_fixed_nodes_do_not_contribute_to_the_volume_pressure_correction(factor):
    body, free, matrix, _ = _system((4, 2, 2), factor=factor)
    rng, found = np.random.default_rng(16), []
    wide, b = rng.normal(size=(4, *body.X.shape)), rng.normal(size=body.X.shape)
    for slopes in (wide, np.where(free[:, None], wide, 0)):
        matrix.factorize()
        matrix.widen(np.ones(4), device.given(slopes, Vector))
        found.append(matrix.solve(b))
    assert wide[:, ~free].any()
    np.testing.assert_allclose(*found, rtol=1e-9)


def test_the_factor_and_its_answers_are_the_same_to_the_last_digit_however_many_threads_there_are(monkeypatch):
    body, _, matrix, _ = _system((14, 11, 9))
    assert matrix.pattern.total > 3e8 and len(matrix.branches) > 3 and matrix.trunk > 1
    b, found = np.random.default_rng(7).normal(size=body.X.shape), []
    nodes, forces = _loads(body, 9)
    for jobs in ("1", "3", "4"):
        monkeypatch.setenv("PIPELINE_JOBS", jobs)
        matrix.factorize()
        matrix.release()
        found.append((matrix._lu.copy(), matrix.solve(b), matrix.press(nodes, forces)))
    assert all(np.array_equal(a, b) for other in found[1:] for a, b in zip(found[0], other))


def test_several_sides_are_solved_beside_each_other_as_each_of_them_alone(monkeypatch):
    matrix = _system((14, 11, 9))[2]
    monkeypatch.setenv("PIPELINE_JOBS", "4")
    matrix.factorize()
    asked = np.random.default_rng(11).normal(size=(3, matrix.many))
    alone = np.concatenate([matrix._substituted(one[None].copy(), 0) for one in asked])
    assert np.allclose(matrix._substituted(asked.copy(), 0), alone, rtol=0, atol=1e-11 * np.abs(alone).max())


def test_a_front_whose_children_all_end_in_it_is_worked_out_by_all_threads_as_by_one(monkeypatch):
    inner, middle, root = np.split(np.arange(510), [150, 210])
    sets = [np.concatenate([inner, middle])[None], np.concatenate([middle, root])[None]]
    for k in range(12):
        sets.append(np.concatenate([510 + 60 * k + np.arange(60), 10 * k + np.arange(40)])[None])
    matrix = _factor(_plain(np.ones(510 + 12 * 60, bool)), sets[0], sets[1:])
    trunk = matrix.branch[matrix.branches[-1]]
    kids = matrix.pattern.child[matrix.pattern.children[trunk] : matrix.pattern.children[trunk + 1]]
    assert len(kids) == 12 and matrix.pattern.reach[trunk + 1] > matrix.pattern.reach[trunk]
    assert all(
        (
            matrix.pattern.bound[matrix.pattern.reach[k] : matrix.pattern.reach[k + 1]]
            < matrix.pattern.first[trunk + 1]
        ).all()
        for k in kids
    )

    def change(values):
        values[:] = -1.0
        values[matrix.pattern.start[:-1]] = 1e4 * np.eye(3)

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
    assert matrix.trunk > 1 and matrix.pattern.reach[front + 1] > matrix.pattern.reach[front] and lent() == 0
    _values(matrix, _spoil(matrix.pattern.start[matrix.pattern.first[front + 1] - 1], 1e6))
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
    matrix = _factor(_plain(free), body.corners, [pairs])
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
    matrix = gathered(_factor(unknowns, body.corners[:0], [pairs]), *none, [(pairs, H, H)])
    W = np.zeros((90, body.X.size))
    for p, (own, part) in enumerate(zip(nodes, share)):
        for node, w in zip(own, part):
            if node >= 0:
                W[3 * p : 3 * p + 3, 3 * node : 3 * node + 3] += w * np.eye(3)
    own = _own(matrix)
    whole = W.T @ _whole(30, pairs, H) @ W
    assert np.allclose(_dense(matrix), whole[np.ix_(own, own)], atol=1e-9)
    with pytest.raises(KeyError, match="outside the pattern"):
        gathered(_factor(unknowns, body.corners[:1]), *none, [(pairs, H, H)])


def test_every_block_outside_the_pattern_is_reported():
    unknowns = _plain(np.ones(3, bool))
    matrix = _factor(unknowns, np.array([[0, 1], [1, 2]]))
    pairs, H = np.array([[0, 2, 2, 2]]), np.zeros((1, 12, 12))
    H[0, :3, 3:6], H[0, 3:6, :3] = 1.0, 1.0
    with pytest.raises(KeyError, match="1 blocks"):
        gathered(matrix, np.zeros((0, 8), int), np.zeros((2, 0, 24, 24)), [(pairs, H, H)])


def test_a_cube_whose_corners_are_one_node_adds_all_its_blocks_there():
    free = np.array([True, False, True, True])
    corners = np.array([[0] * 8, [1] * 8, [3, 0, 3, 2, 1, 0, 3, 1]])
    matrix, rng = _factor(_plain(free), corners), np.random.default_rng(180)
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
        assert np.array_equal(np.sort(np.concatenate(matrix.pattern.fronts)), np.arange(free.sum()))
        rows = np.array_split(np.arange(free.sum()), len(matrix.pattern.fronts))
        row_by_row = _factor(_plain(free), body.corners, order=rows)
        assert matrix.pattern.total <= row_by_row.pattern.total
    assert matrix.pattern.total < 0.8 * row_by_row.pattern.total


def test_retry_starts_with_the_branch_that_failed_and_keeps_the_same_solution():
    body, _, matrix, _ = _system((12, 8, 6))
    b = np.random.default_rng(42).normal(size=body.X.shape)
    matrix.factorize()
    expected, before = matrix.solve(b), _values(matrix)
    last = matrix.branches[-2]
    slot = matrix.pattern.start[matrix.pattern.first[matrix.branch[last]]]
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
    threads = [3]
    fake = SimpleNamespace(get=lambda: threads[-1], put=threads.append)
    monkeypatch.setattr(fronts.blas, "provider", lambda: fake)
    with pytest.raises(ArithmeticError), fronts.blas.undivided():
        assert threads[-1] == 1
        raise ArithmeticError
    assert threads == [3, 1, 3]


def test_blas_stays_undivided_until_the_last_of_its_callers_has_left(monkeypatch):
    threads = [3]
    fake = SimpleNamespace(get=lambda: threads[-1], put=threads.append)
    monkeypatch.setattr(fronts.blas, "provider", lambda: fake)
    first, second = fronts.blas.undivided(), fronts.blas.undivided()
    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)
    assert threads[-1] == 1
    second.__exit__(None, None, None)
    assert threads[-1] == 3


def test_a_stiffness_times_a_move_is_the_same_as_its_blocks():
    body, *_ = _system((3, 2, 2))
    rng = np.random.default_rng(1)
    K, d = rng.normal(size=(len(body.corners), 24, 24)), rng.normal(size=body.X.shape)
    K = K + np.swapaxes(K, 1, 2)
    expected = (_whole(len(body.X), body.corners, K) @ d.ravel()).reshape(-1, 3)
    assert np.allclose(spread(body.corners, K, d), expected, atol=1e-12)
