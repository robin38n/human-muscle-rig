import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from pipeline import native
from pipeline.tissue import cells, law, region

COMPILER = native.RUSTC is not None
needs_compiler = pytest.mark.skipif(not COMPILER, reason="needs Rust")


def test_inner_volume_follows_the_filled_tetrahedra_with_and_without_native_code(monkeypatch):
    body = block((3, 2, 1), move=0.12)
    rng = np.random.default_rng(42)
    body.volume *= rng.uniform(0.1, 1.0, body.volume.shape)
    body.volume[0, 3] = 0
    first = np.array([0, 2, 2, 4, 6, 6])
    assert cells.Content.of(body, first, np.ones(6)) is None
    content = cells.Content.of(body, first, np.array([0.1, 1, 1, 1, 1, 0.1]))
    assert np.array_equal(content.index, [0, 0, -1, -1, 1, 1])
    x = body.X + rng.normal(size=body.X.shape) * 0.035
    values, grad = content.measured(body, x, True)
    reference = (body.volume * cells.volumes(body, x)[0]).sum(1)
    np.testing.assert_allclose(values, [reference[:2].sum(), reference[4:].sum()], rtol=2e-14)
    np.testing.assert_array_equal(values, content.measured(body, x, False)[0])
    monkeypatch.setattr(cells, "_contained", lambda: None)
    for got, want in zip(content.measured(body, x, True), (values, grad)):
        np.testing.assert_allclose(got, want, atol=1e-14)


@pytest.mark.parametrize("fallback", [False, True])
def test_inner_pressure_derivatives_include_the_volume_of_the_other_cells(monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(cells, "_kernel", lambda: None)
        monkeypatch.setattr(cells, "_contained", lambda: None)
    body = block((2, 2, 2), move=0.1)
    body.lift[:] = 0.2
    content = cells.Content.of(body, np.array([0, 8]), np.zeros(8))
    bulk = 2000.0
    rng = np.random.default_rng(83)
    x = body.X + 0.015 * rng.normal(size=body.X.shape)
    d, step = rng.normal(size=x.shape), 1e-6

    def at(x):
        pressure, extra, wide = content.pressure(body, x, True, bulk)
        energy, gradient, _, k = cells.evaluate(body, x, pressure=pressure)
        return energy + extra, gradient, k, wide

    energy, g, k, wide = at(x)
    change = content.measured(body, x, False)[0] - content.rest
    expected = cells.evaluate(body, x)[0] + (0.5 * bulk * change**2 / content.rest).sum()
    assert energy == pytest.approx(expected, abs=1e-12)
    assert (body.lift == 0.2).all() and len(wide) == 1
    left, right = at(x - step * d), at(x + step * d)
    assert (right[0] - left[0]) / (2 * step) == pytest.approx((g * d).sum(), rel=1e-7)
    second = np.zeros_like(x)
    for corners, part in zip(body.corners, k):
        second[corners] += (part @ d[corners].ravel()).reshape(8, 3)
    for c, v in wide:
        second += c * (v * d).sum() * v
    np.testing.assert_allclose((right[1] - left[1]) / (2 * step), second, atol=1e-6, rtol=1e-6)


def block(shape, h=1.0, mu=1.0, bulk=100.0, loose=5.0, m=(1.0, 0.0, 0.0), r=1.0, k=0.0, slack=1.0, move=0.0, seed=0,
          firm=0.0):  # fmt: skip
    nodes = np.stack(np.meshgrid(*(np.arange(n + 1) for n in shape), indexing="ij"), -1).reshape(-1, 3)
    X, strides = nodes * h, np.array([(shape[1] + 1) * (shape[2] + 1), shape[2] + 1, 1])
    inner = ((nodes > 0) & (nodes < np.array(shape))).all(1)
    X = X + move * h * inner[:, None] * np.random.default_rng(seed).uniform(-1, 1, X.shape)
    low = np.stack(np.meshgrid(*(np.arange(n) for n in shape), indexing="ij"), -1).reshape(-1, 1, 3)
    corners, m = (low + cells.CORNERS) @ strides, np.broadcast_to(np.asarray(m, float), (len(low), 6, 3))
    at = X[corners][:, cells.KUHN]
    volume = np.linalg.det(at[:, :, 1:] - at[:, :, :1]) / 6
    of = lambda value: np.full((len(low), 6), float(value))  # noqa: E731
    a = np.stack([m / (r * slack), m], axis=2)
    stiff = np.stack([of(k), of(0)], axis=2)
    return cells.Cells(X, corners, volume, law.matrix(of(mu), m, of(r)), a, stiff, np.full(len(low), float(bulk)),
                       np.full(len(low), float(loose)), np.full(len(low), float(firm)))  # fmt: skip


def _rotation(seed):
    Q = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))[0]
    return Q * np.sign(np.linalg.det(Q))


def test_selected_gradients_match_the_whole_cage_even_for_duplicates_and_empty_cells():
    own = block((4, 3, 5), h=0.008, move=0.1)
    own.volume[::3, 0] = 0
    x = own.X @ np.diag([0.85, 1.0, 1.08]) @ _rotation(9)
    all_ = cells.gradients(own, x).reshape(-1, 3, 3)
    rng = np.random.default_rng(16)
    for indices in (np.array([], dtype=int), np.array([3, 0, 3, 45, 80]), rng.permutation(len(all_))):
        selected = cells.tet_gradients(own, x, indices)
        assert selected.shape == (len(indices), 3, 3)
        assert selected.tobytes() == all_[indices].tobytes()


def test_the_penalties_for_predicting_volume_pushes_match_the_full_law():
    own = block((4, 3, 5), h=0.008, move=0.1, firm=1e6)
    own.firm[::2] = 0
    own.volume[::3, 0] = 0
    for scale in (0.0, 0.18, 0.96, 1.0, 1.07, 1.33):
        x = own.X @ np.diag([1, 1, scale]) @ _rotation(1)
        expected = cells.off(own, cells.volumes(own, x)[0])
        np.testing.assert_allclose(cells.straying(own, x), expected, atol=1e-14)


def _strained(n=40, seed=1):
    rng = np.random.default_rng(seed)
    F = np.eye(3) + 0.25 * rng.uniform(-1, 1, (n, 3, 3))
    m = rng.normal(size=(n, 3))
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    r = rng.uniform(0.6, 1.0, n)
    S = law.matrix(rng.uniform(0.5, 2, n), m, r)
    a = np.stack([m / (r[:, None] * 1.05), m], axis=1)
    return F, S, a, rng.uniform(1, 9, (n, 2))


def test_stress_and_tangent_are_the_derivatives_of_the_energy():
    F, S, a, k = _strained()
    W, P, A = law.isochoric(F, S, a, k)
    assert np.allclose(A, np.swapaxes(A, 1, 2), atol=1e-12)
    step = 1e-5
    for i in range(9):
        d = np.zeros(9)
        d[i] = step
        up, down = (law.isochoric(F + sign * d.reshape(3, 3), S, a, k) for sign in (1, -1))
        assert np.allclose((up[0] - down[0]) / (2 * step), P.reshape(-1, 9)[:, i], atol=2e-8 * np.abs(P).max())
        assert np.allclose((up[1] - down[1]).reshape(-1, 9) / (2 * step), A[:, i], atol=2e-7 * np.abs(A).max())


def test_the_energy_does_not_see_a_rotation_and_an_active_shape_is_free_of_stress():
    F, S, a, k = _strained()
    R = _rotation(3)
    assert np.allclose(law.isochoric(R @ F, S, a, k)[0], law.isochoric(F, S, a, k)[0], rtol=1e-12)
    m, r = np.array([[0.6, 0.0, 0.8]]), np.array([0.7])
    own = np.linalg.inv(law.own_shape(m, r))
    W, P, _ = law.isochoric(own, law.matrix(np.ones(1), m, r), (m / r)[:, None], np.ones((1, 1)))
    assert np.linalg.det(own) == pytest.approx(1, abs=1e-12)
    assert abs(W[0]) < 1e-12 and np.abs(P).max() < 1e-12


def test_a_tendon_rests_at_its_length_and_is_stiff_from_there_on_and_slack_below():
    m, stiff, M = np.array([[0.0, 0.6, 0.8]]), np.array([1000.0]), np.outer([0, 0.6, 0.8], [0, 0.6, 0.8])
    a, beside = law.tendon(m, stiff)
    S, a, k = 5 * np.eye(3) + beside, np.stack([m, a], axis=1), np.stack([0 * stiff, stiff], axis=1)
    assert np.linalg.eigvalsh(S).min() > 0

    def force(s):
        F, along = s * M + (np.eye(3) - M) / np.sqrt(s), M - (np.eye(3) - M) / (2 * s**1.5)
        return (law.isochoric(F[None], S, a, k)[1][0] * along).sum()

    assert np.abs(law.isochoric(np.eye(3)[None], S, a, k)[1]).max() < 1e-9 * stiff[0]
    assert force(1.001) == pytest.approx(1.0, rel=0.03) and force(1.02) == pytest.approx(20.0, rel=0.03)
    assert -1.0 < force(0.999) < -0.8 and -3.0 < force(0.95) < -1.8


@pytest.mark.parametrize("r", [1.0, 0.7])
def test_the_forces_and_the_stiffness_of_the_elements_are_the_derivatives_of_their_energy(r):
    body = block((2, 1, 2), m=(0.6, 0.0, 0.8), r=r, k=8, slack=0.95, move=0.15, firm=300)
    rng = np.random.default_rng(2)
    x = body.X @ (np.eye(3) + 0.1 * rng.uniform(-1, 1, (3, 3))) + 0.03 * rng.uniform(-1, 1, body.X.shape)
    _, gradient, K = cells.reference(body, x, project=False)
    whole = np.zeros((body.X.size, body.X.size))
    for own, part in zip(body.corners, K):
        at = (own[:, None] * 3 + np.arange(3)).ravel()
        whole[np.ix_(at, at)] += part
    d, step = rng.normal(size=x.shape), 1e-5
    up, down = (cells.reference(body, x + sign * step * d, project=False) for sign in (1, -1))
    assert (up[0] - down[0]) / (2 * step) == pytest.approx((gradient * d).sum(), rel=1e-6)
    slope = (up[1] - down[1]).ravel() / (2 * step)
    assert np.allclose(slope, whole @ d.ravel(), atol=1e-6 * np.abs(slope).max())


def test_what_is_pressed_flat_resists_by_the_derivative_of_its_energy_and_without_end():
    J = np.array([0.02, 0.1, 0.2, 0.2499, 0.26, 1.0])
    w, slope, bend = law.flattened(J, 0.25)
    up, down = (law.flattened(J + step, 0.25) for step in (1e-7, -1e-7))
    assert np.allclose((up[0] - down[0]) / 2e-7, slope, rtol=1e-5, atol=1e-6)
    assert np.allclose((up[1] - down[1]) / 2e-7, bend, rtol=1e-5, atol=1e-3)
    assert not np.any(np.array([w, slope, bend])[:, 4:]) and (bend[:4] > 0).all()
    assert law.flattened(np.array([1e-9]), 0.25)[1] < -1e8


@needs_compiler
def test_stiffening_a_cut_element_checks_distortion_without_resisting_a_uniform_change_of_size():
    body = block((2, 1, 1))
    body.volume[0, 0] = 0.0
    body.volume[0, 2:] *= 0.2
    x = body.X @ _rotation(10) * 0.7
    energy, grad, _, tangent = cells.evaluate(body, x)
    body.support(1000)
    assert not body.padding[0, :2].any() and not body.padding[1].any()
    assert np.allclose(body.padding[0, 2:], 4000)
    now, force, _, stiff = cells.evaluate(body, x)
    assert now == pytest.approx(energy)
    assert np.allclose(force, grad, atol=1e-10)
    assert np.allclose(stiff, tangent, atol=1e-10)


@pytest.mark.parametrize("flat", [0.6, 1.0])
def test_a_partial_cell_has_the_same_energy_and_derivatives_in_both_paths(flat):
    body = block((3, 2, 2), move=0.15, firm=80)
    rng = np.random.default_rng(42)
    body.volume *= rng.uniform(0.1, 0.9, body.volume.shape)
    x = body.X @ np.diag([0.8, flat, 1.3]) + rng.normal(size=body.X.shape) * 0.02
    u = rng.normal(size=x.shape)
    before = cells.evaluate(body, x)[0]
    body.support(1000)
    energy, grad, projected, tangent = cells.evaluate(body, x)
    F = cells.gradients(body, x)
    norm = (F * F).sum((2, 3)) / np.linalg.det(F) ** (2 / 3)
    assert energy - before == pytest.approx((250 * (body.whole - body.volume) * (norm - 3) ** 2).sum())
    expected = *cells.reference(body, x), cells.reference(body, x, project=False)[2]
    for ours, other in zip((energy, grad, projected, tangent), expected, strict=True):
        assert np.allclose(ours, other, rtol=1e-9, atol=1e-9)
    h = 1e-6
    a, left, *_ = cells.evaluate(body, x - h * u, False)
    b, right, *_ = cells.evaluate(body, x + h * u, False)
    delta = np.zeros_like(grad)
    np.add.at(delta, body.corners, (tangent @ u[body.corners].reshape(-1, 24, 1)).reshape(-1, 8, 3))
    assert (b - a) / (2 * h) == pytest.approx(np.vdot(grad, u), rel=1e-8, abs=1e-6)
    assert np.allclose((right - left) / (2 * h), delta, rtol=1e-8, atol=1e-5)
    e, g, _, k = cells.evaluate(body, x, defer=True)
    assert e == energy and np.array_equal(g, grad) and np.array_equal(k, tangent)


@pytest.mark.parametrize("flat", [1.0, 0.12])
def test_the_compiled_elements_are_those_of_numpy(flat):
    body = block((3, 2, 2), m=(0.0, 0.6, 0.8), r=0.8, k=20, slack=0.9, move=0.2, firm=80)
    body.volume[0, 2] = body.volume[4, 5] = 0.0
    body.a[:, :, 1] *= 1 + law.TAUT
    body.k[:, :, 1] = 30
    rng = np.random.default_rng(5)
    x = (body.X + 0.12 * flat * rng.uniform(-1, 1, body.X.shape)) * [1, flat, 1]
    least = cells.volumes(body, x)[0].min()
    assert 0 < least and (least < cells.FLAT / 2) == (flat < 1)
    expected = *cells.reference(body, x), cells.reference(body, x, project=False)[2]
    for mine, theirs in zip(expected, cells.evaluate(body, x), strict=True):
        assert np.allclose(mine, theirs, rtol=1e-9, atol=1e-9 * np.abs(mine).max())
    x[0] += 3
    assert cells.evaluate(body, x)[0] == np.inf


@pytest.mark.parametrize("compiled", [False, True])
def test_the_projected_stiffness_is_the_same_without_keeping_the_exact_one(compiled, monkeypatch):
    if not compiled:
        monkeypatch.setattr(cells, "_kernel", lambda: None)
    elif cells._kernel() is None:
        pytest.skip("needs Rust")
    body = block((3, 2, 2), move=0.15, firm=80)
    x = body.X @ np.diag([0.75, 1.1, 0.9])
    both = cells.evaluate(body, x)
    projected = cells.evaluate(body, x, need_exact=False)
    assert projected[3] is None and not np.shares_memory(both[2], both[3])
    for a, b in zip(both[:3], projected[:3], strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


@pytest.mark.parametrize("compiled", [False, True])
def test_waiting_to_project_keeps_the_energy_force_and_exact_tangent_with_pressure(compiled, monkeypatch):
    if not compiled:
        monkeypatch.setattr(cells, "_kernel", lambda: None)
    elif cells._kernel() is None:
        pytest.skip("needs Rust")
    body = block((3, 2, 2), move=0.15, firm=80)
    x = body.X @ np.diag([0.75, 1.1, 0.9])
    pressure = np.linspace(-1, 1, len(body.volume))
    both = cells.evaluate(body, x, pressure=pressure)
    delayed = cells.evaluate(body, x, pressure=pressure, defer=True)
    assert delayed[2] is None
    for i in (0, 1, 3):
        assert np.asarray(both[i]).tobytes() == np.asarray(delayed[i]).tobytes()
    _, _, projected, exact = cells.evaluate(body, x, need_exact=False, pressure=pressure, defer=True)
    assert exact is None and np.array_equal(projected, both[2])


def test_a_rigid_motion_costs_nothing_and_keeps_every_volume():
    body = block((4, 3, 3), h=0.01, k=10, move=0.2)
    x = body.X @ _rotation(7).T + [0.3, -1.2, 0.7]
    energy, gradient, *_ = cells.evaluate(body, x, stiffness=False)
    J, mean = cells.volumes(body, x)
    assert abs(energy) < 1e-12 * body.volume.sum() and np.abs(gradient).max() < 1e-12
    assert np.abs(J - 1).max() < 1e-8 and np.abs(mean - 1).max() < 1e-8


def settle(body, x, free, steps=60, most=1e-12):
    at = np.flatnonzero(free.ravel())
    for _ in range(steps):
        energy, gradient, K, _ = cells.evaluate(body, x)
        whole = np.zeros((x.size, x.size))
        for own, part in zip(body.corners, K):
            rows = (own[:, None] * 3 + np.arange(3)).ravel()
            whole[np.ix_(rows, rows)] += part
        move = np.zeros(x.size)
        move[at] = np.linalg.solve(whole[np.ix_(at, at)], -gradient.ravel()[at])
        share, slope = 1.0, gradient.ravel() @ move
        most_now = lambda share: energy + 1e-4 * share * slope  # noqa: E731, B023
        while cells.evaluate(body, x + share * move.reshape(x.shape), stiffness=False)[0] > most_now(share):
            share /= 2
            if share < 1e-9:
                return x
        x = x + share * move.reshape(x.shape)
        if np.abs(move).max() < most:
            break
    return x


def test_patch_of_distorted_elements_shears_evenly():
    shear, mu = 0.2, 3.0
    body = block((3, 3, 3), mu=mu, bulk=100 * mu, loose=5 * mu, move=0.2)
    F = np.eye(3)
    F[0, 1] = shear
    rim = ((body.X < 1e-9) | (body.X > 3 - 1e-9)).any(1)
    off = 0.05 * np.random.default_rng(1).uniform(-1, 1, body.X.shape)
    x = body.X @ F.T + ~rim[:, None] * off
    x = settle(body, x, np.repeat(~rim[:, None], 3, 1))
    at = cells.gradients(body, x).reshape(-1, 3, 3)
    J = np.linalg.det(at)
    P = law.isochoric(at, *(q.reshape(-1, *q.shape[2:]) for q in (body.S, body.a, body.k)))[1]
    stress = np.einsum("nij,nkj->nik", P, at) / J[:, None, None]
    assert np.abs(J - 1).max() <= 1e-4
    assert np.abs(stress[:, 0, 1] / (mu * shear) - 1).max() <= 1e-3


def test_a_cylinder_shortened_to_80_percent_bulges_as_its_volume_asks():
    body = block((6, 8, 8), bulk=1000, loose=50)
    radius = np.linalg.norm(body.X[:, 1:] - 4, axis=1)
    square = np.abs(body.X[:, 1:] - 4).max(1)
    X = body.X.copy()
    X[:, 1:] = 4 + (body.X[:, 1:] - 4) * np.where(radius > 0, square / np.maximum(radius, 1e-9), 1)[:, None]
    body = cells.Cells(X, body.corners, body.volume, body.S, body.a, body.k, body.bulk, body.loose)
    body.volume = body.whole.copy()
    free = np.ones(X.shape, bool)
    ends = (X[:, 0] < 1e-9) | (X[:, 0] > 6 - 1e-9)
    free[ends, 0] = False
    middle = np.flatnonzero(np.linalg.norm(X[:, 1:] - 4, axis=1) < 1e-9)
    free[middle, 1:] = False
    free[np.flatnonzero((np.abs(X[:, 2] - 4) < 1e-9) & (X[:, 1] > 8 - 1e-9)), 2] = False
    x = X * [0.8, 1, 1]
    x[:, 1:] = 4 + (x[:, 1:] - 4) * 1.05
    x = settle(body, x, free, most=1e-9)
    rim = np.linalg.norm(X[:, 1:] - 4, axis=1) > 4 - 1e-9
    wide = np.linalg.norm(x[rim, 1:] - 4, axis=1) / 4
    volume = cells.volumes(body, x)[0]
    area = (volume * body.volume).sum() / body.volume.sum() / 0.8
    assert np.abs(wide / 1.25**0.5 - 1).max() <= 0.01
    assert abs(area / 1.25 - 1) <= 0.01


def test_no_tetrahedron_turns_inside_out_on_the_way_a_step_allows():
    body = block((2, 2, 2), move=0.1)
    rng = np.random.default_rng(4)
    for _ in range(20):
        move = rng.normal(size=body.X.shape)
        share = cells.safe_step(body, body.X, move)
        at = [cells.volumes(body, body.X + s * share * move)[0].min() for s in np.linspace(0, 1, 60)]
        assert 0 < share < 1 and min(at) >= 0.99 * cells.KEPT * 0.9
    assert cells.safe_step(body, body.X, np.full(body.X.shape, 0.3)) == 1.0
    turn = body.X @ np.diag([-1.0, -1.0, 1.0]) - body.X
    assert cells.volumes(body, body.X + turn)[0].min() > 0 and cells.safe_step(body, body.X, turn) < 0.5


def test_the_compiled_step_that_keeps_the_volume_is_that_of_numpy(monkeypatch):
    if cells._keeps() is None:
        pytest.skip("needs Rust")
    body = block((4, 3, 3), move=0.1)
    rng = np.random.default_rng(5)
    moves = [size * rng.normal(size=body.X.shape) for size in (0.01, 0.2, 0.6, 2.0)]
    found = [cells.safe_step(body, body.X, move) for move in moves]
    monkeypatch.setattr(cells, "_keeps", lambda: None)
    assert np.allclose(found, [cells.safe_step(body, body.X, move) for move in moves], rtol=1e-9)
    assert found[0] == 1 and found[-1] < 0.5


def test_a_thin_bar_of_the_tissue_bends_nearly_as_easily_as_beams_do():
    thick, long, bulk = 3, 30, region.BULK
    body = block((long, thick, thick), bulk=bulk, loose=region.LOOSE * bulk, firm=region.FIRM * bulk)
    K = cells.evaluate(body, body.X)[3]
    rows = (body.corners[:, :, None] * 3 + np.arange(3)).reshape(len(K), 24)
    at = np.repeat(rows, 24, 1).ravel(), np.tile(rows, (1, 24)).ravel()
    A = coo_matrix((K.ravel(), at), shape=(body.X.size, body.X.size)).tocsr()
    u, free = np.zeros(body.X.shape), (body.X[:, :1] > 1e-9) & np.ones(3, bool)
    tip = body.X[:, 0] > long - 1e-9
    u[tip, 2], free[tip, 2] = 1.0, False
    free, u = np.flatnonzero(free.ravel()), u.ravel()
    u[free] = splu(A[free][:, free].tocsc()).solve(-(A[free] @ u))
    beam = 1 / (long**3 / (3 * 3 * thick**4 / 12) + long / (5 / 6 * thick**2))
    assert 1 < (A @ u).reshape(-1, 3)[tip, 2].sum() / beam < 1.6


def test_a_tetrahedron_is_free_within_what_it_may_spare_and_held_beyond():
    off = np.linspace(-0.15, 0.15, 3001)
    w, push, stiff = law.beyond(off, cells.SPARE, cells.TOE)
    assert not (w + np.abs(push) + stiff)[np.abs(off) < cells.SPARE].any()
    assert (push * off >= 0).all() and stiff[0] == stiff[-1] == 1
    step = off[1] - off[0]
    assert np.allclose(np.diff(w) / step, (push[1:] + push[:-1]) / 2, atol=1e-6)
    assert np.allclose(np.diff(push) / step, (stiff[1:] + stiff[:-1]) / 2, atol=3e-3)
