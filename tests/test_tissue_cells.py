import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from pipeline.tissue import cells, device, law, region
from pipeline.tissue.elements import KEPT, Vector, f

from .evaluated import elements, kept, spread


def test_inner_volume_follows_the_filled_tetrahedra():
    body = block((3, 2, 1), move=0.12)
    rng = np.random.default_rng(42)
    body.volume *= rng.uniform(0.1, 1.0, body.volume.shape)
    body.volume[0, 3] = 0
    first = np.array([0, 2, 2, 4, 6, 6])
    assert cells.Content.of(body, first, np.ones(6)) is None
    content = cells.Content.of(body, first, np.array([0.1, 1, 1, 1, 1, 0.1]))
    assert np.array_equal(content.index, [0, 0, -1, -1, 1, 1])
    x = body.X + rng.normal(size=body.X.shape) * 0.035
    slopes, d = device.zeros((2, len(x)), Vector), rng.normal(size=x.shape)
    volume = lambda y: content.measured(body, device.given(y, Vector)).numpy()  # noqa: E731
    values = content.measured(body, device.given(x, Vector), slopes).numpy()
    reference = (body.volume * cells.volumes(body, x)[0]).sum(1)
    np.testing.assert_allclose(values, [reference[:2].sum(), reference[4:].sum()], rtol=2e-14)
    grown = (volume(x + 1e-6 * d) - volume(x - 1e-6 * d)) / 2e-6
    np.testing.assert_allclose((slopes.numpy() * d).sum((1, 2)), grown, rtol=1e-8)


def test_inner_pressure_derivatives_include_the_volume_of_the_other_cells():
    body = block((2, 2, 2), move=0.1)
    body.lift = np.full(8, 0.2)
    content = cells.Content.of(body, np.array([0, 8]), np.zeros(8))
    bulk = 2000.0
    rng = np.random.default_rng(83)
    x = body.X + 0.015 * rng.normal(size=body.X.shape)
    d, step = rng.normal(size=x.shape), 1e-6

    def at(x):
        told, slopes = device.zeros(3, f), device.zeros((1, len(x)), Vector)
        lift = content.press(body, device.given(x, Vector), bulk, told)
        energy, gradient, _, k = elements(body, x, pressure=lift.numpy() - body.lift)
        content.measured(body, device.given(x, Vector), slopes)
        return energy + device.number(told), gradient, k, slopes.numpy()[0]

    energy, g, k, v = at(x)
    change = content.measured(body, device.given(x, Vector)).numpy() - content.rest
    expected = elements(body, x)[0] + (0.5 * bulk * change**2 / content.rest).sum()
    assert energy == pytest.approx(expected, abs=1e-12)
    left, right = at(x - step * d), at(x + step * d)
    assert (right[0] - left[0]) / (2 * step) == pytest.approx((g * d).sum(), rel=1e-7)
    second = spread(body.corners, k, d) + bulk / content.rest * (v * d).sum() * v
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


def test_the_penalties_for_predicting_volume_pushes_are_what_the_energy_gains():
    soft, firm = (block((4, 3, 5), h=0.008, move=0.1, mu=1e-9, loose=0, bulk=0, firm=own) for own in (0.0, 1e6))
    for scale in (0.18, 0.93, 0.96, 1.0, 1.02, 1.07, 1.33):
        x = firm.X @ np.diag([1, 1, scale]) @ _rotation(1)
        gained = elements(firm, x, False)[0] - elements(soft, x, False)[0]
        assert cells.straying(firm, x).sum() == pytest.approx(gained, rel=1e-9, abs=1e-14)
        assert (gained > 1e-12) == (abs(scale - 1) > cells.SPARE + 1e-9)


def test_the_energy_does_not_see_a_rotation_and_an_active_shape_is_free_of_stress():
    m, r = (0.6, 0.0, 0.8), 0.7
    body = block((2, 1, 2), m=m, r=r, k=8, move=0.15, firm=300)
    x = body.X + 0.05 * np.random.default_rng(1).uniform(-1, 1, body.X.shape)
    assert elements(body, x @ _rotation(3).T, False)[0] == pytest.approx(elements(body, x, False)[0], rel=1e-12)
    own = np.linalg.inv(law.own_shape(np.array([m]), np.array([r])))[0]
    assert np.linalg.det(own) == pytest.approx(1, abs=1e-12)
    energy, force, *_ = elements(body, body.X @ own.T, False)
    assert abs(energy) < 1e-12 and np.abs(force).max() < 1e-12


def test_a_tendon_rests_at_its_length_and_is_stiff_from_there_on_and_slack_below():
    m, stiff, M = np.array([0.0, 0.6, 0.8]), 1000.0, np.outer([0, 0.6, 0.8], [0, 0.6, 0.8])
    body = block((1, 1, 1), loose=0, bulk=0)
    a, beside = law.tendon(m[None], np.array([stiff]))
    body.S, body.a = np.broadcast_to(5 * np.eye(3) + beside, body.S.shape), np.stack([m, a[0]])[None, None]
    body.a, body.k = np.broadcast_to(body.a, (1, 6, 2, 3)), np.broadcast_to([0.0, stiff], (1, 6, 2))
    assert np.linalg.eigvalsh(body.S[0, 0]).min() > 0
    drawn = lambda s: body.X @ (s * M + (np.eye(3) - M) / np.sqrt(s))  # noqa: E731

    def force(s):
        return (elements(body, drawn(s + 1e-6), False)[0] - elements(body, drawn(s - 1e-6), False)[0]) / 2e-6

    assert abs(force(1.0)) < 1e-6 * stiff
    assert force(1.001) == pytest.approx(1.0, rel=0.03) and force(1.02) == pytest.approx(20.0, rel=0.03)
    assert -1.0 < force(0.999) < -0.8 and -3.0 < force(0.95) < -1.8


@pytest.mark.parametrize("r", [1.0, 0.7])
def test_the_forces_and_the_stiffness_of_the_elements_are_the_derivatives_of_their_energy(r):
    body = block((2, 1, 2), m=(0.6, 0.0, 0.8), r=r, k=8, slack=0.95, move=0.15, firm=300)
    rng = np.random.default_rng(2)
    x = body.X @ (np.eye(3) + 0.1 * rng.uniform(-1, 1, (3, 3))) + 0.03 * rng.uniform(-1, 1, body.X.shape)
    _, gradient, soft, K = elements(body, x)
    d, step = rng.normal(size=x.shape), 1e-5
    up, down = (elements(body, x + sign * step * d, False) for sign in (1, -1))
    assert (up[0] - down[0]) / (2 * step) == pytest.approx((gradient * d).sum(), rel=1e-6)
    slope = (up[1] - down[1]) / (2 * step)
    assert np.allclose(slope, spread(body.corners, K, d), atol=1e-6 * np.abs(slope).max())
    assert np.linalg.eigvalsh(soft).min() > -1e-9 * np.abs(soft).max()


def test_what_is_pressed_flat_resists_ever_more_without_end():
    body, J = block((1, 1, 1), mu=1e-9, loose=0), np.array([1.0, 0.26, 0.24, 0.1, 1e-3, 1e-6])
    energy = [elements(body, body.X * [1, 1, one], False)[0] - 50 * (one - 1) ** 2 for one in J]
    z = np.minimum(J / cells.FLAT, 1)
    assert np.allclose(energy, -100 * (1 - z) ** 2 * np.log(z), rtol=1e-6, atol=1e-6)
    assert (np.diff(energy[1:]) > 0).all()


def test_stiffening_a_cut_element_checks_distortion_without_resisting_a_uniform_change_of_size():
    body = block((2, 1, 1))
    body.volume[0, 0] = 0.0
    body.volume[0, 2:] *= 0.2
    x = body.X @ _rotation(10) * 0.7
    energy, grad, _, tangent = elements(body, x)
    body.support(1000)
    assert not body.padding[0, :2].any() and not body.padding[1].any()
    assert np.allclose(body.padding[0, 2:], 4000)
    now, force, _, stiff = elements(body, x)
    assert now == pytest.approx(energy)
    assert np.allclose(force, grad, atol=1e-10)
    assert np.allclose(stiff, tangent, atol=1e-10)


@pytest.mark.parametrize("flat", [0.6, 1.0])
def test_a_partial_cell_resists_distortion_as_its_missing_volume_asks(flat):
    body = block((3, 2, 2), move=0.15, firm=80)
    rng = np.random.default_rng(42)
    body.volume *= rng.uniform(0.1, 0.9, body.volume.shape)
    x = body.X @ np.diag([0.8, flat, 1.3]) + rng.normal(size=body.X.shape) * 0.02
    u = rng.normal(size=x.shape)
    before = elements(body, x, False)[0]
    body.support(1000)
    energy, grad, _, tangent = elements(body, x)
    F = cells.gradients(body, x)
    norm = (F * F).sum((2, 3)) / np.linalg.det(F) ** (2 / 3)
    assert energy - before == pytest.approx((250 * (body.whole - body.volume) * (norm - 3) ** 2).sum())
    h = 1e-6
    a, left, *_ = elements(body, x - h * u, False)
    b, right, *_ = elements(body, x + h * u, False)
    assert (b - a) / (2 * h) == pytest.approx(np.vdot(grad, u), rel=1e-8, abs=1e-6)
    assert np.allclose((right - left) / (2 * h), spread(body.corners, tangent, u), rtol=1e-8, atol=1e-5)


def test_a_cube_turned_inside_out_has_no_finite_energy():
    body = block((3, 2, 2), move=0.2)
    x = body.X.copy()
    x[0] += 3
    assert elements(body, x)[0] == np.inf


def test_one_stiffness_is_the_same_with_and_without_the_other():
    body = block((3, 2, 2), move=0.15, firm=80)
    x = device.given(body.X @ np.diag([0.75, 1.1, 0.9]), Vector)
    lift = device.given(np.linspace(-1, 1, len(body.volume)), f)
    both = body.bend(x, lift, True, True)
    sharp, soft = body.bend(x, lift, True, False)[0], body.bend(x, lift, False, True)[1]
    assert np.allclose(both[0].numpy(), sharp.numpy(), rtol=1e-12, atol=0)
    assert np.allclose(both[1].numpy(), soft.numpy(), rtol=0, atol=1e-10)


def test_a_rigid_motion_costs_nothing_and_keeps_every_volume():
    body = block((4, 3, 3), h=0.01, k=10, move=0.2)
    x = body.X @ _rotation(7).T + [0.3, -1.2, 0.7]
    energy, gradient, *_ = elements(body, x, False)
    J, mean = cells.volumes(body, x)
    assert abs(energy) < 1e-12 * body.volume.sum() and np.abs(gradient).max() < 1e-12
    assert np.abs(J - 1).max() < 1e-8 and np.abs(mean - 1).max() < 1e-8


def settle(body, x, free, steps=60, most=1e-12):
    at = np.flatnonzero(free.ravel())
    for _ in range(steps):
        energy, gradient, K, _ = elements(body, x)
        whole = np.zeros((x.size, x.size))
        for own, part in zip(body.corners, K):
            rows = (own[:, None] * 3 + np.arange(3)).ravel()
            whole[np.ix_(rows, rows)] += part
        move = np.zeros(x.size)
        move[at] = np.linalg.solve(whole[np.ix_(at, at)], -gradient.ravel()[at])
        share, slope = 1.0, gradient.ravel() @ move
        most_now = lambda share: energy + 1e-4 * share * slope  # noqa: E731, B023
        while elements(body, x + share * move.reshape(x.shape), False)[0] > most_now(share):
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
    F = cells.gradients(body, x).reshape(-1, 3, 3)
    J = np.linalg.det(F)
    stress = mu * J[:, None, None] ** (-5 / 3) * (F @ np.swapaxes(F, 1, 2))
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
        share = kept(body, body.X, move)
        at = [cells.volumes(body, body.X + s * share * move)[0].min() for s in np.linspace(0, 1, 60)]
        assert 0 < share < 1 and min(at) >= 0.99 * KEPT * 0.9
    assert kept(body, body.X, np.full(body.X.shape, 0.3)) == 1.0
    turn = body.X @ np.diag([-1.0, -1.0, 1.0]) - body.X
    assert cells.volumes(body, body.X + turn)[0].min() > 0 and kept(body, body.X, turn) < 0.5


def test_a_thin_bar_of_the_tissue_bends_nearly_as_easily_as_beams_do():
    thick, long, bulk = 3, 30, region.BULK
    body = block((long, thick, thick), bulk=bulk, loose=region.LOOSE * bulk, firm=region.FIRM * bulk)
    K = elements(body, body.X)[3]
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
