"""The shell against finite differences, a stretched strip and a bent plate."""

import numpy as np
import pytest

from pipeline.tissue import sheet


def _strip(n, m, wide=0.02, long=0.1):
    i, j = (q.ravel() for q in np.meshgrid(np.arange(n + 1), np.arange(m + 1), indexing="ij"))
    V = np.stack([i * long / n, j * wide / m, np.zeros(len(i))], axis=1)
    a = (np.arange(n)[:, None] * (m + 1) + np.arange(m)).ravel()
    up = (np.arange(n)[:, None] + np.arange(m)).ravel() % 2 == 0  # diagonals to either side in turn
    one = np.where(up[:, None], np.stack([a, a + m + 1, a + m + 2], 1), np.stack([a, a + m + 1, a + 1], 1))
    two = np.where(up[:, None], np.stack([a, a + m + 2, a + 1], 1), np.stack([a + 1, a + m + 1, a + m + 2], 1))
    return V, np.concatenate([one, two])


def _total(parts, index, n):
    out = np.zeros((n, 3))
    np.add.at(out, index, parts)
    return out


def test_the_forces_of_a_shell_are_the_derivatives_of_its_energy():
    V, F = _strip(4, 3)
    own, rng = sheet.Sheet.of(V + 1e-3 * np.sin(40 * V[:, :1]) * [0, 0, 1], F, 0.001, 2e4), np.random.default_rng(1)
    P = V @ np.diag([1.15, 0.95, 1]) + 0.002 * rng.uniform(-1, 1, V.shape)
    d, step = rng.normal(size=V.shape), 1e-7
    for part, index in ((sheet.stretch, own.faces), (sheet.bend, own.hinges)):
        gradient = _total(part(own, P)[1], index, len(V))
        up, down = (part(own, P + s * step * d)[0] for s in (1, -1))
        assert (up - down) / (2 * step) == pytest.approx((gradient * d).sum(), rel=1e-5)
    K = sheet.stretch(own, P, project=False)[2]
    up, down = (_total(sheet.stretch(own, P + s * step * d)[1], own.faces, len(V)) for s in (1, -1))
    push = _total(np.einsum("fij,fj->fi", K, d[own.faces].reshape(-1, 9)).reshape(-1, 3, 3), own.faces, len(V))
    assert np.allclose((up - down) / (2 * step), push, atol=1e-5 * np.abs(push).max())


def test_a_rigid_motion_costs_a_shell_nothing():
    V, F = _strip(4, 3)
    V = V + 0.004 * np.sin(60 * V[:, :1]) * [0, 0, 1]
    own = sheet.Sheet.of(V, F, 0.001, 2e4)
    Q = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))[0]
    P = V @ (Q * np.sign(np.linalg.det(Q))).T + [1, 2, 3]
    assert abs(sheet.stretch(own, P)[0]) < 1e-15 and abs(sheet.bend(own, P)[0]) < 1e-15
    assert np.allclose(own.growth(P), 1)


def test_a_strip_drawn_out_thins_as_its_volume_asks():
    """Free sides, drawn to 1.3: it narrows to 1/sqrt(1.3), is as much thinner, and pulls with mu (l - 1/l^2) A0."""
    V, F = _strip(6, 2)
    own, longer = sheet.Sheet.of(V, F, 0.001, 1e4), 1.3
    P = V * [longer, longer**-0.5, 1]
    assert np.allclose(own.growth(P), longer**0.5)  # the thickness is that much less
    pull = _total(sheet.stretch(own, P)[1], own.faces, len(V))
    end = V[:, 0] > 0.1 - 1e-9
    assert pull[end, 0].sum() == pytest.approx(1e4 * (longer - longer**-2) * 0.02 * 0.001, rel=1e-9)
    inner = ~end & (V[:, 0] > 1e-9)
    assert np.abs(pull[inner]).max() < 1e-9  # at rest everywhere else, the free sides included


def test_a_plate_rolled_to_an_arc_costs_what_a_plate_does():
    """Bent to the radius R without stretch: B / (2 R^2) an area, B = mu t^3 / 3 for a layer that keeps its volume."""
    V, F = _strip(60, 12, 0.02, 0.1)
    R, thick, mu = 0.08, 0.001, 1e4
    own = sheet.Sheet.of(V, F, thick, mu)
    P = np.stack([R * np.sin(V[:, 0] / R), V[:, 1], R * (1 - np.cos(V[:, 0] / R))], axis=1)
    whole = mu * thick**3 / 3 / (2 * R**2) * 0.02 * 0.1
    assert sheet.bend(own, P)[0] == pytest.approx(whole, rel=0.03)


def test_a_layer_costs_nothing_as_it_is_at_rest_and_more_where_it_is_creased():
    V, F = _strip(6, 4)
    bowed = V + 0.004 * np.sin(60 * V[:, :1]) * [0, 0, 1]
    own = sheet.Epimysium.of(bowed, F, np.ones(len(V), bool), 0.001, 1e5)
    Q = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
    for P in (bowed, bowed @ (Q * np.sign(np.linalg.det(Q))).T + [1, 2, 3], V):  # turned, and drawn flat
        assert own.pressed(P)[0] < 1e-15
    folded = [own.pressed(V + depth * (V[:, :1] == V[13, 0]) * [0, 0, 1])[0] for depth in (0.004, 0.008)]
    assert folded[1] > 3 * folded[0] > 0
    some = sheet.Epimysium.of(bowed, F, V[:, 0] < 0.001, 0.001, 1e5)  # round some points alone
    assert 0 < len(some.pairs) < len(own.pairs) and (V[some.pairs, 0] < 0.001).any(1).all()


def test_the_forces_and_stiffness_of_a_layer_are_those_of_its_energy():
    V, F = _strip(5, 4)
    rng, step = np.random.default_rng(4), 1e-8
    own = sheet.Epimysium.of(V + 1e-3 * np.sin(40 * V[:, :1]) * [0, 0, 1], F, np.ones(len(V), bool), 0.001, 1e5)
    P, d = V + 0.004 * rng.uniform(-1, 1, V.shape), rng.normal(size=V.shape)
    _, g, H = own.pressed(P)
    ways = [P + s * step * d for s in (1, -1)]
    up, down = (own.pressed(Q)[0] for Q in ways)
    assert (up - down) / (2 * step) == pytest.approx((_total(g, own.pairs, len(V)) * d).sum(), rel=1e-6)
    push = _total(np.einsum("hij,hj->hi", H, d[own.pairs].reshape(-1, 12)).reshape(-1, 4, 3), own.pairs, len(V))
    up, down = (_total(own.pressed(Q)[1], own.pairs, len(V)) for Q in ways)
    assert np.allclose((up - down) / (2 * step), push, atol=1e-5 * np.abs(push).max())
    assert np.linalg.eigvalsh(H).min() > -1e-9 * np.abs(H).max()
    # of a part of the points: the same forces on those that go
    goes, number = V[:, 0] > 0.05, np.arange(len(V))[::-1]  # in which they are numbered the other way round
    part = own.part(goes, number)
    force = _total(part.pressed(P[::-1])[1], part.pairs, len(V))
    assert np.allclose(force[number[goes]], _total(g, own.pairs, len(V))[goes])
    assert own.part(np.zeros(len(V), bool), number) is None
