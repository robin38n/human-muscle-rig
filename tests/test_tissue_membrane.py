import numpy as np
import pytest

from pipeline.tissue import sheet
from pipeline.tissue.membrane import Membrane


def triangle():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    F = np.array([[0, 1, 2]])
    return V, Membrane.of(sheet.Sheet.of(V, F, 0.1, 20.0))


def test_a_membrane_resists_stretch_but_not_compression():
    X, skin = triangle()
    for P in [X, X * 0.7, X * 0.75 + [3, 5, 1]]:
        energy, force, _ = skin.pressed(P)
        assert energy == 0
        assert not force.any()
    P = X * [1.5, 0.5, 1.0]
    energy, g, _ = skin.pressed(P)
    assert energy == pytest.approx((1.5**2 - 1) ** 2 / 8)
    assert np.allclose(g.sum(1), 0)
    assert not g[:, 2:].any()
    assert g[0, 1, 0] == pytest.approx(1.5 * (1.5**2 - 1) / 2)


@pytest.mark.parametrize("along,across", [(1.4, 1.4), (1.5, 0.8), (0.65, 1.5), (1.25, 1.35), (0.8, 0.9)])
def test_principal_stretches_have_the_derivatives_of_the_energy(along, across):
    X, skin = triangle()
    P = X * [along, across, 1.0]
    if along != across:
        P[1, 1] = 0.15
        P[2, 2] = 0.15
    a, g, K = skin.pressed(P)
    ref = skin._pressed(P, True)
    for got, want in zip((a, g, K), ref):
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12)
    assert np.allclose(K[0], K[0].T)
    assert np.linalg.eigvalsh(K[0]).min() > -1e-12
    h = 2e-6
    for j in range(9):
        d = np.zeros_like(P)
        d.flat[j] = h
        plus, gp, Hp = skin.pressed(P + d, False)
        minus, gm, Hm = skin.pressed(P - d, False)
        assert Hp is Hm is None
        assert (plus - minus) / (2 * h) == pytest.approx(g.flat[j], abs=1e-9)
        np.testing.assert_allclose((gp - gm).ravel() / (2 * h), K[0, j], rtol=1e-7, atol=1e-9)


def test_an_inactive_triangle_does_not_enter_the_local_solve():
    X, skin = triangle()
    assert skin.part(np.zeros(3, bool), np.arange(3)) is None
    local = skin.part(np.array([True, False, False]), np.array([2, 1, 0]))
    for a, b in zip(local.pressed(X[::-1] * 1.3), skin.pressed(X * 1.3)):
        np.testing.assert_allclose(a, b)


def test_tiny_shear_separates_the_directions_of_tension_and_compression(monkeypatch):
    from pipeline import native

    P, skin = triangle()
    P[1, 0] += 1e-10
    P[2, 0] = 3e-10
    P[2, 1] -= 1e-10
    fast = skin.pressed(P)
    monkeypatch.setattr(native, "compiled", lambda *_: None)
    for actual, expected in zip(fast, skin.pressed(P)):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
    assert skin.pressed(P, False)[2] is None
