import numpy as np
import pytest

from pipeline.tissue import sheet

from .evaluated import layer


def triangle():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    F = np.array([[0, 1, 2]])
    return V, sheet.Membrane.of(sheet.Sheet.of(V, F, 0.1, 20.0))


def _slopes(skin, P, h):
    ways = h * np.eye(9).reshape(9, 3, 3)
    ends = [(layer(skin, P + d, False), layer(skin, P - d, False)) for d in ways]
    energy = np.array([a[0] - b[0] for a, b in ends]) / (2 * h)
    return energy.reshape(3, 3), np.array([(a[1] - b[1]).ravel() for a, b in ends]) / (2 * h)


def test_a_membrane_resists_stretch_but_not_compression():
    X, skin = triangle()
    for P in [X, X * 0.7, X * 0.75 + [3, 5, 1]]:
        energy, force, _ = layer(skin, P)
        assert energy == 0
        assert not force.any()
    P = X * [1.5, 0.5, 1.0]
    energy, g, _ = layer(skin, P)
    assert energy == pytest.approx((1.5**2 - 1) ** 2 / 8)
    assert np.allclose(g.sum(0), 0)
    assert not g[2].any()
    assert g[1, 0] == pytest.approx(1.5 * (1.5**2 - 1) / 2)


@pytest.mark.parametrize("along,across", [(1.4, 1.4), (1.5, 0.8), (0.65, 1.5), (1.25, 1.35), (0.8, 0.9)])
def test_principal_stretches_have_the_derivatives_of_the_energy(along, across):
    X, skin = triangle()
    P = X * [along, across, 1.0]
    if along != across:
        P[1, 1] = 0.15
        P[2, 2] = 0.15
    _, g, K = layer(skin, P)
    assert np.allclose(K[0], K[0].T) and not K[0, 9:].any()
    assert np.linalg.eigvalsh(K[0]).min() > -1e-12
    force, bend = _slopes(skin, P, 2e-6)
    np.testing.assert_allclose(force, g, atol=1e-9)
    np.testing.assert_allclose(bend, K[0, :9, :9], rtol=1e-7, atol=1e-9)


def test_an_inactive_triangle_does_not_enter_the_local_solve():
    X, skin = triangle()
    assert skin.part(np.zeros(3, bool), np.arange(3)) is None
    local = skin.part(np.array([True, False, False]), np.array([2, 1, 0]))
    (one, g, H), (other, k, K) = layer(local, X[::-1] * 1.3), layer(skin, X * 1.3)
    assert one == pytest.approx(other) and np.allclose(g[::-1], k) and np.allclose(H, K)


def test_tiny_shear_separates_the_directions_of_tension_and_compression():
    P, skin = triangle()
    P[1, 0] += 1e-10
    P[2, 0] = 3e-10
    P[2, 1] -= 1e-10
    _, g, K = layer(skin, P)
    assert g.any() and np.linalg.eigvalsh(K[0]).min() > -1e-12
    np.testing.assert_allclose(_slopes(skin, P, 1e-12)[1], K[0, :9, :9], atol=1e-3 * np.abs(K).max())
