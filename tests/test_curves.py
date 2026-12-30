import numpy as np
import pytest
from scipy.interpolate import CubicSpline, PchipInterpolator

from pipeline import curves

KNOTS = np.cumsum(np.random.default_rng(1).random(9))
AT = np.linspace(KNOTS[0] - 1, KNOTS[-1] + 1, 700).reshape(7, 100)
VALUES = {
    "loose": np.random.default_rng(2).normal(size=9),
    "rising": np.sort(np.random.default_rng(3).normal(size=9)),
    "level in places": np.array([0.0, 0.0, 1.0, 1.0, -1.0, 2.0, 2.0, 3.0, 0.0]),
}


@pytest.mark.parametrize("many", [2, 3, 4, 9])
@pytest.mark.parametrize("values", VALUES.values(), ids=list(VALUES))
def test_a_monotone_curve_is_that_of_scipy(many, values):
    expected = PchipInterpolator(KNOTS[:many], values[:many])
    found = curves.monotone(KNOTS[:many], values[:many])
    assert np.allclose(found(AT), expected(AT), rtol=1e-13, atol=1e-13)
    assert np.array_equal(found(KNOTS[: many - 1]), values[: many - 1])


def test_a_monotone_curve_does_not_pass_the_values_it_goes_through():
    values = VALUES["level in places"]
    within = np.linspace(KNOTS[0], KNOTS[-1], 4000)
    piece = np.searchsorted(KNOTS, within, "right").clip(1, len(KNOTS) - 1) - 1
    found = curves.monotone(KNOTS, values)(within)
    assert (found >= np.minimum(values[piece], values[piece + 1]) - 1e-12).all()
    assert (found <= np.maximum(values[piece], values[piece + 1]) + 1e-12).all()


@pytest.mark.parametrize("many", [2, 3, 4, 5, 9])
@pytest.mark.parametrize("periodic", [False, True])
def test_a_spline_is_that_of_scipy(many, periodic):
    values = np.random.default_rng(many).normal(size=(many, 4, 3))
    if periodic:
        values[-1] = values[0]
    expected = CubicSpline(KNOTS[:many], values, bc_type="periodic" if periodic else "natural")
    found = curves.spline(KNOTS[:many], values, periodic)
    assert found(AT).shape == (*AT.shape, 4, 3)
    assert np.allclose(found(AT), expected(AT), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(("knots", "values"), [([0, 0], [1, 2]), ([1, 0], [1, 2]), ([0], [1]), ([0, 1, 2], [1, 2])])
def test_a_curve_over_knots_that_do_not_rise_is_refused(knots, values):
    for make in (curves.monotone, curves.spline):
        with pytest.raises(ValueError, match="knots that rise"):
            make(knots, values)


def test_a_periodic_curve_ends_where_it_begins():
    with pytest.raises(ValueError, match="ends on the value"):
        curves.spline([0, 1, 2], [0.0, 1.0, 2.0], periodic=True)
