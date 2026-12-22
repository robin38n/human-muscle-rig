import numpy as np
import pytest
from scipy.optimize import least_squares

from pipeline import fit, pose


def problems(count=300):
    """Axes of a joint, a rotation and a start: one the axes can make, any other, and starts near and far from it."""
    rng = np.random.default_rng(1)
    for k in range(count):
        axes = rng.normal(size=(1 + k % 4, 3))
        axes = [tuple(a) for a in (axes / np.linalg.norm(axes, axis=1, keepdims=True)).tolist()]
        made = fit.compose(axes, rng.uniform(-150, 150, len(axes)).tolist())
        other = rng.normal(size=4)
        q = made if k % 3 else tuple((other / np.linalg.norm(other)).tolist())
        yield axes, q, tuple(rng.choice((0.0, -90.0, 90.0), len(axes)).tolist())


def test_a_fit_ends_on_the_bits_that_scipys_least_squares_ends_on():
    for axes, q, seed in problems():
        found = least_squares(lambda theta: np.array(fit.off(axes, q, theta.tolist())), seed,  # noqa: B023
                              xtol=fit.TOLERANCE, ftol=fit.TOLERANCE, gtol=fit.TOLERANCE)  # fmt: skip
        assert fit.angles(axes, q, seed) == found.x.tolist()


def test_the_rotation_composed_on_plain_numbers_is_that_of_the_poses():
    for axes, _, seed in problems(40):
        out = pose.IDENTITY
        for axis, angle in zip(axes, seed):
            out = pose.qmul(out, pose.quat(axis, angle + 7.5))
        assert fit.compose(axes, [angle + 7.5 for angle in seed]) == pytest.approx(out, abs=1e-15)


def test_a_rotation_read_back_is_worked_out_once_for_the_same_axes_and_numbers(monkeypatch):
    axes = {"flexion": np.array([1.0, 0.0, 0.0]), "rotation": np.array([0.0, 1.0, 0.0])}
    q = pose.qmul(pose.quat((1, 0, 0), 30), pose.quat((0, 1, 0), -20))
    pose._decomposed.cache_clear()
    calls, angles = [], fit.angles
    monkeypatch.setattr(fit, "angles", lambda *args: calls.append(1) or angles(*args))
    first, again = pose.decompose(axes, q), pose.decompose(axes, q.copy())
    assert len(calls) == 1 and first == again == pytest.approx({"flexion": 30, "rotation": -20})
