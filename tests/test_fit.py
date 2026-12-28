import numpy as np
import pytest
from scipy.optimize import least_squares

from pipeline import fit, pose


def problems(count=60):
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


def test_no_angles_about_two_axes_leave_less_than_the_least_and_the_best_of_them_leave_that():
    rng = np.random.default_rng(2)
    for axes, q, _ in [p for p in problems(120) if len(p[0]) == 2]:
        some = [fit.norm(fit.off(axes, q, theta)) for theta in rng.uniform(-180, 180, (200, 2)).tolist()]
        best = min(fit.norm(fit.off(axes, q, fit.angles(axes, q, seed))) for seed in ((0, 0), (90, 0), (0, 90)))
        assert min(some) > fit.least(axes, q) - 1e-9 and best == pytest.approx(fit.least(axes, q), abs=1e-7)


def test_a_rotation_that_two_axes_do_not_make_is_read_from_the_seed_that_all_of_them_would_pick(monkeypatch):
    rng = np.random.default_rng(3)
    axes = {"flexion": np.array([1.0, 0.0, 0.0]), "rotation": np.array([0.0, 0.8, 0.6])}
    near = [pose.qmul(pose.quat((1, 0, 0), a), pose.quat((0, 0, 1), b)) for a, b in rng.uniform(-60, 60, (20, 2))]
    found = [pose.decompose(axes, q) for q in near]
    pose._decomposed.cache_clear()
    monkeypatch.setattr(fit, "least", lambda axes, q: 0.0)  # which looks at every seed
    assert found == [pose.decompose(axes, q) for q in near]
    pose._decomposed.cache_clear()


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


ROUND = {  # axes as joints of the rig have them: of a hinge that also turns, of a ball, of the shoulder
    "knee": [(0.9986, 0.05, 0.018), (0.02, -0.9995, -0.024)],
    "hip": [(-1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.05, -0.998, 0.04)],
    "spine": [(1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)],
    "shoulder": [(0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (-0.18, -0.98, -0.04)],
}


@pytest.mark.parametrize("joint", ROUND)
def test_a_rotation_as_files_round_it_is_read_back_as_the_angles_nearest_to_rest(joint):
    # a hip at 11 degrees came back as -169: no solution met the rounded rotation, and the noise chose among them
    axes = {str(k): np.array(axis) / np.linalg.norm(axis) for k, axis in enumerate(ROUND[joint])}
    left_out = len(axes) == 4  # of four rotations the first stays 0
    rng = np.random.default_rng(4)
    for _ in range(40):
        given = dict(zip([*axes][left_out:], rng.uniform(-60, 60, len(axes) - left_out).tolist()))
        q = pose.IDENTITY
        for name, angle in given.items():
            q = pose.qmul(q, pose.quat(axes[name], angle))
        assert pose.decompose(axes, np.round(q, 7)) == pytest.approx(given, abs=1e-3)
        assert pose.decompose(axes, 0.9999999 * q) == pytest.approx(given, abs=1e-3)


ARM = {"0": (-45, 90), "1": (-130, 180), "2": (-40, 170), "3": (-110, 130)}


@pytest.mark.parametrize(
    "given",
    [
        {"1": -78.0, "2": 155.0, "3": 36.0},
        *({"1": 180.0, "2": a, "3": r} for a in (-20.0, 10.0) for r in (-55.0, 0.0, 80.0)),
    ],
)
def test_an_arm_within_its_limits_is_read_within_them(given):
    # straight overhead came back as -180, 50 degrees past the other end, and a limb that reaches began there
    axes = {str(k): np.array(axis) / np.linalg.norm(axis) for k, axis in enumerate(ROUND["shoulder"])}
    q = pose.IDENTITY
    for name, angle in given.items():
        q = pose.qmul(q, pose.quat(axes[name], angle))
    found = pose.decompose(axes, q, ARM)
    assert found == pytest.approx(given, abs=1e-3)
    assert all(ARM[name][0] - 1e-3 <= angle <= ARM[name][1] + 1e-3 for name, angle in found.items())
