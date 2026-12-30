import itertools

import numpy as np
import pytest

from pipeline import pose


def composed(axes, angles):
    q = pose.IDENTITY
    for name, angle in angles.items():
        q = pose.qmul(q, pose.quat(axes[name], angle))
    return q


def left(axes, q, angles):
    made = composed(axes, angles)
    return min(np.linalg.norm(made - q), np.linalg.norm(made + q))


def some_axes(rng, count):
    axes = rng.normal(size=(count, 3))
    return dict(enumerate(axes / np.linalg.norm(axes, axis=1, keepdims=True)))


@pytest.mark.parametrize("count", [1, 2, 3])
def test_no_other_angles_come_nearer_to_a_rotation_than_those_read_from_it(count):
    rng = np.random.default_rng(count)
    for k in range(40):
        axes, made = some_axes(rng, count), k % 2
        q = composed(axes, dict(enumerate(rng.uniform(-170, 170, count)))) if made else rng.normal(size=4)
        q = q / np.linalg.norm(q)
        found = left(axes, q, pose.decompose(axes, q))
        assert found < (1e-12 if made else 2)
        others = (left(axes, q, dict(enumerate(angles))) for angles in rng.uniform(-180, 180, (300, count)))
        assert min(others) > found - 1e-12


ROUND = {
    "knee": [(0.9986, 0.05, 0.018), (0.02, -0.9995, -0.024)],
    "hip": [(-1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.05, -0.998, 0.04)],
    "spine": [(1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)],
    "shoulder": [(0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (-0.18, -0.98, -0.04)],
}


@pytest.mark.parametrize("joint", ROUND)
def test_a_rotation_as_files_round_it_is_read_back_as_the_angles_nearest_to_rest(joint):
    axes = {str(k): np.array(axis) / np.linalg.norm(axis) for k, axis in enumerate(ROUND[joint])}
    left_out = len(axes) == 4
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
    axes = {str(k): np.array(axis) / np.linalg.norm(axis) for k, axis in enumerate(ROUND["shoulder"])}
    q = pose.IDENTITY
    for name, angle in given.items():
        q = pose.qmul(q, pose.quat(axes[name], angle))
    found = pose.decompose(axes, q, ARM)
    assert found == pytest.approx(given, abs=1e-3)
    assert all(ARM[name][0] - 1e-3 <= angle <= ARM[name][1] + 1e-3 for name, angle in found.items())


def arm_axes():
    return {str(k): np.array(axis) / np.linalg.norm(axis) for k, axis in enumerate(ROUND["shoulder"])}


def within(angles, ends, least=1e-3):
    return all(ends[name][0] - least <= angle <= ends[name][1] + least for name, angle in angles.items())


def test_an_arm_that_two_sets_of_angles_turn_alike_is_read_on_the_side_where_rest_lies():
    axes = arm_axes()
    for flexion, abduction, rotation in itertools.product((-40, 100, 160), (20, 45), (-60, 60)):
        q = composed(axes, {"1": flexion, "2": abduction, "3": rotation})
        found = pose.decompose(axes, q, ARM)
        assert found == pytest.approx({"1": flexion, "2": abduction, "3": rotation}, abs=1e-9)
        too_far = {**ARM, "1": (-130, 90)}
        found = pose.decompose(axes, q, too_far)
        assert left(axes, q, found) < 1e-12 and (flexion < 90 or found["2"] > 90 or "0" in found)


def test_an_arm_without_limits_is_read_by_the_angles_that_turn_it_least():
    axes = arm_axes()
    for flexion, abduction, rotation in itertools.product((-35, 0, 45), (25, 115), (-20, 0, 35)):
        given = {"1": flexion, "2": abduction, "3": rotation}
        assert pose.decompose(axes, composed(axes, given)) == pytest.approx(given, abs=1e-9)


def test_an_arm_turns_by_as_little_of_its_fourth_rotation_as_brings_the_others_within_their_limits():
    axes, needed, rng = arm_axes(), 0, np.random.default_rng(5)
    for given in rng.uniform([low for low, _ in ARM.values()], [high for _, high in ARM.values()], (300, 4)):
        q = composed(axes, dict(zip(ARM, given)))
        found = pose.decompose(axes, q, ARM)
        assert left(axes, q, found) < 1e-12 and within(found, ARM)
        if "0" in found:
            needed += 1
            less = abs(found["0"]) - 0.01
            assert not within(pose.decompose(axes, q, {**ARM, "0": (-less, less)}), ARM)
    assert needed > 20


def test_a_shake_of_the_last_digits_never_turns_the_angles_over():
    axes, rng = arm_axes(), np.random.default_rng(6)
    for given in rng.uniform([low for low, _ in ARM.values()], [high for _, high in ARM.values()], (200, 4)):
        q = composed(axes, dict(zip(ARM, given)))
        found = pose.decompose(axes, q, ARM)
        for shake in rng.uniform(-1e-13, 1e-13, (4, 4)):
            assert pose.decompose(axes, q + shake, ARM) == pytest.approx(found, abs=1e-6)
