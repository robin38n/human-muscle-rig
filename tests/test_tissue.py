import numpy as np
import pytest

from tests.test_work import figure, m, moment, motions  # noqa: F401

HIP, KNEE, ANKLE = ("hip", "flexion"), ("knee", "flexion"), ("ankle", "dorsiflexion")


@pytest.mark.parametrize(
    "angles, turn, measured",
    [
        ({"thigh": {"flexion": 75}}, HIP, -30),
        ({"thigh": {"flexion": 90}}, HIP, -40),
        ({"thigh": {"flexion": 90}, "shin": {"flexion": 90}}, HIP, 0),
        ({"thigh": {"flexion": -20}}, HIP, 25),
        ({"thigh": {"flexion": 75}}, KNEE, 35),
        ({"thigh": {"flexion": 90}}, KNEE, 40),
        ({}, KNEE, 10),
        ({"shin": {"flexion": 120}}, KNEE, -12),
        ({"foot": {"dorsiflexion": 15}}, ANKLE, -27),
        ({"foot": {"dorsiflexion": 15}, "shin": {"flexion": 90}}, ANKLE, -4),
        ({"spine": {"flexion": 0}}, ("spine_01", "flexion"), 0),
        ({"spine": {"flexion": 18}}, ("spine_03", "flexion"), -120),
    ],
)
def test_stretched_tissue_pulls_as_measured(figure, motions, angles, turn, measured):  # noqa: F811
    part, what = turn
    back = part.startswith("spine")
    share = 1 if figure.skeleton.body == "male" else 77 / 120 if back else 0.77
    torques = figure.tissue.torques(motions[0].solve(angles))
    for side in ("",) if back else "rl":
        assert torques[figure.body.at[part, side, what]] == pytest.approx(measured * share, abs=1.5)


def test_the_muscles_of_the_lower_back_fall_quiet_at_the_end_of_a_relaxed_bend(moment):  # noqa: F811
    straight, double = (moment(name).work() for name in ("bent_forward", "bent_double"))
    assert not double[1]
    for muscle in ("erector_spinae", "deep_spinal_muscles", "quadratus_lumborum"):
        assert double[0][muscle, "r"] < 0.05
    assert straight[0]["erector_spinae", "r"] > 0.2


@pytest.mark.parametrize("name", ["rest", "leg_lifted", "knees_bent"])
def test_tissue_takes_load_off_the_muscles_and_puts_none_on_them(figure, moment, monkeypatch, name):  # noqa: F811
    now = moment(name)
    monkeypatch.setattr(figure.tissue, "moments", [])
    alone = type(now)(figure, now.q, stands=True).work()[0]
    for muscle, work in now.work()[0].items():
        assert work < alone[muscle] + 0.02, muscle


def test_what_tissue_carries_does_not_jump_as_a_leg_is_raised(figure, motions):  # noqa: F811
    degrees, most_a_degree = np.linspace(-30, 140, 341), 4
    carried = [figure.tissue.torques(motions[0].solve({"thigh_r": {"flexion": float(a)}})) for a in degrees]
    assert np.abs(np.diff(carried, axis=0)).max() < most_a_degree * np.diff(degrees)[0]
