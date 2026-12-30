import numpy as np
import pytest

from pipeline import build, fibres, pose, work
from tests.test_work import figure, m, moment, motions, torque  # noqa: F401

BENT, SEATED, KNEE = {"shin_r": {"flexion": 10}}, {"thigh_r": {"flexion": 70}}, {"shin_r": {"flexion": 50}}
BY_ANGLE = [
    ("thigh_r.flexion", BENT, ("hip", "-flexion"), (0, 110), ((0.958, 0.932), (0.697, 1.242))),
    ("thigh_r.flexion", BENT, ("hip", "flexion"), (-10, 70), ((0.738, -0.214), (0.650, -0.350))),
    ("shin_r.flexion", SEATED, ("knee", "-flexion"), (15, 110), ((1.258, 1.133), (1.187, 1.274))),
    ("shin_r.flexion", SEATED, ("knee", "flexion"), (0, 90), ((0.869, 0.522), (0.873, 0.635))),
    ("foot_r.dorsiflexion", KNEE, ("ankle", "-dorsiflexion"), (-20, 25), ((1.391, 0.408), (1.399, 0.424))),
    ("foot_r.dorsiflexion", KNEE, ("ankle", "dorsiflexion"), (-40, 20), ((1.510, -0.187), (1.079, -0.302))),
]


def test_fibres_pull_hardest_at_their_best_length():
    lengths = np.array([0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.4, 1.6])
    assert fibres.by_length(lengths) == pytest.approx([0.05, 0.30, 0.68, 0.84, 1.0, 0.79, 0.38, 0.12], abs=0.01)


@pytest.mark.parametrize("rotation, others, turn, span, men_and_women", BY_ANGLE)
def test_a_joint_is_as_much_weaker_off_its_best_angle_as_peoples(
    figure,  # noqa: F811
    motions,  # noqa: F811
    rotation,
    others,
    turn,
    span,
    men_and_women,
):
    joint, name = rotation.split(".")
    angles = np.linspace(*span, 12)
    ours = np.array([torque(figure, motions[0], {**others, joint: {name: a}}, *turn) for a in angles])
    theirs = np.mean([np.cos(narrow * (np.radians(angles) - best)) for narrow, best in men_and_women], axis=0)
    apart = ours / ours.mean() - theirs / theirs.mean()
    assert np.sqrt((apart**2).mean()) < 0.12, dict(zip(angles.round().tolist(), (ours / ours.max()).round(2).tolist()))


def test_a_line_keeps_the_least_share_of_its_force_and_one_without_fibres_all_of_it(figure):  # noqa: F811
    own, some = figure.fibres, np.isfinite(figure.fibres.reach)
    assert some.any() and not some.all()
    slack = own.force(own.best * 0.2) / own.newtons
    assert slack[some] == pytest.approx(own.least) and (slack[~some] == 1).all()
    assert (own.force(own.best) / own.newtons)[some] == pytest.approx(1, abs=1e-3)


@pytest.mark.parametrize("muscle", ["piriformis", "pectineus"])
def test_a_short_muscle_of_the_hip_has_lost_force_where_the_hip_is_bent_square(figure, motions, muscle):  # noqa: F811
    own, square = figure.body.strand_muscle == muscle, {"thigh": {"flexion": 90}, "shin": {"flexion": 90}}
    placed = [pose.world_matrices(figure.skeleton, motions[0].solve(spec), (0, 0, 0)) for spec in ({}, square)]
    standing, bent = (figure.fibres.force(figure.body.lengths(world))[own] for world in placed)
    assert (bent < 0.7 * standing).all()


def test_a_fibre_loses_force_as_it_shortens_faster_and_gains_as_it_gives_way():
    speeds = np.array([-1, -0.1, 0, 0.1])
    assert fibres.by_speed(speeds) == pytest.approx([0, 0.745, 1, 1.206], abs=0.002)


def test_the_pace_of_a_line_is_that_of_its_way_and_goes_on_over_the_seam_of_a_loop():
    way = 0.02 * np.arange(31)[:, None] / 30
    once = fibres.paces(way, loop=False)
    assert once[3:-3] == pytest.approx(0.02) and once[[0, -1]] == pytest.approx(0.01)
    round_and_round = np.sin(np.arange(31)[:, None] * 2 * np.pi / 30)
    paces = fibres.paces(round_and_round, loop=True)
    assert paces[0] == paces[-1] == pytest.approx(2 * np.pi, rel=0.07) and paces[15] == pytest.approx(-paces[0])


def test_lowering_the_body_costs_less_than_lifting_it_through_the_same_place(m, figure, motions):  # noqa: F811
    motion = motions[0].only([], ["squat"])
    (clip,) = build.sample_clips(m, motion)
    course = [(now.world[1, 1, 3], now) for _, now, _ in work.of_clip(figure, motion, clip)]
    lowest = min(range(len(course)), key=lambda k: course[k][0])
    between = np.linspace(course[lowest][0], course[0][0], 5)[1:-1]
    for height in between:
        down, up = (
            min(way, key=lambda one: abs(one[0] - height))[1].work()[0] for way in (course[:lowest], course[lowest:])
        )
        for muscle in ("vastus_lateralis", "gluteus_maximus"):
            assert 0.4 < down[muscle, "r"] / up[muscle, "r"] < 0.9, (height, muscle)


def test_a_pose_works_as_a_movement_that_stands_still(figure, moment):  # noqa: F811
    now = moment("knees_bent")
    still = work.Moment(figure, now.q, stands=True, pace=np.zeros(len(figure.newtons)))
    assert still.work()[0] == pytest.approx(now.work()[0], abs=1e-3)
