"""How hard the muscles work (pipeline/work.py): the loads are met, and what works in a pose is what works in people who
hold it."""

import numpy as np
import pytest
from scipy.optimize import linprog

from pipeline import anchors, build, model, placing, pose, tables, work
from pipeline.paths import BODIES, build_of
from tests.baked import DATA, quiet

G = work.GRAVITY


# Newton metres that young men turned a joint with on a dynamometer (docs/sources.md): the pose, the part, the turn or
# the axis in the room (x to the left, y up, z to the front).
OUT, BENT = {"upper_arm_r": {"abduction": 60}}, {"forearm_r": {"flexion": 90}}
IN_FRONT, SEATED = {"upper_arm_r": {"flexion": 45}}, {"thigh_r": {"flexion": 85}, "shin_r": {"flexion": 60}}
PRONE = {**BENT, "radius_r": {"supination": -90}}
TORQUES = [
    (OUT, "shoulder", (0, 0, -1), 60),
    (OUT, "shoulder", (0, 0, 1), 90),
    (IN_FRONT, "shoulder", (-1, 0, 0), 63),
    (IN_FRONT, "shoulder", (1, 0, 0), 92),
    (BENT, "shoulder", (0, 1, 0), 59),
    (BENT, "shoulder", (0, -1, 0), 36),
    (BENT, "elbow", "flexion", 70),
    (BENT, "elbow", "-flexion", 53),
    (PRONE, "wrist", "flexion", 24),
    (PRONE, "wrist", "-flexion", 13),
    ({}, "hip", "flexion", 184),
    ({}, "hip", "-flexion", 326),
    ({}, "hip", "abduction", 185),
    ({}, "hip", "-abduction", 217),
    (SEATED, "knee", "flexion", 132),
    (SEATED, "knee", "-flexion", 242),
    ({}, "ankle", "dorsiflexion", 40),
    ({}, "ankle", "-dorsiflexion", 142),
    ({}, "spine_01", "-flexion", 336),
    ({}, "spine_02", "flexion", 147),
]


# ---- sharing a load


@pytest.mark.parametrize("seed", range(5))
def test_a_load_is_shared_at_the_least_cost(seed):
    rng = np.random.default_rng(seed)
    A, b = rng.normal(size=(4, 12)) * 20, rng.normal(size=4) * 30
    w, up, sigma = rng.uniform(0.01, 1, 12), np.where(np.arange(12) < 3, 0.1, 1e6), np.full(4, 0.5)
    power = np.where(np.arange(12) < 8, 3, 2)
    x, r, _ = work.share_load(A, b, w, up, sigma, power)
    assert np.allclose(A @ x + r, b, atol=1e-3) and (x >= 0).all() and (x <= up).all()

    def cost(x):
        small = np.where(power == 3, work.SMALL * x**2 / 2, 0)
        return (w * (x**power / power + small)).sum() + (((b - A @ x) / sigma) ** 2).sum() / 2

    for _ in range(200):  # no other way of sharing it is cheaper
        other = np.clip(x + rng.normal(size=12) * rng.choice([1e-3, 1e-2, 0.1]), 0, up)
        assert cost(other) >= cost(x) - 1e-6


# ---- on the built models, his and hers


@pytest.fixture(scope="module", params=BODIES)
def m(request):
    if not (build_of(request.param) / "model.pkl").exists():
        pytest.skip("build the model first")
    return model.build(quiet, request.param)


@pytest.fixture(scope="module")
def figure(m):
    return work.Figure(m)


@pytest.fixture(scope="module")
def motions(m):
    """The examples on this body, and poses that only stand on the floor."""
    standing = tables.read(DATA / "standing.yaml") | {"body": m.skeleton.body}
    return pose.Motion.of(m), pose.Motion(m.skeleton, standing, pose.Body(m), anchors.load(m.skeleton))


@pytest.fixture(scope="module")
def moment(m, figure, motions):
    made = {}

    def of(name):
        if name not in made:
            motion = next(motion for motion in motions if name in motion.poses)
            made[name] = work.of_pose(figure, motion, name, *placing.place_pose(m, motion, name))
        return made[name]

    return of


@pytest.mark.parametrize("angles, part, way, measured", TORQUES)
def test_a_joint_turns_as_hard_as_a_young_mans(m, figure, motions, angles, part, way, measured):
    if m.skeleton.body != BODIES[0]:
        pytest.skip("the men's")
    body = figure.body
    world = np.asarray(pose.world_matrices(m.skeleton, motions[0].solve(angles), (0, 0, 0)))
    U, C = body.axes(world)
    pull = body.arms(world, U, C) * body.strength
    if isinstance(way, str):
        along = pull[body.at[part, "" if part.startswith("spine") else "r", way.strip("-")]]
        along = -along if way.startswith("-") else along
    else:
        turns = [i for i, t in enumerate(body.turns) if (t.part, t.side) == (part, "r") and t.kind != "slide"]
        along = way @ U[turns].T @ pull[turns]
    assert 1 / 1.5 < np.maximum(along, 0).sum() / measured < 1.5


def test_the_floor_carries_a_figure_that_stands_at_ease_and_nothing_works_hard(figure, moment):
    at_ease = moment("rest")
    found = at_ease.solve()
    pushed = sum(t.direction * f for t, f in zip(at_ease.touches, found.forces, strict=True))
    assert pushed == pytest.approx([0, G * figure.mass_weight.sum(), 0], abs=2)
    by, falls = at_ease.work()
    assert not falls and max(by.values()) < 0.12


@pytest.mark.parametrize(
    "name, at_work, at_rest",
    [
        ("arm_out", ["deltoid_lateral_r"], ["deltoid_lateral_l", "latissimus_dorsi_r"]),
        ("arm_out", ["trapezius_upper_r"], ["trapezius_lower_l", "latissimus_dorsi_r"]),
        ("leg_lifted", ["gluteus_medius_l", "iliacus_r", "rectus_femoris_r"], ["gluteus_medius_r", "iliacus_l"]),
        ("knees_bent", ["vastus_lateralis", "gluteus_maximus", "erector_spinae"], ["rectus_abdominis", "iliacus"]),
        ("bent_forward", ["erector_spinae", "gluteus_maximus", "semimembranosus"], ["rectus_abdominis"]),
        ("heels_raised", ["soleus", "gastrocnemius_medial"], ["gluteus_maximus", "rectus_abdominis"]),
        ("squat_bottom", ["vastus_lateralis", "gluteus_maximus", "erector_spinae"], ["rectus_abdominis"]),
        ("push_up_bottom", ["pectoralis_major_sternocostal", "triceps_lateral"], ["latissimus_dorsi"]),
        ("planche", ["deltoid_anterior", "serratus_anterior"], ["trapezius_upper", "rhomboids", "latissimus_dorsi"]),
        ("chin_up_top", ["latissimus_dorsi", "flexor_digitorum_profundus"], ["triceps_lateral", "soleus"]),
        ("handstand_push_up_bottom", ["deltoid_anterior", "deltoid_lateral", "triceps_lateral"], ["latissimus_dorsi"]),
        ("crunch_top", ["rectus_abdominis"], ["erector_spinae", "gluteus_maximus"]),
        ("side_bend_left", ["external_oblique_r", "quadratus_lumborum_r"], ["external_oblique_l"]),
    ],
)  # fmt: skip
def test_what_holds_a_pose_is_what_works(moment, name, at_work, at_rest):
    by, falls = moment(name).work()

    def least(muscles, pick):
        return [pick(v for (m, s), v in by.items() if name in (m, f"{m}_{s}")) for name in muscles]

    working, resting = least(at_work, min), least(at_rest, max)
    assert not falls and min(working) > 0.04 and min(working) > 2 * max(resting), (working, resting)


@pytest.mark.parametrize("name", ["planche", "push_up_bottom", "chin_up_top"])
def test_nobody_weaker_holds_a_pose(figure, moment, name):
    now = moment(name)
    found = now.solve()
    lines, least = len(found.work), np.append(np.zeros(len(found.work)), 1)  # the least that the hardest line has to do
    other = linprog(
        least,
        A_eq=np.column_stack([now.pull, np.zeros(len(now.pull))]),
        b_eq=now.pull @ found.work,
        A_ub=np.column_stack([np.eye(lines), -np.ones(lines)]),
        b_ub=np.zeros(lines),
    )
    assert figure.needs(found.work) - 1e-3 < other.fun < found.work.max()
    assert (figure.needs(found.work) > 1) == (name == "planche")


def test_a_mirrored_pose_has_mirrored_work(moment):
    one, other = moment("arm_out").work()[0], moment("other_arm_out").work()[0]
    for muscle, side in one:
        assert one[muscle, side] == pytest.approx(other[muscle, "l" if side == "r" else "r"], abs=0.02), muscle


@pytest.mark.parametrize("name", ["crunch_top", "wall_sit", "supine_rest"])
def test_a_pose_alike_on_both_sides_has_work_alike_on_both_sides(moment, name):
    """Of two points of the back that mirror each other one was left out: 0.05 between the sides of a crunch."""
    by, _ = moment(name).work()
    for muscle, side in by:
        assert by[muscle, side] == pytest.approx(by[muscle, "l" if side == "r" else "r"], abs=0.002), muscle


def test_a_body_that_leans_past_its_feet_falls(moment):
    assert moment("leaning").work()[1]


def test_in_the_air_nothing_works(figure, moment):
    standing = moment("rest")
    by, falls = work.Moment(figure, standing.q, (0, 0.5, 0)).work()
    assert not falls and not any(by.values())
    by, falls = work.Moment(figure, standing.q, (0, 0.5, 0), stands=True).work()  # a still pose is not in the air
    assert not falls and by == pytest.approx(standing.work()[0], abs=1e-3)


def test_pushing_off_takes_more_than_standing_still(figure, moment):
    bent = moment("knees_bent")
    up = np.tile([0, 3.0, 0], (len(figure.mass_joint), 1))
    still, off = bent.work()[0], bent.work(up)[0]
    for muscle in ("vastus_lateralis", "gluteus_maximus", "erector_spinae"):
        assert off[muscle, "r"] > 1.2 * still[muscle, "r"]


def test_the_legs_work_most_at_the_bottom_of_a_squat(m, figure, motions):
    motion = motions[0].only([], ["squat"])
    (clip,) = build.sample_clips(m, motion)
    course = [(now.world[1, 1, 3], now.work(speeding)[0]) for _, now, speeding in work.of_clip(figure, motion, clip)]
    for muscle in ("vastus_lateralis", "gluteus_maximus"):
        low = max(course, key=lambda c: c[1][muscle, "r"])[0]
        assert low < min(h for h, _ in course) + 0.1


def test_the_muscles_that_have_work_are_those_of_the_figure(m, figure):
    named = {muscle for muscle, _ in figure.by_muscle(np.zeros(len(figure.newtons)))} - figure.body.hidden
    assert named <= {i.structure.id for i in m.instances}
