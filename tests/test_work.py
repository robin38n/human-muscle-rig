import numpy as np
import pytest
from scipy.optimize import least_squares, linprog

from pipeline import anchors, build, model, placing, pose, props, tables, work
from pipeline.paths import BODIES, RIG, build_of
from tests.baked import DATA, quiet

G = work.GRAVITY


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

    for _ in range(200):
        other = np.clip(x + rng.normal(size=12) * rng.choice([1e-3, 1e-2, 0.1]), 0, up)
        assert cost(other) >= cost(x) - 1e-6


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
    lines, least = len(found.work), np.append(np.zeros(len(found.work)), 1)
    other = linprog(
        least,
        A_eq=np.column_stack([now.pull, np.zeros(len(now.pull))]),
        b_eq=now.pull @ found.work,
        A_ub=np.column_stack([np.eye(lines), -np.ones(lines)]),
        b_ub=np.zeros(lines),
    )
    assert figure.needs(found.work) - 1e-3 < other.fun < found.work.max()
    assert (figure.needs(found.work) > 1) == (name == "planche")


def test_the_fingers_hold_a_hanging_body_as_hard_with_the_elbows_bent_as_with_straight_arms(moment):
    names = ["chin_up_hang", "chin_up_15", "chin_up_50", "chin_up_mid", "chin_up_120"]
    straight, *bent = (moment(name).work()[0]["flexor_digitorum_profundus", "r"] for name in names)
    assert 0.8 * straight < min(bent) and max(bent) < 1.3 * straight


@pytest.mark.parametrize("axis", ["x", "y"])
def test_a_bar_pushes_the_soles_that_stand_on_it_and_nobody_hangs_from_it_by_them(m, figure, motions, axis):
    motion, sk = motions[0], m.skeleton
    soles = [motion.anchors[f"ball_{s}"] for s in "rl"]

    def falls(name):
        q, root = placing.place_pose(m, motion, name)
        root = root + np.array([0, 1.0, 0])
        world = np.asarray(pose.world_matrices(sk, q, root))
        middle = np.mean([sole.point(world) for sole in soles], axis=0)
        bar = props.Prop("bar", "cylinder", tuple(middle), axis=axis, radius=0.02, length=1.0)
        return work.Moment(figure, q, root, [(sole, bar.target(), "bar") for sole in soles], {"bar": bar}).work()[1]

    assert falls("handstand") and not falls("squat_stand")


def test_a_mirrored_pose_has_mirrored_work(moment):
    one, other = moment("arm_out").work()[0], moment("other_arm_out").work()[0]
    for muscle, side in one:
        assert one[muscle, side] == pytest.approx(other[muscle, "l" if side == "r" else "r"], abs=0.02), muscle


@pytest.mark.parametrize("name", ["crunch_top", "wall_sit", "supine_rest"])
def test_a_pose_alike_on_both_sides_has_work_alike_on_both_sides(moment, name):
    by, _ = moment(name).work()
    for muscle, side in by:
        assert by[muscle, side] == pytest.approx(by[muscle, "l" if side == "r" else "r"], abs=0.002), muscle


def test_a_body_that_leans_past_its_feet_falls(moment):
    assert moment("leaning").work()[1]


def test_in_the_air_nothing_works(figure, moment):
    standing = moment("rest")
    by, falls = work.Moment(figure, standing.q, (0, 0.5, 0)).work()
    assert not falls and not any(by.values())
    by, falls = work.Moment(figure, standing.q, (0, 0.5, 0), stands=True).work()
    assert not falls and by == pytest.approx(standing.work()[0], abs=1e-3)


def test_pushing_off_takes_more_than_standing_still(figure, moment):
    bent = moment("knees_bent")
    up = np.tile([0, 3.0, 0], (len(figure.mass_joint), 1))
    still, off = bent.work()[0], bent.work(up)[0]
    for muscle in ("vastus_lateralis", "gluteus_maximus", "erector_spinae"):
        assert off[muscle, "r"] > 1.2 * still[muscle, "r"]


@pytest.fixture(scope="module")
def loaded(m, figure, motions):
    def of(name, *loads):
        motion = next(motion for motion in motions if name in motion.poses)
        at = placing.place_pose(m, motion, name)
        held = [work.Load([motion.anchors[place] for place in places], *load) for places, *load in loads]
        return work.of_pose(figure, motion, name, *at, held)

    return of


def pushed(now, found, by):
    return sum(t.direction * f for t, f in zip(now.touches, found.forces, strict=True) if t.grip != -1 and by(t))


def pressed(now, joint):
    body, found = now.figure.body, now.solve()
    below, F = body.below[body.index[joint]], now.figure.mass_weight
    on, pulled = below[body.acts_on], (found.work * now.figure.newtons)[body.acts_for]
    pulls = (body._acting(now.world)[0] * pulled[:, None])[on].sum(0)
    weight = np.array([0, -G * F[below[now.figure.mass_joint]].sum(), 0])
    return np.linalg.norm(pulls + weight + pushed(now, found, lambda t: below[t.joint]))


@pytest.mark.parametrize("name, measured", [("push_up_top", 0.69), ("push_up_bottom", 0.75)])
def test_the_hands_carry_as_much_of_the_body_as_a_scale_under_them_shows(figure, moment, name, measured):
    now, arms = moment(name), figure.body.below[figure.body.index["forearm_r"]]
    arms = arms | figure.body.below[figure.body.index["forearm_l"]]
    carried = pushed(now, now.solve(), lambda t: arms[t.joint])[1]
    assert carried / (G * figure.mass_weight.sum()) == pytest.approx(measured, abs=0.04)


def test_two_kilograms_in_the_outstretched_hand_press_the_shoulder_about_twice_as_hard(figure, loaded):
    two = 2 * figure.mass_weight.sum() / 72
    empty, held = (pressed(loaded("arm_out", *load), "upper_arm_r") for load in ([], [(["palm_r"], two)]))
    assert 1.6 < held / empty < 2.4


def test_a_load_in_one_hand_is_held_by_the_other_side_of_the_trunk(loaded):
    right, left = (loaded("rest", ([f"palm_{s}"], 20)).work()[0] for s in "rl")
    for muscle in ("erector_spinae", "quadratus_lumborum", "external_oblique"):
        assert right[muscle, "l"] > max(0.03, 1.5 * right[muscle, "r"]), muscle
        assert right[muscle, "l"] == pytest.approx(left[muscle, "r"], abs=0.01), muscle


def test_a_load_in_one_hand_presses_the_loins_harder_than_its_halves_in_both(loaded):
    one, both = loaded("rest", (["palm_r"], 30)), loaded("rest", (["palm_r"], 15), (["palm_l"], 15))
    assert 1.4 < pressed(one, "spine_02") / pressed(both, "spine_02") < 2.2


def test_a_load_straight_below_the_shoulder_hangs_from_it_without_work(m, figure, motions):
    motion = motions[0]
    palm, shoulder = motion.anchors["palm_r"], figure.body.index["upper_arm_r"]

    def hanging(turned):
        arm = dict(zip(("flexion", "abduction"), map(float, turned), strict=True))
        q = motion.solve({"upper_arm_r": arm, "forearm_r": {"flexion": 5}})
        return q, np.asarray(pose.world_matrices(m.skeleton, q, (0, 0, 0)))

    def beside(turned):
        _, world = hanging(turned)
        return (palm.point(world) - world[shoulder, :3, 3])[[0, 2]]

    q, _ = hanging(least_squares(beside, [0, 0], diff_step=1e-3).x)
    now = work.Moment(figure, q, stands=True, loads=[work.Load([palm], 10)])
    assert 0.09 < pressed(now, "upper_arm_r") / (G * figure.mass_weight.sum()) < 0.18
    by, falls = now.work()
    assert not falls and max(v for (muscle, _), v in by.items() if muscle.startswith("deltoid")) < 0.05


def test_the_more_a_hand_holds_the_stronger_one_has_to_be(figure, loaded):
    needs = [figure.needs(loaded("arm_out", (["palm_r"], kg)).solve().work) for kg in (0, 1, 2, 5, 10, 20)]
    assert needs[0] == pytest.approx(figure.needs(loaded("arm_out").solve().work), abs=1e-4)
    assert np.all(np.diff(needs) > 0.02), needs


def test_a_load_pulls_with_its_weight_and_harder_as_it_is_lifted(figure, loaded):
    still = loaded("arm_out", (["palm_r"], 5)).solve().work
    pulled = loaded("arm_out", (["palm_r"], 0, (0, -5 * G, 0))).solve().work
    assert np.allclose(pulled, still, atol=1e-6)
    lifted = np.zeros((len(figure.mass_joint) + 1, 3))
    lifted[-1, 1] = G / 5
    heavier = loaded("arm_out", (["palm_r"], 6)).solve().work
    assert np.allclose(loaded("arm_out", (["palm_r"], 5)).solve(lifted).work, heavier, atol=1e-6)


def test_the_floor_carries_what_a_band_pulls_in_every_frame_of_a_clip(m, figure, motions):
    motion = motions[0].only([], ["squat"])
    (clip,) = build.sample_clips(m, motion)
    palms = [motion.anchors[f"palm_{s}"] for s in "rl"]

    def band(frame, world):
        return [work.Load(palms, force=-300 * np.mean([palm.point(world) for palm in palms], axis=0))]

    frames = [0, 20, 40, 60]
    held, free = (work.of_clip(figure, motion, clip, frames, **own) for own in ({"loads": band}, {}))
    for (_, now, speeding), (_, bare, other) in zip(held, free, strict=True):
        floor = pushed(now, now.solve(speeding), lambda t: t.load < 0) - pushed(bare, bare.solve(other), lambda t: True)
        assert floor[1] == pytest.approx(300 * now.middles[0, 1], abs=5)


def test_hands_may_push_and_pull_each_other_through_what_both_hold(figure, loaded):
    def cost(found):
        return (figure.body.share * (found.work**3 / 3 + work.SMALL * found.work**2 / 2)).sum()

    one = loaded("overhead_elbows_bent", (["palm_r", "palm_l"], 20))
    both = one.solve()
    halves = loaded("overhead_elbows_bent", (["palm_r"], 10), (["palm_l"], 10)).solve()
    assert cost(both) < 0.9 * cost(halves)
    assert pushed(one, both, lambda t: t.load == 0) == pytest.approx([0, -20 * G, 0], abs=0.1)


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


def test_her_strength_follows_from_his_by_the_volume_and_the_length_of_her_muscles():
    his, hers = (tables.read(RIG / "work.yaml")["bodies"][body]["strength"] for body in ("male", "female"))
    volume, length = 0.64, 0.925
    assert hers == pytest.approx(his * volume / length, abs=0.001)
