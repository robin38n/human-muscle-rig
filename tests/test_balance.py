"""Balance (ADR 20, 28, 34, 41): the centre of mass of a table of segments, the support of what holds the figure, and
the check on the examples, on squats of two poses, on figures that sit or lie, and on figures a bar holds, at rest and
moving."""

import copy
import json

import numpy as np
import pytest
import yaml

from pipeline import anchors, bake, balance, build, lite, model, pose, verify
from pipeline.paths import BUILD, DIST, RIG, ROOT

pickled = pytest.mark.skipif(
    not ((BUILD / "model.pkl").exists() and (DIST / "human-muscle-rig.json").exists()), reason="build the model first"
)

# ---- the polygon

SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


def test_the_hull_of_points_is_their_outline_counterclockwise():
    points = np.vstack([SQUARE[[2, 0, 3, 1]], [[0.5, 0.5], [0.2, 0.9]]])
    corners = balance.hull(points)
    assert sorted(map(tuple, corners)) == sorted(map(tuple, SQUARE))
    edge = np.roll(corners, -1, axis=0) - corners
    assert (edge[:, 0] * np.roll(edge, -1, axis=0)[:, 1] - edge[:, 1] * np.roll(edge, -1, axis=0)[:, 0] > 0).all()


@pytest.mark.parametrize(
    "point, inside",
    [((0.5, 0.5), 0.5), ((0.9, 0.5), 0.1), ((0.25, 0.75), 0.25), ((1.5, 0.5), -0.5), ((-0.2, 2.0), -1.0)],
)
def test_a_point_lies_inside_a_polygon_by_its_distance_to_the_nearest_edge_line(point, inside):
    assert balance.inside(balance.hull(SQUARE), np.array(point)) == pytest.approx(inside)


def test_points_without_area_have_no_support():
    line = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    assert len(balance.hull(line)) == 0 and balance.inside(balance.hull(line), np.array([1.0, 0.0])) == -np.inf


# ---- what holds the figure (ADR 41)

BAR = np.array([[-0.2, 0.0], [0.2, 0.0]])  # two hands on a bar along x, seen from above


@pytest.mark.parametrize(
    "point, inside, way",
    [
        ((0.5, 0.7), 0.3, (0.0, 1.0)),  # a support with area as before, and the way out nearest the point
        ((1.5, 0.5), -0.5, (1.0, 0.0)),
        ((0.9, 0.2), 0.1, (1.0, 0.0)),
    ],
)
def test_a_support_with_area_says_how_far_inside_and_the_way_out(point, inside, way):
    d, out = balance.within(SQUARE, np.array(point))
    assert d == pytest.approx(inside) and np.allclose(out, way)


def test_two_hands_on_a_bar_carry_on_the_line_between_them_and_one_hand_at_its_point():
    d, out = balance.within(BAR, np.array([0.05, -0.312]))
    assert d == pytest.approx(-0.312) and np.allclose(out, (0.0, -1.0))  # 312 mm off the bar's upright plane
    assert balance.within(BAR, np.array([0.0, 0.0]))[0] == pytest.approx(0.0)  # on it: nothing inside a line
    d, _ = balance.within(BAR, np.array([0.5, 0.0]))
    assert d == pytest.approx(-0.3)  # beyond a hand along the bar: off its end
    d, _ = balance.within(BAR[:1], np.array([-0.2, 0.04]))
    assert d == pytest.approx(-0.04)  # one hand: the plumb line through it


def test_hands_on_bars_at_different_heights_hold_a_turn_in_the_directions_they_span():
    level = [(np.array([-0.2, 2.3, 0.0]), 2.3), (np.array([0.2, 2.3, 0.0]), 2.3)]
    assert balance.spans(level) == []  # one level bar: no turn
    pole = [(np.array([0.0, 1.9, 0.0]), 1.9), (np.array([0.0, 1.2, 0.0]), 1.2)]
    assert len(balance.spans(pole)) == 2  # one hand over the other on a pole: a flag is answered anywhere
    assert balance.within(BAR, np.array([3.0, -2.0]), balance.spans(pole))[0] == np.inf
    apart = [(np.array([0.0, 2.3, 0.0]), 2.3), (np.array([0.0, 1.5, 0.4]), 1.5)]  # a high bar and a low one
    (across,) = balance.spans(apart)
    assert np.allclose(np.abs(across), (0.0, 1.0))  # a turn along the line between them, not across it
    d, _ = balance.within(np.array([[0.0, 0.0], [0.0, 0.4]]), np.array([0.1, 3.0]), [across])
    assert d == pytest.approx(-0.1)


def test_a_hand_round_a_bar_and_a_place_on_an_upright_face_hold_a_turn_the_way_the_face_pushes():
    bar = [(np.array([0.1, 2.3, 0.0]), 2.3)]
    below = [(np.array([0.74, 1.3, -0.07]), np.array([-1.0, 0.0]))]  # a palm on a face that pushes towards -x
    (way,) = balance.pushes(bar, below)
    assert np.allclose(way, (-1.0, 0.0))  # the face below the hand: beyond the support the way the face pushes
    above = [(np.array([0.74, 2.5, -0.07]), np.array([-1.0, 0.0]))]
    assert np.allclose(balance.pushes(bar, above)[0], (1.0, 0.0))  # above it: the other way
    level = [(np.array([0.74, 2.305, -0.07]), np.array([-1.0, 0.0]))]
    assert balance.pushes(bar, level) == []  # at the hand's height: no turn
    support = np.array([[0.1, 0.0], [0.74, 0.0], [0.74, -0.14]])
    d, _ = balance.within(support, np.array([-0.15, -0.04]), (), [way])
    assert d == pytest.approx(0.04)  # inside: beyond the hand towards -x, 40 mm from the strip's edge
    d, _ = balance.within(support, np.array([1.0, -0.04]), (), [way])
    assert d == pytest.approx(-0.26)  # beyond the face the other way: off by its distance


def test_momentum_towards_the_support_carries_the_centre_of_mass_over_its_edge_with_just_the_energy_it_needs():
    """A point mass 0.2 m beyond the edge of a support and 0.8 m above it, turning about the edge: the energy that just
    lifts it over the edge reads 0, more reads inside, less outside, turning away the distance at rest."""
    mass = type("Point", (), {"mass": np.array([1.0])})()  # one segment: two points of half its mass
    centre = np.array([-0.2, 0.8, 0.5])
    R = np.hypot(0.2, 0.8)
    speed = np.sqrt(2 * 9.81 * (R - 0.8))  # the turn's energy lifts it by R - 0.8
    along = np.array([0.8, 0.2, 0.0]) / R  # square to the line from the edge, towards the support over the top
    points = np.array([centre, centre])
    for factor, want in ((1.0, 0.0), (1.2, None), (0.8, None), (-1.0, -0.2)):
        d, out = balance.carried(mass, centre, points, np.array([along, along]) * speed * factor, 0.0, SQUARE, ())
        assert np.allclose(out, (-1.0, 0.0))
        if want is not None:
            assert d == pytest.approx(want, abs=1e-9), factor
        else:
            assert (d > 0) if factor > 1 else (-0.2 < d < 0), (factor, d)


# ---- the table and the centre of mass


def test_the_masses_are_percent_of_the_body_and_every_segment_is_cited():
    data = yaml.safe_load((RIG / "balance.yaml").read_text())
    paired = ("upper_arm", "forearm", "hand", "thigh", "shank", "foot")
    assert sum(s["mass"] * (2 if n in paired else 1) for n, s in data["segments"].items()) == pytest.approx(
        100, abs=0.01
    )
    assert all(0 < s["com"] < 100 for s in data["segments"].values())
    assert "de Leva 1996" in (RIG / "balance.yaml").read_text()


@pytest.fixture(scope="module")
def models():
    return model.build(lambda *_: None), lite.build(lambda *_: None)


def exact_centre(light, q, root):
    """Centre of the solid the lighter model's closed surface bounds, posed (signed tetrahedra, uniform density)."""
    sk = light.skeleton
    layer = light.layers["body"]
    V = pose.skin(
        layer.V.astype(np.float64),
        layer.joints,
        layer.weights,
        pose.skin_matrices(sk, pose.world_matrices(sk, q, root)),
    )
    a, b, c = (V[layer.F[:, i]] for i in range(3))
    v = np.einsum("ij,ij->i", a, np.cross(b, c))
    return (v[:, None] * (a + b + c)).sum(axis=0) / (4 * v.sum())


@pickled
def test_the_centre_of_mass_lies_within_a_centimetre_of_the_volume_method_on_the_examples(models):
    m, light = models
    _, _, poses, clips = verify.written(m)
    mass = balance.Mass(m.skeleton)
    frames = [(w, q, r) for w, q, r, *_ in poses if w in ("pose stand", "pose squat_stand", "pose squat_bottom")]
    squat = next(c for c in clips if c[0] == "squat")
    frames += [(f"squat {f}", squat[1][f], squat[2][f]) for f in (0, 24, 48, 72)]
    assert len(frames) == 7
    for where, q, root in frames:
        seen = mass.centre(pose.world_matrices(m.skeleton, q, root)) - exact_centre(light, q, root)
        assert np.abs(seen[[0, 2]]).max() < 0.012, where


@pickled
def test_the_ends_of_the_head_and_the_foot_are_where_the_lighter_model_has_them(models):
    m, light = models
    sk, layer = m.skeleton, light.layers["body"]
    data = yaml.safe_load((RIG / "balance.yaml").read_text())["points"]
    dominant = layer.joints[np.arange(len(layer.V)), layer.weights.argmax(axis=1)]
    head = layer.V[dominant == sk.index("head")]
    assert sk.positions[sk.index("head")][1] + data["head_top"]["at"][1] == pytest.approx(head[:, 1].max(), abs=0.002)
    named = anchors.load(sk)
    heel = sk.positions[sk.index("foot_r")] + named["heel_r"].offset
    ball = sk.positions[sk.index("toes_r")] + named["ball_r"].offset
    along = (ball - heel) * [1, 0, 1]
    along /= np.linalg.norm(along)
    foot = layer.V[np.isin(dominant, [sk.index("foot_r"), sk.index("toes_r")])]
    reach = (foot - heel) @ along
    for end, want in (("foot_rear", reach.min()), ("foot_tip", reach.max())):
        at = sk.positions[sk.index("foot_r")] + data[end]["at"]
        assert (at - heel) @ along == pytest.approx(want, abs=0.002), end


# ---- the check on the examples


STANDING = {
    "rest",
    "stand",
    "t_pose",
    "arms_overhead",
    "side_bend_left",
    "doorway_stretch",
    "squat_bottom",
    "deep_lunge",
}


@pickled
def test_the_poses_on_the_floor_are_judged_on_all_that_touches_it_those_lying_on_the_trunk_too(models):
    m, light = models
    named, setups, poses, _ = verify.written(m)
    judged, held, left_out = {}, {}, {}
    for p in poses:
        least, counts = balance.judge(m, named, [p], [], light, setups=setups)
        name = p[0].removeprefix("pose ")
        if counts[balance.KINDS[1]]:
            held[name] = least[balance.KINDS[1]][0]
        elif counts["judged"]:
            judged[name] = least[balance.KINDS[0]][0]
        else:
            left_out[name] = next(reason for reason, n in counts.items() if n)
    assert STANDING <= set(judged)
    assert all(judged[name] > 0.02 for name in STANDING), judged  # as before ADR 28: the deep lunge's 22.9 mm the least
    # on hands, knees, the seat and the legs (ADR 28)
    assert {"handstand", "plank", "planche", "half_kneeling_stretch", "front_split", "side_split", "pancake"} <= set(
        judged
    )
    assert all(least > 0.015 for least in judged.values()), judged  # the planche's 19.6 mm the least
    assert judged["wall_sit"] > 0.1  # on the floor and against the wall since ADR 41: between feet and back
    assert {"chin_up_hang", "ring_hang", "ring_support", "band_hang"} <= set(held)  # since ADR 41
    assert all(d > -balance.HELD for d in held.values()), held  # ring_support's 26.1 mm off the most
    assert left_out["human_flag"] == "in the air"
    # on the back since ADR 34: supine_rest and crunch_top rest where they roll to, the bridge on its upper back and
    # feet
    assert all(judged[name] > 0.08 for name in ("supine_rest", "crunch_top", "glute_bridge")), judged
    lunge = next(p for p in poses if p[0] == "pose deep_lunge")
    assert set(lunge[4]) == {"heel_r", "ball_r", "ball_l", "toes_l"}  # both feet, the back one on its ball


@pickled
def test_the_examples_pass_with_room_and_the_frames_left_out_are_counted(models):
    m, light = models
    named, setups, poses, clips = verify.written(m)
    least, counts = balance.judge(m, named, poses, clips, light, setups=setups)
    d, where, _ = least[balance.KINDS[0]]
    assert d > 0.015, where  # the least is the planche's, 19.6 mm
    # the push-ups and the handstand push-up as well since ADR 28, the crunch since ADR 34
    assert counts["judged"] > 520
    assert counts["in the air"] >= 20  # jumping_jack
    assert counts[balance.KINDS[1]] > 85  # the chin-up's frames and the poses on the bar and the rings since ADR 41
    d, where, _ = least[balance.KINDS[1]]
    assert d > -balance.HELD, where
    ok, detail = balance.check(m, named, setups, poses, clips, light)
    assert ok and detail.startswith(f"{counts['judged']} poses and frames judged, "), detail


# ---- squats of two poses and a pose leaning back, from files

TWO = """
poses:
  my_stand:
    hold: {heel: floor, ball: floor}
    reach: [thigh]
    thigh: {abduction: 5, rotation: 5}
    foot: {inversion: 4}
    upper_arm: {flexion: 80}
    forearm: {flexion: 6}
    radius: {supination: -160}
  my_bottom:
    base: my_stand
    thigh: {flexion: 96, abduction: 15, rotation: 9}
    shin: {flexion: 98, rotation: -24}
    foot: {dorsiflexion: 34, inversion: 9}
    upper_arm: {flexion: 105, rotation: -30}
    radius: {supination: -130}
    neck: {flexion: -6}
clips:
  my_squat:
    loop: true
    keys:
      - [0.0, my_stand]
%s      - [1.6, my_bottom]
      - [1.9, my_bottom]
%s      - [3.2, my_stand]
"""
HALFWAY = ("      - [0.8, squat_50, {pass: true}]\n", "      - [2.55, squat_50, {pass: true}]\n")
LEANING = """
poses:
  leaning_back:
    base: stand
    hold: {heel: floor, ball: floor}
    pelvis: {flexion: -20}
    spine: {flexion: [-8, -8, -6, -6, -4]}
"""
LEANING_UNHELD = LEANING.replace("    hold: {heel: floor, ball: floor}\n", "").replace("leaning_back", "leaning_free")
UPRIGHT = "poses: {upright: {base: stand, hold: {heel: floor, ball: floor}}}"
ON_THE_FLOOR = """
poses:
  on_its_side:   # the survey's sleeper: on its left side, set down by its lowest point, which is a foot
    root: {side_bend: 90}
    thigh: {flexion: 60}
    shin: {flexion: 100}
    upper_arm_l: {flexion: 90, rotation: -60}
    forearm_l: {flexion: 90}
    upper_arm_r: {flexion: 60}
    forearm_r: {flexion: 90}
  on_its_side_held:
    base: on_its_side
    hold: {body: floor}
  seated:
    hold: {seat: floor, heel: floor}
    pelvis: {flexion: 10}
    thigh: {flexion: 100}
    upper_arm: {flexion: 90}
    foot: {dorsiflexion: 5}
"""


def balance_of(m, light, path):
    """balance.judge of the poses and clips of a motion file, read on top of the examples and placed."""
    sk = m.skeleton
    motion = pose.Motion(sk, [RIG / "motion", path], body=pose.Body(m), anchors=anchors.load(sk))
    own = pose.load(path)
    motion = motion.only(own["poses"], own["clips"])
    poses = []
    for name in own["poses"]:
        q, root = anchors.place_pose(m, motion, name)
        poses.append((f"pose {name}", q, root, *anchors.pose_hold(motion, name)))
    clips = [(c["name"], c["rotations"], c["root_translation"], c["holds"], c["setup"], c["loop"])
             for c in build.sample_clips(m, motion)]  # fmt: skip
    least, counts = balance.judge(m, motion.anchors, poses, clips, light, setups=motion.setups)
    return {kind: entry[:2] for kind, entry in least.items()}, counts


@pytest.fixture(scope="module")
def squats(models, tmp_path_factory):
    folder = tmp_path_factory.mktemp("squats")
    (folder / "without.yaml").write_text(TWO % ("", ""))
    (folder / "with.yaml").write_text(TWO % HALFWAY)
    (folder / "leaning.yaml").write_text(LEANING)
    (folder / "upright.yaml").write_text(UPRIGHT)
    (folder / "free.yaml").write_text(LEANING_UNHELD)
    (folder / "floor.yaml").write_text(ON_THE_FLOOR)
    return folder


@pickled
def test_a_squat_of_two_poses_that_passes_behind_the_heels_halfway_fails_through_the_command(squats):
    with pytest.raises(SystemExit, match=r"check\(s\) failed"):
        bake.run(squats / "without.yaml", squats / "out_without", log=lambda *_: None)
    report = {r["name"]: r for r in json.loads((squats / "out_without" / "report.json").read_text())}
    assert [n for n, r in report.items() if not r["ok"]] == ["balance"]
    assert report["balance"]["detail"].startswith("my_squat frame ") and "inside the support (at least 10)" in report[
        "balance"]["detail"]  # fmt: skip


@pickled
def test_the_same_squat_with_a_key_passed_halfway_down_like_the_examples_passes_through_the_command(squats):
    results = bake.run(squats / "with.yaml", squats / "out_with", log=lambda *_: None)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    balance_result = next(r for r in results if r["name"] == "balance")
    assert balance_result["detail"].startswith("99 poses and frames judged; on surfaces: centre of mass at least ")


@pickled
def test_a_pose_leaning_far_back_on_its_feet_held_or_not_fails_and_an_upright_one_passes(models, squats):
    m, light = models
    least, counts = balance_of(m, light, squats / "leaning.yaml")
    d, where = least[balance.KINDS[0]]
    assert counts["judged"] == 1 and d < -0.03 and where == "pose leaning_back"
    least, counts = balance_of(m, light, squats / "free.yaml")  # set down by the floor rule: judged all the same
    d, where = least[balance.KINDS[0]]
    assert counts["judged"] == 1 and d < -0.03 and where == "pose leaning_free"
    least, counts = balance_of(m, light, squats / "upright.yaml")  # the rest pose's flat soles tilt it back a little
    assert counts["judged"] == 1 and balance.MARGIN <= least[balance.KINDS[0]][0] < 0.02


@pickled
def test_a_figure_on_a_foot_fails_one_held_by_its_body_rolls_onto_its_side_and_one_seated_passes(models, squats):
    m, light = models
    sk = m.skeleton
    motion = pose.Motion(sk, [RIG / "motion", squats / "floor.yaml"], body=pose.Body(m), anchors=anchors.load(sk))
    least = {}
    for name in ("on_its_side", "on_its_side_held"):
        q, root = anchors.place_pose(m, motion, name)
        found, counts = balance.judge(m, motion.anchors, [(name, q, root, *anchors.pose_hold(motion, name))], [], light)
        least[name] = found[balance.KINDS[0]][0]
        assert counts["judged"] == 1, name
    assert least["on_its_side"] < -0.3  # set down by the floor rule: 698 mm outside the foot it rests on
    assert least["on_its_side_held"] > 0.03  # held by its body it rolls onto its side (ADR 34): 42 mm inside
    q, root = anchors.place_pose(m, motion, "seated")
    seated = [("seated", q, root, *anchors.pose_hold(motion, "seated"))]
    found, counts = balance.judge(m, motion.anchors, seated, [], light)
    assert counts["judged"] == 1 and found[balance.KINDS[0]][0] > 0.05  # over the seat and the legs
    q, root = anchors.place_pose(m, motion, "supine_rest")
    found, counts = balance.judge(
        m, motion.anchors, [("supine_rest", q, root, *anchors.pose_hold(motion, "supine_rest"))], [], light
    )
    assert counts["judged"] == 1 and found[balance.KINDS[0]][0] > 0.08  # on its back, rested by its hold (ADR 34)


@pickled
def test_a_key_of_a_clip_without_a_hold_of_its_own_is_judged_in_its_clip_so_the_examples_file_passes_the_command(
    models,
):
    m, light = models
    path = DIST / "human-muscle-rig.motion.json"
    own = pose.load(path, strict=True)
    every = pose.Motion(m.skeleton, [RIG / "motion", path], body=pose.Body(m), anchors=anchors.load(m.skeleton))
    motion = every.only(own["poses"], own["clips"])
    poses = [(f"pose {n}", *anchors.place_pose(m, motion, n), *anchors.pose_hold(motion, n)) for n in own["poses"]]
    top = [p for p in poses if p[0] == "pose push_up_top"]  # a key of push_up, held there by its pins
    least, counts = balance.judge(m, motion.anchors, top, [], light)
    assert counts["judged"] == 1 and least[balance.KINDS[0]][0] < balance.MARGIN  # alone, set down by the floor rule
    keys = balance.keyed(motion, own["clips"])
    assert "pose push_up_top" in keys and "pose plank" in keys
    least, counts = balance.judge(m, motion.anchors, poses, [], light, keys, motion.setups)
    for kind, limit in zip(balance.KINDS, (balance.MARGIN, -balance.HELD)):
        assert least[kind][0] > limit, least[kind]
    assert counts["keys of clips without a hold of their own"] > 0  # push_up_top, jack_out, side_bend_left, …
    assert counts["judged"] >= 10  # rest, stand, t_pose, the overhead poses, the squat poses, deep_lunge, …


# ---- held by a bar, at rest and moving (ADR 41)

DATA = ROOT / "tests" / "data"


def about_bar(turn, bar):
    """The world matrix that turns a figure by `turn` radians about a bar along x through `bar`."""
    c, s = np.cos(turn), np.sin(turn)
    out = np.eye(4)
    out[1:3, 1:3] = [[c, -s], [s, c]]
    out[1:3, 3] = bar[1:] - out[1:3, 1:3] @ bar[1:]
    return out


@pickled
def test_a_body_that_swings_under_a_bar_as_gravity_swings_it_holds_by_its_movement(models):
    """The chin-up's hang turned about the bar as a rigid pendulum (its turn speeding up by g z / I, z the centre of
    mass off the bar's plane, I the table's segments as thin rods about the bar): at rest its frames fail by up to 470
    mm, with the movement the point where the hands push stays within a few millimetres of the bar."""
    m, _ = models
    sk = m.skeleton
    q, root = anchors.place_pose(m, pose.Motion(sk, body=pose.Body(m), anchors=anchors.load(sk)), "chin_up_hang")
    world, mass, bar = pose.world_matrices(sk, q, root), balance.Mass(sk), np.array([0.0, 2.3, 0.0])
    r = mass.spread(world) - bar
    inertia = float(np.concatenate([mass.mass, mass.mass]) / 2 @ (r[:, 1] ** 2 + r[:, 2] ** 2))
    c = mass.centre(world) - bar
    turns, angle, speed, dt = [], 0.5, 0.0, 1e-4
    for _ in range(80):
        turns.append(angle)
        for _ in range(round(1 / pose.FPS / dt)):
            speed += 9.81 * (np.sin(angle) * c[1] + np.cos(angle) * c[2]) / inertia * dt
            angle += speed * dt
    worlds = [about_bar(t, bar) @ world for t in turns]
    accel, turning = balance.moving(mass, worlds, False)
    hands = np.array([[-0.2, 0.0], [0.2, 0.0]])
    still, swinging = [], []
    for f in range(balance.SMOOTH + 1, len(worlds) - balance.SMOOTH - 1):  # the clip rests before and after its ends
        centre = mass.centre(worlds[f])
        still.append(balance.pushed(centre, balance.STILL, balance.STILL, 2.3, 2.3, hands, [])[0])
        swinging.append(balance.pushed(centre, accel[f], turning[f], 2.3, 2.3, hands, [])[0])
    assert min(still) < -0.45 and min(swinging) > -0.008, (min(still), min(swinging))


def held_of(m, light, path, poses=(), clips=(), still=False, kind=balance.KINDS[1]):
    """{name: (inside, way)} of poses and clips of a motion file read on top of the examples, each judged by itself, of
    the frames of `kind`."""
    sk = m.skeleton
    motion = pose.Motion(sk, [RIG / "motion", path], body=pose.Body(m), anchors=anchors.load(sk))
    motion = motion.only(poses, clips)
    out = {}
    for name in poses:
        entry = (f"pose {name}", *anchors.place_pose(m, motion, name), *anchors.pose_hold(motion, name))
        least, _ = balance.judge(m, motion.anchors, [entry], [], light, setups=motion.setups)
        out[name] = least[kind][::2]
    for c in build.sample_clips(m, motion):
        entry = (c["name"], c["rotations"], c["root_translation"], c["holds"], c["setup"], c["loop"])
        least, _ = balance.judge(m, motion.anchors, [], [entry], light, setups=motion.setups, still=still)
        out[c["name"]] = least[kind][::2]
    return out


@pickled
def test_figures_a_bar_holds_pass_where_it_carries_them_and_fail_by_name_where_they_float(models, tmp_path):
    results = bake.run(DATA / "held.yaml", tmp_path / "held", log=lambda *_: None)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    with pytest.raises(SystemExit, match=r"check\(s\) failed"):
        bake.run(DATA / "held_wrong.yaml", tmp_path / "wrong", log=lambda *_: None)
    report = {r["name"]: r for r in json.loads((tmp_path / "wrong" / "report.json").read_text())}
    assert [n for n, r in report.items() if not r["ok"]] == ["balance"]
    detail = report["balance"]["detail"]
    assert detail.startswith("pose tuck_beside_bar: centre of mass 701.")
    assert "(at most 75 off), towards the feet" in detail
    m, light = models
    poses = ("level_hang_arms_square", "support_behind_bar")
    wrong = held_of(m, light, DATA / "held_wrong.yaml", poses, ("swing_slow",))
    assert wrong["level_hang_arms_square"][1] == "towards the feet" and wrong["level_hang_arms_square"][0] < -0.35
    assert wrong["support_behind_bar"][1] == "behind" and wrong["support_behind_bar"][0] < -0.19
    assert wrong["swing_slow"][0] < -0.15  # slower than gravity swings a body: it floats at the ends
    right = held_of(m, light, DATA / "held.yaml", ("level_hang_arms_open", "support_over_bar"), ("swing",))
    assert all(d > -0.005 for name, (d, _) in right.items() if name != "swing"), right
    assert right["swing"][0] > -balance.HELD  # 59 mm at most as it moves, 347 mm at rest
    assert held_of(m, light, DATA / "held.yaml", clips=("swing",), still=True)["swing"][0] < -0.3


@pickled
def test_a_pull_over_the_bar_holds_as_it_passes_quickly_and_fails_where_it_pauses_half_way(models, tmp_path):
    m, light = models
    data = yaml.safe_load((DATA / "muscle_up.yaml").read_text())
    keys = data["clips"]["muscle_up"]["keys"]
    assert keys[2] == [1.3, "mu_transition", {"pass": True}]
    quick = held_of(m, light, DATA / "muscle_up.yaml", clips=("muscle_up",))["muscle_up"][0]
    at_rest = held_of(m, light, DATA / "muscle_up.yaml", clips=("muscle_up",), still=True)["muscle_up"][0]
    assert quick > -balance.HELD > at_rest  # 63 mm off as it moves, 86 mm at rest
    paused = copy.deepcopy(data)
    paused["clips"]["muscle_up"]["keys"][2:] = [
        [1.3, "mu_transition"], [1.9, "mu_transition"], [2.4, "mu_support", {"hold": {"false_grip": "bar"}}]
    ]  # fmt: skip
    (tmp_path / "paused.yaml").write_text(yaml.safe_dump(paused))
    d, way = held_of(m, light, tmp_path / "paused.yaml", clips=("muscle_up",))["muscle_up"]
    assert d < -balance.HELD and way == "behind"


@pickled
def test_a_throw_onto_the_hands_holds_by_its_momentum_and_fails_at_half_the_speed_or_paused(models, tmp_path):
    results = bake.run(DATA / "thrown.yaml", tmp_path / "thrown", log=lambda *_: None)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    with pytest.raises(SystemExit, match=r"check\(s\) failed"):
        bake.run(DATA / "thrown_wrong.yaml", tmp_path / "wrong", log=lambda *_: None)
    report = {r["name"]: r for r in json.loads((tmp_path / "wrong" / "report.json").read_text())}
    assert [n for n, r in report.items() if not r["ok"]] == ["balance"]
    m, light = models
    on = balance.KINDS[0]
    thrown = held_of(m, light, DATA / "thrown.yaml", clips=("thrown",), kind=on)["thrown"][0]
    at_rest = held_of(m, light, DATA / "thrown.yaml", clips=("thrown",), still=True, kind=on)["thrown"][0]
    assert thrown > balance.MARGIN and at_rest < -0.15  # 76.6 mm inside, 188 mm off its palms at rest
    wrong = held_of(m, light, DATA / "thrown_wrong.yaml", clips=("thrown_slow", "thrown_paused"), kind=on)
    assert wrong["thrown_slow"][0] < -0.03 and wrong["thrown_paused"][0] < -0.1, wrong  # 60 and 125 mm off


@pickled
def test_a_pull_above_a_push_below_holds_the_turn_where_the_face_pushes_and_not_where_it_would_pull(models, tmp_path):
    results = bake.run(DATA / "pull_and_push.yaml", tmp_path / "right", log=lambda *_: None)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    with pytest.raises(SystemExit, match=r"check\(s\) failed"):
        bake.run(DATA / "pull_and_push_wrong.yaml", tmp_path / "wrong", log=lambda *_: None)
    report = {r["name"]: r for r in json.loads((tmp_path / "wrong" / "report.json").read_text())}
    assert [n for n, r in report.items() if not r["ok"]] == ["balance"]
    m, light = models
    right = held_of(m, light, DATA / "pull_and_push.yaml", ("body_out_to_the_side",))
    assert right["body_out_to_the_side"][0] > 0.03  # 39 mm inside the strip the face's push leaves open
    wrong = held_of(m, light, DATA / "pull_and_push_wrong.yaml", ("body_out_upside_down", "palm_on_nothing"))
    assert all(d < -balance.HELD for d, _ in wrong.values()), wrong  # 92.5 and 247.1 mm off


@pickled
def test_a_body_lying_on_a_box_is_carried_by_what_lies_on_it_and_not_by_what_lies_beyond_its_end(models, tmp_path):
    results = bake.run(DATA / "beyond_the_end.yaml", tmp_path / "right", log=lambda *_: None)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    with pytest.raises(SystemExit, match=r"check\(s\) failed"):
        bake.run(DATA / "beyond_the_end_wrong.yaml", tmp_path / "wrong", log=lambda *_: None)
    report = {r["name"]: r for r in json.loads((tmp_path / "wrong" / "report.json").read_text())}
    assert [n for n, r in report.items() if not r["ok"]] == ["balance"]
    assert "towards the feet" in report["balance"]["detail"]
    m, light = models
    on = balance.KINDS[0]
    right = held_of(m, light, DATA / "beyond_the_end.yaml", ("on_the_back_leg_over_the_end",), kind=on)
    wrong = held_of(m, light, DATA / "beyond_the_end_wrong.yaml", ("on_the_back_hips_over_the_end",), kind=on)
    assert right["on_the_back_leg_over_the_end"][0] > 0.05  # 76.2 mm inside
    assert wrong["on_the_back_hips_over_the_end"][0] < -0.1  # 179.3 mm off: the hips over nothing hold nothing
