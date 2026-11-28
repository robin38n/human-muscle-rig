"""Balance (DESIGN 20, 28, 34): the centre of mass of a table of segments, the support of what touches the floor, and
the check on the examples, on squats of two poses and on figures that sit or lie."""

import json

import numpy as np
import pytest
import yaml

from pipeline import anchors, bake, balance, build, lite, model, pose, verify
from pipeline.paths import BUILD, DIST, RIG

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
    named, _, poses, _ = verify.written(m)
    judged, left_out = {}, {}
    for p in poses:
        least, _, counts = balance.judge(m, named, [p], [], light)
        name = p[0].removeprefix("pose ")
        if counts["judged"]:
            judged[name] = least
        else:
            left_out[name] = next(reason for reason, n in counts.items() if n)
    assert STANDING <= set(judged)
    assert all(judged[name] > 0.02 for name in STANDING), judged  # as before §28: the deep lunge's 22.9 mm the least
    # on hands, knees, the seat and the legs (DESIGN §28)
    assert {"handstand", "plank", "planche", "half_kneeling_stretch", "front_split", "side_split", "pancake"} <= set(
        judged
    )
    assert all(least > 0.015 for least in judged.values()), judged  # the planche's 19.6 mm the least
    assert left_out["wall_sit"] == left_out["chin_up_hang"] == "held by a prop"
    assert left_out["human_flag"] == "in the air"
    # on the back since §34: supine_rest and crunch_top rest where they roll to, the bridge on its upper back and feet
    assert all(judged[name] > 0.08 for name in ("supine_rest", "crunch_top", "glute_bridge")), judged
    lunge = next(p for p in poses if p[0] == "pose deep_lunge")
    assert set(lunge[4]) == {"heel_r", "ball_r", "ball_l", "toes_l"}  # both feet, the back one on its ball


@pickled
def test_the_examples_pass_with_room_and_the_frames_left_out_are_counted(models):
    m, light = models
    least, where, counts = balance.judge(m, *verify.written(m)[:1], *verify.written(m)[2:], light)
    assert least > 0.015, where  # the least is the planche's, 19.6 mm
    assert counts["judged"] > 520  # the push-ups and the handstand push-up as well since §28, the crunch since §34
    assert counts["in the air"] >= 20  # jumping_jack
    assert counts["held by a prop"] > 0  # chin_up
    ok, detail = balance.check(m, *verify.written(m), light)
    assert ok and detail.startswith(f"{counts['judged']} poses and frames judged; not judged: "), detail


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
    return balance.judge(m, motion.anchors, poses, clips, light)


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
    assert balance_result["detail"].startswith("99 poses and frames judged; centre of mass at least ")


@pickled
def test_a_pose_leaning_far_back_on_its_feet_held_or_not_fails_and_an_upright_one_passes(models, squats):
    m, light = models
    least, where, counts = balance_of(m, light, squats / "leaning.yaml")
    assert counts["judged"] == 1 and least < -0.03 and where == "pose leaning_back"
    least, where, counts = balance_of(m, light, squats / "free.yaml")  # set down by the floor rule: judged all the same
    assert counts["judged"] == 1 and least < -0.03 and where == "pose leaning_free"
    least, _, counts = balance_of(m, light, squats / "upright.yaml")  # the rest pose's flat soles tilt it back a little
    assert counts["judged"] == 1 and balance.MARGIN <= least < 0.02


@pickled
def test_a_figure_on_a_foot_fails_one_held_by_its_body_rolls_onto_its_side_and_one_seated_passes(models, squats):
    m, light = models
    sk = m.skeleton
    motion = pose.Motion(sk, [RIG / "motion", squats / "floor.yaml"], body=pose.Body(m), anchors=anchors.load(sk))
    least = {}
    for name in ("on_its_side", "on_its_side_held"):
        q, root = anchors.place_pose(m, motion, name)
        least[name], _, counts = balance.judge(
            m, motion.anchors, [(name, q, root, *anchors.pose_hold(motion, name))], [], light
        )
        assert counts["judged"] == 1, name
    assert least["on_its_side"] < -0.3  # set down by the floor rule: 698 mm outside the foot it rests on
    assert least["on_its_side_held"] > 0.03  # held by its body it rolls onto its side (§34): 42 mm inside
    q, root = anchors.place_pose(m, motion, "seated")
    least, _, counts = balance.judge(
        m, motion.anchors, [("seated", q, root, *anchors.pose_hold(motion, "seated"))], [], light
    )
    assert counts["judged"] == 1 and least > 0.05  # over the seat and the legs
    q, root = anchors.place_pose(m, motion, "supine_rest")
    least, _, counts = balance.judge(
        m, motion.anchors, [("supine_rest", q, root, *anchors.pose_hold(motion, "supine_rest"))], [], light
    )
    assert counts["judged"] == 1 and least > 0.08  # on its back, rested by its hold (§34)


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
    least, _, counts = balance.judge(m, motion.anchors, top, [], light)
    assert counts["judged"] == 1 and least < balance.MARGIN  # alone, set down by the floor rule: on its toes
    keys = balance.keyed(motion, own["clips"])
    assert "pose push_up_top" in keys and "pose plank" in keys
    least, where, counts = balance.judge(m, motion.anchors, poses, [], light, keys)
    assert least > balance.MARGIN, where
    assert counts["keys of clips without a hold of their own"] > 0  # push_up_top, jack_out, side_bend_left, …
    assert counts["judged"] >= 10  # rest, stand, t_pose, the overhead poses, the squat poses, deep_lunge, …
