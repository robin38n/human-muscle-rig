"""Placed by gravity (ADR 37, 41): a pose or a clip's key with `plumb` turns the figure about the one axis its holds
leave free until its centre of mass lies in the upright plane through it, under it in a hang and over it in a support;
holds that leave no such axis are refused by name, and a file without the option bakes as before."""

import copy
import json

import numpy as np
import pytest
import yaml

from pipeline import anchors, bake, balance, model, pose
from pipeline.paths import BUILD, DIST, RIG, ROOT

DATA = ROOT / "tests" / "data"
pickled = pytest.mark.skipif(
    not ((BUILD / "model.pkl").exists() and (DIST / "human-muscle-rig.json").exists()), reason="build the model first"
)
CLIP = "legs_raised_and_lowered"


@pytest.fixture(scope="module")
def m():
    return model.build(lambda *_: None)


def motion_of(m, *paths):
    sk = m.skeleton
    return pose.Motion(sk, [RIG / "motion", *paths], body=pose.Body(m), anchors=anchors.load(sk))


def as_written(motion):
    """The same motion with `plumb` taken off every pose and key."""
    clips = copy.deepcopy(motion.clips)
    for spec in clips.values():
        for key in spec["keys"]:
            if len(key) > 2:
                key[2].pop("plumb", None)
    poses = {name: {k: v for k, v in spec.items() if k != "plumb"} for name, spec in motion.poses.items()}
    return motion.replaced(poses, clips)


def about_x(q):
    """The angle (degrees) of a turn about the bar's axis, x."""
    return float(np.degrees(2 * np.arctan2(q[0], q[3])))


@pickled
def test_a_pose_placed_by_gravity_hangs_under_the_bar_or_stands_over_it_without_a_turn_by_hand(m):
    sk = m.skeleton
    motion = motion_of(m, DATA / "plumb.yaml")
    mass = balance.Mass(sk)
    cases = {"hang_legs_forward": (-1, 0.12, 9.0), "support_leaning_back": (1, -0.10, 42.8)}
    for name, (side, written_z, turn) in cases.items():
        q0, root0 = anchors.place_pose(m, as_written(motion), name)
        q, root = anchors.place_pose(m, motion, name)
        before, world = pose.world_matrices(sk, q0, root0), pose.world_matrices(sk, q, root)
        c0, c = mass.centre(before), mass.centre(world)
        assert c0[2] * np.sign(written_z) > abs(written_z), (name, c0)  # as written: 138.4 mm in front, 102.7 behind
        assert abs(c[2]) < 1e-9 and np.sign(c[1] - 2.3) == side, (name, c)  # under the bar, over it
        spin = pose.qmul(q[0], pose.qconj(q0[0]))
        assert np.abs(spin[1:3]).max() < 1e-9 and abs(about_x(spin)) == pytest.approx(turn, abs=0.1), name
        for anchor, target in anchors.held(anchors.pose_hold(motion, name)[1], motion.anchors).items():
            p0, p = anchor.at(sk, m.layers, before, target), anchor.at(sk, m.layers, world, target)
            assert np.linalg.norm(target.fixes @ (p - target.point)) < 1e-9 and np.linalg.norm(p - p0) < 1e-9, name
        if side < 0:  # the hips behind the bar: 29.1 mm as written, 197.2 mm placed by gravity
            pelvis = sk.index("pelvis")
            assert world[pelvis, 2, 3] < -0.19 and before[pelvis, 2, 3] == pytest.approx(-0.029, abs=0.001)


REFUSED = """
setups:
  low_bar:
    props: [{id: bar, kind: cylinder, at: [0.0, 1.0, 0.6], axis: x, radius: 0.014, length: 1.2}]
poses:
  hands_and_feet_by_gravity: {base: stand, setup: low_bar, hold: {palm: bar, heel: floor, ball: floor}, plumb: true}
  one_hand_by_gravity: {base: chin_up_hang, hold: {palm_r: bar}, plumb: true}
  standing_by_gravity: {base: stand, hold: {heel: floor, ball: floor}, plumb: true}
  unheld_by_gravity: {base: stand, plumb: true}
clips:
  passed_by_gravity:
    setup: pullup_bar
    keys: [[0.0, chin_up_hang], [0.3, chin_up_hang, {pass: true, plumb: true}], [0.6, chin_up_hang]]
  unheld_clip_by_gravity:
    keys: [[0.0, stand, {plumb: true}], [0.3, stand]]
"""


@pickled
def test_holds_that_leave_no_turn_free_more_than_one_or_one_about_an_upright_axis_are_refused_by_name(m, tmp_path):
    (tmp_path / "refused.yaml").write_text(REFUSED)
    motion = motion_of(m, tmp_path / "refused.yaml")
    for name, problem in {
        "hands_and_feet_by_gravity": "its holds leave no turn free",  # hands on a bar, feet on the floor
        "one_hand_by_gravity": "its holds leave more than one turn free",  # a hand turns any way about the bar
        "standing_by_gravity": "about an upright axis",  # the floor
        "unheld_by_gravity": "plumb needs a hold",
    }.items():
        with pytest.raises(ValueError, match=f"pose {name}: .*{problem}"):
            anchors.place_pose(m, motion, name)
    for name, problem in {
        "passed_by_gravity": " at 0.3 s: a key passed is not at rest",
        "unheld_clip_by_gravity": ": plumb needs a hold",
    }.items():
        _, q, lift = motion.sample(name)
        with pytest.raises(ValueError, match=f"clip {name}{problem}"):
            anchors.place_clip(m, motion, name, q, lift)


@pickled
def test_a_clip_places_the_keys_that_stop_by_gravity_and_eases_the_turn_between_them(m):
    sk = m.skeleton
    motion = motion_of(m, DATA / "plumb.yaml").only(clips=(CLIP,))
    mass = balance.Mass(sk)
    _, q, lift = motion.sample(CLIP)
    q0, root0 = anchors.place_clip(m, as_written(motion), CLIP, q, lift)
    placed, root = anchors.place_clip(m, motion, CLIP, q, lift)
    turns = [about_x(pose.qmul(placed[f, 0], pose.qconj(q0[f, 0]))) for f in range(len(q))]
    for f in (0, 36, 72):  # the keys: the centre of mass under the bar
        assert abs(mass.centre(pose.world_matrices(sk, placed[f], root[f]))[2]) < 1e-9, f
    # the hang as written lies 0.87 degrees off plumb, its hands' point fitted to leave room for the skin
    assert turns[36] == pytest.approx(9.01, abs=0.01) and turns[0] == pytest.approx(0.87, abs=0.01)
    assert turns[72] == pytest.approx(turns[0], abs=1e-9)
    for f in (9, 18, 27):  # between keys, eased as the keys ease: u = s² (3 - 2s) of the share of the frames
        s = f / 36
        u = s * s * (3 - 2 * s)
        assert turns[f] == pytest.approx((1 - u) * turns[0] + u * turns[36], abs=1e-9), f
    # a key that stops without it keeps its own turn, and the turn eases out towards it
    clip = copy.deepcopy(motion.clips[CLIP])
    clip["keys"][2][2]["plumb"] = False
    off = motion.replaced(clips={CLIP: clip})
    eased, _ = anchors.place_clip(m, off, CLIP, q, lift)
    assert np.allclose(eased[72], q0[72]) and about_x(pose.qmul(eased[54, 0], pose.qconj(q0[54, 0]))) == pytest.approx(
        turns[36] / 2, abs=1e-9
    )


@pickled
def test_a_file_placed_by_gravity_passes_every_check_and_fails_by_the_balance_alone_without_it(tmp_path):
    results = bake.run(DATA / "plumb.yaml", tmp_path / "plumb", log=lambda *_: None)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    data = yaml.safe_load((DATA / "plumb.yaml").read_text())
    for spec in data["poses"].values():
        spec.pop("plumb")
    for spec in data["clips"].values():
        spec["keys"] = [key[:2] for key in spec["keys"]]
    (tmp_path / "written.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(SystemExit, match=r"check\(s\) failed"):
        bake.run(tmp_path / "written.yaml", tmp_path / "written", log=lambda *_: None)
    report = {r["name"]: r for r in json.loads((tmp_path / "written" / "report.json").read_text())}
    assert [n for n, r in report.items() if not r["ok"]] == ["balance"]
