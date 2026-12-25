"""Rings and bands (ADR 40), and a bar that runs through the body (ADR 42)."""

import re

import numpy as np
import pytest
import yaml

from pipeline import anchors, placing, pose, verify
from pipeline.checks import holds
from tests.baked import DATA, failed, judged, motion_of

RINGS = """
poses:
  both_on_one: {base: ring_hang, hold: {palm: ring_r}}
  flat_on_ring: {base: ring_hang, hold: {flat_palm_r: ring_r, palm_l: ring_l}}
clips:
  let_go_of_a_ring:
    setup: rings
    keys:
      - [0.0, ring_support]
      - [0.5, ring_support, {let_go: [palm_l]}]
      - [1.0, ring_support]
  ring_moved:
    setup: rings
    keys:
      - [0.0, ring_support, {reach: [upper_arm]}]
      - [0.5, ring_support, {hold: {palm_r: {prop: ring_r, tilt: 10},
                                    palm_l: {prop: ring_l, swing: [-0.04, 0], tilt: 20}}}]
"""


@pytest.mark.parametrize(
    "kind, name, problem",
    [
        ("pose", "both_on_one", "a ring holds one hand, not palm_r and palm_l"),
        ("pose", "flat_on_ring", "a ring is held by a hand, by palm, false_grip, palm_heel"),
        ("clip", "let_go_of_a_ring", "clip let_go_of_a_ring at 0.5 s: a ring is held from the first key to the last"),
    ],
)
def test_a_ring_holds_one_hand_by_a_grip_and_in_a_clip_from_the_first_key_to_the_last(m, tmp_path, kind, name, problem):
    path = tmp_path / "rings.yaml"
    path.write_text(RINGS)
    motion = motion_of(m, path)
    with pytest.raises(ValueError, match=re.escape(problem)):
        (anchors.pose_hold if kind == "pose" else anchors.clip_holds)(motion, name)


def test_a_ring_held_at_another_place_or_tilt_moves_there_between_the_keys_on_its_taut_strap(m, tmp_path):
    path = tmp_path / "rings.yaml"
    path.write_text(RINGS)
    motion = motion_of(m, path)
    setup, holds = anchors.clip_holds(motion, "ring_moved")
    rings = motion.setups[setup]
    strap = rings["ring_r"].strap
    assert [h["time"] for h in holds] == [0.0, 0.5]  # the right ring moves from the first key, the left stays
    assert holds[1]["hold"]["palm_r"]["from"] == 0.0 and "from" not in holds[1]["hold"]["palm_l"]
    tilts = []
    for f in range(16):
        moved = anchors.ring_targets(holds, rings, f)
        assert set(moved) == {"palm_r"}
        tilt, point = moved["palm_r"]["tilt"], np.array(moved["palm_r"]["point"])
        phi = np.radians(tilt)  # as far from the strap's top as the taut strap and the leaning ring reach
        reach = 2 * 0.104 * np.cos(phi) + np.sqrt(strap**2 - (2 * 0.104 * np.sin(phi)) ** 2)
        assert np.isclose(np.linalg.norm(point - rings["ring_r"].at), reach)
        tilts.append(tilt)
    s = np.arange(16) / 15
    assert np.allclose(tilts, 20 - 10 * s * s * (3 - 2 * s))  # eased as the keys ease
    assert np.allclose(anchors.ring_targets(holds, rings, 15)["palm_r"]["point"], holds[1]["hold"]["palm_r"]["point"])
    times, q, lift = motion.sample("ring_moved")
    placed, root = placing.place_clip(m, motion, "ring_moved", q, lift)
    frames = anchors.clip_frames(m.skeleton, placed, root, holds, motion.anchors, rings)
    for f, held in enumerate(frame.targets for frame in frames):  # the hand on the ring where it is, the strap taut
        world = pose.world_matrices(m.skeleton, placed[f], root[f])
        assert max(t.miss(a.at(m.skeleton, m.layers, world)) for a, t, _ in held) < 1e-4, f
        assert all(abs(r.length - strap) < 1e-4 for r in anchors.rings(rings, held, world).values()), f


def test_a_ring_hold_is_a_point_with_its_tilt_and_the_hands_lines_are_in_the_anchors(m):
    motion = pose.Motion.of(m)
    setup, hold = anchors.pose_hold(motion, "ring_support")
    assert setup == "rings" and hold["palm_r"] == {"kind": "point", "prop": "ring_r", "point": hold["palm_r"]["point"],
                                                   "tilt": 20.0}  # fmt: skip
    assert np.allclose(hold["palm_r"]["point"], motion.setups["rings"]["ring_r"].grip((0.04, 0.0), 20), atol=1e-6)
    listed = anchors.describe(m.skeleton, motion.anchors)
    assert set(a for a, e in listed.items() if "along" in e) == {
        f"{g}{s}" for g in ("palm", "false_grip", "palm_heel") for s in ("_r", "_l")
    }
    assert listed["false_grip_l"]["along"] == [-1.0, 0.0, 0.0]
    assert listed["palm_r"]["back"] == [-0.161988, -0.259981, -0.95193]
    q, root = placing.place_pose(m, motion, "ring_support")
    held = anchors.pose_frame(hold, anchors.listed(m.skeleton, listed)).targets
    rings = motion.setups["rings"]
    drawn = anchors.rings(rings, held, pose.world_matrices(m.skeleton, q, root))
    assert set(drawn) == {"ring_r", "ring_l"} and all(abs(d.length - rings[r].strap) < 1e-3 for r, d in drawn.items())


def test_holds_on_rings_that_a_strap_cannot_give_fail_by_name_and_the_dip_on_the_rings_passes(models, tmp_path):
    _, results = judged(DATA / "rings_wrong.yaml", tmp_path)
    held = results["anchors and props"]["detail"]  # the worst strap: 8 cm too short
    assert "pose rings_too_low: ring_r's strap shorter than it is: it would push (a strap sags) by 66.9 mm" in held
    assert {"anchors and props", "anchors and props, lite", "grip on a bar"} <= set(failed(results))
    # the ring's tube across the fingers of the hand that holds it
    assert results["grip on a bar"]["detail"].startswith("pose ring_across_hand: palm_r: the bar or ring 75.")
    # stretching: the rings 3 cm above the hands, by itself
    data = yaml.safe_load((DATA / "rings_wrong.yaml").read_text())
    data["poses"] = {"rings_too_high": data["poses"]["rings_too_high"]}
    (tmp_path / "high.yaml").write_text(yaml.safe_dump(data))
    _, high = judged(tmp_path / "high.yaml", tmp_path / "high")
    stretched = r"pose rings_too_high: ring_[rl]'s strap longer than it is: it would stretch by 26\.3 mm \(limit 5\)"
    assert re.search(stretched, high["anchors and props"]["detail"])
    # the dip, and the rings moved apart and together under the support, the arms reaching them
    for name in ("ring_dip", "rings_apart"):
        _, results = judged(DATA / f"{name}.yaml", tmp_path / name)
        assert not failed(results), results


@pytest.mark.parametrize("anchor", ["upper_back", "instep", "no_such_place"])
def test_a_band_ends_at_a_point_anchor_of_the_body_with_its_side(m, tmp_path, anchor):
    path = tmp_path / "band.yaml"
    path.write_text(f"""
setups:
  tied:
    props:
      - {{id: bar, kind: cylinder, axis: x, radius: 0.014, length: 1.2, at: [0.0, 2.3, 0.0]}}
      - {{id: band, kind: band, at: [-0.08, 2.29, 0.01], anchor: {anchor}, length: 1.0, longest: 2.5, radius: 0.006}}
poses:
  tied_hang: {{base: chin_up_hang, setup: tied}}
""")
    motion = motion_of(m, path)
    with pytest.raises(ValueError, match=re.escape(f"band band ends at a point anchor with its side, not {anchor!r}")):
        anchors.pose_hold(motion, "tied_hang")


def test_bands_that_are_slack_overstretched_or_run_through_the_body_or_a_prop_fail_by_name(models, tmp_path):
    _, results = judged(DATA / "bands_wrong.yaml", tmp_path)
    assert failed(results) == ["bands"], results
    detail = results["bands"]["detail"]
    for problem in (
        "pose band_slack: band slack by 177.6 mm: a band is drawn taut only",
        "pose band_too_short: band stretched 122.4 mm past its longest",
        "pose band_through_post: band through post_r by 32.",
    ):
        assert problem in detail, detail
    through = re.search(r"pose band_through_body: band through the body by (\d+\.\d) mm", detail)
    assert through and 70 < float(through[1]) < 90, detail  # by the shape of the thigh


def test_a_bar_through_a_limb_or_a_thumb_fails_where_the_body_s_points_read_it_clear(models, tmp_path):
    _, results = judged(DATA / "against_the_body.yaml", tmp_path / "against")
    assert not failed(results), results
    solved, results = judged(DATA / "through_the_body.yaml", tmp_path / "through")
    assert failed(results) == ["anchors and props", "anchors and props, lite"], results
    for name in failed(results):
        detail = results[name]["detail"]
        assert detail.startswith("pose thigh_through_bar: bar into thigh_r by 56."), detail
        assert "pose thumb_through_bar: bar into thumb_0" in detail and "where it holds by 20." in detail, detail
    # each by itself, on both models: the body's points alone read it clear, as the check did before (ADR 42)
    m, light = models
    sk, motion = m.skeleton, solved.motion
    closed = pose.Surface(light)
    for name, measure in (
        ("forearms_through_bar", "sunk"),
        ("thigh_through_bar", "sunk"),
        ("thumb_through_bar", "pressed"),
    ):
        setup, hold = anchors.pose_hold(motion, name)
        held = anchors.pose_frame(hold, motion.anchors).targets
        world = pose.world_matrices(sk, *solved.placed[name])
        matrices = pose.skin_matrices(sk, world)
        for shown in (m, light):
            body = pose.Surface(shown)
            given = m, body, world, body.posed(matrices), motion.setups[setup], held
            before = verify.against_props(*given)[0][measure][0]
            inside = holds.props_inside(closed, closed.posed(matrices), motion.setups[setup])
            after = verify.against_props(*given, closed, inside)[0][measure][0]
            assert before < holds.HOLD_LIMITS[measure] < after, (name, before, after)
