import re
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from pipeline import bake, rig, verify
from pipeline.anchors import Anchor
from pipeline.checks import holds
from pipeline.paths import BUILD, ROOT
from pipeline.props import Prop

pickled = pytest.mark.skipif(not (BUILD / "model.pkl").exists(), reason="build the model first")
BAR = Prop("bar", "cylinder", (0.0, 2.0, 0.0), axis="x", radius=0.014, length=1.2)
LINE = {"kind": "line", "prop": "bar", "point": [0.0, 2.0, 0.0], "axis": [1.0, 0.0, 0.0]}


def hand():
    """A right hand whose knuckles lie along x, and the anchor of a palm on it."""
    names = ["hand_r", "index_01_r", "little_01_r"]
    positions = np.array([[0.0, 0.0, 0.0], [-0.03, -0.08, 0.0], [0.03, -0.08, 0.0]])
    sk = rig.Skeleton(names, [-1, 0, 0], positions, {n: {} for n in names}, {}, np.arange(3), {})
    return sk, Anchor("palm_r", joint=0, offset=(0.0, -0.06, 0.04))


def turned(degrees, along=0.0):
    """World matrices of the hand turned about y by `degrees`, its palm `along` metres along the bar."""
    a = np.radians(degrees)
    world = np.tile(np.eye(4), (3, 1, 1))
    world[:, :3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    world[:, :3, 3] = [along, 2.0, 0.0]
    return world


@pytest.mark.parametrize("degrees", [0.0, 12.0, 40.0, 90.0])
def test_the_bar_is_measured_off_the_line_of_the_knuckles(degrees):
    sk, palm = hand()
    target = BAR.target()
    got = holds.on_bars(sk, turned(degrees), [(palm, target, "bar")], {"bar": BAR})
    assert np.isclose(got["palm_r"][0], degrees) and got["palm_r"][2]


def test_a_hold_that_is_no_bar_or_no_grip_anchor_is_not_measured():
    sk, palm = hand()
    shelf = Prop("shelf", "box", (0.0, 2.0, 0.0), size=(1.0, 0.1, 0.1))
    assert not holds.on_bars(sk, turned(40), [(palm, shelf.target(), "shelf")], {"shelf": shelf})
    other = Anchor("flat_palm_r", joint=0)
    assert not holds.on_bars(sk, turned(40), [(other, BAR.target(), "bar")], {"bar": BAR})
    assert not holds.on_bars(sk, turned(40), [(palm, BAR.target(), None)], {})


def clip(xs, turn=0.0):
    sk, palm = hand()
    rotations = np.tile([0.0, 0.0, 0.0, 1.0], (len(xs), 3, 1))
    root = np.array([[x, 0.0, 0.0] for x in xs])
    hold = [{"time": 0.0, "hold": {"palm_r": LINE}}]
    held = [("pose", rotations[0], root[0], "rack", {"palm_r": LINE})]
    return (
        SimpleNamespace(skeleton=sk, layers={}),
        {"palm_r": palm},
        {"rack": {"bar": BAR}},
        held,
        [("swing", rotations, root, hold, "rack", False)],
    )


def test_a_hand_sliding_along_the_bar_fails_naming_the_clip_frame_and_hand():
    ok, detail = verify.check_grip(*clip([0.0, 0.002, 0.004]))
    assert ok and "slid at most 4.0 mm" in detail
    ok, detail = verify.check_grip(*clip([0.0, 0.01, 0.02]))
    assert not ok and detail.startswith("swing frame 2: palm_r: slid 20.0 mm along the bar (limit 5)")


def test_the_grip_check_is_one_of_the_checks_of_a_run():
    listed = verify.run(list_checks=True, only="grip on a bar", log=lambda *_: None)
    assert [c["name"] for c in listed] == ["grip on a bar", "grip on a bar, lite"]
    assert "grip on a bar" in bake.CHECKED  # the check run of `pipeline motion`


@pickled
def test_a_hang_with_the_bar_along_the_fingers_fails_and_the_chin_up_passes(tmp_path):
    import json

    with pytest.raises(SystemExit, match=r"check\(s\) failed"):
        bake.run(ROOT / "tests" / "data" / "bar_along_fingers.yaml", tmp_path, log=lambda *_: None)
    results = {r["name"]: r for r in json.loads((tmp_path / "report.json").read_text())}
    grip = results["grip on a bar"]
    assert (
        not grip["ok"]
        and grip["detail"].startswith("pose hang_along_fingers: palm_")
        and "degrees off" in grip["detail"]
    )
    # so turned, the bar runs through the thumb, which the hand's points alone read 12.1 mm into it (ADR 42)
    held = ("anchors and props", "anchors and props, lite")
    for name in held:
        detail = results[name]["detail"]
        assert detail.startswith("pose hang_along_fingers: bar into thumb_02") and "where it holds by 17." in detail, (
            detail
        )
    assert all(r["ok"] for name, r in results.items() if name not in ("grip on a bar", *held)), results


@pickled
def test_holds_on_rings_that_a_strap_cannot_give_fail_by_name_and_the_dip_on_the_rings_passes(tmp_path):
    import json

    with pytest.raises(SystemExit, match=r"check\(s\) failed"):
        bake.run(ROOT / "tests" / "data" / "rings_wrong.yaml", tmp_path, log=lambda *_: None)
    results = {r["name"]: r for r in json.loads((tmp_path / "report.json").read_text())}
    held = results["anchors and props"]["detail"]  # the worst strap: 8 cm too short
    assert "pose rings_too_low: ring_r's strap shorter than it is: it would push (a strap sags) by 66.9 mm" in held
    assert not results["anchors and props"]["ok"] and not results["anchors and props, lite"]["ok"]
    grip = results["grip on a bar"]  # the ring's tube across the fingers of the hand that holds it
    assert not grip["ok"] and grip["detail"].startswith("pose ring_across_hand: palm_r: the bar or ring 75.")
    # stretching: the rings 3 cm above the hands, by itself
    data = yaml.safe_load((ROOT / "tests" / "data" / "rings_wrong.yaml").read_text())
    data["poses"] = {"rings_too_high": data["poses"]["rings_too_high"]}
    (tmp_path / "high.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(SystemExit):
        bake.run(tmp_path / "high.yaml", tmp_path / "high", log=lambda *_: None)
    high = {r["name"]: r for r in json.loads((tmp_path / "high" / "report.json").read_text())}
    stretched = r"pose rings_too_high: ring_[rl]'s strap longer than it is: it would stretch by 26\.3 mm \(limit 5\)"
    assert re.search(stretched, high["anchors and props"]["detail"])
    results = bake.run(ROOT / "tests" / "data" / "ring_dip.yaml", tmp_path / "dip", log=lambda *_: None)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    # the rings moved apart and together under the support, the arms reaching them (ADR 40)
    results = bake.run(ROOT / "tests" / "data" / "rings_apart.yaml", tmp_path / "apart", log=lambda *_: None)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]


def test_the_grip_is_measured_for_each_example_apart():
    of_each = {}
    _, judged = holds.grip(*clip([0.0, 0.002, 0.004]), per_example=of_each)
    assert {name: count for name, (_, count) in of_each.items()} == {"pose": 1, "clip swing": 3} and judged == 4
    assert of_each["clip swing"][0]["slide"][0] == pytest.approx(0.004) and of_each["pose"][0]["slide"][0] == 0
