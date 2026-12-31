import json
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import bake, check_run, judged, pose
from tests.baked import DATA, quiet
from tests.test_verify import armed_trunk


@pytest.fixture(scope="module")
def held(models, tmp_path_factory):
    return bake.solve(DATA / "held.yaml", tmp_path_factory.mktemp("held"), quiet)


def test_a_run_gives_each_check_in_its_order_with_the_values_it_measured_per_example(held):
    solved, rigged, light = held
    source = check_run.Placed(rigged, light, solved.motion, solved.placed, solved.clips)
    asked = ["stretch", "range of motion", "see-through", "anchors and props", "balance"]
    lines = []
    results, values = check_run.run(source, asked, lines.append)
    assert [r["name"] for r in results] == asked and all(r["ok"] for r in results)
    assert [line[6:37].strip() for line in lines] == asked
    stretch, _, see_through, anchors, balance = values
    examples = {f"pose {name}" for name in solved.placed} | {f"clip {c['name']}" for c in solved.clips}
    assert set(stretch) == examples and set(stretch["clip swing"]) == {"stretch_low", "stretch_high", "stretch_step"}
    assert set(see_through) == examples and set(see_through["clip swing"]) == {"see_through"}
    assert "pose level_hang_arms_open" in anchors and "balance_held" in balance["clip swing"]


def test_a_check_may_give_a_bool_of_numpy():
    given = [("fails", np.bool(False)), ("passes", np.bool(True)), ("skipped", None)]
    checks = [(name, lambda values, ok=ok: (ok, ""), (), False) for name, ok in given]
    results, _ = check_run.run(check_run.Released(), checks, quiet)
    assert [r["ok"] for r in results] == [False, True, None] and json.dumps(results)
    assert all(type(r["ok"]) is not np.bool for r in results)


def test_a_key_of_a_clip_without_a_hold_of_its_own_is_judged_in_the_clip_in_placed_motion_and_alone_without_it(held):
    solved, rigged, light = held
    with_clips = check_run.Placed(rigged, light, solved.motion, solved.placed, solved.clips)
    alone = check_run.Placed(rigged, light, solved.motion.only(solved.placed), solved.placed, [])
    keys = {f"pose {key[1]}" for key in solved.motion.clips["swing"]["keys"]}
    assert keys <= with_clips.keys and not alone.keys and not check_run.Released().keys
    (found,), _ = check_run.run(with_clips, ["balance"], quiet)
    assert f"not judged: {len(keys - _held(solved))} keys of clips without a hold of their own" in found["detail"]
    (found,), _ = check_run.run(alone, ["balance"], quiet)
    assert "keys of clips" not in found["detail"]


def _held(solved):
    return {f"pose {name}" for name in solved.placed if "hold" in solved.motion.poses[name]}


ALIKE = {"limbs out of the trunk": 4.5, "see-through": 9.5}


def _swung(alike=None, close=1.0):
    q = np.tile(pose.IDENTITY, (40, 3, 1))
    q[:, 1] = [pose.quat((0, 0, 1), -f) for f in range(40)]
    motion = SimpleNamespace(anchors={}, setups={}, poses={"rest": {}}, clips={}, local=lambda _: (q[0], 0.0))
    motion.only = lambda *_: motion
    clip = {"name": "swing", "rotations": q, "times": np.arange(40) / 30, "root_translation": np.zeros((40, 3))}
    clip |= {"holds": (), "setup": None, "loop": False}
    return check_run.Placed(armed_trunk(), armed_trunk(), motion, {}, [clip], alike=alike, close=close)


def _counted(monkeypatch):
    counts = []
    for home, name in ((judged.Figure, "seen_through"), (judged.Limbs, "deepest")):
        judge = getattr(home, name)
        monkeypatch.setattr(home, name, lambda own, stack, judge=judge: counts.append(len(stack)) or judge(own, stack))
    return counts


def test_the_first_of_the_frames_alike_stands_for_them_and_none_of_them_turns_further_from_it(monkeypatch):
    counts = _counted(monkeypatch)
    source = _swung(ALIKE, close=np.inf)
    _, (limbs, rays) = check_run.run(source, list(ALIKE), quiet)
    assert counts == [8, 4]
    own, first = source.clips[0]["rotations"], source.thinned(4.5)[0]["rotations"]
    assert np.array_equal(first, own[np.arange(40) // 5 * 5])
    whole = _swung()
    whole.clips = source.thinned(4.5)
    assert check_run.run(whole, ["limbs out of the trunk"], quiet)[1] == [limbs]
    assert rays["clip swing"].keys() == {"see_through"} and limbs["clip swing"]["limbs_upper"] > 0


def test_near_a_limit_every_frame_is_measured_and_none_twice(monkeypatch):
    counts = _counted(monkeypatch)
    whole = check_run.run(_swung(), list(ALIKE), quiet)
    assert counts == [40, 40]
    assert check_run.run(_swung(ALIKE, close=-1.0), list(ALIKE), quiet) == whole
    assert counts[2:] == [8, 32, 4, 36]


def test_a_check_in_which_frames_stand_for_others_has_a_limit_for_all_it_measures(held):
    solved, rigged, light = held
    alike = dict.fromkeys(check_run.LIMITS, 3)
    source = check_run.Placed(rigged, light, solved.motion, solved.placed, solved.clips, alike=alike)
    _, values = check_run.run(source, list(alike), quiet)
    for name, found in zip(alike, values):
        assert {measure for own in found.values() for measure in own} == check_run.LIMITS[name].keys(), name


def test_no_frame_stands_for_others_in_a_check_that_has_no_limit_for_it():
    with pytest.raises(ValueError, match=r"\['balance'\]; it may in see-through, limbs"):
        _swung({"balance": 3})
