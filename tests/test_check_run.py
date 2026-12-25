"""The check run (check_run.py): chosen checks over one source, each check's result with its values per example."""

import json

import numpy as np
import pytest

from pipeline import bake, check_run
from tests.baked import DATA, quiet


@pytest.fixture(scope="module")
def held(models, tmp_path_factory):
    """The level hang, the support and the swing of tests/data/held.yaml, placed and baked: (Solved, rigged, light)."""
    return bake.solve(DATA / "held.yaml", tmp_path_factory.mktemp("held"), quiet)


def test_a_run_gives_each_check_in_its_order_with_the_values_it_measured_per_example(held):
    solved, rigged, light = held
    source = check_run.Placed(rigged, light, solved.motion, solved.placed, solved.clips)
    asked = ["stretch", "range of motion", "see-through, lite", "anchors and props", "balance"]
    lines = []
    results, values = check_run.run(source, asked, lines.append)
    assert [r["name"] for r in results] == asked and all(r["ok"] for r in results)
    assert [line[6:37].strip() for line in lines] == asked
    stretch, _, see_through, anchors, balance = values
    examples = {f"pose {name}" for name in solved.placed} | {f"clip {c['name']}" for c in solved.clips}
    assert set(stretch) == examples and set(stretch["clip swing"]["full"]) == {
        "stretch_low",
        "stretch_high",
        "stretch_step",
    }
    assert set(see_through) == examples and set(see_through["clip swing"]) == {"lite"}
    assert "pose level_hang_arms_open" in anchors and "balance_held" in balance["clip swing"]["full"]


def test_a_check_may_give_a_bool_of_numpy():
    """Left as one, a check that failed did not fail the run, and one that passed could not be written to the report."""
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
