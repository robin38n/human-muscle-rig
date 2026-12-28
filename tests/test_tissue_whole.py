"""A region from its table entry to places that are judged and kept: one muscle over the elbow of the rig, the bones and
the muscle boxes."""

import numpy as np
import pytest

from pipeline import rig
from pipeline.tissue import anatomy, judge, rest, solve

from .test_tissue_equilibrium import box

TABLE = {
    "ends": {"brachialis": {"from": ["humerus"], "to": ["ulna"]}},
    "wraps": {},
    "regions": {
        "elbow": {
            "soft": ["brachialis"], "bones": ["humerus", "ulna"], "wraps": [], "side": 0.01,
            "turns": ["forearm.flexion"], "pilot": [], "activation": [], "fit": [[20], [40]], "held": [[30]],
        }
    },
}  # fmt: skip


@pytest.fixture(scope="module")
def half():
    skeleton = rig.build()
    x, y, z = skeleton.positions[skeleton.index("forearm_r")]
    of = lambda joint: np.eye(len(skeleton.names))[skeleton.index(joint)]  # noqa: E731
    bones = {
        "humerus": box([x - 0.012, y + 0.012, z - 0.016], [x + 0.012, y + 0.15, z + 0.004], (2, 10, 2)),
        "ulna": box([x - 0.012, y - 0.15, z - 0.016], [x + 0.012, y - 0.012, z + 0.004], (2, 10, 2)),
    }
    soft = {"brachialis": box([x - 0.0141, y - 0.071, z + 0.0052], [x + 0.0139, y + 0.139, z + 0.0252], (3, 16, 2))}
    return anatomy.Half(skeleton, soft, bones, {"humerus": of("upper_arm_r"), "ulna": of("forearm_r")})


@pytest.fixture
def elbow(half, monkeypatch):
    monkeypatch.setattr(anatomy, "table", lambda: TABLE)
    monkeypatch.setattr(rest, "load", lambda half_=None, log=print: (half, half))


def test_a_region_is_worked_out_kept_taken_again_and_judged(elbow, tmp_path):
    said = []
    own, found = solve.run("elbow", workers=1, folder=tmp_path, log=said.append, threads=2)
    places = {p.angles[0]: p for p in found.values() if p.source}
    assert sorted(places) == [20, 30, 40] and all(p.stands for p in places.values()), said
    assert places[30].source == ((20.0,), "reference") and places[40].source == ((30.0,), "reference")
    for place in places.values():
        row = judge.judge(own, place)
        assert not judge.passes(row), row
        assert row["crossings"] == 0 and abs(row["volume"]) < 1e-3
    # the more it bends the shorter the flesh is by itself
    flesh = own.cages["brachialis"].kept & own.fibres["brachialis"].clear
    assert places[40].r[flesh].mean() < places[20].r[flesh].mean() < 1

    said.clear()  # the same again takes what is kept, and a further pose begins from it
    _, again = solve.run("elbow", workers=1, folder=tmp_path, log=said.append, threads=2)
    assert sum("kept, at rest" in line for line in said) == 3
    assert all(np.array_equal(again[k].x, found[k].x) for k in found)
    kept = solve.kept_places("elbow", tmp_path)[1]
    assert {k for k in kept if k[1] == "reference"} == {k for k in found if k[1] == "reference"}


def test_a_pose_that_is_worked_out_anew_begins_where_it_came_to_rest_before(elbow, tmp_path):
    own = solve.build("elbow", log=lambda *_: None)
    first, told = solve.reach(own, ((20.0,), "reference"), solve.at_rest(own))
    again, told_again = solve.reach(own, ((20.0,), "reference"), solve.at_rest(own), before=first)
    assert "places on the way" in told and "from before" in told_again
    assert np.abs(again.x - first.x).max() < 1e-6 and again.report.steps < 5
