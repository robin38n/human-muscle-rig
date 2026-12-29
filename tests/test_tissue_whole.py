"""A region from its table entry to places that are judged and kept: one muscle over the elbow of the rig with a second
beside it as a wall, the bones and the muscles boxes."""

import dataclasses
import types

import numpy as np
import pytest

from pipeline import pose, rig
from pipeline.forms import spec_of
from pipeline.tissue import anatomy, fit, judge, region, rest, solve

from .test_tissue_equilibrium import box

TABLE = {
    "ends": {"brachialis": {"from": ["humerus"], "to": ["ulna"]}},
    "grown": {},
    "wraps": {},
    "regions": {
        "elbow": {
            "soft": ["brachialis"], "bones": ["humerus", "ulna"], "beside": ["biceps"], "wraps": [], "side": 0.01,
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
    soft = {
        "brachialis": box([x - 0.0141, y - 0.071, z + 0.0052], [x + 0.0139, y + 0.139, z + 0.0252], (3, 16, 2)),
        "biceps": box([x - 0.02, y - 0.05, z + 0.0257], [x + 0.02, y + 0.13, z + 0.04], (3, 18, 2)),
    }
    return anatomy.Half(skeleton, soft, bones, {"humerus": of("upper_arm_r"), "ulna": of("forearm_r")})


@pytest.fixture
def elbow(half, monkeypatch):
    monkeypatch.setattr(anatomy, "table", lambda: TABLE)
    monkeypatch.setattr(rest, "load", lambda half_=None, log=print: (half, half))


def test_a_region_is_worked_out_kept_taken_again_and_judged(elbow, half, tmp_path, monkeypatch):
    said = []
    own, found = solve.run(["elbow"], workers=2, folder=tmp_path, log=said.append)["elbow"]
    places = {p.angles[0]: p for p in found.values() if p.source}
    assert sorted(places) == [20, 30, 40] and all(p.stands for p in places.values()), said
    assert places[30].source == ((20.0,), "reference") and places[40].source == ((30.0,), "reference")
    for place in places.values():
        row = judge.judge(own, place)
        assert not judge.passes(row), row
        assert row["crossings"] == 0 and abs(row["volume"]) < 1e-3
    # it swells as it bends until it lies on the wall in front of it, half a millimetre further, and not through it
    P = own.system.points(places[40].x, own.matrices((40.0,)))
    wall = own.half.bones["beside/humerus"][0]
    low, high = wall.min(0), wall.max(0)
    before = P[: own.system.start[1]]
    before = before[((before > low) & (before < high))[:, :2].all(1)]
    assert low[2] - region.REACH < before[:, 2].max() < low[2]
    # the more it bends the shorter the flesh is by itself
    flesh = own.cages["brachialis"].kept & own.fibres["brachialis"].clear
    assert places[40].r[flesh].mean() < places[20].r[flesh].mean() < 1

    # and what a model shows of it by weights alone, beside itself
    V, F = half.soft["brachialis"]
    share = np.clip((V[:, 1] - half.skeleton.positions[half.skeleton.index("forearm_r")][1]) / 0.02 + 0.5, 0, 1)
    joints = np.tile([half.skeleton.index("upper_arm_r"), half.skeleton.index("forearm_r"), 0, 0], (len(V), 1))
    weights, cell = np.stack([share, 1 - share, 0 * share, 0 * share], axis=1), np.zeros(len(V), int)
    layer = types.SimpleNamespace(V=V, joints=joints, weights=weights, cell=cell, shapes=None, drive=None)
    shown_as = types.SimpleNamespace(
        structure=types.SimpleNamespace(id="brachialis", layer="muscles"), side="r", cell=0
    )
    m = types.SimpleNamespace(plain={}, skeleton=half.skeleton, layers={"muscles": layer}, instances=[shown_as])
    monkeypatch.setattr(solve, "kept_places", lambda name, folder=None: (own, found))
    monkeypatch.setattr(judge, "BUILD", tmp_path)
    (tmp_path / "tissue" / "elbow").mkdir(parents=True)
    rows = {row["angles"]: row for row in judge.shown("elbow", m, said.append) if row["model"] == "now"}
    assert rows[(0.0,)]["crossings"] == 0 and rows[(0.0,)]["volume"] == 0 and rows[(0.0,)]["ends off"] < 1e-9
    assert rows[(40.0,)]["volume"] < -0.005 and rows[(40.0,)]["volume of"] == "brachialis"  # skinning keeps no volume
    monkeypatch.undo()
    monkeypatch.setattr(anatomy, "table", lambda: TABLE)
    monkeypatch.setattr(rest, "load", lambda half_=None, log=print: (half, half))

    said.clear()  # the same again takes what is kept, and a further pose begins from it
    _, again = solve.run(["elbow"], workers=1, folder=tmp_path, log=said.append, threads=2)["elbow"]
    assert sum("kept, at rest" in line for line in said) == 3
    assert all(np.array_equal(again[k].x, found[k].x) for k in found)
    kept = solve.kept_places("elbow", tmp_path)[1]
    assert {k for k in kept if k[1] == "reference"} == {k for k in found if k[1] == "reference"}


@pytest.mark.parametrize("angle", [20, 30])  # one fitted, one held back
def test_the_fit_checks_even_a_converged_place_and_rechecks_when_it_changes(elbow, half, monkeypatch, angle):
    own = solve.build("elbow", log=lambda *_: None)
    place, _ = solve.reach(own, ((float(angle),), "reference"), solve.at_rest(own))
    assert place.stands
    place.key = "same inputs"
    monkeypatch.setattr(solve, "kept_places", lambda name: (own, {place.id: place}))
    checked = {}
    row = judge.review(own, place, checked)
    assert not judge.passes(row)
    told = fit.Told("elbow", half, checked)
    assert told.some == ([0] if angle == 20 else [])
    assert judge.review(own, place, checked) is row
    place.report.slip = 2 * judge.SLIP
    assert place.stands
    with pytest.raises(ValueError, match=rf"cannot fit .* elbow reference_{angle} .*FAILS: ends"):
        fit.Told("elbow", half, checked)
    with pytest.raises(ValueError, match="FAILS: ends"):
        fit.Told("elbow", half)


def test_a_pose_that_is_worked_out_anew_begins_where_it_came_to_rest_before(elbow, tmp_path):
    own = solve.build("elbow", log=lambda *_: None)
    first, told = solve.reach(own, ((20.0,), "reference"), solve.at_rest(own))
    again, told_again = solve.reach(own, ((20.0,), "reference"), solve.at_rest(own), before=first)
    assert "places on the way" in told and "from before" in told_again
    assert np.abs(again.x - first.x).max() < 1e-6 and again.report.steps < 5


def test_an_end_that_the_table_calls_slack_is_held_softly_and_told_apart(elbow, monkeypatch):
    firm = solve.build("elbow", log=lambda *_: None)
    monkeypatch.setattr(anatomy, "table", lambda: {**TABLE, "slack": {"brachialis": ["ulna"]}})
    slack, ulna = solve.build("elbow", log=lambda *_: None), len(firm.system.softs) + 1
    for own, held in ((firm, True), (slack, False)):
        s = own.system
        there = s.on.body[s.bonds[:, 1]] == ulna
        assert there.any() and s.core[there].any() == held and s.core[~there].any()
    told = judge.judge(slack, solve.at_rest(slack))
    assert told["slid of"] == "brachialis on ulna" and not judge.judge(firm, solve.at_rest(firm))["slid of"]


def test_an_end_on_what_only_stands_still_there_is_tied_to_no_joint(half, monkeypatch):
    # as latissimus hangs on the fascia of the back, which is no bone and follows several joints of the spine
    soft, bones = half.soft | {"fascia": half.bones["humerus"]}, {"ulna": half.bones["ulna"]}
    sheet = dataclasses.replace(half, soft=soft, bones=bones, weights={"ulna": half.weights["ulna"]})
    spec = TABLE["regions"]["elbow"] | {"bones": ["fascia", "ulna"], "still": {"fascia": "upper_arm_r"}}
    ends = {"brachialis": {"from": ["fascia"], "to": ["ulna"]}}
    monkeypatch.setattr(anatomy, "table", lambda: {**TABLE, "ends": ends, "regions": {"elbow": spec}})
    own = solve.build("elbow", (sheet, sheet), log=lambda *_: None)
    monkeypatch.setattr(solve, "kept_places", lambda name: (own, {}))
    fixed, up = fit.Told("elbow", sheet).fixed["brachialis"], half.soft["brachialis"][0][:, 1]
    assert fixed and set(fixed.values()) == {half.skeleton.index("forearm_r")}
    assert up[list(fixed)].max() < half.skeleton.positions[half.skeleton.index("forearm_r")][1]


def test_an_end_lies_on_its_bone_only_where_the_table_says_that_it_does(half):
    up = half.soft["brachialis"][0][:, 1] - half.skeleton.positions[half.skeleton.index("forearm_r")][1]
    V, F = half.bones["humerus"]
    low = V[:, 1] < V[:, 1].min() + 0.02
    outer = int(np.flatnonzero(low & (V[:, 0] == V[:, 0].max()))[V[low & (V[:, 0] == V[:, 0].max()), 1].argmax()])
    ridge = V + [[0.01, 0, 0]] * (np.arange(len(V)) == outer)[:, None]  # an epicondyle, 26 mm above the joint
    behind = half.bones["ulna"][0] - [0, 0, 0.004], half.bones["ulna"][1]
    muscle = half.soft["brachialis"][0] + [0.008, 0, 0], half.soft["brachialis"][1]  # on that side of it
    arm = dataclasses.replace(
        half, soft={**half.soft, "brachialis": muscle}, bones={"humerus": (ridge, F), "ulna": behind}
    )

    def ends(**more):
        return anatomy.ends(arm, "brachialis", {"from": ["humerus", "ulna"], "to": ["biceps"], **more})

    plain = ends()
    assert list(plain["from"]) == ["humerus"] and up[plain["from"]["humerus"]].min() < 0.021  # 5 mm off the ulna
    between = ends(heights={"humerus": ["forearm", 0.05, 0.1]})
    assert set(between["from"]["humerus"]) == {p for p in plain["from"]["humerus"] if 0.05 <= up[p] <= 0.1}
    assert all(np.array_equal(between["to"][k], plain["to"][k]) for k in plain["to"])
    above = up[ends(below={"humerus": 0.002})["from"]["humerus"]]
    assert above.min() >= ridge[outer, 1] - half.skeleton.positions[half.skeleton.index("forearm_r")][1] - 0.002
    assert above.min() > 0.021 and above.max() == up[plain["from"]["humerus"]].max()
    sheet = ends(sheet={"ulna": 0.007})["from"]
    assert up[sheet["ulna"]].max() < 0 and np.array_equal(sheet["humerus"], plain["from"]["humerus"])
    hung = {"from": ["biceps"], "to": ["ulna"], "heights": {"biceps": ["forearm", 0.0, 0.06]}, "sheet": {}}
    on = anatomy.ends(arm, "brachialis", hung)["from"]["biceps"]  # on a muscle beside it, no further than they are one
    assert len(on) and 0 <= up[on].min() and up[on].max() <= 0.06


def test_an_end_that_is_known_is_fixed_all_over_and_what_is_flesh_has_no_tendon(half, monkeypatch):
    bones, ends = ["humerus", "ulna"], anatomy.ends(half, "brachialis", TABLE["ends"]["brachialis"])
    turned = [spec_of(["forearm.flexion"], [angle]) for angle in (0.0, 130.0)]
    matrices = [half.bone_matrices(bones, pose.matrices(half.skeleton, spec)) for spec in turned]
    placed = {name: np.array([T[b] for T in matrices]) for b, name in enumerate(bones)}
    some, all_ = (region._lasting(half, half.soft["brachialis"][0], ends, placed, whole)["from"]["humerus"]
                  for whole in ((), ("humerus",)))  # fmt: skip
    assert 0 < len(some) < len(all_) == len(ends["from"]["humerus"])  # else only what a fibre can bear in the bend
    asked, real = [], region.fibres.of
    monkeypatch.setattr(region.fibres, "of", lambda *a, tendon=None: asked.append(tendon) or real(*a, tendon=tendon))
    for fleshy in ((), ("brachialis",)):
        monkeypatch.setattr(anatomy, "table", lambda fleshy=fleshy: {**TABLE, "fleshy": fleshy})
        solve.build("elbow", (half, half), log=lambda *_: None)
    assert asked == [None, 0.0]  # told by how thin it is, or no share of it at all


def test_what_lies_beside_a_region_goes_with_its_bone_as_a_wall_that_ends_at_the_joint(half):
    turned = [spec_of(["forearm.flexion"], [angle]) for angle in (0.0, 40.0)]
    matrices = [half.bone_matrices(["humerus", "ulna"], pose.matrices(half.skeleton, spec)) for spec in turned]
    assert len(set(anatomy.ways(matrices))) == 2 and len(set(anatomy.ways(matrices[:1]))) == 1
    walls = anatomy.beside(half, ["biceps"], ["humerus", "ulna"], matrices)
    assert walls.parts("beside") == ["beside/humerus"] and "beside/humerus" not in half.bones
    V, whole = walls.bones["beside/humerus"][0], half.soft["biceps"][0]
    elbow = half.skeleton.positions[half.skeleton.index("forearm_r")][1]
    assert elbow - 0.001 < V[:, 1].min() < elbow + 0.012 and V[:, 1].max() == whole[:, 1].max()
    # where nothing turns it is all of one piece
    still = anatomy.beside(half, ["biceps"], ["humerus", "ulna"], matrices[:1])
    assert len(still.bones["beside/humerus"][0]) == len(whole)


def test_what_lies_beside_the_muscles_moves_out_of_them_and_they_stay(half, monkeypatch):
    monkeypatch.setattr(anatomy, "table", lambda: TABLE)
    V, F = half.soft["biceps"]
    into = dataclasses.replace(half, soft={**half.soft, "biceps": (V - [0, 0, 0.0015], F)})  # a millimetre into it
    found, said = {"brachialis": half.soft["brachialis"][0]}, []
    moved = rest._beside(into, found, said.append)["biceps"]
    assert "0 left" in said[0] and found["brachialis"] is half.soft["brachialis"][0]
    way = np.linalg.norm(moved - into.soft["biceps"][0], axis=1)
    assert 0.0009 < way.max() < 0.0025 and way[V[:, 2] > V[:, 2].max() - 1e-6].max() < 0.0005


def test_a_wall_keeps_still_in_the_model_too(half, monkeypatch):
    monkeypatch.setattr(anatomy, "table", lambda: TABLE)
    V, _ = half.soft["biceps"]
    of = half.skeleton.index
    joints = np.tile([of("upper_arm_r"), of("forearm_r"), 0, 0], (len(V), 1))  # half of each, as evened out weights are
    plain = {"biceps": (joints, np.tile([0.5, 0.5, 0, 0], (len(V), 1)))}
    m = types.SimpleNamespace(plain=plain, skeleton=half.skeleton)
    W = fit.dense(*fit._wall(half, m, "biceps", TABLE["regions"].values()), len(half.skeleton.names))
    up = V[:, 1] - half.skeleton.positions[of("forearm_r")][1]
    assert np.allclose(W.sum(1), 1)
    assert W[up > 0.08, of("forearm_r")].max() < 0.01  # it stands beside the humerus
    assert np.allclose(W[up < -0.045, of("forearm_r")], 0.5, atol=0.06)  # and what lies past the elbow is as before


def test_three_identical_stops_are_not_proof_of_repeatability(elbow, tmp_path, monkeypatch):
    from pipeline.tissue import prove

    own = solve.build("elbow", log=lambda *_: None)
    pose = solve.at_rest(own)
    kept = dataclasses.replace(pose, angles=(20.0,), source=pose.id)
    stopped = dataclasses.replace(
        kept, report=dataclasses.replace(kept.report, at=0.25, settled=False, why="no room", steps=4)
    )
    monkeypatch.setattr(solve, "kept_places", lambda _: (own, {kept.id: kept}))
    monkeypatch.setattr(prove, "BUILD", tmp_path)
    (tmp_path / "tissue" / "elbow").mkdir(parents=True)
    monkeypatch.setattr(prove, "_walk", lambda *_: kept)
    same = prove.prove("elbow", [20], what=("thrice",))
    assert same["thrice"] == {"holds": True, "most": 0.0}
    monkeypatch.setattr(prove, "_walk", lambda *_: stopped)
    failed = prove.prove("elbow", [20], what=("thrice",))
    assert not failed["thrice"]["holds"] and "run 1 no room" in failed["thrice"]["why"]
    monkeypatch.setattr(solve, "kept_places", lambda _: (own, {kept.id: stopped}))
    failed = prove.prove("elbow", [20], what=("thrice",))
    assert not failed["reference"]["holds"] and "step 4" in failed["reference"]["why"]
    assert "thrice" not in failed
