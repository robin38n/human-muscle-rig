import dataclasses
import types

import numpy as np
import pytest

from pipeline import pose, rig
from pipeline.forms import spec_of
from pipeline.tissue import anatomy, cells, equilibrium, fit, judge, measure, region, rest, solve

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


def test_straight_edges_follow_affine_motion_but_can_miss_the_tissue_between_vertices(elbow):
    own = solve.build("elbow", log=lambda *_: None)
    s, box = own.system, own.cages["brachialis"]
    compare = measure.edge_midpoints(own)
    assert compare(s.X)["maximum"] == 0
    affine = s.X @ np.array([[0, -2, 0], [1, 0, 0], [0.5, 0, 0.5]]) + [1, 2, 3]
    assert compare(affine)["maximum"] < 1e-12

    x = s.X.copy()
    x[:, 2] += s.X[:, 1] ** 2
    edge = s.on.edges[s.on.edges[:, 0] < s.start[1]]
    c, t, w = box.find(s.rest[edge].mean(1))
    ok = c >= 0
    pts = (s.carry @ x)[edge[ok]].mean(1)
    nodes = box.corners[c[ok, None], cells.KUHN[t[ok]]]
    inside = np.einsum("ni,nij->nj", w[ok], x[s.of_soft[0][nodes]])
    distances = np.linalg.norm(inside - pts, axis=1)
    report = compare(x)
    assert report["total"] == len(edge) and report["mapped"] == ok.sum()
    assert report["maximum"] == pytest.approx(distances.max()) and report["maximum"] > 0
    hit = (edge[ok] == report["edge"]).all(1)
    assert hit.sum() == 1 and distances[hit][0] == pytest.approx(distances.max())
    box.member = np.full_like(box.member, -1)
    assert measure.edge_midpoints(own)(x) == {"total": len(edge), "mapped": 0, "maximum": None}


def test_regions_reuse_the_rest_geometry_but_each_has_its_own_system(elbow, half, tmp_path, monkeypatch):
    seen = []

    def load(log):
        seen.append(1)
        return half, half

    monkeypatch.setattr(rest, "load", load)
    monkeypatch.setattr(solve, "KEPT", tmp_path)
    monkeypatch.setitem(TABLE["regions"], "other", TABLE["regions"]["elbow"])
    results = solve.run(["elbow", "other"], sets=(), workers=1, log=lambda *_: None)
    left, right = (results[name][0] for name in ("elbow", "other"))
    assert len(seen) == 1
    assert left.system is not right.system
    assert solve._stamp(left) == solve._stamp(right)
    left.system.X = left.system.X + 1e-8
    assert not np.array_equal(left.system.X, right.system.X)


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
    P = own.system.points(places[40].x, own.matrices((40.0,)))
    wall = own.half.bones["beside/humerus"][0]
    low, high = wall.min(0), wall.max(0)
    before = P[: own.system.start[1]]
    before = before[((before > low) & (before < high))[:, :2].all(1)]
    assert low[2] - region.REACH < before[:, 2].max() < low[2]
    flesh = own.cages["brachialis"].kept & own.fibres["brachialis"].clear
    assert places[40].r[flesh].mean() < places[20].r[flesh].mean() < 1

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
    rows, _ = judge.table("elbow", said.append)
    assert len(rows) == 3 and all(row["edge midpoints"]["muscle"] == "brachialis" for row in rows)
    rows = {row["angles"]: row for row in judge.shown("elbow", m, said.append) if row["model"] == "now"}
    assert rows[(0.0,)]["crossings"] == 0 and rows[(0.0,)]["volume"] == 0 and rows[(0.0,)]["ends off"] < 1e-9
    assert rows[(40.0,)]["volume"] < -0.005 and rows[(40.0,)]["volume of"] == "brachialis"
    monkeypatch.undo()
    monkeypatch.setattr(anatomy, "table", lambda: TABLE)
    monkeypatch.setattr(rest, "load", lambda half_=None, log=print: (half, half))

    said.clear()
    results = solve.run(["elbow"], workers=1, folder=tmp_path, log=said.append, threads=2, keep_regions=False)
    assert anatomy._tree.cache_info().currsize == 0
    small, again = results["elbow"]
    assert small is None
    assert sum("kept, at rest" in line for line in said) == 3
    assert all(np.array_equal(again[k].x, found[k].x) for k in found)
    kept = solve.kept_places("elbow", tmp_path)[1]
    assert {k for k in kept if k[1] == "reference"} == {k for k in found if k[1] == "reference"}


def test_scheduling_only_needs_muscle_data_for_passive_loads(elbow, tmp_path):
    own = solve.build("elbow", log=lambda *_: None)
    assert not own.motion.half.soft
    stamp = solve._stamp(own)
    source = solve.at_rest(own, key=stamp)
    for load in ("reference", 0.0, 0.5, 1.0):
        target = ((20.0,), load)
        assert solve._key(stamp, own.motion, target, source) == solve._key(stamp, own, target, source)
    full, found = solve.run(["elbow"], ("held",), "passive", 1, folder=tmp_path, keep_regions=False)["elbow"]
    assert full is None
    assert found[((30.0,), "passive")].stands
    kept = solve.kept_places("elbow", tmp_path)[1]
    assert all(kept[p].key == place.key for p, place in found.items())


def test_another_way_to_a_missed_pose_is_planned_without_the_whole_region(elbow, tmp_path):
    work = solve._Work("elbow", solve.ALL, "reference", None, tmp_path, lambda *_: None)
    work.own = work.own.motion
    ((place, source),) = work.ready()
    begin, stopped = work.done[source], equilibrium.Report(0.5, False, "surfaces still crossing")
    work.noted(place, solve.Place(*place, begin.x, begin.r, stopped, source=source))
    other = work.ready()
    assert other and (place, source) not in other


def test_single_activation_is_solved_from_relaxed_rest_even_at_zero_angle(elbow, tmp_path, monkeypatch):
    spec = TABLE["regions"]["elbow"]
    monkeypatch.setitem(spec, "active", ["brachialis"])
    monkeypatch.setitem(spec, "pilot", [[0], [10]])
    targets = solve.places_of(spec, ("pilot",), 0.5)
    assert targets == [((0.0,), 0.5), ((10.0,), 0.5)]
    _, found = solve.run(["elbow"], ("pilot",), 0.5, 1, folder=tmp_path, keep_regions=False)["elbow"]
    _, saved = solve.kept_places("elbow", tmp_path)
    assert found[targets[0]].source == ((0.0,), 0.0)
    assert np.min(found[targets[0]].r) < 1
    for goal in targets:
        assert saved[goal].stands and saved[goal].key == found[goal].key


@pytest.mark.parametrize("angle", [20, 30])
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


def test_earlier_nodes_are_starting_points_only_for_the_same_route_and_layout(elbow, tmp_path):
    kwargs = dict(workers=1, folder=tmp_path, log=lambda *_: None)
    _, cold = solve.run(["elbow"], **kwargs)["elbow"]
    assert solve.save_starts("elbow", tmp_path) == 3
    own, places = solve.kept_places("elbow", tmp_path)
    path = tmp_path / "starts.npz"
    starts = solve._starts(own, path)
    first, second = ((20.0,), "reference"), ((30.0,), "reference")
    rest = places[places[first].source]
    assert solve._route(own, second, rest) not in starts
    assert solve._route(own, second, places[first]) in starts
    own.system.X = own.system.X + 1e-8
    with pytest.raises(ValueError, match="different rest geometry"):
        solve._starts(own, path)
    solve.run(["elbow"], **kwargs, keep_regions=False, warm=True)
    other, warm = solve.kept_places("elbow", tmp_path)
    assert cold.keys() == {key for key in warm if key[1] == "reference"}
    for key in cold:
        place = warm[key]
        if place.source:
            assert place.warm and cold[key].key != place.key and place.source == cold[key].source
            assert not judge.passes(judge.judge(other, place))
    with np.load(path) as old:
        arrays = dict(old)
    route = solve._route(other, second, warm[first])
    arrays["x" + route][0, 0] += 1e-8
    np.savez(path, **arrays)
    log = []
    solve.run(["elbow"], **(kwargs | {"log": log.append}), warm=True)
    again, partly = solve.kept_places("elbow", tmp_path)
    assert any("reference_20: kept" in line for line in log)
    assert not any("reference_30: kept" in line for line in log)
    assert partly[first].key == warm[first].key
    assert partly[second].key != warm[second].key
    assert not judge.passes(judge.judge(again, partly[second]))
    way = solve._route(other, first, rest)
    arrays["x" + way][0, 0] = np.nan
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="starting positions"):
        solve._starts(other, path)
    arrays["x" + way].fill(0.0)
    np.savez(path, **arrays)
    _, fallback = solve.run(["elbow"], **kwargs, warm=True)["elbow"]
    assert fallback[second].key != partly[second].key
    assert not fallback[first].warm and fallback[first].stands
    np.testing.assert_allclose(fallback[first].x, cold[first].x, rtol=0, atol=1e-8)


def test_a_released_joint_only_supplies_a_start_when_the_whole_pose_stands_again(elbow, tmp_path, monkeypatch):
    own, places = solve.run(["elbow"], workers=1, folder=tmp_path, log=lambda *_: None)["elbow"]
    monkeypatch.setattr(solve, "kept_places", lambda *_: (own, places))
    a, b, c = (places[((angle,), "reference")] for angle in (20, 30, 40))
    joint = solve.equilibrium.Given(0.5, ("brachialis", "ulna"), [0], 0.0, 0.0, joint=True)
    b.given = [joint]
    calls = []

    def confirm(body, p):
        calls.append(p.id)
        return judge.restored(body, p)

    def starts():
        calls.clear()
        solve.save_starts("elbow", tmp_path, restored=confirm)
        return solve._starts(own, tmp_path / "starts.npz")

    assert solve.save_starts("elbow", tmp_path) == 1
    route = solve._route(own, c.id, b)
    saved = starts()
    assert len(saved) == 3 and calls == [b.id]
    for key, place in ((solve._route(own, b.id, a), b), (route, c)):
        x, r = saved[key]
        np.testing.assert_array_equal(x, place.x)
        np.testing.assert_array_equal(r, place.r)
    old = solve._key("stamp", own, c.id, b)
    own.start_keys = {route: "earlier"}
    assert solve._key("stamp", own, c.id, b) == old
    b.given = [dataclasses.replace(joint, joint=False)]
    assert len(starts()) == 1 and not calls
    b.given = [joint]
    original = judge._balance
    for balance in (None, {"residual": np.inf}, {"residual": 0.0, "move": np.inf}):
        monkeypatch.setattr(judge, "_balance", lambda *_, result=balance: result)
        assert len(starts()) == 1 and calls == [b.id]
    monkeypatch.setattr(judge, "_balance", original)
    b.report = dataclasses.replace(b.report, slip=2 * judge.SLIP)
    assert len(starts()) == 1 and calls == [b.id]


def test_a_pose_must_balance_the_fibre_forces_in_the_saved_state(elbow, half, monkeypatch):
    own = solve.build("elbow", log=lambda *_: None)
    place, _ = solve.reach(own, ((20.0,), "reference"), solve.at_rest(own))
    place.key = "same inputs"
    monkeypatch.setattr(solve, "kept_places", lambda _: (own, {place.id: place}))
    checked = {}
    row = judge.review(own, place, checked)
    assert not judge.passes(row)
    assert row["restored"]["residual"] <= solve.equilibrium.FORCE
    assert row["restored"]["move"] <= solve.equilibrium.MOVE
    with monkeypatch.context() as altered:

        def wide(rhs):
            step = np.zeros_like(rhs)
            step[np.flatnonzero(own.system.free)[0], 0] = 2 * solve.equilibrium.MOVE * own.system.length
            return step

        altered.setattr(own.system, "_solved", wide)
        rebuilt = judge.judge(own, place)
        assert rebuilt["move"] == row["move"]
        assert judge.passes(rebuilt) == ["restored move"]
        with pytest.raises(ValueError, match=r"restored move.*node [0-9]+"):
            fit.Told("elbow", half)
    place.r = own.none()
    other = judge.review(own, place, checked)
    assert other["residual"] == row["residual"]
    assert judge.passes(other) == ["restored residual"]
    assert other["restored"]["structures"] == ["brachialis"]
    with pytest.raises(ValueError, match=r"restored residual.*node [0-9]+ brachialis"):
        fit.Told("elbow", half, checked)


def test_a_fit_needs_the_same_skeleton_and_rest_surfaces_as_the_solve(elbow, half, monkeypatch):
    own = solve.build("elbow", log=lambda *_: None)
    monkeypatch.setattr(solve, "kept_places", lambda _: (own, {}))
    sk = dataclasses.replace(half.skeleton, positions=half.skeleton.positions.copy())
    sk.positions[sk.index("forearm_r"), 2] += 0.006
    with pytest.raises(ValueError, match="elbow.*skeleton"):
        fit.Told("elbow", dataclasses.replace(half, skeleton=sk))
    for name, meshes in (("brachialis", "soft"), ("ulna", "bones")):
        original = getattr(half, meshes)
        V, F = original[name]
        changed = original | {name: (V + 0.001, F)}
        with pytest.raises(ValueError, match=f"elbow.*{name}"):
            fit.Told("elbow", dataclasses.replace(half, **{meshes: changed}))


def test_a_pose_that_is_worked_out_anew_begins_where_it_came_to_rest_before(elbow, monkeypatch):
    own = solve.build("elbow", log=lambda *_: None)
    first, told = solve.reach(own, ((20.0,), "reference"), solve.at_rest(own))
    again, told_again = solve.reach(own, ((20.0,), "reference"), solve.at_rest(own), before=first)
    assert "places on the way" in told and "from before" in told_again
    assert not first.warm and again.warm
    assert np.abs(again.x - first.x).max() < 1e-6 and again.report.steps < 5
    monkeypatch.setattr(own.system, "again", lambda *_, **kw: None)
    restarted, _ = solve.reach(own, first.id, solve.at_rest(own), before=first)
    assert restarted.reached and not restarted.warm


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
    ridge = V + [[0.01, 0, 0]] * (np.arange(len(V)) == outer)[:, None]
    behind = half.bones["ulna"][0] - [0, 0, 0.004], half.bones["ulna"][1]
    muscle = half.soft["brachialis"][0] + [0.008, 0, 0], half.soft["brachialis"][1]
    arm = dataclasses.replace(
        half, soft={**half.soft, "brachialis": muscle}, bones={"humerus": (ridge, F), "ulna": behind}
    )

    def ends(**more):
        return anatomy.ends(arm, "brachialis", {"from": ["humerus", "ulna"], "to": ["biceps"], **more})

    plain = ends()
    assert list(plain["from"]) == ["humerus"] and up[plain["from"]["humerus"]].min() < 0.021
    between = ends(heights={"humerus": ["forearm", 0.05, 0.1]})
    assert set(between["from"]["humerus"]) == {p for p in plain["from"]["humerus"] if 0.05 <= up[p] <= 0.1}
    assert all(np.array_equal(between["to"][k], plain["to"][k]) for k in plain["to"])
    above = up[ends(below={"humerus": 0.002})["from"]["humerus"]]
    assert above.min() >= ridge[outer, 1] - half.skeleton.positions[half.skeleton.index("forearm_r")][1] - 0.002
    assert above.min() > 0.021 and above.max() == up[plain["from"]["humerus"]].max()
    sheet = ends(sheet={"ulna": 0.007})["from"]
    assert up[sheet["ulna"]].max() < 0 and np.array_equal(sheet["humerus"], plain["from"]["humerus"])
    hung = {"from": ["biceps"], "to": ["ulna"], "heights": {"biceps": ["forearm", 0.0, 0.06]}, "sheet": {}}
    on = anatomy.ends(arm, "brachialis", hung)["from"]["biceps"]
    assert len(on) and 0 <= up[on].min() and up[on].max() <= 0.06


@pytest.mark.parametrize("way", [1, -1])
def test_what_comes_from_the_back_of_a_septum_looks_forwards_beside_the_edge_of_the_bone(way):
    V, F = box([-0.01, 0.0, -0.01], [0.01, 0.2, 0.01], (2, 40, 2))
    V[(V[:, 0] > 0.009) & (V[:, 1] < 0.011), 0] += 0.02
    flesh, G = box([0.0, 0.005, -0.03], [0.03, 0.205, -0.008], (3, 4, 2))
    half = types.SimpleNamespace(parts=lambda name: [name], bones={"humerus": (V * [way, 1, 1], F[:, ::way])})
    half.soft = {"flesh": (flesh * [way, 1, 1], G[:, ::way])}
    held = flesh[anatomy.on_septum(half, "flesh", {"septum": {"humerus": 0.022}})["humerus"]].round(3)
    assert (held[:, 2] == -0.008).all() and held[:, 1].max() == 0.205
    assert [0.03, 0.005, -0.008] in held.tolist() and held[:, 0].min() == 0.01
    assert anatomy.on_septum(half, "flesh", {}) == {}


def test_what_a_septum_holds_is_bound_also_where_the_origin_has_ended(half, monkeypatch):
    spec = {"from": ["humerus"], "to": ["ulna"], "short": 0.06}
    monkeypatch.setattr(anatomy, "table", lambda: {**TABLE, "ends": {"brachialis": spec}})
    turned = [spec_of(["forearm.flexion"], [90.0])]
    held = lambda: region.fixed(half, ["brachialis"], ["humerus", "ulna"], turned)[0]["brachialis"]["from"]  # noqa: E731
    plain, V = held()["humerus"], half.soft["brachialis"][0]
    low = np.setdiff1d(np.flatnonzero(V[:, 1] < V[plain, 1].min()), plain)[:3]
    monkeypatch.setattr(anatomy, "on_septum", lambda *_: {"humerus": low})
    assert np.array_equal(held()["humerus"], np.union1d(plain, low))


def test_an_end_that_is_known_is_fixed_all_over_and_what_is_flesh_has_no_tendon(half, monkeypatch):
    bones, ends = ["humerus", "ulna"], anatomy.ends(half, "brachialis", TABLE["ends"]["brachialis"])
    turned = [spec_of(["forearm.flexion"], [angle]) for angle in (0.0, 130.0)]
    matrices = [half.bone_matrices(bones, pose.matrices(half.skeleton, spec)) for spec in turned]
    placed = {name: np.array([T[b] for T in matrices]) for b, name in enumerate(bones)}
    some, all_ = (region._lasting(half, half.soft["brachialis"][0], ends, placed, whole)["from"]["humerus"]
                  for whole in ((), ("humerus",)))  # fmt: skip
    assert 0 < len(some) < len(all_) == len(ends["from"]["humerus"])
    asked, real = [], region.fibres.of
    monkeypatch.setattr(region.fibres, "of", lambda *a, tendon=None: asked.append(tendon) or real(*a, tendon=tendon))
    for fleshy in ((), ("brachialis",)):
        monkeypatch.setattr(anatomy, "table", lambda fleshy=fleshy: {**TABLE, "fleshy": fleshy})
        solve.build("elbow", (half, half), log=lambda *_: None)
    assert asked == [None, 0.0]


def test_what_lies_beside_a_region_goes_with_its_bone_as_a_wall_that_ends_at_the_joint(half):
    turned = [spec_of(["forearm.flexion"], [angle]) for angle in (0.0, 40.0)]
    matrices = [half.bone_matrices(["humerus", "ulna"], pose.matrices(half.skeleton, spec)) for spec in turned]
    assert len(set(anatomy.ways(matrices))) == 2 and len(set(anatomy.ways(matrices[:1]))) == 1
    walls = anatomy.beside(half, ["biceps"], ["humerus", "ulna"], matrices)
    assert walls.parts("beside") == ["beside/humerus"] and "beside/humerus" not in half.bones
    V, whole = walls.bones["beside/humerus"][0], half.soft["biceps"][0]
    elbow = half.skeleton.positions[half.skeleton.index("forearm_r")][1]
    assert elbow - 0.001 < V[:, 1].min() < elbow + 0.012 and V[:, 1].max() == whole[:, 1].max()
    still = anatomy.beside(half, ["biceps"], ["humerus", "ulna"], matrices[:1])
    assert len(still.bones["beside/humerus"][0]) == len(whole)


def test_what_lies_beside_the_muscles_moves_out_of_them_and_they_stay(half, monkeypatch):
    monkeypatch.setattr(anatomy, "table", lambda: TABLE)
    V, F = half.soft["biceps"]
    into = dataclasses.replace(half, soft={**half.soft, "biceps": (V - [0, 0, 0.0015], F)})
    found, said = {"brachialis": half.soft["brachialis"][0]}, []
    moved = rest._beside(into, found, said.append)["biceps"]
    assert "0 left" in said[0] and found["brachialis"] is half.soft["brachialis"][0]
    way = np.linalg.norm(moved - into.soft["biceps"][0], axis=1)
    assert 0.0009 < way.max() < 0.0025 and way[V[:, 2] > V[:, 2].max() - 1e-6].max() < 0.0005


def test_a_wall_keeps_still_in_the_model_too(half, monkeypatch):
    monkeypatch.setattr(anatomy, "table", lambda: TABLE)
    V, _ = half.soft["biceps"]
    of = half.skeleton.index
    joints = np.tile([of("upper_arm_r"), of("forearm_r"), 0, 0], (len(V), 1))
    plain = {"biceps": (joints, np.tile([0.5, 0.5, 0, 0], (len(V), 1)))}
    m = types.SimpleNamespace(plain=plain, skeleton=half.skeleton)
    W = fit.dense(*fit._wall(half, m, "biceps", TABLE["regions"].values()), len(half.skeleton.names))
    up = V[:, 1] - half.skeleton.positions[of("forearm_r")][1]
    assert np.allclose(W.sum(1), 1)
    assert W[up > 0.08, of("forearm_r")].max() < 0.01
    assert np.allclose(W[up < -0.045, of("forearm_r")], 0.5, atol=0.06)


def test_proofs_restore_the_joint_faces_and_full_stiffness_of_the_final_step(elbow, monkeypatch):
    from pipeline.tissue import prove

    own = solve.build("elbow", log=lambda *_: None)
    s = own.system
    place, _ = solve.reach(own, ((20.0,), "reference"), solve.at_rest(own))
    assert place.stands
    T = own.matrices(place.angles)
    opened, meet, calls = [*own.shut(T)], s.meet, []

    def measured(parted, P, tight):
        assert parted is opened[0] and tight is opened[1]
        calls.append(True)
        meet(parted, P, tight)

    monkeypatch.setattr(own, "shut", lambda _: opened)
    monkeypatch.setattr(s, "meet", measured)
    s.begin()
    s._hold(s._held_at(s.X, s.rest))
    assert s.taken < 1
    _, _, forces = prove._like(own, own.names, place)
    assert calls == [True] and s.taken == 1 and s.pressures is None
    assert set(forces) == set(own.bones)
    assert not judge.passes(judge.judge(own, place))
    assert calls == [True, True]


def test_three_identical_stops_are_not_proof_of_repeatability(elbow, tmp_path, monkeypatch):
    from pipeline.tissue import prove

    own = solve.build("elbow", log=lambda *_: None)
    pose = solve.at_rest(own)
    kept, _ = solve.reach(own, ((20.0,), "reference"), pose)
    stopped = dataclasses.replace(
        kept, report=dataclasses.replace(kept.report, at=0.25, settled=False, why="no room", steps=4)
    )
    monkeypatch.setattr(solve, "kept_places", lambda _: (own, {kept.id: kept}))
    monkeypatch.setattr(prove, "BUILD", tmp_path)
    (tmp_path / "tissue" / "elbow").mkdir(parents=True)
    monkeypatch.setattr(prove, "_walk", lambda *_: kept)
    same = prove.prove("elbow", [20], what=("thrice",))
    assert same["thrice"] == {"holds": True, "most": 0.0}
    different = dataclasses.replace(kept, r=kept.r.copy())
    different.r.flat[0] = np.nextafter(different.r.flat[0], 0.0)
    trials = iter((kept, different, kept))
    monkeypatch.setattr(prove, "_walk", lambda *_: next(trials))
    failed = prove.prove("elbow", [20], what=("thrice",))
    assert not failed["thrice"]["holds"] and failed["thrice"]["most"] == 0.0
    assert "shortening" in failed["thrice"]["why"]
    monkeypatch.setattr(prove, "_walk", lambda *_: stopped)
    failed = prove.prove("elbow", [20], what=("thrice",))
    assert not failed["thrice"]["holds"] and "run 1 no room" in failed["thrice"]["why"]
    monkeypatch.setattr(solve, "kept_places", lambda _: (own, {kept.id: stopped}))
    failed = prove.prove("elbow", [20], what=("thrice",))
    assert not failed["reference"]["holds"] and "step 4" in failed["reference"]["why"]
    assert "thrice" not in failed


def test_comparison_requires_a_valid_reference_and_a_return_on_the_same_path(elbow, tmp_path, monkeypatch):
    from pipeline.tissue import prove

    own = solve.build("elbow", log=lambda *_: None)
    places = {}
    monkeypatch.setattr(solve, "kept_places", lambda _: (own, places))
    monkeypatch.setattr(prove, "BUILD", tmp_path)
    (tmp_path / "tissue" / "elbow").mkdir(parents=True)

    def back():
        return prove.prove("elbow", [20], what=("back",))

    assert not back()["reference"]["holds"]
    kept, _ = solve.reach(own, ((20.0,), "reference"), solve.at_rest(own))
    places[kept.id] = kept
    assert not back()["back"]["holds"]
    farther, _ = solve.reach(own, ((40.0,), "reference"), kept)
    places[farther.id] = farther
    assert back()["back"]["from"] == (40.0,)
    farther.report.slip = 2 * judge.SLIP
    assert "ends" in back()["back"]["why"]
    kept.report.slip = 2 * judge.SLIP
    assert "ends" in back()["reference"]["why"]


def test_the_return_leg_does_not_change_load_or_turn_the_forearm_instead_of_extending():
    from pipeline.tissue import prove

    start = ((71.0, 0.0), "reference")

    def after(angles, load="reference"):
        return types.SimpleNamespace(angles=angles, load=load, source=start, stands=True)

    places = {1: after((80, -20)), 2: after((100, 0), 0.5), 3: after((60, 0))}
    assert prove._beyond(start, places) is None
    places.update({4: after((90, 0)), 5: after((80, 0))})
    assert prove._beyond(start, places) is places[4]


def test_a_wider_region_may_add_bones_but_cannot_drop_a_reference_reaction():
    from pipeline.tissue import prove

    P = np.zeros((2, 3))
    force = {"ulna": np.array([0, 0, 1]), "humerus": np.array([0, 0, -1])}
    args = ["brachialis"], [0, 2], P, P, np.ones(2), force
    limit = prove.SURFACE, prove.REACTION
    assert prove._compare(*args, force | {"radius": np.ones(3)}, limit)["holds"]
    row = prove._compare(*args, {"ulna": force["ulna"]}, limit)
    assert not row["holds"] and "humerus" in row["why"]


def test_a_small_muscle_cannot_hide_behind_the_surface_area_of_a_large_one():
    from pipeline.tissue import prove

    P = np.zeros((101, 3))
    Q = P.copy()
    Q[0, 0] = 4 * prove.SURFACE
    Q[-1, 0] = 2 * prove.SURFACE
    force = {"bone": np.array([0, 0, 1])}
    args = ["large", "small"], [0, 100, 101], P, Q, np.ones(101)
    row = prove._compare(*args, force, force, (prove.SURFACE, prove.REACTION))
    assert not row["holds"]
    assert row["surface of"] == "small"
    assert row["surface"] == (2 * prove.SURFACE, 4 * prove.SURFACE)
    assert row["muscles"]["large"][0] == 0
    Q[-1, 0] = prove.SURFACE
    assert prove._compare(*args, force, force, (prove.SURFACE, prove.REACTION))["holds"]
    assert not prove._compare(*args, force, {}, (prove.SURFACE, prove.REACTION))["holds"]
