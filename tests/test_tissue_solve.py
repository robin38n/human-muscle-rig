import itertools
import os
import pickle
import types
from unittest.mock import patch

import numpy as np
import pytest

from pipeline.tissue import anatomy, cage, fibres, judge, prove, solve

from .test_tissue_equilibrium import box

REST = ((0.0, 0.0), "reference")


def at(*angles, load="reference"):
    return tuple(map(float, angles)), load


@pytest.mark.parametrize("fraction", [0.9999696662072652, np.nextafter(1.0, 0.0)])
def test_reports_do_not_round_a_short_step_up_to_the_goal_or_a_small_volume_down_to_zero(fraction):
    report = solve.equilibrium.Report(fraction, False, "contact", steps=7, least_volume=0.0000123)
    place = solve.Place(*at(150, 0), np.empty(0), np.empty(0), report)
    for text in (solve._told(place), prove._failed("arm", None, place)):
        assert f"{fraction} of the way" in text
        assert "least J 1.23e-05" in text
    row = vars(report) | {"inner volume": 0.0, "crossing": [], "released": []}
    assert f"step 7 at {fraction}" in judge._failure(row, ["not reached"])


@pytest.mark.parametrize("protocol", [4, pickle.HIGHEST_PROTOCOL])
def test_a_checkpoint_changes_only_when_the_entire_write_succeeds(tmp_path, protocol):
    path = tmp_path / "region.pkl"
    saved = np.arange(12000)
    solve._save(path, saved, protocol)
    expected = pickle.dumps(saved, protocol=protocol)
    assert path.read_bytes() == expected

    def interrupted(value, stream, protocol):
        stream.write(b"incomplete")
        stream.flush()
        assert path.read_bytes() == expected
        assert list(tmp_path.glob("*.pkl")) == [path]
        raise OSError("no space")

    with patch.object(pickle, "dump", interrupted), pytest.raises(OSError, match="no space"):
        solve._save(path, saved + 1, protocol)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == expected
    solve._save(path, saved + 1, protocol)
    np.testing.assert_array_equal(solve._read_region(path), saved + 1)


def test_pool_obeys_the_process_budget_before_limiting_worker_threads(monkeypatch):
    monkeypatch.setenv("PIPELINE_JOBS", "3")
    monkeypatch.setattr(os, "cpu_count", lambda: 32)
    for on_card, asked, crews in ((0, None, [3]), (2, None, [2, 1]), (2, 2, [2]), (1, 1, [1])):
        monkeypatch.setattr(solve.device, "on_card", lambda workers, many=on_card: many)
        with patch.object(solve, "ProcessPoolExecutor") as pool:
            solve.run([], workers=asked)
        assert [call.args[0] for call in pool.call_args_list] == crews
        starts = [call.args[2] for call in pool.call_args_list]
        assert starts == [None, solve.device.without_card][: len(crews)]
        assert os.environ["PIPELINE_JOBS"] == "3"


def test_the_card_gets_the_longest_chains_and_the_processor_what_little_hangs_on(tmp_path, monkeypatch):
    chain, leaves = [at(20, 0), at(40, 0), at(60, 0)], [at(0, 10), at(0, -30)]
    works = [_work(tmp_path, monkeypatch, [*leaves, *chain], REST)]
    assert solve._chains(works[0].ways) == {leaves[0]: 1, leaves[1]: 1, **dict(zip(chain, (3, 2, 1)))}
    assert [place for _, place, _ in solve._longest_first(works)] == [chain[0], leaves[1], leaves[0]]


def test_a_worker_keeps_surface_trees_only_until_the_region_changes(monkeypatch):
    monkeypatch.setattr(solve, "_open", {})
    monkeypatch.setattr(solve, "_read_region", lambda _: types.SimpleNamespace(cages={}))
    first = solve._region("arm")
    vertices = np.eye(3) * anatomy.SAMPLING
    faces = np.array([[0, 1, 2]])
    old = anatomy.nearest(vertices, vertices, faces)
    assert solve._region("arm") is first
    assert anatomy._tree.cache_info().currsize == 1
    solve._region("hip")
    assert anatomy._tree.cache_info().currsize == 0
    new = anatomy.nearest(vertices, vertices.copy(), faces.copy())
    assert all(np.array_equal(a, b) for a, b in zip(old, new))


def test_the_nearest_surface_sample_is_strictly_inside_the_search_radius():
    s = anatomy.SAMPLING
    vertices = np.eye(3) * s
    faces = np.array([[0, 1, 2]])
    asked = vertices[0] + np.array([[s / 2, 0, 0], [s, 0, 0], [2 * s, 0, 0]])
    far, hit = anatomy.nearest(asked, vertices, faces, s)
    assert far[0] == pytest.approx(s / 2)
    assert np.isinf(far[1:]).all()
    np.testing.assert_array_equal(hit[0], vertices[0])
    np.testing.assert_allclose(anatomy.away(asked, vertices, faces), [s / 2, s, 2 * s])


def test_every_pose_is_reached_from_the_nearest_one_before_it():
    wanted = [at(90, 0), at(30, 0), at(60, 0), at(60, -80)]
    assert solve.plan(wanted, {REST: None}) == [
        (at(30, 0), REST), (at(60, 0), at(30, 0)), (at(90, 0), at(60, 0)), (at(60, -80), at(60, 0))]  # fmt: skip


def test_each_way_is_costed_once_and_ties_keep_target_then_source_order(monkeypatch):
    first, second, diagonal = at(30, 0), at(0, 30), at(30, 30)
    calls, distance = [], solve.far

    def counted(p, q):
        calls.append((p, q))
        return distance(p, q)

    monkeypatch.setattr(solve, "far", counted)
    assert solve.plan([diagonal, first, second], [REST], {(diagonal, REST)}) == [
        (first, REST),
        (diagonal, first),
        (second, REST),
    ]
    assert len(set(calls)) == len(calls) == 5
    assert solve.plan([first, second, diagonal], [REST])[-1] == (diagonal, first)


def test_no_pose_is_reached_from_a_deeper_one_where_another_way_leads_there():
    wanted = [at(140, 20), at(120, 40), at(80, 40), at(80, 0), at(120, 0), at(0, -60), at(20, -30)]
    ways = dict(solve.plan(wanted, {REST: None}))
    assert ways[at(120, 40)] == at(80, 40)
    assert ways[at(140, 20)] == at(120, 0) and ways[at(0, -60)] == REST
    assert dict(solve.plan(wanted, {REST: None}, {(at(0, -60), REST)}))[at(0, -60)] == at(20, -30)


def test_a_deep_bend_is_gone_into_once_and_the_other_joint_is_turned_there(tmp_path, monkeypatch):
    wanted = [at(*q) for q in ((120, 0), (120, -30), (120, -60), (150, -60), (150, 0), (160, -60), (160, 0), (160, 40))]
    near, once = (dict(solve.plan(wanted, {REST: None}, deep=deep)) for deep in (np.inf, 120))
    assert near[at(150, -60)] == at(120, -60) and near[at(160, -60)] == at(150, -60)
    assert once[at(150, 0)] == at(120, 0) and once[at(160, 0)] == at(150, 0)
    assert once[at(150, -60)] == at(150, 0) and once[at(160, -60)] == once[at(160, 40)] == at(160, 0)
    assert all(once[q] == near[q] for q in wanted[:3])
    table = {"turns": _Pressed.turns, "deep": 120, "fit": [q[0] for q in wanted]}
    monkeypatch.setattr(anatomy, "table", lambda: {"regions": {"leg": table}})
    monkeypatch.setattr(solve, "build", lambda *_, **__: _Pressed())
    monkeypatch.setattr(solve, "_stamp", lambda _: "")
    ways = solve._Work("leg", ("fit",), "reference", None, tmp_path, lambda *_: None).ways
    assert dict(ways) == once and [p[0][0] for p, _ in ways][:3] == [160, 160, 160]


def test_a_way_that_failed_is_gone_round_and_none_is_left_open():
    wanted = [at(30, 0), at(60, 0)]
    around = solve.plan(wanted, {REST: None}, {(at(60, 0), at(30, 0))})
    assert around == [(at(30, 0), REST), (at(60, 0), REST)]
    assert solve.plan([at(60, 0)], {REST: None}, {(at(60, 0), REST)}) == []


def test_a_way_through_a_wall_is_taken_only_where_there_is_no_other():
    beside, before, goal = at(20, 20), at(50, 0), at(60, 20)
    wanted, shut = [beside, before, goal], {(goal, beside)}
    passes = lambda p, q: (p, q) not in shut  # noqa: E731
    assert dict(solve.plan(wanted, {REST: None}))[goal] == beside
    ways = dict(solve.plan(wanted, {REST: None}, passes=passes))
    assert ways == {beside: REST, before: REST, goal: before}
    shut |= {(goal, before), (goal, REST)}
    assert dict(solve.plan(wanted, {REST: None}, passes=passes))[goal] in (beside, before)


@pytest.mark.parametrize("walls, passes", [((15.0, 45.0), False), ((45.0, 90.0), True), ((0.0, 25.0), True)])
def test_a_way_passes_where_no_bone_lies_in_a_wall_that_neither_end_stands_in(walls, passes):
    own = object.__new__(solve._Work)
    low, high = walls
    own.own = types.SimpleNamespace(
        clash=lambda angles, walls: [("humerus", "beside/ribs")] if walls and low <= angles[0] <= high else []
    )
    assert own._passes(at(50, 0), at(10, 0)) == passes


def _work(tmp_path, monkeypatch, wanted, *rests):
    own, free = object.__new__(solve._Work), types.SimpleNamespace(clash=lambda *_, **__: [])
    own.name, own.log, own.folder, own.path, own.own, own.stamp = "arm", lambda *_: None, tmp_path, None, free, ""
    own.wanted, own.done, own.busy, own.barred, own.missed = wanted, dict.fromkeys(rests), set(), set(), {}
    own.looked = set()
    own.deep = np.inf
    own.ways = solve.plan(wanted, own.done)
    monkeypatch.setattr(solve, "_key", lambda *_: "")
    return own


def test_which_worker_is_done_first_does_not_change_the_ways(tmp_path, monkeypatch):
    a, b, goal = at(10, 10), at(0, 30), at(20, 30)
    own = _work(tmp_path, monkeypatch, [a, b, goal], REST)
    for place in (a, b):
        assert own.ready()[0][0] == place
        own.busy.add(place)
    own.done[b] = own.busy.discard(b)
    assert not own.ready()
    own.done[a] = own.busy.discard(a)
    assert own.ready()[0] == (goal, a)


def test_what_failed_is_tried_another_way_only_once_the_rest_is_done(tmp_path, monkeypatch):
    a, b = at(30, 0), at(60, 0)
    own = _work(tmp_path, monkeypatch, [a, b], REST)
    own.busy.add(a)
    assert not own.ready()
    own.busy.clear()
    own.noted(a, types.SimpleNamespace(reached=False, source=REST))
    assert own.ready()[0] == (b, REST)
    own.done[b] = None
    assert own.ready()[0] == (a, b)
    own.noted(a, types.SimpleNamespace(reached=False, source=b))
    assert not own.ready()


@pytest.mark.parametrize("settled", [True, False])
def test_a_restart_can_replay_both_attempts_without_repeating_the_first_failure(tmp_path, monkeypatch, settled):
    a, b = at(30, 0), at(60, 0)
    work = _work(tmp_path, monkeypatch, [a, b], REST)
    for goal, source, ok in ((a, REST, False), (b, REST, True), (a, b, settled)):
        assert work.ready()[0] == (goal, source)
        report = solve.equilibrium.Report(1, ok, "" if ok else "stopped")
        result = solve.Place(*goal, None, None, report, source=source)
        work.came(goal, source, result, "")
    assert not work.ready()
    replay = _work(tmp_path, monkeypatch, [a, b], REST)
    assert not replay.ready()
    assert replay.barred == work.barred and replay.done.keys() == work.done.keys()
    assert replay.places()[a].source == b
    stale = _work(tmp_path, monkeypatch, [a, b], REST)
    monkeypatch.setattr(solve, "_key", lambda *_: "changed")
    assert stale.ready()[0] == (a, REST)


def test_a_failure_on_one_way_is_not_taken_for_that_on_another(tmp_path, monkeypatch):
    goal, slack = at(-8, 0, load=0.5), ((0.0, 0.0), 0.0)
    own = _work(tmp_path, monkeypatch, [goal], REST, slack)
    first = own.ready()[0][1]
    failed = types.SimpleNamespace(
        key="", source=first, reached=False, report=types.SimpleNamespace(why="barred"), given=[]
    )
    monkeypatch.setattr(solve.pickle, "loads", lambda _: failed)
    (tmp_path / f"{solve.named(goal)}.pkl").write_bytes(b"")
    second = _work(tmp_path, monkeypatch, [goal], REST, slack).ready()[0]
    assert second == (goal, slack if first == REST else REST)


class _Pressed:
    turns, system = ["flexion", "abduction"], types.SimpleNamespace(X=np.zeros((4, 3)), matrix=None)

    def clash(self, angles, walls=False):
        return [("ribs", "humerus"), ("humerus", "ribs")] if angles == (20.0, -20.0) else []

    def none(self):
        return np.ones((1, 6))


def test_an_old_solution_with_a_released_contact_and_its_children_need_a_new_rest(tmp_path, monkeypatch):
    near, far = at(30, 0), at(60, 0)
    table = {"turns": _Pressed.turns, "fit": [near[0], far[0]]}
    monkeypatch.setattr(anatomy, "table", lambda: {"regions": {"arm": table}})
    monkeypatch.setattr(solve, "build", lambda *_, **__: _Pressed())
    monkeypatch.setattr(solve, "_stamp", lambda _: "geometry")
    monkeypatch.setattr(solve, "_key", lambda stamp, own, target, source: source.key + solve.named(target))

    def work():
        return solve._Work("arm", ("fit",), "reference", None, tmp_path, lambda *_: None)

    old = work()
    reached = solve.equilibrium.Report(1, True)
    given = solve.equilibrium.Given(0.5, ("a", "b"), [0, 1, 2, 3], 1e-6, 1, joint=True)
    for target, source in ((near, REST), (far, near)):
        key = solve._key(old.stamp, old.own, target, old.done[source])
        found = solve.Place(*target, None, None, reached, [given] if target == near else [], source, key)
        old.came(target, source, found, "")

    found = solve.kept_places("arm", tmp_path)[1]
    assert near not in found and far not in found
    now = work()
    assert now.ready()[0] == (near, REST)
    fixed = old.done[near]
    fixed.key = solve._result_key(fixed.key, fixed.given)
    now.came(near, REST, fixed, "")
    found = solve.kept_places("arm", tmp_path)[1]
    assert near in found and far not in found
    assert work().ready()[0] == (far, near)


def test_a_pose_without_room_is_told_at_once_and_no_way_leads_to_it_or_on_from_it(tmp_path, monkeypatch):
    table, said = {"turns": _Pressed.turns, "fit": [[10, -10], [20, -20], [30, -30]]}, []
    monkeypatch.setattr(anatomy, "table", lambda: {"regions": {"shoulder": table}})
    monkeypatch.setattr(solve, "build", lambda *_, **__: _Pressed())
    monkeypatch.setattr(solve, "_stamp", lambda _: "")
    monkeypatch.setattr(solve, "_key", lambda *_: "")
    own = solve._Work("shoulder", ("fit",), "reference", None, tmp_path, said.append)
    near, pressed, far = at(10, -10), at(20, -20), at(30, -30)
    assert own.ways == [(near, REST), (far, near)]
    found = own.places()[pressed]
    assert not found.reached and found.report.why == "no room, humerus and ribs lie in each other"
    assert len(said) == 1 and found.report.why in said[0]
    assert solve.pickle.loads((tmp_path / f"{solve.named(pressed)}.pkl").read_bytes()).id == pressed

    table |= {"fit": [near[0], far[0]], "blocked": [pressed[0]]}
    own = solve._Work("shoulder", ("fit",), "reference", None, tmp_path, said.append)
    assert own.ways == [(near, REST), (far, near)] and len(said) == 2 and found.report.why in said[1]
    table["blocked"] = [[10, 0]]
    with pytest.raises(ValueError, match="its bones have room"):
        solve._Work("shoulder", ("fit",), "reference", None, tmp_path, said.append)


def test_poses_that_are_added_later_change_no_way_to_the_others(tmp_path, monkeypatch):
    table = {"turns": _Pressed.turns, "fit": [[40, 0], [80, 0]], "held": [[80, 30]]}
    monkeypatch.setattr(anatomy, "table", lambda: {"regions": {"shoulder": table}})
    monkeypatch.setattr(solve, "build", lambda *_, **__: _Pressed())
    monkeypatch.setattr(solve, "_stamp", lambda _: "")
    monkeypatch.setattr(solve, "_key", lambda *_: "")
    ways = lambda *sets: solve._Work("shoulder", sets, "reference", None, tmp_path, lambda *_: None).ways  # noqa: E731
    before = ways("fit", "held")
    assert before == [(at(40, 0), REST), (at(80, 0), at(40, 0)), (at(80, 30), at(80, 0))]
    table |= {"more": [[60, 0]], "moves": [[60, 30], [20, 0]]}
    assert ways("fit", "held") == before
    every = ways(*solve.ALL)
    assert every[:3] == before and dict(every)[at(60, 0)] == at(40, 0) and dict(every)[at(60, 30)] == at(60, 0)
    assert ways("moves") == [(p, q) for p, q in every if p != at(80, 0) and p != at(80, 30)]
    assert ways("held") == before


def test_a_load_counts_as_a_way_of_its_own():
    assert solve.far(at(0, 0, load=0.0), at(0, 0, load=1.0)) == solve.LOAD
    assert solve.far(at(0, 0, load=0.0), at(0, 0, load=0.5)) == solve.LOAD / 2
    assert solve.far(at(3, 0), at(0, 4)) == 5


def test_the_regions_of_the_table_name_what_they_need():
    table = anatomy.table()
    for name, spec in table["regions"].items():
        assert set(spec["soft"]) <= set(table["ends"]), name
        fitted, back = spec["fit"] + spec.get("more", []), spec["held"] + spec["moves"]
        assert not {tuple(a) for a in fitted} & {tuple(a) for a in back}, name
        assert len(back) >= 0.2 * len(fitted + back), f"{name}: a fifth of the poses is kept back from the fit"
        assert not {tuple(a) for a in spec.get("blocked", [])} & {tuple(a) for a in fitted + back}, name
        for kind in ("fit", "more", "pilot", "held", "moves", "blocked"):
            assert all(len(angles) == len(spec["turns"]) for angles in spec.get(kind, []))
        assert all(turn.count(".") == 1 for turn in spec["turns"])


@pytest.mark.parametrize("longer", [1.0, 1.25])
def test_the_sections_of_a_bar_are_its_own(longer):
    wide, thick = 0.0237, 0.0154
    V, F = box([0.0002, 0, 0.0003], [0.0002 + wide, 0.12 - 1e-9, 0.0003 + thick], (3, 14, 2))
    own = cage.around(V, F, 0.008)
    ends = [np.flatnonzero(np.abs(own.X[:, 1] - y) < 1e-9) for y in (0.0, own.X[:, 1].max())]
    way = fibres.of(own, *ends, tendon=0.0)
    x = own.X * [longer**-0.5, longer, longer**-0.5]
    system = types.SimpleNamespace(X=own.X, of_soft=[np.arange(len(own.X))])
    half = types.SimpleNamespace(soft={"bar": (V, F)})
    region = types.SimpleNamespace(names=["bar"], cages={"bar": own}, fibres={"bar": way}, system=system, half=half)
    for section in judge.sections(region, types.SimpleNamespace(x=x), "bar"):
        assert section["area"] == pytest.approx(wide * thick / longer, rel=1e-3)
        assert np.allclose(section["axes"], [4 * side / 12**0.5 / longer**0.5 for side in (thick, wide)], rtol=1e-3)
        assert section["stretch"] == pytest.approx(longer, rel=1e-3) and section["J"] == pytest.approx(1, abs=1e-9)


def _region(shift=0.0):
    cube = np.array(list(itertools.product((0, 0.01), repeat=3)))
    X = np.concatenate([cube, cube + [0.02 + shift, 0, 0]])
    system = types.SimpleNamespace(X=X, n=16, of_soft=[np.arange(8), np.arange(8, 16)], first_cell=np.array([0, 1, 2]),
                                   softs=[types.SimpleNamespace(name=n) for n in ("one", "other")],
                                   cells=types.SimpleNamespace(corners=np.arange(16).reshape(2, 8)))  # fmt: skip
    return types.SimpleNamespace(system=system, none=lambda: np.ones((2, 6)))


def test_a_place_is_carried_on_to_a_region_meshed_a_little_differently():
    before, now = _region(), _region(0.0004)
    moved, r = np.repeat([[0.0, 0.003, 0], [0.001, 0, 0]], 8, axis=0), np.repeat([[0.8], [0.9]], 6, axis=1)
    place = solve.Place((30.0,), "reference", before.system.X + moved, r, None, frame=solve._frame(before))
    assert solve.carried(place, before) is place
    there = solve.carried(place, now)
    assert np.allclose(there.x, now.system.X + moved) and np.allclose(there.r, r)
    now.system.softs[1].name = "a third"
    assert solve.carried(place, now) is None


@pytest.mark.parametrize("shift", [0.0, 0.0004])
def test_coincident_rest_nodes_retain_their_separate_displacements(shift):
    before, now = _region(), _region(0.0004)
    for region in before, now:
        region.system.X[7] = region.system.X[0]
    now.system.X[:8, 1] += shift
    x = before.system.X.copy()
    x[[0, 7], 2] += [0.001, -0.002]
    place = solve.Place((30.0,), "reference", x.copy(), before.none(), None, frame=solve._frame(before))
    there = solve.carried(place, now)
    assert np.array_equal(there.x[:8, 2], x[:8, 2])
    assert np.allclose(there.x[:8, 1], x[:8, 1] + shift)
    assert np.array_equal(place.x, x)


def test_coincident_cells_keep_their_own_shortening_when_a_different_muscle_is_remeshed():
    before, now = _region(), _region(0.0004)
    for region in before, now:
        region.system.cells.corners = region.system.cells.corners[[0, 0, 1]]
        region.system.first_cell = np.array([0, 2, 3])
        region.none = lambda: np.ones((3, 6))
    r = np.repeat([[0.7], [0.9], [0.8]], 6, axis=1)
    place = solve.Place((30.0,), "reference", before.system.X, r, None, frame=solve._frame(before))
    assert np.array_equal(solve.carried(place, now).r, r)


def test_separate_nodes_stay_in_order_among_coincident_points_when_nodes_are_added():
    a, b, c = np.eye(3)
    assert np.array_equal(solve._matches(np.array([a, b, a, c]), np.array([a, c, a, b, c])), [0, 3, 2, 1, 3])


def test_coincident_points_shift_together_even_when_their_indices_overlap():
    a, b, c = np.eye(3)
    assert np.array_equal(solve._matches(np.array([a, a, b, c]), np.array([b, a, a, c])), [2, 0, 1, 3])


@pytest.mark.parametrize("group", [1, 3])
def test_a_muscle_with_no_old_nodes_or_cells_cannot_supply_a_start(group):
    now = _region()
    frame = solve._frame(now)
    frame[group][:] = 0
    place = solve.Place((30.0,), "reference", now.system.X, now.none(), None, frame=frame)
    assert solve.carried(place, now) is None
