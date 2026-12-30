import json
import threading

import pytest

from pipeline import cost, kept, parallel, record, trace

counted = pytest.mark.skipif(not cost.counted(), reason="only macOS counts instructions, and not in a virtual machine")


def _busy(count=300_000):
    cost.units(count)
    return sum(range(count))


def _adds(count):
    return sum(range(count))


def _broken(count):
    cost.units(1)
    raise ValueError("broken")


@counted
def test_the_same_work_takes_the_same_instructions_whatever_else_the_processor_does():
    spent = []
    for _ in range(5):
        with cost.spending() as spending:
            _busy()
        spent.append(spending.spent)
    least, most = min(spent)[0], max(spent)[0]
    assert least > 1e6 and most < 1.1 * least and {units for _, units in spent} == {300_000}


def test_what_an_inner_part_spent_is_told_once():
    with cost.spending() as outer:
        cost.units(3)
        with cost.spending() as inner:
            cost.units(4)
    assert inner.spent[1] == 4 and outer.spent[1] == 3


def test_parts_that_run_at_the_same_time_are_each_told_their_own_cost():
    begun = threading.Barrier(2, timeout=20)

    def part(count):
        with cost.spending() as spending:
            begun.wait()
            _busy(count)
            begun.wait()
        return spending.spent

    cost.handed()
    with parallel.threads(2) as pool:
        (little, few), (much, many) = pool.map(part, (100_000, 900_000))
    assert (few, many) == (100_000, 900_000) and (much > 5 * little or not cost.counted())
    assert cost.handed()[1] == 0


@pytest.mark.parametrize("cores", ["1", "3"])
def test_what_helping_threads_spend_counts_for_who_asked_them(monkeypatch, cores):
    monkeypatch.setenv("PIPELINE_JOBS", cores)
    with cost.spending() as spending:
        assert len(parallel.tmap(_busy, [200_000] * 6)) == 6
        with pytest.raises(ValueError, match="broken"):
            parallel.tmap(_broken, [1, 2, 3])
    instructions, units = spending.spent
    assert 1_200_000 < units <= 1_200_003 and (instructions > 1e7 or not cost.counted())


@counted
def test_a_process_hands_over_what_any_of_its_threads_did_but_no_part_twice():
    cost.handed()
    apart = threading.Thread(target=_adds, args=(900_000,))
    apart.start()
    apart.join()
    with cost.spending() as told:
        _adds(3_000_000)
    rest = cost.handed()[0]
    assert rest > 5e6 and told.spent[0] > 1.5 * rest


def test_a_process_beside_this_one_hands_its_cost_over():
    cost.handed()
    with parallel.Pool(max_workers=2) as pool:
        assert list(pool.imap(_busy, [10, 20, 30])) == [45, 190, 435]
        assert pool.call(_busy, 4) == 6
    instructions, units = cost.handed()
    assert units == 64 and (instructions > 1e8 or not cost.counted())


def test_a_kept_result_holds_what_making_it_took(monkeypatch, tmp_path):
    monkeypatch.setattr(kept, "build_of", lambda body: tmp_path)
    kept.result("sum", lambda: _busy(7))
    kept.each("squares", lambda items: [x * x for x in items], [1, 2, 3])
    kept.each("squares", lambda items: [x * x for x in items], [1, 2, 3, 4])
    rows = {name: held["spent"] for name, _, held in kept.each_of()}
    assert {name: units for name, (_, units) in rows.items()} == {"sum": 7, "squares": 4}


@counted
def test_what_two_results_share_is_in_the_cost_of_both_but_not_of_the_one_around_them(monkeypatch, tmp_path):
    monkeypatch.setattr(kept, "build_of", lambda body: tmp_path)
    shared = trace.once(lambda: _adds(3_000_000))
    kept.result("first", shared)
    kept.result("around", lambda: kept.result("second", shared))
    spent = {name: held["spent"][0] for name, _, held in kept.each_of()}
    assert spent["second"] == pytest.approx(spent["first"], rel=0.1) and spent["around"] < spent["second"] / 2


def test_the_pictures_and_the_files_are_recorded_as_one_stage_each_and_the_checks_one_by_one(monkeypatch, tmp_path):
    monkeypatch.setattr(kept, "build_of", lambda body: tmp_path)
    kept.result("closeups/full", lambda: _busy(1))
    kept.each("carry-groups", lambda items: items, [1, 2])
    for count, name in enumerate(("renders/front", "renders/back", "artifacts/a.glb", "checks/a", "checks/b"), start=2):
        kept.result(name, lambda count=count: _busy(count))
    units = {name: row["units"] for name, row in record.costs().items()}
    assert units == {"renders": 5, "artifacts": 4, "checks/a": 5, "checks/b": 6}


def test_parts_made_one_after_the_other_cost_what_they_do_at_once(monkeypatch, tmp_path):
    monkeypatch.setattr(kept, "build_of", lambda body: tmp_path)
    for items in ([1, 2], [1, 2, 3, 4], [3, 4, 5]):
        kept.each("sums", lambda items: [_adds(300_000) for _ in items], items, prune=True)
    kept.each("at once", lambda items: [_adds(300_000) for _ in items], [3, 4, 5])
    costs = record.costs()
    assert costs["sums"]["units"] == costs["at once"]["units"] == 3
    if cost.counted():
        assert 0.8 < costs["sums"]["instructions"] / costs["at once"]["instructions"] < 1.25


ROW = {"instructions": 4e10, "units": 100, "reads": ["rig/joints.yaml"]}


@pytest.mark.parametrize(
    "now, told",
    [
        ({}, []),
        ({"instructions": 4.5e10}, []),
        ({"instructions": 2e10}, []),
        ({"instructions": 4e10 + record.LOADED_BY_THE_FIRST}, []),
        ({"instructions": 5.6e10}, ["model: 1.40 times the instructions for the same work"]),
        ({"instructions": 8e10, "units": 200}, ["model: 2.00 times the work recorded"]),
        ({"instructions": 3e10, "units": 40}, []),
        ({"instructions": 0, "units": 0}, ["model: stands without what it cost"]),
        ({"reads": ["rig/joints.yaml", "rig/shots.yaml"]}, ["model: a change of rig/shots.yaml makes it anew now"]),
    ],
)
def test_the_same_work_may_not_cost_more_and_more_work_has_to_be_recorded(now, told):
    assert record.dearer({"model": ROW | now}, {"model": ROW}, True) == told


def test_instructions_are_compared_only_when_the_tools_are_those_of_the_record():
    assert record.dearer({"model": ROW | {"instructions": 9e10}}, {"model": ROW}, False) == []


def test_a_computer_that_counts_no_instructions_is_not_compared_with_one_that_does(monkeypatch):
    here = record.tools()
    monkeypatch.setattr(cost, "counted", lambda: not here["counts_instructions"])
    assert record.tools() != here


def test_a_costly_stage_that_nobody_recorded_is_told_and_a_cheap_one_is_not():
    now = {"new": ROW, "small": ROW | {"instructions": 1e9}, "on the limit": ROW | {"instructions": 1.5e10}}
    assert record.dearer(now, {}, True) == ["new: 40 billion instructions, not recorded"]


def test_the_record_keeps_a_cost_that_only_the_counter_moved(monkeypatch, tmp_path):
    values, held = tmp_path / "values.json", tmp_path / "record.json"
    values.write_text(json.dumps({"examples": {}}))
    held.write_text(json.dumps({"examples": {}, "cost": {"a": ROW, "b": ROW, "c": ROW, "gone": ROW}, "tools": "t"}))
    now = {"a": ROW | {"instructions": 4.1e10}, "b": ROW | {"instructions": 5.1234e10}, "c": ROW | {"units": 9}}
    for name, value in (("VALUES", values), ("RECORD", held), ("ROOT", tmp_path)):
        monkeypatch.setattr(record, name, value)
    monkeypatch.setattr(record, "tools", lambda: "t")
    monkeypatch.setattr(record, "costs", lambda: now)
    monkeypatch.setattr("pipeline.stages.why", lambda stage, blender: None)
    record.record()
    assert json.loads(held.read_text())["cost"] == {"a": ROW, "b": ROW | {"instructions": 5.12e10}, "c": ROW}
