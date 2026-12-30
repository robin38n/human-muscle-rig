import json
import sys
import threading

import pytest

from pipeline import cost, kept, parallel, record

counted = pytest.mark.skipif(sys.platform != "darwin", reason="only macOS counts the instructions of a process")


def _busy(count=300_000):
    cost.units(count)
    return sum(range(count))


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


def test_parts_that_run_at_the_same_time_leave_their_cost_to_what_runs_around_them():
    begun = threading.Barrier(2, timeout=20)

    def part():
        with cost.spending() as spending:
            begun.wait()
            cost.units(5)
            begun.wait()
        return spending.spent

    cost.handed()
    with parallel.threads(2) as pool:
        assert [run.result() for run in [pool.submit(part) for _ in range(2)]] == [None, None]
    assert cost.handed()[1] == 10


def test_a_process_beside_this_one_hands_its_cost_over():
    cost.handed()
    with parallel.Pool(max_workers=2) as pool:
        assert list(pool.imap(_busy, [10, 20, 30])) == [45, 190, 435]
        assert pool.call(_busy, 4) == 6
    instructions, units = cost.handed()
    assert units == 64 and (instructions > 1e8 or sys.platform != "darwin")


def test_a_kept_result_holds_what_making_it_took(monkeypatch, tmp_path):
    monkeypatch.setattr(kept, "build_of", lambda body: tmp_path)
    kept.result("sum", lambda: _busy(7))
    kept.each("squares", lambda items: [x * x for x in items], [1, 2, 3])
    kept.each("squares", lambda items: [x * x for x in items], [1, 2, 3, 4])
    rows = {name: held["spent"] for name, _, held in kept.each_of()}
    assert {name: units for name, (_, units) in rows.items()} == {"sum": 7, "squares": 1}


ROW = {"instructions": 4e10, "units": 100, "reads": ["rig/joints.yaml"]}


@pytest.mark.parametrize(
    "now, told",
    [
        ({}, []),
        ({"instructions": 4.5e10}, []),
        ({"instructions": 2e10}, []),
        ({"instructions": 5e10}, ["model: 1.25 times the instructions for the same work"]),
        ({"instructions": 8e10, "units": 200}, ["model: 2.00 times the work recorded"]),
        ({"instructions": 3e10, "units": 40}, []),
        ({"reads": ["rig/joints.yaml", "rig/shots.yaml"]}, ["model: a change of rig/shots.yaml makes it anew now"]),
    ],
)
def test_the_same_work_may_not_cost_more_and_more_work_has_to_be_recorded(now, told):
    assert record.dearer({"model": ROW | now}, {"model": ROW}, True) == told


def test_instructions_are_compared_only_when_the_tools_are_those_of_the_record():
    assert record.dearer({"model": ROW | {"instructions": 9e10}}, {"model": ROW}, False) == []


def test_a_costly_stage_that_nobody_recorded_is_told_and_a_cheap_one_is_not():
    now = {"new": ROW, "small": ROW | {"instructions": 1e9}}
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
