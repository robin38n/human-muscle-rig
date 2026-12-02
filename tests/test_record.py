"""The record of the examples (DESIGN §36) and the fixtures of the limits: no example measures worse than recorded
beyond the noise, on either model; poses and clips that look right pass, and one that looks wrong fails."""

import json

import pytest

from pipeline import bake, record
from pipeline.paths import BUILD, ROOT

measured = pytest.mark.skipif(not record.VALUES.exists(), reason="run `uv run python -m pipeline all` first")
pickled = pytest.mark.skipif(not (BUILD / "model.pkl").exists(), reason="build the model first")
HOW = "`uv run python -m pipeline record` records the values of the last run on purpose"


@measured
def test_no_example_measures_worse_than_recorded_and_none_is_on_one_side_only():
    values = json.loads(record.VALUES.read_text())["examples"]
    recorded = json.loads(record.RECORD.read_text())["examples"]
    lines = record.worse(values, recorded)
    assert not lines, f"against {record.RECORD.relative_to(ROOT)} ({HOW}):\n" + "\n".join(lines)


@measured
def test_every_measure_recorded_has_its_noise():
    values = json.loads(record.VALUES.read_text())["examples"]
    found = {measure for by in values.values() for got in by.values() for measure in got}
    assert found <= set(record.NOISE), found - set(record.NOISE)
    assert {"full", "lite"} == {variant for by in values.values() for variant in by}


def test_worse_counts_what_got_worse_beyond_the_noise_and_what_is_on_one_side():
    was = {"pose a": {"full": {"flipped": 0.01, "balance": 0.02}}, "clip b": {"lite": {"see_through": 0.001}}}
    assert record.worse(json.loads(json.dumps(was)), was) == []
    better = {"pose a": {"full": {"flipped": 0.009, "balance": 0.03}}, "clip b": {"lite": {"see_through": 0.0}}}
    assert record.worse(better, was) == []  # better values pass: lower flips, a centre of mass further inside
    noise = record.NOISE
    within = {"pose a": {"full": {"flipped": 0.01 + noise["flipped"] / 2, "balance": 0.02 - noise["balance"] / 2}},
              "clip b": {"lite": {"see_through": 0.001 + noise["see_through"] / 2}}}  # fmt: skip
    assert record.worse(within, was) == []
    lines = record.worse({"pose a": {"full": {"flipped": 0.012, "balance": 0.015}}}, was)
    assert lines == [
        "clip b: not in this run",
        "pose a, full: balance 0.015, recorded 0.02",
        "pose a, full: flipped 0.012, recorded 0.01",
    ]
    lines = record.worse({**was, "pose c": {}, "pose a": {"full": {"flipped": 0.01}, "lite": {}}}, was)
    assert lines == ["pose a, full: balance not measured in this run", "pose c: not recorded"]


@pickled
def test_poses_and_clips_that_look_right_pass_and_a_pose_that_looks_wrong_fails(tmp_path):
    results = bake.run(ROOT / "tests" / "data" / "limits_look_right.yaml", tmp_path / "right", log=lambda *_: None)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    with pytest.raises(SystemExit, match=r"check\(s\) failed"):
        bake.run(ROOT / "tests" / "data" / "limits_look_wrong.yaml", tmp_path / "wrong", log=lambda *_: None)
    results = {r["name"]: r for r in json.loads((tmp_path / "wrong" / "report.json").read_text())}
    detail = results["see-through"]["detail"]
    assert not results["see-through"]["ok"] and detail.startswith("pose arms_up_blades_turned: "), detail
    assert "of the rays (limit 0.15%), most on " in detail, detail
