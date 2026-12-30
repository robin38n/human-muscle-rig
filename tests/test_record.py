import json

import numpy as np
import pytest
import yaml

from pipeline import pose, record, stages, verify
from pipeline.paths import BODIES, ROOT
from tests.baked import DATA, failed, judged
from tests.test_verify import armed_trunk

measured = pytest.mark.parametrize("body_", BODIES)
HOW = "`uv run python -m pipeline record` records the values of the last run on purpose"
COST = "the same work may not cost more; more work may, and `uv run python -m pipeline record --only cost` records it"


def measured_on(body_):
    values, kept = record.files_of(body_)
    if not values.exists():
        pytest.skip(f"run `uv run python -m pipeline all --body {body_}` first")
    return json.loads(values.read_text())["examples"], kept


@measured
def test_no_example_measures_worse_than_recorded_and_none_is_on_one_side_only(body_):
    values, kept = measured_on(body_)
    lines = record.worse(values, json.loads(kept.read_text())["examples"])
    assert not lines, f"against {kept.relative_to(ROOT)} ({HOW}):\n" + "\n".join(lines)


@measured
def test_no_stage_costs_more_than_recorded(body_):
    held = json.loads(measured_on(body_)[1].read_text())
    lines = record.dearer(record.costs(body_), held["cost"], held["tools"] == record.tools())
    assert not lines, f"{COST}:\n" + "\n".join(lines)


@measured
def test_every_measure_recorded_has_its_noise(body_):
    values, _ = measured_on(body_)
    found = {measure for got in values.values() for measure in got}
    assert found <= set(record.NOISE), found - set(record.NOISE)


def test_worse_counts_what_got_worse_beyond_the_noise_and_what_is_on_one_side():
    was = {"pose a": {"flipped": 0.01, "balance": 0.02}, "clip b": {"see_through": 0.001}}
    assert record.worse(json.loads(json.dumps(was)), was) == []
    better = {"pose a": {"flipped": 0.009, "balance": 0.03}, "clip b": {"see_through": 0.0}}
    assert record.worse(better, was) == []
    noise = record.NOISE
    within = {"pose a": {"flipped": 0.01 + noise["flipped"] / 2, "balance": 0.02 - noise["balance"] / 2},
              "clip b": {"see_through": 0.001 + noise["see_through"] / 2}}  # fmt: skip
    assert record.worse(within, was) == []
    lines = record.worse({"pose a": {"flipped": 0.013, "balance": 0.01}}, was)
    assert lines == [
        "clip b: not in this run",
        "pose a: balance 0.01, recorded 0.02",
        "pose a: flipped 0.013, recorded 0.01",
    ]
    lines = record.worse({**was, "pose c": {}, "pose a": {"flipped": 0.01}}, was)
    assert lines == ["pose a: balance not measured in this run", "pose c: not recorded"]


def test_the_shoulder_behind_the_body_passes_at_the_end_of_its_range_and_with_the_elbows_above_a_bar(models, tmp_path):
    path = DATA / "shoulder_behind.yaml"
    _, results = judged(path, tmp_path)
    assert not failed(results), results
    spec = yaml.safe_load(path.read_text())["poses"]["hang_behind"]
    end = yaml.safe_load((ROOT / "rig" / "limits.yaml").read_text())["limits"]["upper_arm"]["flexion"]["limit"][0]
    assert spec["upper_arm"]["flexion"] == end


def test_the_wrist_bent_back_to_the_end_of_its_range_passes_in_a_lean_on_flat_palms(models, tmp_path):
    path = DATA / "wrist_back.yaml"
    _, results = judged(path, tmp_path)
    assert not failed(results), results
    spec = yaml.safe_load(path.read_text())["poses"]["lean_on_box"]
    end = yaml.safe_load((ROOT / "rig" / "limits.yaml").read_text())["limits"]["hand"]["flexion"]["limit"][0]
    assert spec["hand"]["flexion"] == end


def test_poses_and_clips_that_look_right_pass_and_a_pose_that_looks_wrong_fails(models, tmp_path):
    _, results = judged(DATA / "limits_look_right.yaml", tmp_path / "right")
    assert not failed(results), results
    _, results = judged(DATA / "limits_look_wrong.yaml", tmp_path / "wrong")
    detail = results["see-through"]["detail"]
    assert not results["see-through"]["ok"] and detail.startswith("pose arms_up_blades_turned: "), detail
    assert "of the rays (limit 0.16%), most on " in detail, detail


def test_the_checks_give_the_worst_values_of_each_example_and_the_record_collects_them(monkeypatch, tmp_path):
    m = armed_trunk()
    path = tmp_path / "motion.yaml"
    path.write_text("poses:\n  rest: {public: true}\n  reach: {forearm: {flexion: -35}}\n")
    motion = pose.Motion(m.skeleton, path)
    rotations = np.tile([0.0, 0.0, 0.0, 1.0], (7, 3, 1))
    rotations[:, 2] = [pose.quat((0, 0, 1), -6 * f) for f in range(7)]
    clip = {"name": "swing", "times": np.arange(7) / 30, "rotations": rotations}
    monkeypatch.setattr(record, "VALUES", tmp_path / "values.json")
    found = [{} for _ in range(3)]
    verify.check_deformation(m, [clip], motion, values=found[0])
    verify.check_contacts(m, [clip], motion, found[1])
    verify.check_limbs(m, [clip], motion, values=found[2])
    written = record.write(found)
    assert set(written) == {"pose rest", "pose reach", "clip swing"}
    limbs = {"limbs_upper", "limbs_thigh", "limbs_lower"}
    assert set(written["clip swing"]) == {"distorted", "flipped", "volume_low", "volume_high"} | limbs
    assert json.loads(record.VALUES.read_text())["examples"] == written


def test_the_record_takes_only_the_values_of_a_run_that_checked_the_repository_as_it_is(monkeypatch, tmp_path):
    values, kept = tmp_path / "values.json", tmp_path / "record.json"
    values.write_text(json.dumps({"examples": {"pose a": {"miss": 0.001}}}))
    for name, value in (("VALUES", values), ("RECORD", kept), ("ROOT", tmp_path)):
        monkeypatch.setattr(record, name, value)
    stale = {False: "made from other values", True: "file rig/motion/a.yaml changed"}
    monkeypatch.setattr(stages, "why", lambda stage, blender: stale[blender])
    with pytest.raises(SystemExit, match=r"\(file rig/motion/a\.yaml changed\)"):
        record.record()
    assert not kept.exists()
    stale[True] = None
    monkeypatch.setattr(record, "costs", dict)
    record.record("cost")
    assert json.loads(kept.read_text())["examples"] == {}
    record.record()
    assert json.loads(kept.read_text())["examples"] == {"pose a": {"miss": 0.001}}
