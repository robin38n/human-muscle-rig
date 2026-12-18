"""The record of the examples (DESIGN §36) and the fixtures of the limits: no example measures worse than recorded
beyond the noise, on either model; poses and clips that look right pass, and one that looks wrong fails."""

import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from pipeline import bake, pose, record, stages, verify
from pipeline.checks import body, surface
from pipeline.paths import BODIES, BUILD, ROOT
from tests.test_verify import armed_trunk

measured = pytest.mark.parametrize("body_", BODIES)
pickled = pytest.mark.skipif(not (BUILD / "model.pkl").exists(), reason="build the model first")
HOW = "`uv run python -m pipeline record` records the values of the last run on purpose"


def measured_on(body_):
    """(the values of the last run on a body, the path of their record)."""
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
def test_every_measure_recorded_has_its_noise(body_):
    values, _ = measured_on(body_)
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
def test_the_shoulder_behind_the_body_passes_at_the_end_of_its_range_and_with_the_elbows_above_a_bar(tmp_path):
    path = ROOT / "tests" / "data" / "shoulder_behind.yaml"  # a fixture, not an example (DESIGN 38)
    results = bake.run(path, tmp_path, log=lambda *_: None)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    spec = yaml.safe_load(path.read_text())["poses"]["hang_behind"]
    end = yaml.safe_load((ROOT / "rig" / "limits.yaml").read_text())["limits"]["upper_arm"]["flexion"]["limit"][0]
    assert spec["upper_arm"]["flexion"] == end  # the hang stays at the end of the range


@pickled
def test_the_wrist_bent_back_to_the_end_of_its_range_passes_in_a_lean_on_flat_palms(tmp_path):
    path = ROOT / "tests" / "data" / "wrist_back.yaml"  # a fixture, not an example (DESIGN 39)
    results = bake.run(path, tmp_path, log=lambda *_: None)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    spec = yaml.safe_load(path.read_text())["poses"]["lean_on_box"]
    end = yaml.safe_load((ROOT / "rig" / "limits.yaml").read_text())["limits"]["hand"]["flexion"]["limit"][0]
    assert spec["hand"]["flexion"] == end  # the lean stays at the end of the range


@pickled
def test_poses_and_clips_that_look_right_pass_and_a_pose_that_looks_wrong_fails(tmp_path):
    results = bake.run(ROOT / "tests" / "data" / "limits_look_right.yaml", tmp_path / "right", log=lambda *_: None)
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    with pytest.raises(SystemExit, match=r"check\(s\) failed"):
        bake.run(ROOT / "tests" / "data" / "limits_look_wrong.yaml", tmp_path / "wrong", log=lambda *_: None)
    results = {r["name"]: r for r in json.loads((tmp_path / "wrong" / "report.json").read_text())}
    detail = results["see-through"]["detail"]
    assert not results["see-through"]["ok"] and detail.startswith("pose arms_up_blades_turned: "), detail
    assert "of the rays (limit 0.16%), most on " in detail, detail


def test_the_record_does_not_measure_again_what_the_checks_measured_on_a_frame(monkeypatch, tmp_path):
    m = armed_trunk()
    path = tmp_path / "motion.yaml"
    path.write_text("poses:\n  rest: {public: true}\n  reach: {forearm: {flexion: -35}}\n")
    motion = pose.Motion(m.skeleton, path)
    rotations = np.tile([0.0, 0.0, 0.0, 1.0], (7, 3, 1))
    rotations[:, 2] = [pose.quat((0, 0, 1), -6 * f) for f in range(7)]
    clip = {"name": "swing", "times": np.arange(7) / 30, "rotations": rotations}
    release = SimpleNamespace(rigged=m, full=m, lite=m, clips=[clip])
    frames = ["pose rest", "pose reach"] + [f"swing frame {f}" for f in range(7)]
    counts = {variant: {name: (0, 1) for name in frames} for variant in ("full", "lite")}
    calls = Counter()
    deformation, depth = body.deformation, body.Limbs.depth
    monkeypatch.setattr(body, "deformation", lambda *a, **k: calls.update(deformation=1) or deformation(*a, **k))
    monkeypatch.setattr(body.Limbs, "depth", lambda self, q: calls.update(limbs=1) or depth(self, q))
    monkeypatch.setattr(body, "crossing_share", lambda contacts, q: calls.update(crossing=1) or 0.0)
    monkeypatch.setattr(surface, "follower", lambda full, lite: lambda q: calls.update(follow=1) or (0.0, 0, 0.0))
    memo = {}  # the checks of one verification and the record share it
    verify.check_deformation(m, [clip], motion, memo=memo)
    verify.check_deformation(m, [clip], motion, verify.LITE_LIMITS, memo, "lite")
    verify.check_contacts(m, [clip], motion, memo)
    verify.check_limbs(m, [clip], motion, memo)
    verify.check_follows(m, m, [clip], motion, memo)
    made = dict(calls)
    assert made.keys() == {"deformation", "crossing", "limbs", "follow"}
    shared, alone = {}, {}
    record._frames(shared, release, motion, counts, memo)
    assert dict(calls) == made  # every frame the record needs the checks had measured
    record._frames(alone, release, motion, counts, None)
    assert shared == alone and all(calls[measure] > made[measure] for measure in made)  # else: the same values


def test_the_record_takes_only_the_values_of_a_run_that_checked_the_repository_as_it_is(monkeypatch, tmp_path):
    values, kept = tmp_path / "values.json", tmp_path / "record.json"
    values.write_text(json.dumps({"examples": {"pose a": {"full": {"miss": 0.001}}}}))
    for name, value in (("VALUES", values), ("RECORD", kept), ("ROOT", tmp_path)):
        monkeypatch.setattr(record, name, value)
    stale = {False: "kept another way", True: "file rig/motion/a.yaml changed"}  # an example edited since
    monkeypatch.setattr(stages, "verify", lambda blender: SimpleNamespace(stale=lambda: stale[blender]))
    with pytest.raises(SystemExit, match=r"\(file rig/motion/a\.yaml changed\)"):
        record.record()
    assert not kept.exists()
    stale[True] = None  # the last run, with Blender, checked the repository as it is
    record.record()
    assert json.loads(kept.read_text())["examples"] == {"pose a": {"full": {"miss": 0.001}}}
