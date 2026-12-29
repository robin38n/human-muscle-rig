import dataclasses
import json

import numpy as np
import pytest

from pipeline.tissue import anatomy, equilibrium, judge, prove, run, solve


def test_a_missing_reference_fails_after_all_proofs_have_been_written(tmp_path, monkeypatch):
    monkeypatch.setattr(anatomy, "table", lambda: {"regions": {"arm": {"prove": [[20], [40]]}}})
    monkeypatch.setattr(solve, "kept_places", lambda _: (None, {}))
    monkeypatch.setattr(prove, "BUILD", tmp_path)
    folder = tmp_path / "tissue" / "arm"
    folder.mkdir(parents=True)
    with pytest.raises(SystemExit, match=r"arm \[20\] reference, arm \[40\] reference"):
        run.run(["arm"], "prove")
    for angle in (20, 40):
        result = json.loads((folder / f"proved_reference_{angle}.json").read_text())
        assert not result["reference"]["holds"]


def test_asking_only_for_proofs_needs_a_pose_to_prove(monkeypatch):
    monkeypatch.setattr(anatomy, "table", lambda: {"regions": {"arm": {}}})
    with pytest.raises(SystemExit, match="no proof poses"):
        run.run(["arm"], "prove")


@pytest.mark.parametrize("rows", [[], [[], ["crossings"]]])
def test_the_judgement_cannot_be_empty_or_fail_silently(monkeypatch, rows):
    regions = {"arm": rows, "leg": [[]]}
    seen = []
    monkeypatch.setattr(anatomy, "table", lambda: {"regions": {n: {"turns": ["x"], "fit": [[1]]} for n in regions}})

    def table(name, *_):
        seen.append(name)
        return [{"angles": (i,), "load": "reference", "fail": r} for i, r in enumerate(regions[name], 1)]

    monkeypatch.setattr(judge, "table", table)
    monkeypatch.setattr(judge, "passes", lambda row: row["fail"])
    with pytest.raises(SystemExit, match="arm judge"):
        run.run(["arm", "leg"], "judge")
    assert seen == ["arm", "leg"]
    run.run(["leg"], "judge")


def test_a_partial_judgement_needs_the_requested_positions_and_load(monkeypatch):
    spec = {"turns": ["x"], "fit": [[1]], "held": [[2]], "pilot": [[1]], "activation": [0.5]}
    monkeypatch.setattr(anatomy, "table", lambda: {"regions": {"arm": spec}})
    monkeypatch.setattr(judge, "table", lambda *_: [{"angles": (1,), "load": "reference"}])
    monkeypatch.setattr(judge, "passes", lambda _: [])
    run.run(["arm"], "judge", "fit")
    for sets, load in ((None, None), ("held", None), ("fit", "passive"), ("activation", None)):
        with pytest.raises(SystemExit, match="arm judge"):
            run.run(["arm"], "judge", sets, load)
    with pytest.raises(SystemExit, match="unknown pose sets"):
        run.run(["arm"], "judge", "typo")


@pytest.mark.parametrize("failure", ["reference", "cold", "warm run 2", "restarted from rest"])
def test_only_successful_repeats_are_timed_as_warm_starts(monkeypatch, failure):
    rest = solve.Place((0,), "reference", None, None, equilibrium.Report(1, True))
    near = dataclasses.replace(rest, angles=(1,), source=rest.id, x=np.ones((1, 3)))
    cold = dataclasses.replace(near)
    warm = dataclasses.replace(near, warm=True)
    last = dataclasses.replace(warm, warm=failure != "restarted from rest")
    runs = iter((cold, warm, last))
    bad = {"reference": near, "cold": cold, "warm run 2": last}.get(failure)
    monkeypatch.setattr(solve, "kept_places", lambda _: (None, {rest.id: rest, near.id: near}))
    monkeypatch.setattr(solve, "_reach", lambda *a, **k: (next(runs), "trial"))
    monkeypatch.setattr(prove, "_failed", lambda name, own, p: "not reached" if p is bad else "")
    monkeypatch.setattr(run, "WARM", 2)
    messages = []
    with pytest.raises(SystemExit, match=failure):
        run.bench("arm", messages.append)
    assert not any("median" in line for line in messages)
