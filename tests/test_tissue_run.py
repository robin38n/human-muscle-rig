import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.tissue import anatomy, equilibrium, fit, judge, prove, run, solve


def test_fitting_does_not_substitute_another_cached_region(tmp_path, monkeypatch):
    monkeypatch.setattr(solve, "KEPT", tmp_path)
    monkeypatch.setattr(anatomy, "table", lambda: {"regions": {"arm": {}, "leg": {}}})
    (tmp_path / "leg").mkdir()
    (tmp_path / "leg" / "region.pkl").touch()
    with pytest.raises(SystemExit, match="without solved regions: arm"):
        run.run(["arm"], "fit")
    with pytest.raises(ValueError, match="without solved regions"):
        fit.run([], None)


@pytest.mark.parametrize("kind", solve.ALL)
def test_no_fit_file_when_a_reference_is_missing_blocked_or_incomplete(monkeypatch, kind):
    spec = {"turns": ["x"], kind: [[0], [20]]}
    monkeypatch.setattr(anatomy, "table", lambda: {"regions": {"arm": spec}})
    monkeypatch.setattr(fit.rest, "load", lambda **_: (None, SimpleNamespace(skeleton=None)))
    monkeypatch.setattr(fit, "_check_region", lambda *_: None)
    place = solve.Place((20.0,), "passive", None, None, equilibrium.Report(1.0, True))
    found = {place.id: place}
    monkeypatch.setattr(solve, "kept_places", lambda _: (SimpleNamespace(system=None), found))
    with pytest.raises(ValueError, match="cannot fit arm: 1 missing, starting with reference_20"):
        fit.run(["arm"], None)
    for at, why in [(0.0, "no room"), (0.9, "no way")]:
        stopped = dataclasses.replace(place, load="reference", report=equilibrium.Report(at, False, why))
        found[stopped.id] = stopped
        with pytest.raises(ValueError, match=f"cannot fit arm: reference_20 not reached: {why}"):
            fit.run(["arm"], None)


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
        return [{"angles": (i,), "load": "reference", "fail": r} for i, r in enumerate(regions[name], 1)], []

    monkeypatch.setattr(judge, "table", table)
    monkeypatch.setattr(judge, "passes", lambda row: row["fail"])
    with pytest.raises(SystemExit, match="arm judge"):
        run.run(["arm", "leg"], "judge")
    assert seen == ["arm", "leg"]
    run.run(["leg"], "judge")


@pytest.mark.parametrize("load", ["other", "-0.2", "1.01", "inf", "nan"])
def test_invalid_activations_stop_before_starting_a_solver(monkeypatch, load):
    monkeypatch.setattr(anatomy, "table", lambda: {"regions": {"arm": {}}})
    with pytest.raises(SystemExit, match="from 0 to 1"):
        run.run(["arm"], "solve", load=load)


def test_a_partial_judgement_needs_the_requested_positions_and_load(monkeypatch):
    spec = {"turns": ["x"], "fit": [[1]], "held": [[2]], "pilot": [[1]], "activation": [0.5]}
    monkeypatch.setattr(anatomy, "table", lambda: {"regions": {"arm": spec}})
    monkeypatch.setattr(judge, "table", lambda *_: ([{"angles": (1,), "load": "reference"}], []))
    monkeypatch.setattr(judge, "passes", lambda _: [])
    run.run(["arm"], "judge", "fit")
    for sets, load in ((None, None), ("held", None), ("fit", "passive"), ("activation", None)):
        with pytest.raises(SystemExit, match="arm judge"):
            run.run(["arm"], "judge", sets, load)
    with pytest.raises(SystemExit, match="unknown pose sets"):
        run.run(["arm"], "judge", "typo")


@pytest.mark.parametrize("muscle", ["gastrocnemius_medial", "gastrocnemius_lateral", "soleus"])
def test_each_calf_muscle_needs_99_percent_of_its_fibres_before_fitting(tmp_path, monkeypatch, muscle):
    spec = {"turns": ["x"], "fit": [[1]]}
    monkeypatch.setattr(anatomy, "table", lambda: {"regions": {"leg": spec}})
    folder = tmp_path / "tissue" / "leg"
    folder.mkdir(parents=True)
    monkeypatch.setattr(judge, "BUILD", tmp_path)
    ways = {muscle: 396 / 400, "sartorius": 0.97}
    own = SimpleNamespace(names=list(ways), system=None)
    place = solve.Place((1,), "reference", None, None, equilibrium.Report(1, True), source=((0,), "reference"))
    monkeypatch.setattr(solve, "kept_places", lambda _: (own, {place.id: place}))
    monkeypatch.setattr(judge, "arrive", lambda _, m: ways[m])
    monkeypatch.setattr(judge, "review", lambda *_: {"angles": place.angles, "load": place.load})
    monkeypatch.setattr(judge, "describe", lambda *_: "")
    monkeypatch.setattr(judge, "passes", lambda _: [])
    monkeypatch.setattr(fit, "_check_region", lambda *_: None)
    run.run(["leg"], "judge")
    for ways[muscle] in (395 / 400, np.nan):
        with pytest.raises(SystemExit, match=f"leg fibres in {muscle}"):
            run.run(["leg"], "judge")
        report = json.loads((folder / "judged.json").read_text())
        assert report["failed fibres"] == [muscle] and len(report["places"]) == 1
        with pytest.raises(ValueError, match=f"cannot fit leg: .*{muscle}"):
            fit.Told("leg", SimpleNamespace(skeleton=None))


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


def test_activation_and_reference_are_judged_apart(tmp_path, monkeypatch):
    spec = anatomy.table()["regions"]["arm"]
    activated = solve.places_of(spec, ("activation",))
    reference = solve.places_of(spec, solve.ALL)
    assert len(activated) == 15
    rest = solve.Place((0, 0), "reference", None, None, equilibrium.Report(1, True))
    found = {rest.id: rest}
    for angles, load in activated + reference:
        place = dataclasses.replace(rest, angles=angles, load=load, source=rest.id)
        found[place.id] = place
    own = SimpleNamespace(names=[], active=spec["active"])
    folder = tmp_path / "tissue" / "arm"
    folder.mkdir(parents=True)
    failed, seen = {reference[0]}, []

    def review(_, place, checked):
        seen.append(place.id)
        return {"angles": place.angles, "load": place.load, "fails": place.id in failed}

    monkeypatch.setattr(solve, "kept_places", lambda name: (own, found))
    monkeypatch.setattr(judge, "BUILD", tmp_path)
    monkeypatch.setattr(judge, "review", review)
    monkeypatch.setattr(judge, "sections", lambda _, place, muscle: [muscle, place.load])
    monkeypatch.setattr(judge, "passes", lambda row: row["fails"])
    monkeypatch.setattr(judge, "describe", lambda *_: "")
    with pytest.raises(SystemExit, match="arm judge"):
        run.run(["arm"], "judge")
    main = folder / "judged.json"
    before = main.read_bytes()
    assert all("sections" not in row for row in json.loads(before)["places"])
    assert set(seen) == set(reference)
    seen.clear()
    monkeypatch.setattr(solve, "run", lambda *_, **kw: {"arm": (own, found)})
    monkeypatch.setattr(judge.model, "build", lambda **_: pytest.fail("the activation check tried to refit the model"))
    run.run(sets="activation")
    extra = folder / "judged-activation.json"
    report = json.loads(extra.read_text())
    assert len(report["places"]) == len(seen) == 15 and not report["missing"]
    assert report["body"] == judge.BODY and set(seen) == set(activated)
    for row in report["places"]:
        assert row["sections"] == {m: [m, row["load"]] for m in spec["active"]}
    assert main.read_bytes() == before
    failed.clear()
    failed.add(activated[0])
    run.run(["arm"], "judge")
    with pytest.raises(SystemExit, match="arm judge"):
        run.run(["arm"], "judge", "activation")
    failed.clear()
    angles, load = activated[-1]
    del found[angles, load]
    with pytest.raises(SystemExit, match="arm judge"):
        run.run(["arm"], "judge", "activation")
    report = json.loads(extra.read_text())
    assert len(report["places"]) == 14 and report["missing"] == [{"angles": list(angles), "load": load}]


def test_a_single_pose_is_solved_and_judged_alone_and_never_fitted(monkeypatch):
    regions = {"arm": {"turns": ["x"], "fit": [[1], [2]]}, "leg": {"turns": ["x"], "fit": [[3]]}}
    monkeypatch.setattr(anatomy, "table", lambda: {"regions": regions})
    seen = []
    monkeypatch.setattr(solve, "run", lambda names, *_, poses, **__: seen.append((names, poses)) or {})
    rows = lambda *given: ([{"angles": angles, "load": load} for angles, load in given[3]], [])  # noqa: E731
    monkeypatch.setattr(judge, "table", rows)
    monkeypatch.setattr(judge, "passes", lambda _: [])
    run.run(poses=["2"])
    assert seen == [(["arm"], {(2.0,)})]
    for given in ((["leg"], None), (["arm"], "fit")):
        with pytest.raises(SystemExit, match="no such pose"):
            run.run(*given, poses=["2"])


def test_an_activation_run_only_counts_requested_targets(monkeypatch):
    expected = solve.places_of(anatomy.table()["regions"]["arm"], ("activation",))
    rest = solve.Place((0, 0), "reference", None, None, equilibrium.Report(1, True))
    found = {key: dataclasses.replace(rest, angles=key[0], load=key[1], source=rest.id) for key in expected}
    found[rest.id] = rest
    found[rest.angles, 0.0] = dataclasses.replace(rest, load=0.0)
    found[expected[0][0], "reference"] = dataclasses.replace(rest, angles=expected[0][0], source=rest.id)
    del found[expected[-1]]
    seen, lines = [], []

    def solved(regions, *_, keep_regions, warm, poses):
        assert not keep_regions and not warm and not poses
        seen.extend(regions)
        return {"arm": (None, found)}

    monkeypatch.setattr(solve, "run", solved)
    run.run(None, "solve", "activation", log=lines.append)
    assert seen == ["arm"] and "arm: 14 of 15 places reached" in lines
    with pytest.raises(SystemExit, match="activation"):
        run.run(["leg"], "solve", "activation")
