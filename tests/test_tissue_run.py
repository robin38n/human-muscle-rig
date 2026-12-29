import json

import pytest

from pipeline.tissue import anatomy, judge, prove, run, solve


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
    monkeypatch.setattr(anatomy, "table", lambda: {"regions": regions})
    monkeypatch.setattr(judge, "table", lambda name, *_: seen.append(name) or regions[name])
    monkeypatch.setattr(judge, "passes", lambda row: row)
    with pytest.raises(SystemExit, match="arm judge"):
        run.run(["arm", "leg"], "judge")
    assert seen == ["arm", "leg"]
    run.run(["leg"], "judge")
