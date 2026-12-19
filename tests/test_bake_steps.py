"""`pipeline motion` in its two halves (bake.solve, bake.check), as a caller that keeps each half's result runs them."""

from pathlib import Path

import pytest

from pipeline import bake
from pipeline.paths import BUILD

ROOT = Path(__file__).resolve().parent.parent


def quiet(*_):
    pass


def test_a_check_skipped_fails_no_motion_file(monkeypatch, tmp_path):
    skipped = [{"name": "a check", "ok": None, "detail": "nothing to judge"}]
    monkeypatch.setattr(bake.check_run, "Placed", lambda *_: None)
    monkeypatch.setattr(bake.check_run, "run", lambda *_: (skipped, []))
    solved = bake.Solved(None, [], {})
    assert bake.check(solved, None, None, tmp_path, log=quiet) == skipped


@pytest.mark.skipif(not (BUILD / "model.pkl").exists(), reason="build the model first")
def test_the_two_halves_run_apart_give_what_the_whole_gives(tmp_path):
    path = ROOT / "rig" / "motion" / "pike.yaml"  # an example with a clip, read as a file from outside
    whole = bake.run(path, tmp_path / "whole", log=quiet)
    solved, rigged, light = bake.solve(path, tmp_path / "apart", quiet)
    bake.hand_on(solved, rigged, light, tmp_path / "state.pkl")
    handed = (tmp_path / "state.pkl").read_bytes()
    bake.hand_on(solved, rigged, light, tmp_path / "again.pkl")
    assert (tmp_path / "again.pkl").read_bytes() == handed and len(handed) < 20e6  # the models are named, not held
    taken = bake.taken(tmp_path / "state.pkl", rigged, light)
    assert taken.motion.skeleton is rigged.skeleton and list(taken.placed) == list(solved.placed)
    assert bake.check(taken, rigged, light, tmp_path / "apart", log=quiet) == whole
    for name in ("baked.json", "motion.json", "report.json"):
        assert (tmp_path / "apart" / name).read_bytes() == (tmp_path / "whole" / name).read_bytes(), name


@pytest.mark.parametrize("folder", ["dist", "dist-female", "unreleased", "unreleased/dist-female"])
def test_the_motion_command_writes_into_no_folder_of_release_files(folder):
    with pytest.raises(SystemExit, match=f"must lie outside {folder.split('/')[0]}/$"):
        bake.solve("mine.json", out=ROOT / folder / "baked")
