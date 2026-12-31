import pytest

from pipeline import bake, kept, limits, masses, placing, tiles, trace
from pipeline.paths import ROOT
from tests.baked import DATA, quiet


def test_a_check_skipped_fails_no_motion_file(monkeypatch, tmp_path):
    skipped = [{"name": "a check", "ok": None, "detail": "nothing to judge"}]
    monkeypatch.setattr(bake.check_run, "Placed", lambda *_: None)
    monkeypatch.setattr(bake.check_run, "run", lambda *_, **__: (skipped, []))
    solved = bake.Solved(None, [], {})
    assert bake.check(solved, None, None, tmp_path, log=quiet) == skipped


def test_the_two_halves_run_apart_give_what_the_whole_gives(models, tmp_path):
    path = DATA / "thrown.yaml"
    whole = bake.run(path, tmp_path / "whole", log=quiet)
    solved, rigged, light = bake.solve(path, tmp_path / "apart", quiet)
    bake.hand_on(solved, rigged, light, tmp_path / "state.pkl")
    handed = (tmp_path / "state.pkl").read_bytes()
    bake.hand_on(solved, rigged, light, tmp_path / "again.pkl")
    assert (tmp_path / "again.pkl").read_bytes() == handed and len(handed) < 20e6
    taken = bake.taken(tmp_path / "state.pkl", rigged, light)
    assert taken.motion.skeleton is rigged.skeleton and list(taken.placed) == list(solved.placed)
    assert bake.check(taken, rigged, light, tmp_path / "apart", log=quiet) == whole
    for name in ("baked.json", "motion.json", "report.json"):
        assert (tmp_path / "apart" / name).read_bytes() == (tmp_path / "whole" / name).read_bytes(), name


def test_pieces_of_work_apart_share_what_hangs_on_the_figure_alone(models, monkeypatch, tmp_path):
    made = []
    for owner, name in ((tiles, "skin"), (placing, "_region"), (limits.yaml, "load"), (masses, "Mass")):
        make = getattr(owner, name)
        monkeypatch.setattr(owner, name, lambda *a, _make=make, _name=name, **k: made.append(_name) or _make(*a, **k))
    for name in ("first", "second"):
        made.clear()
        with trace.recording(apart=True):
            bake.check(*bake.solve(DATA / "thrown.yaml", tmp_path / name, quiet), tmp_path / name, log=quiet)
    assert not made


def test_a_file_that_passed_is_checked_again_when_it_or_what_was_made_of_it_changed(monkeypatch, tmp_path):
    path, out, ran = tmp_path / "mine.json", tmp_path / "out", []
    passed = [{"name": "a check", "ok": True, "detail": ""}]

    def solve(path, folder, log):
        ran.append(path.read_text())
        out.mkdir(exist_ok=True)
        (out / "baked.json").write_text(f"baked {ran[-1]}")
        return None, None, None

    def check(solved, rigged, light, folder, blender, log):
        log("PASS  a check")
        return passed

    def told(**more):
        lines = []
        with trace.recording(callers=0) as used:
            assert bake.run(path, out, log=lines.append, **{"used": used} | more) == passed
        return len(ran), lines

    monkeypatch.setattr(kept, "build_of", lambda body: tmp_path / "build")
    monkeypatch.setattr(bake, "solve", solve)
    monkeypatch.setattr(bake, "check", check)
    path.write_text("one")
    assert told() == (1, ["PASS  a check"])
    runs, lines = told()
    assert runs == 1 and lines[0] == "PASS  a check" and lines[1].startswith("motion unchanged")
    path.write_text("two")
    assert told()[0] == 2 and told()[0] == 2
    (out / "baked.json").write_text("by hand")
    assert told()[0] == 3 and told()[0] == 3
    assert told(blender=True)[0] == 4 and told(used=None)[0] == 5


@pytest.mark.parametrize("folder", ["dist", "dist-female", "unreleased", "unreleased/dist-female"])
def test_the_motion_command_writes_into_no_folder_of_release_files(folder):
    with pytest.raises(SystemExit, match=f"must lie outside {folder.split('/')[0]}/$"):
        bake.solve("mine.json", out=ROOT / folder / "baked")
