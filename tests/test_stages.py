"""The stages of `pipeline all` on a small repository of their own: the real stages, trace and kept modules, with
a build written here."""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline import contact, geometry, kept, runtime, stages, trace, verify
from pipeline.__main__ import _all, main

REAL = Path(stages.__file__).parent
BUILD = '''import time

from . import shape
from .paths import BUILD, DIST, RIG


def run():
    """Writes what stages.built() lists and returns what the stages after it take."""
    DIST.mkdir(parents=True, exist_ok=True)
    (BUILD / "verify").mkdir(parents=True, exist_ok=True)
    made = shape.made((RIG / "data.yaml").read_text())
    (DIST / "model.json").write_text(made)
    for name in ("shots", "reference", "reference-lite", "stretch", "holds", "motion", "baked"):
        (BUILD / "verify" / f"{name}.json").write_text("{}")
    write_record_and_sums()
    return {"made": made}


def write_record_and_sums():
    """When it was built, and the sums, which read that: written anew by every run."""
    (DIST / "human-muscle-rig.build.json").write_text(str(time.time_ns()))
    (DIST / "human-muscle-rig.SHA256SUMS").write_text((DIST / "human-muscle-rig.build.json").read_text())
'''
SHAPE = """LIMIT = 2


def made(text):
    return text.strip() * LIMIT


def unused():
    return 1
"""
CHECKS = """from pipeline import stages
from pipeline.paths import DIST
print((DIST / "model.json").read_text(), stages.release()["made"])
"""


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "pipeline").mkdir()
    for name in ("__init__", "stages", "trace", "kept", "parallel", "paths", "timing"):
        shutil.copy(REAL / f"{name}.py", tmp_path / "pipeline" / f"{name}.py")
    (tmp_path / "pipeline" / "build.py").write_text(BUILD)
    (tmp_path / "pipeline" / "shape.py").write_text(SHAPE)
    (tmp_path / "rig").mkdir()
    (tmp_path / "rig" / "data.yaml").write_text("a\n")
    (tmp_path / "uv.lock").write_text('version = 1\nrequires-python = "==3.13.*"\n')
    return tmp_path


def ask(repo, code, **env):
    """What this prints in a process of its own in the repository, without the cover only where `env` says so."""
    env = {name: value for name, value in os.environ.items() if name != "PIPELINE_COVER"} | env
    done = subprocess.run([sys.executable, "-c", code], cwd=repo, capture_output=True, text=True, env=env)
    assert not done.returncode, done.stderr
    return done.stdout.strip()


def stale(repo):
    return ask(repo, "from pipeline import kept, stages\nprint(kept.why('build', made=stages.built()))")


def make(repo, **env):
    """Whether the build ran."""
    return ask(repo, "from pipeline import stages\nprint(stages.build(lambda line: None))", **env)


def checks(repo):
    """The record of a stage after the build: what read the build's file and took its models."""
    script = "import json\nfrom pipeline import trace\nwith trace.recording() as used:\n"
    script += "".join(f"    {line}\n" for line in CHECKS.splitlines()) + "print(json.dumps(used.record()))"
    return json.loads(ask(repo, script).splitlines()[-1])


def edit(repo, name, old, new):
    text = (repo / name).read_text()
    assert old in text
    (repo / name).write_text(text.replace(old, new))


def test_the_build_runs_in_a_process_of_its_own_and_stands_while_what_it_used_and_wrote_stay(repo):
    assert stale(repo) == "never kept"
    assert make(repo) == "True"
    dist = repo / "unreleased" / "dist"
    assert stale(repo) == "None" and (dist / "model.json").read_text() == "aa"
    edit(repo, "pipeline/shape.py", "def made(text):", "def made(text):  # twice\n    # as LIMIT says")
    edit(repo, "pipeline/shape.py", "return 1", "return 2")  # a function the build never ran
    assert make(repo) == "False"  # and the build record and the sums, which it read, are written anew
    assert stale(repo) == "None"
    (dist / "model.json").write_text("changed by hand")
    assert stale(repo) == "model.json is not the file that was made"
    make(repo)
    (repo / "rig" / "data.yaml").write_text("b\n")
    assert stale(repo) == "file rig/data.yaml changed"
    make(repo)
    edit(repo, "pipeline/shape.py", "LIMIT = 2", "LIMIT = 3")
    assert stale(repo) == "code pipeline/shape.py <module> changed"
    make(repo)
    (dist / "more.json").write_text("{}")
    assert stale(repo) == "made other files"


def test_a_stage_after_the_build_stands_when_the_build_runs_again_and_writes_the_same(repo, monkeypatch):
    make(repo)
    used = checks(repo)
    assert {"unreleased/dist/model.json", "build/release.pkl"} <= set(used["files"])
    monkeypatch.setattr(trace, "ROOT", repo)
    monkeypatch.setattr(trace, "PACKAGE", repo / "pipeline")
    monkeypatch.setattr(trace, "_parsed", {})
    edit(repo, "pipeline/shape.py", "return text.strip() * LIMIT", "return LIMIT * text.strip()")
    assert stale(repo).startswith("code pipeline/shape.py")  # the build ran it: it runs again
    make(repo)
    assert trace.changed(used) == []  # and wrote what it wrote before: the stage after it stands
    edit(repo, "pipeline/shape.py", "return LIMIT * text.strip()", "return LIMIT * text.strip().upper()")
    make(repo)
    assert set(trace.changed(used)) == {"file unreleased/dist/model.json", "file build/release.pkl"}


def test_a_build_without_the_cover_and_one_with_it_are_never_taken_for_each_other(repo):
    edit(repo, "pipeline/build.py", "from . import shape", "from . import shape, stages")
    read = '(RIG / "data.yaml").read_text())'
    edit(repo, "pipeline/build.py", read, f'{read} + "+" * stages.COVERED')
    for env, text in (({}, "aa+"), ({"PIPELINE_COVER": "0"}, "aa"), ({}, "aa+")):
        assert make(repo, **env) == "True" and make(repo, **env) == "False"
        assert (repo / "unreleased" / "dist" / "model.json").read_text() == text
        assert ask(repo, "from pipeline import stages\nprint(stages.release_stands())") == "True"  # whichever it was


VERIFY = """from pipeline import kept, stages, trace
with trace.recording() as used:
    stages.build(lambda line: None)
    stages.release()
    stages.keep("verify", used, False, ["PASS  a check"])
print(kept.value("verify"))
"""
WHY = "from pipeline import stages\nprint(stages.why('verify', False), '|', stages.why('verify', True))"


def test_a_stage_after_the_build_is_kept_by_the_recording_of_its_process_with_what_it_printed(repo):
    assert ask(repo, VERIFY) == "['PASS  a check']"
    assert ask(repo, WHY) == "None | made from other values"  # run without Blender, not with it
    edit(repo, "pipeline/shape.py", "return text.strip() * LIMIT", "return LIMIT * text.strip()")
    assert ask(repo, WHY).startswith("what made unreleased/dist/model.json changed |")  # the build it took
    make(repo)
    assert ask(repo, WHY).startswith("None |")  # the build wrote what it wrote before
    assert ask(repo, WHY, PIPELINE_FRESH=str(time.time_ns())).startswith("--fresh |")


RENDER = """from .paths import BUILD


def run(release):
    out = BUILD / "renders" / "blender"
    out.mkdir(parents=True, exist_ok=True)
    (out / "front.png").write_text(release["made"])
"""


def test_the_renders_are_drawn_in_a_process_of_their_own_and_stand_for_a_run_with_blender(repo):
    (repo / "pipeline" / "render.py").write_text(RENDER)
    make(repo)
    draw, why = "from pipeline import stages\nstages.render()", WHY.replace("verify", "render")
    assert ask(repo, draw) == "render: making it anew (never kept)"
    assert ask(repo, why) == "made from other values | None"
    assert ask(repo, draw).startswith("render unchanged")
    (repo / "rig" / "data.yaml").write_text("b\n")
    make(repo)
    assert ask(repo, why).endswith("| file build/release.pkl changed")
    ask(repo, draw)
    assert (repo / "build" / "renders" / "blender" / "front.png").read_text() == "bb"


@pytest.fixture
def whole_run(monkeypatch):
    """(`pipeline all --blender` with everything to do anew, as a function of what draws the renders and of the checks,
    which take what waits for the renders; what it did beside those two)."""
    did = []
    monkeypatch.setitem(sys.modules, "bpy", SimpleNamespace())
    monkeypatch.setattr(geometry, "run", lambda: None)
    monkeypatch.setattr(stages, "build", lambda: None)
    monkeypatch.setattr(stages, "why", lambda stage, blender: "changed")
    monkeypatch.setattr(stages, "keep", lambda stage, *_: did.append(f"{stage} kept"))
    monkeypatch.setattr(runtime, "stale", lambda: ["web-shots"])
    monkeypatch.setattr(runtime, "web", lambda log: None)
    monkeypatch.setattr(runtime, "realitykit", lambda log: None)
    monkeypatch.setattr(contact, "run", lambda: did.append("contact sheets"))

    def run(draw, judge):
        monkeypatch.setattr(stages, "render", draw)
        monkeypatch.setattr(verify, "run", lambda rendered, **_: judge(rendered))
        _all(SimpleNamespace(blender=True, no_runtime=False, no_record=False, only=None), None)

    return run, did


def test_the_checks_begin_while_blender_draws_and_wait_for_it_before_the_first_that_reads_the_renders(whole_run):
    run, did = whole_run
    judging = threading.Event()

    def draw():
        assert judging.wait(20)
        did.append("drawn")

    def judge(rendered):
        judging.set()
        rendered()
        did.append("judged")

    run(draw, judge)
    assert did == ["drawn", "contact sheets", "judged", "verify kept"]


def test_renders_that_cannot_be_made_fail_the_run_though_no_check_waited_for_them(whole_run):
    run, did = whole_run

    def draw():
        raise SystemExit("render could not be made")

    with pytest.raises(SystemExit, match="could not be made"):
        run(draw, lambda rendered: None)
    assert not did


def test_listing_what_a_stamp_names_is_no_input_of_the_work_that_lists_it():
    with trace.recording() as used:
        used.told = True  # leave out what this process imported before
        listed = stages.files("pipeline/checks", "pipeline/stages.py", "no-such-folder")
    held = used.record()
    assert REAL / "stages.py" in listed and not held["folders"] and not held["paths"] and not held["files"]


KEPT = '''import pickle

from . import kept
from .paths import BUILD


def build(log=print):
    """What the build takes from a process of its own, as the models are kept (model.py)."""
    stored = BUILD / "model.pkl"
    kept.apart("model", "model._store", [stored], log)
    return pickle.loads(stored.read_bytes())


def _store():
    (BUILD / "model.pkl").write_bytes(pickle.dumps(assembled()))


def assembled():
    return "m"
'''


def test_the_build_runs_again_when_code_that_ran_only_where_a_result_it_took_was_made_changed(repo):
    (repo / "pipeline" / "model.py").write_text(KEPT)
    edit(repo, "pipeline/build.py", "from . import shape", "from . import model, shape")
    read = '(RIG / "data.yaml").read_text())'
    edit(repo, "pipeline/build.py", read, f"{read} + model.build()")
    make(repo)
    assert stale(repo) == "None" and (repo / "unreleased" / "dist" / "model.json").read_text() == "aam"
    edit(repo, "pipeline/model.py", 'return "m"', 'return "m"  # as before')
    assert stale(repo) == "None"
    edit(repo, "pipeline/model.py", 'return "m"  # as before', 'return "mn"')  # it ran only where the model was made
    assert stale(repo) == "what made build/model.pkl changed"
    make(repo)
    assert stale(repo) == "None" and (repo / "unreleased" / "dist" / "model.json").read_text() == "aamn"
    twice = "from pipeline import stages\nstages.build()\nstages.build()"
    lines = ask(repo, twice, PIPELINE_FRESH=str(time.time_ns())).splitlines()
    assert [line for line in lines if "making it" in line or "unchanged" in line] == [
        "build: making it anew (--fresh)",
        "model: making it anew (--fresh)",  # in the process of the build: once in a run with --fresh
        "build unchanged: reusing its 9 files",
    ]


def test_both_bodies_are_built_in_turn_by_one_beginning_up_to_one_that_fails(monkeypatch):
    """Of two runs with --fresh the second made anew what the first had just made for it: the male model and skin."""
    started, ends = [], iter([0, 3])

    def run(command):
        assert "--fresh" not in command  # which would be a beginning of its own
        started.append((command[-2:], os.environ[kept.FRESH]))
        return subprocess.CompletedProcess(command, next(ends))

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(kept, "fresh", 0)
    monkeypatch.setenv(kept.FRESH, "1")  # left over from another run
    monkeypatch.setattr(sys, "argv", ["pipeline", "all", "--fresh", "--body", "both"])
    with pytest.raises(SystemExit) as end:
        main()
    assert end.value.code == 3 and [body for body, _ in started] == [["--body", "male"], ["--body", "female"]]
    assert started[0][1] == started[1][1] == str(kept.fresh) and kept.fresh > 1
    monkeypatch.setattr(sys, "argv", ["pipeline", "verify", "--body", "both"])
    with pytest.raises(SystemExit):
        main()
    assert len(started) == 2
