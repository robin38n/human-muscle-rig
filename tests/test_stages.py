"""The stages of `pipeline all` on a small repository of their own: the real stages, trace and kept modules, with
a build written here."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from pipeline import kept, stages, trace

REAL = Path(stages.__file__).parent
BUILD = '''from . import shape
from .paths import BUILD, DIST, RIG


def run():
    """Writes what stages.built() lists and returns what the stages after it take."""
    DIST.mkdir(parents=True, exist_ok=True)
    (BUILD / "verify").mkdir(parents=True, exist_ok=True)
    made = shape.made((RIG / "data.yaml").read_text())
    (DIST / "model.json").write_text(made)
    (DIST / "human-muscle-rig.build.json").write_text("built anew every time")
    for name in ("shots", "reference", "reference-lite", "stretch", "holds", "motion", "baked"):
        (BUILD / "verify" / f"{name}.json").write_text("{}")
    return {"made": made}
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
    for name in ("__init__", "stages", "trace", "kept", "paths", "timing"):
        shutil.copy(REAL / f"{name}.py", tmp_path / "pipeline" / f"{name}.py")
    (tmp_path / "pipeline" / "build.py").write_text(BUILD)
    (tmp_path / "pipeline" / "shape.py").write_text(SHAPE)
    (tmp_path / "rig").mkdir()
    (tmp_path / "rig" / "data.yaml").write_text("a\n")
    (tmp_path / "uv.lock").write_text('version = 1\nrequires-python = "==3.13.*"\n')
    return tmp_path


def ask(repo, code):
    """What this prints in a process of its own in the repository."""
    done = subprocess.run([sys.executable, "-c", code], cwd=repo, capture_output=True, text=True)
    assert not done.returncode, done.stderr
    return done.stdout.strip()


def stale(repo):
    return ask(repo, "from pipeline import stages\nprint(stages.build().stale())")


def make(repo):
    return ask(repo, "from pipeline import stages\nstages.build().make()")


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
    make(repo)
    dist = repo / "unreleased" / "dist"
    assert stale(repo) == "None" and (dist / "model.json").read_text() == "aa"
    edit(repo, "pipeline/shape.py", "def made(text):", "def made(text):  # twice\n    # as LIMIT says")
    edit(repo, "pipeline/shape.py", "return 1", "return 2")  # a function the build never ran
    (dist / "human-muscle-rig.build.json").write_text("written anew by a run that reuses the build")
    assert stale(repo) == "None"
    (dist / "model.json").write_text("changed by hand")
    assert stale(repo) == "its files are not those it wrote"
    make(repo)
    (repo / "rig" / "data.yaml").write_text("b\n")
    assert stale(repo) == "file rig/data.yaml changed"
    make(repo)
    edit(repo, "pipeline/shape.py", "LIMIT = 2", "LIMIT = 3")
    assert stale(repo) == "code pipeline/shape.py <module> changed"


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


def test_a_stage_kept_by_its_record_runs_again_for_another_given_value_and_with_fresh(repo, monkeypatch):
    make(repo)
    real = stages.ROOT
    for name in ("ROOT", "STAMPS", "BUILD", "DIST", "RELEASE"):
        monkeypatch.setattr(stages, name, repo / getattr(stages, name).relative_to(real))
    monkeypatch.setattr(stages, "REWRITTEN", ())
    monkeypatch.setattr(trace, "ROOT", repo)
    monkeypatch.setattr(trace, "PACKAGE", repo / "pipeline")
    monkeypatch.setattr(trace, "_parsed", {})
    held = json.loads((repo / "build" / "stages" / "build.json").read_text())
    stamp = repo / "build" / "stages" / "render.json"
    stamp.write_text(json.dumps({"given": [False], "used": held["used"], "outputs": {}, "kept": {"lines": ["x"]}}))
    assert stages.Stage("render", lambda: [], [False]).stored() == {"lines": ["x"]}
    assert stages.Stage("render", lambda: [], [True]).stale() == "kept another way"
    monkeypatch.setattr(kept, "enabled", False)
    assert stages.Stage("render", lambda: [], [False]).stale() == "--fresh"


def test_a_stage_kept_by_a_key_is_taken_while_its_inputs_and_its_outputs_are_those_it_stamped(tmp_path, monkeypatch):
    monkeypatch.setattr(stages, "ROOT", tmp_path)
    monkeypatch.setattr(stages, "STAMPS", tmp_path / "stages")
    source, made = tmp_path / "in.txt", tmp_path / "out.txt"
    source.write_text("a")
    made.write_text("made from a")

    def stage():
        return stages.Stage("s", lambda: [made], inputs=[source, "flag"])

    assert stage().stored() is None  # never done
    stage().done(lines=["PASS  something"])
    assert stage().stored() == {"lines": ["PASS  something"]}
    made.write_text("changed by hand")
    assert stage().stored() is None  # an output that is not what the stage wrote
    stage().done()
    source.write_text("b")
    assert stage().stored() is None  # an input changed
    stage().done()
    monkeypatch.setattr(kept, "enabled", False)
    assert stage().stored() is None  # --fresh


def test_the_runtime_stage_reads_the_code_that_runs_the_checks_outside_python_and_the_library_the_viewer_bundles(
    monkeypatch, tmp_path
):
    asked = []
    monkeypatch.setattr(stages, "files", lambda *roots: asked.extend(roots) or [])
    monkeypatch.setattr(stages, "built", lambda: [])
    monkeypatch.setattr(stages, "_tool_versions", lambda: [])
    monkeypatch.delenv("VIEWER_LIBRARY", raising=False)
    default = stages.runtime().key
    assert {"pipeline/runtime.py", "tools", "viewer/src", "build/library", "build/female/library"} <= set(asked)
    asked.clear()
    elsewhere = f"{tmp_path / 'a'}{stages.os.pathsep}{tmp_path / 'b'}"
    monkeypatch.setenv("VIEWER_LIBRARY", elsewhere)
    assert stages.runtime().key != default
    shown = set(asked)
    assert {str(tmp_path / "a"), str(tmp_path / "b")} <= shown and not shown & {"build/library", "build/female/library"}
    monkeypatch.setenv("VIEWER_LIBRARY", "")  # none at all, as the README's pictures ask
    assert stages.runtime().key not in (default,) and stages.library() == []


def test_the_runtime_stage_takes_neither_the_viewers_unit_tests_nor_the_checker_its_sources_make(monkeypatch):
    root = stages.ROOT
    listed = {
        "tools": [stages.RKCHECK, root / "tools/rkcheck/build.sh"],
        "viewer/src": [root / "viewer/src/a.ts", root / "viewer/src/a.test.ts"],
    }
    monkeypatch.setattr(stages, "files", lambda *roots: [p for r in roots for p in listed.get(r, [])])
    monkeypatch.setattr(stages, "built", lambda: [])
    monkeypatch.setattr(stages, "_tool_versions", lambda: [])
    monkeypatch.setenv("VIEWER_LIBRARY", "")
    taken = []
    monkeypatch.setattr(kept, "key", lambda *values: taken.extend(values) or "k")
    stages.runtime()
    named = {value[0] for value in taken if isinstance(value, tuple)}
    assert stages.viewer() == [root / "viewer/src/a.ts"]
    assert {"viewer/src/a.ts", "tools/rkcheck/build.sh"} <= named
    assert not named & {"viewer/src/a.test.ts", "tools/rkcheck/rkcheck"}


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
