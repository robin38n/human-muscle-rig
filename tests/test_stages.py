import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline import contact, geometry, kept, runtime, stages, trace, verify
from pipeline.__main__ import HELD, _all, main
from pipeline.paths import BODIES, DIST, NAME, ROOT
from pipeline.paths import BUILD as BODY_BUILD
from tests.test_trace import edit

REAL = Path(stages.__file__).parent
BUILD = '''import time

from . import shape, stages
from .paths import BUILD, DIST, RIG


def models(log):
    """What the stages after it take."""
    return {"made": shape.made((RIG / "data.yaml").read_text())}


def run(release):
    """Writes what stages.built() lists."""
    DIST.mkdir(parents=True, exist_ok=True)
    (BUILD / "verify").mkdir(parents=True, exist_ok=True)
    (DIST / "model.json").write_text(release["made"])
    for name in stages.FIXTURES:
        (BUILD / "verify" / f"{name}.json").write_text("{}")
    write_record_and_sums()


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
    for name in ("__init__", "stages", "trace", "kept", "cost", "parallel", "paths", "rust", "timing"):
        shutil.copy(REAL / f"{name}.py", tmp_path / "pipeline" / f"{name}.py")
    (tmp_path / "pipeline" / "build.py").write_text(BUILD)
    (tmp_path / "pipeline" / "shape.py").write_text(SHAPE)
    (tmp_path / "rig").mkdir()
    (tmp_path / "rig" / "data.yaml").write_text("a\n")
    (tmp_path / "uv.lock").write_text('version = 1\nrequires-python = "==3.13.*"\n')
    return tmp_path


def ask(repo, code, **env):
    env = os.environ | env
    done = subprocess.run([sys.executable, "-c", code], cwd=repo, capture_output=True, text=True, env=env)
    assert not done.returncode, done.stderr
    return done.stdout.strip()


def stale(repo):
    whys = "kept.why('release', made=[stages.RELEASE]) or kept.why('build', made=stages.built())"
    return ask(repo, f"from pipeline import kept, stages\nprint({whys})")


def make(repo):
    quiet = "lambda line: None"
    return ask(repo, f"from pipeline import stages\nstages.models({quiet})\nprint(stages.build({quiet}))")


def checks(repo):
    script = "import json\nfrom pipeline import trace\nwith trace.recording() as used:\n"
    script += "".join(f"    {line}\n" for line in CHECKS.splitlines()) + "print(json.dumps(used.record()))"
    return json.loads(ask(repo, script).splitlines()[-1])


def test_the_build_runs_in_a_process_of_its_own_and_stands_while_what_it_used_and_wrote_stay(repo):
    assert stale(repo) == "never kept"
    assert make(repo) == "True"
    dist = repo / "unreleased" / "dist"
    assert stale(repo) == "None" and (dist / "model.json").read_text() == "aa"
    edit(repo, "pipeline/shape.py", "def made(text):", "def made(text):  # twice\n    # as LIMIT says")
    edit(repo, "pipeline/shape.py", "return 1", "return 2")
    assert make(repo) == "False"
    assert stale(repo) == "None"
    (dist / "model.json").write_text("changed by hand")
    assert stale(repo) == "model.json is not the file that was made"
    make(repo)
    (repo / "rig" / "data.yaml").write_text("b\n")
    assert stale(repo) == "file rig/data.yaml changed"
    make(repo)
    edit(repo, "pipeline/shape.py", "LIMIT = 2", "LIMIT = 3")
    assert stale(repo) == "code pipeline/shape.py LIMIT changed"
    make(repo)
    (dist / "more.json").write_text("{}")
    assert stale(repo) == "made other files"


def test_a_skin_check_runs_again_when_the_figure_whose_bones_it_takes_changes(monkeypatch):
    monkeypatch.setattr(runtime, "_existing", lambda *paths: list(paths))
    checks = {name: task for name, *task in runtime._web() if name.startswith("web-skin")}
    assert len(checks) == 5
    for name, (command, given, _) in checks.items():
        figure = f"{NAME}.meshopt.glb" if "--meshopt" in command else f"{NAME}.glb"
        assert DIST / figure in given, name


def test_a_fixture_that_the_checks_and_the_viewers_tests_read_is_made_again_when_it_is_gone(monkeypatch):
    monkeypatch.setattr(runtime, "_existing", lambda *paths: list(paths))
    verified, by_the_tests = BODY_BUILD / "verify", re.compile(r"higher-bars|viewer-\w+")
    read = {p.stem for _, _, given, _ in runtime._web() for p in given if getattr(p, "parent", None) == verified}
    for path in (ROOT / "viewer" / "src").rglob("*.ts"):
        read |= set(re.findall(r"verify/([\w-]+)\.json", path.read_text(encoding="utf-8")))
    assert {"reference-face", "written"} <= read
    assert {name for name in read if not by_the_tests.fullmatch(name)} <= set(stages.FIXTURES)


def test_what_only_counts_time_and_cost_makes_nothing_anew(repo):
    make(repo)
    edit(repo, "pipeline/cost.py", "account[k] += more", "account[k] += 2 * more")
    edit(repo, "pipeline/timing.py", "with step(name):", "with step(str(name)):")
    assert stale(repo) == "None"


def test_a_stage_after_the_build_stands_when_the_build_runs_again_and_writes_the_same(repo, monkeypatch):
    make(repo)
    used = checks(repo)
    assert {"unreleased/dist/model.json", "build/release.pkl"} <= set(used["files"])
    monkeypatch.setattr(trace, "ROOT", repo)
    monkeypatch.setattr(trace, "PACKAGE", repo / "pipeline")
    monkeypatch.setattr(trace, "_parsed", {})
    edit(repo, "pipeline/shape.py", "return text.strip() * LIMIT", "return LIMIT * text.strip()")
    assert stale(repo).startswith("code pipeline/shape.py")
    make(repo)
    assert trace.changed(used) == []
    edit(repo, "pipeline/shape.py", "return LIMIT * text.strip()", "return LIMIT * text.strip().upper()")
    make(repo)
    assert set(trace.changed(used)) == {"file unreleased/dist/model.json", "file build/release.pkl"}


VERIFY = """from pipeline import kept, stages, trace
with trace.recording() as used:
    stages.models(lambda line: None)
    stages.build(lambda line: None)
    stages.release()
    stages.keep("verify", used, False, ["PASS  a check"])
print(kept.value("verify"))
"""
WHY = "from pipeline import stages\nprint(stages.why('verify', False), '|', stages.why('verify', True))"


def test_a_stage_after_the_build_is_kept_by_the_recording_of_its_process_with_what_it_printed(repo):
    assert ask(repo, VERIFY) == "['PASS  a check']"
    assert ask(repo, WHY) == "None | made from other values"
    edit(repo, "pipeline/shape.py", "return text.strip() * LIMIT", "return LIMIT * text.strip()")
    assert ask(repo, WHY).startswith("what made build/release.pkl changed |")
    make(repo)
    assert ask(repo, WHY).startswith("None |")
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


def test_a_stage_may_begin_before_its_turn_and_makes_nothing_when_it_is_not_needed(repo):
    (repo / "pipeline" / "render.py").write_text(RENDER + "\n\ndef early():\n    print('early')\n")
    make(repo)
    begun = "from pipeline import kept, stages\nkept.begin('render', 'stages._render', 'render.early')\n"
    front = repo / "build" / "renders" / "blender" / "front.png"
    assert ask(repo, begun + "kept.dismiss()") == "" and not front.exists()
    (repo / "rig" / "data.yaml").write_text("b\n")
    said = ask(repo, begun + "stages.models(lambda line: None)\nstages.render()").splitlines()
    assert said == ["render: making it anew (never kept)", "early"] and front.read_text() == "bb"
    assert ask(repo, WHY.replace("verify", "render")) == "made from other values | None"


BOTH = """import contextlib, os, signal, subprocess, sys
from pipeline import __main__ as run
begin = subprocess.Popen
def sleeping(command, **how):
    print((body := begin([sys.executable, "-c", "import time; time.sleep(60)"], **how)).pid, flush=True)
    if command[-1] == sys.argv[1]:
        os.kill(os.getpid(), signal.SIGTERM)
    return body
run._alone = lambda stage: contextlib.nullcontext()
run.subprocess.Popen = sleeping
run._both(["all"])
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows ends a process without telling it")
@pytest.mark.parametrize("told", ["male", "female", "later"])
def test_a_run_of_both_bodies_that_is_told_to_end_leaves_neither_behind(told):
    script = [sys.executable, "-c", BOTH, told]
    with subprocess.Popen(script, cwd=REAL.parent, stdout=subprocess.PIPE, text=True) as run:
        bodies = [int(run.stdout.readline()) for _ in range(2)]
        if told == "later":
            assert run.stdout.readline() == "== male\n"
            run.terminate()
    assert run.returncode == 143
    for pid in bodies:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


@pytest.fixture
def whole_run(monkeypatch):
    did = []
    monkeypatch.setattr(geometry, "run", lambda: None)
    monkeypatch.setattr(stages, "models", lambda: None)
    monkeypatch.setattr(stages, "build_stands", lambda: False)
    monkeypatch.setattr(stages, "why", lambda stage, blender: "changed")
    monkeypatch.setattr(stages, "keep", lambda stage, *_: did.append(f"{stage} kept"))
    monkeypatch.setattr(runtime, "stale", lambda: ["web-shots"])
    monkeypatch.setattr(runtime, "web", lambda log: None)
    monkeypatch.setattr(runtime, "realitykit", lambda log: None)
    monkeypatch.setattr(contact, "run", lambda: did.append("contact sheets"))

    def run(judge, draw=lambda: None, write=lambda: None):
        monkeypatch.setattr(stages, "render", draw)
        monkeypatch.setattr(stages, "build", write)
        monkeypatch.setattr(verify, "run", lambda exported, rendered, **_: judge(exported, rendered))
        _all(SimpleNamespace(blender=True, no_runtime=False, no_record=False, only=None), None)

    return run, did


def test_a_run_that_fails_after_blender_has_begun_leaves_no_blender_behind(whole_run, monkeypatch):
    run, did = whole_run

    def fail():
        raise SystemExit("release could not be made")

    monkeypatch.setattr(stages, "models_stand", lambda: False)
    monkeypatch.setattr(stages, "models", fail)
    monkeypatch.setattr(kept, "begin", lambda *_: did.append("begun"))
    monkeypatch.setattr(kept, "dismiss", lambda: did.append("dismissed"))
    with pytest.raises(SystemExit, match="release could not be made"):
        run(None)
    assert did == ["begun", "dismissed"]


def test_the_checks_begin_while_blender_draws_and_wait_for_it_before_the_first_that_reads_the_renders(whole_run):
    run, did = whole_run
    judging = threading.Event()

    def draw():
        assert judging.wait(20)
        did.append("drawn")

    def judge(exported, rendered):
        judging.set()
        rendered()
        did.append("judged")

    run(judge, draw)
    assert did[0] == "drawn" and set(did[1:3]) == {"contact sheets", "judged"} and did[3:] == ["verify kept"]


def test_the_checks_and_the_renders_begin_while_the_release_files_are_written_and_the_engines_wait_for_them(
    whole_run, monkeypatch
):
    run, did = whole_run
    begun = threading.Barrier(3, timeout=20)
    monkeypatch.setattr(runtime, "web", lambda log: did.append("read by three.js"))

    def write():
        begun.wait()
        did.append("written")

    def judge(exported, rendered):
        begun.wait()
        exported()
        did.append("read by the checks")

    run(judge, lambda: begun.wait(), write)
    assert did[0] == "written" and {"read by three.js", "read by the checks"} <= set(did[1:])


@pytest.mark.parametrize("fails", ["draw", "write"])
def test_what_cannot_be_made_fails_the_run_though_no_check_waited_for_it(whole_run, fails):
    run, did = whole_run

    def fail():
        raise SystemExit(f"{fails} could not be made")

    with pytest.raises(SystemExit, match="could not be made"):
        run(lambda exported, rendered: None, **{fails: fail})
    assert not did


def test_listing_what_a_stamp_names_is_no_input_of_the_work_that_lists_it():
    with trace.recording() as used:
        used.told = True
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
    edit(repo, "pipeline/build.py", "from . import shape, stages", "from . import model, shape, stages")
    read = '(RIG / "data.yaml").read_text())'
    edit(repo, "pipeline/build.py", read, f"{read} + model.build()")
    make(repo)
    assert stale(repo) == "None" and (repo / "unreleased" / "dist" / "model.json").read_text() == "aam"
    edit(repo, "pipeline/model.py", 'return "m"', 'return "m"  # as before')
    assert stale(repo) == "None"
    edit(repo, "pipeline/model.py", 'return "m"  # as before', 'return "mn"')
    assert stale(repo) == "what made build/model.pkl changed"
    make(repo)
    assert stale(repo) == "None" and (repo / "unreleased" / "dist" / "model.json").read_text() == "aamn"
    twice = "from pipeline import stages\n" + "stages.models()\nstages.build()\n" * 2
    lines = ask(repo, twice, PIPELINE_FRESH=str(time.time_ns())).splitlines()
    assert [line for line in lines if "making it" in line or "unchanged" in line] == [
        "model: making it anew (--fresh)",
        "build: making it anew (--fresh)",
        "models unchanged: reusing build/release.pkl",
        f"build unchanged: reusing its {len(stages.FIXTURES) + 1} files",
    ]


def test_both_bodies_are_built_side_by_side_under_one_lock_and_told_one_after_the_other(monkeypatch, capsys):
    started, at_once, held = [], threading.Barrier(2, timeout=20), []

    @contextmanager
    def alone(stage):
        held.append(stage)
        yield
        held.clear()

    class Run:
        def __init__(self, command, env, **_):
            assert "--fresh" not in command and held == ["all"]
            started.append((command[-2:], env[kept.FRESH], env[HELD]))
            self.body, self.stdout = command[-1], self.told()

        def told(self):
            at_once.wait()
            yield from (f"{self.body} {line}\n" for line in range(3))

        def wait(self):
            return {"male": 0, "female": 3}[self.body]

    monkeypatch.setattr("pipeline.__main__._alone", alone)
    monkeypatch.setattr(subprocess, "Popen", Run)
    monkeypatch.setattr(kept, "fresh", 0)
    monkeypatch.setenv(kept.FRESH, "1")
    monkeypatch.setattr(sys, "argv", ["pipeline", "all", "--fresh", "--body", "both"])
    with pytest.raises(SystemExit) as end:
        main()
    assert end.value.code == 3 and not held
    assert started == [(["--body", body], str(kept.fresh), "1") for body in BODIES] and kept.fresh > 1
    told = [f"{body} {line}" for body in BODIES for line in range(3)]
    assert [line for line in capsys.readouterr().out.splitlines() if not line.startswith("==")] == told
    monkeypatch.setattr(sys, "argv", ["pipeline", "verify", "--body", "both"])
    with pytest.raises(SystemExit):
        main()
    assert len(started) == 2


def test_a_run_within_another_does_not_ask_for_the_lock_that_the_other_holds(monkeypatch):
    monkeypatch.setattr("pipeline.__main__._alone", lambda stage: pytest.fail("asked for the lock"))
    monkeypatch.setattr("pipeline.__main__._run", lambda args: None)
    monkeypatch.setattr(
        "pipeline.timing.write", lambda path: {"cpu": 0, "children": 0, "peak_mb": 0, "children_peak_mb": 0}
    )
    monkeypatch.setattr(sys, "argv", ["pipeline", "all"])
    monkeypatch.setenv(HELD, "1")
    main()
