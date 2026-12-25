"""cover_steps.py: an edit makes a step of the cover anew and what follows from it, on the small repository of
test_trace, with steps that leave a number each."""

import ast
import inspect
import os
import shutil
import subprocess
import sys

import pytest

from pipeline import cover_steps, form
from tests.test_trace import REAL, edit, repo  # noqa: F401

BEFORE = {"skin": "1", "weights": 'taken("skin")', "fat": 'taken("skin") + taken("weights")', "light": 'taken("fat")'}
STEP = """
from .cover_steps import leave, taken

OWN = 10


def _store():
    print("made {step}")
    leave("{step}", {before} + OWN)
"""
LAST = """
import pickle
from . import cover_steps, hair


def _store():
    print("made cover")
    done = cover_steps.taken("fat"), cover_steps.taken("light")
    for path, made in zip(cover_steps.files(), (hair.LONG, done, (np.array(done), np.zeros(3)))):
        path.write_bytes(pickle.dumps(made))
"""
HIS = "import functools\nimport pickle\nimport numpy as np\nfrom . import cover_steps, kept, trace\n"


@pytest.fixture
def steps(repo):  # noqa: F811
    """What a run makes of a body's cover, as a list of the steps."""
    package = repo / "pipeline"
    shutil.copy(REAL / "cover_steps.py", package)
    for step, before in BEFORE.items():
        (package / f"cover_{step}.py").write_text(STEP.format(step=step, before=before))
    (package / "hair.py").write_text("LONG = 1\n")
    (package / "cover.py").write_text("import numpy as np\n" + LAST)
    # hers begins with his surface, as her outline does
    (package / "form.py").write_text(f"{HIS}from .paths import BODIES\n\n\n{inspect.getsource(form._his_skin)}")
    with open(package / "cover_skin.py", "a") as skin:
        skin.write("    from . import form, paths\n    if paths.BODY != paths.BODIES[0]:\n        form._his_skin()\n")

    def run(body="male"):
        script = f"from pipeline import cover_steps\ncover_steps.run(body={body!r})"
        env = {**os.environ, "PIPELINE_BODY": body}
        done = subprocess.run([sys.executable, "-c", script], cwd=repo, capture_output=True, text=True, env=env)
        assert not done.returncode, done.stderr
        return [line.removeprefix("made ") for line in done.stdout.splitlines() if line.startswith("made ")]

    return run


def test_an_edit_makes_its_own_step_anew_and_those_whose_input_that_changes(repo, steps):  # noqa: F811
    everything = ["skin", "weights", "fat", "light", "cover"]
    assert steps() == everything and steps() == []
    edit(repo, "pipeline/hair.py", "LONG = 1", "LONG = 2")
    assert steps() == ["cover"]
    edit(repo, "pipeline/cover_fat.py", "OWN = 10", "OWN = 20")
    assert steps() == ["fat", "light", "cover"]
    edit(repo, "pipeline/cover_skin.py", "OWN = 10", "OWN = 20")
    assert steps() == everything
    edit(repo, "pipeline/cover_skin.py", "1 + OWN", "OWN + 1")  # another way to the same skin
    assert steps() == ["skin"]


def test_her_outline_takes_the_surface_of_his_cover_and_not_his_hair(repo, steps):  # noqa: F811
    assert len(steps()) == len(steps("female")) == 5
    edit(repo, "pipeline/hair.py", "LONG = 1", "LONG = 2")
    assert steps() == ["cover"] and steps("female") == ["cover"]
    edit(repo, "pipeline/cover_light.py", "OWN = 10", "OWN = 20")
    assert steps() == ["light", "cover"] and "skin" in steps("female")


def test_no_step_imports_what_only_later_ones_run():
    """What importing a module runs counts as used, its constants among it."""

    def imported(name, known):
        known.add(name)
        for node in ast.parse((REAL / f"{name}.py").read_text(encoding="utf-8")).body:
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                for one in [node.module] if node.module else [alias.name for alias in node.names]:
                    if one not in known and (REAL / f"{one}.py").exists():
                        imported(one, known)
        return known

    later = {"cover", "hair", "plain"}
    for step, own in zip(cover_steps.STEPS[::-1], ((), ("morphs",), ("unfold",), ())):
        assert not imported(f"cover_{step}", set()) & later, step
        later |= {f"cover_{step}", *own}
