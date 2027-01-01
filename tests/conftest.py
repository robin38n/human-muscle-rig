import importlib.util
import os
import subprocess

import pytest

os.environ.setdefault("PIPELINE_JOBS", "2")

from pipeline.paths import BUILD, DIST

collect_ignore_glob = [] if importlib.util.find_spec("warp") else ["test_tissue_*.py"]


def _built(*paths):
    if not all(path.exists() for path in paths):
        pytest.skip("build the model first")


@pytest.fixture(scope="session")
def models():
    from pipeline import bake

    _built(BUILD / "model.pkl", BUILD / "lite.pkl", DIST / "human-muscle-rig.json")
    return bake.models()


@pytest.fixture(scope="session")
def m(models):
    return models[0]


@pytest.fixture(scope="session")
def release():
    from pipeline import stages

    _built(stages.RELEASE)
    return stages.release()


@pytest.fixture(autouse=True)
def starts_no_whole_run(monkeypatch):
    begin = subprocess.Popen.__init__

    def checked(self, args, *more, **given):
        if isinstance(args, (list, tuple)) and list(args[1:4]) == ["-m", "pipeline", "all"]:
            pytest.fail("a test starts a whole run of the pipeline")
        begin(self, args, *more, **given)

    monkeypatch.setattr(subprocess.Popen, "__init__", checked)
