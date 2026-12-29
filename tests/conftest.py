import os

import pytest

os.environ.setdefault("PIPELINE_JOBS", "2")

from pipeline.paths import BUILD, DIST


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
