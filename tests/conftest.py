"""What the tests on the built model share, taken once a run; a test that asks for it is skipped without a build. They
are read as they are: a test that changes one takes a copy."""

import os

import pytest

os.environ.setdefault("PIPELINE_JOBS", "2")  # `pipeline test` runs several of these processes at once

from pipeline.paths import BUILD, DIST


def _built(*paths):
    if not all(path.exists() for path in paths):
        pytest.skip("build the model first")


@pytest.fixture(scope="session")
def models():
    """The full and the lighter model, as `pipeline motion` takes them (bake.models)."""
    from pipeline import bake

    _built(BUILD / "model.pkl", BUILD / "lite.pkl", DIST / "human-muscle-rig.json")
    return bake.models()


@pytest.fixture(scope="session")
def m(models):
    return models[0]


@pytest.fixture(scope="session")
def release():
    """The models, their patches and the examples' clips as the build left them (build.Release)."""
    from pipeline import stages

    _built(stages.RELEASE)
    return stages.release()
