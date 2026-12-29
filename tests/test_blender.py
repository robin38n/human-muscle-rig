"""Blender in processes of its own (pipeline/blender.py)."""

import importlib.util
import os
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from pipeline import blender
from pipeline.checks import files
from pipeline.paths import ROOT


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """Sets the system, whether it has an NVIDIA driver, PIPELINE_GPU and the number of jobs."""

    def be(system, driver=False, gpu="1", jobs="4"):
        (tmp_path / "System32").mkdir()
        if driver:
            (tmp_path / "System32" / "nvcuda.dll").touch()
        monkeypatch.setenv("SystemRoot", str(tmp_path))
        monkeypatch.setattr(blender.sys, "platform", system)
        monkeypatch.setenv("PIPELINE_GPU", gpu)
        monkeypatch.setenv("PIPELINE_JOBS", jobs)

    return be


@pytest.fixture
def pools(monkeypatch):
    """[(processes, cores of each, whether other commands wait for them)] of the pools that are asked for."""
    asked, held = [], []

    @contextmanager
    def turn(path, holder):
        held.append(path.name)
        yield
        held.clear()

    def pool(setup, args, max_workers):
        asked.append((max_workers, *args, held == ["card.lock"]))
        return nullcontext(SimpleNamespace(call=print))

    monkeypatch.setattr(blender.parallel, "one_run_at_a_time", turn)
    monkeypatch.setattr(blender.parallel, "Pool", pool)
    return asked


@pytest.mark.parametrize(
    "system, driver, gpu, way",
    [
        ("darwin", False, "1", "METAL"),
        ("darwin", False, "0", None),
        ("win32", True, "1", "OPTIX"),
        ("win32", True, "0", None),
        ("win32", False, "1", None),
        ("linux", True, "1", None),
    ],
)
def test_the_card_of_a_mac_and_an_nvidia_card_on_windows_draw(machine, system, driver, gpu, way):
    machine(system, driver, gpu)
    assert blender.card() == way


@pytest.mark.parametrize(
    "card, jobs, processes, cores",
    [("METAL", 4, 1, 4), ("OPTIX", 4, 2, 2), ("OPTIX", 16, 3, 2), (None, 4, 2, 2), (None, 16, 8, 2)],
)
def test_how_many_processes_draw(machine, pools, monkeypatch, card, jobs, processes, cores):
    """Each holds gigabytes on the card, which a Mac takes from the memory of all and an NVIDIA card has for itself.
    Only those of one command at a time draw there."""
    machine("darwin", jobs=str(jobs))
    monkeypatch.setattr(blender, "card", lambda: card)
    with blender.drawing():
        assert pools == [(processes, cores, card is not None)]


def test_with_one_job_the_pictures_are_drawn_in_this_process(machine):
    """One that bakes many motion files in turn loads Blender once, not for each of them."""
    machine("darwin", jobs="1")
    with blender.drawing() as draw:
        assert draw is blender._draw


@pytest.mark.parametrize("driver", [True, False])
def test_with_one_job_windows_still_draws_in_another_process(machine, pools, driver):
    """This one may have loaded OpenUSD, beside which Blender does not load there."""
    machine("win32", driver, jobs="1")
    with blender.drawing():
        assert pools == [(1, 1, driver)]


def test_what_draws_loads_no_openusd():
    code = "import sys, pipeline.blender, pipeline.blender_ops; sys.exit('pxr' in sys.modules)"
    if importlib.util.find_spec("bpy") is None:
        code = "import sys, pipeline.blender; sys.exit('pxr' in sys.modules)"
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def test_a_process_that_has_loaded_openusd_has_blender_draw(tmp_path):
    """What `pipeline all --blender`, `motion` and `space` do, on the processor and on the card where there is one."""
    if importlib.util.find_spec("bpy") is None:
        pytest.skip("needs Blender")
    code = f"""
import numpy as np
from pxr import Usd
from pipeline import blender

if __name__ == "__main__":
    corners = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
    layer = {{"V": corners, "F": np.array([[0, 1, 2]]), "color": np.tile((0.8, 0.1, 0.1), (3, 1)), "alpha": 1.0}}
    with blender.drawing() as draw:
        draw(([layer], {str(tmp_path / "picture.png")!r}, (0, 0, (0, 0, 0), 3, (48, 48))))
"""
    drawn = []
    for gpu in dict.fromkeys(("0", os.environ.get("PIPELINE_GPU", "1"))):  # GitHub sets 0: no card to count on
        env = os.environ | {"PIPELINE_GPU": gpu, "PIPELINE_JOBS": "2"}
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, env=env)
        drawn.append(np.asarray(Image.open(tmp_path / "picture.png").convert("RGB")).astype(int))
    red, ground = drawn[0][24, 24], drawn[0][2, 2]
    assert red[0] > 2 * red[1] and ground.min() > 200
    assert np.abs(drawn[0] - drawn[-1]).mean() < 2


@pytest.mark.parametrize("found, stands", [(2, True), (1, False)])
def test_the_import_check_fails_where_blender_has_no_vertex_for_a_sample(monkeypatch, found, stands):
    """Those before it were right, and the check told of all of them."""
    at = np.zeros((1, 3))
    sample = {"clip": "squat", "time": 0.0, "layer": "muscles", "indices": [0], "positions": at.tolist()}
    primitive = {"extras": {"layer": "muscles"}, "attributes": {"POSITION": 0}}
    monkeypatch.setattr(files, "_reference", lambda variant: {"vertexSamples": [sample] * 2, "tolerance": 0.001})
    monkeypatch.setattr(files, "read_glb", lambda path: ({"meshes": [{"primitives": [primitive]}]}, lambda index: at))
    monkeypatch.setattr(blender, "played", lambda *asked: (1, ["squat"], [at] * found))
    assert files.check_blender_import()[0] is stands
