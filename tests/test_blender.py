import importlib.util
import os
import subprocess
import sys
from contextlib import contextmanager, nullcontext

import numpy as np
import pytest
from PIL import Image

from pipeline import blender
from pipeline.checks import files
from pipeline.paths import ROOT


@pytest.fixture
def machine(monkeypatch, tmp_path):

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
    did = []

    @contextmanager
    def turn(path, holder):
        did.append(path.name)
        yield
        did.append("card given back")

    class Pool(nullcontext):
        def __init__(self, setup, args, max_workers):
            super().__init__(self)
            did.append((max_workers, *args))

        def begin(self, fn, item):
            did.append("begun")
            return lambda: did.append("ready")

        def call(self, fn, picture):
            did.append(picture)

    monkeypatch.setattr(blender.parallel, "one_run_at_a_time", turn)
    monkeypatch.setattr(blender.parallel, "Pool", Pool)
    return did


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
    [
        ("METAL", 4, 2, 2),
        ("METAL", 16, 2, 2),
        ("OPTIX", 4, 2, 2),
        ("OPTIX", 16, 3, 2),
        (None, 4, 2, 2),
        (None, 16, 8, 2),
    ],
)
def test_how_many_processes_draw(machine, pools, monkeypatch, card, jobs, processes, cores):
    machine("darwin", jobs=str(jobs))
    monkeypatch.setattr(blender, "card", lambda: card)
    with blender.drawing() as draw:
        draw("a picture")
    assert pools[0] == (processes, cores)
    assert ("card.lock" in pools) is (card is not None)


def test_blender_begins_at_once_and_takes_the_card_when_it_is_ready_and_a_picture_has_to_be_drawn(machine, pools):
    machine("darwin")
    with blender.drawing():
        pass
    assert pools == [(2, 2), "begun"]
    pools.clear()
    with blender.drawing() as draw:
        draw("one")
        draw("two")
    assert pools == [(2, 2), "begun", "ready", "card.lock", "one", "two", "card given back"]
    pools.clear()
    blender.begin()
    assert pools == [(2, 2), "begun"]
    with blender.drawing() as draw:
        draw("one")
    assert pools == [(2, 2), "begun", "ready", "card.lock", "one", "card given back"]


def test_with_one_job_the_pictures_are_drawn_in_this_process(machine):
    machine("darwin", jobs="1")
    with blender.drawing() as draw:
        assert draw is blender._draw


@pytest.mark.parametrize("driver", [True, False])
def test_with_one_job_windows_still_draws_in_another_process(machine, pools, driver):
    machine("win32", driver, jobs="1")
    with blender.drawing() as draw:
        draw("a picture")
    assert pools[0] == (1, 1) and ("card.lock" in pools) is driver


def test_what_draws_loads_no_openusd():
    code = "import sys, pipeline.blender, pipeline.blender_ops; sys.exit('pxr' in sys.modules)"
    if importlib.util.find_spec("bpy") is None:
        code = "import sys, pipeline.blender; sys.exit('pxr' in sys.modules)"
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def test_a_process_loads_no_heavy_library_before_it_needs_it():
    begun = "pipeline.verify, pipeline.build, pipeline.render, pipeline.geometry, pipeline.closed, pipeline.carry"
    code = f"import sys, {begun}; print(*{{'bpy', 'pxr', 'scipy.interpolate'}} & {{*sys.modules}})"
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True)
    assert done.stdout == "\n"


def test_a_process_that_has_loaded_openusd_has_blender_draw(tmp_path):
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
    for gpu in dict.fromkeys(("0", os.environ.get("PIPELINE_GPU", "1"))):
        env = os.environ | {"PIPELINE_GPU": gpu, "PIPELINE_JOBS": "2"}
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, env=env)
        drawn.append(np.asarray(Image.open(tmp_path / "picture.png").convert("RGB")).astype(int))
    red, ground = drawn[0][24, 24], drawn[0][2, 2]
    assert red[0] > 2 * red[1] and ground.min() > 200
    assert np.abs(drawn[0] - drawn[-1]).mean() < 2


@pytest.mark.parametrize("found, stands", [(2, True), (1, False)])
def test_the_import_check_fails_where_blender_has_no_vertex_for_a_sample(monkeypatch, found, stands):
    at = np.zeros((1, 3))
    sample = {"clip": "squat", "time": 0.0, "layer": "muscles", "indices": [0], "positions": at.tolist()}
    primitive = {"extras": {"layer": "muscles"}, "attributes": {"POSITION": 0}}
    monkeypatch.setattr(files, "_reference", lambda variant: {"vertexSamples": [sample] * 2, "tolerance": 0.001})
    monkeypatch.setattr(
        files, "read_glb", lambda path: ({"meshes": [{"name": "figure", "primitives": [primitive]}]}, lambda index: at)
    )
    monkeypatch.setattr(blender, "played", lambda *asked: ({"figure": 1}, ["squat"], [at] * found))
    assert files.check_blender_import()[0] is stands


def test_blender_plays_the_layers_and_both_limbs_with_their_own_shapes(tmp_path, monkeypatch):
    if importlib.util.find_spec("bpy") is None:
        pytest.skip("needs Blender")
    from pipeline import export_glb, fixtures, model, pack
    from tests.shapes import INFO
    from tests.test_forms import shaped, skeleton, turn

    sk = skeleton()
    packed = model.Model(sk, pack._limbs(shaped(sk).layers))
    turns = np.tile([0.0, 0, 0, 1], (3, len(sk.names), 1))
    turns[1:, 3] = [turn([0, 0, 1], a) for a in (60, 120)]
    turns[1:, 4] = [turn([0, 0, -1], a) for a in (45, 90)]
    times = np.arange(3) / files.pose.FPS
    clip = dict(name="bend", times=times, rotations=turns, root_translation=np.zeros((3, 3)), check_at=times.tolist())
    export_glb.write(tmp_path / files.FILES["full"]["glb"], packed, [clip], INFO)
    monkeypatch.setattr(files, "DIST", tmp_path)
    monkeypatch.setattr(files, "_reference", lambda variant: fixtures.reference(packed, [clip]))
    passed, detail = files.check_blender_import()
    assert passed, detail
