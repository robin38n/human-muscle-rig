"""The pictures Blender draws and the meshes it gets (pipeline/blender_ops.py)."""

import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from pipeline import blender, trace
from tests.shapes import with_blender

CORNERS = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]])


def triangle(size, colour, alpha):
    return {"V": CORNERS * size, "F": np.array([[0, 1, 2]]), "color": np.tile(colour, (3, 1)), "alpha": alpha}


def picture(*layers, gpu="0"):
    """As Blender draws it; the processor alone draws one twice to the last level."""
    from pipeline import blender_ops

    with tempfile.TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
        patch.setenv("PIPELINE_GPU", gpu)
        path = Path(folder) / "picture.png"
        blender_ops.render(layers, path, 0, 0, (0, 0, 0), 3, (48, 48), samples=2)
        return np.asarray(Image.open(path).convert("RGB")).astype(int)


@with_blender
def test_a_picture_shows_nothing_of_the_one_drawn_before_it():
    """The scene stays from one to the next, so that the denoiser starts once."""
    small = triangle(0.4, (0.8, 0.1, 0.1), 1.0)
    first = picture(small)
    between = picture(triangle(1.0, (0.1, 0.1, 0.8), 1.0), triangle(1.2, (0.1, 0.8, 0.1), 0.3))
    assert np.abs(first - between).max() > 50
    assert np.array_equal(first, picture(small))


@with_blender
def test_every_picture_is_recorded_as_drawn_in_the_scene_that_the_first_set_up():
    """Else a change to it left all but the first picture of each process as they were."""
    red = triangle(1.0, (0.8, 0.1, 0.1), 1.0)
    picture(red)
    with trace.recording() as used:
        used.told = True  # leave out what this process imported before
        picture(red)
    assert {"_begin", "reset_scene"} <= set(used.record()["code"]["pipeline/blender_ops.py"])


@with_blender
def test_cycles_draws_on_the_devices_of_the_card_alone_and_where_none_works_on_the_processor():
    """The pictures look alike: only this tells what drew them."""
    from pipeline import blender_ops

    def on(way, works):
        devices = [SimpleNamespace(type=kind, use=kind != "CPU") for kind in ("CUDA", "CPU", "OPTIX", "HIP")]
        cycles = SimpleNamespace(devices=devices, get_devices=lambda: None, has_active_device=lambda: works)
        context = SimpleNamespace(preferences=SimpleNamespace(addons={"cycles": SimpleNamespace(preferences=cycles)}))
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(blender, "card", lambda: way)
            patch.setattr(blender_ops, "bpy", SimpleNamespace(context=context))
            return blender_ops._on_card(), [d.type for d in devices if d.use]

    assert on("OPTIX", True) == (True, ["OPTIX"])
    assert on("OPTIX", False)[0] is False  # a driver too old for Cycles
    assert on(None, True)[0] is False


@pytest.mark.skipif(blender.card() is None, reason="needs a graphics card that Cycles draws on")
@with_blender
def test_the_card_of_this_machine_draws():
    import bpy

    picture(triangle(1.0, (0.8, 0.1, 0.1), 1.0), gpu="1")
    assert bpy.context.scene.cycles.device == "GPU"


@with_blender
def test_the_edges_of_a_mesh_are_ours_and_not_sorted_by_the_number_of_cores():
    from pipeline import blender_ops

    n = 30
    corner = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel()
    F = np.concatenate([corner + np.array([[0], [n + 1], [n + 2]]), corner + np.array([[0], [n + 2], [1]])], axis=1).T
    me = blender_ops._new_mesh("grid", np.random.default_rng(1).random(((n + 1) ** 2, 3)), F)
    edges, begins = np.empty(len(me.edges) * 2, np.int32), np.empty(len(me.loops), np.int32)
    me.edges.foreach_get("vertices", edges)
    me.loops.foreach_get("edge_index", begins)
    edges = edges.reshape(-1, 2)
    assert not me.validate()
    assert np.array_equal(
        np.sort(edges[begins], axis=1), np.sort(np.stack([F, np.roll(F, -1, axis=1)], 2).reshape(-1, 2))
    )
    assert (np.diff(edges[:, 0] % 8) >= 0).all()  # the groups of 8 cores
