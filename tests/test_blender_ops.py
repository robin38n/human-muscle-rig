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
    from pipeline import blender_ops

    with tempfile.TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
        patch.setenv("PIPELINE_GPU", gpu)
        path = Path(folder) / "picture.png"
        blender_ops.render(layers, path, 0, 0, (0, 0, 0), 3, (48, 48), samples=2)
        return np.asarray(Image.open(path).convert("RGB")).astype(int)


@with_blender
def test_a_picture_shows_nothing_of_the_one_drawn_before_it():
    small = triangle(0.4, (0.8, 0.1, 0.1), 1.0)
    first = picture(small)
    between = picture(triangle(1.0, (0.1, 0.1, 0.8), 1.0), triangle(1.2, (0.1, 0.8, 0.1), 0.3))
    assert np.abs(first - between).max() > 50
    assert np.array_equal(first, picture(small))


@with_blender
def test_every_picture_is_recorded_as_drawn_in_the_scene_that_the_first_set_up():
    red = triangle(1.0, (0.8, 0.1, 0.1), 1.0)
    picture(red)
    with trace.recording() as used:
        used.told = True
        picture(red)
    assert {"_begin_cycles_session", "reset_scene"} <= set(used.record()["code"]["pipeline/blender_ops.py"])


@with_blender
def test_cycles_draws_on_the_devices_of_the_card_alone_and_where_none_works_on_the_processor():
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
    assert on("OPTIX", False)[0] is False
    assert on(None, True)[0] is False


@pytest.mark.skipif(blender.card() is None, reason="needs a graphics card that Cycles draws on")
@with_blender
def test_the_card_of_this_machine_draws():
    import bpy

    picture(triangle(1.0, (0.8, 0.1, 0.1), 1.0), gpu="1")
    assert bpy.context.scene.cycles.device == "GPU"


def grid(n):
    corner = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel()
    F = np.concatenate([corner + np.array([[0], [n + 1], [n + 2]]), corner + np.array([[0], [n + 2], [1]])], axis=1).T
    return np.random.default_rng(1).random(((n + 1) ** 2, 3)), F


@with_blender
def test_a_mesh_holds_what_it_was_given():
    from pipeline import blender_ops

    V, F = grid(30)
    for ordered in (True, False):
        me = blender_ops._new_mesh("grid", V, F, ordered)
        assert not me.validate() and {polygon.loop_total for polygon in me.polygons} == {3}
        found, faces = blender_ops._read_mesh(me)
        assert np.array_equal(found, V.astype(np.float32)) and np.array_equal(faces, F)


@with_blender
def test_the_edges_of_a_mesh_are_ours_and_not_sorted_by_the_number_of_cores():
    from pipeline import blender_ops

    V, F = grid(30)
    me = blender_ops._new_mesh("grid", V, F)
    edges, begins = np.empty(len(me.edges) * 2, np.int32), np.empty(len(me.loops), np.int32)
    me.edges.foreach_get("vertices", edges)
    me.loops.foreach_get("edge_index", begins)
    edges = edges.reshape(-1, 2)
    assert not me.validate()
    assert np.array_equal(
        np.sort(edges[begins], axis=1), np.sort(np.stack([F, np.roll(F, -1, axis=1)], 2).reshape(-1, 2))
    )
    assert (np.diff(edges[:, 0] % 8) >= 0).all()


def _edges_by_hand(F, shares):
    def edge(a, b):
        return min(a, b), max(a, b)

    met = dict.fromkeys(edge(face[k - 1], face[k]) for face in F.tolist() for k in range(3))
    ends = sorted(met, key=lambda ends: ends[0] % shares)
    place = {ends: n for n, ends in enumerate(ends)}
    return ends, [[place[edge(face[k], face[(k + 1) % 3])] for k in range(3)] for face in F.tolist()]


@with_blender
def test_edges_are_numbered_as_they_are_first_met_in_one_share_or_in_eight():
    from pipeline import blender_ops

    many = np.random.default_rng(0).integers(0, 50, (1500, 3))
    for faces, shares in ((grid(30)[1], 8), (grid(5)[1], 1), (many, 8), (np.zeros((0, 3), int), 1)):
        ends, begins = blender_ops._edges(faces)
        expected_ends, expected_begins = _edges_by_hand(faces, shares)
        assert ends.tolist() == [list(pair) for pair in expected_ends] and begins.tolist() == expected_begins
