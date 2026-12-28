"""The pictures Blender draws and the meshes it gets (pipeline/blender_ops.py)."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tests.shapes import with_blender


@with_blender
def test_a_picture_shows_nothing_of_the_one_drawn_before_it():
    """The scene stays from one to the next, so that the denoiser starts once."""
    from pipeline import blender_ops

    corners = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]])

    def picture(*triangles):
        layers = [
            {"V": corners * size, "F": np.array([[0, 1, 2]]), "color": np.tile(colour, (3, 1)), "alpha": alpha}
            for size, colour, alpha in triangles
        ]
        with tempfile.TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
            patch.setenv("PIPELINE_GPU", "0")  # the processor alone draws a picture twice to the last level
            path = Path(folder) / "picture.png"
            blender_ops.render(layers, path, 0, 0, (0, 0, 0), 3, (48, 48), samples=2)
            return np.asarray(Image.open(path).convert("RGB")).astype(int)

    small = 0.4, (0.8, 0.1, 0.1), 1.0
    first = picture(small)
    between = picture((1.0, (0.1, 0.1, 0.8), 1.0), (1.2, (0.1, 0.8, 0.1), 0.3))
    assert np.abs(first - between).max() > 50
    assert np.array_equal(first, picture(small))


def test_the_edges_of_a_mesh_are_ours_and_not_sorted_by_the_number_of_cores():
    pytest.importorskip("bpy")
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
