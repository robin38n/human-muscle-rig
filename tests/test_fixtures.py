import numpy as np

from pipeline import fixtures, pose
from pipeline.props import Prop
from tests.shapes import chain_skeleton, tiny_clip, tiny_model

RACK = """
setups:
  rack:
    props:
      - {id: bar, kind: cylinder, axis: x, radius: 0.02, length: 1.0, at: [0.0, 2.0, 0.1]}
poses: {hang: {setup: rack}, free: {}}
clips: {}
"""


def test_a_clip_is_compared_at_the_times_it_lists_or_else_at_its_middle_frame():
    clip = tiny_clip(tiny_model(), frames=5)
    assert fixtures.sample_times(clip) == [2 / 30]
    assert fixtures.sample_times({**clip, "check_at": [0.0, 0.1]}) == [0.0, 0.1]
    reference = fixtures.reference(tiny_model(), [clip])
    assert [s["time"] for s in reference["jointSamples"]] == [2 / 30]


def test_a_shot_shows_the_equipment_of_its_pose_or_clip(tmp_path):
    path = tmp_path / "motion.yaml"
    path.write_text(RACK)
    motion = pose.Motion(chain_skeleton(), path)
    clips = [{"name": "pull", "setup": "rack"}, {"name": "nod"}]
    assert fixtures.shot_setup(clips, motion, {"pose": "hang"}) == "rack"
    assert fixtures.shot_setup(clips, motion, {"clip": "pull", "time": 0.5}) == "rack"
    assert [fixtures.shot_setup(clips, motion, shot) for shot in ({"pose": "free"}, {"clip": "nod"}, {})] == [None] * 3


def test_the_picture_of_a_shot_holds_the_figure_and_its_equipment():
    P = np.array([[-0.2, 0.3, 0.0], [0.2, 1.9, 0.1]])
    lo, hi = fixtures.extent(P, {})
    assert np.allclose(lo, [-0.2, 0.3, 0.0]) and np.allclose(hi, [0.2, 1.9, 0.1])
    bar = Prop("bar", "cylinder", (0.0, 2.0, 0.1), axis="x", radius=0.02, length=1.0)
    post = Prop("post", "box", (0.6, 1.0, 0.1), size=(0.1, 2.0, 0.1))
    lo, hi = fixtures.extent(P, {"bar": bar, "post": post})
    assert np.allclose(lo, [-0.5, 0.0, 0.0]) and np.allclose(hi, [0.65, 2.02, 0.15])


def test_props_are_drawn_as_solid_layers_of_the_prop_colour():
    from pipeline import render  # loads Blender

    bar = Prop("bar", "cylinder", (0.0, 2.0, 0.1), axis="x", radius=0.02, length=1.0)
    (layer,) = render.prop_layers({"bar": bar}, [51, 102, 255])
    V, F = bar.mesh()
    assert np.array_equal(layer["V"], V) and np.array_equal(layer["F"], F) and layer["alpha"] == 1.0
    assert layer["color"].shape == (len(V), 3) and np.allclose(layer["color"], [0.2, 0.4, 1.0])
    assert render.prop_layers({}, [0, 0, 0]) == []
