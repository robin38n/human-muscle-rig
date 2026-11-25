"""A motion file as the viewer saves it (DESIGN 21): in the public format, read by the pipeline on top of the examples.
The viewer's tests write tests/data/viewer-saved.motion.json and hold it to what the viewer saves
(viewer/src/engine/motionfile.test.ts)."""

import json

import numpy as np
import pytest

from pipeline import pose
from pipeline.paths import BUILD, RIG, ROOT

SAVED = ROOT / "tests" / "data" / "viewer-saved.motion.json"


def test_a_saved_file_is_in_the_public_format_and_read_back():
    pose.check(json.loads(SAVED.read_text(encoding="utf-8")), SAVED.name)
    read = pose.load(SAVED, strict=True)
    mine = read["poses"]["my_pose"]
    assert mine["setup"] == "box_step"
    assert mine["hold"] == {
        "heel_r": {"prop": "step"},
        "ball_r": {"prop": "step"},
        "heel_l": {"prop": "floor"},
        "ball_l": {"prop": "floor"},
        "flat_palm_r": "pin",
    }
    assert mine["reach"] == ["thigh"]
    assert mine["thigh_r"] == {"flexion": 61.23, "abduction": -2}
    # the file it was saved into, as it was opened
    assert read["poses"]["low"]["base"] == "squat_bottom"
    assert read["clips"]["sink"]["keys"][2] == [1, "low", {"hold": {"heel": "pin", "ball": "pin"}}]
    assert read["setups"]["box_step"]["props"][0]["id"] == "step"


@pytest.mark.skipif(not (BUILD / "model.pkl").exists(), reason="build the model first")
def test_the_pipeline_solves_every_pose_and_samples_every_clip_of_a_saved_file():
    from pipeline import model

    m = model.build(lambda *_: None)
    motion = pose.Motion(m.skeleton, [RIG / "motion", SAVED])
    for name in pose.load(SAVED)["poses"]:
        q, _ = motion.local(name)
        assert np.allclose(np.linalg.norm(q, axis=1), 1), name
    times, q, _ = motion.sample("sink")
    assert len(times) == 49 and q.shape[1] == len(m.skeleton.names)
