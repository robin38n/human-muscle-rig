"""Motion files as the viewer saves them (ADR 21, 26): in the public format, read by the pipeline on top of the
examples. The viewer's tests write tests/data/viewer-saved.motion.json (an own pose, engine/motionfile.test.ts) and
tests/data/viewer-clip.motion.json (a clip made in the viewer, state/making.test.ts) and
tests/data/viewer-arms.motion.json (one whose arms reach, the switch of a key used) and
tests/data/viewer-letgo.motion.json (one whose right hand is let go at a key, lifted and set down again) and hold them
to what the viewer saves; the clips' bake here is what viewer/src/engine/making.test.ts holds the viewer's playback
to."""

import json

import numpy as np
import pytest

from pipeline import motionfile, pose
from pipeline.paths import BUILD, RIG, ROOT

SAVED = ROOT / "tests" / "data" / "viewer-saved.motion.json"
CLIP = ROOT / "tests" / "data" / "viewer-clip.motion.json"
ARMS = ROOT / "tests" / "data" / "viewer-arms.motion.json"
LETGO = ROOT / "tests" / "data" / "viewer-letgo.motion.json"


def test_a_saved_file_is_in_the_public_format_and_read_back():
    motionfile.check(json.loads(SAVED.read_text(encoding="utf-8")), SAVED.name)
    read = motionfile.load(SAVED, strict=True)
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
    for name in motionfile.load(SAVED)["poses"]:
        q, _ = motion.local(name)
        assert np.allclose(np.linalg.norm(q, axis=1), 1), name
    times, q, _ = motion.sample("sink")
    assert len(times) == 49 and q.shape[1] == len(m.skeleton.names)


def test_a_saved_clip_is_in_the_public_format_and_read_back():
    motionfile.check(json.loads(CLIP.read_text(encoding="utf-8")), CLIP.name)
    read = motionfile.load(CLIP, strict=True)
    assert set(read["poses"]) == {"my_clip_1", "my_clip_2", "my_clip_3"}
    clip = read["clips"]["my_clip"]
    assert clip["loop"] is True
    keys = clip["keys"]
    assert [key[:2] for key in keys] == [
        [0, "my_clip_2"],
        [0.8, "my_clip_1"],
        [1.6, "my_clip_3"],
        [2.2, "my_clip_3"],
        [2.7, "my_clip_1"],
        [3.2, "my_clip_2"],
    ]
    assert keys[0][2] == {"hold": {"heel": {"prop": "floor"}, "ball": {"prop": "floor"}}, "reach": ["thigh"]}
    assert keys[1][2]["pass"] is True and keys[4][2]["pass"] is True
    assert keys[2][2]["hold"] == {"heel": "pin", "ball": "pin"}


def test_a_saved_clip_of_arms_that_reach_is_read_back_with_the_reach_of_each_key():
    motionfile.check(json.loads(ARMS.read_text(encoding="utf-8")), ARMS.name)
    clip = motionfile.load(ARMS, strict=True)["clips"]["my_clip"]
    assert clip["loop"] is True
    assert [key[2]["reach"] for key in clip["keys"]] == [["upper_arm"], ["upper_arm_l"], ["upper_arm"]]
    assert clip["keys"][0][2]["hold"] == {"flat_palm": {"prop": "floor"}, "ball": {"prop": "floor"}}


def test_a_saved_clip_that_lets_go_of_a_hand_is_read_back_with_the_key_that_lets_go():
    motionfile.check(json.loads(LETGO.read_text(encoding="utf-8")), LETGO.name)
    clip = motionfile.load(LETGO, strict=True)["clips"]["my_clip"]
    assert clip["loop"] is True
    assert [key[0] for key in clip["keys"]] == [0, 1.2, 1.8, 2.4]
    assert [key[2].get("let_go") for key in clip["keys"]] == [None, ["flat_palm_r"], None, None]
    # the key at 1.8 s holds the left palm and the feet only, the one at 2.4 s all of them again
    assert clip["keys"][2][2]["hold"] == {"flat_palm_l": {"prop": "floor"}, "ball": {"prop": "floor"}}
    assert clip["keys"][3][2]["hold"] == {"flat_palm": {"prop": "floor"}, "ball": {"prop": "floor"}}


@pytest.mark.skipif(not (BUILD / "model.pkl").exists(), reason="build the model first")
@pytest.mark.parametrize(
    ("path", "frames", "held"),
    [(CLIP, 97, [0, 1.6, 2.7]), (ARMS, 73, None), (LETGO, 73, [0, 1.2, 2.4])],
    ids=lambda value: value.name if hasattr(value, "name") else None,
)
def test_pipeline_motion_bakes_a_saved_clip_and_writes_what_the_viewer_plays_it_against(path, frames, held):
    """Baked as `pipeline motion` bakes it (bake.run), into build/verify/<file>.json with the surfaces its holds rest
    with, for viewer/src/engine/making.test.ts."""
    from pipeline import anchors, bake, build, fixtures, model

    m = model.build(lambda *_: None)
    sk = m.skeleton
    own = motionfile.load(path, strict=True)
    every = pose.Motion(sk, [RIG / "motion", path], body=pose.Body(m), anchors=anchors.load(sk))
    motion = every.only(own["poses"], own["clips"])
    clips = build.sample_clips(m, motion)
    baked = [bake.baked_clip(sk, clip) for clip in clips]
    assert [(c["name"], c["frames"], c["loop"]) for c in baked] == [("my_clip", frames, True)]
    if held:
        assert [entry["time"] for entry in baked[0]["holds"]] == held
    if path == LETGO:
        # the key at 1.2 s lets go of the right palm: the holds go on without it until the key at 2.4 s takes it again
        feet = ["ball_l", "ball_r"]
        assert [sorted(entry["hold"]) for entry in baked[0]["holds"]] == [
            sorted([*feet, "flat_palm_l", "flat_palm_r"]),
            sorted([*feet, "flat_palm_l"]),
            sorted([*feet, "flat_palm_l", "flat_palm_r"]),
        ]
    resting = {
        name
        for clip in clips
        for entry in clip["holds"]
        for name, target in entry["hold"].items()
        if motion.anchors[name].joint is None or (motion.anchors[name].within and target["kind"] == "plane")
    }
    surfaces = {name: fixtures._surface(sk, m.layers, motion.anchors[name]) for name in sorted(resting)}
    surfaces[fixtures.FLOOR] = fixtures._surface(sk, m.layers)
    fixture = {
        "name": path.name,
        "motion": json.loads(path.read_text(encoding="utf-8")),
        "jointNames": sk.names,
        "clips": baked,
        "surfaces": surfaces,
    }
    (BUILD / "verify").mkdir(parents=True, exist_ok=True)
    (BUILD / "verify" / f"{path.name.removesuffix('.motion.json')}.json").write_text(
        json.dumps(fixture) + "\n", encoding="utf-8"
    )
