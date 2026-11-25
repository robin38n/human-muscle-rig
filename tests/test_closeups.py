"""The close-view review (DESIGN §23): the camera range, the frames and views it renders."""

import json
import pickle

import numpy as np
import pytest

from pipeline import build, closeups, pose
from pipeline.paths import BUILD, DIST


def test_the_closest_view_is_about_half_the_figure_at_each_field_of_view():
    assert closeups.distance(closeups.CLOSE, closeups.FOV["viewer"]) == pytest.approx(1.427, abs=1e-3)
    assert closeups.distance(closeups.CLOSE, closeups.FOV["realitykit"]) == pytest.approx(0.779, abs=1e-3)
    assert closeups.distance(closeups.FAR, 35) > 3 * closeups.distance(closeups.CLOSE, 60)
    assert closeups.ELEVATION[0] <= min(closeups.ELEVATIONS) < max(closeups.ELEVATIONS) <= closeups.ELEVATION[1]


def test_turned_is_the_angle_between_rotations():
    q = np.array([pose.IDENTITY, pose.quat((0, 0, 1), 90)])
    assert closeups._turned(q, np.array([pose.IDENTITY, pose.IDENTITY])) == pytest.approx([0, np.pi / 2])


built = pytest.mark.skipif(
    not all(p.exists() for p in (BUILD / "model.pkl", DIST / f"{build.NAME}.json")), reason="build the models first"
)


@pytest.fixture(scope="module")
def rigged():
    m = pickle.loads((BUILD / "model.pkl").read_bytes())
    motion = pose.Motion.of(m)
    return m, motion, build.sample_clips(m, motion)


@built
def test_every_public_pose_and_each_clips_keys_check_at_and_deepest_frame_once(rigged):
    m, motion, clips = rigged
    found = closeups.frames(m, motion, clips)
    names = [name for name, *_ in found]
    assert len(names) == len(set(names))
    assert [n for n, shot, *_ in found if shot["pose"]] == motion.public
    for clip in clips:
        spec, q = motion.clips[clip["name"]], np.asarray(clip["rotations"])
        frames = [round(shot["time"] * pose.FPS) for _, shot, *_ in found if shot["clip"] == clip["name"]]
        assert frames == sorted(frames) and len(frames) >= 2
        deepest = int(closeups._turned(q, q[0]).sum(1).argmax())
        for f in [min(round(t * pose.FPS), len(q) - 1) for t in [key[0] for key in spec["keys"]]
                  + list(spec.get("check_at") or ())] + [deepest]:  # fmt: skip
            assert any(closeups._turned(q[f], q[k]).max() < 1e-4 for k in frames), (clip["name"], f)  # or one alike
        if clip["loop"]:
            assert len(q) - 1 not in frames  # a loop's last frame is its first


@built
def test_the_views_aim_at_the_upper_and_lower_half_and_show_every_colouring(rigged):
    m, motion, clips = rigged
    meta = json.load(open(DIST / f"{build.NAME}.json"))
    q, root = np.tile(pose.IDENTITY, (len(m.skeleton.names), 1)), np.zeros(3)
    aims = closeups.aims(m, q, root)
    low = min(layer.V[:, 1].min() for layer in m.layers.values())
    high = max(layer.V[:, 1].max() for layer in m.layers.values())
    assert aims["upper"][1] == pytest.approx(low + 0.75 * (high - low), abs=0.01)
    assert aims["lower"][1] == pytest.approx(low + 0.25 * (high - low), abs=0.01)
    paths = closeups.stretch.listed(m.skeleton, meta["structures"])
    shot = {"pose": "squat_bottom", "clip": None, "time": 0.0}
    q, _ = closeups.anchors.place_pose(m, motion, "squat_bottom")
    found = closeups.colourings(meta, "squat_bottom", shot, q, paths, m.skeleton)
    assert set(found) == {"plain", "use", "stretched", "xray"}
    use = meta["poses"]["squat_bottom"]["use"]
    cell_of = {s["id"]: s["cell"] for s in meta["structures"]}
    assert found["xray"][:2] == ("xray", sorted({cell_of[sid] for ids in use.values() for sid in ids}))
    assert found["use"] == ("normal", [], use) and found["plain"] == ("normal", [], None)
    assert all(0 <= v <= 1 for v in found["stretched"][2]["stretched"].values())
