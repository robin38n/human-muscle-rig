"""The animations of the release keep the keys their frames need and no more (ADR 32)."""

import json

import numpy as np
import pytest
from pxr import Usd, UsdSkel

from pipeline import export_glb, export_usd, reduce, verify
from pipeline.paths import BUILD, DIST, NAME
from tests.shapes import INFO, tiny_clip, tiny_model

META = DIST / f"{NAME}.json"
built = pytest.mark.skipif(
    not (META.exists() and (BUILD / "verify" / "baked.json").exists()), reason="build the model first"
)
# a little over the bounds: the baked file rounds to 6 decimals and the files hold 32-bit floats
DEGREES, METRES = reduce.ROTATION_BOUND + 0.001, reduce.TRANSLATION_BOUND + 2e-6


def degrees_between(a, b):
    """Degrees between rotations (rows of quaternions, written to a few digits, so normalised first)."""
    a, b = (x / np.linalg.norm(x, axis=-1, keepdims=True) for x in (a, b))
    sign = np.where((a * b).sum(-1, keepdims=True) < 0, -1.0, 1.0)
    return np.degrees(4 * np.arcsin(np.linalg.norm(a - sign * b, axis=-1) / 2))


def eased(frames=61):
    """A joint that turns 40 degrees about x, eased in and out, and a root that travels."""
    s = np.linspace(0, 1, frames)
    half = np.radians(40) * s * s * (3 - 2 * s) / 2
    q = np.stack([np.sin(half), 0 * half, 0 * half, np.cos(half)], axis=1)
    return q, np.stack([0.3 * s, 0.1 * np.sin(3 * s), 0 * s], axis=1)


def test_keys_give_the_frames_back_within_the_bounds_with_fewer_keys():
    q, v = eased()
    at = np.arange(len(q)) / 30
    keys = reduce.rotation_keys(q, 0.05)
    assert 2 < len(keys) < len(q) / 2 and keys[0] == 0 and keys[-1] == len(q) - 1
    assert degrees_between(reduce.sample_rotations(at[keys], q[keys], at), q).max() <= 0.05
    keys = reduce.translation_keys(v, 1e-3)
    assert 2 < len(keys) < len(v) / 2
    assert np.linalg.norm(reduce.sample_translations(at[keys], v[keys], at) - v, axis=1).max() <= 1e-3


def test_a_joint_that_stays_where_it_is_has_one_key_and_a_flipped_sign_is_the_same_rotation():
    assert reduce.rotation_keys(np.tile([0.0, 0.0, 0.0, 1.0], (9, 1))) == [0]
    assert reduce.translation_keys(np.zeros((9, 3))) == [0]
    q, _ = eased(9)
    flipped = reduce.continuous(np.where(np.arange(9)[:, None] % 2, -q, q))
    assert all(flipped[i] @ flipped[i - 1] > 0 for i in range(1, 9))
    assert degrees_between(flipped, q).max() < 1e-4


def test_the_glb_writes_one_key_for_a_joint_at_rest_and_shares_arrays_that_repeat(tmp_path):
    m = tiny_model()
    clip = tiny_clip(m, frames=30)
    export_glb.write(tmp_path / "a.glb", m, [clip], INFO)
    gltf, _ = verify.read_glb(tmp_path / "a.glb")
    animation = gltf["animations"][0]
    assert len(animation["channels"]) == len(m.skeleton.names) + 1  # every joint is keyed
    counts = {c["target"]["node"]: gltf["accessors"][animation["samplers"][c["sampler"]]["input"]]["count"]
              for c in animation["channels"] if c["target"]["path"] == "rotation"}  # fmt: skip
    assert counts[0] == counts[2] == 1 and 2 <= counts[1] <= len(clip["times"])
    assert len(animation["samplers"]) < len(animation["channels"])  # the joints at rest share one sampler
    back = verify.glb_clips(tmp_path / "a.glb")["bend"]
    assert degrees_between(back[0], clip["rotations"]).max() < 1e-3
    assert np.abs(back[1] - clip["root_translation"]).max() < 1e-6


def usd_samples(path):
    """The animation of a USDZ: sample times, local rotations (samples, joints, 4), root translation (samples, 3)."""
    stage = Usd.Stage.Open(str(path))
    animation = UsdSkel.Animation(stage.GetPrimAtPath("/Figure/Rig/Skel/Clips"))
    rotations, translations = animation.GetRotationsAttr(), animation.GetTranslationsAttr()
    times = np.array(rotations.GetTimeSamples())
    q = np.array([np.asarray(rotations.Get(t)) for t in times], float)  # x, y, z, w, as OpenUSD keeps them
    return times, q, np.array([list(translations.Get(t)[0]) for t in times], float)


def test_the_usdz_samples_only_the_frames_its_joints_need_and_holds_the_clip_within_the_bounds(tmp_path):
    m = tiny_model()
    clip = tiny_clip(m, frames=40)
    turn = np.radians(np.minimum(np.arange(40), 20) * 2.0) / 2  # turns steadily, then stays
    clip["rotations"][:, 1] = np.stack([np.sin(turn), 0 * turn, 0 * turn, np.cos(turn)], axis=1)
    clip["root_translation"] = np.stack([0.001 * np.arange(40), 0 * turn, 0 * turn], axis=1)
    export_usd.write(str(tmp_path / "a.usdz"), m, [clip], INFO, rest_frame=False)
    times, q, root = usd_samples(tmp_path / "a.usdz")
    assert times[0] == 0 and times[-1] == 39 and len(times) < 10
    frames = np.arange(40.0)
    for j in range(q.shape[1]):
        assert (
            degrees_between(reduce.sample_rotations(times, q[:, j], frames), clip["rotations"][:, j]).max() <= DEGREES
        )
    back = reduce.sample_translations(times, root, frames) - m.skeleton.offsets[0]
    assert np.linalg.norm(back - clip["root_translation"], axis=1).max() <= METRES


@built
def test_every_clip_of_the_files_holds_the_baked_frames_within_the_bounds():
    meta = json.loads(META.read_text())
    baked = {c["name"]: c for c in json.loads((BUILD / "verify" / "baked.json").read_text())["clips"]}
    names = [j["name"] for j in meta["joints"]]
    for paths in (meta["files"], meta["variants"]["lite"]["files"]):
        read = verify.glb_clips(DIST / paths["glb"])
        starts = {c["name"]: round(c["usdStart"] * 30) for c in meta["clips"]}  # seconds in the metadata
        times, q, root = usd_samples(DIST / paths["usdz"])
        for clip in meta["clips"]:
            want = baked[clip["name"]]
            frames = clip["frames"]
            wanted = np.tile([0.0, 0.0, 0.0, 1.0], (frames, len(names), 1))
            for joint, values in want["rotations"].items():
                wanted[:, names.index(joint)] = values
            rotations, translation = read[clip["name"]]
            assert degrees_between(rotations, wanted).max() <= DEGREES, (paths["glb"], clip["name"])
            assert np.abs(translation - want["rootTranslation"]).max() <= METRES, (paths["glb"], clip["name"])
            # the USDZ: its samples inside the clip's frames, read back at every frame
            at = starts[clip["name"]] + np.arange(frames)
            own = (times >= at[0]) & (times <= at[-1])
            assert own.sum() >= 2 and times[own][0] == at[0] and times[own][-1] == at[-1], (paths["usdz"], clip["name"])
            for j in range(len(names)):
                back = reduce.sample_rotations(times[own], q[own][:, j], at.astype(float))
                assert degrees_between(back, wanted[:, j]).max() <= DEGREES, (paths["usdz"], clip["name"], names[j])
            back = reduce.sample_translations(times[own], root[own], at.astype(float)) - meta["joints"][0]["position"]
            assert np.abs(back - want["rootTranslation"]).max() <= METRES, (paths["usdz"], clip["name"])
