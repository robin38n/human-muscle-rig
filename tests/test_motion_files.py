"""Poses and clips as data (DESIGN 15): the public format, the examples in the release, and `pipeline motion` on
files from outside the repo."""

import json

import jsonschema
import numpy as np
import pytest

from pipeline import bake, examples, pose
from pipeline.paths import BUILD, DIST, RIG, ROOT
from tests.shapes import armed_model, chain_skeleton

# ---- the format


def test_the_repo_motion_files_are_in_the_public_format():
    data = pose.load(RIG / "motion", strict=True)  # every file checked against schema/motion.schema.json
    assert data["poses"] and data["clips"] and data["setups"]


def test_json_and_yaml_read_the_same(tmp_path):
    spec = {
        "poses": {"rest": {}, "bent": {"j1": {"flexion": 40}}},
        "clips": {"nod": {"keys": [[0, "rest"], [1, "bent"]]}},
    }
    (tmp_path / "a.json").write_text(json.dumps(spec))
    (tmp_path / "b.yaml").write_text(
        "poses:\n  rest:\n  bent: {j1: {flexion: 40}}\nclips:\n  nod: {keys: [[0, rest], [1, bent]]}\n"
    )
    assert pose.load(tmp_path / "a.json") == pose.load(tmp_path / "b.yaml")
    both = pose.Motion(chain_skeleton(), tmp_path / "a.json")
    assert np.allclose(both.sample("nod")[1][-1, 1], pose.quat((1, 0, 0), 40))


@pytest.mark.parametrize(
    "text, where",
    [
        ('{"poses": {"a": {"j1": {"flexion": "far"}}}}', "poses/a/j1/flexion"),
        ('{"poses": {"a": {"hold": {"palm": {"prop": "bar", "face": "inside"}}}}}', "poses/a/hold/palm"),
        ('{"poses": {"a": {"lift": -0.1}}}', "poses/a/lift"),
        ('{"clips": {"c": {"keys": [[0, "a"]]}}}', "clips/c/keys"),
        ('{"clips": {"c": {"keys": [[0, "a"], [1, "a", {"pause": true}]]}}}', "clips/c/keys/1"),
        ('{"moves": {}}', "moves"),
    ],
)
def test_a_file_outside_the_format_is_refused_with_its_name(tmp_path, text, where):
    path = tmp_path / "mine.json"
    path.write_text(text)
    with pytest.raises(ValueError, match=f"mine.json: .*{where}"):
        pose.load(path, strict=True)


def test_an_unknown_joint_is_named_with_its_pose(tmp_path):
    path = tmp_path / "mine.json"
    path.write_text('{"poses": {"typo": {"j7": {"flexion": 10}}}}')
    with pytest.raises(ValueError, match="pose typo: no joint or chain called 'j7'"):
        pose.Motion(chain_skeleton(), path).local("typo")


def test_a_later_path_replaces_a_name(tmp_path):
    (tmp_path / "base.yaml").write_text(
        "poses:\n  bent: {j1: {flexion: 40}}\n  deeper: {base: bent, j2: {flexion: 10}}\n"
    )
    (tmp_path / "mine.json").write_text('{"poses": {"bent": {"j1": {"flexion": 20}}}}')
    m = pose.Motion(chain_skeleton(), [tmp_path / "base.yaml", tmp_path / "mine.json"])
    assert np.allclose(m.local("deeper")[0][1], pose.quat((1, 0, 0), 20))  # its base is the bent of the later file


@pytest.mark.parametrize(
    "keys, message",
    [("[[0.5, rest], [1.0, rest]]", "begin at 0 s"), ("[[0, rest], [0, rest]]", "follow each other"),
     ("[[0, rest], [1.0, gone]]", "no pose 'gone' at 1.0 s")],
)  # fmt: skip
def test_the_keys_of_a_clip_begin_at_0_follow_in_time_and_name_poses(tmp_path, keys, message):
    path = tmp_path / "motion.yaml"
    path.write_text(f"poses: {{rest: {{}}}}\nclips: {{c: {{keys: {keys}}}}}\n")
    with pytest.raises(ValueError, match=message):
        pose.Motion(chain_skeleton(), path).sample("c")


def test_a_resolved_pose_needs_nothing_else_and_solves_the_same(tmp_path):
    sk = chain_skeleton()  # its chain `all` is j0, j1, j2
    path = tmp_path / "motion.yaml"
    path.write_text(
        "poses:\n  bent: {j1: {flexion: 40}}\n"
        "  deeper: {base: bent, public: true, lift: 0.1, all: {flexion: [1, 2, 3]}}\n"
    )
    m = pose.Motion(sk, path)
    out = m.resolved("deeper")
    assert out == {"public": True, "lift": 0.1, "j0": {"flexion": 1}, "j1": {"flexion": 42}, "j2": {"flexion": 3}}
    (tmp_path / "out.json").write_text(json.dumps({"poses": {"deeper": out}}))
    assert np.allclose(pose.Motion(sk, tmp_path / "out.json").local("deeper")[0], m.local("deeper")[0])


def test_a_hanging_arm_resolves_into_the_angles_the_pipeline_found(tmp_path):
    m = armed_model()  # an arm hanging straight down would be inside the hip block
    path = tmp_path / "motion.yaml"
    path.write_text("poses: {stand: {hang: [arm]}}\n")
    motion = pose.Motion(m.skeleton, path, body=pose.Body(m, step=1))
    out = motion.resolved("stand")
    assert "hang" not in out and out["arm_r"]["abduction"] > 5  # swung out, away from the body
    (tmp_path / "out.json").write_text(json.dumps({"poses": {"stand": out}}))
    again = pose.Motion(m.skeleton, tmp_path / "out.json").local("stand")[0]  # no body: nothing left to hang
    assert np.abs(np.sum(again * motion.local("stand")[0], axis=1)).min() > 1 - 1e-12


def test_decompose_reads_back_composed_angles_with_the_fourth_rotation_left_out():
    axes = {"horizontal": np.array([0.0, 1, 0]), "flexion": np.array([-1.0, 0, 0]), "abduction": np.array([0.0, 0, -1])}
    axes["rotation"] = np.array([-0.18, -0.98, -0.04]) / np.linalg.norm([-0.18, -0.98, -0.04])
    given = {"flexion": 40.0, "abduction": -12.0, "rotation": 25.0}
    q = pose.IDENTITY
    for name, angle in given.items():
        q = pose.qmul(q, pose.quat(axes[name], angle))
    found = pose.decompose(axes, q)
    assert found.keys() == given.keys() and np.allclose(list(found.values()), list(given.values()), atol=1e-8)


# ---- the examples in the release

built = pytest.mark.skipif(not (DIST / "motion.json").exists(), reason="build the model first")


@built
def test_the_examples_ship_beside_the_metadata_in_the_format():
    meta = json.loads((DIST / "human-muscle-rig.json").read_text())
    data = json.loads((DIST / meta["files"]["motion"]).read_text())
    pose.check(data, "motion.json")
    assert set(meta["poses"]) <= set(data["poses"]) and set(data["clips"]) == {c["name"] for c in meta["clips"]}
    assert all("base" not in spec and "hang" not in spec for spec in data["poses"].values())


pickled = pytest.mark.skipif(not (BUILD / "model.pkl").exists(), reason="build the model first")


@pickled
def test_the_examples_bake_as_the_repo_poses_and_clips_do(tmp_path):
    from pipeline import model

    m = model.build(lambda *_: None)
    repo = pose.Motion.of(m)
    (tmp_path / "motion.json").write_text(examples.dumps(examples.examples(repo)))
    shipped = pose.Motion(m.skeleton, tmp_path / "motion.json")
    for name in shipped.poses:
        alike = np.abs(np.sum(shipped.local(name)[0] * repo.local(name)[0], axis=1)).min()
        assert alike > 1 - 1e-10, name
    for name in shipped.clips:
        assert np.allclose(shipped.sample(name)[1], repo.sample(name)[1], atol=1e-5), name


# ---- `pipeline motion` on files from outside the repo


def mine(folder, files):
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (folder / name).write_text(json.dumps(data))
    return folder


PINNED = {"flat_palm": "pin", "ball": "pin"}
PASSING = {
    "poses.json": {
        "poses": {
            "reach": {"upper_arm_r": {"flexion": 120}, "forearm_r": {"flexion": 20}, "spine": {"rotation": 3}},
            "low_hang": {"base": "chin_up_hang", "forearm": {"flexion": 30}},
        }
    },
    "clips.json": {
        "clips": {
            "slow_push_up": {
                "loop": True,
                "keys": [
                    [0, "plank"],
                    [0.3, "push_up_top", {"hold": PINNED}],
                    [2.5, "push_up_bottom"],
                    [4.0, "push_up_top"],
                ],
            }
        }
    },
}


@pytest.fixture(scope="module")
def passing(tmp_path_factory):
    folder = mine(tmp_path_factory.mktemp("motion") / "mine", PASSING)
    out = folder.parent / "out"
    return bake.run(folder, out, log=lambda *_: None), out


@pickled
def test_a_new_pose_within_the_limits_passes(passing):
    results, out = passing
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    assert {r["name"] for r in results} >= {"range of motion", "deformation, lite", "see-through", "anchors and props"}
    baked = json.loads((out / "baked.json").read_text())
    schema = json.loads((ROOT / "schema" / "metadata.schema.json").read_text())
    for entry in baked["poses"].values():  # in the metadata's form of a pose
        jsonschema.validate(entry, {**schema["properties"]["poses"]["additionalProperties"], "$defs": schema["$defs"]})
    assert list(baked["poses"]) == ["reach", "low_hang"]
    pose.check(json.loads((out / "motion.json").read_text()), "motion.json")


@pickled
def test_a_pose_beyond_a_limit_fails_the_range_of_motion(tmp_path):
    folder = mine(tmp_path / "mine", {"far.json": {"poses": {"too_far": {"forearm_r": {"flexion": 155}}}}})
    with pytest.raises(SystemExit, match=r"check\(s\) failed"):
        bake.run(folder, tmp_path / "out", log=lambda *_: None)
    report = {r["name"]: r for r in json.loads((tmp_path / "out" / "report.json").read_text())}
    assert not report["range of motion"]["ok"]
    assert report["range of motion"]["detail"].startswith("pose too_far: forearm_r.flexion 155 outside -8..150")


@pickled
def test_a_clip_that_pins_hands_and_feet_is_placed(passing):
    results, out = passing
    clip = json.loads((out / "baked.json").read_text())["clips"][0]
    assert clip["name"] == "slow_push_up" and clip["frames"] == 121 and (out / clip["usdFile"]).exists()
    assert [h["time"] for h in clip["holds"]] == [0, 0.3]
    assert {a: h["kind"] for a, h in clip["holds"][1]["hold"].items()} == dict.fromkeys(
        ["flat_palm_r", "flat_palm_l", "ball_r", "ball_l"], "pin"
    )
    # the holds turn the figure down about its root and up again, and the pinned places stay where they were
    root = np.array(clip["rotations"]["root"])
    root /= np.linalg.norm(root, axis=1, keepdims=True)  # written to 6 decimals
    turned = np.degrees(2 * np.arccos(np.clip(np.abs(root @ root[0]), 0, 1)))
    assert turned.max() > 5 and turned[-1] < 0.1
    anchors_ = next(r for r in results if r["name"] == "anchors and props")
    assert anchors_["ok"] and anchors_["detail"].startswith("122 of 123 poses and frames held")  # all but `reach`


@pickled
def test_a_pose_built_on_an_example_by_base_resolves(passing):
    _, out = passing
    pose_ = json.loads((out / "motion.json").read_text())["poses"]["low_hang"]
    assert "base" not in pose_ and pose_["setup"] == "pullup_bar" and pose_["hold"] == {"palm": "bar"}
    assert pose_["forearm_r"] == {"flexion": 30} and pose_["middle_02_r"] == {"flexion": 95}  # the example's grip
    baked = json.loads((out / "baked.json").read_text())
    assert baked["poses"]["low_hang"]["hold"]["palm_r"]["kind"] == "line" and "pullup_bar" in baked["setups"]
