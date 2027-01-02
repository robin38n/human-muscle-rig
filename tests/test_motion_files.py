import json
import pickle
import re

import jsonschema
import numpy as np
import pytest
import yaml

from pipeline import bake, build, check_run, compact, examples, motionfile, placing, pose
from pipeline.checks import lengths
from pipeline.paths import BODIES, BUILD, DIST, RIG, ROOT, build_of, dist_of
from tests.baked import failed, judged, motion_of
from tests.shapes import armed_model, chain_skeleton


def test_the_repo_motion_files_are_in_the_public_format():
    data = motionfile.load(RIG / "motion", strict=True)
    assert data["poses"] and data["clips"] and data["setups"]
    his, hers = (motionfile.load(ROOT / "motion" / body, strict=True) for body in ("", "female"))
    assert hers["body"] == "female" and "body" not in his
    assert all(hers[k] and set(hers[k]) <= set(his[k]) for k in ("poses", "clips", "setups"))


def test_json_and_yaml_in_either_form_read_the_same(tmp_path):
    spec = {
        "poses": {"rest": {}, "bent": {"angles": {"j1": {"flexion": 40}}}},
        "clips": {"nod": {"keys": [{"time": 0, "pose": "rest"}, {"time": 1, "pose": "bent"}]}},
    }
    (tmp_path / "a.json").write_text(json.dumps(spec))
    (tmp_path / "b.yaml").write_text(
        "poses:\n  rest:\n  bent: {j1: {flexion: 40}}\nclips:\n  nod: {keys: [[0, rest], [1, bent]]}\n"
    )
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(spec))
    read = [motionfile.load(tmp_path / name, strict=True) for name in ("a.json", "b.yaml", "c.yaml")]
    assert read[0] == read[1] == read[2]
    both = pose.Motion(chain_skeleton(), tmp_path / "a.json")
    assert np.allclose(both.sample("nod")[1][-1, 1], pose.quat((1, 0, 0), 40))


@pytest.mark.parametrize(
    "text, where",
    [
        ('{"poses": {"a": {"angles": {"j1": {"flexion": "far"}}}}}', "poses/a/angles/j1/flexion"),
        ('{"poses": {"a": {"chains": {"all": {"flexion": 3}}}}}', "poses/a/chains/all/flexion"),
        ('{"poses": {"a": {"hold": {"palm": {"prop": "bar", "face": "inside"}}}}}', "poses/a/hold/palm"),
        ('{"poses": {"a": {"hold": {"palm": {"prop": "pin"}}}}}', "poses/a/hold/palm"),
        ('{"poses": {"a": {"lift": -0.1}}}', "poses/a/lift"),
        ('{"clips": {"c": {"keys": [{"time": 0, "pose": "a"}]}}}', "clips/c/keys"),
        ('{"clips": {"c": {"keys": [{"time": 0, "pose": "a"}, {"time": 1, "pose": "a", "pause": 1}]}}}', "keys/1"),
        ('{"moves": {}}', "moves"),
        ('{"poses": {"a": {"j1": {"flexion": 10}}}}', "poses/a"),
        ('{"poses": {"a": {"public": true}}}', "poses/a"),
        ('{"poses": {"a": {"hold": {"palm": "bar"}}}}', "poses/a/hold/palm"),
        ('{"clips": {"c": {"keys": [[0, "a"], [1, "a"]]}}}', "clips/c/keys/.*not of type 'object'"),
        ('{"clips": {"c": {"check_at": [1], "keys": [{"time": 0, "pose": "a"}, {"time": 1, "pose": "a"}]}}}', "c"),
        ('{"anchors": {"a": {"at": [0, 0, 0]}}}', "anchors/a"),
        ('{"anchors": {"a": {"joint": "j1", "within": 0.1}}}', "anchors/a"),
        ('{"poses": {"a": {"hold": {"palm": {"anchor": "knee", "prop": "floor"}}}}}', "poses/a/hold/palm"),
        ('{"poses": {"a": {"use": {"stretched": {"soleus": 1}}}}}', "poses/a/use"),
        ('{"poses": {"a": {"use": {"holds": {"soleus": 40}}}}}', "poses/a/use/holds/soleus"),
        ('{"clips": {"c": {"keys": [{"time": 0, "pose": "a"}, {"time": 1, "pose": "a"}], "effort": {"x": [5]}}}}', "c"),
    ],
)
def test_a_file_outside_the_format_is_refused_with_its_name(tmp_path, text, where):
    path = tmp_path / "mine.json"
    path.write_text(text)
    with pytest.raises(ValueError, match=f"mine.json: .*{where}"):
        motionfile.load(path, strict=True)


def test_the_short_form_turns_into_the_public_one_and_back():
    short = {
        "poses": {
            "deeper": {"public": True, "base": "bent", "all": {"flexion": [1, 2, 3], "rotation": 4}, "j1": {"x": 2}},
            "held": {
                "hold": {"palm": "bar", "heel": "floor", "ball": "pin", "back": {"prop": "wall", "face": "front"}}
            },
        },
        "clips": {
            "c": {"check_at": [0.5], "keys": [[0, "held", {}], [1, "deeper", {"pass": True, "hold": {"ball": "pin"}}]]}
        },
    }
    public = {
        "poses": {
            "deeper": {"base": "bent", "chains": {"all": {"flexion": [1, 2, 3]}},
                       "angles": {"all": {"rotation": 4}, "j1": {"x": 2}}},
            "held": {"hold": {"palm": {"prop": "bar"}, "heel": {"prop": "floor"}, "ball": {"pin": True},
                              "back": {"prop": "wall", "face": "front"}}},
        },
        "clips": {"c": {"checkAt": [0.5], "keys": [
            {"time": 0, "pose": "held"},
            {"time": 1, "pose": "deeper", "pass": True, "hold": {"ball": {"pin": True}}},
        ]}},
    }  # fmt: skip
    assert motionfile.public_form(short) == public and motionfile.public_form(public) == public
    back = motionfile.short_form(public)
    assert back["clips"] == short["clips"] and motionfile.short_form(back) == back
    assert back["poses"]["deeper"] == {"base": "bent", "all": {"flexion": [1, 2, 3], "rotation": 4}, "j1": {"x": 2}}
    assert back["poses"]["held"]["hold"] == {**public["poses"]["held"]["hold"], "ball": "pin"}
    with pytest.raises(ValueError, match="pose p: all.flexion is given twice"):
        motionfile.short_form(
            {"poses": {"p": {"angles": {"all": {"flexion": 1}}, "chains": {"all": {"flexion": [1, 2, 3]}}}}}
        )


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize(
    "first, then", [("j1: {%s: 1}", "angles: {j1: {y: 2}}"), ("angles: {j1: {%s: 1}}", "j1: {y: 2}")]
)
def test_a_joint_given_in_both_forms_keeps_all_its_rotations_and_none_may_be_given_twice(tmp_path, strict, first, then):
    path = tmp_path / "mine.yaml"
    path.write_text(f"poses: {{up: {{{first % 'x'}, {then}}}}}")
    assert motionfile.load(path, strict)["poses"]["up"] == {"j1": {"x": 1, "y": 2}}
    (tmp_path / "twice.yaml").write_text(f"poses: {{up: {{{first % 'y'}, {then}}}}}")
    with pytest.raises(ValueError, match="pose up: j1.y is given twice"):
        motionfile.load(tmp_path / "twice.yaml", strict)


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("suffix", ["json", "yaml"])
@pytest.mark.parametrize("text", ["[{}]", "[]", "0", "false", '{"poses": []}', '{"clips": 0}'])
def test_a_file_that_is_no_object_of_sections_is_refused_with_its_name(tmp_path, strict, suffix, text):
    (tmp_path / f"a.{suffix}").write_text(text)
    with pytest.raises(ValueError, match=rf"^a\.{suffix}: .*(not an object|not of type 'object')"):
        motionfile.load(tmp_path / f"a.{suffix}", strict)


def test_only_what_a_yaml_file_leaves_unwritten_is_empty(tmp_path):
    (tmp_path / "a.yaml").write_text("poses:\n  up:\nclips:\n")
    (tmp_path / "b.yaml").write_text("")
    empty = {section: {} for section in motionfile.SECTIONS}
    assert motionfile.load(tmp_path / "a.yaml", strict=True) == {**empty, "poses": {"up": {}}}
    assert motionfile.load(tmp_path / "b.yaml", strict=True) == empty
    for name, text in (
        ("c.json", "null"),
        ("d.json", '{"clips": null}'),
        ("e.json", '{"poses": {"up": null}}'),
        ("f.json", '{"poses": {"up": false}}'),
        ("g.yaml", "poses: {up: false}"),
    ):
        (tmp_path / name).write_text(text)
        with pytest.raises(ValueError, match=f"^{name}: .*not of type 'object'"):
            motionfile.load(tmp_path / name, strict=True)


def test_a_file_adds_places_of_its_own_beside_the_rigs_and_hang_may_be_unset(tmp_path):
    from pipeline import anchors

    m = armed_model()
    path = tmp_path / "mine.yaml"
    path.write_text(
        "anchors:\n  knuckle: {joint: forearm, at: [-0.03, -0.3, 0.0], facing: [0, -1, 0], region: [forearm]}\n"
        "poses:\n  on_knuckles: {hold: {knuckle: floor}}\n  hung: {hang: [arm]}\n  unhung: {base: hung, hang: []}\n"
    )
    data = motionfile.load(path, strict=True)
    assert data["anchors"]["knuckle"]["joint"] == "forearm"
    rig = {"body": anchors.Anchor("body", region=tuple(range(len(m.skeleton.names))))}
    motion = pose.Motion(m.skeleton, path, body=pose.Body(m), anchors=rig)
    assert motion.anchors["knuckle_l"].offset == (0.03, -0.3, 0.0) and motion.anchors["knuckle_l"].facing == (0, -1, 0)
    q, root = placing.place_pose(m, motion, "on_knuckles")
    tip = motion.anchors["knuckle_r"].at(m.skeleton, m.layers, pose.world_matrices(m.skeleton, q, root))
    assert abs(tip[1]) < 1e-9
    assert motion.poses["unhung"]["hang"] == []
    path.write_text("anchors:\n  body: {region: [trunk]}\n")
    with pytest.raises(ValueError, match="anchor 'body' is the rig's"):
        pose.Motion(m.skeleton, path, anchors=rig)


@pytest.mark.parametrize("name, text", [("a.yaml", "poses:\n  up: {j1: {flexion: 20}\n"), ("a.json", '{"poses": {')])
def test_a_typing_mistake_stops_the_bake_with_the_file_and_the_line(tmp_path, name, text):
    (tmp_path / name).write_text(text)
    with pytest.raises(SystemExit, match=rf"(?s)^{re.escape(name)}: .*line \d"):
        bake.solve(tmp_path / name, tmp_path / "out")


@pytest.mark.parametrize(
    "name, text",
    [("a.yaml", "poses:\n  up: {}\n  up: {}\n"), ("a.json", '{"poses": {"up": {}, "up": {}}}')],
)
def test_a_name_given_twice_in_one_file_is_refused(tmp_path, name, text):
    (tmp_path / name).write_text(text)
    with pytest.raises(ValueError, match=f"^{re.escape(name)}: 'up' is given twice"):
        motionfile.load(tmp_path / name)


def test_a_yaml_entry_merged_into_another_may_be_replaced_there(tmp_path):
    (tmp_path / "a.yaml").write_text("poses:\n  up: &up {j1: {x: 1}, lift: 1}\n  higher: {<<: *up, lift: 2}\n")
    assert motionfile.load(tmp_path / "a.yaml")["poses"]["higher"] == {"j1": {"x": 1}, "lift": 2}


def test_an_unknown_joint_is_named_with_its_pose(tmp_path):
    path = tmp_path / "mine.json"
    path.write_text('{"poses": {"typo": {"angles": {"j7": {"flexion": 10}}}}}')
    with pytest.raises(ValueError, match="pose typo: no joint or chain called 'j7'"):
        pose.Motion(chain_skeleton(), path).local("typo")


def test_what_fits_on_a_line_stands_on_one_and_so_do_whole_numbers():
    def one(value):
        return json.dumps(value, ensure_ascii=False)

    def laid_out(value, width, depth=0, prefix=0):
        whole = isinstance(value, list) and all(type(v) is int for v in value)
        if not isinstance(value, (dict, list)) or whole or depth + prefix + len(one(value)) <= width:
            return one(value)
        pad, is_dict = " " * (depth + 1), isinstance(value, dict)
        entries = value.items() if is_dict else ((None, v) for v in value)
        items = [
            pad + (f"{one(k)}: " if is_dict else "") + laid_out(v, width, depth + 1, len(one(k)) + 2 if is_dict else 0)
            for k, v in entries
        ]
        return f"{'{' if is_dict else '['}\n" + ",\n".join(items) + f"\n{' ' * depth}{'}' if is_dict else ']'}"

    rng = np.random.default_rng(6)

    def made(depth):
        kind = rng.integers(0, 3 if depth else 1)
        if kind == 0:
            return [None, True, 0.1, 12, 'ä"' * int(rng.integers(0, 30))][rng.integers(0, 5)]
        if kind == 1 and rng.integers(0, 3) == 0:
            shape = [int(rng.choice([1, 3, 4, 40])), int(rng.choice([1, 4, 30]))][int(rng.integers(0, 2)) :]
            return (rng.normal(size=shape) * 10.0 ** rng.integers(-7, 7)).round(int(rng.integers(0, 9))).tolist()
        values = [made(depth - 1) for _ in range(rng.choice([0, 1, 3, 12]))]
        return values if kind == 1 else {f"k{i}é": value for i, value in enumerate(values)}

    for width in (12, 40, 100):
        for _ in range(60):
            value = made(4)
            assert examples.dumps(value, width) == laid_out(value, width) + "\n"
        for array in (rng.normal(size=90).round(3), rng.integers(0, 9, 90), np.ones(2), np.zeros(0)):
            value, listed = {"a": array, "b": {"c": array}}, {"a": array.tolist(), "b": {"c": array.tolist()}}
            assert examples.dumps(value, width) == laid_out(listed, width) + "\n"


def test_a_later_path_replaces_a_name(tmp_path):
    (tmp_path / "base.yaml").write_text(
        "poses:\n  bent: {j1: {flexion: 40}}\n  deeper: {base: bent, j2: {flexion: 10}}\n"
    )
    (tmp_path / "mine.json").write_text('{"poses": {"bent": {"angles": {"j1": {"flexion": 20}}}}}')
    m = pose.Motion(chain_skeleton(), [tmp_path / "base.yaml", tmp_path / "mine.json"])
    assert np.allclose(m.local("deeper")[0][1], pose.quat((1, 0, 0), 20))


def test_entries_replaced_are_solved_anew_and_the_motion_they_came_from_keeps_its_own(tmp_path):
    path = tmp_path / "motion.yaml"
    path.write_text("poses: {rest: {}, bent: {j1: {flexion: 40}}}\nclips: {nod: {keys: [[0, rest], [1, bent]]}}\n")
    motion = pose.Motion(chain_skeleton(), path)
    before = motion.sample("nod")[1][-1, 1]
    deeper = motion.replaced({"bent": {"j1": {"flexion": 60}}})
    assert np.allclose(deeper.sample("nod")[1][-1, 1], pose.quat((1, 0, 0), 60))
    assert np.allclose(motion.sample("nod")[1][-1, 1], before) and np.allclose(before, pose.quat((1, 0, 0), 40))
    assert deeper.written["bent"] == {"j1": {"flexion": 60}} and motion.written["bent"] == {"j1": {"flexion": 40}}
    assert list(motion.only(["rest"]).poses) == ["rest"] and list(motion.only(clips=["nod"]).poses) == ["rest", "bent"]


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
    sk = chain_skeleton()
    path = tmp_path / "motion.yaml"
    path.write_text(
        "poses:\n  bent: {j1: {flexion: 40}}\n"
        "  deeper: {base: bent, public: true, lift: 0.1, all: {flexion: [1, 2, 3]}}\n"
    )
    m = pose.Motion(sk, path)
    out = m.resolved("deeper")
    assert out == {"public": True, "lift": 0.1, "j0": {"flexion": 1}, "j1": {"flexion": 42}, "j2": {"flexion": 3}}
    (tmp_path / "out.json").write_text(json.dumps(motionfile.public_form({"poses": {"deeper": out}})))
    assert np.allclose(pose.Motion(sk, tmp_path / "out.json").local("deeper")[0], m.local("deeper")[0])


def test_a_hanging_arm_resolves_into_the_angles_the_pipeline_found(tmp_path):
    m = armed_model()
    path = tmp_path / "motion.yaml"
    path.write_text("poses: {stand: {hang: [arm]}}\n")
    motion = pose.Motion(m.skeleton, path, body=pose.Body(m, step=1))
    out = motion.resolved("stand")
    assert "hang" not in out and out["arm_r"]["abduction"] > 5
    (tmp_path / "out.json").write_text(json.dumps(motionfile.public_form({"poses": {"stand": out}})))
    again = pose.Motion(m.skeleton, tmp_path / "out.json").local("stand")[0]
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


built = pytest.mark.skipif(not (DIST / build.info()["files"]["motion"]).exists(), reason="build the model first")


@built
def test_the_examples_ship_beside_the_metadata_in_the_format():
    meta = json.loads((DIST / "human-muscle-rig.json").read_text())
    data = json.loads((DIST / meta["files"]["motion"]).read_text())
    motionfile.check(data, meta["files"]["motion"])
    assert set(meta["poses"]) <= set(data["poses"]) and set(data["clips"]) == {c["name"] for c in meta["clips"]}
    assert all(not {"base", "hang", "chains"} & set(spec) for spec in data["poses"].values())


@built
def test_the_build_bakes_the_examples_as_pipeline_motion_does_for_the_swift_check():
    meta = json.loads((DIST / "human-muscle-rig.json").read_text())
    baked = json.loads((BUILD / "verify" / "baked.json").read_text())
    shipped = json.loads((DIST / meta["files"]["motion"]).read_text())
    assert set(baked["poses"]) == set(shipped["poses"]) and set(baked["setups"]) == set(shipped["setups"])
    assert all(baked["poses"][name] == {k: v for k, v in p.items() if k != "use"} for name, p in meta["poses"].items())
    for clip, frames in zip(meta["clips"], baked["clips"], strict=True):
        assert {k: v for k, v in frames.items() if k not in ("rotations", "rootTranslation")} == {
            k: v for k, v in clip.items() if k not in ("usdStart", "usdEnd", "use")
        }
        assert len(frames["rootTranslation"]) == clip["frames"]
        assert all(len(q) == clip["frames"] for q in frames["rotations"].values())


AGAIN = "bake them again: `node tools/bake-motion.mjs`"
BESIDE_REACH = ("pelvis", "spine_01", "spine_03", "neck_01", "head", "thigh_l", "shin_l", "foot_l")


def moves(body):
    folder = ROOT / "motion" / ("" if body == BODIES[0] else body)
    return folder, sorted(folder.glob("*.json"))


RELEASED = ROOT / "motion" / "released"


@pytest.mark.parametrize("folder", [ROOT / "motion", *([RELEASED] if RELEASED.exists() else [])], ids=lambda f: f.name)
@pytest.mark.parametrize("body", BODIES)
def test_every_clip_of_the_moves_has_its_frames_beside_it_and_the_folder_its_skeleton(folder, body):
    folder = folder / ("" if body == BODIES[0] else body)
    assert re.fullmatch(r"[0-9a-f]{64}\n", (folder / "skeleton.sha256").read_text())
    clips = {f.stem: set(json.loads(f.read_text(encoding="utf-8"))["clips"]) for f in folder.glob("*.json")}
    frames = {f.stem: {p.name.removesuffix(".json.deflate") for p in f.iterdir()} for f in folder.iterdir()
              if f.is_dir() and f.name not in (*BODIES, RELEASED.name)}  # fmt: skip
    assert clips and frames == clips


@pytest.mark.skipif(not RELEASED.exists(), reason="the moves are made for the released model")
def test_every_move_is_there_for_the_released_model_too():
    def names(path):
        data = json.loads(path.read_text(encoding="utf-8"))
        return {*data["clips"], *(name for name, spec in data["poses"].items() if not spec.get("step"))}

    for path in sorted((ROOT / "motion").glob("*.json")):
        assert names(path) <= names(RELEASED / path.name), path.name


@pytest.mark.parametrize("body", BODIES)
def test_the_frames_of_the_moves_were_baked_on_the_skeleton_that_is_built(body):
    (path,) = [*dist_of(body).glob("*.build.json")] or pytest.skip(f"build the {body} body first")
    baked_on = (moves(body)[0] / "skeleton.sha256").read_text().strip()
    assert baked_on == json.loads(path.read_text())["skeletonSha256"], AGAIN


@pytest.mark.parametrize("body", BODIES)
def test_the_frames_of_the_moves_are_those_of_their_keys(body):
    path = build_of(body) / "model.pkl"
    if not path.exists():
        pytest.skip(f"build the {body} body first")
    sk = pickle.loads(path.read_bytes()).skeleton
    folder, files = moves(body)
    for file in files:
        motion = pose.Motion(sk, [motionfile.examples(body), file])
        for name, clip in motionfile.load(file)["clips"].items():
            frames = compact.unpack((folder / file.stem / f"{name}.json.deflate").read_bytes())
            _, sampled, _ = motion.sample(name)
            assert frames["frames"] == len(sampled), f"{name}: {AGAIN}"
            reaches = any(options.get("reach") or motion.poses[at].get("reach") for _, at, options in clip["keys"])
            for joint in BESIDE_REACH if reaches else sk.names[1:]:
                baked = np.array(frames["rotations"].get(joint, [pose.IDENTITY] * len(sampled)))
                own = sampled[:, sk.index(joint)]
                off = np.minimum(np.abs(baked - own).max(axis=1), np.abs(baked + own).max(axis=1))
                assert off.max() < 1e-5, f"{name}, {joint}: {AGAIN}"


def test_the_examples_bake_as_the_repo_poses_and_clips_do(m, tmp_path):
    repo = pose.Motion.of(m)
    (tmp_path / "motion.json").write_text(examples.dumps(examples.examples(repo)))
    shipped = pose.Motion(m.skeleton, tmp_path / "motion.json")
    for name in shipped.poses:
        alike = np.abs(np.sum(shipped.local(name)[0] * repo.local(name)[0], axis=1)).min()
        assert alike > 1 - 1e-10, name
    for name in shipped.clips:
        assert np.allclose(shipped.sample(name)[1], repo.sample(name)[1], atol=1e-5), name


def mine(folder, files):
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (folder / name).write_text(json.dumps(data))
    return folder


OWN = {
    "anchors": {
        "hip_point": {
            "joint": "pelvis",
            "at": [-0.09, 0.05, 0.12],
            "facing": [0, 0, 1],
            "region": ["pelvis"],
            "within": 0.03,
        }
    },
    "poses": {
        "hand_on_hip": {
            "base": "stand",
            "hold": {"heel": {"prop": "floor"}, "ball": {"prop": "floor"}, "flat_palm": {"anchor": "hip_point"}},
        }
    },
}


def test_the_command_bakes_a_files_own_places_and_fails_a_hand_held_on_one_it_does_not_reach(models, tmp_path):
    folder = mine(tmp_path / "mine", {"own.json": OWN})
    _, results = judged(folder, tmp_path / "out")
    assert failed(results) == ["anchors and props"], results
    assert re.search(r"flat_palm_(r|l) off hip_point_\1 by", results["anchors and props"]["detail"])
    baked = json.loads((tmp_path / "out" / "baked.json").read_text())
    place = {"joint": "pelvis", "offset": [0.09, 0.05, 0.12], "region": ["pelvis"], "within": 0.03, "facing": [0, 0, 1]}
    assert baked["anchors"]["hip_point_l"] == place
    assert baked["poses"]["hand_on_hip"]["hold"]["flat_palm_l"] == {"kind": "body", "anchor": "hip_point_l"}
    resolved = json.loads((tmp_path / "out" / "motion.json").read_text())
    assert resolved["anchors"] == OWN["anchors"]
    motionfile.check(resolved, "motion.json")


PINNED = {"flat_palm": {"pin": True}, "ball": {"pin": True}}
PASSING = {
    "poses.json": {
        "poses": {
            "reach": {
                "angles": {"upper_arm_r": {"flexion": 120}, "forearm_r": {"flexion": 20}, "spine": {"rotation": 3}}
            },
            "low_hang": {"base": "chin_up_hang", "angles": {"forearm": {"flexion": 30}, "root": {"flexion": 2}}},
        }
    },
    "clips.json": {
        "clips": {
            "slow_push_up": {
                "loop": True,
                "keys": [
                    {"time": 0, "pose": "plank"},
                    {"time": 0.3, "pose": "push_up_top", "hold": PINNED, "reach": ["upper_arm"]},
                    {"time": 2.5, "pose": "push_up_bottom"},
                    {"time": 4.0, "pose": "push_up_top"},
                ],
            }
        }
    },
}


@pytest.fixture(scope="module")
def passing(models, tmp_path_factory):
    folder = mine(tmp_path_factory.mktemp("motion") / "mine", PASSING)
    out = folder.parent / "out"
    return bake.run(folder, out, log=lambda *_: None), out


def test_a_new_pose_within_the_limits_passes(passing):
    results, out = passing
    assert all(r["ok"] for r in results), [r for r in results if not r["ok"]]
    assert {r["name"] for r in results} >= {
        "range of motion",
        "deformation",
        "see-through",
        "anchors and props",
        "grip on a bar",
        "stance",
        "balance",
        "stretch",
    }
    baked = json.loads((out / "baked.json").read_text())
    schema = json.loads((ROOT / "schema" / "metadata.schema.json").read_text())
    for entry in baked["poses"].values():
        jsonschema.validate(entry, {**schema["properties"]["poses"]["additionalProperties"], "$defs": schema["$defs"]})
    assert list(baked["poses"]) == ["reach", "low_hang"]
    motionfile.check(json.loads((out / "motion.json").read_text()), "motion.json")


def test_an_error_in_a_check_fails_the_command_there_after_those_before_it(models, tmp_path, monkeypatch):
    def broken(*_):
        raise RuntimeError("the rays broke")

    monkeypatch.setattr(check_run, "rays_from_outside", broken)
    reach = {"poses": {"reach": {"angles": {"upper_arm_r": {"flexion": 120}}}}}
    folder, lines = mine(tmp_path / "mine", {"reach.json": reach}), []
    with pytest.raises(RuntimeError, match="the rays broke"):
        bake.run(folder, tmp_path / "out", log=lines.append)
    judged = [line[6:37].strip() for line in lines if line[:4] in ("PASS", "FAIL")]
    assert judged == ["range of motion", "deformation", "structures stay apart", "broad muscles lie close",
                      "limbs out of the trunk", "anchors and props", "grip on a bar", "bands", "stance",
                      "balance"]  # fmt: skip


def test_the_stretch_of_the_new_poses_and_clips_is_judged_by_the_builds_bounds(passing):
    results, _ = passing
    stretch = next(r for r in results if r["name"] == "stretch")
    assert stretch["ok"] and stretch["detail"].startswith("2 poses, 121 clip frames, 218 paths; ratios ")
    assert "at ease" not in stretch["detail"] and "sweeps" not in stretch["detail"]


def test_poses_past_a_limit_and_past_the_bounds_of_the_stretch_fail_by_name(models, tmp_path, monkeypatch):
    monkeypatch.setattr(lengths, "STRETCH_BOUNDS", (0.25, 1.5))
    arm = {
        "upper_arm": {"horizontal": -45, "flexion": 80, "abduction": 170, "rotation": 30},
        "scapula": {"protraction": -20, "upward": 20},
    }
    far = {"too_far": {"angles": {"forearm_r": {"flexion": 155}}}, "overhead": {"angles": arm}}
    folder = mine(tmp_path / "mine", {"far.json": {"poses": far}})
    _, report = judged(folder, tmp_path / "out")
    detail = report["range of motion"]["detail"]
    assert not report["range of motion"]["ok"] and "past its end by arm_turn" in detail
    assert detail.startswith("pose too_far: forearm_r.flexion 155 outside -22..138")
    assert not report["stretch"]["ok"]
    assert re.match(r"\w+ in pose overhead 1\.[5-9]\d outside \(0\.25, 1\.5\);", report["stretch"]["detail"])


def test_the_command_takes_the_stretch_paths_from_the_model_as_the_build_writes_them_to_the_metadata(m):
    from pipeline import stretch

    structures = json.loads((DIST / "human-muscle-rig.json").read_text())["structures"]
    listed = {s["id"]: s["attachments"] for s in structures if "attachments" in s}
    assert stretch.describe(m.skeleton, stretch.model_paths(m)) == listed


def test_a_clip_that_pins_hands_and_feet_is_placed(passing):
    results, out = passing
    clip = json.loads((out / "baked.json").read_text())["clips"][0]
    assert clip["name"] == "slow_push_up" and clip["frames"] == 121 and (out / clip["usdFile"]).exists()
    assert compact.unpack((out / clip["dataFile"]).read_bytes())["frames"] == 121
    assert [h["time"] for h in clip["holds"]] == [0, 0.3]
    assert {a: h["kind"] for a, h in clip["holds"][1]["hold"].items()} == dict.fromkeys(
        ["flat_palm_r", "flat_palm_l", "ball_r", "ball_l"], "pin"
    )
    root = np.array(clip["rotations"]["root"])
    root /= np.linalg.norm(root, axis=1, keepdims=True)
    turned = np.degrees(2 * np.arccos(np.clip(np.abs(root @ root[0]), 0, 1)))
    assert turned.max() > 5 and turned[-1] < 0.1
    anchors_ = next(r for r in results if r["name"] == "anchors and props")
    assert anchors_["ok"] and anchors_["detail"].startswith("122 of 123 poses and frames held")


def test_a_pose_built_on_an_example_by_base_resolves(passing):
    _, out = passing
    pose_ = json.loads((out / "motion.json").read_text())["poses"]["low_hang"]
    assert "base" not in pose_ and pose_["setup"] == "pullup_bar" and pose_["hold"] == {"palm": {"prop": "bar"}}
    angles = pose_["angles"]
    assert angles["forearm_r"] == {"flexion": 30} and angles["middle_02_r"] == {"flexion": 79}
    baked = json.loads((out / "baked.json").read_text())
    assert baked["poses"]["low_hang"]["hold"]["palm_r"]["kind"] == "line" and "pullup_bar" in baked["setups"]


BASE_RULE = ROOT / "tests" / "data" / "base-rule.motion.json"


def test_a_base_is_the_example_as_written_and_the_viewer_gives_the_same_angles(m):
    mine = motion_of(m, BASE_RULE)
    expected = json.loads(BASE_RULE.with_name("base-rule.angles.json").read_text())
    for name, joints in expected.items():
        got = {joint: angles for joint, angles in mine.resolved(name).items() if joint in m.skeleton.names}
        assert got.keys() == joints.keys(), name
        hung = {f"{limb}{side}" for limb in mine.poses[name].get("hang", ()) for side in ("_r", "_l")}
        for joint, angles in joints.items():
            assert got[joint] == pytest.approx(angles, abs=2.5 if joint in hung else 1e-3), f"{name}: {joint}"
    assert expected["stand_bent"]["forearm_r"] == {"flexion": 30}
    assert expected["stand_right"]["forearm_r"] == {"flexion": 38}
    assert expected["stand_right"]["forearm_l"] == {"flexion": 8}
    assert "upper_arm_r" not in {j for j, a in expected["stand_loose"].items() if a.get("abduction")}
