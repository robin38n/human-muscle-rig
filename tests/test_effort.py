"""The muscles in use that motion files name, and how hard they work over a clip (pipeline/effort.py, ADR 11)."""

import json
from types import SimpleNamespace

import pytest
import yaml

from pipeline import effort, examples, metadata, motionfile, pose
from pipeline.paths import DIST, RIG, ROOT
from tests.shapes import chain_skeleton

MUSCLES = [
    SimpleNamespace(id=f"{sid}{side}", structure=SimpleNamespace(id=sid, layer=layer))
    for sid, layer in (("soleus", "muscles"), ("hand_muscles", "shell"), ("tibia", "bones"))
    for side in effort.SIDES
]
KEYS = [{"time": 0, "pose": "low"}, {"time": 1, "pose": "high"}]
FILE = {
    "poses": {
        "low": {"use": {"drives": {"soleus": 0.8}, "holds": {"hand_muscles_l": 0.2}}},
        "high": {"base": "low", "angles": {"j1": {"flexion": 40}}},
        "let_go": {"use": {}},
    },
    "clips": {"rise": {"keys": KEYS, "use": {"drives": {"soleus": 0.8}}, "effort": {"soleus_r": [10, 80, 40]}}},
}


def loaded(tmp_path, change=lambda data: None):
    data = json.loads(json.dumps(FILE))
    change(data)
    path = tmp_path / "mine.json"
    path.write_text(json.dumps(data))
    return motionfile.load(path, strict=True)


def test_the_muscles_in_use_go_through_the_pipeline_as_the_file_has_them(tmp_path):
    data = loaded(tmp_path)
    effort.check(data, MUSCLES)
    motion = pose.Motion(chain_skeleton(), data)
    out = examples.examples(motion, list(FILE["poses"]), list(FILE["clips"]))
    assert out["clips"]["rise"] == FILE["clips"]["rise"]
    assert out["poses"]["low"]["use"] == FILE["poses"]["low"]["use"] and out["poses"]["let_go"]["use"] == {}
    assert "use" not in out["poses"]["high"]  # its own, not its base's
    assert out["poses"]["high"]["angles"] == {"j1": {"flexion": 40}}


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d: d["poses"]["low"]["use"].update(assists={"calf": 1}), "pose low: use: 'calf' is no muscle"),
        (lambda d: d["poses"]["low"]["use"].update(assists={"tibia": 1}), "pose low: use: 'tibia' is no muscle"),
        (
            lambda d: d["poses"]["low"]["use"].update(assists={"soleus_l": 1}),
            "pose low: use: 'soleus_l' is there twice",
        ),
        (
            lambda d: d["clips"]["rise"]["effort"].update(hand_muscles=[1, 2]),
            "clip rise: effort: 'hand_muscles' is not",
        ),
    ],
)
def test_a_muscle_that_cannot_be_meant_is_refused(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        effort.check(loaded(tmp_path, change), MUSCLES)


def test_both_sides_with_the_same_value_stand_under_one_name():
    assert effort.twins({"a_r": 1, "a_l": 1, "b_r": 1, "b_l": 2, "c_l": 3, "d": 4}) == {
        "a": 1, "b_r": 1, "b_l": 2, "c_l": 3, "d": 4,
    }  # fmt: skip


def example(tmp_path, courses, duration=0.2):
    path = tmp_path / "effort.yaml"
    path.write_text(yaml.safe_dump({"rate": 10, "clips": {"rise": courses}}))
    use = {"drives": {"soleus_r": 0.8, "soleus_l": 0.8}, "holds": {"hand_muscles_l": 0.5}}
    return effort.example({"name": "rise", "duration": duration, "use": use}, path)


def test_an_example_works_as_hard_as_its_intensity_at_its_hardest(tmp_path):
    found = example(tmp_path, {"soleus": [0, 50, 100], "hand_muscles_l": [100, 30, 0]})
    assert found["use"] == {"drives": {"soleus": 0.8}, "holds": {"hand_muscles_l": 0.5}}
    assert found["effort"] == {"soleus": [0, 40, 80], "hand_muscles_l": [50, 15, 0]}
    assert effort.example({"name": "fall"}, tmp_path / "effort.yaml") == {}


def test_an_example_whose_clip_or_muscles_changed_is_refused(tmp_path):
    with pytest.raises(ValueError, match="rise: soleus_r has 3 steps, the clip as it is now 5"):
        example(tmp_path, {"soleus": [0, 50, 100]}, duration=0.4)
    with pytest.raises(ValueError, match="rise: hand_muscles_l is in use and not there"):
        example(tmp_path, {"soleus": [0, 50, 100]})


# ---- the examples and the moves of motion/


def test_every_clip_with_effort_reaches_its_hardest_moments():
    spec = yaml.safe_load((RIG / "effort.yaml").read_text(encoding="utf-8"))
    assert set(spec["clips"]) == set(yaml.safe_load((RIG / "usage.yaml").read_text(encoding="utf-8"))["clips"])
    for name, courses in spec["clips"].items():
        for muscle, course in courses.items():
            assert max(course) == 100 and min(course) >= 0, f"{name}: {muscle}"


@pytest.mark.parametrize("body", ["", "female"])
def test_the_moves_say_how_hard_their_muscles_work(body):
    ids = {s["id"] for s in json.loads(META.read_text())["structures"]} if META.exists() else None
    for path in sorted((ROOT / "motion" / body).glob("*.json")):
        for name, clip in json.loads(path.read_text(encoding="utf-8"))["clips"].items():
            use = {muscle: t for muscles in clip.get("use", {}).values() for muscle, t in muscles.items()}
            assert set(clip.get("effort", {})) == set(use), name
            for muscle, course in clip.get("effort", {}).items():
                assert max(course) == pytest.approx(100 * use[muscle]), f"{name}: {muscle}"
                assert len(course) == pytest.approx(10 * clip["keys"][-1]["time"] + 1, abs=1), f"{name}: {muscle}"
                assert ids is None or effort.sides(muscle, ids), f"{name}: {muscle}"


META = DIST / "human-muscle-rig.json"


@pytest.mark.skipif(not META.exists(), reason="build the model first")
def test_the_examples_ship_with_their_effort():
    meta = json.loads(META.read_text())
    shipped = json.loads((DIST / meta["files"]["motion"]).read_text())["clips"]
    for clip in meta["clips"]:
        assert ("effort" in shipped[clip["name"]]) == ("use" in clip), clip["name"]
        found = effort.example(clip) if "use" in clip else {}
        assert found == {k: shipped[clip["name"]][k] for k in found}
        assert metadata.ROLES[0] in found.get("use", {metadata.ROLES[0]: {}})
