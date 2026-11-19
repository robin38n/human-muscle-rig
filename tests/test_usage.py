"""What the example poses and clips use (rig/usage.yaml, DESIGN 11), its intensity, and how a shot paints it."""

import json
from types import SimpleNamespace

import pytest
import yaml

from pipeline import fixtures, metadata, stretch
from pipeline.paths import DIST, RIG

META = DIST / "human-muscle-rig.json"


def inst(sid, group, side="r", layer="muscles"):
    return SimpleNamespace(id=f"{sid}_{side}", side=side, structure=SimpleNamespace(id=sid, group=group, layer=layer))


INSTANCES = [
    inst(sid, group, side)
    for sid, group in (("vastus_lateralis", "quads"), ("rectus_femoris", "quads"), ("tensor_fasciae_latae", "x"))
    for side in "rl"
] + [inst("femur", "leg", "r", "bones")]
MOTION = SimpleNamespace(public=["lunge", "plank"], clips={"squat": {}})


def usage(tmp_path, entries, kind="poses"):
    path = tmp_path / "usage.yaml"
    path.write_text(yaml.safe_dump({"derived": {"drives": 0.8, "assists": 0.5, "holds": 0.3}, kind: entries}))
    return metadata.usage(INSTANCES, MOTION, path)


def test_names_stand_for_groups_structures_and_one_side(tmp_path):
    poses, clips = usage(tmp_path, {"lunge": {"drives": ["quads_r"], "assists": {"tensor_fasciae_latae": 0.65}}})
    assert poses["lunge"] == {
        "drives": {"vastus_lateralis_r": 0.8, "rectus_femoris_r": 0.8},
        "assists": {"tensor_fasciae_latae_r": 0.65, "tensor_fasciae_latae_l": 0.65},  # catalog order, both sides
    }
    assert clips == {}
    # `also` of a group: rectus femoris and tensor fasciae latae count as hip flexors
    poses, _ = usage(tmp_path, {"lunge": {"holds": ["hip_flexors_l"]}})
    assert poses["lunge"] == {"holds": {"rectus_femoris_l": 0.3, "tensor_fasciae_latae_l": 0.3}}


def test_a_bound_scales_the_derived_intensities_but_not_the_given_ones(tmp_path):
    entry = {"bound": 0.45, "drives": ["vastus_lateralis"], "assists": ["rectus_femoris"]}
    poses, _ = usage(tmp_path, {"plank": {**entry, "holds": {"tensor_fasciae_latae": 0.15}}})
    use = poses["plank"]
    assert use["drives"]["vastus_lateralis_r"] == 0.45
    assert use["assists"]["rectus_femoris_l"] == 0.28
    assert use["holds"]["tensor_fasciae_latae_r"] == 0.15


@pytest.mark.parametrize(
    "entries, kind, message",
    [
        ({"jump": {"drives": ["quads"]}}, "poses", "not a shipped pose"),
        ({"lunge": {"drives": ["quads"]}}, "clips", "not a shipped clip"),
        ({"lunge": {"drives": ["calves"]}}, "poses", "is no structure or group"),
        ({"lunge": {"drives": ["quads"], "holds": ["rectus_femoris_r"]}}, "poses", "two roles"),
        ({"lunge": {"drives": {"quads": 1.2}}}, "poses", "not within 0-1"),
        ({"lunge": {"drives": ["femur"]}}, "poses", "not a muscle"),
        ({"lunge": {"stretched": ["quads"]}}, "poses", "unknown keys"),
    ],
)
def test_a_mistake_in_the_file_is_refused(tmp_path, entries, kind, message):
    with pytest.raises(ValueError, match=message):
        usage(tmp_path, entries, kind)


def test_the_intensity_of_a_stretch_runs_from_the_threshold_to_full():
    assert stretch.intensity(stretch.STRETCHED - 0.001) is None
    assert stretch.intensity(stretch.STRETCHED) == 0
    assert stretch.intensity((stretch.STRETCHED + stretch.FULL) / 2) == pytest.approx(0.5)
    assert stretch.intensity(stretch.FULL) == stretch.intensity(1.6) == 1


# ---- the colours a shot paints

RAMPS = yaml.safe_load(open(RIG / "shots.yaml", encoding="utf-8"))["role_colors"]


def test_a_role_runs_from_its_light_colour_to_its_full_one():
    assert fixtures.role_color(RAMPS, "drives", 1) == tuple(RAMPS["drives"]["full"])
    assert fixtures.role_color(RAMPS, "holds", 0) == tuple(RAMPS["holds"]["light"])
    assert fixtures.role_color({"r": {"light": [0, 0, 0], "full": [3, 5, 255]}}, "r", 0.5) == (2, 3, 128)  # half up


def test_a_shot_paints_the_first_role_its_fasciae_and_patches_by_role_then_intensity():
    cell_of = {"a": 1, "b": 2, "c": 3, "fascia": 9}
    surfaces = {"a": [("fascia", 9)], "c": [("fascia", 9)]}
    patches = [{"cell": 20, "covering": "a", "deep": ["b", "c"]}, {"cell": 21, "covering": "c", "deep": []}]
    roles = {"assists": {"a": 0.2, "b": 0.9}, "holds": {"b": 0.1, "c": 1.0}, "stretched": {"b": 1.0}}
    paint = fixtures.role_paint(roles, RAMPS, patches, cell_of, surfaces)
    color = lambda role, t: fixtures.role_color(RAMPS, role, t)  # noqa: E731
    assert paint[1] == color("assists", 0.2)
    assert paint[2] == color("assists", 0.9)  # its first role
    assert paint[3] == color("holds", 1.0)
    assert paint[9] == color("assists", 0.2)  # over a and c: the first role, at the most intensity it has there
    assert paint[20] == color("assists", 0.9)  # the strongest role among its structures, then the most intensity
    assert paint[21] == color("holds", 1.0)


# ---- the built model

built = pytest.mark.skipif(not META.exists(), reason="build the model first")


@pytest.fixture(scope="module")
def shipped():
    return json.loads(META.read_text())


@built
def test_every_entry_of_the_file_is_exported_with_its_pose_or_clip(shipped):
    spec = yaml.safe_load(open(RIG / "usage.yaml", encoding="utf-8"))
    clips = {c["name"]: c for c in shipped["clips"]}
    assert {n for n, p in shipped["poses"].items() if "use" in p} == set(spec["poses"])
    assert {n for n, c in clips.items() if "use" in c} == set(spec["clips"])
    assert shipped["stretch"]["full"] == stretch.FULL
    assert shipped["poses"]["crunch_top"]["use"] == clips["crunch"]["use"]


@built
def test_the_example_data_follows_its_sources(shipped):
    chin_up = next(c for c in shipped["clips"] if c["name"] == "chin_up")["use"]
    assert chin_up["drives"]["latissimus_dorsi_l"] == 1.0 and chin_up["drives"]["brachialis_r"] == 0.8
    assert chin_up["holds"]["erector_spinae_r"] == 0.4
    plank = shipped["poses"]["plank"]["use"]
    assert max(t for role in plank.values() for t in role.values()) <= 0.45  # below 45 % MVIC
    lunge = shipped["poses"]["deep_lunge"]["use"]  # the right leg in front
    assert "vastus_lateralis_r" in lunge["drives"] and "vastus_lateralis_l" not in str(lunge)
    assert not {"iliacus_l", "psoas_major_l"} & {sid for role in lunge.values() for sid in role}  # stretched there
    flag = shipped["poses"]["human_flag"]["use"]
    assert "latissimus_dorsi_r" in flag["drives"] and "triceps_long_l" in flag["drives"]
