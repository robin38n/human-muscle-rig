"""The lighter model and the patches in the metadata contract (ADR 13.2), on a stub and on the shipped file."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import build, catalog, limits, metadata, model, pose
from pipeline.paths import DIST

META = DIST / "human-muscle-rig.json"


def structure(i, cell, layer="muscles", **extra):
    return {
        "id": i, "base": i, "cell": cell, "layer": layer, "side": "midline", "group": "g",
        "names": {"la": i, "en": i, "de": i}, "origin": "generated", "fma": [], "triangles": 10, **extra,
    }  # fmt: skip


def stub():
    """The smallest metadata that validates, with the lighter model and two patches."""
    data = {
        "name": "stub", "version": "0.1.0", "license": "CC-BY-4.0", "copyright": "c", "attribution": "a",
        "units": "metres", "axes": {"up": "+Y", "front": "+Z", "left": "+X"},
        "files": {"glb": "stub.glb"},
        "palette": {"cells": 512, "cellPixels": 4, "rows": 8, "width": 2048, "height": 8, "shadeMin": 0.5,
                    "isolateShadeMin": 0.75, "uv": "u"},
        "layers": [
            {"id": "muscles", "index": 0, "usdPrim": "/Figure/Rig/Muscles", "defaultColor": [1, 2, 3],
             "cells": [128, 383], "triangles": 1},
            {"id": "shell", "index": 1, "usdPrim": "/Figure/Rig/Shell", "defaultColor": [1, 2, 3],
             "cells": [480, 495], "triangles": 1},
        ],
        "variants": {"lite": {
            "files": metadata.lite_files("stub"),
            "layers": [{"id": "body", "index": 0, "usdPrim": "/Figure/Rig/Body", "triangles": 40000}],
            "modes": ["normal"], "doubleSided": True,
        }},
        "structures": [
            structure("sartorius", 130, variants=["full", "lite"]),
            structure("external_oblique", 132, variants=["full", "lite"]),
            structure("iliacus", 134, variants=["full"]),
            structure("hand", 485, "shell", variants=["lite"]),
        ],
        "patches": [
            {"cell": 334, "covering": "sartorius", "deep": ["iliacus"], "variants": ["full", "lite"]},
            {"cell": 335, "covering": "external_oblique", "deep": ["iliacus"], "variants": ["lite"]},
        ],
        "groups": [], "joints": [], "chains": {}, "drivers": {}, "clips": [], "poses": {}, "setups": {},
        "anchors": {}, "stretch": {"threshold": 1.045},
    }  # fmt: skip
    data["compatibility"] = {"skeletonSha256": metadata.skeleton_key(data)}
    return data


def test_a_stub_with_the_lighter_model_and_patches_validates():
    metadata.validate(stub())


def test_a_stub_without_them_validates_as_before():
    data = stub()
    for key in ("variants", "patches"):
        del data[key]
    for s in data["structures"]:
        s.pop("variants")
    metadata.validate(data)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d: d["variants"]["lite"].update(modes=["normal", "xray"]), None),
        (lambda d: d["variants"]["lite"].update(doubleSided=False), None),
        (lambda d: d["variants"]["lite"]["layers"].append(d["variants"]["lite"]["layers"][0]), None),
        (lambda d: d["variants"]["lite"]["layers"][0].update(id="muscles"), None),
        (lambda d: d["variants"]["lite"]["files"].pop("usdz"), None),
        (lambda d: d["variants"]["lite"]["files"].pop("usdzNoClips"), None),
        (lambda d: d["structures"][0].update(variants=[]), None),
        (lambda d: d["structures"][0].update(variants=["full", "tiny"]), None),
        (lambda d: d["patches"][0].update(deep=[]), None),
        (lambda d: d["patches"][0].pop("variants"), None),
        (lambda d: d["patches"][0].update(extra=1), None),
        (lambda d: d["patches"][0].update(cell=335), "already used"),
        (lambda d: d["patches"][0].update(cell=130), "already used"),
        (lambda d: d["patches"][0].update(cell=400), "outside the muscles cells"),
        (lambda d: d["patches"][0].update(covering="nowhere"), "not structures"),
        (lambda d: d["patches"][0].update(deep=["nowhere"]), "not structures"),
        (lambda d: d["patches"][1].update(covering="iliacus"), "no surface on"),
        (lambda d: d.pop("variants"), "not all declared"),
    ],
)
def test_a_contract_violation_is_refused(change, message):
    data = stub()
    change(data)
    with pytest.raises(Exception, match=message) as raised:
        metadata.validate(data)
    assert message is not None or "ValidationError" in type(raised.value).__name__


def test_the_examples_as_motion_data_are_named_in_files():
    # named after the model, so that it keeps its name beside other resources in an app bundle, which Xcode copies flat
    assert build.info()["files"]["motion"] == "human-muscle-rig.motion.json"
    data = stub()
    data["files"]["motion"] = "stub.motion.json"
    metadata.validate(data)
    data["files"]["motion"] = {"path": "stub.motion.json"}
    with pytest.raises(Exception, match="is not of type 'string'"):
        metadata.validate(data)


def test_the_reference_data_for_ports_is_named_in_files():
    assert build.info()["files"]["ports"] == "human-muscle-rig.ports.json"  # a name of its own in a flat app bundle
    data = stub()
    data["files"]["ports"] = "stub.ports.json"
    metadata.validate(data)
    data["files"]["ports"] = 1
    with pytest.raises(Exception, match="is not of type 'string'"):
        metadata.validate(data)


def test_the_lighter_files_sit_beside_the_full_ones():
    assert metadata.lite_files("human-muscle-rig") == {
        "glb": "human-muscle-rig.lite.glb",
        "glbMeshopt": "human-muscle-rig.lite.meshopt.glb",
        "usdz": "human-muscle-rig.lite.usdz",
        "usdzNoClips": "human-muscle-rig.lite.noclips.usdz",
    }


built = pytest.mark.skipif(not META.exists(), reason="build the model first")


@built
def test_the_shipped_metadata_validates_and_so_does_a_copy_with_the_stubs_fields():
    data = json.loads(META.read_text())
    metadata.validate(data)
    # the stub's additions on the shipped file: the same checks apply to the full model's real structures
    data = copy.deepcopy(data)
    cells = {s["id"]: s for s in data["structures"]}
    data["variants"] = stub()["variants"]
    data["patches"] = [
        {"cell": 334, "covering": "sartorius_r", "deep": ["iliacus_r", "psoas_major_r"], "variants": ["full", "lite"]}
    ]
    data["structures"][0]["variants"] = ["full", "lite"]
    assert cells["sartorius_r"]["layer"] == "muscles"
    metadata.validate(data)


# ---- the key of the skeleton (docs/INTEGRATION.md, Versions)


def skeleton(**extra):
    """The smallest metadata the key reads: two joints, two structures and an anchor, with what the key leaves out."""
    return {
        "name": "human-muscle-rig", "version": "0.0.0-test",
        "joints": [
            {"name": "root", "path": "root", "parent": None, "position": [0.0, 0.0, 0.0], "mirror": "root", "dof": {}},
            {"name": "pelvis", "path": "root/pelvis", "parent": "root", "position": [0.0, 0.9, 0.01],
             "mirror": "pelvis", "dof": {"flexion": [1.0, 0.0, 0.0]},
             "limits": {"flexion": {"limit": [-30.0, 90.0], "easy": [-10.0, 60.0]}}},
        ],
        "structures": [{"id": "biceps_r", "cell": 1, "names": {"en": "a"}}, {"id": "biceps_l", "cell": 2}],
        "anchors": {"body": {"region": ["root", "pelvis"]}},
        "poses": {"stand": {"rotations": {}}}, "clips": [], "masses": [], "palette": {"cells": 512},
        **extra,
    }  # fmt: skip


def test_the_key_of_a_file_with_every_kind_of_value_is_what_the_definition_gives():
    """0 and 0.0 and -0.0, exponents, escapes, non-ASCII text, keys out of order, null, booleans and a number past 64
    bits: the value was worked out from the definition in INTEGRATION (Python's json.dumps, sorted keys, no spaces, no
    ASCII escapes) and is what a consumer's own implementation reads from the same text."""
    hard = {
        "joints": [
            {"name": "root", "path": "root", "parent": None, "position": [0, 0.0, -0.0]},
            {"name": "späte\"q\\\n\t\r\x08\x0c\x01", "path": "root/sp", "parent": "root", "position": [1, 100, 1e-5]},
            {"name": "c", "path": "root/c", "parent": "root", "position": [8.4e-05, 123456789.123, 1e22]},
        ],
        "structures": [{"id": "z"}, {"id": "a"}, {"id": "Ä"}, {"id": "B"}],
        "anchors": {"b": [1, 2.5, True, False, None], "a": {"é": "ü", "\x01": "\x7f"}, "n": 3,
                    "big": 12345678901234567890},
    }  # fmt: skip
    key = metadata.skeleton_key(hard)
    assert key == "f7b3af4fdf5b3fab8fed8209ade586d0aae18a0c3532f1f9a3b5e3950d0a9290"
    assert metadata.skeleton_key(json.loads(json.dumps(hard))) == key  # as written to the file and read back


def test_the_key_leaves_what_motion_does_not_depend_on_alone():
    key = metadata.skeleton_key(skeleton())
    assert len(key) == 64 and key == key.lower() and int(key, 16) >= 0
    changed = skeleton(version="9.9.9", clips=[{"name": "swing"}], masses=[{"segment": "head"}], palette={"cells": 1})
    changed["poses"]["extra"] = {"rotations": {"pelvis": [0.0, 0.0, 0.0, 1.0]}}  # a new pose
    changed["joints"][1]["limits"]["flexion"]["limit"] = [-1.0, 1.0]  # a moved limit
    changed["joints"][1]["dof"] = {"flexion": [0.0, 1.0, 0.0]}
    changed["joints"][1]["mirror"] = "root"
    changed["structures"][0].update(cell=7, names={"en": "b", "de": "c"})
    changed["structures"].reverse()  # the ids are sorted
    assert metadata.skeleton_key(changed) == key


@pytest.mark.parametrize(
    "what, edit",
    [
        ("a joint 1 mm from its rest position", lambda d: d["joints"][1].update(position=[0.0, 0.901, 0.01])),
        ("a joint renamed", lambda d: d["joints"][1].update(name="pelvis2")),
        ("a joint's path", lambda d: d["joints"][1].update(path="root/pelvis2")),
        ("a joint's parent", lambda d: d["joints"][1].update(parent="pelvis")),
        ("the joints in another order", lambda d: d["joints"].reverse()),
        ("a joint removed", lambda d: d["joints"].pop()),
        ("a joint added", lambda d: d["joints"].append({**d["joints"][1], "name": "x", "path": "root/pelvis/x"})),
        ("a structure removed", lambda d: d["structures"].pop()),
        ("a structure renamed", lambda d: d["structures"][1].update(id="biceps_l2")),
        ("a structure added", lambda d: d["structures"].append({"id": "triceps_r", "cell": 3})),
        ("an anchor changed", lambda d: d["anchors"]["body"].update(region=["root"])),
        ("an anchor added", lambda d: d["anchors"].update(hand={"point": [0.0, 1.0, 0.0]})),
        ("the anchors removed", lambda d: d.pop("anchors")),
    ],
)
def test_the_skeleton_the_structure_ids_and_the_anchors_move_the_key(what, edit):
    data = skeleton()
    edit(data)
    assert metadata.skeleton_key(data) != metadata.skeleton_key(skeleton()), what


def test_a_metadata_whose_key_is_not_its_own_is_refused():
    data = stub()
    data["compatibility"]["skeletonSha256"] = "0" * 64
    with pytest.raises(ValueError, match="is not the key"):
        metadata.validate(data)
    for bad in ("0" * 63, "A" * 64, 5):
        data["compatibility"]["skeletonSha256"] = bad
        with pytest.raises(Exception, match="does not match|is not of type"):
            metadata.validate(data)
    data["compatibility"] = {"skeletonSha256": "0" * 64, "extra": 1}
    with pytest.raises(Exception, match="Additional properties"):
        metadata.validate(data)
    del data["compatibility"]
    with pytest.raises(Exception, match="'compatibility' is a required property"):
        metadata.validate(data)


@built
def test_the_shipped_key_is_the_key_of_the_shipped_file():
    data = json.loads(META.read_text())
    key = data["compatibility"]["skeletonSha256"]
    assert key == metadata.skeleton_key(data) and len(key) == 64


@built
def test_on_the_shipped_file_poses_and_limits_leave_the_key_and_a_joint_or_an_anchor_moves_it():
    data = json.loads(META.read_text())
    key = metadata.skeleton_key(data)
    same = copy.deepcopy(data)
    same["poses"]["another"] = copy.deepcopy(same["poses"]["stand"])  # a new pose
    same["clips"] = same["clips"][:1]
    same["masses"] = []
    for joint in same["joints"]:  # a moved limit
        for limit in joint.get("limits", {}).values():
            limit["limit"] = [limit["limit"][0] - 1.0, limit["limit"][1] + 1.0]
    same["jointRules"]["rules"], same["contact"]["shapes"] = [], []
    assert metadata.skeleton_key(same) == key
    moved = copy.deepcopy(data)
    moved["joints"][5]["position"][1] += 0.001  # a joint's rest position, 1 mm
    assert metadata.skeleton_key(moved) != key
    moved = copy.deepcopy(data)
    point = next(a for a in moved["anchors"].values() if "offset" in a)
    point["offset"][0] += 0.001
    assert metadata.skeleton_key(moved) != key


def part(i, index, shown_with=None, **extra):
    more = {"with": shown_with} if shown_with else {}
    return {"id": i, "index": index, "usdPrim": f"/Figure/Rig/{i}", "defaultColor": [1, 2, 3], "cells": [420, 430],
            "triangles": 1, **more, **extra}  # fmt: skip


def with_a_face():
    """The stub with a smooth head, a face that can take its place and a skin over both."""
    data = stub()
    data["structures"] += [
        structure("head", 480, "shell"),
        structure("chewer", 420, part="face_muscles"),
        structure("cheek", 505, "skin"),
    ]
    files = {"glb": "a.glb", "glbMeshopt": "b.glb", "usdz": "c.usdz"}
    data["face"] = {"files": files, "layers": [part("face_muscles", 0, "muscles")], "replaces": ["head"]}
    data["cover"] = {
        "files": files,
        "layers": [part("skin", 0), part("head_skin", 1, "skin", replaces=["cheek"])],
        "doubleSided": True,
        "morphs": [],
    }
    data["complete"] = {"files": {"glb": "d.glb", "usdz": "e.usdz"}, "layers": ["muscles", "shell", "skin"]}
    data["compatibility"] = {"skeletonSha256": metadata.skeleton_key(data)}
    return data


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d: None, None),
        (lambda d: d["face"].update(replaces=["nose"]), "not structures"),
        (lambda d: d["cover"]["layers"][1].update(replaces=["nose"]), "not structures"),
        (lambda d: d["structures"][-2].update(part="face_bones"), "no parts of the face's file"),
        (lambda d: d.pop("face"), "no parts of the face's file"),
        (lambda d: d["face"].pop("replaces"), "required property"),
        (lambda d: d["complete"].update(layers=[]), "non-empty|too short"),
    ],
)
def test_the_metadata_says_which_file_holds_a_structure_and_what_gives_way_to_it(change, message):
    data = with_a_face()
    change(data)
    if message is None:
        metadata.validate(data)
        return
    with pytest.raises(Exception, match=message):
        metadata.validate(data)


@built
def test_the_figure_has_a_smooth_head_and_face_skin_and_fat_lie_in_files_of_their_own():
    # an app that draws every part of the figure's files shows the muscles with a quiet head, not a skin over them
    data = json.loads(META.read_text(encoding="utf-8"))
    own = ["muscles", "bones", "connective", "shell"]
    parts = {key: [(layer["id"], layer.get("with")) for layer in data[key]["layers"]] for key in ("face", "cover")}
    assert [layer["id"] for layer in data["layers"]] == own
    assert parts["face"] == [(f"face_{name}", name) for name in own]
    assert parts["cover"] == [("fat", None), ("skin", None), ("hair", "skin"), ("head_skin", "skin")]
    assert data["complete"]["layers"] == [*own, "fat", "skin", "hair"]
    by_id = {s["id"]: s for s in data["structures"]}
    head, face = by_id["head"], {sid for sid, s in by_id.items() if "part" in s}
    assert (head["cell"], head["layer"], head["variants"]) == (480, "shell", ["full", "lite"])
    assert data["face"]["replaces"] == ["head"] and all(by_id[i]["part"] == f"face_{by_id[i]['layer']}" for i in face)
    shell = [sid for sid, s in by_id.items() if s["layer"] == "shell" and "full" in s["variants"]]
    assert set(shell) - face == {"head"} and "eyeball_r" in face
    given_way = {sid for layer in data["cover"]["layers"] for sid in layer.get("replaces", ())}
    assert {"skin_head", "scalp", "lips", "hair", "eyelashes", "subcutaneous_fat_head"} <= given_way
    assert {by_id[sid]["layer"] for sid in given_way} == {"fat", "skin", "hair"}


@built
def test_the_rules_and_shapes_name_joints_and_rotations_of_the_file_and_are_those_of_the_repository():
    data = json.loads(META.read_text(encoding="utf-8"))
    dofs = {j["name"]: set(j["dof"]) for j in data["joints"]}
    arms = data["jointRules"]["arms"]
    for rule in data["jointRules"]["rules"]:
        tables = [t for p in rule["parts"] for end in ("min", "max") for t in p.get(end, ())]
        for named in [p["of"] for p in rule["parts"]] + [by for t in tables for by in t["by"]]:
            for key in named:
                joint, _, rotation = key.rpartition(".")
                assert rotation in dofs[joint] or (joint in arms and rotation in limits.ARM), (rule["name"], key)
        for t in tables:
            assert np.shape(t["limit"]) == tuple(len(grid) for grid in t["at"]) and len(t["by"]) == len(t["at"])
    shapes = {s["name"]: s for s in data["contact"]["shapes"]}
    assert all(s["joint"] in dofs for s in shapes.values())
    pairs = [tuple(p) for entry in data["contact"]["pairs"] for p in entry["of"]]
    assert {n for p in pairs for n in p} == set(shapes) and len(set(map(frozenset, pairs))) == len(pairs)


def test_a_rule_without_a_limit_or_with_an_unknown_entry_is_refused():
    table = {"by": [], "at": [], "limit": 10}
    rule = {"name": "locked", "parts": [{"of": {"j1.flexion": 1}, "max": [table]}]}

    def ruled(**more):
        return {**stub(), "jointRules": {"arms": {}, "rules": [{**rule, **more}]}}

    metadata.validate(ruled())
    for wrong in (
        {"parts": [{"of": {"j1.flexion": 1}}]},
        {"parts": [{"of": {"j1.flexion": 1}, "max": [{"by": [], "at": []}]}]},
        {"twirl": 1},
        {"parts": []},
    ):
        with pytest.raises(Exception) as raised:
            metadata.validate(ruled(**wrong))
        assert "ValidationError" in type(raised.value).__name__


# ---- metadata.build with and without the lighter model


@pytest.fixture(scope="module")
def full(m):
    return m, pose.Motion.of(m)


def lite_stub(m):
    """A lighter model made of the full one's first structures, plus a hand of its own."""
    shown = [i for i in m.instances if i.structure.layer == "muscles"][:3]
    cover = catalog.Structure(id="stub_hand", cell=485, layer="shell", side="paired", group=shown[0].structure.group,
                              names={k: "hand" for k in catalog.LANGUAGES}, generate="stub")  # fmt: skip
    hands = [model.Instance(i, cover, c, side, triangles=900) for i, c, side in cover.instances]
    own = [model.Instance(i.id, i.structure, i.cell, i.side, triangles=7) for i in shown[:2]]
    own.append(model.Instance(shown[2].id, shown[2].structure, shown[2].cell, shown[2].side, triangles=0))
    layer = SimpleNamespace(F=np.zeros((1000, 3), dtype=np.uint32))
    return model.Model(skeleton=m.skeleton, layers={"body": layer}, instances=own + hands), shown


def test_the_new_fields_appear_only_when_given(full):
    m, motion = full
    lite, shown = lite_stub(m)
    plain = metadata.build(m, [], [], build.info(), motion)
    assert "variants" not in plain and "patches" not in plain
    assert all("variants" not in s for s in plain["structures"])

    patch = {"cell": 334, "covering": shown[0].id, "deep": [shown[2].id], "variants": ["full", "lite"], "faces": 5}
    data = metadata.build(m, [], [], build.info(), motion, lite=lite, patches=[patch])
    assert data["variants"]["lite"]["layers"] == [
        {"id": "body", "index": 0, "usdPrim": "/Figure/Rig/Body", "triangles": 1000}
    ]
    assert data["variants"]["lite"]["modes"] == ["normal"] and data["variants"]["lite"]["doubleSided"] is True
    assert data["patches"] == [{k: v for k, v in patch.items() if k != "faces"}]

    own = {s["id"]: s.get("variants") for s in data["structures"]}
    assert own[shown[0].id] == ["full", "lite"]  # surface of its own on both
    assert own[shown[2].id] == ["full"]  # no face on the lighter model
    assert own["stub_hand_r"] == own["stub_hand_l"] == ["lite"]
    assert [s["cell"] for s in data["structures"] if s["base"] == "stub_hand"] == [485, 486]
    assert len(data["structures"]) == len(plain["structures"]) + 2

    for s in data["structures"]:  # nothing else changed
        s.pop("variants")
    rest = {k: v for k, v in data.items() if k not in ("variants", "patches", "compatibility")}
    rest["structures"] = [s for s in rest["structures"] if s["base"] != "stub_hand"]
    rest["groups"] = plain["groups"]
    assert rest == {k: v for k, v in plain.items() if k != "compatibility"}
    assert data["compatibility"] != plain["compatibility"]  # the hands are structure ids, which the key reads
    metadata.validate(metadata.build(m, [], [], build.info(), motion, lite=lite, patches=[patch]))
