"""The lighter model and the patches in the metadata contract (DESIGN 13.2), on a stub and on the shipped file."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import build, catalog, metadata, model, pose
from pipeline.paths import BUILD, DIST

META = DIST / "human-muscle-rig.json"


def structure(i, cell, layer="muscles", **extra):
    return {
        "id": i, "base": i, "cell": cell, "layer": layer, "side": "midline", "group": "g",
        "names": {"la": i, "en": i, "de": i}, "origin": "generated", "fma": [], "triangles": 10, **extra,
    }  # fmt: skip


def stub():
    """The smallest metadata that validates, with the lighter model and two patches."""
    return {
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


# ---- metadata.build with and without the lighter model

pickled = pytest.mark.skipif(not (BUILD / "model.pkl").exists(), reason="build the model first")


@pytest.fixture(scope="module")
def full():
    m = model.build(lambda *_: None)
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


@pickled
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
    rest = {k: v for k, v in data.items() if k not in ("variants", "patches")}
    rest["structures"] = [s for s in rest["structures"] if s["base"] != "stub_hand"]
    rest["groups"] = plain["groups"]
    assert rest == plain
    metadata.validate(metadata.build(m, [], [], build.info(), motion, lite=lite, patches=[patch]))
