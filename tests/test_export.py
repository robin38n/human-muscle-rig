import dataclasses
import struct
import zipfile

import numpy as np
from pxr import Usd, UsdGeom, UsdShade, UsdSkel

from pipeline import export_glb, export_usd, model, props, verify
from tests.shapes import INFO, tiny_clip, tiny_model


def test_glb_round_trip(tmp_path):
    m = tiny_model()
    clip = tiny_clip(m)
    path = tmp_path / "model.glb"
    export_glb.write(path, m, [clip], INFO)
    gltf, accessor = verify.read_glb(path)
    primitive = gltf["meshes"][0]["primitives"][0]
    layer = m.layers["muscles"]
    assert np.allclose(accessor(primitive["attributes"]["POSITION"]), layer.V)
    assert (accessor(primitive["attributes"]["JOINTS_0"]) == layer.joints).all()
    assert np.allclose(accessor(primitive["attributes"]["WEIGHTS_0"]), layer.weights)
    assert (accessor(primitive["indices"]).reshape(-1, 3) == layer.F).all()
    assert primitive["extras"] == {"layer": "muscles"}
    assert [gltf["nodes"][j]["name"] for j in gltf["skins"][0]["joints"]] == m.skeleton.names
    inverse_bind = accessor(gltf["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4)
    assert np.allclose(inverse_bind[2, 3, :3], -m.skeleton.positions[2])
    animation = gltf["animations"][0]
    assert animation["name"] == "bend"
    assert len(animation["channels"]) == len(m.skeleton.names) + 1
    assert "BodyParts3D" in gltf["asset"]["extras"]["attribution"]


def test_glb_takes_16_bit_indices_below_65536_vertices(tmp_path, monkeypatch):
    m = tiny_model()
    export_glb.write(tmp_path / "short.glb", m, [], INFO)
    gltf, accessor = verify.read_glb(tmp_path / "short.glb")
    indices = gltf["meshes"][0]["primitives"][0]["indices"]
    assert gltf["accessors"][indices]["componentType"] == export_glb.USHORT
    assert (accessor(indices).reshape(-1, 3) == m.layers["muscles"].F).all()
    monkeypatch.setattr(export_glb, "SHORT_INDICES", len(m.layers["muscles"].V))
    export_glb.write(tmp_path / "long.glb", m, [], INFO)
    gltf, accessor = verify.read_glb(tmp_path / "long.glb")
    indices = gltf["meshes"][0]["primitives"][0]["indices"]
    assert gltf["accessors"][indices]["componentType"] == export_glb.UINT
    assert (accessor(indices).reshape(-1, 3) == m.layers["muscles"].F).all()


def test_the_lighter_model_alone_is_drawn_from_both_sides(tmp_path):
    m = tiny_model()
    both = {"body": True, "muscles": False, "face_muscles": False}
    parts = {name: dataclasses.replace(m.layers["muscles"], name=name) for name in both}
    export_glb.write(tmp_path / "parts.glb", model.Model(m.skeleton, parts), [], INFO)
    materials = verify.read_glb(tmp_path / "parts.glb")[0]["materials"]
    assert {material["name"]: material.get("doubleSided", False) for material in materials} == both
    export_usd.write(str(tmp_path / "parts.usdz"), model.Model(m.skeleton, parts), [], INFO)
    stage = Usd.Stage.Open(str(tmp_path / "parts.usdz"))
    prims = {name: stage.GetPrimAtPath(f"/Figure/Rig/{export_glb.LAYER_PRIM[name]}") for name in both}
    assert len([p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]) == len(both)
    assert {name: UsdGeom.Mesh(prim).GetDoubleSidedAttr().Get() for name, prim in prims.items()} == both


def test_glb_is_reproducible(tmp_path):
    m = tiny_model()
    for name in ("a.glb", "b.glb"):
        export_glb.write(tmp_path / name, m, [tiny_clip(m)], INFO)
    assert (tmp_path / "a.glb").read_bytes() == (tmp_path / "b.glb").read_bytes()


def test_usdz_structure_and_timeline(tmp_path):
    m = tiny_model()
    clip = tiny_clip(m)
    path = tmp_path / "model.usdz"
    _, starts = export_usd.write(str(path), m, [clip], INFO)
    assert starts == [2]
    stage = Usd.Stage.Open(str(path))
    assert UsdGeom.GetStageUpAxis(stage) == "Y" and stage.GetTimeCodesPerSecond() == 30
    assert stage.GetEndTimeCode() == 2 + len(clip["times"]) - 1
    skeleton = UsdSkel.Skeleton(stage.GetPrimAtPath("/Figure/Rig/Skel"))
    assert list(skeleton.GetJointsAttr().Get()) == ["j0", "j0/j1", "j0/j1/j2"]
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Figure/Rig/Muscles"))
    assert np.allclose(np.array(mesh.GetPointsAttr().Get()), m.layers["muscles"].V)
    st = np.array(UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("st").Get())
    assert np.allclose(st[:, 1], 1 - m.layers["muscles"].UV[:, 1])
    animation = UsdSkel.Animation(stage.GetPrimAtPath("/Figure/Rig/Skel/Clips"))
    rest = animation.GetRotationsAttr().Get(0)
    assert np.isclose(rest[1].GetReal(), 1.0)
    bent = animation.GetRotationsAttr().Get(2 + 4)
    assert np.isclose(bent[1].GetReal(), np.cos(np.radians(40) / 2))


def test_usdz_package_is_aligned_uncompressed_and_reproducible(tmp_path):
    m = tiny_model()
    for name in ("a.usdz", "b.usdz"):
        export_usd.write(str(tmp_path / name), m, [tiny_clip(m)], INFO)
    data = (tmp_path / "a.usdz").read_bytes()
    assert data == (tmp_path / "b.usdz").read_bytes()
    with zipfile.ZipFile(tmp_path / "a.usdz") as archive:
        for entry in archive.infolist():
            assert entry.compress_type == zipfile.ZIP_STORED
            name_len, extra_len = struct.unpack_from("<HH", data, entry.header_offset + 26)
            assert (entry.header_offset + 30 + name_len + extra_len) % 64 == 0
            assert entry.date_time == (1980, 1, 1, 0, 0, 0)


LOOKS = {
    "plain": {"color": [72, 76, 84], "metalness": 0.0, "roughness": 0.8},
    "steel": {"color": [172, 175, 180], "metalness": 1.0, "roughness": 0.4},
    "wood": {"color": [220, 206, 182], "metalness": 0.0, "roughness": 0.7},
    "wood_deep": {"color": [60, 52, 42], "metalness": 0.0, "roughness": 0.7},
}


def _setup_meshes():
    bar = props.Prop("bar", "cylinder", (0.0, 2.0, 0.1), axis="x", radius=0.02, length=1.0)
    box = props.Prop("box", "box", (0.5, 0.25, 0.0), size=(0.4, 0.5, 0.6))
    return props.static_meshes({"bar": bar, "box": box}), (bar, box)


def test_setup_files_have_the_material_of_each_surface_by_its_name(tmp_path):
    bar = props.Prop("bar", "cylinder", (0.0, 2.0, 0.1), axis="x", radius=0.02, length=1.0, finish="steel")
    box = props.Prop("box", "box", (0.5, 0.25, 0.0), size=(0.4, 0.5, 0.6), finish="wood", edge=0.01)
    mark = props.Prop("mark", "cylinder", (0.5, 0.5, 0.0), axis="x", radius=0.002, length=0.1, finish="none")
    meshes = props.static_meshes({"bar": bar, "box": box, "mark": mark})
    export_glb.write_static(tmp_path / "s.glb", "s", meshes, LOOKS, INFO)
    export_usd.write_static(str(tmp_path / "s.usdz"), "s", meshes, LOOKS, INFO)
    gltf, accessor = verify.read_glb(tmp_path / "s.glb")
    assert [m["name"] for m in gltf["materials"]] == ["steel", "wood", "wood_deep"]
    for listed in gltf["materials"]:
        look, pbr = LOOKS[listed["name"]], listed["pbrMetallicRoughness"]
        assert np.allclose(pbr["baseColorFactor"], [*export_glb.linear(look["color"]), 1.0], atol=1e-6)
        assert (pbr["metallicFactor"], pbr["roughnessFactor"]) == (look["metalness"], look["roughness"])
    drawn = [[p["material"] for p in mesh["primitives"]] for mesh in gltf["meshes"]]
    assert drawn == [[0], [1, 2]] and "mesh" not in gltf["nodes"][3]
    stage = Usd.Stage.Open(str(tmp_path / "s.usdz"))
    bound = lambda prim: UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterialPath().name  # noqa: E731
    assert bound(stage.GetPrimAtPath("/Setup/bar")) == "steel" and stage.GetPrimAtPath("/Setup/mark")
    subsets = UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Mesh(stage.GetPrimAtPath("/Setup/box")))
    assert [bound(s.GetPrim()) for s in subsets] == ["wood", "wood_deep"]
    family = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath("/Setup/box")).GetMaterialBindSubsetsFamilyType()
    assert family == UsdGeom.Tokens.partition
    faces = [len(accessor(p["indices"])) // 3 for p in gltf["meshes"][1]["primitives"]]
    assert [len(s.GetIndicesAttr().Get()) for s in subsets] == faces


def test_setup_glb_has_a_node_for_each_prop_in_the_plain_colour(tmp_path):
    meshes, (bar, box) = _setup_meshes()
    path = tmp_path / "rack.glb"
    export_glb.write_static(path, "rack", meshes, LOOKS, INFO)
    gltf, accessor = verify.read_glb(path)
    assert [n["name"] for n in gltf["nodes"]] == ["rack", "bar", "box"] and gltf["nodes"][0]["children"] == [1, 2]
    assert gltf["nodes"][1]["translation"] == list(bar.at) and gltf["nodes"][2]["translation"] == list(box.at)
    positions = accessor(gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
    assert np.allclose(positions.max(0) - positions.min(0), 2 * bar.half)
    color = gltf["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"]
    assert np.allclose(color, [*export_glb.linear((72, 76, 84)), 1.0], atol=1e-6)
    assert 0.05 < color[0] < 0.07
    assert "BodyParts3D" in gltf["asset"]["extras"]["attribution"]
    export_glb.write_static(tmp_path / "again.glb", "rack", meshes, LOOKS, INFO)
    assert path.read_bytes() == (tmp_path / "again.glb").read_bytes()


def test_setup_usdz_has_a_mesh_for_each_prop_and_is_reproducible(tmp_path):
    meshes, (bar, box) = _setup_meshes()
    for name in ("a.usdz", "b.usdz"):
        export_usd.write_static(str(tmp_path / name), "rack", meshes, LOOKS, INFO)
    assert (tmp_path / "a.usdz").read_bytes() == (tmp_path / "b.usdz").read_bytes()
    stage = Usd.Stage.Open(str(tmp_path / "a.usdz"))
    assert UsdGeom.GetStageUpAxis(stage) == "Y" and stage.GetDefaultPrim().GetPath() == "/Setup"
    for prop in (bar, box):
        box_of = UsdGeom.Imageable(stage.GetPrimAtPath(f"/Setup/{prop.id}")).ComputeWorldBound(0, "default")
        low, high = box_of.ComputeAlignedRange().GetMin(), box_of.ComputeAlignedRange().GetMax()
        assert np.allclose(low, np.array(prop.at) - prop.half) and np.allclose(high, np.array(prop.at) + prop.half)
    with zipfile.ZipFile(tmp_path / "a.usdz") as archive:
        assert all(e.compress_type == zipfile.ZIP_STORED for e in archive.infolist())


TIMELINE_PRIM = "/Figure/Rig/Skel/Clips"
BINDS_TIMELINE = ("/Figure/Rig/Skel", "skel:animationSource")


def _equal(a, b):
    if hasattr(a, "resolvedPath"):
        return hasattr(b, "resolvedPath") and a.path == b.path
    try:
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))
    except (TypeError, ValueError):
        return a == b


def usd_differences(with_timeline, without):
    a, b = Usd.Stage.Open(str(with_timeline)), Usd.Stage.Open(str(without))
    found, kept = {str(p.GetPath()): p for p in a.TraverseAll()}, {str(p.GetPath()): p for p in b.TraverseAll()}
    problems, attributes = [], 0
    if [p for p in a.TraverseAll() if p.IsA(UsdSkel.Animation)] != [found.get(TIMELINE_PRIM)]:
        problems.append(f"the file with the timeline has no animation prim {TIMELINE_PRIM}, or more than one")
    if any(p.IsA(UsdSkel.Animation) for p in b.TraverseAll()):
        problems.append("the file without the timeline holds an animation")
    only_first, only_second = sorted(set(found) - set(kept)), sorted(set(kept) - set(found))
    if only_first != [TIMELINE_PRIM] or only_second:
        problems.append(f"prims differ: only in the first {only_first}, only in the second {only_second}")
    for path in sorted(set(found) & set(kept)):
        x, y = found[path], kept[path]
        if x.GetTypeName() != y.GetTypeName() or Usd.ModelAPI(x).GetKind() != Usd.ModelAPI(y).GetKind():
            problems.append(f"{path}: type or kind")
        if path != BINDS_TIMELINE[0] and x.GetAppliedSchemas() != y.GetAppliedSchemas():
            problems.append(f"{path}: applied schemas")
        names = [x.GetAuthoredAttributes(), y.GetAuthoredAttributes()]
        if [t.GetName() for t in names[0]] != [t.GetName() for t in names[1]]:
            problems.append(f"{path}: attributes")
            continue
        for u, v in zip(*names):
            attributes += 1
            if not _equal(u.Get(), v.Get()) or u.GetNumTimeSamples() != v.GetNumTimeSamples():
                problems.append(f"{path}.{u.GetName()}: value")
        targets = [{r.GetName(): r.GetTargets() for r in p.GetAuthoredRelationships()} for p in (x, y)]
        if path == BINDS_TIMELINE[0]:
            targets[0].pop(BINDS_TIMELINE[1], None)
        if targets[0] != targets[1]:
            problems.append(f"{path}: relationships")
    for what, get in (
        ("custom layer data", lambda s: s.GetRootLayer().customLayerData),
        ("comment", lambda s: s.GetRootLayer().comment),
        ("up axis", UsdGeom.GetStageUpAxis),
        ("metres per unit", UsdGeom.GetStageMetersPerUnit),
        ("time codes per second", lambda s: s.GetTimeCodesPerSecond()),
        ("frames per second", lambda s: s.GetFramesPerSecond()),
        ("start time", lambda s: s.GetStartTimeCode()),
        ("default prim", lambda s: s.GetDefaultPrim().GetPath()),
    ):
        if get(a) != get(b):
            problems.append(f"the layers' {what}")
    with zipfile.ZipFile(with_timeline) as first, zipfile.ZipFile(without) as second:
        others = [n for n in first.namelist() if not n.endswith((".usdc", ".usda", ".usd"))]
        if others != [n for n in second.namelist() if not n.endswith((".usdc", ".usda", ".usd"))]:
            problems.append("the package holds other files")
        problems += [f"{n}: bytes" for n in others if n in second.namelist() and first.read(n) != second.read(n)]
    return problems, len(found) - 1, attributes


def test_a_usdz_without_animation_is_the_one_with_it_less_its_timeline(tmp_path):
    m = tiny_model()
    with_timeline, without = tmp_path / "with.usdz", tmp_path / "without.usdz"
    export_usd.write(str(with_timeline), m, [tiny_clip(m)], INFO)
    export_usd.write(str(without), m, [], INFO, animated=False)
    problems, prims, attributes = usd_differences(with_timeline, without)
    assert problems == [] and prims >= 8 and attributes >= 25
    stage = Usd.Stage.Open(str(without))
    assert not [p for p in stage.TraverseAll() if p.IsA(UsdSkel.Animation)]
    skeleton = UsdSkel.Skeleton(stage.GetPrimAtPath("/Figure/Rig/Skel"))
    assert len(skeleton.GetRestTransformsAttr().Get()) == 3
    assert stage.GetStartTimeCode() == stage.GetEndTimeCode() == 0
    assert (tmp_path / "without.usdz").stat().st_size < (tmp_path / "with.usdz").stat().st_size


def test_a_usdz_without_animation_does_not_change_when_a_clip_does(tmp_path):
    m = tiny_model()
    clip = tiny_clip(m)
    other = {**clip, "rotations": clip["rotations"][::-1].copy(), "root_translation": clip["root_translation"] + 0.1}
    for name, clips in (("none.usdz", []), ("one.usdz", [clip]), ("other.usdz", [other, clip])):
        export_usd.write(str(tmp_path / name), m, clips, INFO, animated=False)
    assert (tmp_path / "none.usdz").read_bytes() == (tmp_path / "one.usdz").read_bytes()
    assert (tmp_path / "none.usdz").read_bytes() == (tmp_path / "other.usdz").read_bytes()
    export_usd.write(str(tmp_path / "a.usdz"), m, [clip], INFO)
    export_usd.write(str(tmp_path / "b.usdz"), m, [other], INFO)
    assert (tmp_path / "a.usdz").read_bytes() != (tmp_path / "b.usdz").read_bytes()


def test_the_comparison_of_the_two_usdz_files_finds_what_differs_besides_the_timeline(tmp_path, monkeypatch):
    m = tiny_model()
    export_usd.write(str(tmp_path / "with.usdz"), m, [tiny_clip(m)], INFO)
    layer = m.layers["muscles"]
    moved = dataclasses.replace(layer, V=layer.V + np.float32(0.001))
    repainted = dataclasses.replace(layer, UV=layer.UV + np.float32(0.01))
    for name, kwargs, changed in (
        ("points.usdz", {}, model.Model(m.skeleton, {"muscles": moved}, [])),
        ("uv.usdz", {}, model.Model(m.skeleton, {"muscles": repainted}, [])),
        ("name.usdz", {"info": {**INFO, "version": "9.9.9"}}, m),
    ):
        kwargs = {"info": INFO, **kwargs}
        export_usd.write(str(tmp_path / name), changed, [], animated=False, **kwargs)
        problems, _, _ = usd_differences(tmp_path / "with.usdz", tmp_path / name)
        assert problems, name
    monkeypatch.setattr(export_glb, "BOTH_SIDES", {"muscles"})
    export_usd.write(str(tmp_path / "sided.usdz"), m, [], INFO, animated=False)
    assert usd_differences(tmp_path / "with.usdz", tmp_path / "sided.usdz")[0]
    export_usd.write(str(tmp_path / "animated.usdz"), m, [tiny_clip(m)], INFO)
    problems, _, _ = usd_differences(tmp_path / "with.usdz", tmp_path / "animated.usdz")
    assert any("animation" in p for p in problems)
