"""Checks on the release files: the glTF validator, GLB structure, budgets, usdchecker, the skinning in OpenUSD and
Blender against the reference, the setup files, and the runtime checks other tools write to build/verify/."""

import json
import shutil
import struct
import subprocess

import numpy as np

from .. import export_glb, fixtures, metadata, pose, props, reduce
from ..build import NAME
from ..paths import DIST, ROOT

FILES = {"full": {"glb": f"{NAME}.glb", "glbMeshopt": f"{NAME}.meshopt.glb", "usdz": f"{NAME}.usdz"},
         "lite": metadata.lite_files(NAME)}  # fmt: skip
# limits for a release build
BUDGET = {"triangles": 180_000, "joints": 254, "influences": 4, "draw_calls": 4, "glb_mb": 16.0, "usdz_mb": 16.0}
# the lighter model (DESIGN D5); GLB and USDZ 2.6 MB by the owner, 2026-11-25, for the cut outlines (§23); meshopt GLB
# 0.65 and USDZ 3.0 MB, 2026-12-02, for the pike push-up clip (§32)
LITE_BUDGET = {"triangles": 45_000, "joints": 76, "influences": 4, "draw_calls": 1,
               "glb_mb": 2.6, "glb_meshopt_mb": 0.65, "usdz_mb": 3.0}  # fmt: skip
COMPONENT = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_glb(path):
    """Parse a GLB into (json, accessor reader)."""
    data = open(path, "rb").read()
    magic, version, _ = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError("not a glTF 2 binary")
    json_len = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20 : 20 + json_len])
    binary = data[20 + json_len + 8 :]

    def accessor(index):
        a = gltf["accessors"][index]
        view = gltf["bufferViews"][a["bufferView"]]
        width = WIDTH[a["type"]]
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        array = np.frombuffer(binary, COMPONENT[a["componentType"]], a["count"] * width, start)
        return array.reshape(a["count"], width) if width > 1 else array

    return gltf, accessor


def glb_clips(path):
    """{clip name: (local rotations (F, J, 4), root translation (F, 3))} as the animations of a GLB hold them, at
    every frame of the clip (30 fps): a channel has keys where the frames need them (reduce.py) and is read back
    by the interpolation a player uses."""
    gltf, accessor = read_glb(path)
    joints = gltf["skins"][0]["joints"]
    rest = np.array(gltf["nodes"][joints[0]].get("translation", (0.0, 0.0, 0.0)))
    clips = {}
    for animation in gltf.get("animations", ()):
        found = {}
        for channel in animation["channels"]:
            sampler = animation["samplers"][channel["sampler"]]
            found[(channel["target"]["node"], channel["target"]["path"])] = (
                accessor(sampler["input"]).astype(np.float64),
                accessor(sampler["output"]).astype(np.float64),
            )
        end = max(times[-1] for times, _ in found.values())
        at = np.arange(round(end * pose.FPS) + 1) / pose.FPS
        rotations = [reduce.sample_rotations(*found[(j, "rotation")], at) for j in joints]
        times, values = found[(joints[0], "translation")]
        clips[animation["name"]] = (np.stack(rotations, axis=1), reduce.sample_translations(times, values, at) - rest)
    return clips


def _metadata():
    return json.load(open(DIST / f"{NAME}.json", encoding="utf-8"))


def _reference(variant="full"):
    return json.load(open(fixtures.reference_path(variant)))


def _variant(meta, variant):
    """The metadata's entry of a variant: `files`, `layers` and, for the lighter one, `doubleSided`."""
    return meta if variant == "full" else meta["variants"][variant]


def expected_cells(meta, variant):
    """Cells the variant's mesh carries: its structures' and its patches'."""
    shown = {s["cell"] for s in meta["structures"] if variant in s.get("variants", ["full"])}
    return shown | {p["cell"] for p in meta.get("patches", ()) if variant in p["variants"]}


def setup_paths(kind):
    """Paths of the setup files of one kind (glb or usdz), by setup name."""
    return {name: DIST / setup["files"][kind] for name, setup in _metadata()["setups"].items()}


def check_gltf_validator(variant="full"):
    """The validator on the figure and, with the full model, on every setup file; the detail is the figure's line."""
    paths = [DIST / FILES[variant]["glb"], *(setup_paths("glb").values() if variant == "full" else ())]
    results = [
        subprocess.run(["node", "tools/validate-gltf.mjs", str(path)], cwd=ROOT, capture_output=True, text=True)
        for path in paths
    ]
    bad = [str(p.relative_to(DIST)) for p, r in zip(paths, results) if r.returncode != 0]
    first = results[0].stdout.strip().splitlines()[0] if results[0].stdout else results[0].stderr.strip()
    setups = f"; {len(paths) - 1} setups" if variant == "full" else ""
    return not bad, f"{first}{setups}" + (f"; failed: {', '.join(bad)}" if bad else "")


def check_glb_structure(variant="full"):
    meta = _metadata()
    spec = _variant(meta, variant)
    gltf, accessor = read_glb(DIST / FILES[variant]["glb"])
    problems = []
    primitives = gltf["meshes"][0]["primitives"]
    layers = [p["extras"]["layer"] for p in primitives]
    if layers != [layer["id"] for layer in spec["layers"]]:
        problems.append(f"primitive layers {layers} differ from the metadata")
    seen_cells, triangles = set(), 0
    ranges = {layer["id"]: layer["cells"] for layer in meta["layers"]}  # the lighter model's one layer has all
    for primitive, layer in zip(primitives, layers):
        weights = accessor(primitive["attributes"]["WEIGHTS_0"])
        joints = accessor(primitive["attributes"]["JOINTS_0"])
        uv = accessor(primitive["attributes"]["TEXCOORD_0"])
        triangles += len(accessor(primitive["indices"])) // 3
        if np.abs(weights.sum(1) - 1).max() > 1e-5:
            problems.append(f"{layer}: weights do not sum to 1")
        if joints.max() >= len(gltf["skins"][0]["joints"]):
            problems.append(f"{layer}: joint index out of range")
        if ((weights == 0) & (joints != 0)).any():
            problems.append(f"{layer}: unused influences must point at joint 0")
        short = len(weights) < export_glb.SHORT_INDICES
        index_type = gltf["accessors"][primitive["indices"]]["componentType"]
        if index_type != (export_glb.USHORT if short else export_glb.UINT):
            problems.append(f"{layer}: {'16' if short else '32'}-bit indices expected for {len(weights)} vertices")
        cells = np.unique(np.floor(uv[:, 0] * meta["palette"]["cells"]).astype(int))
        lo, hi = ranges.get(layer, (0, meta["palette"]["cells"] - 1))
        if cells.min() < lo or cells.max() > hi:
            problems.append(f"{layer}: palette cells outside {lo}-{hi}")
        if (
            uv[:, 1].min() < 0.5 / meta["palette"]["rows"] - 1e-6
            or uv[:, 1].max() > 1 - 0.5 / meta["palette"]["rows"] + 1e-6
        ):
            problems.append(f"{layer}: shade coordinate leaves the palette rows")
        seen_cells |= set(cells.tolist())
    sided = {bool(material.get("doubleSided", False)) for material in gltf["materials"]}
    if sided != {spec.get("doubleSided", False)}:
        problems.append(f"materials double-sided {sorted(sided)}, the metadata says {spec.get('doubleSided', False)}")
    expected = expected_cells(meta, variant)
    if seen_cells != expected:
        problems.append(
            f"cells in mesh but not metadata {sorted(seen_cells - expected)}, missing {sorted(expected - seen_cells)}"
        )
    clip_names = [a["name"] for a in gltf.get("animations", [])]
    if clip_names != [c["name"] for c in meta["clips"]]:
        problems.append(f"animations {clip_names} differ from the metadata clips")
    if [gltf["nodes"][j]["name"] for j in gltf["skins"][0]["joints"]] != [j["name"] for j in meta["joints"]]:
        problems.append("skin joints differ from the metadata joints")
    if "copyright" not in gltf["asset"] or "BodyParts3D" not in gltf["asset"]["extras"]["attribution"]:
        problems.append("attribution missing from the asset block")
    return not problems, "; ".join(
        problems
    ) or f"{len(primitives)} primitives, {triangles} triangles, {len(expected)} cells"


def check_budgets(variant="full"):
    meta = _metadata()
    files, budget = FILES[variant], BUDGET if variant == "full" else LITE_BUDGET
    gltf, accessor = read_glb(DIST / files["glb"])
    values = {
        "triangles": sum(layer["triangles"] for layer in _variant(meta, variant)["layers"]),
        "joints": len(meta["joints"]),
        "influences": 4,
        "draw_calls": len(gltf["meshes"][0]["primitives"]),
        "glb_mb": (DIST / files["glb"]).stat().st_size / 1e6,
        "glb_meshopt_mb": (DIST / files["glbMeshopt"]).stat().st_size / 1e6,
        "usdz_mb": (DIST / files["usdz"]).stat().st_size / 1e6,
    }
    over = [f"{k} {values[k]:.4g} > {budget[k]}" for k in budget if values[k] > budget[k]]
    return not over, "; ".join(over) or ", ".join(f"{k} {values[k]:.4g}/{budget[k]}" for k in budget)


def check_usd_checker(variant="full"):
    tool = shutil.which("usdchecker")
    if not tool:
        return None, "usdchecker not installed (macOS only)"
    paths = [DIST / FILES[variant]["usdz"], *(setup_paths("usdz").values() if variant == "full" else ())]
    results = [subprocess.run([tool, "--arkit", str(path)], capture_output=True, text=True) for path in paths]
    bad = [str(p.relative_to(DIST)) for p, r in zip(paths, results) if r.returncode != 0 or "Success" not in r.stdout]
    last = (results[0].stdout + results[0].stderr).strip().splitlines()[-1]
    setups = f" {len(paths) - 1} setups" if variant == "full" else ""
    return not bad, f"{last}{setups}" + (f"; failed: {', '.join(bad)}" if bad else "")


def _corners(gltf, accessor, node, at):
    """[(low, high)] of the meshes of a GLB node and the nodes under it, moved by `at` and their own translations."""
    at = at + np.array(node.get("translation", (0.0, 0.0, 0.0)))
    found = []
    if "mesh" in node:
        V = accessor(gltf["meshes"][node["mesh"]]["primitives"][0]["attributes"]["POSITION"])
        found.append((at + V.min(0), at + V.max(0)))
    for child in node.get("children", ()):
        found += _corners(gltf, accessor, gltf["nodes"][child], at)
    return found


def check_setup_files():
    """Every setup file holds the props of the metadata, each at its place and of its size, in both formats."""
    from pxr import Usd, UsdGeom

    meta = _metadata()
    problems, tolerance = [], 1e-6
    for name, setup in meta["setups"].items():
        gltf, accessor = read_glb(DIST / setup["files"]["glb"])
        nodes = {n["name"]: n for n in gltf["nodes"]}
        stage = Usd.Stage.Open(str(DIST / setup["files"]["usdz"]))
        loaded = props.load({name: {"props": setup["props"]}})[name]
        for spec in setup["props"]:
            prop = loaded[spec["id"]]
            low, high = prop.bounds()
            node = nodes.get(spec["id"])
            if prop.kind == "band":  # an empty node at its fixed end
                at = np.array(node.get("translation", (0.0, 0.0, 0.0))) if node is not None else None
                if at is None or abs(at - low).max() > tolerance or not stage.GetPrimAtPath(f"/Setup/{spec['id']}"):
                    problems.append(f"{name}: {spec['id']} is not where the metadata puts it")
                continue
            found = _corners(gltf, accessor, node, np.zeros(3)) if node is not None else []
            if not found:
                problems.append(f"{name}: {spec['id']} missing in the GLB")
            else:
                lo, hi = np.min([f[0] for f in found], axis=0), np.max([f[1] for f in found], axis=0)
                if abs(lo - low).max() > tolerance or abs(hi - high).max() > tolerance:
                    problems.append(f"{name}: {spec['id']} is not where the metadata puts it in the GLB")
            prim = stage.GetPrimAtPath(f"/Setup/{spec['id']}")
            if not prim:
                problems.append(f"{name}: {spec['id']} missing in the USDZ")
                continue
            box = UsdGeom.Imageable(prim).ComputeWorldBound(0, "default").ComputeAlignedRange()
            if (
                abs(np.array(box.GetMin()) - low).max() > tolerance
                or abs(np.array(box.GetMax()) - high).max() > tolerance
            ):
                problems.append(f"{name}: {spec['id']} is not where the metadata puts it in the USDZ")
    return not problems, "; ".join(problems) or f"{len(meta['setups'])} setups, each prop at its place in both files"


def check_usd_skinning(variant="full"):
    """OpenUSD's own skinning of the USDZ must reproduce the reference positions."""
    from pxr import Usd, UsdGeom, UsdSkel

    meta, ref = _metadata(), _reference(variant)
    spec = _variant(meta, variant)
    stage = Usd.Stage.Open(str(DIST / FILES[variant]["usdz"]))
    paths = [j["path"] for j in meta["joints"]]
    skel_prim = stage.GetPrimAtPath("/Figure/Rig/Skel")
    if list(UsdSkel.Skeleton(skel_prim).GetJointsAttr().Get()) != paths:
        return False, "USD joints differ from the metadata"
    layer_prim = {layer["id"]: layer["usdPrim"] for layer in spec["layers"]}
    meshes = [UsdGeom.Mesh(stage.GetPrimAtPath(prim)) for prim in layer_prim.values()]
    if not all(meshes) or {mesh.GetDoubleSidedAttr().Get() for mesh in meshes} != {spec.get("doubleSided", False)}:
        return False, f"meshes {sorted(layer_prim.values())} missing or not double-sided as the metadata says"
    cache = UsdSkel.Cache()
    root = UsdSkel.Root(stage.GetPrimAtPath("/Figure/Rig"))
    cache.Populate(root, Usd.PrimDefaultPredicate)
    skel_query = cache.GetSkelQuery(UsdSkel.Skeleton(skel_prim))
    clips = {c["name"]: c for c in meta["clips"]}
    worst = 0.0
    for sample in ref["vertexSamples"]:
        time = (clips[sample["clip"]]["usdStart"] + sample["time"]) * stage.GetTimeCodesPerSecond()
        prim = stage.GetPrimAtPath(layer_prim[sample["layer"]])
        skinning = cache.GetSkinningQuery(prim)
        xforms = skel_query.ComputeSkinningTransforms(time)
        points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        skinning.ComputeSkinnedPoints(xforms, points, time)
        got = np.array(points)[sample["indices"]]
        worst = max(worst, float(np.linalg.norm(got - np.array(sample["positions"]), axis=1).max()))
    return worst <= ref["tolerance"], f"max deviation {worst * 1000:.4f} mm over {len(ref['vertexSamples'])} samples"


def check_blender_import(variant="full"):
    """Blender's glTF importer must reproduce the reference positions when it plays the clips."""
    import bpy

    from .. import blender_ops

    ref = _reference(variant)
    blender_ops.reset_scene()
    bpy.context.scene.render.fps = pose.FPS
    bpy.ops.import_scene.gltf(filepath=str(DIST / FILES[variant]["glb"]))
    armature = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    mesh = next(o for o in bpy.context.scene.objects if o.type == "MESH")
    gltf, accessor = read_glb(DIST / FILES[variant]["glb"])
    offsets, total = {}, 0
    for primitive in gltf["meshes"][0]["primitives"]:
        offsets[primitive["extras"]["layer"]] = total
        total += len(accessor(primitive["attributes"]["POSITION"]))
    if len(mesh.data.vertices) != total:
        return False, f"importer changed the vertex count ({len(mesh.data.vertices)} vs {total})"
    actions = {a.name: a for a in bpy.data.actions}
    # the importer also puts every clip on an NLA track; mute them so only the chosen action plays
    for track in armature.animation_data.nla_tracks:
        track.mute = True
    worst = 0.0
    for sample in ref["vertexSamples"]:
        action = actions.get(sample["clip"])
        if action is None:
            return False, f"no action for clip {sample['clip']} (found {sorted(actions)})"
        for bone in armature.pose.bones:  # Blender keeps the last pose of bones the next action does not key
            bone.rotation_quaternion, bone.location = (1, 0, 0, 0), (0, 0, 0)
        armature.animation_data.action = action
        armature.animation_data.action_slot = action.slots[0]
        bpy.context.scene.frame_set(int(round(sample["time"] * pose.FPS)))
        evaluated = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
        co = np.empty(len(evaluated.data.vertices) * 3, np.float32)
        evaluated.data.vertices.foreach_get("co", co)
        world = np.array(evaluated.matrix_world)
        points = co.reshape(-1, 3)[np.array(sample["indices"]) + offsets[sample["layer"]]]
        points = blender_ops._from_blender(points @ world[:3, :3].T + world[:3, 3])
        worst = max(worst, float(np.linalg.norm(points - np.array(sample["positions"]), axis=1).max()))
    return worst <= ref["tolerance"], f"max deviation {worst * 1000:.4f} mm over {len(ref['vertexSamples'])} samples"


def check_external(name, path, summary):
    """Result of a runtime check that another tool wrote to build/verify/."""
    if not path.exists():
        return None, f"not run ({path.relative_to(ROOT)} missing)"
    data = json.load(open(path))
    return bool(data.get("ok")), summary(data)
