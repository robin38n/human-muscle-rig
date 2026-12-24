"""Checks on the release files: the glTF validator, GLB structure, budgets, usdchecker, the skinning in OpenUSD and
Blender against the reference, the setup files, and the runtime checks other tools write to build/verify/."""

import json
import shutil
import struct
import subprocess

import numpy as np
from scipy.spatial import cKDTree

from .. import export_glb, fixtures, metadata, parallel, pose, props, reduce
from ..paths import DIST, NAME, ROOT

FILES = {"full": {"glb": f"{NAME}.glb", "glbMeshopt": f"{NAME}.meshopt.glb", "usdz": f"{NAME}.usdz"},
         "lite": metadata.lite_files(NAME)}  # fmt: skip
# limits for a release build: the figure's files, and those beside them (ADR 45, 44) by their entry in the metadata
BUDGET = {"triangles": 215_000, "joints": 128, "influences": 4, "draw_calls": 4,
          "glb_mb": 9.0, "glb_meshopt_mb": 2.1, "usdz_mb": 8.5}  # fmt: skip
BESIDE = {
    "face": {"triangles": 50_000, "draw_calls": 4, "glb_mb": 1.8, "glb_meshopt_mb": 0.35, "usdz_mb": 1.1},
    "cover": {"triangles": 285_000, "draw_calls": 4, "glb_mb": 20.0, "glb_meshopt_mb": 4.3, "usdz_mb": 15.8},
    "complete": {"triangles": 545_000, "draw_calls": 7, "glb_mb": 30.0, "usdz_mb": 24.8},
}
# the lighter model (ADR 2, D5); GLB and USDZ 2.6 MB by the owner for the cut outlines (ADR 23); meshopt
# GLB 0.75 and USDZ 3.8 MB with the clips of the 52 joints that move collarbone, blade and the muscles across the
# shoulder (ADR 9), on the full model's skeleton of 128: 0.8 MB in either model's USDZ, which stores every frame's
# turns and places as they are; the USDZ without the timeline 3.0 MB
LITE_BUDGET = {"triangles": 45_000, "joints": 128, "influences": 4, "draw_calls": 1,
               "glb_mb": 2.6, "glb_meshopt_mb": 0.75, "usdz_mb": 3.8, "usdz_noclips_mb": 3.0}  # fmt: skip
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

    def read(a, count, component, width):
        """`count` values of `width` numbers that `a`, an accessor or a part of a sparse one, says where to find."""
        start = gltf["bufferViews"][a["bufferView"]].get("byteOffset", 0) + a.get("byteOffset", 0)
        array = np.frombuffer(binary, COMPONENT[component], count * width, start)
        return array.reshape(count, width) if width > 1 else array

    def accessor(index):
        a = gltf["accessors"][index]
        width = WIDTH[a["type"]]
        if "sparse" not in a:
            return read(a, a["count"], a["componentType"], width)
        few, out = a["sparse"], np.zeros((a["count"], width), COMPONENT[a["componentType"]])
        at = read(few["indices"], few["count"], few["indices"]["componentType"], 1)
        out[at] = read(few["values"], few["count"], a["componentType"], width)
        return out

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
    own = {layer["id"] for layer in meta["layers"]}  # skin and fat lie in files of their own, and so does the face
    there = [s for s in meta["structures"] if s["layer"] in own and "part" not in s]
    shown = {s["cell"] for s in there if variant in s.get("variants", ["full"])}
    return shown | {p["cell"] for p in meta.get("patches", ()) if variant in p["variants"]}


def setup_paths(kind):
    """Paths of the setup files of one kind (glb or usdz), by setup name."""
    return {name: DIST / setup["files"][kind] for name, setup in _metadata()["setups"].items()}


def with_full(kind):
    """Paths of the files of one kind (glb or usdz) that go with the full model: those beside it and the setups."""
    meta = _metadata()
    return [*(DIST / meta[key]["files"][kind] for key in BESIDE), *setup_paths(kind).values()]


def check_gltf_validator(variant="full"):
    """The validator on the figure and, with the full model, on what goes with it: the files beside it and every setup
    file; the detail is the figure's line."""
    paths = [DIST / FILES[variant]["glb"], *(with_full("glb") if variant == "full" else ())]
    run = subprocess.run(
        ["node", "tools/validate-gltf.mjs", *map(str, paths)], cwd=ROOT, capture_output=True, text=True
    )
    lines = [line for line in run.stdout.splitlines() if not line.startswith("  ")]
    first = lines[0] if lines else run.stderr.strip()
    bad = []
    if run.returncode != 0:
        for path, line in zip(paths, lines):
            if ": 0 errors, 0 warnings," not in line:
                bad.append(path.relative_to(DIST).as_posix())
        if not bad:
            bad = [paths[0].relative_to(DIST).as_posix()]
    more = f"; {len(paths) - 1} files with it" if variant == "full" else ""
    return not bad, f"{first}{more}" + (f"; failed: {', '.join(bad)}" if bad else "")


def _cell_ranges(meta):
    """{layer id: its ranges of palette cells} of the full model's layers and the cover's."""
    layers = [*meta["layers"], *meta["cover"]["layers"]]
    return {layer["id"]: [layer["cells"], *layer.get("moreCells", ())] for layer in layers}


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
    ranges = _cell_ranges(meta)  # the lighter model's one layer has the cells of all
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
        own = ranges.get(layer, [(0, meta["palette"]["cells"] - 1)])
        if not np.any([(cells >= lo) & (cells <= hi) for lo, hi in own], axis=0).all():
            problems.append(f"{layer}: palette cells outside {', '.join(f'{lo}-{hi}' for lo, hi in own)}")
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


def _weighed(files):
    """{what a budget may name: what these files have of it}."""
    keys = {"glb": "glb_mb", "glbMeshopt": "glb_meshopt_mb", "usdz": "usdz_mb", "usdzNoClips": "usdz_noclips_mb"}
    sizes = {key: (DIST / files[kind]).stat().st_size / 1e6 for kind, key in keys.items() if kind in files}
    gltf, _ = read_glb(DIST / files["glb"])
    drawn = gltf["meshes"][0]["primitives"]
    triangles = sum(gltf["accessors"][primitive["indices"]]["count"] // 3 for primitive in drawn)
    return {"triangles": triangles, "draw_calls": len(drawn), "influences": 4, **sizes}


def check_budgets(variant="full"):
    meta = _metadata()
    values = _weighed(FILES[variant]) | {"joints": len(meta["joints"])}
    budget = BUDGET if variant == "full" else LITE_BUDGET
    for key, own in BESIDE.items() if variant == "full" else ():
        values |= {f"{key} {k}": v for k, v in _weighed(meta[key]["files"]).items()}
        budget = budget | {f"{key} {k}": v for k, v in own.items()}
    over = [f"{k} {values[k]:.4g} > {budget[k]}" for k in budget if values[k] > budget[k]]
    return not over, "; ".join(over) or ", ".join(f"{k} {values[k]:.4g}/{budget[k]}" for k in budget)


def check_usd_checker(variant="full"):
    tool = shutil.which("usdchecker")
    if not tool:
        return None, "usdchecker not installed (macOS only)"
    figures = [DIST / path for key, path in FILES[variant].items() if key.startswith("usdz")]  # the lighter has two
    more = with_full("usdz") if variant == "full" else []
    paths = [*figures, *more]
    results = parallel.tmap(
        lambda path: subprocess.run([tool, "--arkit", str(path)], capture_output=True, text=True), paths
    )
    bad = [
        p.relative_to(DIST).as_posix() for p, r in zip(paths, results) if r.returncode != 0 or "Success" not in r.stdout
    ]
    last = ((results[0].stdout + results[0].stderr).strip().splitlines() or ["no output"])[-1]
    listed = f" {len(more)} files with it" if variant == "full" else ""
    return not bad, f"{last}{listed}" + (f"; failed: {', '.join(bad)}" if bad else "")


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
            drawn = prop.mesh()[0]
            node = nodes.get(spec["id"])
            if not len(drawn):  # an empty node: a band at its fixed end, a mark for a hold
                at = np.array(node.get("translation", (0.0, 0.0, 0.0))) if node is not None else None
                if at is None or abs(at - prop.at).max() > tolerance or not stage.GetPrimAtPath(f"/Setup/{spec['id']}"):
                    problems.append(f"{name}: {spec['id']} is not where the metadata puts it")
                continue
            low, high = drawn.min(axis=0), drawn.max(axis=0)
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
    from pxr import Usd, UsdGeom, UsdSkel, Vt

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
    usd_cache = UsdSkel.Cache()
    root = UsdSkel.Root(stage.GetPrimAtPath("/Figure/Rig"))
    usd_cache.Populate(root, Usd.PrimDefaultPredicate)
    skel_query = usd_cache.GetSkelQuery(UsdSkel.Skeleton(skel_prim))
    layer_data = {}
    for layer_id, prim_path in layer_prim.items():
        prim = stage.GetPrimAtPath(prim_path)
        layer_data[layer_id] = (usd_cache.GetSkinningQuery(prim), UsdGeom.Mesh(prim).GetPointsAttr().Get())
    clips = {c["name"]: c for c in meta["clips"]}
    xforms_by_time = {}
    tps = stage.GetTimeCodesPerSecond()
    worst = 0.0
    for sample in ref["vertexSamples"]:
        time = (clips[sample["clip"]]["usdStart"] + sample["time"]) * tps
        xforms = xforms_by_time.get(time)
        if xforms is None:
            xforms = xforms_by_time[time] = skel_query.ComputeSkinningTransforms(time)
        skinning, base_points = layer_data[sample["layer"]]
        points = Vt.Vec3fArray(base_points)
        skinning.ComputeSkinnedPoints(xforms, points, time)
        got = np.array(points)[sample["indices"]]
        worst = max(worst, float(np.linalg.norm(got - np.array(sample["positions"]), axis=1).max()))
    return worst <= ref["tolerance"], f"max deviation {worst * 1000:.4f} mm over {len(ref['vertexSamples'])} samples"


TIMELINE_PRIM = "/Figure/Rig/Skel/Clips"
BINDS_TIMELINE = ("/Figure/Rig/Skel", "skel:animationSource")  # the relationship that points the skeleton at it


def _equal(a, b):
    if hasattr(a, "resolvedPath"):  # an asset path: the package resolves it to where each file has it
        return hasattr(b, "resolvedPath") and a.path == b.path
    try:
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))
    except (TypeError, ValueError):
        return a == b


def usd_differences(with_timeline, without):
    """(what differs, prims and attributes compared) between a USDZ and the one written without its animation: the
    animation prim and what points the skeleton at it, and nothing else. Every other prim has the same type, kind,
    attributes with their values, relationships and applied schemas; the layers have the same metadata but the end
    time; the package has the same other files, byte for byte."""
    import zipfile

    from pxr import Usd, UsdGeom, UsdSkel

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


def check_usd_without_timeline(variant="lite"):
    """The lighter USDZ without the examples' timeline is the lighter USDZ without its animation: the same prims,
    values, layer metadata and palette image (usd_differences), and OpenUSD skins both to the same points at rest."""
    from pxr import Usd, UsdGeom, UsdSkel

    meta = _metadata()
    files = _variant(meta, variant)["files"]
    full, bare = DIST / files["usdz"], DIST / files["usdzNoClips"]
    problems, prims, attributes = usd_differences(full, bare)
    skinned = []
    for path, time in ((full, 0), (bare, 0)):  # frame 0 of the timeline is the rest pose
        stage = Usd.Stage.Open(str(path))
        cache = UsdSkel.Cache()
        cache.Populate(UsdSkel.Root(stage.GetPrimAtPath("/Figure/Rig")), Usd.PrimDefaultPredicate)
        query = cache.GetSkelQuery(UsdSkel.Skeleton(stage.GetPrimAtPath("/Figure/Rig/Skel")))
        transforms = query.ComputeSkinningTransforms(time)
        points = []
        for layer in _variant(meta, variant)["layers"]:
            prim = stage.GetPrimAtPath(layer["usdPrim"])
            moved = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            cache.GetSkinningQuery(prim).ComputeSkinnedPoints(transforms, moved, time)
            points.append(np.array(moved))
        skinned.append(np.concatenate(points))
    worst = float(np.abs(skinned[0] - skinned[1]).max())
    if worst > 1e-6:
        problems.append(f"skinned at rest the files differ by {worst} m")
    detail = f"{prims} prims and {attributes} attributes equal, skinned at rest within {worst:.1e} m"
    return not problems, "; ".join(problems[:6]) or detail


def _layers(meta, key):
    """The metadata's entries of the parts of `face`, `cover` or `complete`, in their order. The complete model's have
    the names of the layers: the figure's with the face's part of each, in place of the smooth head, and the cover's."""
    if key != "complete":
        return meta[key]["layers"]
    face = {layer["with"]: layer["triangles"] for layer in meta["face"]["layers"]}
    head = {s["layer"]: s["triangles"] for s in meta["structures"] if s["id"] in meta["face"]["replaces"]}
    whole = {
        layer["id"]: layer | {"triangles": layer["triangles"] + face.get(layer["id"], 0) - head.get(layer["id"], 0)}
        for layer in (*meta["layers"], *meta["cover"]["layers"])
    }
    return [whole[name] for name in meta["complete"]["layers"]]


def _cells_in(meta, key, layer):
    """The cells in a part of these files: those of its structures, and of its patches where it is a whole layer."""
    name, structures, by_id = layer["id"], meta["structures"], {s["id"]: s for s in meta["structures"]}
    if "replaces" in layer:  # the smooth head's skin takes the paint of the body's
        return {by_id[layer["with"]]["cell"]}
    if key == "face":
        return {s["cell"] for s in structures if s.get("part") == name}
    there = [s for s in structures if s["layer"] == name and "full" in s.get("variants", ["full"])]
    patches = [p for p in meta.get("patches", ()) if "full" in p["variants"] and by_id[p["covering"]]["layer"] == name]
    return {s["cell"] for s in there if s["id"] not in meta["face"]["replaces"]} | {p["cell"] for p in patches}


def _beside(meta, key):
    """(what the GLB of `face`, `cover` or `complete` holds, {layer id: {attribute or "F": array}}, and what is wrong
    with it and its USDZ): its parts, joints, weights and cells as the metadata says, the same points in both files."""
    from pxr import Usd, UsdGeom

    entry, layers, problems = meta[key], _layers(meta, key), []
    gltf, accessor = read_glb(DIST / entry["files"]["glb"])
    primitives = gltf["meshes"][0]["primitives"]
    parts = {
        p["extras"]["layer"]: {name: accessor(index) for name, index in p["attributes"].items()}
        | {"F": accessor(p["indices"]).astype(np.int64).reshape(-1, 3)}
        | {"morphs": [{name: accessor(index) for name, index in t.items()} for t in p.get("targets", ())]}
        for p in primitives
    }
    morphs = [morph["name"] for morph in meta["cover"]["morphs"]] if key != "face" else []
    if gltf["meshes"][0].get("extras", {}).get("targetNames", []) != morphs:
        problems.append("the morphs of its GLB are not the metadata's")
    if list(parts) != [layer["id"] for layer in layers]:
        return {}, [f"its parts {list(parts)} differ from the metadata"]
    if [gltf["nodes"][j]["name"] for j in gltf["skins"][0]["joints"]] != [j["name"] for j in meta["joints"]]:
        problems.append("its joints differ from the full model's")
    stage = Usd.Stage.Open(str(DIST / entry["files"]["usdz"]))
    over = {layer["id"] for layer in meta["cover"]["layers"]} if meta["cover"]["doubleSided"] else set()
    sided = {material["name"]: bool(material.get("doubleSided", False)) for material in gltf["materials"]}
    for layer in layers:
        part, name = parts[layer["id"]], layer["id"]
        cells = set(np.unique(np.floor(part["TEXCOORD_0"][:, 0] * meta["palette"]["cells"]).astype(int)).tolist())
        expected = _cells_in(meta, key, layer)
        if name == "hair":  # the brows are in the skin's part and in the hair's
            cells -= {s["cell"] for s in meta["structures"] if s["layer"] == layer["with"]}
        if cells != expected or len(part["F"]) != layer["triangles"]:
            problems.append(f"{name}: cells {sorted(cells ^ expected)} or {len(part['F'])} triangles differ")
        if np.abs(part["WEIGHTS_0"].sum(1) - 1).max() > 1e-5:
            problems.append(f"{name}: weights do not sum to 1")
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(layer["usdPrim"]))
        if not mesh or {mesh.GetDoubleSidedAttr().Get(), sided[name]} != {name in over}:
            problems.append(f"{name}: not drawn from the sides the metadata says")
        points = np.array(mesh.GetPointsAttr().Get() or []) if mesh else np.zeros(0)
        if points.shape != part["POSITION"].shape or np.abs(points - part["POSITION"]).max() > 1e-6:
            problems.append(f"{name}: the USDZ's points differ")
        elif not _same_morphs(stage, mesh, morphs, part["morphs"]):
            problems.append(f"{name}: the morphs of GLB and USDZ differ")
    return parts, problems


def _same_morphs(stage, mesh, names, targets):
    """Whether the blend shapes of a USD mesh are the ones `names` and move its points and their normals as the morph
    `targets` of the GLB do; a part without any has targets there that do nothing."""
    from pxr import UsdSkel

    binding = UsdSkel.BindingAPI(mesh.GetPrim())
    shapes = list(binding.GetBlendShapesAttr().Get() or [])
    if len(targets) != len(names) or shapes not in ([], names):
        return False
    if not shapes:
        return not any(values.any() for target in targets for values in target.values())
    for path, target in zip(binding.GetBlendShapeTargetsRel().GetTargets(), targets):
        one = UsdSkel.BlendShape.Get(stage, path)
        at = np.array(one.GetPointIndicesAttr().Get(), dtype=np.int64)
        for values, key in ((one.GetOffsetsAttr(), "POSITION"), (one.GetNormalOffsetsAttr(), "NORMAL")):
            moved = np.zeros_like(target[key])
            if len(at):
                moved[at] = values.Get()
            if np.abs(moved - target[key]).max() > 1e-6:
                return False
    return True


def _triangles(*sets):
    """The triangles of each set of parts as numbers: the same one where the same three places follow each other."""
    corners = [np.concatenate([part["POSITION"][part["F"]] for part in parts]) for parts in sets]
    places, at = np.unique(np.concatenate(corners).reshape(-1, 3) + 0.0, axis=0, return_inverse=True)
    at = at.reshape(-1, 3)
    at = np.take_along_axis(at, (at.argmin(axis=1)[:, None] + np.arange(3)) % 3, axis=1)
    return np.split(at @ [len(places) ** 2, len(places), 1], np.cumsum([len(c) for c in corners])[:-1])


def check_beside():
    """The files beside the figure's, each `_beside`; no face of the surface lies twice in what is meant to be loaded
    together, and the complete model holds all of it but the smooth head."""
    meta, problems, held = _metadata(), [], {}
    for key in BESIDE:
        held[key], found = _beside(meta, key)
        problems += [f"{key}: {problem}" for problem in found]
    if problems:
        return False, "; ".join(problems)
    gltf, accessor = read_glb(DIST / meta["files"]["glb"])
    figure = [
        {"POSITION": accessor(p["attributes"]["POSITION"]), "F": accessor(p["indices"]).reshape(-1, 3)}
        for p in gltf["meshes"][0]["primitives"]
    ]
    smooth = [figure[-1], *(held["cover"][layer["id"]] for layer in meta["cover"]["layers"] if "replaces" in layer)]
    sets = [figure, *([*held[key].values()] for key in ("face", "cover")), smooth, [*held["complete"].values()]]
    *apart, head, complete = map(np.unique, _triangles(*sets))
    if twice := sum(map(len, apart)) - len(np.unique(np.concatenate(apart))):
        problems.append(f"{twice} triangles lie in two of the files of figure, face and cover")
    if not np.array_equal(complete, np.setdiff1d(np.concatenate(apart), head)):
        problems.append("the complete model does not hold what the others do but for the smooth head")
    detail = ", ".join(f"{key} {sum(len(p['F']) for p in parts.values())}" for key, parts in held.items())
    return not problems, "; ".join(problems) or f"triangles: {detail}; none twice in figure, face and cover"


def check_smooth_head():
    """The head without a face (plain.py): closed as the figure has it, and as skin but for its border at the neck,
    whose points have the place and the weights of points of the neck's skin."""
    from .. import meshops

    meta, problems = _metadata(), []
    gltf, accessor = read_glb(DIST / meta["files"]["glb"])
    shell = next(p for p in gltf["meshes"][0]["primitives"] if p["extras"]["layer"] == "shell")
    if meshops.edge_stats(accessor(shell["indices"]).astype(np.int64).reshape(-1, 3)) != (0, 0):
        problems.append("head: not closed")
    cover, _ = _beside(meta, "cover")
    skin, neck = cover["head_skin"], cover["skin"]
    rim = np.unique(meshops.rim(skin["F"], len(skin["POSITION"])))
    if not len(rim):
        return False, "head_skin: no border that could lie on the neck's skin"
    apart, at = cKDTree(neck["POSITION"]).query(skin["POSITION"][rim])
    loose = 0.0
    for k, there in zip(rim, at):
        own, its = np.zeros(len(meta["joints"])), np.zeros(len(meta["joints"]))
        np.add.at(own, skin["JOINTS_0"][k], skin["WEIGHTS_0"][k])
        np.add.at(its, neck["JOINTS_0"][there], neck["WEIGHTS_0"][there])
        loose = max(loose, np.abs(own - its).max())
    if apart.max() > 1e-6 or loose > 1e-4:
        problems.append(f"head_skin: its border lies {apart.max() * 1000:.3f} mm off the neck's skin, "
                        f"its weights differ by {loose:.1e}")  # fmt: skip
    apart = [np.abs(a["POSITION"][rim] - b["POSITION"][at]).max() for a, b in zip(skin["morphs"], neck["morphs"])]
    if max(apart, default=0) > 1e-5:
        problems.append(f"head_skin: the morphs move its border up to {max(apart) * 1000:.3f} mm off the neck's skin")
    gone = sum(len(e["replaces"]) for e in (meta["face"], *meta["cover"]["layers"]) if "replaces" in e)
    detail = f"{accessor(shell['indices']).size // 3 + len(skin['F'])} triangles; {len(rim)} points on the neck's skin"
    return not problems, "; ".join(problems) or f"{detail}; {gone} structures give way to one of the two heads"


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


def check_external(path, summary):
    """Result of a runtime check that another tool wrote to build/verify/."""
    if not path.exists():
        return None, f"not run ({path.relative_to(ROOT)} missing)"
    data = json.load(open(path))
    return bool(data.get("ok")), summary(data)
