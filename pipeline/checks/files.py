import json
import shutil
import struct
import subprocess

import numpy as np

from .. import blender, export_glb, fixtures, meshops, metadata, parallel, pose, props, reduce
from ..paths import DIST, NAME, ROOT

FILES = {"full": {"glb": f"{NAME}.glb", "glbMeshopt": f"{NAME}.meshopt.glb", "usdz": f"{NAME}.usdz"},
         "lite": metadata.lite_files(NAME)}  # fmt: skip
VALIDATOR = ROOT / "tools" / "validate-gltf.mjs"
# limits for a release build: the figure's files, and those beside them (ADR 45) by their entry in the metadata
# four layers, and a part for each limb whose shapes no other needs (ADR 62): muscles of arms and legs, tendons of legs
BUDGET = {"triangles": 215_000, "joints": 128, "influences": 4, "draw_calls": 10,
          "glb_mb": 9.0, "glb_meshopt_mb": 2.1, "usdz_mb": 9.0}  # fmt: skip
BESIDE = {
    "face": {"triangles": 50_000, "draw_calls": 4, "glb_mb": 1.8, "glb_meshopt_mb": 0.35, "usdz_mb": 1.1},
    "complete": {"triangles": 265_000, "draw_calls": 10, "glb_mb": 10.8, "usdz_mb": 10.1},
}
LITE_BUDGET = {"triangles": 45_000, "joints": 128, "influences": 4, "draw_calls": 1,
               "glb_mb": 2.6, "glb_meshopt_mb": 0.9, "usdz_mb": 5.0, "usdz_noclips_mb": 3.0}  # fmt: skip
COMPONENT = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_glb(path):
    data = open(path, "rb").read()
    magic, version, _ = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError("not a glTF 2 binary")
    json_len = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20 : 20 + json_len])
    binary = data[20 + json_len + 8 :]

    def read(view, offset, kind, count):
        start = gltf["bufferViews"][view].get("byteOffset", 0) + offset
        return np.frombuffer(binary, COMPONENT[kind], count, start)

    def accessor(index):
        a = gltf["accessors"][index]
        width = WIDTH[a["type"]]
        if "bufferView" in a:
            view, kind = gltf["bufferViews"][a["bufferView"]], a["componentType"]
            stride = view["byteStride"] // np.dtype(COMPONENT[kind]).itemsize if "byteStride" in view else width
            array = read(a["bufferView"], a.get("byteOffset", 0), kind, a["count"] * stride)
            array = array.reshape(-1, stride)[:, :width]
        else:  # nothing but 0 where nothing else is said
            array = np.zeros(a["count"] * width, COMPONENT[a["componentType"]])
        array = array.reshape(a["count"], width)
        if some := a.get("sparse"):
            array, at, values = array.copy(), some["indices"], some["values"]
            rows = read(at["bufferView"], at.get("byteOffset", 0), at["componentType"], some["count"])
            found = read(values["bufferView"], values.get("byteOffset", 0), a["componentType"], some["count"] * width)
            array[rows.astype(np.int64)] = found.reshape(-1, width)
        if a.get("normalized"):
            array = np.maximum(array.astype(float) / np.iinfo(array.dtype).max, -1.0)
        return array if width > 1 else array[:, 0]

    return gltf, accessor


def glb_parts(gltf):
    """[(id of the part in the metadata, its primitive)] in their order: the layers of the figure's mesh, then the
    meshes of the parts that have shapes."""
    first, *beside = gltf["meshes"]
    layers = [(p["extras"]["layer"], p) for p in first["primitives"]]
    return layers + [(mesh["name"], p) for mesh in beside for p in mesh["primitives"]]


def glb_bind(gltf, accessor, primitive):
    """Linear part of the mesh's bind in the figure, including its units and any reflection (row vectors)."""
    mesh = next(i for i, m in enumerate(gltf["meshes"]) if primitive in m["primitives"])
    skin = next(n["skin"] for n in gltf["nodes"] if n.get("mesh") == mesh)
    return accessor(gltf["skins"][skin]["inverseBindMatrices"])[0].reshape(4, 4)[:3, :3]


def glb_shares(path):
    """{clip name: {part with shapes: how much of each the clip takes (F, k)}} at every frame, as `glb_clips`."""
    gltf, accessor = read_glb(path)
    counts = {mesh["name"]: len(mesh["weights"]) for mesh in gltf["meshes"] if "weights" in mesh}
    clips = {}
    for animation in gltf.get("animations", ()):
        found, end = {}, 0.0
        for channel in animation["channels"]:
            sampler = animation["samplers"][channel["sampler"]]
            times = accessor(sampler["input"]).astype(np.float64)
            end = max(end, times[-1])
            if channel["target"]["path"] == "weights":
                name = gltf["nodes"][channel["target"]["node"]]["name"]
                found[name] = times, accessor(sampler["output"]).astype(np.float64).reshape(len(times), counts[name])
        at = np.arange(round(end * pose.FPS) + 1) / pose.FPS
        clips[animation["name"]] = {name: reduce.sample_translations(*own, at) for name, own in found.items()}
    return clips


def glb_clips(path):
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


def _reference():
    return json.load(open(fixtures.reference_path("full")))


def _variant(meta, variant):
    """The metadata's entry of a variant: `files`, `layers` and, for the lighter one, `doubleSided`."""
    return meta if variant == "full" else meta["variants"][variant]


def expected_cells(meta, variant):
    """Cells the variant's mesh carries: its structures' and its patches'."""
    own = {layer["id"] for layer in meta["layers"]}  # the face lies in a file of its own
    there = [s for s in meta["structures"] if s["layer"] in own and s.get("part", s["layer"]) in own]
    shown = {s["cell"] for s in there if variant in s.get("variants", ["full"])}
    return shown | {p["cell"] for p in meta.get("patches", ()) if variant in p["variants"]}


def setup_paths(kind):
    return {name: DIST / setup["files"][kind] for name, setup in _metadata()["setups"].items()}


def with_full(kind):
    meta = _metadata()
    return [*(DIST / meta[key]["files"][kind] for key in BESIDE if key in meta), *setup_paths(kind).values()]


def check_gltf_validator():
    paths = [DIST / FILES["full"]["glb"], *with_full("glb")]
    run = subprocess.run(["node", str(VALIDATOR), *map(str, paths)], cwd=ROOT, capture_output=True, text=True)
    lines = [line for line in run.stdout.splitlines() if not line.startswith("  ")]
    first = lines[0] if lines else run.stderr.strip()
    bad = []
    if run.returncode != 0:
        for path, line in zip(paths, lines):
            if ": 0 errors, 0 warnings," not in line:
                bad.append(path.relative_to(DIST).as_posix())
        if not bad:
            bad = [paths[0].relative_to(DIST).as_posix()]
    return not bad, f"{first}; {len(paths) - 1} files with it" + (f"; failed: {', '.join(bad)}" if bad else "")


def _cell_ranges(meta):
    return {layer["id"]: [layer["cells"], *layer.get("moreCells", ())] for layer in meta["layers"]}


def check_glb_structure():
    meta = _metadata()
    gltf, accessor = read_glb(DIST / FILES["full"]["glb"])
    problems = []
    layers, primitives = zip(*glb_parts(gltf))
    if list(layers) != [layer["id"] for layer in spec["layers"]]:
        problems.append(f"primitive layers {layers} differ from the metadata")
    named = {mesh["name"]: mesh["extras"]["targetNames"] for mesh in gltf["meshes"] if "weights" in mesh}
    if named != {layer["id"]: layer["shapes"] for layer in spec["layers"] if "shapes" in layer}:
        problems.append("the morph targets are not the shapes that the metadata names")
    seen_cells, triangles = set(), 0
    ranges = _cell_ranges(meta)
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
    if sided != {False}:
        problems.append("materials are double-sided")
    expected = expected_cells(meta)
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
    keys = {"glb": "glb_mb", "glbMeshopt": "glb_meshopt_mb", "usdz": "usdz_mb", "usdzNoClips": "usdz_noclips_mb"}
    sizes = {key: (DIST / files[kind]).stat().st_size / 1e6 for kind, key in keys.items() if kind in files}
    gltf, _ = read_glb(DIST / files["glb"])
    drawn = [primitive for _, primitive in glb_parts(gltf)]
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


def check_usd_checker():
    tool = shutil.which("usdchecker")
    figures = [DIST / path for key, path in FILES[variant].items() if key.startswith("usdz")]  # the lighter has two
    more = with_full("usdz") if variant == "full" else []
    paths = [*figures, *more]
    if not tool:
        from pxr import Usd, UsdValidation

        checks = UsdValidation.ValidationRegistry().GetOrLoadAllValidators()
        context = UsdValidation.ValidationContext(checks)
        problems = []
        for path in paths:
            for error in context.Validate(Usd.Stage.Open(str(path))):
                problems.append(f"{path.name}: {error.GetErrorAsString()}")
        return not problems, "; ".join(problems) or (
            f"{len(checks)} OpenUSD validators on {len(paths)} files (usdchecker --arkit unavailable)"
        )
    results = parallel.tmap(
        lambda path: subprocess.run([tool, "--arkit", str(path)], capture_output=True, text=True), paths
    )
    bad = [
        p.relative_to(DIST).as_posix() for p, r in zip(paths, results) if r.returncode != 0 or "Success" not in r.stdout
    ]
    last = ((results[0].stdout + results[0].stderr).strip().splitlines() or ["no output"])[-1]
    return not bad, f"{last} {len(paths) - 1} files with it" + (f"; failed: {', '.join(bad)}" if bad else "")


def _corners(gltf, accessor, node, at):
    at = at + np.array(node.get("translation", (0.0, 0.0, 0.0)))
    found = []
    if "mesh" in node:
        V = accessor(gltf["meshes"][node["mesh"]]["primitives"][0]["attributes"]["POSITION"])
        found.append((at + V.min(0), at + V.max(0)))
    for child in node.get("children", ()):
        found += _corners(gltf, accessor, gltf["nodes"][child], at)
    return found


def check_setup_files():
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
            if not len(drawn):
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


def _blended(skeleton, skinning, points, time):
    """Moves the points of a mesh by its blend shapes, as OpenUSD does before it skins them."""
    from pxr import UsdSkel

    shares = skeleton.GetAnimQuery().ComputeBlendShapeWeights(time)
    mapper = skinning.GetBlendShapeMapper()
    if mapper is not None and not mapper.IsNull():  # the animation has the shapes of every part
        shares = mapper.Remap(shares)
    query = UsdSkel.BlendShapeQuery(UsdSkel.BindingAPI(skinning.GetPrim()))
    found = query.ComputeSubShapeWeights(shares)
    rows, offsets = query.ComputeBlendShapePointIndices(), query.ComputeSubShapePointOffsets()
    query.ComputeDeformedPoints(*found, rows, offsets, points)


def check_usd_skinning(variant="full"):
    """OpenUSD's own skinning of the USDZ must reproduce the reference positions."""
    from pxr import Usd, UsdGeom, UsdSkel, Vt

    meta, ref = _metadata(), _reference()
    stage = Usd.Stage.Open(str(DIST / FILES["full"]["usdz"]))
    paths = [j["path"] for j in meta["joints"]]
    skel_prim = stage.GetPrimAtPath("/Figure/Rig/Skel")
    if list(UsdSkel.Skeleton(skel_prim).GetJointsAttr().Get()) != paths:
        return False, "USD joints differ from the metadata"
    layer_prim = {layer["id"]: layer["usdPrim"] for layer in meta["layers"]}
    meshes = [UsdGeom.Mesh(stage.GetPrimAtPath(prim)) for prim in layer_prim.values()]
    if not all(meshes) or any(mesh.GetDoubleSidedAttr().Get() for mesh in meshes):
        return False, f"meshes {sorted(layer_prim.values())} missing or double-sided"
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
        if skinning.HasBlendShapes():
            _blended(skel_query, skinning, points, time)
        skinning.ComputeSkinnedPoints(xforms, points, time)
        got = np.array(points)[sample["indices"]]
        worst = max(worst, float(np.linalg.norm(got - np.array(sample["positions"]), axis=1).max()))
    return worst <= ref["tolerance"], f"max deviation {worst * 1000:.4f} mm over {len(ref['vertexSamples'])} samples"


def _layers(meta, key):
    if key != "complete":
        return meta[key]["layers"]
    face = {layer["with"]: layer["triangles"] for layer in meta["face"]["layers"]}
    head = {s["layer"]: s["triangles"] for s in meta["structures"] if s["id"] in meta["face"]["replaces"]}
    whole = {
        layer["id"]: layer | {"triangles": layer["triangles"] + face.get(layer["id"], 0) - head.get(layer["id"], 0)}
        for layer in meta["layers"]
    }
    return [whole[name] for name in meta["complete"]["layers"]]


def _cells_in(meta, key, layer):
    """The cells in a part of these files: those of its structures, and of its patches where it is no part of a face."""
    name, structures, by_id = layer["id"], meta["structures"], {s["id"]: s for s in meta["structures"]}
    if key == "face":
        return {s["cell"] for s in structures if s.get("part") == name}
    limbs = {layer["id"] for layer in meta["layers"]}
    part = lambda s: s["part"] if s.get("part") in limbs else s["layer"]  # noqa: E731
    there = [s for s in structures if part(s) == name and "full" in s.get("variants", ["full"])]
    patches = [p for p in meta.get("patches", ()) if "full" in p["variants"] and part(by_id[p["covering"]]) == name]
    return {s["cell"] for s in there if s["id"] not in meta["face"]["replaces"]} | {p["cell"] for p in patches}


def _beside(meta, key):
    """(what the GLB of `face` or `complete` holds, {layer id: {attribute or "F": array}}, and what is wrong
    with it and its USDZ): its parts, joints, weights and cells as the metadata says, the same points in both files."""
    from pxr import Usd, UsdGeom, UsdSkel

    entry, layers, problems = meta[key], _layers(meta, key), []
    gltf, accessor = read_glb(DIST / entry["files"]["glb"])
    parts = {
        part: {name: accessor(index) for name, index in p["attributes"].items()}
        | {"F": accessor(p["indices"]).astype(np.int64).reshape(-1, 3)}
        for part, p in glb_parts(gltf)
    }
    if list(parts) != [layer["id"] for layer in layers]:
        return {}, [f"its parts {list(parts)} differ from the metadata"]
    for name, primitive in glb_parts(gltf):
        parts[name]["POSITION"] = parts[name]["POSITION"] @ glb_bind(gltf, accessor, primitive)
    if [gltf["nodes"][j]["name"] for j in gltf["skins"][0]["joints"]] != [j["name"] for j in meta["joints"]]:
        problems.append("its joints differ from the full model's")
    stage = Usd.Stage.Open(str(DIST / entry["files"]["usdz"]))
    sided = {material["name"]: bool(material.get("doubleSided", False)) for material in gltf["materials"]}
    for layer in layers:
        part, name = parts[layer["id"]], layer["id"]
        cells = set(np.unique(np.floor(part["TEXCOORD_0"][:, 0] * meta["palette"]["cells"]).astype(int)).tolist())
        expected = _cells_in(meta, key, layer)
        if cells != expected or len(part["F"]) != layer["triangles"]:
            problems.append(f"{name}: cells {sorted(cells ^ expected)} or {len(part['F'])} triangles differ")
        if np.abs(part["WEIGHTS_0"].sum(1) - 1).max() > 1e-5:
            problems.append(f"{name}: weights do not sum to 1")
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(layer["usdPrim"]))
        if not mesh or {mesh.GetDoubleSidedAttr().Get(), sided[name]} != {layer.get("doubleSided", False)}:
            problems.append(f"{name}: not drawn from the sides the metadata says")
        points = np.array(mesh.GetPointsAttr().Get() or []) if mesh else np.zeros(0)
        if mesh:
            bind = np.array(UsdSkel.BindingAPI(mesh.GetPrim()).GetGeomBindTransformAttr().Get())
            points = points @ bind[:3, :3] + bind[3, :3]
        if points.shape != part["POSITION"].shape or np.abs(points - part["POSITION"]).max() > 1e-6:
            problems.append(f"{name}: the USDZ's points differ")
    return parts, problems


def _triangles(*sets):
    corners = [np.concatenate([part["POSITION"][part["F"]] for part in parts]) for parts in sets]
    at = meshops.places(np.concatenate(corners).reshape(-1, 3))[1].reshape(-1, 3)
    at, places = np.take_along_axis(at, (at.argmin(axis=1)[:, None] + np.arange(3)) % 3, axis=1), at.max() + 1
    return np.split(at @ [places**2, places, 1], np.cumsum([len(c) for c in corners])[:-1])


def check_beside():
    meta, problems, held = _metadata(), [], {}
    for key in BESIDE:
        held[key], found = _beside(meta, key)
        problems += [f"{key}: {problem}" for problem in found]
    if problems:
        return False, "; ".join(problems)
    gltf, accessor = read_glb(DIST / meta["files"]["glb"])
    figure = {
        part: {
            "POSITION": accessor(p["attributes"]["POSITION"]) @ glb_bind(gltf, accessor, p),
            "F": accessor(p["indices"]).reshape(-1, 3),
        }
        for part, p in glb_parts(gltf)
    }
    sets = figure.values(), held["face"].values(), [figure["shell"]], held["complete"].values()
    own, face, smooth, whole = (np.unique(found) for found in _triangles(*sets))
    if twice := len(np.intersect1d(own, face)):
        problems.append(f"{twice} triangles lie in the files of both figure and face")
    if not np.array_equal(whole, np.setdiff1d(np.union1d(own, face), smooth)):
        problems.append("the complete model does not hold what the others do but for the smooth head")
    detail = ", ".join(f"{key} {sum(len(p['F']) for p in parts.values())}" for key, parts in held.items())
    return not problems, "; ".join(problems) or f"triangles: {detail}; none twice in figure and face"


def check_smooth_head():
    from .. import meshops

    meta = _metadata()
    gltf, accessor = read_glb(DIST / meta["files"]["glb"])
    shell = next(p for p in gltf["meshes"][0]["primitives"] if p["extras"]["layer"] == "shell")
    F = accessor(shell["indices"]).astype(np.int64).reshape(-1, 3)
    if meshops.edge_stats(F) != (0, 0):
        return False, "head: not closed"
    return True, f"{len(F)} triangles, closed; takes the place of the face"


def check_blender_import(variant="full"):
    """Blender's glTF importer must reproduce the reference positions when it plays the clips."""
    import bpy

    from .. import blender_ops

    ref = _reference(variant)
    blender_ops.reset_scene()
    bpy.context.scene.render.fps = pose.FPS
    bpy.ops.import_scene.gltf(filepath=str(DIST / FILES[variant]["glb"]))
    armature = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    gltf, accessor = read_glb(DIST / FILES[variant]["glb"])
    shares, objects = glb_shares(DIST / FILES[variant]["glb"]), {}
    first, offsets, totals = gltf["meshes"][0]["name"], {}, {}
    for part, primitive in glb_parts(gltf):
        name = part if "targets" in primitive else first  # the figure's own layers are one mesh
        offsets[part] = name, totals.get(name, 0)
        totals[name] = totals.get(name, 0) + len(accessor(primitive["attributes"]["POSITION"]))
    for o in bpy.context.scene.objects:
        if o.type == "MESH":
            objects[o.name] = o
            for key in o.data.shape_keys.key_blocks if o.data.shape_keys else ():
                key.slider_min, key.slider_max = -10, 10
    if found := {name for name, total in totals.items() if len(objects[name].data.vertices) != total}:
        return False, f"importer changed the vertex count of {sorted(found)}"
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
        frame = int(round(sample["time"] * pose.FPS))
        bpy.context.scene.frame_set(frame)
        name, offset = offsets[sample["layer"]]
        mesh = objects[name]
        if name in shares[sample["clip"]]:
            for key, value in zip(mesh.data.shape_keys.key_blocks[1:], shares[sample["clip"]][name][frame]):
                key.value = value
        evaluated = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
        co = np.empty(len(evaluated.data.vertices) * 3, np.float32)
        evaluated.data.vertices.foreach_get("co", co)
        world = np.array(evaluated.matrix_world)
        points = co.reshape(-1, 3)[np.array(sample["indices"]) + offset]
        points = blender_ops._from_blender(points @ world[:3, :3].T + world[:3, 3])
        worst = max(worst, float(np.linalg.norm(points - np.array(sample["positions"]), axis=1).max()))
    return worst <= ref["tolerance"], f"max deviation {worst * 1000:.4f} mm over {len(ref['vertexSamples'])} samples"


def check_external(path, summary):
    if not path.exists():
        return None, f"not run ({path.relative_to(ROOT)} missing)"
    data = json.load(open(path))
    return bool(data.get("ok")), summary(data)
