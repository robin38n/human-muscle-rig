"""Checks on the built files in dist/. Each check returns (ok, detail); `run` prints a table and fails loudly.

The skinning checks hold independent implementations (OpenUSD's UsdSkel, Blender's glTF importer,
three.js, RealityKit) to the reference positions in build/verify/reference.json. Most checks run on both
models, the full one and the lighter one (`variant` "full" or "lite", DESIGN §13.7).
"""

import json
import shutil
import struct
import subprocess

import numpy as np
from PIL import Image

from . import (
    anchors,
    cache,
    catalog,
    contact,
    export_glb,
    fixtures,
    metadata,
    parallel,
    pose,
    props,
    rays,
    reduce,
    stretch,
)
from .build import NAME
from .paths import BUILD, DIST, ROOT

FILES = {"full": {"glb": f"{NAME}.glb", "glbMeshopt": f"{NAME}.meshopt.glb", "usdz": f"{NAME}.usdz"},
         "lite": metadata.lite_files(NAME)}  # fmt: skip
# limits for a release build
BUDGET = {"triangles": 180_000, "joints": 254, "influences": 4, "draw_calls": 4, "glb_mb": 16.0, "usdz_mb": 16.0}
# the lighter model (DESIGN D5); GLB and USDZ 2.6 MB by the owner, 2026-11-25, for the cut outlines (§23)
LITE_BUDGET = {"triangles": 45_000, "joints": 76, "influences": 4, "draw_calls": 1,
               "glb_mb": 2.6, "glb_meshopt_mb": 0.6, "usdz_mb": 2.6}  # fmt: skip
STRETCH_LIMIT = (0.35, 2.8)  # a triangle whose area changes beyond this range counts as distorted
# per frame: share of triangles that may be distorted or flipped, range of per-structure volume change
LIMITS = {
    "clip": {"distorted": 0.015, "flipped": 0.008, "volume": (0.4, 2.6)},
    "pose": {"distorted": 0.02, "flipped": 0.012, "volume": (0.3, 2.6)},
}
# the lighter model, set with the owner from its first build (DESIGN §13.6): one surface stretches over armpit
# and groin where the full model's muscles pass through each other; a cell is a patch of that surface, not a
# closed solid, so there is no volume to keep
LITE_LIMITS = {"clip": {"distorted": 0.025, "flipped": 0.012}, "pose": {"distorted": 0.035, "flipped": 0.02}}
# share of the rays from outside that meet a face from behind first, in any authored pose or clip frame (§13.7)
SEE_THROUGH = {"full": 0.0015, "lite": 0.004}
# the lighter surface follows the full one: in any pose or clip frame at most FOLLOW_SHARE of its vertices move
# more than FOLLOW metres towards or away from the full model's nearest vertex, against the rest pose
FOLLOW, FOLLOW_SHARE = 0.01, 0.01  # from the first build: 0.7 % (t_pose); owner, 2026-11-19
CROSSING = 0.002  # metres a structure may sink into its neighbour before it counts
CONTACT_LIMITS = {"clip": 0.02, "pose": 0.035}  # share of the facing surface points that may cross in a frame
# metres a limb may reach into the trunk in a pose or clip frame. Upper arm and thigh rest against the body and
# both give way: the hanging upper arm reaches 17 mm into the stretched flank of the side bend. From elbow and
# knee down a limb only touches it: 9 mm where the forearm rests on that flank. Forearms that went into the
# chest at the top of the first chin-up reached 19 mm.
LIMB_LIMITS = {"upper": 0.02, "lower": 0.01}
# at the end of a joint's range: share of the triangles between it and the rest of the body that may be
# distorted or flipped. An arm straight overhead reaches 13 % and 19 %.
JOINT_LIMITS = {"distorted": 0.20, "flipped": 0.22}
# the lighter model, from its first build with a quarter in hand (owner, 2026-11-19): with the arm
# straight overhead the one surface stretches over the armpit, 29 % of the triangles round the shoulder distorted
LITE_JOINT_LIMITS = {"distorted": 0.36, "flipped": 0.22}
# rotations whose range is that of a bent joint (rig/limits.yaml): their ends are also posed with the joint bent, by
# the given angle of another of its rotations and at the far end of that one's limit
BENT = {"shin": {"rotation": ("flexion", 90)}}
# metres, for the figure on its equipment and the floor: an anchor may be this far off its target (`miss`) and
# the tissue round it this far from the prop it is held on (`gap`); the body may sink this deep into a prop
# or the floor (`sunk`), deeper where it is held, because soft tissue gives way (`pressed`); a looping clip
# ends this near to where it began (`loop`)
HOLD_LIMITS = {"miss": 0.005, "gap": 0.005, "sunk": 0.008, "pressed": 0.015, "loop": 0.001}
# the stance (DESIGN §17), metres and degrees. A foot is held flat on the floor where its heel and ball are held, each
# on the floor or by a pin that lies within `off` of it. Then heel and ball stay within `off` of the floor (the heel by
# its underside, as it rests) and within `slide` of where they were when the foot was first held so, the sole is
# turned at most `roll` off level about its length, and the knee lies at most `inside` from the line through heel and
# ball towards the body's middle and `outside` away from it. A foot that stands on the floor unheld (its lowest point
# within TOUCH) keeps heel and ball within `slide` of where they came down. `off` and `slide` are the 5 mm an anchor
# may miss its target; `roll` lifts an edge of a sole 9 cm wide by as much; the knees of a squat to thighs level on
# feet 30 degrees out lie 80 mm inside the feet's lines, of the examples' 70 mm, where the knees fallen together lay
# 179 mm; `outside`, half a foot's width, puts the knee beyond the foot's outer edge
STANCE_LIMITS = {"off": 0.005, "slide": 0.005, "roll": 3.0, "inside": 0.10, "outside": 0.05}
TOUCH = 0.01
HIGHLIGHT_MIN = 0.002  # share of an image that must show the highlight colour when a shot highlights something
# roles in the shots (DESIGN §11): the pixels in a role's hue over those the shot's geometry expects it to cover,
# seen, in every render. Measured 0.89 to 1.11 in the first build (Blender's clipped light turns some amber yellow);
# a role left unpainted or painted in another's colour keeps only the blends at its borders, under 0.1
ROLE_SHARE = (2 / 3, 1.5)
ROLE_SATURATION = 0.25  # the role colours lie at 0.47 and above, the plain layers at 0.14 and below (bone 0.12)
ROLE_VALUE = 32  # of 255: darker pixels have no hue to tell
ROLE_APART = 10.0  # degrees of hue, twice the most a renderer shifts one (RealityKit's blue): closer roles count as one
ROLE_SEEN = 0.001  # share of the image a role must cover, seen, to be judged; less is hidden from the shot's view
# colours that read clean (DESIGN §19): per structure, colouring and frame, the seen faces that stick out of their
# region (patches.Regions.judge) may cover at most this much; islands none
CLEAN_OUT = 1e-4
# outlines inside a structure at the closest view (DESIGN §23): the share of their length that strays from the outline
# averaged along itself (patches.outlines) by more than 3 mm, a step, and by more than 5 mm, a spike. Measured: the full
# model cut along its borders 7.8 % and 0.31 %, along its edges as before 18 % and 3.8 %; the lighter model cut
# 6.1 % and 0.40 %, along its edges 17 % and 3.4 %
OUTLINE_STRAY = {"steps": 0.003, "spikes": 0.005}
OUTLINE_LIMITS = {"full": {"steps": 0.09, "spikes": 0.005}, "lite": {"steps": 0.07, "spikes": 0.006}}
# the stretch (DESIGN §11): every ratio lies within STRETCH_BOUNDS in every pose, clip frame and range sweep. A line
# path shortens to 0.34 (pronator quadratus, the forearm turned in) and lengthens to 2.06 (pectoralis major's
# abdominal part, the arm overhead) in the first build; a path looping round a joint or on a wrong bone goes further
STRETCH_BOUNDS = (0.25, 2.5)
# between neighbouring clip frames and sweep steps a ratio changes smoothly: a change that halving the step
# STRETCH_HALVINGS times leaves at JUMP or more is a jump (smooth changes shrink below 1e-5 by then)
JUMP = 0.005
STRETCH_HALVINGS = 16
SWEEP_STEPS = 12  # from rest to the end of each range sweep
NEUTRAL = ("rest", "stand")  # poses that stretch nothing (stretch.STRETCHED)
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


def check_setup_files():
    """Every setup file holds the props of the metadata, each at its place and of its size, in both formats."""
    from pxr import Usd, UsdGeom

    meta = _metadata()
    problems, tolerance = [], 1e-6
    for name, setup in meta["setups"].items():
        gltf, accessor = read_glb(DIST / setup["files"]["glb"])
        nodes = {n["name"]: n for n in gltf["nodes"]}
        stage = Usd.Stage.Open(str(DIST / setup["files"]["usdz"]))
        for spec in setup["props"]:
            prop = props.load({name: {"props": [spec]}})[name][spec["id"]]
            low, high = np.array(prop.at) - prop.half, np.array(prop.at) + prop.half
            node = nodes.get(spec["id"])
            if node is None or "mesh" not in node:
                problems.append(f"{name}: {spec['id']} missing in the GLB")
            else:
                V = accessor(gltf["meshes"][node["mesh"]]["primitives"][0]["attributes"]["POSITION"])
                at = np.array(node["translation"])
                if abs(at + V.min(0) - low).max() > tolerance or abs(at + V.max(0) - high).max() > tolerance:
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

    from . import blender_ops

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


def deformation(m, q, around=None):
    """One posed frame: shares of distorted and flipped triangles, and the volume change of every structure.

    With `around` (joint indices) only the tissue between those joints and the rest of the body counts:
    triangles that neither follow them fully nor not at all.
    """
    from . import meshops

    matrices = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q))
    distorted = flipped = total = 0
    volume = {}
    for layer in m.layers.values():
        V0 = layer.V.astype(np.float64)
        V1 = pose.skin(V0, layer.joints, layer.weights, matrices)
        F = layer.F.astype(np.int64)
        a0, a1 = meshops.face_areas(V0, F), meshops.face_areas(V1, F)
        ok = a0 > 1e-6  # ignore triangles under 1 mm2: their ratio is noise
        if around is not None:
            share = (layer.weights * np.isin(layer.joints, around)).sum(axis=1)[F]
            ok &= (share.max(axis=1) > 0.05) & (share.min(axis=1) < 0.95)
        ratio = a1[ok] / a0[ok]
        distorted += int(((ratio < STRETCH_LIMIT[0]) | (ratio > STRETCH_LIMIT[1])).sum())
        total += int(ok.sum())
        # a triangle that turns against its rest normal (rotated with its dominant joint) has flipped
        n0 = np.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]])
        n1 = np.cross(V1[F[:, 1]] - V1[F[:, 0]], V1[F[:, 2]] - V1[F[:, 0]])
        R = matrices[layer.joints[F[:, 0], 0], :3, :3]
        flipped += int((np.einsum("ij,ij->i", np.einsum("nij,nj->ni", R, n0), n1)[ok] < 0).sum())
        # volume per structure (all meshes are closed, so the signed volume is meaningful)
        cells = layer.cell[F[:, 0]]
        vol0 = np.bincount(cells, np.einsum("ij,ij->i", V0[F[:, 0]], np.cross(V0[F[:, 1]], V0[F[:, 2]])))
        vol1 = np.bincount(cells, np.einsum("ij,ij->i", V1[F[:, 0]], np.cross(V1[F[:, 1]], V1[F[:, 2]])))
        for cell in np.flatnonzero(vol0):
            volume[int(cell)] = float(vol1[cell] / vol0[cell])
    return distorted / max(total, 1), flipped / max(total, 1), volume


def check_deformation(m, clips, motion, limits=LIMITS):
    """Triangle distortion, flips and per-structure volume change in sampled clip frames and in every pose.

    Linear blend skinning always folds a little tissue on the inside of a bend, so the limits are
    fractions of all triangles rather than zero; a weighting bug exceeds them by orders of magnitude.
    The poses go to the end of the range of motion and get wider limits than the clips. Limits without
    `volume` (the lighter model's) leave the volume out.
    """
    cell_name = {i.cell: i.id for i in m.instances}
    frames = [
        ("clip", f"{clip['name']} frame {frame}", clip["rotations"][frame])
        for clip in clips
        for frame in range(0, len(clip["times"]), 6)
    ]
    frames += [("pose", f"pose {name}", motion.local(name)[0]) for name in motion.poses]
    worst = {kind: {"distorted": (0.0, ""), "flipped": (0.0, ""), "volume": (1.0, "")} for kind in limits}
    for kind, where, q in frames:
        distorted, flipped, volume = deformation(m, q)
        w = worst[kind]
        if distorted > w["distorted"][0]:
            w["distorted"] = (distorted, where)
        if flipped > w["flipped"][0]:
            w["flipped"] = (flipped, where)
        cell = max(volume, key=lambda c: abs(np.log(max(volume[c], 1e-9))))
        if abs(np.log(max(volume[cell], 1e-9))) > abs(np.log(w["volume"][0])):
            w["volume"] = (volume[cell], f"{cell_name.get(cell, f'cell {cell}')} in {where}")
    problems, details = [], []
    for kind, limit in limits.items():
        w = worst[kind]
        if w["distorted"][0] > limit["distorted"]:
            problems.append(f"{kind}s: too many distorted triangles")
        if w["flipped"][0] > limit["flipped"]:
            problems.append(f"{kind}s: too many flipped triangles")
        if "volume" in limit and not limit["volume"][0] <= w["volume"][0] <= limit["volume"][1]:
            problems.append(f"{kind}s: volume change out of range")
        volume = f", worst volume x{w['volume'][0]:.2f} ({w['volume'][1]})" if "volume" in limit else ""
        details.append(
            f"{kind}s: distorted {w['distorted'][0]:.2%} ({w['distorted'][1]}), flipped {w['flipped'][0]:.2%} "
            f"({w['flipped'][1]}){volume}"
        )
    return not problems, "; ".join(problems + details)


class Contacts:
    """Surface points of different structures that face each other in the rest pose, followed through poses.

    A point and its partner, which lies within `reach` on its outer side, should keep that order. Where
    the partner ends up below the point's surface, one structure has sunk into the other (or a bone
    shows through the tissue lying on it). Bone against bone is left out: that is what joints do.
    """

    def __init__(self, m, reach=0.004):
        from scipy.spatial import cKDTree

        from . import meshops

        layers = list(m.layers.values())
        self.m = m
        self.V = np.concatenate([la.V for la in layers]).astype(np.float64)
        self.joints = np.concatenate([la.joints for la in layers])
        self.weights = np.concatenate([la.weights for la in layers])
        self.cell = np.concatenate([la.cell for la in layers])
        offsets = np.cumsum([0] + [len(la.V) for la in layers[:-1]])
        self.F = np.concatenate([la.F.astype(np.int64) + o for la, o in zip(layers, offsets)])
        bone = np.concatenate([np.full(len(la.V), la.name == "bones") for la in layers])
        distance, index = cKDTree(self.V).query(self.V, k=12, distance_upper_bound=reach)
        partner = np.full(len(self.V), -1)
        for k in range(11, 0, -1):  # nearest last, so it wins
            j = np.where(np.isfinite(distance[:, k]), index[:, k], 0)
            ok = np.isfinite(distance[:, k]) & (self.cell[j] != self.cell) & ~(bone & bone[j])
            partner[ok] = j[ok]
        a = np.flatnonzero(partner >= 0)
        b = partner[a]
        normals = meshops.vertex_normals(self.V, self.F)
        outside = np.einsum("ij,ij->i", self.V[b] - self.V[a], normals[a]) > -0.0005
        self.a, self.b = a[outside], b[outside]

    def crossed(self, q):
        """Per pair: how far (metres) the partner lies below the point's surface in a pose; 0 where it does not."""
        from . import meshops

        sk = self.m.skeleton
        P = pose.skin(self.V, self.joints, self.weights, pose.skin_matrices(sk, pose.world_matrices(sk, q)))
        between = P[self.b] - P[self.a]
        gap = np.einsum("ij,ij->i", between, meshops.vertex_normals(P, self.F)[self.a])
        still_facing = np.linalg.norm(between, axis=1) < 0.02
        return np.where(still_facing, np.maximum(-gap, 0.0), 0.0)


def check_contacts(m, clips, motion):
    """Neighbouring structures keep their order in every pose and clip: none sinks into the next."""
    contacts = Contacts(m)
    name = {i.cell: i.id for i in m.instances}
    frames = [
        ("clip", f"{clip['name']} frame {frame}", clip["rotations"][frame])
        for clip in clips
        for frame in range(0, len(clip["times"]), 6)
    ]
    frames += [("pose", f"pose {pose_name}", motion.local(pose_name)[0]) for pose_name in motion.poses]
    worst = {kind: (0.0, "", "") for kind in CONTACT_LIMITS}
    for kind, where, q in frames:
        depth = contacts.crossed(q)
        bad = depth > CROSSING
        if bad.mean() > worst[kind][0]:
            pairs = {}
            for a, b in zip(contacts.cell[contacts.a[bad]], contacts.cell[contacts.b[bad]]):
                pairs[(a, b)] = pairs.get((a, b), 0) + 1
            a, b = max(pairs, key=pairs.get)
            worst[kind] = (float(bad.mean()), where, f"mostly {name[int(a)]} through {name[int(b)]}")
    problems = [f"{kind}s: too many crossings" for kind, limit in CONTACT_LIMITS.items() if worst[kind][0] > limit]
    detail = "; ".join(f"{kind}s: {worst[kind][0]:.2%} of the facing points cross ({worst[kind][1]}, {worst[kind][2]})"
                       for kind in CONTACT_LIMITS)  # fmt: skip
    return not problems, "; ".join(problems + [f"{len(contacts.a)} facing points; {detail}"])


class Limbs:
    """How deep the surface points of the limbs (`limbs` in joints.yaml) reach into the trunk in a pose.

    The body is filled in the rest pose on a lattice, and each filled cell goes to the trunk or a limb by its
    nearest vertex; the trunk's cells keep their depth below its surface. A posed limb point is taken back
    into the rest pose by the skinning of the trunk point nearest to it and reads the depth there. Points
    within `joined` of the limb's joint are left out: there limb and trunk are one piece of tissue. Each
    point belongs to the upper part (the limb's joint: upper arm, thigh) or to the lower part (all below it).
    """

    def __init__(self, m, spacing=0.004, step=3):
        from scipy import ndimage
        from scipy.spatial import cKDTree

        from . import voxel

        sk = m.skeleton
        layers = list(m.layers.values())
        V = np.concatenate([la.V for la in layers]).astype(np.float64)
        joints = np.concatenate([la.joints for la in layers])
        weights = np.concatenate([la.weights for la in layers]).astype(np.float64)
        offsets = np.cumsum([0] + [len(la.V) for la in layers[:-1]])
        F = np.concatenate([la.F.astype(np.int64) + o for la, o in zip(layers, offsets)])
        in_limbs = np.zeros(len(V))
        points, lower = [], []
        for name, spec in (sk.config.get("limbs") or {}).items():
            for joint in sk.joints(name):
                j = sk.index(joint)
                upper = {j, *sk.eases.get(j, ())}
                limb = set(upper)
                for k, parent in enumerate(sk.parents):  # parents come before their children
                    if parent in limb:
                        limb.add(k)
                share = (weights * np.isin(joints, sorted(limb))).sum(axis=1)
                in_limbs += share
                apart = np.linalg.norm(V - sk.positions[j], axis=1) > (spec or {}).get("joined", 0.0)
                mine = np.flatnonzero((share > 0.5) & apart)
                points.append(mine)
                lower.append((weights[mine] * np.isin(joints[mine], sorted(limb - upper))).sum(axis=1) > 0.5)
        trunk = in_limbs < 0.5
        self.grid = voxel.Grid.around(V.min(0), V.max(0), spacing, pad=2)
        filled = np.argwhere(ndimage.binary_fill_holes(voxel.voxelize(V, F, self.grid)))
        nearest = cKDTree(V).query(self.grid.world(filled))[1]
        solid = np.zeros(self.grid.shape, bool)
        solid[tuple(filled[trunk[nearest]].T)] = True
        self.depth_field = ndimage.distance_transform_edt(solid) * spacing
        # farther than this from all trunk tissue a point lies outside the trunk: no place in it is deeper
        self.reach = float(self.depth_field.max()) + 0.02
        self.skeleton = m.skeleton
        self.V, self.joints, self.weights = V, joints, weights
        self.cell = np.concatenate([la.cell for la in layers])
        self.trunk = np.flatnonzero(trunk)[::step]  # enough to find the nearest trunk tissue and how it moved
        self.points = np.concatenate(points)
        self.lower = np.concatenate(lower)

    def depth(self, q):
        """Per limb point (`points`): how deep (metres) it lies in the trunk for local joint rotations; 0 outside."""
        from scipy import ndimage
        from scipy.spatial import cKDTree

        sk = self.skeleton
        matrices = pose.skin_matrices(sk, pose.world_matrices(sk, q))

        def moved(pick):
            M = np.einsum("nk,nkij->nij", self.weights[pick], matrices[self.joints[pick]])
            return M, np.einsum("nij,nj->ni", M[:, :3, :3], self.V[pick]) + M[:, :3, 3]

        T, at = moved(self.trunk)
        _, P = moved(self.points)
        distance, nearest = cKDTree(at).query(P, distance_upper_bound=self.reach)
        near = np.isfinite(distance)
        M = T[nearest[near]]
        back = np.linalg.solve(M[:, :3, :3], (P[near] - M[:, :3, 3])[..., None])[..., 0]
        out = np.zeros(len(P))
        out[near] = ndimage.map_coordinates(self.depth_field, self.grid.index(back).T, order=1, cval=0.0)
        return out


def check_limbs(m, clips, motion):
    """No limb reaches into the trunk, in any frame of a clip or any pose: an arm may rest on the body, not enter it."""
    limbs = Limbs(m)
    name = {i.cell: i.id for i in m.instances}
    frames = [(f"{clip['name']} frame {f}", clip["rotations"][f]) for clip in clips for f in range(len(clip["times"]))]
    frames += [(f"pose {pose_name}", motion.local(pose_name)[0]) for pose_name in motion.poses]
    worst = dict.fromkeys(LIMB_LIMITS, (0.0, ""))
    for where, q in frames:
        depth = limbs.depth(q)
        for part, own in (("upper", ~limbs.lower), ("lower", limbs.lower)):
            k = int(np.argmax(np.where(own, depth, 0.0)))
            if depth[k] > worst[part][0]:
                worst[part] = (float(depth[k]), f"{where}, {name.get(int(limbs.cell[limbs.points[k]]), 'a limb')}")
    problems = [
        f"{worst[part][1]} {worst[part][0] * 1000:.1f} mm in the trunk (limit {limit * 1000:g})"
        for part, limit in LIMB_LIMITS.items()
        if worst[part][0] > limit
    ]
    detail = (
        f"{len(frames)} poses and frames; upper arm and thigh at most {worst['upper'][0] * 1000:.1f} mm in the trunk "
        f"({worst['upper'][1]}), from elbow and knee down {worst['lower'][0] * 1000:.1f} mm ({worst['lower'][1]})"
    )
    return not problems, "; ".join(problems + [detail])


def outside_limits(motion, ranges):
    """Every angle a pose gives that leaves the range of motion: the poses that ship and those that are only keys."""
    outside = []
    for name, spec in motion.poses.items():
        for joint, rotations in motion.angles(spec, f"pose {name}").items():
            for rotation, angle in rotations.items():
                low, high = ranges.get(joint, {}).get(rotation, {}).get("limit", (-np.inf, np.inf))
                if not low <= angle <= high:
                    outside.append(f"pose {name}: {joint}.{rotation} {angle:g} outside {low:g}..{high:g}")
    return outside


def check_limits(m, motion, joint_limits=JOINT_LIMITS, bent=BENT, trunk=False):
    """Every pose stays inside the range of motion, and the tissue round each joint holds at both ends of it. With
    `trunk`, the rotations of a limb's own joints also keep its upper arm or thigh out of the trunk there (the upper
    arm lay 51 mm in the head at abduction 180).

    A clip only ever passes through its key poses, so the keys count as poses here, public or not. A rotation of
    `bent` is posed at its ends alone and with its joint bent as well.
    """
    from . import limits

    sk = m.skeleton
    ranges = limits.load(sk)
    outside = outside_limits(motion, ranges)
    used = {key[1] for clip in motion.clips.values() for key in clip["keys"]}
    worst = {"distorted": (0.0, ""), "flipped": (0.0, ""), "trunk": (0.0, "")}
    limbs, moved = (Limbs(m) if trunk else None), set()
    for name in sk.config.get("limbs") or {}:  # an arm from the upper arm down, a leg from the thigh
        moved |= {sk.index(joint) for joint in sk.joints(name)}
    for k, parent in enumerate(sk.parents):  # parents come before their children
        if parent in moved:
            moved.add(k)
    for joint, rotations in ranges.items():
        if joint.endswith("_l"):  # the mirror image of the right side
            continue
        j = sk.index(joint)
        limb = {j, *sk.eases.get(j, ())}
        for k, parent in enumerate(sk.parents):  # parents come before their children
            if parent in limb:
                limb.add(k)
        for rotation, r in rotations.items():
            bends = [{}]
            if (bend := bent.get(joint[:-2] if joint.endswith("_r") else joint, {}).get(rotation)) is not None:
                other, angle = bend
                bends += [{other: angle}, {other: max(rotations[other]["limit"], key=abs)}]
            for angle in r["limit"]:
                if not angle:
                    continue
                for bend in bends:
                    where = f"{joint}.{rotation} {angle:g}" + "".join(f" {k} {v:g}" for k, v in bend.items())
                    q = motion.solve({joint: {rotation: angle, **bend}}, where)
                    distorted, flipped, _ = deformation(m, q, sorted(limb))
                    if distorted > worst["distorted"][0]:
                        worst["distorted"] = (distorted, where)
                    if flipped > worst["flipped"][0]:
                        worst["flipped"] = (flipped, where)
                    if limbs is not None and j in moved:
                        depth = float(np.max(np.where(limbs.lower, 0.0, limbs.depth(q))))
                        if depth > worst["trunk"][0]:
                            worst["trunk"] = (depth, where)
    broken = [key for key in joint_limits if worst[key][0] > joint_limits[key]]
    detail = (
        f"{len(motion.poses)} poses, {len(used)} of them keys of clips; {sum(len(r) for r in ranges.values())} "
        f"rotations; round the joint at most {worst['distorted'][0]:.1%} "
        f"distorted ({worst['distorted'][1]}) and {worst['flipped'][0]:.1%} flipped ({worst['flipped'][1]})"
    )
    if limbs is not None:
        detail += f"; upper arm and thigh at most {worst['trunk'][0] * 1000:.1f} mm in the trunk ({worst['trunk'][1]})"
        if worst["trunk"][0] > LIMB_LIMITS["upper"]:
            broken.append("trunk")
    problems = outside + [
        f"upper arm or thigh {worst[key][0] * 1000:.1f} mm in the trunk at {worst[key][1]}"
        if key == "trunk"
        else f"too many {key} triangles at {worst[key][1]}"
        for key in broken
    ]
    return not problems, "; ".join(problems + [detail])


class Surface:
    """Every vertex of a model, for the figure against its equipment and the floor.

    A sample of every third vertex saw 3 mm of a muscle that stood 9 mm into a wall. All vertices are posed
    as one sparse product per frame: their weighted rest positions times the stacked skin matrices.
    """

    def __init__(self, m):
        from scipy import sparse

        layers = list(m.layers.values())
        self.joints = np.concatenate([la.joints for la in layers])
        self.weights = np.concatenate([la.weights for la in layers]).astype(np.float64)
        n, k = self.joints.shape
        homogeneous = np.concatenate([np.concatenate([la.V for la in layers]), np.ones((n, 1))], axis=1)
        columns = self.joints[:, :, None].astype(np.int64) * 4 + np.arange(4)
        values = self.weights[:, :, None] * homogeneous[:, None, :]
        shape = (n, 4 * len(m.skeleton.names))
        self.blend = sparse.csr_matrix((values.ravel(), columns.ravel(), np.arange(n + 1) * 4 * k), shape=shape)

    def posed(self, matrices):
        """Positions (n, 3) for skin matrices (J, 4, 4)."""
        return self.blend @ matrices[:, :3, :].transpose(0, 2, 1).reshape(-1, 3)


def against_props(m, body, q, root, setup, held):
    """One placed frame against its equipment and the floor.

    body: a Surface; setup: {id: Prop}; held: [(Anchor, Target, id of the prop it is held on, `floor`, or None
    for a pin)]. Returns the worst of each measure of HOLD_LIMITS as {measure: (metres, what)}, and the anchors
    that are held beyond the end of their prop.
    """
    sk = m.skeleton
    world = pose.world_matrices(sk, q, root)
    P = body.posed(pose.skin_matrices(sk, world))
    worst = dict.fromkeys(("miss", "gap", "sunk", "pressed"), (0.0, ""))
    beyond, soft = [], {}  # soft: per prop, the surface points of what is held on it

    def note(measure, metres, what):
        if metres > worst[measure][0]:
            worst[measure] = (float(metres), what)

    def depth(on):
        return -P[:, 1] if on == props.FLOOR else -setup[on].distance(P)

    for anchor, target, on in held:
        at = anchor.at(sk, m.layers, world, target)
        note("miss", target.miss(at), f"{anchor.name} off {on or 'its pin'}")
        if on is None:
            continue
        region = (body.weights * np.isin(body.joints, anchor.region)).sum(axis=1) > 0.5
        soft[on] = soft.get(on, False) | region
        if on != props.FLOOR and not setup[on].carries(target, at):
            beyond.append(f"{anchor.name} beyond the end of {on}")
        if anchor.joint is not None and region.any():  # a region by itself rests on its plane: that is its miss
            note("gap", -depth(on)[region].max(), f"{anchor.name} from {on}")
    for on in (props.FLOOR, *setup):
        held_here = soft.get(on, np.zeros(len(P), bool))
        if not held_here.all():
            note("sunk", depth(on)[~held_here].max(), f"into {on}")
        if held_here.any():
            note("pressed", depth(on)[held_here].max(), f"into {on} where it holds")
    return worst, beyond


def against_body(m, layers, world, touches):
    """Places held on the same body in one posed frame: {measure: (metres, what)} for "miss" (a held point from the
    surface its target rests with, or from the target's point) and "pressed" (how far the held part's tissue lies
    under the target's surface, along the target's facing), and the touches whose places face away from each other.

    layers: of the model judged; world: pose.world_matrices; touches: [(Anchor, Anchor it is held on)].
    """
    sk = m.skeleton
    worst, away = dict.fromkeys(("miss", "pressed"), (0.0, "")), []
    for held, on in touches:
        at = held.at(sk, layers, world)
        contact = on.surface(sk, layers, world) if on.region else on.at(sk, layers, world)[None]
        gap = np.linalg.norm(contact - at, axis=1)
        if gap.min() > worst["miss"][0]:
            worst["miss"] = (float(gap.min()), f"{held.name} off {on.name}")
        if on.facing is None:
            continue
        normal = world[on.joint, :3, :3] @ np.asarray(on.facing)
        if held.facing is not None and normal @ (world[held.joint, :3, :3] @ np.asarray(held.facing)) > 0:
            away.append(f"{held.name} faces away from {on.name}")
        if held.region:
            c = contact[np.argmin(gap)]
            tissue = held.surface(sk, layers, world)
            tissue = tissue[np.linalg.norm(tissue - c, axis=1) < 0.03]
            depth = float(np.max(-(tissue - c) @ normal, initial=0.0))
            if depth > worst["pressed"][0]:
                worst["pressed"] = (depth, f"{held.name} into {on.name}")
    return worst, away


def written(m, variant="full"):
    """What `check_anchors` judges, read from dist/: (anchors by name, setups by name, poses, clips) of the metadata
    and the GLB of `variant`. The clips' rotations are those of the written animations."""
    meta = _metadata()
    sk = m.skeleton
    index = {name: j for j, name in enumerate(sk.names)}
    poses = []
    for name, entry in meta["poses"].items():
        q = np.tile(pose.IDENTITY, (len(sk.names), 1))
        for joint, rotation in entry["rotations"].items():
            q[index[joint]] = rotation
        poses.append((f"pose {name}", q, np.array(entry["rootTranslation"]), entry.get("setup"), entry.get("hold")))
    baked = glb_clips(DIST / FILES[variant]["glb"])
    clips = [(c["name"], *baked[c["name"]], c.get("holds", ()), c.get("setup"), c["loop"]) for c in meta["clips"]]
    return anchors.listed(sk, meta["anchors"]), props.load(meta["setups"]), poses, clips


def check_anchors(m, named, setups, poses, clips, shown=None):
    """Held anchors stay on their targets, and the body stays out of the equipment and the floor.

    named: {name: Anchor}, those of `m`, the full model, which places the figure; setups: {name: {id: Prop}};
    poses: [(where, q, root, setup name, hold)], holds in the metadata's form; clips: [(name, rotations, root, holds,
    setup name, loops)] with the clip's `holds`. The surface against props and floor is that of `shown` (default
    `m`). `written` reads all of it from dist/.
    """
    sk = m.skeleton
    body = Surface(shown or m)
    worst = dict.fromkeys(HOLD_LIMITS, (0.0, ""))
    beyond, frames, with_holds = [], 0, 0

    def judge(where, q, root, setup, held, touches=()):
        nonlocal frames, with_holds
        found, off = against_props(m, body, q, root, setups.get(setup, {}), held)
        if touches:
            on_body, away = against_body(m, (shown or m).layers, pose.world_matrices(sk, q, root), touches)
            found = {k: max(v, on_body.get(k, (0.0, "")), key=lambda e: e[0]) for k, v in found.items()}
            off = [*off, *away]
        for measure, (metres, what) in found.items():
            if metres > worst[measure][0]:
                worst[measure] = (metres, f"{where}: {what}")
        beyond.extend(f"{where}: {what}" for what in off)
        frames += 1
        with_holds += bool(held or touches)

    def posed(q, root):
        return body.posed(pose.skin_matrices(sk, pose.world_matrices(sk, q, root)))

    for where, q, root, setup, hold in poses:
        hold = {a: h for a, h in (hold or {}).items() if h["kind"] != anchors.PIN}
        targets = anchors.held(hold, named)
        held = [(anchor, target, hold[anchor.name]["prop"]) for anchor, target in targets.items()]
        judge(where, q, root, setup, held, anchors.touches(hold, named))
    for name, rotations, root, holds, setup, loops in clips:
        held = anchors.held_frames(sk, m.layers, rotations, root, holds, named)
        touching = anchors.touch_frames(holds, named, len(rotations))
        for f in range(len(rotations)):
            judge(f"{name} frame {f}", rotations[f], root[f], setup, held[f], touching[f])
        # where the body is, not only the root: holds may turn the root as well
        apart = float(np.linalg.norm(posed(rotations[-1], root[-1]) - posed(rotations[0], root[0]), axis=1).max())
        apart = apart if loops else 0.0
        if apart > worst["loop"][0]:
            worst["loop"] = (apart, f"{name} ends away from where it began")
    problems = beyond[:5] + [
        f"{worst[measure][1]} by {worst[measure][0] * 1000:.1f} mm (limit {limit * 1000:g})"
        for measure, limit in HOLD_LIMITS.items()
        if worst[measure][0] > limit
    ]

    def mm(measure):
        return f"{worst[measure][0] * 1000:.1f} mm" + (f" ({worst[measure][1]})" if worst[measure][0] >= 5e-5 else "")

    detail = f"{with_holds} of {frames} poses and frames held"
    if with_holds:
        detail += f"; anchors at most {mm('miss')} off, held tissue {mm('gap')} away and {mm('pressed')} pressed in"
    detail += f"; body at most {mm('sunk')} into a prop or the floor; loops close to {mm('loop')}"
    return not problems, "; ".join(problems + [detail])


class Feet:
    """Both feet of a posed figure against the floor: heel and ball, the sole's roll, the knee beside the foot's line,
    the heel's underside and the lowest point of the foot.

    The points come from the anchors (`heel_r`, `ball_r` and the left twins); the heel's underside and the foot's
    surface from the model `shown`, every vertex of the part.
    """

    SIDES = ("_r", "_l")

    def __init__(self, m, named, shown=None):
        sk = m.skeleton
        self.sk = sk
        self.pelvis = sk.index("pelvis")
        self.sides = {}
        for side in self.SIDES:
            heel, ball = named["heel" + side], named["ball" + side]
            foot = [sk.index(f"foot{side}"), sk.index(f"toes{side}")]
            point = sk.positions[heel.joint] + np.asarray(heel.offset)
            under, sole = [], []
            for layer in (shown or m).layers.values():
                for picks, own in ((under, anchors.bound_to(layer, heel.region) &
                                    (np.linalg.norm(layer.V - point, axis=1) < heel.within)),
                                   (sole, anchors.bound_to(layer, foot))):  # fmt: skip
                    picks.append((layer.V[own].astype(np.float64), layer.joints[own], layer.weights[own]))
            self.sides[side] = {
                "heel": heel, "ball": ball, "shin": sk.index(f"shin{side}"), "foot": foot[0],
                "across": pose.across(sk, heel, ball),
                "under": [np.concatenate(p) for p in zip(*under)], "sole": [np.concatenate(p) for p in zip(*sole)],
            }  # fmt: skip

    def measure(self, q, root, side):
        """{heel, ball: points (3,); low: heights of the heel's underside and of the ball; roll: degrees the sole
        is turned off level about its length; knee: metres the knee lies from the foot's line towards the body's
        middle (negative: away from it); touch: height of the lowest point of the foot}"""
        s, sk = self.sides[side], self.sk
        world = pose.world_matrices(sk, q, root)
        matrices = pose.skin_matrices(sk, world)
        heel, ball = (
            world[a.joint, :3, :3] @ np.asarray(a.offset) + world[a.joint, :3, 3] for a in (s["heel"], s["ball"])
        )
        across = world[s["foot"], :3, :3] @ s["across"]
        along = (ball - heel) * [1.0, 0.0, 1.0]
        normal = np.cross([0.0, 1.0, 0.0], along / np.linalg.norm(along))
        inward = world[self.pelvis, :3, 0] * (1.0 if side == "_r" else -1.0)  # the pelvis's x points to the body's left
        normal *= 1.0 if normal @ inward >= 0 else -1.0
        return {
            "heel": heel,
            "ball": ball,
            "low": (pose.skin(*s["under"], matrices)[:, 1].min(), ball[1]),
            "roll": float(np.degrees(np.arcsin(min(1.0, abs(across[1]))))),
            "knee": float((world[s["shin"], :3, 3] - heel) @ normal),
            "touch": float(pose.skin(*s["sole"], matrices)[:, 1].min()),
        }


def flat_on_floor(entries, side):
    """Whether the heel and ball of a side are held flat on the floor: each on the floor, or by a pin that lies within
    STANCE_LIMITS["off"] of it. entries: {anchor name: (Target, prop id or None for a pin)}."""
    for part in ("heel", "ball"):
        target, prop = entries.get(part + side, (None, None))
        if target is None:
            return False
        on_floor = target.kind == "plane" and prop == props.FLOOR
        pinned = prop is None and target.kind == "point" and abs(target.point[1]) <= STANCE_LIMITS["off"]
        if not (on_floor or pinned):
            return False
    return True


def stance(m, named, poses, clips, shown=None):
    """The worst of each measure of STANCE_LIMITS as {measure: (value, where)}, and how many feet it judged.

    poses: [(where, q, root, hold)], holds in the metadata's form; clips: [(name, rotations, root, holds)] with the
    clip's `holds`. The anchors are those of `m`, which places the figure; the surface is that of `shown`.
    """
    feet = Feet(m, named, shown)
    worst = dict.fromkeys(STANCE_LIMITS, (0.0, ""))
    judged = 0

    def note(measure, value, where):
        if value > worst[measure][0]:
            worst[measure] = (float(value), where)

    def slide(got, start):
        return max(np.linalg.norm((got[p] - start[p]) * [1.0, 0.0, 1.0]) for p in ("heel", "ball"))

    def judge(where, got, start=None):
        nonlocal judged
        judged += 1
        note("off", max(abs(v) for v in got["low"]), where)
        note("roll", got["roll"], where)
        note("inside", got["knee"], where)
        note("outside", -got["knee"], where)
        if start is not None:
            note("slide", slide(got, start), where)

    for where, q, root, hold in poses:
        targets = anchors.held({a: h for a, h in (hold or {}).items() if h["kind"] != anchors.PIN}, named)
        entries = {a.name: (t, hold[a.name].get("prop")) for a, t in targets.items()}
        for side in Feet.SIDES:
            if flat_on_floor(entries, side):
                judge(f"{where}, {side[1:]} foot", feet.measure(q, root, side))
    for name, rotations, root, holds in clips:
        frames = anchors.held_frames(m.skeleton, m.layers, rotations, root, holds, named)
        for side in Feet.SIDES:
            start = free = None  # where the foot was when it was first held flat, or came down unheld
            for f in range(len(rotations)):
                entries = {a.name: (t, prop) for a, t, prop in frames[f]}
                got = feet.measure(rotations[f], root[f], side)
                where = f"{name} frame {f}, {side[1:]} foot"
                if flat_on_floor(entries, side):
                    start, free = start or got, None
                    judge(where, got, start)
                    continue
                start = None
                foot_held = any(a.endswith(side) and a.startswith(("heel", "ball", "toes")) for a in entries)
                if foot_held or got["touch"] > TOUCH:
                    free = None
                    continue
                free = free or got
                note("slide", slide(got, free), where)
    return worst, judged


def stance_detail(worst, judged):
    """(ok, detail) of `stance`'s result."""

    def show(measure, value):
        return f"{value:.1f} degrees" if measure == "roll" else f"{value * 1000:.1f} mm"

    problems = [
        f"{worst[k][1]}: {k} {show(k, worst[k][0])} (limit {show(k, limit)})"
        for k, limit in STANCE_LIMITS.items()
        if worst[k][0] > limit
    ]
    detail = f"{judged} feet held flat on the floor in poses and frames; " + ", ".join(
        f"{k} {show(k, worst[k][0])}" + (f" ({worst[k][1]})" if worst[k][1] else "") for k in STANCE_LIMITS
    )
    return not problems, "; ".join(problems + [detail])


def check_stance(m, variant="full", shown=None):
    """Feet held flat on the floor stay flat and in place, the knees over them; feet standing unheld do not slide.

    Judged from what was written to dist/, as `check_anchors` reads it: the anchors are those of `m`, the full model;
    the surface (the heel's underside, what touches the floor) that of `shown`, whose GLB of `variant` gives the clips.
    """
    meta = _metadata()
    sk = m.skeleton
    named = anchors.listed(sk, meta["anchors"])
    index = {name: j for j, name in enumerate(sk.names)}
    poses = []
    for name, entry in meta["poses"].items():
        q = np.tile(pose.IDENTITY, (len(sk.names), 1))
        for joint, rotation in entry["rotations"].items():
            q[index[joint]] = rotation
        poses.append((f"pose {name}", q, np.array(entry["rootTranslation"]), entry.get("hold")))
    baked = glb_clips(DIST / FILES[variant]["glb"])
    clips = [(c["name"], *baked[c["name"]], c.get("holds", ())) for c in meta["clips"]]
    return stance_detail(*stance(m, named, poses, clips, shown))


def check_symmetry(m, patches=()):
    """Every left structure is the exact mirror image of its right twin: positions and weights. So is every
    patch (`patches` of the metadata) on a left structure."""
    worst = 0.0
    twins = [(s.cell, s.id) for s in catalog.load() if s.paired]
    twins += [(p["cell"], f"patch {p['cell']}") for p in patches if p["covering"].endswith("_r")]
    for layer in m.layers.values():
        cells = np.unique(layer.cell)
        for cell, what in twins:
            if cell not in cells:
                continue
            right, left = layer.cell == cell, layer.cell == cell + 1
            if right.sum() != left.sum():
                return False, f"{what}: sides differ in vertex count"
            mirrored = layer.V[left] * np.array([-1, 1, 1], np.float32)
            worst = max(
                worst,
                float(np.abs(mirrored - layer.V[right]).max()),
                float(np.abs(layer.weights[left] - layer.weights[right]).max()),
            )
    return worst < 1e-6, f"max left/right difference {worst:.2e}"


def highlight_fraction(pixels):
    """Share of clearly red pixels in an RGB image (the shots highlight in red)."""
    r, g, b = (pixels[..., i].astype(int) for i in range(3))
    return float(((r > 90) & (r * 10 > g * 17) & (r * 10 > b * 17)).mean())


def check_highlights():
    """A shot that highlights something must show it, in every renderer and every mode, on both models."""
    spec = json.load(open(BUILD / "verify" / "shots.json"))
    seen, missing = 0, []
    for sources, shots in ((contact.SOURCES, spec["shots"]), (contact.LITE_SOURCES, spec.get("lite", ()))):
        for (title, folder), shot in ((source, shot) for source in sources for shot in shots):
            path = folder / f"{shot['name']}.png"
            if not shot["highlightCells"] or not path.exists():
                continue
            seen += 1
            if highlight_fraction(np.asarray(Image.open(path).convert("RGB"))) < HIGHLIGHT_MIN:
                missing.append(f"{shot['name']} in {title}")
    if not seen:
        return None, "no renders found"
    return not missing, f"missing in {', '.join(missing)}" if missing else f"shown in all {seen} highlighted renders"


def hues(pixels):
    """Hue (degrees), saturation and value (0-255) of sRGB pixels (..., 3). Shading that darkens a colour keeps its
    hue and saturation; a light that whitens it keeps its hue."""
    c = np.asarray(pixels, float)
    high, low = c.max(-1), c.min(-1)
    span = np.maximum(high - low, 1e-9)
    r, g, b = np.moveaxis(c, -1, 0)
    hue = np.select([high == r, high == g], [(g - b) / span % 6, (b - r) / span + 2], (r - g) / span + 4) * 60
    return hue, (high - low) / np.maximum(high, 1e-9), high


def _hue_apart(a, b):
    return np.abs((np.asarray(a) - b + 180) % 360 - 180)


def role_shares(pixels, colors, expected, highlight):
    """{roles: (pixels shown in their colours, pixels expected)} of one render.

    A pixel counts for the role whose colour lies nearest to it in hue, where it is saturated enough to have one
    (ROLE_SATURATION) and not dark (ROLE_VALUE); the highlight colour competes. Roles with colours within ROLE_APART
    of each other cannot be told apart and count together: the activation roles meet in their light colour.
    colors: {role: [sRGB its structures are painted in]}; expected: {role: pixels}; highlight: sRGB.
    """
    refs = [(role, hue) for role, rgb in colors.items() for hue in hues(rgb)[0]]
    group = {role: {role} for role in colors}
    for a, hue_a in refs:
        for b, hue_b in refs:
            if group[a] is not group[b] and _hue_apart(hue_a, hue_b) < ROLE_APART:
                joined = group[a] | group[b]
                group.update(dict.fromkeys(joined, joined))
    hue, saturation, value = (x.ravel() for x in hues(pixels))
    nearest = _hue_apart(hue[:, None], np.array([h for _, h in refs] + [hues(highlight)[0]])).argmin(1)
    counts = np.bincount(nearest[(saturation >= ROLE_SATURATION) & (value >= ROLE_VALUE)], minlength=len(refs) + 1)
    out = {}
    groups = {tuple(r for r in fixtures.ROLES if r in g) for g in group.values()}
    for roles in sorted(groups, key=lambda g: fixtures.ROLES.index(g[0])):
        shown = sum(int(counts[k]) for k, (role, _) in enumerate(refs) if role in roles)
        out[roles] = (shown, sum(expected.get(role, 0) for role in roles))
    return out


def role_view(m, q, root, role_of_cell, shot, size, setup=()):
    """{role: pixels it covers, seen} in a shot: rays one pixel apart along the shot's view through the posed model
    and the props of `setup` (which hide, but have no role); the first face a ray meets from the front gives the role
    of its cell. role_of_cell: {cell: role}; size: (width, height) of the picture in pixels."""
    sk = m.skeleton
    V, J, W, F = rays.joined(m)
    cell = np.concatenate([layer.cell[layer.F[:, 0]] for layer in m.layers.values()]).astype(int)
    P = pose.skin(V, J, W, pose.skin_matrices(sk, pose.world_matrices(sk, q, root)))
    for prop in setup:
        prop_V, prop_F = prop.mesh()
        P, F = np.concatenate([P, prop_V]), np.concatenate([F, prop_F + len(P)])
        cell = np.concatenate([cell, np.full(len(prop_F), -1)])
    az, el = np.radians(shot["view"]["azimuth"]), np.radians(shot["view"]["elevation"])
    view = -np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
    face, behind = rays.first_hits(P, F, view, shot["frame"]["height"] / size[1])
    seen, count = np.unique(cell[face[~behind]], return_counts=True)
    out = {}
    for c, n in zip(seen.tolist(), count.tolist()):
        if c in role_of_cell:
            out[role_of_cell[c]] = out.get(role_of_cell[c], 0) + n
    return out


def check_roles(release, motion, patches):
    """A shot that shows roles (`use`, `stretched`) shows each in its colour, in every renderer, on both models: in
    each render the pixels in a role's hue are ROLE_SHARE of those the shot's geometry expects it to cover, seen.
    A role that covers less than ROLE_SEEN of the picture is hidden from the shot's view and named, not judged.

    patches: the metadata's, which take roles by their rule as they do in the renders.
    """
    spec = json.load(open(BUILD / "verify" / "shots.json"))
    instances = release.rigged.instances + release.lite.instances
    cell_of = {i.id: i.cell for i in instances}
    surfaces = catalog.surfaces(list({i.structure.id: i.structure for i in instances}.values()))
    # each role's ramp one constant colour, its index: role_paint then tells which role a cell shows
    index = {role: {"light": (k,) * 3, "full": (k,) * 3} for k, role in enumerate(fixtures.ROLES)}
    width, height = spec["size"]
    shares, hidden, problems, shots, renders = [], {}, [], 0, 0
    models = (("full", contact.SOURCES, spec["shots"]), ("lite", contact.LITE_SOURCES, spec["lite"]))
    for variant, sources, listed in models:
        for shot in listed:
            if not shot.get("roles"):
                continue
            lit = fixtures.painted(shot["highlightCells"], patches, cell_of, shot["mode"])  # the highlight wins
            painted = fixtures.role_paint(shot["roles"], index, patches, cell_of, surfaces)
            role_of_cell = {c: fixtures.ROLES[k[0]] for c, k in painted.items() if c not in lit}
            q, root = fixtures.shot_pose(release.rigged, release.clips, motion, shot)
            setup = motion.setups.get(shot.get("setup"), {}).values()
            expected = role_view(release.model(variant), q, root, role_of_cell, shot, (width, height), setup)
            colors = {role: [fixtures.role_color(spec["roleColors"], role, i) for i in sorted(set(by_id.values()))]
                      for role, by_id in shot["roles"].items()}  # fmt: skip
            shots += 1
            for title, folder in sources:
                path = folder / f"{shot['name']}.png"
                if not path.exists():
                    continue
                renders += 1
                pixels = np.asarray(Image.open(path).convert("RGB"))
                for roles, (shown, wanted) in role_shares(pixels, colors, expected, spec["highlightColor"]).items():
                    what = "+".join(roles)
                    if wanted < ROLE_SEEN * width * height:
                        hidden[f"{what} in {shot['name']}"] = wanted
                        continue
                    shares.append(shown / wanted)
                    if not ROLE_SHARE[0] <= shares[-1] <= ROLE_SHARE[1]:
                        problems.append(f"{shot['name']} in {title}: {what} {shares[-1]:.2f} of the pixels expected")
    if not renders:
        return None, "no renders found"
    detail = (
        f"{renders} renders of {shots} shots, {len(shares)} roles judged, each in {min(shares, default=0):.2f} to "
        f"{max(shares, default=0):.2f} of the pixels expected (limit {ROLE_SHARE[0]:.2f} to {ROLE_SHARE[1]:.2f}); "
        f"hidden from the view: {', '.join(f'{what} ({n} px)' for what, n in hidden.items()) or 'none'}"
    )
    return not problems, "; ".join(problems + [detail])


def clean_colourings(release, motion, log=print):
    """[(frame, colouring, sRGB of every palette cell)] the viewer shows (DESIGN §19): in every authored pose and clip
    frame In use with its example data, Stretched with its own stretch and both together, and the highlights of the
    shots in the normal view (colouring `highlight of <shot>`, the lighter model's shots `lite`). Frames named as in
    `see_through_frames`."""
    meta, spec = _metadata(), json.load(open(BUILD / "verify" / "shots.json"))
    sk = release.rigged.skeleton
    names = {i.id for i in release.rigged.instances}
    instances = release.rigged.instances + [i for i in release.lite.instances if i.id not in names]  # hands and feet
    cell_of = {i.id: i.cell for i in instances}
    surfaces = catalog.surfaces(list({i.structure.id: i.structure for i in instances}.values()))
    listed, ramps = meta.get("patches", ()), spec["roleColors"]
    plain = np.full((catalog.PALETTE_CELLS, 3), 200.0)
    for layer in meta["layers"]:
        plain[layer["cells"][0] : layer["cells"][1] + 1] = layer["defaultColor"]

    def painted(colors):
        out = plain.copy()
        for cell, rgb in colors.items():
            out[cell] = rgb
        return out

    poses, clips = metadata.usage(instances, motion)
    frames = [(f"pose {name}", poses.get(name)) for name in motion.poses]
    frames += [
        (f"{c['name']} frame {f}", clips.get(c["name"])) for c in release.clips for f in range(len(c["rotations"]))
    ]
    paths = stretch.listed(sk, meta["structures"])
    series = {"poses": np.array([anchors.place_pose(release.rigged, motion, name)[0] for name in motion.poses])}
    series |= {c["name"]: c["rotations"] for c in release.clips}
    ratios = np.concatenate(list(stretch_ratios(sk, paths, series, log, file="stretch-ratios-clean").values()))
    order = {i.id: n for n, i in enumerate(release.rigged.instances)}
    out = []
    for (frame, use), by_path in zip(frames, ratios):
        ratio = dict(zip(paths, by_path))
        shown = sorted((sid for sid, r in ratio.items() if r >= stretch.STRETCHED), key=order.get)
        stretched = {"stretched": {sid: round(stretch.intensity(ratio[sid]), 4) for sid in shown}} if shown else {}
        both = {**use, **stretched} if use and stretched else {}
        for colouring, roles in (("in use", use), ("stretched", stretched), ("in use and stretched", both)):
            if roles:
                out.append((frame, colouring, painted(fixtures.role_paint(roles, ramps, listed, cell_of, surfaces))))
    for variant in ("shots", "lite"):
        for shot in spec[variant]:
            if shot["mode"] == "normal" and shot["highlightCells"]:
                frame = (f"pose {shot['pose']}" if shot["pose"] else f"{shot['clip']} frame "
                         f"{round(shot['time'] * pose.FPS)}" if shot["clip"] else "pose rest")  # fmt: skip
                lit = fixtures.painted(shot["highlightCells"], listed, cell_of, shot["mode"])
                out.append((frame, f"highlight of {shot['name']}", painted(dict.fromkeys(lit, spec["highlightColor"]))))
    return out


def clean_findings(regions, colourings, fronts):
    """[(structure id, frame, colouring, areas of its islands seen, area of its faces seen that stick out)] where a
    structure shows more than one colour on the outside (`patches.Regions`) in one of the colourings. Seen: met first
    from the front by the see-through rays of the frame (fronts: {frame: packed bits})."""
    found = []
    for frame, colouring, colours in colourings:
        seen = np.unpackbits(fronts[frame], count=len(regions.cell)).astype(bool)
        found += [(name, frame, colouring, [a for a, faces in islands if seen[faces].any()],
                   float(regions.area[out[seen[out]]].sum()))
                  for name, (islands, out) in regions.judge(colours).items()]  # fmt: skip
    return found


def check_clean(regions, colourings, fronts):
    """Colours read clean (DESIGN §19): wherever a structure shows more than one colour on the outside, seen in an
    authored pose or clip frame as the viewer paints it (`clean_colourings`, `clean_findings`), it shows no island
    and its faces that stick out of their region cover at most CLEAN_OUT. Worst first."""
    from . import patches

    found = clean_findings(regions, colourings, fronts)
    bad = sorted((f for f in found if f[3] or f[4] > CLEAN_OUT), key=lambda f: (-len(f[3]), -f[4]))
    problems = [f"{name} in {frame}, {colouring}: " + ", ".join(
        ([f"{len(islands)} islands of {min(islands) * 1e4:.1f} to {max(islands) * 1e4:.1f} cm²"] if islands else [])
        + ([f"{out * 1e4:.1f} cm² sticking out"] if out > CLEAN_OUT else [])) for name, frame, colouring, islands, out
        in bad[:6]]  # fmt: skip
    worst = max(found, key=lambda f: f[4], default=("none", "", "", [], 0.0))
    detail = (
        f"{len({(f[1], f[2]) for f in found})} colourings show more than one colour in a structure, "
        f"{len({f[0] for f in found})} structures; {len(bad)} of {len(found)} judgements fail; most sticking out "
        f"{worst[4] * 1e4:.2f} cm² ({worst[0]} in {worst[1]}, {worst[2]}), limit {CLEAN_OUT * 1e4:g} cm²; islands "
        f"under {patches.ISLAND * 1e4:g} cm² none"
    )
    return not bad, "; ".join(problems + [detail])


def check_outlines(m, variant, lattice):
    """Outlines inside a structure read smooth at the closest view (DESIGN §23): of the borders between its cells on the
    outside, at most OUTLINE_LIMITS of the length strays by more than OUTLINE_STRAY from the border averaged along
    itself (`patches.outlines`)."""
    from . import patches

    found = patches.outlines(m, variant, lattice)
    stray = np.concatenate([s for s, _ in found.values()]) if found else np.zeros(0)
    shares = {kind: float((stray > d).mean()) if len(stray) else 0.0 for kind, d in OUTLINE_STRAY.items()}
    limits = OUTLINE_LIMITS[variant]
    worst = max(found, key=lambda s: (found[s][0] > OUTLINE_STRAY["spikes"]).sum(), default="none")
    kinds = ", ".join(
        f"{kind} (over {OUTLINE_STRAY[kind] * 1000:g} mm) {shares[kind]:.2%} (limit {limits[kind] * 100:g}%)"
        for kind in OUTLINE_STRAY
    )
    detail = (
        f"{len(stray) / 1000:.1f} m of outline in {len(found)} structures; {kinds}; most strays "
        f"{stray.max(initial=0) * 1000:.1f} mm, most spikes on {worst}"
    )
    return all(shares[k] <= limits[k] for k in limits), detail


def closed_manifold(V, F):
    """Problems that keep a mesh, its vertices merged by position, from being one closed 2-manifold turned
    outwards, the welded vertex count and the volume."""
    from scipy import sparse
    from scipy.sparse import csgraph

    from . import meshops

    V, F = meshops.weld(np.asarray(V, np.float64), np.asarray(F, np.int64))
    problems = []
    boundary, non_manifold = meshops.edge_stats(F)
    if boundary or non_manifold:
        problems.append(f"{boundary} open and {non_manifold} non-manifold edges")
    directed = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    if len(np.unique(directed, axis=0)) < len(directed):
        problems.append("faces turned against their neighbours")
    # round every vertex its faces make one fan: the edges across from it join up into one ring
    n, corner = len(V), F.ravel()
    ends = np.concatenate([corner * n + np.roll(F, -1, axis=1).ravel(), corner * n + np.roll(F, -2, axis=1).ravel()])
    nodes, index = np.unique(ends, return_inverse=True)
    ring = sparse.coo_matrix((np.ones(len(corner)), (index[: len(corner)], index[len(corner) :])), (len(nodes),) * 2)
    fans, used = csgraph.connected_components(ring, directed=False)[0], len(np.unique(F))
    if fans != used:
        problems.append(f"{fans - used} vertices where the faces meet in more than one fan")
    if (pieces := len(np.unique(meshops.components(F, n)))) != 1:
        problems.append(f"{pieces} separate pieces")
    if (volume := meshops.volume(V, F)) <= 0:
        problems.append("turned inwards")
    return problems, n, volume


def check_closed(m):
    """The lighter model is one closed 2-manifold, its copies at cell and patch borders merged."""
    V, _, _, F = rays.joined(m)
    problems, n, volume = closed_manifold(V, F)
    return not problems, "; ".join(problems) or (
        f"{len(F)} triangles on {n} vertices merged by position: one closed surface, {volume * 1000:.1f} litres"
    )


def see_through_frames(release, motion):
    """{kind: {name: local rotations}}: authored poses, every clip frame and the range sweeps."""
    return {
        "pose": {f"pose {name}": motion.local(name)[0] for name in motion.poses},
        "clip frame": {f"{c['name']} frame {f}": q for c in release.clips for f, q in enumerate(c["rotations"])},
        "range sweep": {f"sweep {name}": q for name, q in rays.sweeps(motion).items()},
    }


def check_see_through(counts, kinds, variant):
    """Rays from outside on a grid of rays.STEP from 14 directions whose first face is met from behind (§13.7): at
    most SEE_THROUGH[variant] of them in any authored pose or clip frame; the range sweeps are reported only.

    counts: {frame: (met from behind, rays)}; kinds: {kind: [frame names]}.
    """
    limit, problems, parts = SEE_THROUGH[variant], [], []
    for kind, names in kinds.items():
        share = {name: counts[name][0] / max(counts[name][1], 1) for name in names}
        worst = max(share, key=share.get)
        total = sum(counts[name][0] for name in names) / max(sum(counts[name][1] for name in names), 1)
        if kind != "range sweep" and share[worst] > limit:
            problems.append(f"{worst}: {share[worst]:.3%} of the rays (limit {limit:.2%})")
        parts.append(f"{len(names)} {kind}s at most {share[worst]:.3%} ({worst}), {total:.3%} of all rays")
    return not problems, "; ".join(problems + parts) + " (sweeps not limited)"


def check_seen(release, variant, motion, lattice, moving=None):
    """Every cell of the lighter model and every listed patch of the variant has faces seen: met first from the
    front by rays from 14 directions at rest, or along the view of a shot in its pose (all shots, both models'),
    on a grid of rays.SEEN_STEP; or among `moving`, the faces the see-through rays met from the front in the
    authored poses, clip frames and range sweeps ("never seen" is judged over the range of motion, §13).
    The pairs the patch list leaves out are named, as a note."""
    from . import patches

    meta, shots = _metadata(), json.load(open(BUILD / "verify" / "shots.json"))
    m = release.model(variant)
    sk = m.skeleton
    V, J, W, F = rays.joined(m)
    cell = np.concatenate([layer.cell[layer.F[:, 0]] for layer in m.layers.values()]).astype(int)
    seen = rays.seen(V, F)
    shown = shots["shots"] + shots.get("lite", [])
    for shot in shown:
        q, root = fixtures.shot_pose(release.rigged, release.clips, motion, shot)
        P = pose.skin(V, J, W, pose.skin_matrices(sk, pose.world_matrices(sk, q, root)))
        az, el = np.radians(shot["view"]["azimuth"]), np.radians(shot["view"]["elevation"])
        seen |= rays.seen(P, F, [-np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])])
    listed = {p["cell"]: f"{p['covering']} over {'+'.join(p['deep'])}" for p in meta.get("patches", ())
              if variant in p["variants"]}  # fmt: skip
    wanted = set(listed) | (set(np.unique(cell).tolist()) if variant == "lite" else set())
    name = {s["cell"]: s["id"] for s in meta["structures"]} | listed
    shot_seen = set(np.unique(cell[seen]).tolist())
    if moving is not None:
        seen |= moving
    unseen = [name.get(c, f"cell {c}") for c in sorted(wanted - set(np.unique(cell[seen]).tolist()))]
    later = len(wanted - shot_seen) - len(unseen)
    found = patches.unlisted(m, variant, lattice=lattice)
    note = ", ".join(f"{p['covering'][:-2]} over {'+'.join(d[:-2] for d in p['deep'])} {p['faces']}"
                     for p in found if p["covering"].endswith("_r"))  # fmt: skip
    what = f"{len(wanted) - len(unseen)} of {len(wanted)} {'cells' if variant == 'lite' else 'listed patches'}"
    detail = (f"{what} seen at rest or in {len(shown)} shots, {later} of them only in poses, clip frames or range "
              f"sweeps; unlisted pairs, not drawn (right side): {note or 'none'}")  # fmt: skip
    return not unseen, (f"never seen: {', '.join(unseen)}; " if unseen else "") + detail


def check_follows(full, lite, clips, motion):
    """The lighter surface follows the full model's: each lighter vertex keeps its distance from the nearest
    vertex of the full model, posed as at rest (sampled clip frames and every pose)."""
    from scipy.spatial import cKDTree

    sk = full.skeleton
    Vf, Jf, Wf, _ = rays.joined(full)
    Vl, Jl, Wl, _ = rays.joined(lite)
    cell = np.concatenate([layer.cell for layer in lite.layers.values()])
    name = {i.cell: i.id for i in lite.instances}
    rest = cKDTree(Vf).query(Vl)[0]
    frames = [(f"{c['name']} frame {f}", c["rotations"][f]) for c in clips for f in range(0, len(c["times"]), 6)]
    frames += [(f"pose {pose_name}", motion.local(pose_name)[0]) for pose_name in motion.poses]
    share, most = (0.0, ""), (0.0, "")
    for where, q in frames:
        M = pose.skin_matrices(sk, pose.world_matrices(sk, q))
        change = np.abs(cKDTree(pose.skin(Vf, Jf, Wf, M)).query(pose.skin(Vl, Jl, Wl, M))[0] - rest)
        if (off := float((change > FOLLOW).mean())) > share[0]:
            share = (off, where)
        k = int(change.argmax())
        if change[k] > most[0]:
            most = (float(change[k]), f"{name.get(int(cell[k]), 'a patch')} in {where}")
    ok = share[0] <= FOLLOW_SHARE
    return ok, (
        f"{len(frames)} poses and frames; at most {share[0]:.2%} of the vertices move over {FOLLOW * 1000:g} mm "
        f"towards or away from the full model ({share[1]}; limit {FOLLOW_SHARE:.1%}), "
        f"the most {most[0] * 1000:.1f} mm ({most[1]})"
    )


def mirrored(skeleton, local_q):
    """The mirror image of local joint rotations (J, 4) across the body's midplane (x = 0)."""
    out = np.empty_like(local_q)
    out[skeleton.mirror] = local_q * [1.0, -1.0, -1.0, 1.0]
    return out


def jump(skeleton, points, rest, qa, qb, ra, rb):
    """Where the ratio of a path jumps between rotations qa and qb (ratios ra and rb), or None where it changes
    smoothly: (share of the way, size)."""
    lo, hi = 0.0, 1.0
    for _ in range(STRETCH_HALVINGS):
        if abs(rb - ra) < JUMP:
            return None
        mid = (lo + hi) / 2
        rm = stretch.length(skeleton, points, pose.slerp(qa, qb, mid)) / rest
        if abs(rm - ra) >= abs(rb - rm):
            hi, rb = mid, rm
        else:
            lo, ra = mid, rm
    if abs(rb - ra) < JUMP:
        return None
    return (lo + hi) / 2, rb - ra


_stretch = {}


def _stretch_setup(skeleton, paths):
    _stretch.update(skeleton=skeleton, paths=paths, rest=[stretch.length(skeleton, p) for p in paths.values()])


def _stretch_ratios(qs):
    sk, paths, rest = _stretch["skeleton"], _stretch["paths"], _stretch["rest"]
    return np.array([[stretch.length(sk, p, q) / r for p, r in zip(paths.values(), rest)] for q in qs])


def stretch_ratios(skeleton, paths, series, log=print, store=True, file="stretch-ratios"):
    """{name: ratios (n, structures)} of every series {name: local rotations (n, J, 4)}, in the order of `paths`.
    Reused from build/verify/`file` while paths, rotations and the stretch code are unchanged; `store` False
    neither reads nor writes it (the build's series are not those of a motion file)."""
    names = list(series)
    Q = np.concatenate([series[name] for name in names])
    described = stretch.describe(skeleton, paths)
    key = cache.key(*cache.sources("stretch"), described, skeleton.positions, skeleton.parents, names, Q)
    stored, stamp = BUILD / "verify" / f"{file}.npy", BUILD / "verify" / f"{file}.key"
    if store and cache.valid(stamp, key, stored):
        R = np.load(stored)
    else:
        chunks = [Q[i : i + 24] for i in range(0, len(Q), 24)]
        R = np.concatenate(list(parallel.imap(_stretch_ratios, chunks, _stretch_setup, (skeleton, paths))))
        if store:
            stored.parent.mkdir(parents=True, exist_ok=True)
            np.save(stored, R)
            stamp.write_text(key)
            log(f"stretch measured in {len(Q)} poses, clip frames and sweep steps")
    ends = np.cumsum([len(series[name]) for name in names])
    return dict(zip(names, np.split(R, ends[:-1])))


def check_stretch(m, clips, motion, log=print, paths=None, poses=None):
    """The stretch of the paths the metadata lists (§11), judged without anatomy per pose, in every authored pose and
    clip frame and along every range sweep, from rest to its end in SWEEP_STEPS:
    - bounds: every ratio within STRETCH_BOUNDS;
    - jumps: none between neighbouring clip frames or sweep steps;
    - symmetry: a pose and its mirror image give mirrored ratios, to 1e-5 (the metadata rounds the paths to 1e-6);
    - neutral: rest gives 1 and NEUTRAL stretch nothing.
    For a motion file (`pipeline motion`) give `paths` ({id: [Point]}, as stretch.listed reads them from the metadata)
    and `poses`, the names of its poses: then only those poses, their mirror images and `clips` are judged, by the
    bounds, the jumps and the symmetry; the sweeps and the neutral poses are the model's, and the build judges them.
    """
    sk = m.skeleton
    own = poses is not None
    if paths is None:
        paths = stretch.listed(sk, _metadata()["structures"])
    poses = list(poses if own else motion.poses)
    ids = list(paths)
    rest = [stretch.length(sk, p) for p in paths.values()]
    identity = np.tile(pose.IDENTITY, (len(sk.names), 1))
    steps = np.linspace(0.0, 1.0, SWEEP_STEPS + 1)[:, None, None]
    series = {f"pose {name}": motion.local(name)[0][None] for name in poses}
    series |= {f"mirrored {name}": mirrored(sk, motion.local(name)[0])[None] for name in poses}
    series |= {clip["name"]: clip["rotations"] for clip in clips}
    sweeps = {}
    if not own:
        sweeps = {f"sweep {name}": pose.slerp(identity, q, steps) for name, q in rays.sweeps(motion).items()}
    R = stretch_ratios(sk, paths, series | sweeps, log, store=not own)
    problems = []
    # bounds
    low, high = (1.0, ""), (1.0, "")
    for name, ratios in R.items():
        if name.startswith("mirrored"):
            continue
        n, s = np.unravel_index(ratios.argmin(), ratios.shape)
        if ratios[n, s] < low[0]:
            low = (float(ratios[n, s]), f"{ids[s]} in {name}" + (f" step {n}" if name in sweeps else ""))
        n, s = np.unravel_index(ratios.argmax(), ratios.shape)
        if ratios[n, s] > high[0]:
            high = (float(ratios[n, s]), f"{ids[s]} in {name}" + (f" step {n}" if name in sweeps else ""))
    problems += [f"{where} {r:.2f} outside {STRETCH_BOUNDS}" for r, where in (low, high)
                 if not STRETCH_BOUNDS[0] <= r <= STRETCH_BOUNDS[1]]  # fmt: skip
    # jumps, per kind as (size, where)
    jumps = {"clip frame": [], "sweep": []}
    for name, Q in [(c["name"], c["rotations"]) for c in clips] + [(name, sweeps[name]) for name in sweeps]:
        ratios, kind = R[name], "sweep" if name in sweeps else "clip frame"
        for n, s in zip(*np.nonzero(np.abs(np.diff(ratios, axis=0)) >= JUMP)):
            found = jump(sk, paths[ids[s]], rest[s], Q[n], Q[n + 1], ratios[n, s], ratios[n + 1, s])
            if found is not None:
                t, size = found
                where = f"{ids[s]} {size:+.3f} at {name} {'frame' if kind == 'clip frame' else 'step'} {n + t:.2f}"
                jumps[kind].append((abs(size), where))
    problems += [f"jump: {what}" for _, what in sorted(jumps["clip frame"] + jumps["sweep"], reverse=True)[:5]]
    # symmetry
    twin = {sid: f"{sid[:-2]}{'_l' if sid.endswith('_r') else '_r'}" for sid in ids if sid[-2:] in ("_r", "_l")}
    order = [ids.index(twin[sid]) if sid in twin else None for sid in ids]
    paired = [s for s, o in enumerate(order) if o is not None]
    twins = [order[s] for s in paired]
    # a file of clips alone has no pose to mirror
    worst = max((float(np.abs(R[f"mirrored {name}"][0][twins] - R[f"pose {name}"][0][paired]).max(initial=0.0))
                 for name in poses), default=0.0)  # fmt: skip
    if worst > 1e-5:
        problems.append(f"a pose and its mirror image differ by {worst:.1e}")
    # neutral
    if not own:
        if np.abs(R["pose rest"] - 1).max() > 1e-9:
            problems.append("rest does not give 1")
        for name in NEUTRAL:
            over = [ids[s] for s in np.flatnonzero(R[f"pose {name}"][0] >= stretch.STRETCHED)]
            problems += [f"pose {name} stretches {', '.join(over)}"] if over else []
        neutral = max(float(R[f"pose {name}"].max()) for name in NEUTRAL)

    counts = {"pose": len(poses), "clip frame": sum(len(c["rotations"]) for c in clips)}
    if not own:
        counts["sweep step"] = len(sweeps) * (SWEEP_STEPS + 1)
    steepest = max((float(np.abs(np.diff(R[c["name"]], axis=0)).max(initial=0.0)) for c in clips), default=0.0)
    detail = (
        f"{', '.join(f'{n} {kind}s' for kind, n in counts.items())}, {len(ids)} paths; ratios {low[0]:.2f} ({low[1]}) "
        f"to {high[0]:.2f} ({high[1]}), limit {STRETCH_BOUNDS[0]:g} to {STRETCH_BOUNDS[1]:g}; mirror images agree to "
        f"{worst:.0e}; "
        + ("" if own else f"neutral poses at most {neutral:.3f}; ")
        + f"jumps: {len(jumps['clip frame'])} in clip frames"
        + ("" if own else f", {len(jumps['sweep'])} in sweeps")
        + f" (largest change between clip frames {steepest:.3f})"
    )
    return not problems, "; ".join(problems + [detail])


def check_external(name, path, summary):
    """Result of a runtime check that another tool wrote to build/verify/."""
    if not path.exists():
        return None, f"not run ({path.relative_to(ROOT)} missing)"
    data = json.load(open(path))
    return bool(data.get("ok")), summary(data)


def run(release=None, log=print, blender=True):
    """Every check, on both models where it applies (DESIGN §13.7); `release` is build.Release."""
    from functools import cache

    from . import balance, build, patches

    release = release or build.models(lambda *_: None)
    rigged, full, light, clips = release.rigged, release.full, release.lite, release.clips
    motion = pose.Motion.of(rigged)
    listed = _metadata().get("patches", ())

    @cache
    def lattice():
        return patches.Lattice.load()

    @cache
    def rays_from_outside():
        kinds = see_through_frames(release, motion)
        frames = {name: q for group in kinds.values() for name, q in group.items()}
        counts, seen, fronts = rays.measured({"full": full, "lite": light}, frames, log)
        return counts, {kind: list(group) for kind, group in kinds.items()}, seen, fronts

    def see_through(variant):
        counts, kinds = rays_from_outside()[:2]
        return check_see_through(counts[variant], kinds, variant)

    def seen(variant):
        return check_seen(release, variant, motion, lattice(), rays_from_outside()[2][variant])

    @cache
    def colourings():
        return clean_colourings(release, motion, log)

    def clean(variant):
        regions = patches.Regions(release.model(variant), variant, lattice())
        return check_clean(regions, colourings(), rays_from_outside()[3][variant])

    def blender_import(variant):
        if not blender:
            return None, "skipped: Blender checks run with --blender"
        return check_blender_import(variant)

    def web(file):
        def deviation(d):
            return f"max deviation {d['maxDeviation'] * 1000:.4f} mm"

        return check_external("web", BUILD / "verify" / file, deviation)

    def realitykit(folder):
        def passed(d):
            return f"{sum(c['ok'] for c in d['checks'])}/{len(d['checks'])} checks passed"

        return check_external("rk", BUILD / "verify" / folder / "rkcheck.json", passed)

    # deformation, contacts, limbs and limits on the rigged model: the patches change cells, not the surface
    checks = [
        ("glTF validator", check_gltf_validator),
        ("GLB structure", check_glb_structure),
        ("budgets", check_budgets),
        ("usdchecker --arkit", check_usd_checker),
        ("OpenUSD skinning", check_usd_skinning),
        ("setup files", check_setup_files),
        ("Blender import skinning", lambda: blender_import("full")),
        ("deformation", lambda: check_deformation(rigged, clips, motion)),
        ("structures stay apart", lambda: check_contacts(rigged, clips, motion)),
        ("limbs out of the trunk", lambda: check_limbs(rigged, clips, motion)),
        ("limits hold", lambda: check_limits(rigged, motion, trunk=True)),
        ("anchors and props", lambda: check_anchors(full, *written(full))),
        ("stance", lambda: check_stance(full)),
        ("balance", lambda: balance.check(full, *written(full), light)),
        ("left/right symmetry", lambda: check_symmetry(full, listed)),
        ("see-through", lambda: see_through("full")),
        ("cells and patches seen", lambda: seen("full")),
        ("colours read clean", lambda: clean("full")),
        ("outlines smooth", lambda: check_outlines(full, "full", lattice())),
        ("glTF validator, lite", lambda: check_gltf_validator("lite")),
        ("GLB structure, lite", lambda: check_glb_structure("lite")),
        ("budgets, lite", lambda: check_budgets("lite")),
        ("usdchecker --arkit, lite", lambda: check_usd_checker("lite")),
        ("OpenUSD skinning, lite", lambda: check_usd_skinning("lite")),
        ("Blender import skinning, lite", lambda: blender_import("lite")),
        ("deformation, lite", lambda: check_deformation(light, clips, motion, LITE_LIMITS)),
        ("limits hold, lite", lambda: check_limits(light, motion, LITE_JOINT_LIMITS)),
        ("anchors and props, lite", lambda: check_anchors(full, *written(full, "lite"), light)),
        ("stance, lite", lambda: check_stance(full, "lite", light)),
        ("left/right symmetry, lite", lambda: check_symmetry(light, listed)),
        ("closed 2-manifold, lite", lambda: check_closed(light)),
        ("see-through, lite", lambda: see_through("lite")),
        ("cells and patches seen, lite", lambda: seen("lite")),
        ("colours read clean, lite", lambda: clean("lite")),
        ("outlines smooth, lite", lambda: check_outlines(light, "lite", lattice())),
        ("lite follows the full", lambda: check_follows(full, light, clips, motion)),
        ("stretch", lambda: check_stretch(rigged, clips, motion, log)),
        ("highlights visible", check_highlights),
        ("roles visible", lambda: check_roles(release, motion, listed)),
        ("three.js skinning", lambda: web("web-skin-check.json")),
        ("three.js skinning, meshopt", lambda: web("web-skin-check-meshopt.json")),
        ("three.js skinning, lite", lambda: web("web-skin-check-lite.json")),
        ("three.js skinning, lite meshopt", lambda: web("web-skin-check-lite-meshopt.json")),
        ("RealityKit", lambda: realitykit("realitykit")),
        ("RealityKit, lite", lambda: realitykit("realitykit-lite")),
    ]
    results, failed = [], 0
    for name, check in checks:
        ok, detail = check()
        results.append({"name": name, "ok": ok, "detail": detail})
        failed += ok is False
        log(f"{'PASS' if ok else 'SKIP' if ok is None else 'FAIL'}  {name:31s} {detail}")
    (BUILD / "verify").mkdir(parents=True, exist_ok=True)
    json.dump(results, open(BUILD / "verify" / "report.json", "w"), indent=1)
    if failed:
        raise SystemExit(f"{failed} check(s) failed")
    return results
