"""Checks on the built files in dist/. Each check returns (ok, detail); `run` prints a table and fails loudly.

The skinning checks hold independent implementations (OpenUSD's UsdSkel, Blender's glTF importer,
three.js, RealityKit) to the reference positions in build/verify/reference.json.
"""

import json
import shutil
import struct
import subprocess

import numpy as np
from PIL import Image

from . import anchors, catalog, contact, pose, props
from .build import NAME
from .paths import BUILD, DIST, ROOT

# limits for a release build
BUDGET = {"triangles": 180_000, "joints": 254, "influences": 4, "draw_calls": 4, "glb_mb": 16.0, "usdz_mb": 16.0}
STRETCH_LIMIT = (0.35, 2.8)  # a triangle whose area changes beyond this range counts as distorted
# per frame: share of triangles that may be distorted or flipped, range of per-structure volume change
LIMITS = {
    "clip": {"distorted": 0.015, "flipped": 0.008, "volume": (0.4, 2.6)},
    "pose": {"distorted": 0.02, "flipped": 0.012, "volume": (0.3, 2.6)},
}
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
# metres, for the figure on its equipment and the floor: an anchor may be this far off its target (`miss`) and
# the tissue round it this far from the prop it is held on (`gap`); the body may sink this deep into a prop
# or the floor (`sunk`), deeper where it is held, because soft tissue gives way (`pressed`); a looping clip
# ends this near to where it began (`loop`)
HOLD_LIMITS = {"miss": 0.005, "gap": 0.005, "sunk": 0.008, "pressed": 0.015, "loop": 0.001}
HIGHLIGHT_MIN = 0.002  # share of an image that must show the highlight colour when a shot highlights something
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
    """{clip name: (local rotations (F, J, 4), root translation (F, 3))} as the animations of a GLB hold them."""
    gltf, accessor = read_glb(path)
    joints = gltf["skins"][0]["joints"]
    rest = np.array(gltf["nodes"][joints[0]].get("translation", (0.0, 0.0, 0.0)))
    clips = {}
    for animation in gltf.get("animations", ()):
        rotations, root = [None] * len(joints), None
        for channel in animation["channels"]:
            values = accessor(animation["samplers"][channel["sampler"]]["output"]).astype(np.float64)
            if channel["target"]["path"] == "rotation":
                rotations[joints.index(channel["target"]["node"])] = values
            elif channel["target"]["path"] == "translation" and channel["target"]["node"] == joints[0]:
                root = values - rest
        clips[animation["name"]] = (np.stack(rotations, axis=1), root)
    return clips


def _metadata():
    return json.load(open(DIST / f"{NAME}.json", encoding="utf-8"))


def _reference():
    return json.load(open(BUILD / "verify" / "reference.json"))


def setup_paths(kind):
    """Paths of the setup files of one kind (glb or usdz), by setup name."""
    return {name: DIST / setup["files"][kind] for name, setup in _metadata()["setups"].items()}


def check_gltf_validator():
    """The validator on the figure and on every setup file; the detail is the figure's line."""
    paths = [DIST / f"{NAME}.glb", *setup_paths("glb").values()]
    results = [
        subprocess.run(["node", "tools/validate-gltf.mjs", str(path)], cwd=ROOT, capture_output=True, text=True)
        for path in paths
    ]
    bad = [str(p.relative_to(DIST)) for p, r in zip(paths, results) if r.returncode != 0]
    first = results[0].stdout.strip().splitlines()[0] if results[0].stdout else results[0].stderr.strip()
    return not bad, f"{first}; {len(paths) - 1} setups" + (f"; failed: {', '.join(bad)}" if bad else "")


def check_glb_structure():
    meta = _metadata()
    gltf, accessor = read_glb(DIST / f"{NAME}.glb")
    problems = []
    primitives = gltf["meshes"][0]["primitives"]
    layers = [p["extras"]["layer"] for p in primitives]
    if layers != [layer["id"] for layer in meta["layers"]]:
        problems.append(f"primitive layers {layers} differ from the metadata")
    seen_cells, triangles = set(), 0
    ranges = {layer["id"]: layer["cells"] for layer in meta["layers"]}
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
        cells = np.unique(np.floor(uv[:, 0] * meta["palette"]["cells"]).astype(int))
        lo, hi = ranges[layer]
        if cells.min() < lo or cells.max() > hi:
            problems.append(f"{layer}: palette cells outside {lo}-{hi}")
        if (
            uv[:, 1].min() < 0.5 / meta["palette"]["rows"] - 1e-6
            or uv[:, 1].max() > 1 - 0.5 / meta["palette"]["rows"] + 1e-6
        ):
            problems.append(f"{layer}: shade coordinate leaves the palette rows")
        seen_cells |= set(cells.tolist())
    expected = {s["cell"] for s in meta["structures"]}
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


def check_budgets():
    meta = _metadata()
    gltf, accessor = read_glb(DIST / f"{NAME}.glb")
    values = {
        "triangles": sum(layer["triangles"] for layer in meta["layers"]),
        "joints": len(meta["joints"]),
        "influences": 4,
        "draw_calls": len(gltf["meshes"][0]["primitives"]),
        "glb_mb": (DIST / f"{NAME}.glb").stat().st_size / 1e6,
        "usdz_mb": (DIST / f"{NAME}.usdz").stat().st_size / 1e6,
    }
    over = [f"{k} {values[k]:.4g} > {BUDGET[k]}" for k in BUDGET if values[k] > BUDGET[k]]
    return not over, "; ".join(over) or ", ".join(f"{k} {values[k]:.4g}/{BUDGET[k]}" for k in BUDGET)


def check_usd_checker():
    tool = shutil.which("usdchecker")
    if not tool:
        return None, "usdchecker not installed (macOS only)"
    paths = [DIST / f"{NAME}.usdz", *setup_paths("usdz").values()]
    results = [subprocess.run([tool, "--arkit", str(path)], capture_output=True, text=True) for path in paths]
    bad = [str(p.relative_to(DIST)) for p, r in zip(paths, results) if r.returncode != 0 or "Success" not in r.stdout]
    last = (results[0].stdout + results[0].stderr).strip().splitlines()[-1]
    return not bad, f"{last} {len(paths) - 1} setups" + (f"; failed: {', '.join(bad)}" if bad else "")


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


def check_usd_skinning():
    """OpenUSD's own skinning of the USDZ must reproduce the reference positions."""
    from pxr import Usd, UsdGeom, UsdSkel

    meta, ref = _metadata(), _reference()
    stage = Usd.Stage.Open(str(DIST / f"{NAME}.usdz"))
    paths = [j["path"] for j in meta["joints"]]
    skel_prim = stage.GetPrimAtPath("/Figure/Rig/Skel")
    if list(UsdSkel.Skeleton(skel_prim).GetJointsAttr().Get()) != paths:
        return False, "USD joints differ from the metadata"
    cache = UsdSkel.Cache()
    root = UsdSkel.Root(stage.GetPrimAtPath("/Figure/Rig"))
    cache.Populate(root, Usd.PrimDefaultPredicate)
    skel_query = cache.GetSkelQuery(UsdSkel.Skeleton(skel_prim))
    clips = {c["name"]: c for c in meta["clips"]}
    layer_prim = {layer["id"]: layer["usdPrim"] for layer in meta["layers"]}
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


def check_blender_import():
    """Blender's glTF importer must reproduce the reference positions when it plays the clips."""
    import bpy

    from . import blender_ops

    ref = _reference()
    blender_ops.reset_scene()
    bpy.context.scene.render.fps = pose.FPS
    bpy.ops.import_scene.gltf(filepath=str(DIST / f"{NAME}.glb"))
    armature = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    mesh = next(o for o in bpy.context.scene.objects if o.type == "MESH")
    gltf, accessor = read_glb(DIST / f"{NAME}.glb")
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


def check_deformation(m, clips, motion):
    """Triangle distortion, flips and per-structure volume change in sampled clip frames and in every pose.

    Linear blend skinning always folds a little tissue on the inside of a bend, so the limits are
    fractions of all triangles rather than zero; a weighting bug exceeds them by orders of magnitude.
    The poses go to the end of the range of motion and get wider limits than the clips.
    """
    cell_name = {i.cell: i.id for i in m.instances}
    frames = [
        ("clip", f"{clip['name']} frame {frame}", clip["rotations"][frame])
        for clip in clips
        for frame in range(0, len(clip["times"]), 6)
    ]
    frames += [("pose", f"pose {name}", motion.local(name)[0]) for name in motion.poses]
    worst = {kind: {"distorted": (0.0, ""), "flipped": (0.0, ""), "volume": (1.0, "")} for kind in LIMITS}
    for kind, where, q in frames:
        distorted, flipped, volume = deformation(m, q)
        w = worst[kind]
        if distorted > w["distorted"][0]:
            w["distorted"] = (distorted, where)
        if flipped > w["flipped"][0]:
            w["flipped"] = (flipped, where)
        cell = max(volume, key=lambda c: abs(np.log(max(volume[c], 1e-9))))
        if abs(np.log(max(volume[cell], 1e-9))) > abs(np.log(w["volume"][0])):
            w["volume"] = (volume[cell], f"{cell_name[cell]} in {where}")
    problems, details = [], []
    for kind, limit in LIMITS.items():
        w = worst[kind]
        if w["distorted"][0] > limit["distorted"]:
            problems.append(f"{kind}s: too many distorted triangles")
        if w["flipped"][0] > limit["flipped"]:
            problems.append(f"{kind}s: too many flipped triangles")
        if not limit["volume"][0] <= w["volume"][0] <= limit["volume"][1]:
            problems.append(f"{kind}s: volume change out of range")
        details.append(
            f"{kind}s: distorted {w['distorted'][0]:.2%} ({w['distorted'][1]}), flipped {w['flipped'][0]:.2%} "
            f"({w['flipped'][1]}), worst volume x{w['volume'][0]:.2f} ({w['volume'][1]})"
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


def check_limits(m, motion):
    """Every pose stays inside the range of motion, and the tissue round each joint holds at both ends of it.

    A clip only ever passes through its key poses, so the keys count as poses here, public or not.
    """
    from . import limits

    sk = m.skeleton
    ranges = limits.load(sk)
    outside = outside_limits(motion, ranges)
    used = {key[1] for clip in motion.clips.values() for key in clip["keys"]}
    worst = {"distorted": (0.0, ""), "flipped": (0.0, "")}
    for joint, rotations in ranges.items():
        if joint.endswith("_l"):  # the mirror image of the right side
            continue
        j = sk.index(joint)
        limb = {j, *sk.eases.get(j, ())}
        for k, parent in enumerate(sk.parents):  # parents come before their children
            if parent in limb:
                limb.add(k)
        for rotation, r in rotations.items():
            for angle in r["limit"]:
                if not angle:
                    continue
                where = f"{joint}.{rotation} {angle:g}"
                distorted, flipped, _ = deformation(m, motion.solve({joint: {rotation: angle}}, where), sorted(limb))
                if distorted > worst["distorted"][0]:
                    worst["distorted"] = (distorted, where)
                if flipped > worst["flipped"][0]:
                    worst["flipped"] = (flipped, where)
    broken = [key for key in worst if worst[key][0] > JOINT_LIMITS[key]]
    detail = (
        f"{len(motion.poses)} poses, {len(used)} of them keys of clips; {sum(len(r) for r in ranges.values())} "
        f"rotations; round the joint at most {worst['distorted'][0]:.1%} "
        f"distorted ({worst['distorted'][1]}) and {worst['flipped'][0]:.1%} flipped ({worst['flipped'][1]})"
    )
    problems = outside + [f"too many {key} triangles at {worst[key][1]}" for key in broken]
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


def check_anchors(m):
    """Held anchors stay on their targets, and the body stays out of the equipment and the floor.

    Judged from what was written to dist/: every frame of the GLB's clips and every pose of the metadata,
    against the holds, anchors and setups the metadata lists.
    """
    meta = _metadata()
    sk = m.skeleton
    named = anchors.listed(sk, meta["anchors"])
    setups = props.load(meta["setups"])
    body = Surface(m)
    worst = dict.fromkeys(HOLD_LIMITS, (0.0, ""))
    beyond, frames, with_holds = [], 0, 0

    def judge(where, q, root, setup, held):
        nonlocal frames, with_holds
        found, off = against_props(m, body, q, root, setups.get(setup, {}), held)
        for measure, (metres, what) in found.items():
            if metres > worst[measure][0]:
                worst[measure] = (metres, f"{where}: {what}")
        beyond.extend(f"{where}: {what}" for what in off)
        frames += 1
        with_holds += bool(held)

    def posed(q, root):
        return body.posed(pose.skin_matrices(sk, pose.world_matrices(sk, q, root)))

    index = {name: j for j, name in enumerate(sk.names)}
    for name, entry in meta["poses"].items():
        q = np.tile(pose.IDENTITY, (len(sk.names), 1))
        for joint, rotation in entry["rotations"].items():
            q[index[joint]] = rotation
        hold = entry.get("hold", {})
        targets = anchors.held({a: h for a, h in hold.items() if h["kind"] != anchors.PIN}, named)
        held = [(anchor, target, hold[anchor.name]["prop"]) for anchor, target in targets.items()]
        judge(f"pose {name}", q, np.array(entry["rootTranslation"]), entry.get("setup"), held)
    baked = glb_clips(DIST / f"{NAME}.glb")
    for clip in meta["clips"]:
        rotations, root = baked[clip["name"]]
        held = anchors.held_frames(sk, m.layers, rotations, root, clip.get("holds", ()), named)
        for f in range(len(rotations)):
            judge(f"{clip['name']} frame {f}", rotations[f], root[f], clip.get("setup"), held[f])
        # where the body is, not only the root: holds may turn the root as well
        apart = float(np.linalg.norm(posed(rotations[-1], root[-1]) - posed(rotations[0], root[0]), axis=1).max())
        apart = apart if clip["loop"] else 0.0
        if apart > worst["loop"][0]:
            worst["loop"] = (apart, f"{clip['name']} ends away from where it began")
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


def check_symmetry(m):
    """Every left structure is the exact mirror image of its right twin: positions and weights."""
    worst = 0.0
    for layer in m.layers.values():
        cells = np.unique(layer.cell)
        for s in catalog.load():
            if not s.paired or s.cell not in cells:
                continue
            right, left = layer.cell == s.cell, layer.cell == s.cell + 1
            if right.sum() != left.sum():
                return False, f"{s.id}: sides differ in vertex count"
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
    """A shot that highlights something must show it, in every renderer and every mode."""
    shots = json.load(open(BUILD / "verify" / "shots.json"))["shots"]
    seen, missing = 0, []
    for title, folder in contact.SOURCES:
        for shot in shots:
            path = folder / f"{shot['name']}.png"
            if not shot["highlightCells"] or not path.exists():
                continue
            seen += 1
            if highlight_fraction(np.asarray(Image.open(path).convert("RGB"))) < HIGHLIGHT_MIN:
                missing.append(f"{shot['name']} in {title}")
    if not seen:
        return None, "no renders found"
    return not missing, f"missing in {', '.join(missing)}" if missing else f"shown in all {seen} highlighted renders"


def check_external(name, path, summary):
    """Result of a runtime check that another tool wrote to build/verify/."""
    if not path.exists():
        return None, f"not run ({path.relative_to(ROOT)} missing)"
    data = json.load(open(path))
    return bool(data.get("ok")), summary(data)


def run(m=None, clips=None, log=print, blender=True):
    from . import build, model

    if m is None:
        m = model.build(lambda *_: None)
    motion = pose.Motion.of(m)
    if clips is None:
        clips = build.sample_clips(m, motion)
    checks = [
        ("glTF validator", check_gltf_validator),
        ("GLB structure", check_glb_structure),
        ("budgets", check_budgets),
        ("usdchecker --arkit", check_usd_checker),
        ("OpenUSD skinning", check_usd_skinning),
        ("setup files", check_setup_files),
        (
            "Blender import skinning",
            check_blender_import if blender else lambda: (None, "skipped: Blender checks run with --blender"),
        ),
        ("deformation", lambda: check_deformation(m, clips, motion)),
        ("structures stay apart", lambda: check_contacts(m, clips, motion)),
        ("limbs out of the trunk", lambda: check_limbs(m, clips, motion)),
        ("limits hold", lambda: check_limits(m, motion)),
        ("anchors and props", lambda: check_anchors(m)),
        ("left/right symmetry", lambda: check_symmetry(m)),
        ("highlights visible", check_highlights),
        (
            "three.js skinning",
            lambda: check_external(
                "web",
                BUILD / "verify" / "web-skin-check.json",
                lambda d: f"max deviation {d['maxDeviation'] * 1000:.4f} mm",
            ),
        ),
        (
            "three.js skinning, meshopt",
            lambda: check_external(
                "web",
                BUILD / "verify" / "web-skin-check-meshopt.json",
                lambda d: f"max deviation {d['maxDeviation'] * 1000:.4f} mm",
            ),
        ),
        (
            "RealityKit",
            lambda: check_external(
                "rk",
                BUILD / "verify" / "realitykit" / "rkcheck.json",
                lambda d: f"{sum(c['ok'] for c in d['checks'])}/{len(d['checks'])} checks passed",
            ),
        ),
    ]
    results, failed = [], 0
    for name, check in checks:
        ok, detail = check()
        results.append({"name": name, "ok": ok, "detail": detail})
        failed += ok is False
        log(f"{'PASS' if ok else 'SKIP' if ok is None else 'FAIL'}  {name:26s} {detail}")
    (BUILD / "verify").mkdir(parents=True, exist_ok=True)
    json.dump(results, open(BUILD / "verify" / "report.json", "w"), indent=1)
    if failed:
        raise SystemExit(f"{failed} check(s) failed")
    return results
