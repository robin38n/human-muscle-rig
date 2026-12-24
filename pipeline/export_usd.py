"""Write the model as USDZ for RealityKit and AR Quick Look, authored directly with OpenUSD.

Layout: /Figure (Xform, default prim) > Rig (SkelRoot) > Skel (Skeleton) + one Mesh per layer (the lighter model:
one, Body).
RealityKit exposes one animation per file, so all clips sit on one timeline; the metadata lists
each clip's time range for slicing. Frame 0 holds the rest pose.
"""

import os
import shutil
import struct
import tempfile
import zipfile

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdSkel, UsdUtils, Vt

from . import export_glb, pose, props, reduce
from . import model as model_module

LAYER_PRIM = export_glb.LAYER_PRIM
FPS = 30
TIMELINE = "/Figure/Rig/Skel/Clips"  # the skeleton's animation: every clip on one timeline
GAP = 1  # empty frames between clips, so trimming one clip never blends into the next


def joint_paths(skeleton):
    """UsdSkel joint tokens: each joint's path from the root joint."""
    paths = []
    for j, name in enumerate(skeleton.names):
        parent = skeleton.parents[j]
        paths.append(name if parent < 0 else f"{paths[parent]}/{name}")
    return paths


def timeline(clips, rest_frame=True):
    """Start frame of every clip on the shared timeline, and the last frame."""
    if not rest_frame:
        if len(clips) != 1:
            raise ValueError("a file without a rest frame holds exactly one clip")
        return [0], len(clips[0]["times"]) - 1
    starts, frame = [], 1 + GAP
    for clip in clips:
        starts.append(frame)
        frame += len(clip["times"]) + GAP
    return starts, frame - GAP - 1 if clips else 0


def frames_needed(clip):
    """The frames of a clip that get a sample, every joint at once: those where the root's translation or the
    rotation of some joint needs a key (reduce.py); a clip's first and last frame always do."""
    keys = set(reduce.translation_keys(clip["root_translation"]))
    for j in range(clip["rotations"].shape[1]):
        keys.update(reduce.rotation_keys(clip["rotations"][:, j]))
    return sorted(keys | {0, len(clip["times"]) - 1})


def _translate(v):
    m = Gf.Matrix4d(1.0)
    m.SetTranslate(Gf.Vec3d(*(float(x) for x in v)))
    return m


def _quats(q):
    return Vt.QuatfArray.FromNumpy(np.ascontiguousarray(q, dtype=np.float32))  # x, y, z, w, as USD holds them


def _vec3(a):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a, dtype=np.float32))


def _repack(source, target):
    """Rewrite a USDZ with fixed timestamps so the same input always gives the same bytes.

    USDZ is an uncompressed zip whose file data must start on 64-byte boundaries; the padding lives in
    each entry's extra field.
    """
    with zipfile.ZipFile(source) as src, zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as dst:
        for name in src.namelist():
            entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_STORED
            entry.external_attr = 0o644 << 16
            data_start = dst.fp.tell() + 30 + len(name.encode("utf-8"))
            padding = -data_start % 64
            if 0 < padding < 4:  # an extra field needs at least its 4-byte header
                padding += 64
            if padding:
                entry.extra = struct.pack("<HH", 0x1986, padding - 4) + bytes(padding - 4)
            dst.writestr(entry, src.read(name))


def write(path, m, clips, info, rest_frame=True, animated=True):
    """Write a USDZ. With `rest_frame=False` the single clip starts at time 0 (clip-only files); with `animated=False`
    the file has no animation, so no clip can change its bytes (`clips` is not read, pass none) and a player sets the
    joints itself."""
    sk = m.skeleton
    work = tempfile.mkdtemp(prefix="usd-")
    try:
        export = os.path.join(work, "model.usdc")
        with open(os.path.join(work, "palette.png"), "wb") as f:
            f.write(export_glb.palette_png(model_module.palette_image()))
        stage = Usd.Stage.CreateNew(export)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        starts, last = timeline(clips, rest_frame) if animated else ([], 0)
        stage.SetTimeCodesPerSecond(FPS)
        stage.SetFramesPerSecond(FPS)
        stage.SetStartTimeCode(0)
        stage.SetEndTimeCode(last)
        stage.GetRootLayer().customLayerData = {
            "name": info["name"],
            "version": info["version"],
            "license": info["license"],
            "copyright": info["copyright"],
            "attribution": info["attribution"],
        }
        stage.GetRootLayer().comment = f"{info['copyright']}. {info['attribution']}"

        figure = UsdGeom.Xform.Define(stage, "/Figure")
        stage.SetDefaultPrim(figure.GetPrim())
        Usd.ModelAPI(figure.GetPrim()).SetKind("component")
        UsdSkel.Root.Define(stage, "/Figure/Rig")
        joints = joint_paths(sk)
        skel = UsdSkel.Skeleton.Define(stage, "/Figure/Rig/Skel")
        skel.CreateJointsAttr(joints)
        skel.CreateBindTransformsAttr(Vt.Matrix4dArray([_translate(p) for p in sk.positions]))
        skel.CreateRestTransformsAttr(Vt.Matrix4dArray([_translate(o) for o in sk.offsets]))

        if animated:
            anim = UsdSkel.Animation.Define(stage, TIMELINE)
            anim.CreateJointsAttr(joints)
            anim.CreateScalesAttr(Vt.Vec3hArray([Gf.Vec3h(1, 1, 1)] * len(joints)))
            rotations, translations = anim.CreateRotationsAttr(), anim.CreateTranslationsAttr()
            identity = np.tile([0.0, 0.0, 0.0, 1.0], (len(joints), 1))
            if rest_frame:
                rotations.Set(_quats(identity), 0)
                translations.Set(_vec3(sk.offsets), 0)
            for clip, start in zip(clips, starts):
                offsets = sk.offsets.copy()
                for f in frames_needed(clip):
                    offsets[0] = sk.offsets[0] + clip["root_translation"][f]
                    rotations.Set(_quats(clip["rotations"][f]), start + f)
                    translations.Set(_vec3(offsets), start + f)
            if m.morphs:  # what the poses take of the skin's blend shapes
                anim.CreateBlendShapesAttr([morph.name for morph in m.morphs])
                shares = anim.CreateBlendShapeWeightsAttr()
                if rest_frame:
                    shares.Set(Vt.FloatArray(len(m.morphs)), 0)
                for clip, start in zip(clips, starts):
                    taken = pose.clip_weights(sk, clip, m.morphs).astype(np.float32)
                    for f in frames_needed(clip):
                        shares.Set(Vt.FloatArray.FromNumpy(taken[f]), start + f)
            UsdSkel.BindingAPI.Apply(skel.GetPrim()).CreateAnimationSourceRel().SetTargets([anim.GetPath()])

        for name, layer in m.layers.items():
            prim = f"/Figure/Rig/{LAYER_PRIM[name]}"
            mesh = UsdGeom.Mesh.Define(stage, prim)
            mesh.CreatePointsAttr(_vec3(layer.V))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(layer.F), 3, np.int32)))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(layer.F.astype(np.int32).reshape(-1)))
            mesh.CreateNormalsAttr(_vec3(layer.N))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            mesh.CreateDoubleSidedAttr(name in export_glb.BOTH_SIDES)
            mesh.CreateExtentAttr(_vec3(np.stack([layer.V.min(0), layer.V.max(0)])))
            st = layer.UV.astype(np.float32).copy()
            st[:, 1] = 1.0 - st[:, 1]  # USD texture coordinates start at the bottom, glTF's at the top
            UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
            ).Set(Vt.Vec2fArray.FromNumpy(st))
            binding = UsdSkel.BindingAPI.Apply(mesh.GetPrim())
            binding.CreateSkeletonRel().SetTargets([skel.GetPath()])
            binding.CreateJointIndicesPrimvar(False, 4).Set(
                Vt.IntArray.FromNumpy(layer.joints.astype(np.int32).reshape(-1))
            )
            binding.CreateJointWeightsPrimvar(False, 4).Set(
                Vt.FloatArray.FromNumpy(layer.weights.astype(np.float32).reshape(-1))
            )
            binding.CreateGeomBindTransformAttr(Gf.Matrix4d(1.0))
            blends = [UsdSkel.BlendShape.Define(stage, f"{prim}/{morph.name}") for morph in layer.morphs]
            for blend, morph in zip(blends, layer.morphs):
                blend.CreateOffsetsAttr(_vec3(morph.moves))
                blend.CreateNormalOffsetsAttr(_vec3(morph.turns))
                blend.CreatePointIndicesAttr(Vt.IntArray.FromNumpy(morph.points.astype(np.int32)))
            if blends:
                binding.CreateBlendShapesAttr([morph.name for morph in layer.morphs])
                binding.CreateBlendShapeTargetsRel().SetTargets([blend.GetPath() for blend in blends])

            base = f"/Figure/Materials/{LAYER_PRIM[name]}"
            material = UsdShade.Material.Define(stage, base)
            surface = UsdShade.Shader.Define(stage, f"{base}/Surface")
            surface.CreateIdAttr("UsdPreviewSurface")
            reader = UsdShade.Shader.Define(stage, f"{base}/TexCoord")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
            texture = UsdShade.Shader.Define(stage, f"{base}/Palette")
            texture.CreateIdAttr("UsdUVTexture")
            texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("palette.png"))
            texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
            texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
            texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
            surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                texture.ConnectableAPI(), "rgb"
            )
            surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
            surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
            material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

        stage.GetRootLayer().Save()
        packed = os.path.join(work, "model.usdz")
        if not UsdUtils.CreateNewARKitUsdzPackage(Sdf.AssetPath(export), packed):
            raise RuntimeError("USDZ packaging failed")
        _repack(packed, path)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return os.path.getsize(path), starts


def write_static(path, name, meshes, materials, info):
    """Write static meshes as a USDZ: /Setup (Xform, default prim) with one Mesh per mesh, a subset of its faces for
    each of its surfaces where it has several.

    meshes: [{"name", "at" (its translation), "surfaces": [(V, F, N, material)]}], or in place of the surfaces
    `children`: an Xform with meshes of the same form under it; materials: `props.materials()`, of which the file holds
    those it uses under /Setup/Materials, by their names.
    """
    work = tempfile.mkdtemp(prefix="usd-")
    try:
        export = os.path.join(work, "setup.usdc")
        stage = Usd.Stage.CreateNew(export)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage.GetRootLayer().customLayerData = {
            "name": f"{info['name']} setup {name}",
            "version": info["version"],
            "license": info["license"],
            "copyright": info["copyright"],
            "attribution": info["attribution"],
        }
        stage.GetRootLayer().comment = f"{info['copyright']}. {info['attribution']}"
        root = UsdGeom.Xform.Define(stage, "/Setup")
        stage.SetDefaultPrim(root.GetPrim())
        Usd.ModelAPI(root.GetPrim()).SetKind("component")

        def bind(prim, name):
            base = f"/Setup/Materials/{name}"
            material = UsdShade.Material.Get(stage, base)
            if not material:
                look = materials[name]
                material = UsdShade.Material.Define(stage, base)
                surface = UsdShade.Shader.Define(stage, f"{base}/Surface")
                surface.CreateIdAttr("UsdPreviewSurface")
                color = Gf.Vec3f(*export_glb.linear(look["color"]))
                surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
                surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(look["roughness"])
                surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(look["metalness"])
                material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)

        def add(item, parent):
            if "children" in item:
                group = UsdGeom.Xform.Define(stage, f"{parent}/{item['name']}")
                group.AddTranslateOp().Set(Gf.Vec3d(*(float(v) for v in item["at"])))
                for child in item["children"]:
                    add(child, f"{parent}/{item['name']}")
                return
            V, F, N = props.joined([surface[:3] for surface in item["surfaces"]])
            mesh = UsdGeom.Mesh.Define(stage, f"{parent}/{item['name']}")
            mesh.AddTranslateOp().Set(Gf.Vec3d(*(float(v) for v in item["at"])))
            mesh.CreatePointsAttr(_vec3(V))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F), 3, np.int32)))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F.astype(np.int32).reshape(-1)))
            mesh.CreateNormalsAttr(_vec3(N))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            mesh.CreateDoubleSidedAttr(False)
            mesh.CreateExtentAttr(_vec3(np.stack([V.min(0), V.max(0)])))
            if len(item["surfaces"]) == 1:
                bind(mesh.GetPrim(), item["surfaces"][0][3])
                return
            first = 0
            for _, faces, _, name in item["surfaces"]:
                rows = Vt.IntArray(range(first, first + len(faces)))
                subset = UsdGeom.Subset.CreateGeomSubset(mesh, name, UsdGeom.Tokens.face, rows, "materialBind")
                bind(subset.GetPrim(), name)
                first += len(faces)
            family = UsdShade.MaterialBindingAPI(mesh)
            family.SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.partition)  # each face in one of them

        for item in meshes:
            add(item, "/Setup")

        stage.GetRootLayer().Save()
        packed = os.path.join(work, "setup.usdz")
        if not UsdUtils.CreateNewARKitUsdzPackage(Sdf.AssetPath(export), packed):
            raise RuntimeError("USDZ packaging failed")
        _repack(packed, path)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return os.path.getsize(path)
