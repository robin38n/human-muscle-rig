import os
import shutil
import struct
import tempfile
import zipfile

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdSkel, UsdUtils, Vt

from . import export_glb, pack, pose, props, reduce
from . import model as model_module

FPS = pose.FPS
TIMELINE = "/Figure/Rig/Skel/Clips"
GAP = 1


def timeline(clips, rest_frame=True):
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
    """The frames that need a key on some joint (reduce.py), always including the ends of the clip."""
    keys = set(reduce.translation_keys(clip["root_translation"]))
    for j in range(clip["rotations"].shape[1]):
        keys.update(reduce.rotation_keys(clip["rotations"][:, j]))
    return sorted(keys | {0, len(clip["times"]) - 1})


def _translate(v):
    m = Gf.Matrix4d(1.0)
    m.SetTranslate(Gf.Vec3d(*(float(x) for x in v)))
    return m


def _quats(q):
    return Vt.QuatfArray.FromNumpy(np.ascontiguousarray(q, dtype=np.float32))


def _vec3(a):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a, dtype=np.float32))


def _repack(source, target):
    with zipfile.ZipFile(source) as src, zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as dst:
        for name in src.namelist():
            entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_STORED
            entry.external_attr = 0o644 << 16
            data_start = dst.fp.tell() + 30 + len(name.encode("utf-8"))
            padding = -data_start % 64
            if 0 < padding < 4:
                padding += 64
            if padding:
                entry.extra = struct.pack("<HH", 0x1986, padding - 4) + bytes(padding - 4)
            dst.writestr(entry, src.read(name))


def _blend_shapes(stage, binding, prim, layer, surface):
    """The shapes of a part (forms.py) as blend shapes, each with the points that it moves alone."""
    targets = []
    for k, name in enumerate(layer.drive.names):
        moves = surface.shapes[:, k]
        some = np.flatnonzero(moves[:, :3].any(axis=1))
        shape = UsdSkel.BlendShape.Define(stage, f"{prim}/{name}")
        shape.CreateOffsetsAttr(_vec3(moves[some, :3]))
        shape.CreateNormalOffsetsAttr(_vec3(moves[some, 3:]))
        shape.CreatePointIndicesAttr(Vt.IntArray.FromNumpy(some.astype(np.int32)))
        targets.append(shape.GetPath())
    binding.CreateBlendShapesAttr(layer.drive.names)
    binding.CreateBlendShapeTargetsRel().SetTargets(targets)


def write(path, m, clips, info, rest_frame=True, animated=True):
    """Write a USDZ. With `rest_frame=False` the single clip starts at time 0 (clip-only files); with `animated=False`
    the file has no animation, so no clip can change its bytes (`clips` is not read, pass none) and a player sets the
    joints itself."""
    m = pack.scaled(m)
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
        joints = sk.paths()
        skel = UsdSkel.Skeleton.Define(stage, "/Figure/Rig/Skel")
        skel.CreateJointsAttr(joints)
        skel.CreateBindTransformsAttr(Vt.Matrix4dArray([_translate(p) for p in sk.positions]))
        skel.CreateRestTransformsAttr(Vt.Matrix4dArray([_translate(o) for o in sk.offsets]))

        if animated:
            anim = UsdSkel.Animation.Define(stage, TIMELINE)
            anim.CreateJointsAttr(joints)
            anim.CreateScalesAttr(Vt.Vec3hArray([Gf.Vec3h(1, 1, 1)] * len(joints)))
            rotations, translations = anim.CreateRotationsAttr(), anim.CreateTranslationsAttr()
            shapes = model_module.shapes_of(m)
            if shapes:
                anim.CreateBlendShapesAttr(shapes.names)
                shares = anim.CreateBlendShapeWeightsAttr()
            identity = np.tile([0.0, 0.0, 0.0, 1.0], (len(joints), 1))
            if rest_frame:
                rotations.Set(_quats(identity), 0)
                translations.Set(_vec3(sk.offsets), 0)
                if shapes:
                    shares.Set(Vt.FloatArray(len(shapes.names), 0.0), 0)
            for clip, start in zip(clips, starts):
                offsets = sk.offsets.copy()
                if shapes:
                    taken = shapes.of_rotations(clip["rotations"]).astype(np.float32)
                    for f in sorted(set(reduce.value_keys(taken)) | {len(taken) - 1}):
                        shares.Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(taken[f])), start + f)
                for f in frames_needed(clip):
                    offsets[0] = sk.offsets[0] + clip["root_translation"][f]
                    rotations.Set(_quats(clip["rotations"][f]), start + f)
                    translations.Set(_vec3(offsets), start + f)
            UsdSkel.BindingAPI.Apply(skel.GetPrim()).CreateAnimationSourceRel().SetTargets([anim.GetPath()])

        for name, layer in m.layers.items():
            prim = f"/Figure/Rig/{export_glb.prim(name)}"
            mesh = UsdGeom.Mesh.Define(stage, prim)
            surface, reflected = pack.bind_space(layer, m.layers)
            mesh.CreatePointsAttr(_vec3(surface.V))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(layer.F), 3, np.int32)))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(layer.F.astype(np.int32).reshape(-1)))
            mesh.CreateNormalsAttr(_vec3(surface.N))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            mesh.CreateDoubleSidedAttr(name in export_glb.BOTH_SIDES)
            mesh.CreateExtentAttr(_vec3(np.stack([surface.V.min(0), surface.V.max(0)])))
            st = layer.UV.astype(np.float32).copy()
            st[:, 1] = 1.0 - st[:, 1]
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
            bind = Gf.Matrix4d(1.0)
            if reflected:
                bind.SetScale(Gf.Vec3d(-1, 1, 1))
            binding.CreateGeomBindTransformAttr(bind)

            if layer.shapes is not None:
                _blend_shapes(stage, binding, prim, layer, surface)

            base = f"/Figure/Materials/{export_glb.prim(name)}"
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
            surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(export_glb.ROUGHNESS)
            surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(export_glb.METALLIC)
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
            family.SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.partition)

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
