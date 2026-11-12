"""Spike: author a skinned, animated, palette-textured two-layer test figure with usd-core.

Proves the export route planned in docs/DESIGN.md without Blender's USD exporter:
one SkelRoot, one Skeleton, two meshes ("Muscles" translucent, "Bones" opaque),
a palette texture addressed by UVs, and two clips on one timeline.

    python make_test_usdz.py out/        # writes out/test.usdz
"""
import math
import os
import struct
import sys
import zlib

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdSkel, UsdUtils, Vt

CELLS = [(150, 150, 155), (220, 40, 30), (235, 228, 205), (40, 90, 220)]  # palette cell colours
CELL_PX = 4
JOINTS = ["root", "root/spine", "root/spine/chest"]
HEADS = np.array([[0, 0, 0], [0, 0.34, 0], [0, 0.67, 0]], dtype=np.float64)
PARENT = [-1, 0, 1]
FPS = 30


def write_palette(path):
    w, h = len(CELLS) * CELL_PX, 4
    rows = b"".join(b"\x00" + b"".join(bytes(CELLS[x // CELL_PX]) + b"\xff" for x in range(w)) for _ in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
    open(path, "wb").write(png + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))


def column(y0, y1, rings, cell, half):
    """Square column; every vertex's UV points at the centre of its palette cell."""
    pts, nrm, uvs, tris = [], [], [], []
    corners = [(-half, -half), (half, -half), (half, half), (-half, half)]
    for side in range(4):
        (ax, az), (bx, bz) = corners[side], corners[(side + 1) % 4]
        n = np.cross([0, 1, 0], [bx - ax, 0, bz - az])
        n = n / np.linalg.norm(n)
        base = len(pts)
        for r in range(rings + 1):
            y = y0 + (y1 - y0) * r / rings
            pts += [(ax, y, az), (bx, y, bz)]
            nrm += [tuple(n)] * 2
            uvs += [((cell + 0.5) / len(CELLS), 0.5)] * 2
        for r in range(rings):
            a = base + 2 * r
            tris += [(a, a + 3, a + 2), (a, a + 1, a + 3)]
    return pts, nrm, uvs, tris


def weights(y):
    w = np.zeros(3)
    if y <= 0.24:
        w[0] = 1
    elif y <= 0.44:
        t = (y - 0.24) / 0.2
        w[0], w[1] = 1 - t, t
    elif y <= 0.57:
        w[1] = 1
    elif y <= 0.77:
        t = (y - 0.57) / 0.2
        w[1], w[2] = 1 - t, t
    else:
        w[2] = 1
    return w


def translate(v):
    m = Gf.Matrix4d(1.0)
    m.SetTranslate(Gf.Vec3d(*map(float, v)))
    return m


def add_layer(stage, skel, name, parts, opacity):
    pts, nrm, uvs, tris = [], [], [], []
    for p, n, u, t in parts:
        tris += [(a + len(pts), b + len(pts), c + len(pts)) for a, b, c in t]
        pts += p
        nrm += n
        uvs += u
    P, N, UV, F = (np.array(a, dtype=d) for a, d in ((pts, np.float32), (nrm, np.float32), (uvs, np.float32), (tris, np.int32)))
    W = np.array([weights(p[1]) for p in P])
    order = np.argsort(-W, axis=1)
    ji = np.zeros((len(P), 4), dtype=np.int32)
    jw = np.zeros((len(P), 4), dtype=np.float32)
    ji[:, :3] = order
    jw[:, :3] = np.take_along_axis(W, order, axis=1)
    ji[jw == 0] = 0

    mesh = UsdGeom.Mesh.Define(stage, f"/Figure/Rig/{name}")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(F)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F.ravel()))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(N))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, P.min(0))), Gf.Vec3f(*map(float, P.max(0)))]))
    UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(UV))
    bind = UsdSkel.BindingAPI.Apply(mesh.GetPrim())
    bind.CreateSkeletonRel().SetTargets([skel.GetPath()])
    bind.CreateJointIndicesPrimvar(False, 4).Set(Vt.IntArray.FromNumpy(ji.ravel()))
    bind.CreateJointWeightsPrimvar(False, 4).Set(Vt.FloatArray.FromNumpy(jw.ravel()))
    bind.CreateGeomBindTransformAttr(Gf.Matrix4d(1.0))

    base = f"/Figure/Materials/{name}"
    mat = UsdShade.Material.Define(stage, base)
    surf = UsdShade.Shader.Define(stage, f"{base}/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    reader = UsdShade.Shader.Define(stage, f"{base}/StReader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    tex = UsdShade.Shader.Define(stage, f"{base}/Palette")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("palette.png"))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
    surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    if opacity < 1:
        surf.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    return len(P), len(F)


def main(out):
    os.makedirs(out, exist_ok=True)
    write_palette(f"{out}/palette.png")
    stage = Usd.Stage.CreateNew(f"{out}/test.usdc")
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(FPS)
    stage.SetFramesPerSecond(FPS)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(120)
    figure = UsdGeom.Xform.Define(stage, "/Figure")
    stage.SetDefaultPrim(figure.GetPrim())
    Usd.ModelAPI(figure.GetPrim()).SetKind("component")
    UsdSkel.Root.Define(stage, "/Figure/Rig")

    local = [HEADS[i] - (HEADS[PARENT[i]] if PARENT[i] >= 0 else 0) for i in range(3)]
    skel = UsdSkel.Skeleton.Define(stage, "/Figure/Rig/Skeleton")
    skel.CreateJointsAttr(JOINTS)
    skel.CreateBindTransformsAttr(Vt.Matrix4dArray([translate(h) for h in HEADS]))
    skel.CreateRestTransformsAttr(Vt.Matrix4dArray([translate(v) for v in local]))

    # two clips on one timeline: frames 0-60 forward flexion (X), 60-120 side bend (Z)
    anim = UsdSkel.Animation.Define(stage, "/Figure/Rig/Skeleton/Anim")
    anim.CreateJointsAttr(JOINTS)
    anim.CreateTranslationsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in local]))
    anim.CreateScalesAttr(Vt.Vec3hArray([Gf.Vec3h(1, 1, 1)] * 3))
    rotations = anim.CreateRotationsAttr()

    def quat(axis, degrees):
        half = math.radians(degrees) / 2
        s = math.sin(half)
        return Gf.Quatf(math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s)

    for f in range(121):
        axis, peak, start = ((1, 0, 0), 35, 0) if f <= 60 else ((0, 0, 1), 30, 60)
        angle = peak * math.sin(math.pi * (f - start) / 60)
        rotations.Set(Vt.QuatfArray([Gf.Quatf(1, 0, 0, 0), quat(axis, angle), quat(axis, angle)]), f)
    UsdSkel.BindingAPI.Apply(skel.GetPrim()).CreateAnimationSourceRel().SetTargets([anim.GetPath()])

    stats = [
        add_layer(stage, skel, "Muscles", [column(0.0, 0.5, 6, 0, 0.08), column(0.5, 1.0, 6, 1, 0.08)], opacity=0.35),
        add_layer(stage, skel, "Bones", [column(0.0, 1.0, 12, 2, 0.03)], opacity=1.0),
    ]
    stage.GetRootLayer().Save()
    ok = UsdUtils.CreateNewARKitUsdzPackage(Sdf.AssetPath(f"{out}/test.usdc"), f"{out}/test.usdz")
    print(f"usdz written: {ok}, {os.path.getsize(f'{out}/test.usdz')} bytes, layers (verts, tris): {stats}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out")
