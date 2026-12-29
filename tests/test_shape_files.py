"""What reaches the skin after a player reads the shapes, their normals and the clips back from the files."""

import dataclasses
import struct
import subprocess

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdSkel
from scipy.spatial import cKDTree

from pipeline import export_glb, export_usd, forms
from pipeline.checks import files
from pipeline.paths import DIST, ROOT


def decoded(path, target):
    """Give the ordinary accessor reader the buffer that the viewer's decoder sees."""
    js = """
        import {readFileSync} from "node:fs";
        import {MeshoptDecoder} from "./viewer/node_modules/three/examples/jsm/libs/meshopt_decoder.module.js";
        const b = readFileSync(process.argv[1]);
        const end = 20 + b.readUInt32LE(12);
        const g = JSON.parse(b.subarray(20, end));
        const result = Buffer.alloc(g.buffers[1].byteLength);
        await MeshoptDecoder.ready;
        for (const v of g.bufferViews) {
          if (v.buffer !== 1) continue;
          const e = v.extensions.EXT_meshopt_compression;
          const start = end + 8 + e.byteOffset;
          MeshoptDecoder.decodeGltfBuffer(result.subarray(v.byteOffset, v.byteOffset + v.byteLength),
            e.count, e.byteStride, b.subarray(start, start + e.byteLength), e.mode, e.filter);
        }
        process.stdout.write(result);
    """
    binary = subprocess.check_output(["node", "--input-type=module", "-e", js, str(path)], cwd=ROOT)
    raw = path.read_bytes()
    target.write_bytes(raw[: 28 + struct.unpack_from("<I", raw, 12)[0]] + binary)
    return target


def glb(path, clips):
    g, read = files.read_glb(path)
    shares = files.glb_shares(path)
    meshes = {m["name"]: m for m in g["meshes"]}
    assert "KHR_mesh_quantization" in g["extensionsRequired"]
    for mesh in g["meshes"]:
        if "weights" not in mesh:
            continue
        prim = mesh["primitives"][0]
        for target in prim["targets"]:
            pos, normal = (g["accessors"][target[key]] for key in ("POSITION", "NORMAL"))
            if "sparse" in pos:
                # At most 14 bytes per moved point in the plain figure even before sharing between sides.
                a, b = pos["sparse"], normal["sparse"]
                assert a["indices"] == b["indices"]
                views = a["indices"], a["values"], b["values"]
                assert sum(g["bufferViews"][v["bufferView"]]["byteLength"] for v in views) <= 14 * a["count"]
    for name, p in files.glb_parts(g):
        bind = files.glb_bind(g, read, p).astype(float)
        basis = bind / np.linalg.norm(bind[0])

        def points(attrs, bind=bind, basis=basis):
            return np.hstack([read(attrs["POSITION"]) @ bind, read(attrs["NORMAL"]) @ basis])

        rest = points(p["attributes"])
        if "targets" not in p:
            yield name, rest, None, None, 1
            continue
        mesh = meshes[name]
        assert not any(mesh["weights"])
        weights = np.concatenate([shares[c["name"]][name] for c in clips])
        moves = np.stack([points(t) for t in p["targets"]])
        yield name, rest, moves, weights, mesh["extras"].get("shapeScale", 1)


def usd(path, clips, layers):
    stage = Usd.Stage.Open(str(path))
    anim = UsdSkel.Animation.Get(stage, export_usd.TIMELINE)
    names = list(anim.GetBlendShapesAttr().Get())
    weights = anim.GetBlendShapeWeightsAttr()
    assert not any(weights.Get(0))
    starts, _ = export_usd.timeline(clips)
    taken = np.array([weights.Get(t + f) for t, c in zip(starts, clips) for f in range(len(c["times"]))])
    for name, layer in layers.items():
        mesh = UsdGeom.Mesh.Get(stage, "/Figure/Rig/" + export_glb.prim(name))
        binding = UsdSkel.BindingAPI(mesh.GetPrim())
        bind = np.array(binding.GetGeomBindTransformAttr().Get())[:3, :3]
        rest = np.hstack([np.array(a.Get()) @ bind for a in (mesh.GetPointsAttr(), mesh.GetNormalsAttr())])
        if not layer.drive:
            yield name, rest, None, None, 1
            continue
        assert list(binding.GetBlendShapesAttr().Get()) == layer.drive.names
        paths = binding.GetBlendShapeTargetsRel().GetTargets()
        moves = np.zeros((len(paths), *rest.shape))
        for k, target in enumerate(paths):
            shape = UsdSkel.BlendShape.Get(stage, target)
            points = np.asarray(shape.GetPointIndicesAttr().Get())
            moves[k, points, :3] = np.asarray(shape.GetOffsetsAttr().Get()) @ bind
            moves[k, points, 3:] = np.asarray(shape.GetNormalOffsetsAttr().Get()) @ bind
        yield name, rest, moves, taken[:, [names.index(n) for n in layer.drive.names]], 1


def worst(a, b):
    """Largest distance in metres and angle in degrees, even where the sum of the normals is short."""
    norm = lambda x: np.linalg.norm(x, axis=-1)  # noqa: E731
    n, m = a[..., 3:], b[..., 3:]
    chord = norm(n / norm(n)[..., None] - m / norm(m)[..., None])
    return np.array([norm(a[..., :3] - b[..., :3]).max(), np.degrees(2 * np.arcsin(chord.max() / 2))])


def peaks(form):
    # For hinge joints the stored poses include an extra half turn. The distances *between* them are unchanged.
    near = np.einsum("aji,bji->abj", form.poses, form.poses)
    width2 = form.width**2 + np.minimum(form.scale, 0).sum(1)
    kernel = np.sqrt((1 - near**2) @ np.abs(form.scale).T + width2).sum(-1)
    return np.abs(kernel @ form.factors + form.offset).max(0)


def driver(layer, meta):
    """The function an app reads, keeping the model's indices into the skeleton."""
    by_id = {form["id"]: form for form in meta["shapes"]}
    found = []
    for form in layer.drive.forms:
        entry = by_id[form.id]
        assert entry["names"] == form.names and entry["joints"] == form.joints
        arrays = {key: np.array(entry[key]) for key in ("scale", "width", "poses", "offset", "factors")}
        found.append(dataclasses.replace(form, **arrays))
    return forms.Forms(found)


# metres and degrees that a point may be off its place in the model: the compressed file keeps those at rest in steps of
# 0.015 mm, and a move in steps of 0.006
LIMITS = {"glb": (1e-5, 1), "glbMeshopt": (3e-5, 2), "usdz": (1e-5, 1)}


def extremes(drive, rotations):
    fitted = np.concatenate([peaks(form) for form in drive.forms])
    return np.diag(np.maximum(fitted, np.abs(drive.of_rotations(rotations)).max(0)))


@pytest.mark.parametrize("kind", ["glb", "glbMeshopt", "usdz"])
def test_every_point_and_normal_before_skinning(release, kind, tmp_path):
    clips, figure = release.clips, release.figure
    if not any(layer.drive for layer in figure.layers.values()):
        pytest.skip("this body has no shapes")
    path = DIST / files.FILES["full"][kind]
    if kind == "glbMeshopt":
        path = decoded(path, tmp_path / "decoded.glb")
    parts = usd(path, clips, figure.layers) if kind == "usdz" else glb(path, clips)
    rotations = np.concatenate([c["rotations"] for c in clips])
    meta = files._metadata()
    poses = np.array(
        [
            [entry["rotations"].get(name, [0, 0, 0, 1]) for name in figure.skeleton.names]
            for entry in meta["poses"].values()
        ]
    )
    poses /= np.linalg.norm(poses, axis=2, keepdims=True)
    all_turns = np.concatenate([poses, rotations])
    biggest = np.zeros(2)
    found = []
    for name, rest, moves, taken, scale in parts:
        layer = figure.layers[name]
        found.append(name)
        assert len(rest) == len(layer.V)
        order = np.arange(len(rest))
        if kind == "glbMeshopt":  # in an order of its own: by the place, and by the normal where two lie at one
            six = [1, 1, 1, 1e-4, 1e-4, 1e-4]
            order = cKDTree(np.hstack([layer.V, layer.N]) * six).query(rest * six)[1]
        base = np.hstack([layer.V, layer.N])[order].astype(float)
        biggest = np.maximum(biggest, worst(rest, base))
        if not layer.drive:
            continue
        original = layer.shapes[order].copy()
        # As in the original files, only points moved by more than three micrometres have normal offsets.
        original[np.linalg.norm(original[:, :, :3], axis=2) <= 3e-6] = 0
        reference = original.transpose(1, 0, 2).reshape(len(moves), -1)
        driven = driver(layer, meta)
        alone, keyed = extremes(layer.drive, all_turns), extremes(driven, all_turns) * scale
        played = layer.drive.of_rotations(all_turns), np.vstack([driven.of_rotations(poses) * scale, taken])
        # one shape by itself, or taken the other way, may leave next to nothing of a normal: there only places count
        by_itself = np.vstack([alone, -alone]), np.vstack([keyed, -keyed])
        for (expected, actual), counts in ((played, [1, 1]), (by_itself, [1, 0])):
            for i in range(0, len(actual), 32):
                frames = slice(i, i + 32)
                want = base + (expected[frames] @ reference).reshape(-1, *base.shape)
                got = rest + (actual[frames] @ moves.reshape(len(moves), -1)).reshape(-1, *rest.shape)
                biggest = np.maximum(biggest, worst(want, got) * counts)
        assert (biggest <= LIMITS[kind]).all(), (name, biggest)
    assert found == list(figure.layers)
    print(kind, biggest[0] * 1000, "mm", biggest[1], "degrees")


def test_meshopt_indices_keep_the_width_of_each_part(release, tmp_path):
    for key in ("files", "complete"):
        meta = files._metadata()
        if not meta.get("shapes"):
            pytest.skip("this body has no shapes")
        entry = meta["files"] if key == "files" else meta["complete"]["files"]
        path = DIST / entry["glbMeshopt"]
        data, read = files.read_glb(decoded(path, tmp_path / "decoded.glb"))
        for _, p in files.glb_parts(data):
            index = data["accessors"][p["indices"]]
            view = data["bufferViews"][index["bufferView"]]["extensions"]["EXT_meshopt_compression"]
            assert view["byteStride"] == np.dtype(files.COMPONENT[index["componentType"]]).itemsize
            assert read(p["indices"]).max() < data["accessors"][p["attributes"]["POSITION"]]["count"]
        # and the sides that share their points in the plain file share them here: held twice they made a file of 4.4 MB
        # one of 6.9, for a few triangles that stood in another order
        twins = []
        for g in (files.read_glb(DIST / entry["glb"])[0], data):
            of = {name: p["attributes"]["POSITION"] for name, p in files.glb_parts(g)}
            twins.append({name for name in of if "_r_" in name and of[name] == of[name.replace("_r_", "_l_")]})
        assert twins[0] and twins[0] == twins[1]
