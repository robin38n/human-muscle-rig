import dataclasses
import shutil

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdSkel
from scipy.spatial import cKDTree

from pipeline import build, export_glb, export_usd, forms, lattice, meshops, metadata, model, pack, pose
from pipeline.checks import files, tissue
from pipeline.paths import DIST, ROOT
from tests.shapes import INFO
from tests.test_forms import shaped, skeleton
from tests.test_shape_files import LIMITS, decoded, driver


@dataclasses.dataclass
class _Part:
    points: np.ndarray
    moves: np.ndarray
    joints: np.ndarray
    weights: np.ndarray
    inverse: np.ndarray
    drive: forms.Forms

    def skin(self, turns, world):
        shares = self.drive.of_rotations(turns)
        V = self.points + np.tensordot(shares, self.moves, 1)
        return pose.skin(V, self.joints, self.weights, world @ self.inverse)


def _glb(path, sk, drives):
    g, read = files.read_glb(path)
    parts = {}
    for node in g["nodes"]:
        name = node.get("name")
        if name not in drives:
            continue
        mesh, skin = g["meshes"][node["mesh"]], g["skins"][node["skin"]]
        nodes = [g["nodes"][j] for j in skin["joints"]]
        assert [n["name"] for n in nodes] == sk.names
        parents = {child: i for i, n in enumerate(nodes) for child in n.get("children", ())}
        assert [parents.get(j, -1) for j in skin["joints"]] == sk.parents
        np.testing.assert_allclose([n.get("translation", [0, 0, 0]) for n in nodes], sk.offsets)
        assert mesh["extras"]["targetNames"] == drives[name].names
        (primitive,) = mesh["primitives"]
        attrs = primitive["attributes"]
        moves = np.stack([read(t["POSITION"]) for t in primitive["targets"]]) * mesh["extras"].get("shapeScale", 1)
        inverse = read(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        parts[name] = _Part(
            read(attrs["POSITION"]), moves, read(attrs["JOINTS_0"]), read(attrs["WEIGHTS_0"]), inverse, drives[name]
        )
    return parts


def _usd(path, sk, drives):
    stage = Usd.Stage.Open(str(path))
    skeleton = UsdSkel.Skeleton.Get(stage, "/Figure/Rig/Skel")
    assert list(skeleton.GetJointsAttr().Get()) == export_usd.joint_paths(sk)
    np.testing.assert_allclose(np.asarray(skeleton.GetRestTransformsAttr().Get())[:, 3, :3], sk.offsets)
    inverse = np.linalg.inv(np.asarray(skeleton.GetBindTransformsAttr().Get()).transpose(0, 2, 1))
    parts = {}
    for name, drive in drives.items():
        mesh = UsdGeom.Mesh.Get(stage, "/Figure/Rig/" + export_glb.prim(name))
        binding = UsdSkel.BindingAPI(mesh.GetPrim())
        assert list(binding.GetBlendShapesAttr().Get()) == drive.names
        points = np.asarray(mesh.GetPointsAttr().Get())
        moves = np.zeros((len(drive.names), *points.shape), np.float32)
        for i, target in enumerate(binding.GetBlendShapeTargetsRel().GetTargets()):
            shape = UsdSkel.BlendShape.Get(stage, target)
            moves[i, np.asarray(shape.GetPointIndicesAttr().Get())] = np.asarray(shape.GetOffsetsAttr().Get())
        joints = np.asarray(binding.GetJointIndicesPrimvar().Get()).reshape(len(points), -1)
        weights = np.asarray(binding.GetJointWeightsPrimvar().Get()).reshape(len(points), -1)
        bind = np.asarray(binding.GetGeomBindTransformAttr().Get()).T
        parts[name] = _Part(points, moves, joints, weights, inverse @ bind, drive)
    return parts


def _parts(figure, meta, path, kind, tmp_path):
    drives = {name: driver(layer, meta) for name, layer in figure.layers.items() if layer.drive}
    if kind == "glbMeshopt":
        path = decoded(path, tmp_path / "decoded.glb")
    parts = (_usd if kind == "usdz" else _glb)(path, figure.skeleton, drives)
    assert parts.keys() == drives.keys()
    return parts


def _bounds(Y, P, faces, area):
    direct = np.linalg.norm(Y - P, axis=1)
    for F in faces:
        start = int(F.min())
        part = slice(start, int(F.max()) + 1)
        most, largest = forms.spread(direct[part], area[part])
        if most <= forms.MEANT and largest <= forms.LARGEST:
            yield most, largest
        else:
            yield forms.by_structure(Y[part], P[part], [F - start], area[part])[0]


def _check(sk, parts, region, side, X, faces, names, turns, places, kind):
    selected = [part for part in parts.values() if any(f.id == f"{region}_{side}" for f in part.drive.forms)]
    flip = np.array([-1, 1, 1]) if side == "l" else 1
    motion = pose.Motion(sk, [])

    def surface(q):
        if side == "l":
            q = q[sk.mirror] * [1, -1, -1, 1]
        world = pose.world_matrices(sk, q)
        return np.concatenate([part.skin(q, world) for part in selected]) * flip

    rest = surface(motion.solve({}))
    distance, where = cKDTree(rest).query(X)
    assert distance.max() <= LIMITS[kind][0] and len(np.unique(where)) == len(X)
    F = np.concatenate(faces)
    area = np.bincount(F.ravel(), np.repeat(meshops.face_areas(X, F) / 3, 3), len(X))
    volume = np.array([meshops.volume(rest[where], f) for f in faces])
    for angles, held, Y in places:
        P = surface(motion.solve(forms.spec_of(turns, angles)))[where]
        errors = _bounds(Y, P, faces, area)
        for name, f, before, (most, largest) in zip(names, faces, volume, errors):
            change = abs(meshops.volume(P, f) / before - 1)
            assert most <= forms.MEANT and largest <= forms.LARGEST and change <= forms.VOLUME, (
                region,
                side,
                name,
                angles,
                held,
                most,
                largest,
                change,
            )


@pytest.mark.parametrize("kind", ["glb", "glbMeshopt", "usdz"])
def test_fitted_and_held_surfaces_after_skinning(release, kind, tmp_path):
    if not any(layer.drive for layer in release.figure.layers.values()):
        pytest.skip("this body has no shapes")
    path = DIST / files.FILES["full"][kind]
    parts = _parts(release.figure, files._metadata(), path, kind, tmp_path)
    meshes, proofs = lattice.load_meshes(), forms.proofs()
    assert proofs
    for region, (names, turns, places) in proofs.items():
        own, faces = tissue._region(release.rigged, meshes, names)
        X = np.concatenate([layer.V[mine] for layer, mine in own]).astype(float)
        for side in "rl":
            _check(release.figure.skeleton, parts, region, side, X, faces, names, turns, places, kind)


@pytest.mark.parametrize("kind", ["glb", "glbMeshopt", "usdz"])
def test_skinning_uses_exported_offsets_joint_indices_and_weights(kind, tmp_path):
    sk = skeleton()
    figure = pack.complete(shaped(sk))
    meta = {"shapes": metadata._shapes(model.shapes_of(pack.scaled(figure)))}
    path = tmp_path / "figure.glb"
    if kind == "usdz":
        path = tmp_path / "figure.usdz"
        export_usd.write(path, figure, [], INFO)
    else:
        export_glb.write(path, figure, [], INFO)
        if kind == "glbMeshopt":
            if not shutil.which("node") or not (ROOT / "node_modules/@gltf-transform/cli").exists():
                pytest.skip("install the meshopt tools first")
            packed = tmp_path / "figure.meshopt.glb"
            build.compress(path, packed)
            path = packed
    parts = _parts(figure, meta, path, kind, tmp_path)
    q = np.tile([0.0, 0, 0, 1], (len(sk.names), 1))
    rest = pose.world_matrices(sk, q)
    order = {name: cKDTree(part.skin(q, rest)).query(figure.layers[name].V)[1] for name, part in parts.items()}
    q[1], q[3], q[4] = pose.quat([0, 1, 0], 25), pose.quat([0, 0, 1], 70), pose.quat([0, 0, -1], 90)
    world = pose.world_matrices(sk, q)
    for name, part in parts.items():
        expected = pose.skinned(figure.layers[name], pose.skin_matrices(sk, world))
        actual = part.skin(q, world)[order[name]]
        assert np.linalg.norm(actual - expected, axis=1).max() <= LIMITS[kind][0]
