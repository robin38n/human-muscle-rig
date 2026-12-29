import dataclasses
import shutil

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdSkel
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from pipeline import build, compact, export_glb, export_usd, forms, lattice, meshops, metadata, model, pack, pose
from pipeline.checks import files, tissue
from pipeline.paths import BODY, CARRIED, DIST, ROOT
from pipeline.tissue import anatomy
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
    faces: np.ndarray
    u: np.ndarray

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
            read(attrs["POSITION"]),
            moves,
            read(attrs["JOINTS_0"]),
            read(attrs["WEIGHTS_0"]),
            inverse,
            drives[name],
            read(primitive["indices"]).reshape(-1, 3),
            read(attrs["TEXCOORD_0"])[:, 0],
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
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        u = np.asarray(UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("st").Get())[:, 0]
        parts[name] = _Part(points, moves, joints, weights, inverse @ bind, drive, faces, u)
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


@pytest.fixture(scope="module", params=["glb", "glbMeshopt", "usdz"])
def exported_parts(release, request, tmp_path_factory):
    if not any(layer.drive for layer in release.figure.layers.values()):
        pytest.skip("this body has no shapes")
    kind, meta = request.param, files._metadata()
    path = DIST / files.FILES["full"][kind]
    return kind, meta, _parts(release.figure, meta, path, kind, tmp_path_factory.mktemp(kind))


def test_fitted_and_held_surfaces_after_skinning(release, exported_parts):
    kind, _, parts = exported_parts
    meshes, proofs = lattice.load_meshes(), forms.proofs()
    assert proofs
    for region, (names, turns, places) in proofs.items():
        own, faces = tissue._region(release.rigged, meshes, names)
        X = np.concatenate([layer.V[mine] for layer, mine in own]).astype(float)
        for side in "rl":
            _check(release.figure.skeleton, parts, region, side, X, faces, names, turns, places, kind)


@pytest.fixture(scope="module")
def held_clips(release):
    sk = release.figure.skeleton
    folder = ROOT / "motion" / (BODY if CARRIED else "") / "handstand"
    clips = {c["name"]: c for c in release.clips}
    held = {}
    for name in anatomy.table()["held_clips"]:
        if name in clips:
            clip = clips[name]
            count, q, root = len(clip["times"]), clip["rotations"], clip["root_translation"]
        else:
            clip = compact.unpack((folder / f"{name}.json.deflate").read_bytes())
            count, root = clip["frames"], np.asarray(clip["rootTranslation"])
            q = np.tile(pose.IDENTITY, (count, len(sk.names), 1))
            for joint, turns in clip["rotations"].items():
                assert len(turns) == count
                q[:, sk.index(joint)] = turns
        assert clip["name"] == name and q.shape == (count, len(sk.names), 4) and root.shape == (count, 3)
        held[name] = q, pose.world_matrices(sk, q, root)
    return held


def test_all_six_held_clips_have_moving_frames(held_clips):
    assert set(held_clips) == {"squat", "chin_up", "box_pike_push_up", "kick_up", "wall_handstand_push_up", "wall_walk"}
    for name, (q, world) in held_clips.items():
        assert len(q) == len(world) and np.isfinite(world).all() and np.any(np.diff(q, axis=0)), name


def _groups(part, meta):
    owner = {s["cell"]: s["id"] for s in meta["structures"]}
    owner.update({p["cell"]: p["covering"] for p in meta.get("patches", ())})
    cells = np.floor(part.u[part.faces] * meta["palette"]["cells"]).astype(int)
    assert np.all(cells == cells[:, :1])
    names, group, counts = np.unique([owner[c] for c in cells[:, 0]], return_inverse=True, return_counts=True)
    return names, part.faces[np.argsort(group)], np.cumsum(counts) - counts


def _volumes(part, faces, starts, turns, world):
    n = len(part.points)
    offsets = np.arange(n + 1) * part.joints.shape[1]
    weights = csr_matrix(
        (part.weights.astype(float).ravel(), part.joints.flatten(), offsets), shape=(n, len(part.inverse))
    )
    weights.eliminate_zeros()
    shares = part.drive.of_rotations(turns)
    volumes = []
    for first in range(0, len(turns), pose.BLOCK):
        block = slice(first, first + pose.BLOCK)
        V = part.points[:, None] + np.einsum("fk,knc->nfc", shares[block], part.moves, optimize=True)
        M = (world[block] @ part.inverse)[:, :, :3].swapaxes(0, 1)
        blended = (weights @ M.reshape(len(M), -1)).reshape(n, -1, 3, 4)
        P = np.einsum("nfij,nfj->nfi", blended[..., :3], V) + blended[..., 3]
        a, b, c = (P[i] for i in faces.T)
        signed = np.einsum("nfi,nfi->nf", a, np.cross(b, c))
        volumes.append(np.add.reduceat(signed, starts) / 6)
    return np.concatenate(volumes, axis=1).T


def _check_volumes(clip, names, before, volumes):
    change = np.abs(volumes / before - 1)
    frame, i = np.unravel_index(change.argmax(), change.shape)
    assert change[frame, i] <= forms.VOLUME, (
        f"{clip} frame {frame}: {names[i]} volume changed by {change[frame, i]:.4%}"
    )


def test_each_muscle_keeps_its_volume_in_every_frame_after_skinning(release, exported_parts, held_clips):
    _, meta, parts = exported_parts
    sk = release.figure.skeleton
    rest = pose.Motion(sk, []).solve({})
    world = pose.world_matrices(sk, rest)
    checked = set()
    for part in parts.values():
        names, faces, starts = _groups(part, meta)
        assert checked.isdisjoint(names)
        checked.update(names)
        V = part.skin(rest, world)
        before = np.array([meshops.volume(V, F) for F in np.split(faces, starts[1:])])
        for clip, (q, matrices) in held_clips.items():
            _check_volumes(clip, names, before, _volumes(part, faces, starts, q, matrices))
    regions = anatomy.table()["regions"].values()
    assert checked == {f"{name}_{side}" for region in regions for name in region["soft"] for side in "rl"}


def test_the_largest_change_identifies_the_frame_and_muscle():
    volumes = np.array([[1.0, 3.0], [1.01, 3.03], [1.0, 3.3]])
    _check_volumes("bend", ["a", "b"], volumes[0], volumes[:2])
    with pytest.raises(AssertionError, match="bend frame 2: b volume"):
        _check_volumes("bend", ["a", "b"], volumes[0], volumes)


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
    still = q.copy()
    rest = pose.world_matrices(sk, q)
    order = {name: cKDTree(part.skin(q, rest)).query(figure.layers[name].V)[1] for name, part in parts.items()}
    q[1], q[3], q[4] = pose.quat([0, 1, 0], 25), pose.quat([0, 0, 1], 70), pose.quat([0, 0, -1], 90)
    world = pose.world_matrices(sk, q)
    for name, part in parts.items():
        expected = pose.skinned(figure.layers[name], pose.skin_matrices(sk, world))
        actual = part.skin(q, world)[order[name]]
        assert np.linalg.norm(actual - expected, axis=1).max() <= LIMITS[kind][0]

        rotations = np.stack([still, q] * (pose.BLOCK + 1))
        faces = np.array_split(part.faces, 2)
        starts = [0, len(faces[0])]
        volumes = _volumes(part, part.faces, starts, rotations, pose.world_matrices(sk, rotations))
        expected = [[meshops.volume(part.skin(p, w), F) for F in faces] for p, w in [(still, rest), (q, world)]]
        np.testing.assert_allclose(volumes, expected * (pose.BLOCK + 1), atol=1e-14)
