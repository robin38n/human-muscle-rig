"""What the skin of a raised arm takes beside its joints: the rule of a morph, and that every reader poses it alike."""

import dataclasses
import pickle

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdSkel
from scipy.spatial import cKDTree

from pipeline import drape, export_glb, export_usd, meshops, model, morphs, pose, verify
from pipeline.checks import files as release_files
from pipeline.paths import BODIES, build_of
from tests.shapes import INFO, chain_skeleton, tiny_clip, tiny_model


def bent(degrees):
    """Skin matrices of the chain of tiny_model with its last joint turned about x, and its first by as much."""
    sk = chain_skeleton()
    q = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
    q[[0, 2]] = pose.quat([1.0, 0.0, 0.0], degrees)
    return pose.skin_matrices(sk, pose.world_matrices(sk, q))


def morphed_model():
    """tiny_model with two morphs of its last joint against the one before: one pushes the top corners out to the side,
    the other lifts the bottom ones."""
    m = tiny_model()
    layer = m.layers["muscles"]
    top, bottom = (np.flatnonzero(up).astype(np.uint32) for up in (layer.V[:, 1] > 0.5, layer.V[:, 1] < 0.5))
    aside, up = (np.tile(np.float32(way), (4, 1)) for way in ([0.02, 0.0, 0.0], [0.0, 0.01, 0.0]))
    both = [
        model.Morph("j2_12", (2, 1, 1, 2), top, aside, 3 * aside),
        model.Morph("j2_11", (2, 1, 1, 1), bottom, up, 0 * up),
    ]
    m.layers["muscles"] = dataclasses.replace(layer, morphs=both)
    return m


def test_a_pose_takes_of_a_morph_an_entry_of_one_joint_s_turn_as_another_sees_it_and_nothing_at_rest():
    rules = [(2, 1, row, column) for row in range(3) for column in range(3)]
    assert np.allclose(pose.morph_weights(rules, bent(0)), 0)
    turned = np.array(
        [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    )  # by 90 degrees about x: what turns both joints does not count
    assert np.allclose(pose.morph_weights(rules, bent(90)).reshape(3, 3), turned - np.eye(3))
    assert np.allclose(pose.morph_weights(rules, np.stack([bent(0), bent(90)]))[1], (turned - np.eye(3)).ravel())


def test_a_morph_moves_points_before_the_joints_turn_them_however_they_are_posed():
    m, M = morphed_model(), bent(90)
    layer = m.layers["muscles"]
    V = layer.V.astype(np.float64)
    V[layer.V[:, 1] > 0.5] += [-0.02, 0, 0]  # the entries are -1 for the one and, less 1 at rest, -1 for the other
    V[layer.V[:, 1] < 0.5] += [0, -0.01, 0]
    wanted = pose.skin(V, layer.joints, layer.weights, M)
    assert np.allclose(pose.skinned(layer, M), wanted) and np.allclose(pose.skinned(layer, M, [6, 1]), wanted[[6, 1]])
    ahead = pose.Skinned(m.skeleton, layer.V, layer.joints, layer.weights, layer.morphs)
    assert np.allclose(ahead.posed(M), wanted)
    assert np.allclose(list(ahead.each(np.stack([bent(0), M]))), [layer.V, wanted], atol=1e-6)


def test_glb_and_usdz_hold_the_same_morphs_in_the_same_order(tmp_path):
    m = morphed_model()
    layer = m.layers["muscles"]
    export_glb.write(tmp_path / "model.glb", m, [], INFO)
    export_usd.write(str(tmp_path / "model.usdz"), m, [], INFO)
    gltf, accessor = verify.read_glb(tmp_path / "model.glb")
    mesh = gltf["meshes"][0]
    assert mesh["weights"] == [0.0, 0.0] and mesh["extras"]["targetNames"] == [morph.name for morph in layer.morphs]
    targets = [{key: accessor(k) for key, k in target.items()} for target in mesh["primitives"][0]["targets"]]
    for morph, target in zip(layer.morphs, targets, strict=True):
        for key, values in (("POSITION", morph.moves), ("NORMAL", morph.turns)):
            whole = np.zeros((len(layer.V), 3), np.float32)
            whole[morph.points] = values
            assert np.allclose(target[key], whole)
    stage = Usd.Stage.Open(str(tmp_path / "model.usdz"))
    of_usd = UsdGeom.Mesh(stage.GetPrimAtPath("/Figure/Rig/Muscles"))
    names = mesh["extras"]["targetNames"]
    assert release_files._same_morphs(stage, of_usd, names, targets)
    assert not release_files._same_morphs(stage, of_usd, names[::-1], targets)
    assert not release_files._same_morphs(stage, of_usd, names, targets[::-1])


def test_a_clip_in_the_files_takes_of_the_morphs_what_its_poses_do(tmp_path):
    """So a program that only plays the complete files shows the skin of raised arms as an app that sets them does."""
    m = morphed_model()
    clip = tiny_clip(m)
    turns = 20.0 * np.arange(len(clip["times"]))
    clip["rotations"][:, 2] = [pose.quat([1.0, 0.0, 0.0], degrees) for degrees in turns]
    taken = pose.clip_weights(m.skeleton, clip, m.morphs)
    assert np.allclose(taken, np.stack([-np.sin(np.radians(turns)), np.cos(np.radians(turns)) - 1], axis=1))
    export_glb.write(tmp_path / "model.glb", m, [clip], INFO)
    gltf, accessor = verify.read_glb(tmp_path / "model.glb")
    animation = gltf["animations"][0]
    (channel,) = [c for c in animation["channels"] if c["target"]["path"] == "weights"]
    sampler = animation["samplers"][channel["sampler"]]
    assert "mesh" in gltf["nodes"][channel["target"]["node"]]
    assert np.allclose(accessor(sampler["input"]), clip["times"])
    assert np.allclose(accessor(sampler["output"]).reshape(-1, 2), taken)
    export_usd.write(str(tmp_path / "model.usdz"), m, [clip], INFO, rest_frame=False)
    stage = Usd.Stage.Open(str(tmp_path / "model.usdz"))
    timeline = UsdSkel.Animation(stage.GetPrimAtPath(export_usd.TIMELINE))
    assert list(timeline.GetBlendShapesAttr().Get()) == [morph.name for morph in m.morphs]
    for frame in export_usd.frames_needed(clip):
        assert np.allclose(timeline.GetBlendShapeWeightsAttr().Get(frame), taken[frame])


def test_a_part_without_morphs_beside_one_with_them_has_targets_that_do_nothing(tmp_path):
    m = morphed_model()  # as glTF asks for the same number in every part of a mesh
    m.layers["bones"] = dataclasses.replace(m.layers["muscles"], name="bones", morphs=[])
    export_glb.write(tmp_path / "model.glb", m, [], INFO)
    export_usd.write(str(tmp_path / "model.usdz"), m, [], INFO)
    gltf, accessor = verify.read_glb(tmp_path / "model.glb")
    still = [{key: accessor(k) for key, k in t.items()} for t in gltf["meshes"][0]["primitives"][1]["targets"]]
    assert len(still) == 2 and not any(values.any() for target in still for values in target.values())
    stage = Usd.Stage.Open(str(tmp_path / "model.usdz"))
    of_usd = UsdGeom.Mesh(stage.GetPrimAtPath("/Figure/Rig/Bones"))
    assert release_files._same_morphs(stage, of_usd, gltf["meshes"][0]["extras"]["targetNames"], still)


def test_a_file_without_morphs_says_nothing_of_them(tmp_path):
    export_glb.write(tmp_path / "model.glb", tiny_model(), [], INFO)
    mesh = verify.read_glb(tmp_path / "model.glb")[0]["meshes"][0]
    assert "weights" not in mesh and "targets" not in mesh["primitives"][0]


@pytest.fixture(scope="module", params=BODIES)
def built(request):
    path = build_of(request.param) / "cover.pkl"
    if not path.exists():
        pytest.skip(f"build the {request.param} cover first")
    return pickle.loads(path.read_bytes())


def test_each_shoulder_has_its_own_morphs_the_left_the_right_one_s_mirror_image(built):
    skin, sk = built.layers["skin"], built.skeleton
    names = [morph.name for morph in skin.morphs]
    assert len(set(names)) == len(names) and names == [morph.name for morph in built.layers["fat"].morphs]
    right, left = (drape.matrices(sk, {f"upper_arm_{side}": {"abduction": 120}}) for side in "rl")
    P, Q = pose.skinned(skin, right), pose.skinned(skin, left)
    assert cKDTree(Q * [-1, 1, 1]).query(P)[0].max() < 1e-5
    much = pose.morph_weights([morph.rule for morph in skin.morphs], right)
    own = len(morphs.RULES)
    assert np.abs(much[:own]).max() > 0.5 and np.abs(much[own:]).max() < 1e-6


def test_morphs_leave_the_forearms_and_what_the_head_turns(built):
    sk = built.skeleton
    still = [j for name in ("head", "forearm_r", "forearm_l") for j in sk.below(sk.index(name))]
    for layer in built.layers.values():
        held = (np.isin(layer.joints, still) * layer.weights).sum(axis=1)
        for morph in layer.morphs:
            assert np.abs(morph.moves[held[morph.points] > 0.95]).max(initial=0) < 1e-4, (layer.name, morph.name)


@pytest.mark.parametrize("arm", [{"abduction": 90}, {"abduction": 148, "rotation": 45}, {"flexion": 178},
                                 {"flexion": 178, "rotation": -50}, {"flexion": 163, "rotation": -100}])  # fmt: skip
def test_with_its_morphs_the_skin_of_a_raised_arm_hardly_folds(built, arm):
    skin, sk = built.layers["skin"], built.skeleton
    M, shoulder = drape.matrices(sk, {"upper_arm": arm}), sk.index("upper_arm_r")
    # along a border of two colours points are there twice
    _, first, same = np.unique(skin.V, axis=0, return_index=True, return_inverse=True)
    F = same.ravel()[skin.F.astype(np.int64)]
    middle = (M[shoulder] @ np.append(sk.positions[shoulder], 1))[:3]

    def folded(P):
        P = P[first]
        out = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
        inside_out = (out * meshops.vertex_normals(P, F)[F].mean(axis=1)).sum(axis=1) < 0
        area = np.linalg.norm(out, axis=1) * (np.linalg.norm(P[F].mean(axis=1) - middle, axis=1) < 0.2)
        return area[inside_out].sum() / area.sum()

    assert folded(pose.skinned(skin, M)) < 0.004
