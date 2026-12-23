"""The rig's places on the built models, and the hands of the shipped poses and clips: palms flat on the floor (ADR 5),
fingers and thumb round the bar (ADR 7)."""

import json

import numpy as np
import pytest

from pipeline import anchors, pose, rig, verify
from pipeline.paths import BODIES, DIST, PROJECT, RIG, dist_of
from pipeline.rig import MIRROR_POINT

X = np.eye(3)[0]


def test_the_rigs_places_lie_on_the_skin_and_face_out_of_it(m):
    found = anchors.load(m.skeleton)
    for name in ("seat", "forearm", "foot_edge", "shin", "instep", "ankle", "hand_back", "fist", "upper_arm_back"):
        assert {f"{name}_r", f"{name}_l"} <= set(found), name
    assert found["seat_r"].joint == found["seat_l"].joint == m.skeleton.index("pelvis")
    assert "forehead" in found and "crown" in found and "hips_front" in found and found["hips_front"].joint is None
    rest = pose.world_matrices(m.skeleton, np.tile(pose.IDENTITY, (len(m.skeleton.names), 1)))
    for name in (
        *("forearm_r", "foot_edge_l", "shin_r", "instep_l", "ankle_r", "forehead", "hand_back_r", "fist_r"),
        *("crown", "upper_arm_back_r", "upper_arm_back_l"),
    ):
        anchor = found[name]
        point, skin = anchor.at(m.skeleton, m.layers, rest), anchor.surface(m.skeleton, m.layers, rest)
        nearest = skin[np.argmin(np.linalg.norm(skin - point, axis=1))]
        assert np.linalg.norm(nearest - point) < 0.004, name  # on the skin
        assert np.isclose(np.linalg.norm(anchor.facing), 1.0)
        middle = skin.mean(axis=0)  # the facing points out: from the middle of the region's part near it to the point
        assert (point - middle) @ np.asarray(anchor.facing) > 0, name


def test_the_back_of_the_upper_arm_stays_on_the_skin_with_the_elbow_bent_to_90(m):
    sk, back = m.skeleton, anchors.load(m.skeleton)["upper_arm_back_r"]
    moves = pose.Motion(sk, path=[])
    for degrees in (0, 90):  # the triceps bulges with the bend: 2.4 mm off the point at 90
        world = pose.world_matrices(sk, moves.solve({"forearm": {"flexion": degrees}}))
        skin = back.surface(sk, m.layers, world)
        assert np.linalg.norm(skin - back.at(sk, m.layers, world), axis=1).min() < 0.003, degrees


@pytest.mark.parametrize(
    "name, flexion", [("palm_heel", 0), ("palm_heel", -35), ("palm_heel", -60), ("false_grip", 45), ("false_grip", 55)]
)
def test_a_bar_through_a_hand_on_top_of_it_lies_against_the_heel_of_the_hand(m, name, flexion, tmp_path):
    # `palm` is the middle of a bar in the hollow of the closed fingers; on top of a bar and in the false grip the bar
    # lies against the heel of the hand: one of 14 mm radius through the anchor, across the hand, touches hand and
    # forearm there and enters them by at most 1.3 mm, as `palm` enters the closed hand
    sk = m.skeleton
    anchor = anchors.load(sk)[name + "_r"]
    path = tmp_path / "hand.yaml"
    path.write_text(f"poses:\n  held: {{base: bar_grip, hand: {{flexion: {flexion}}}}}\n")
    world = pose.world_matrices(sk, pose.Motion(sk, [RIG / "motion", path]).local("held")[0])
    hand = sk.index("hand_r")
    along = sk.positions[sk.index("middle_01_r")] - sk.positions[hand]
    out = np.asarray(anchor.facing) - (np.asarray(anchor.facing) @ along) * along / (along @ along)
    across = world[hand, :3, :3] @ np.cross(along, out) / np.linalg.norm(np.cross(along, out))
    parts = ("hand", "forearm", "radius")
    near = [j for j, joint in enumerate(sk.names) if joint.endswith("_r") and joint.startswith(parts)]
    matrices, deepest = pose.skin_matrices(sk, world), -1.0
    for layer in m.layers.values():
        own = anchors.bound_to(layer, near)
        P = pose.skin(layer.V[own].astype(np.float64), layer.joints[own], layer.weights[own], matrices)
        P -= anchor.at(sk, m.layers, world)
        P -= np.outer(P @ across, across)
        deepest = max(deepest, 0.014 - np.linalg.norm(P, axis=1).min(initial=1.0))
    assert 0.0003 < deepest < 0.0013, deepest


# ---- palms flat on the floor

META = DIST / "human-muscle-rig.json"


PALM = np.array([0.162, 0.26, 0.952]) / np.linalg.norm([0.162, 0.26, 0.952])  # out of the right palm: rig/anchors.yaml


built = pytest.mark.skipif(not META.exists(), reason="build the model first")


@pytest.fixture(scope="module")
def shipped():
    return _skeleton_from(META)


def _skeleton_from(path):
    meta = json.loads(path.read_text(encoding="utf-8"))
    names = [j["name"] for j in meta["joints"]]
    parents = [names.index(j["parent"]) if j["parent"] else -1 for j in meta["joints"]]
    sk = rig.Skeleton(names, parents, np.array([j["position"] for j in meta["joints"]]), {}, {}, None, {})
    return meta, sk


def palms_off_the_floor(sk, q, root):
    """Degrees by which the right and the left palm are off lying flat on the floor."""
    world = pose.world_matrices(sk, q, root)
    off = []
    for side, flip in (("_r", 1.0), ("_l", MIRROR_POINT)):
        normal = world[sk.index("hand" + side), :3, :3] @ (PALM * flip)
        off.append(np.degrees(np.arccos(np.clip(-normal[1], -1, 1))))
    return off


@built
def test_a_hand_bent_back_lies_square_to_the_forearm(shipped):
    meta, sk = shipped
    hand = next(j for j in meta["joints"] if j["name"] == "hand_r")
    forearm = sk.positions[sk.index("hand_r")] - sk.positions[sk.index("forearm_r")]
    axis = np.array(hand["dof"]["flexion"])
    assert abs(axis @ forearm / np.linalg.norm(forearm)) < np.sin(np.radians(0.5))
    assert abs(axis @ PALM) < np.sin(np.radians(0.5))


@built
def test_the_palms_lie_flat_in_the_floor_poses_and_in_every_frame_of_the_push_up(shipped):
    meta, sk = shipped
    for name in ("plank", "handstand", "planche"):
        q = np.tile(pose.IDENTITY, (len(sk.names), 1))
        for joint, rotation in meta["poses"][name]["rotations"].items():
            q[sk.index(joint)] = rotation
        assert max(palms_off_the_floor(sk, q, meta["poses"][name]["rootTranslation"])) < 3, name
    rotations, root = verify.glb_clips(DIST / "human-muscle-rig.glb")["push_up"]
    assert max(max(palms_off_the_floor(sk, q, t)) for q, t in zip(rotations, root)) < 3


def filled_body(spacing=0.008):
    """The rest body of the shipped GLB filled on a lattice, each cell bound like its nearest vertex.

    Points (n, 3), joints and weights (n, 4): enough for the centre of mass of a posed figure of uniform density.
    """
    from scipy import ndimage
    from scipy.spatial import cKDTree

    from pipeline import voxel

    gltf, accessor = verify.read_glb(DIST / "human-muscle-rig.glb")
    V, J, W, F = [], [], [], []
    for primitive in gltf["meshes"][0]["primitives"]:
        attributes = primitive["attributes"]
        F.append(accessor(primitive["indices"]).reshape(-1, 3).astype(np.int64) + sum(len(v) for v in V))
        V.append(accessor(attributes["POSITION"]).astype(np.float64))
        J.append(accessor(attributes["JOINTS_0"]).astype(np.int64))
        W.append(accessor(attributes["WEIGHTS_0"]).astype(np.float64))
    V, J, W, F = np.concatenate(V), np.concatenate(J), np.concatenate(W), np.concatenate(F)
    grid = voxel.Grid.around(V.min(0), V.max(0), spacing, pad=2)
    cells = grid.world(np.argwhere(ndimage.binary_fill_holes(voxel.voxelize(V, F, grid))))
    nearest = cKDTree(V).query(cells)[1]
    return cells, J[nearest], W[nearest]


@built
def test_the_handstand_push_up_keeps_the_palms_flat_and_the_weight_over_them(shipped):
    meta, sk = shipped
    rotations, root = verify.glb_clips(DIST / "human-muscle-rig.glb")["handstand_push_up"]
    cells, joints, weights = filled_body()
    palm = meta["anchors"]["flat_palm_r"], meta["anchors"]["flat_palm_l"]
    fingers = []
    for q, t in zip(rotations, root):
        assert max(palms_off_the_floor(sk, q, t)) < 3
        world = pose.world_matrices(sk, q, t)
        on = [world[sk.index(a["joint"]), :3, :3] @ a["offset"] + world[sk.index(a["joint"]), :3, 3] for a in palm]
        centre = pose.skin(cells, joints, weights, pose.skin_matrices(sk, world)).mean(0)
        assert np.linalg.norm((centre - np.mean(on, axis=0))[[0, 2]]) < 0.03  # nothing else holds the figure
        reach = world[sk.index("middle_01_r"), :3, 3] - world[sk.index("hand_r"), :3, 3]
        fingers.append(np.degrees(np.arctan2(reach[0], reach[2])))
    assert np.ptp(np.unwrap(fingers, period=360)) < 6  # the hands do not turn on the floor


# ---- the hands round the bar


def finger_joints_along_the_bar(sk, q, root, side):
    """Places along the bar (world x, metres) of the knuckle and the next two joints of each finger: (4, 3)."""
    world = pose.world_matrices(sk, q, root)
    fingers = ("index", "middle", "ring", "little")
    return np.array([[world[sk.index(f"{f}_0{k}{side}"), 0, 3] for k in (1, 2, 3)] for f in fingers])


@built
def test_the_fingers_close_round_the_bar_side_by_side(shipped):
    # a row of four fingers turned about the line of the knuckles, to which the fingers are not square,
    # wound them along the bar: the index finger's last joint lay 31 mm beside its knuckle
    meta, sk = shipped
    hang = meta["poses"]["chin_up_hang"]
    held = np.tile(pose.IDENTITY, (len(sk.names), 1))
    for joint, rotation in hang["rotations"].items():
        held[sk.index(joint)] = rotation
    rotations, roots = verify.glb_clips(DIST / "human-muscle-rig.glb")["chin_up"]
    top = slice(36, 46)  # 1.2 to 1.5 s: the chin over the bar
    for q, root in [(held, hang["rootTranslation"]), *zip(rotations[top], roots[top])]:
        for side in ("_r", "_l"):
            along = finger_joints_along_the_bar(sk, q, root, side)
            assert np.abs(along[:, 1:] - along[:, :1]).max() < 0.012  # each finger stays where its knuckle is
            last = along[:, 2] * np.sign(along[-1, 0] - along[0, 0])
            assert np.all(np.diff(last) > 0.008)  # side by side, in the order of the knuckles
            assert np.ptp(along[:, 2]) - np.ptp(along[:, 0]) < 0.005  # and not fanned out (by 26 mm in a row)


@built
def test_through_the_chin_up_the_hands_keep_their_place_and_only_turn_about_the_bar(shipped):
    # shoulder blade and arm interpolated each by itself swung the elbows out: halfway up the hands slid 49 mm
    # outward and turned 17 degrees off the bar
    meta, sk = shipped
    rotations, roots = verify.glb_clips(DIST / "human-muscle-rig.glb")["chin_up"]
    for side in ("_r", "_l"):
        palm = meta["anchors"]["palm" + side]
        hand = sk.index(palm["joint"])
        places, turns = [], []
        for q, root in zip(rotations, roots):
            world = pose.world_matrices(sk, q, root)
            places.append(world[hand, :3, :3] @ palm["offset"] + world[hand, :3, 3])
            turns.append(world[hand, :3, :3])
        assert np.abs(np.array(places)[:, 0] - places[0][0]).max() < 0.003
        for R in turns:
            off = (R @ turns[0].T) @ X  # a turn about the bar keeps its axis where it is
            assert np.degrees(np.arccos(np.clip(off @ X, -1, 1))) < 0.1  # the arms reach it


@pytest.fixture(scope="module", params=BODIES)
def chin_up(request):
    folder = dist_of(request.param)
    suffix = "" if request.param == BODIES[0] else f".{request.param}"
    path = folder / f"{PROJECT}{suffix}.json"
    if not path.exists():
        pytest.skip(f"build the {request.param} model first")
    meta, sk = _skeleton_from(path)
    bar = next(p for p in meta["setups"]["pullup_bar"]["props"] if p["id"] == "bar")
    file = folder / meta["files"]["glb"]
    meshes = {False: verify.read_glb(file), True: verify.read_glb(folder / meta["cover"]["files"]["glb"])}
    return sk, bar, meshes, verify.glb_clips(file)["chin_up"]


def skinned_vertices(meshes, skin):
    """Rest positions (n, 3), joints and weights (n, 4) of the skin, or of the full model's layers beneath it: the
    grip of the hand beneath and that of the visible skin are tested apart."""
    gltf, accessor = meshes[skin]
    V, J, W = [], [], []
    for primitive in gltf["meshes"][0]["primitives"]:
        if skin and primitive["extras"]["layer"] != "skin":  # beside it in its file: the fat
            continue
        V.append(accessor(primitive["attributes"]["POSITION"]).astype(np.float64))
        J.append(accessor(primitive["attributes"]["JOINTS_0"]).astype(np.int64))
        W.append(accessor(primitive["attributes"]["WEIGHTS_0"]).astype(np.float64))
    return np.concatenate(V), np.concatenate(J), np.concatenate(W)


@pytest.mark.parametrize("skin", [False, True])
def test_through_the_chin_up_no_finger_or_thumb_is_pressed_into_the_bar(chin_up, skin):
    sk, bar, meshes, (rotations, roots) = chin_up
    V, J, W = skinned_vertices(meshes, skin)
    digits = [j for j, name in enumerate(sk.names) if name.startswith(("index", "middle", "ring", "little", "thumb"))]
    if skin:
        digits.extend([sk.index("hand_r"), sk.index("hand_l")])  # the palm touches the bar too
    own = (W * np.isin(J, digits)).sum(axis=1) > 0.5
    V, J, W = V[own], J[own], W[own]
    for q, root in zip(rotations, roots):
        P = pose.skin(V, J, W, pose.skin_matrices(sk, pose.world_matrices(sk, q, root))) - bar["at"]
        depth = bar["radius"] - np.linalg.norm(P[:, 1:], axis=1)  # the bar lies along x
        assert depth.max() < (0.003 if skin else 0.002)  # the pads of the fingers, 4 mm of fat, give way
        if skin:
            for side in (-1, 1):
                assert depth[side * V[:, 0] > 0].max() > -0.0005  # still holding the bar


@pytest.mark.parametrize("skin", [False, True])
def test_the_thumb_closes_beneath_the_bar_and_comes_up_its_far_side(chin_up, skin):
    # with one rotation at its base and the last two bones as one piece, the thumb ran up the far side beside
    # the index finger, its tip 11 mm above the top of the bar
    sk, bar, meshes, (rotations, roots) = chin_up
    V, J, W = skinned_vertices(meshes, skin)
    for side in ("_r", "_l"):
        last = sk.index("thumb_03" + side)
        own = np.flatnonzero((W * (J == last)).sum(axis=1) > 0.5)
        tip = own[np.argmax(np.linalg.norm(V[own] - sk.positions[last], axis=1))]
        for q, root in zip(rotations, roots):
            world = pose.world_matrices(sk, q, root)
            at = pose.skin(V[[tip]], J[[tip]], W[[tip]], pose.skin_matrices(sk, world))[0] - bar["at"]
            joint = world[last, :3, 3] - bar["at"]
            assert joint[1] < 0 and joint[2] < 0  # the last joint beneath the bar, on the side away from the palm
            assert at[1] < bar["radius"] - 0.002 and at[2] < -bar["radius"]  # the tip below its top, beyond it
