import json

import numpy as np
import pytest

from pipeline import anchors, masses, pose, rig, verify
from pipeline.checks import files
from pipeline.paths import BODIES, DIST, PROJECT, RIG, dist_of
from pipeline.rig import MIRROR_POINT
from tests.glb import primitives

X = np.eye(3)[0]


def _off_the_skin(m, anchor, world):
    matrices, skins = pose.skin_matrices(m.skeleton, world), []
    for layer in m.layers.values():
        own = layer.F[anchor.skin(m.skeleton, layer)[layer.F].all(axis=1)]
        skins.append((pose.skin(layer.V.astype(np.float64), layer.joints, layer.weights, matrices), own))
    return tree.Surface(*meshops.merge(skins)).nearest(anchor.at(m.skeleton, m.layers, world))[2][0]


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
        assert _off_the_skin(m, anchor, rest) < 0.003, name
        assert np.isclose(np.linalg.norm(anchor.facing), 1.0)
        middle = skin.mean(axis=0)
        assert (point - middle) @ np.asarray(anchor.facing) > 0, name


def test_a_finger_held_beside_the_head_has_room_for_its_flesh(m):
    sk, found = m.skeleton, anchors.load(m.skeleton)
    rest = pose.world_matrices(sk, np.tile(pose.IDENTITY, (len(sk.names), 1)))

    def off(name, joint):
        own = [layer.V[anchors.bound_to(layer, [sk.index(joint)])] for layer in m.layers.values()]
        return np.linalg.norm(np.concatenate(own) - found[name].point(rest), axis=1).min()

    for side in ("_r", "_l"):
        assert off(f"fingertip{side}", f"middle_03{side}") < 0.001
        assert 0.009 < off(f"head_side{side}", "head") < 0.013


def test_the_back_of_the_upper_arm_stays_on_the_skin_with_the_elbow_bent_to_90(m):
    sk, back = m.skeleton, anchors.load(m.skeleton)["upper_arm_back_r"]
    moves = pose.Motion(sk, path=[])
    for degrees in (0, 90):
        world = pose.world_matrices(sk, moves.solve({"forearm": {"flexion": degrees}}))
        assert _off_the_skin(m, back, world) < 0.0015, degrees


@pytest.mark.parametrize(
    "name, flexion", [("palm_heel", 0), ("palm_heel", -35), ("palm_heel", -60), ("false_grip", 45), ("false_grip", 55)]
)
def test_a_bar_through_a_hand_on_top_of_it_lies_against_the_heel_of_the_hand(m, name, flexion, tmp_path):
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


META = DIST / "human-muscle-rig.json"


PALM = np.array([0.162, 0.26, 0.952]) / np.linalg.norm([0.162, 0.26, 0.952])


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
def test_the_palms_lie_flat_in_the_floor_poses_and_in_every_frame_of_the_push_ups(shipped):
    meta, sk = shipped
    for name in ("plank", "handstand", "planche"):
        q = np.tile(pose.IDENTITY, (len(sk.names), 1))
        for joint, rotation in meta["poses"][name]["rotations"].items():
            q[sk.index(joint)] = rotation
        assert max(palms_off_the_floor(sk, q, meta["poses"][name]["rootTranslation"])) < 3, name
    clips = verify.glb_clips(DIST / "human-muscle-rig.glb")
    for name in ("push_up", "pike_push_up"):
        assert max(max(palms_off_the_floor(sk, q, t)) for q, t in zip(*clips[name])) < 3, name


@built
def test_the_handstand_push_up_keeps_the_palms_flat_and_the_weight_over_them(shipped):
    meta, sk = shipped
    rotations, root = verify.glb_clips(DIST / "human-muscle-rig.glb")["handstand_push_up"]
    centre = masses.Mass(sk).centre
    palm = meta["anchors"]["flat_palm_r"], meta["anchors"]["flat_palm_l"]
    fingers = []
    for q, t in zip(rotations, root):
        assert max(palms_off_the_floor(sk, q, t)) < 3
        world = pose.world_matrices(sk, q, t)
        on = [world[sk.index(a["joint"]), :3, :3] @ a["offset"] + world[sk.index(a["joint"]), :3, 3] for a in palm]
        assert np.linalg.norm((centre(world) - np.mean(on, axis=0))[[0, 2]]) < 0.03
        reach = world[sk.index("middle_01_r"), :3, 3] - world[sk.index("hand_r"), :3, 3]
        fingers.append(np.degrees(np.arctan2(reach[0], reach[2])))
    assert np.ptp(np.unwrap(fingers, period=360)) < 6


def finger_joints_along_the_bar(sk, q, root, side):
    world = pose.world_matrices(sk, q, root)
    fingers = ("index", "middle", "ring", "little")
    return np.array([[world[sk.index(f"{f}_0{k}{side}"), 0, 3] for k in (1, 2, 3)] for f in fingers])


@built
def test_the_fingers_close_round_the_bar_side_by_side(shipped):
    meta, sk = shipped
    hang = meta["poses"]["chin_up_hang"]
    held = np.tile(pose.IDENTITY, (len(sk.names), 1))
    for joint, rotation in hang["rotations"].items():
        held[sk.index(joint)] = rotation
    rotations, roots = verify.glb_clips(DIST / "human-muscle-rig.glb")["chin_up"]
    top = slice(36, 46)
    for q, root in [(held, hang["rootTranslation"]), *zip(rotations[top], roots[top])]:
        for side in ("_r", "_l"):
            along = finger_joints_along_the_bar(sk, q, root, side)
            assert np.abs(along[:, 1:] - along[:, :1]).max() < 0.012
            last = along[:, 2] * np.sign(along[-1, 0] - along[0, 0])
            assert np.all(np.diff(last) > 0.008)
            assert np.ptp(along[:, 2]) - np.ptp(along[:, 0]) < 0.005


@built
def test_through_the_chin_up_the_hands_keep_their_place_and_only_turn_about_the_bar(shipped):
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
            off = (R @ turns[0].T) @ X
            assert np.degrees(np.arccos(np.clip(off @ X, -1, 1))) < 0.1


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
    clip = verify.glb_clips(file)["chin_up"]
    shares = files.glb_shares(file)["chin_up"]
    return sk, bar, fingers(sk, *verify.read_glb(file), shares, len(clip[0])), clip


def fingers(sk, gltf, accessor, shares, frames):
    """The fingers at rest and in the clip before skinning. Some of their points lie in the arm's part."""
    digits = [j for j, name in enumerate(sk.names) if name.startswith(("index", "middle", "ring", "little", "thumb"))]
    V, J, W, moved = [], [], [], []
    for name, primitive, bind in primitives(gltf, accessor):
        P, joints, weights = (accessor(primitive["attributes"][a]) for a in ("POSITION", "JOINTS_0", "WEIGHTS_0"))
        own = (weights * np.isin(joints, digits)).sum(axis=1) > 0.5
        if not own.any():
            continue
        rest = P[own].astype(float) @ bind
        V.append(rest)
        J.append(joints[own])
        W.append(weights[own])
        if targets := primitive.get("targets"):
            moves = np.stack([accessor(t["POSITION"])[own] @ bind for t in targets])
            moved.append(rest + np.einsum("fk,kni->fni", shares[name], moves))
        else:
            moved.append(np.broadcast_to(rest, (frames, *rest.shape)))
    return np.concatenate(V), np.concatenate(J), np.concatenate(W), np.concatenate(moved, axis=1)


def test_through_the_chin_up_no_finger_or_thumb_is_pressed_into_the_bar(chin_up):
    sk, bar, (_, J, W, moved), (rotations, roots) = chin_up
    for V, q, root in zip(moved, rotations, roots, strict=True):
        P = pose.skin(V, J, W, pose.skin_matrices(sk, pose.world_matrices(sk, q, root))) - bar["at"]
        depth = bar["radius"] - np.linalg.norm(P[:, 1:], axis=1)
        assert depth.max() < 0.002


def test_the_thumb_closes_beneath_the_bar_and_comes_up_its_far_side(chin_up):
    # with one rotation at its base and the last two bones as one piece, the thumb ran up the far side beside the
    # index finger, its tip 11 mm above the top of the bar; closed round the bar (ADR 30) it ends over the middle finger
    sk, bar, (V, J, W, moved), (rotations, roots) = chin_up
    for side in ("_r", "_l"):
        last = sk.index("thumb_03" + side)
        own = np.flatnonzero((W * (J == last)).sum(axis=1) > 0.5)
        tip = own[np.argmax(np.linalg.norm(V[own] - sk.positions[last], axis=1))]
        for points, q, root in zip(moved, rotations, roots, strict=True):
            world = pose.world_matrices(sk, q, root)
            at = pose.skin(points[[tip]], J[[tip]], W[[tip]], pose.skin_matrices(sk, world))[0] - bar["at"]
            joint = world[last, :3, 3] - bar["at"]
            assert joint[1] < 0.004 and joint[2] < 0
            assert at[1] < bar["radius"] + 0.006 and at[2] < -0.010
