import dataclasses

import numpy as np
import pytest

from pipeline import anchors, export_glb, forms, model, pack, placing, pose, reduce, rig
from pipeline.checks import files

NAMES = ["root", "upper_r", "upper_l", "lower_r", "lower_l"]


def skeleton():
    at = np.array([[0, 1.0, 0], [-0.2, 1.0, 0], [0.2, 1.0, 0], [-0.5, 1.0, 0], [0.5, 1.0, 0]])
    parents = [-1, 0, 0, 1, 2]
    axes = {name: {"bend": np.array([0.0, 0.0, 1.0])} for name in NAMES}
    return rig.Skeleton(NAMES, parents, at, axes, {}, np.array([0, 2, 1, 4, 3]), {})


def turn(axis, degrees):
    return pose.quat(axis, degrees)


def form(sk, wanted=((0.0, 0.0), (0.4, -0.2), (1.0, 0.5))):
    poses = np.array([[turn([0, 0, 1], a)] for a in (0, 60, 120)])
    return forms.Form.of("arm_r", sk, ["lower_r"], poses, np.array(wanted))


def test_a_form_gives_its_poses_back_and_nothing_at_rest():
    own = form(skeleton())
    assert np.allclose(own(own.poses), [[0, 0], [0.4, -0.2], [1, 0.5]], atol=1e-12)
    assert np.allclose(own(-own.poses), own(own.poses))


def test_what_the_first_joint_does_is_told_whatever_the_second_turns_to():
    sk, z = skeleton(), [0, 0, 1]
    turns = lambda *pairs: np.array([[turn(z, a), turn(z, b)] for a, b in pairs])  # noqa: E731
    poses = turns((0, 0), (60, 0), (120, 0), (60, -60))
    wanted = np.array([[0.0, 0.0], [0.3, 0.3], [1.0, 1.0], [0.3, 0.5]])
    own = forms.Form.of("arm_r", sk, ["upper_r", "lower_r"], poses, wanted)
    assert own.scale.shape == (3, 2) and np.allclose(own(poses), wanted)
    alone, both = own(turns((120, -60)))[0]
    assert abs(alone - 1.0) < 0.1 and 0.1 < both - alone < 0.25, (alone, both)


def test_between_and_beyond_its_poses_a_form_stays_smooth_and_bounded():
    own = form(skeleton())
    way = own(np.array([[turn([0, 0, 1], a)] for a in np.linspace(-180, 360, 1081)]))
    assert np.abs(np.diff(way, axis=0)).max() < 0.02 and np.abs(way).max() < 1.6


def test_the_left_side_takes_of_a_mirrored_turn_what_the_right_takes():
    sk = skeleton()
    right = form(sk)
    left = right.mirrored("arm_l", sk)
    assert left.joints == ["lower_l"] and left.names == ["arm_l_1", "arm_l_2"]
    for q in (turn([0, 0, 1], 80), turn([0.6, 0, 0.8], 35)):
        assert np.allclose(right(q[None]), left((q * [1, -1, -1, 1])[None]))


def test_a_hinge_that_is_turned_aside_keeps_nearly_all_its_shapes():
    sk, z = skeleton(), [0, 0, 1]
    poses, wanted = np.array([[turn(z, a)] for a in (0, 60, 120)]), np.array([[0.0, 0.0], [0.4, -0.2], [1.0, 0.5]])
    plain = forms.Form.of("arm_r", sk, ["lower_r"], poses, wanted)
    own = forms.Form.of("arm_r", sk, ["lower_r"], poses, wanted, axes={"lower_r": [0, 0, 2.0]})
    assert own.joints == ["lower_r"] and own.scale[0, 0] == -plain.scale[0, 0]
    way = np.array([turn(z, a) for a in np.linspace(-20, 170, 96)])
    assert np.allclose(own(way[:, None]), plain(way[:, None]), atol=1e-12)
    for aside in (turn([0, 1, 0], 25), turn([0.6, 0.8, 0], -25)):
        both = np.array([pose.qmul(q, aside) for q in way])
        off, before = (np.abs(f - plain(way[:, None])).max() for f in (own(both[:, None]), plain(both[:, None])))
        assert off < 0.02 and before > 3 * off
    left, q = own.mirrored("arm_l", sk), pose.qmul(turn(z, 80), turn([0, 1, 0], 15))
    assert left.joints == ["lower_l"] and np.allclose(own(q[None]), left(q[None] * [1, -1, -1, 1]))
    turned = np.tile([0.0, 0, 0, 1], (len(NAMES), 1))
    turned[NAMES.index("lower_r")] = q
    assert np.allclose(forms.Forms([own]).of_rotations(turned), own(q[None]))


def test_the_turns_are_read_off_the_skin_matrices():
    sk, rng = skeleton(), np.random.default_rng(3)
    q = rng.normal(size=(6, len(NAMES), 4))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    own = forms.Forms([form(sk), form(sk).mirrored("arm_l", sk)])
    world = np.zeros((6, len(NAMES), 4, 4))
    for f in range(6):
        for j, parent in enumerate(sk.parents):
            R = pose.qmat(q[f, j])
            world[f, j, :3, :3] = R if parent < 0 else world[f, parent, :3, :3] @ R
    assert np.allclose(own.of_matrices(world), own.of_rotations(q))
    turns = pose.qmat(forms.quaternions(pose.qmat(q)))
    assert np.allclose(turns, pose.qmat(q))


def shaped(sk, seed=0):
    rng = np.random.default_rng(seed)
    V = rng.uniform([-0.6, 0.9, -0.05], [0.6, 1.1, 0.05], (60, 3)).astype(np.float32)
    F = np.arange(60).reshape(-1, 3).astype(np.uint32)
    V[F] = V[F[:, :1]] + rng.uniform(-0.02, 0.02, (20, 3, 3)).astype(np.float32)
    right = V[F].mean(1)[:, 0] < 0
    side = np.repeat(np.where(right, 1, 2), 3).astype(np.uint8)
    side[:6] = 0
    joints = np.where(side[:, None] == 2, [2, 4, 0, 0], [1, 3, 0, 0]).astype(np.uint16)
    w = rng.uniform(0.1, 0.9, 60)
    weights = np.stack([w, 1 - w, 0 * w, 0 * w], 1).astype(np.float32)
    shapes = np.zeros((60, 4, 6), np.float32)
    for limb, columns in ((1, (0, 1)), (2, (2, 3))):
        for k in columns:
            shapes[side == limb, k] = rng.normal(0, 0.01, ((side == limb).sum(), 6))
    drive = forms.Forms([form(sk), form(sk).mirrored("arm_l", sk)])
    N = np.tile(np.float32([0, 0, 1]), (60, 1))
    beside = np.full((60, 2), 0.25, np.float32), joints, weights, F, np.zeros(60, np.uint16), np.ones(60, np.float32)
    layer = model.Layer("muscles", V, N, *beside, shapes, drive, side)
    return model.Model(sk, {"muscles": layer})


def test_each_limb_lies_apart_with_the_shapes_it_needs():
    m = shaped(skeleton())
    layers = pack._limbs(m.layers)
    assert list(layers) == ["muscles", "arm_r_muscles", "arm_l_muscles"]
    assert layers["muscles"].shapes is None and sum(len(la.V) for la in layers.values()) == 60
    assert (
        layers["arm_r_muscles"].drive.names == ["arm_r_1", "arm_r_2"] and layers["arm_l_muscles"].shapes.shape[1] == 2
    )
    assert [pack.layer_of(name) for name in layers] == [None, "muscles", "muscles"]


def test_mirrored_shapes_share_their_bytes_but_have_their_own_binds_and_weights(tmp_path):
    from tests.shapes import INFO

    sk = skeleton()
    right = pack._limbs(shaped(sk).layers)
    arm = right["arm_r_muscles"]
    arm.shapes[0, 0, :3] = [0.09, 0, 0]
    arm.shapes[0, 0, 3:] = [0, 0, -2]
    flip = np.array([-1, 1, 1], np.float32)
    right["arm_l_muscles"] = dataclasses.replace(
        arm,
        name="arm_l_muscles",
        V=arm.V * flip,
        N=arm.N * flip,
        shapes=arm.shapes * np.tile(flip, 2),
        drive=right["arm_l_muscles"].drive,
        F=arm.F[:, [0, 2, 1]],
        joints=sk.mirror[arm.joints],
    )
    path = tmp_path / "pair.glb"
    export_glb.write(path, model.Model(sk, right), [], INFO)
    g, read = files.read_glb(path)
    _, (_, a), (_, b) = files.glb_parts(g)
    assert a["targets"] == b["targets"]
    assert g["meshes"][1]["extras"]["targetNames"] != g["meshes"][2]["extras"]["targetNames"]
    assert np.array_equal(files.glb_bind(g, read, a) * flip, files.glb_bind(g, read, b))
    for t in a["targets"]:
        pos, normal = (g["accessors"][t[key]] for key in ("POSITION", "NORMAL"))
        assert pos["sparse"]["indices"] == normal["sparse"]["indices"]
        assert pos["normalized"] and normal["normalized"]
        assert pos["componentType"] == normal["componentType"] == export_glb.SHORT
    target = a["targets"][0]
    assert np.isclose(read(target["POSITION"])[0, 0], 1)
    assert np.isclose(read(target["NORMAL"])[0, 2] * 0.09 * pack.UNITS, -2, atol=5e-5)
    assert np.isclose(arm.shapes[0, 0, 0], 0.09)


@pytest.mark.parametrize("columns", [1, 3, 73])
def test_the_kept_frames_hold_every_share_within_the_bound(columns):
    at = np.arange(221)
    values = np.sin(np.linspace(0.0, 0.035, columns + 1)[1:, None] * at).T
    values[117, -1] -= 0.2
    for limit in (reduce.SHARE_BOUND, 0.02, 0.3):
        frames = reduce.value_keys(values, limit)
        assert frames[0] == 0 and frames[-1] == len(at) - 1
        for row in values.T:
            assert np.abs(row - np.interp(at, frames, row[frames])).max() <= limit + 1e-14
    assert reduce.value_keys(values[:1]) == reduce.value_keys(np.zeros_like(values)) == [0]


def test_a_glb_holds_the_shapes_so_that_a_player_poses_them_as_the_model_does(tmp_path):
    sk = skeleton()
    m = shaped(sk)
    packed = model.Model(sk, pack._limbs(m.layers))
    times = np.arange(61) / 30
    turns = np.tile([0.0, 0, 0, 1], (61, len(NAMES), 1))
    for f, t in enumerate(times):
        turns[f, 3], turns[f, 4] = turn([0, 0, 1], 60 * t), turn([0, 0, -1], 45 * t)
        turns[f, 0], turns[f, 1] = turn([0, 1, 0], 90 * t), turn([1, 0, 0], -30 * t)
    clip = {"name": "bend", "times": times, "rotations": turns, "root_translation": np.zeros((61, 3))}
    info = {"name": "test", "copyright": "c", "license": "l", "attribution": "a", "version": "0.0.0"}
    export_glb.write(tmp_path / "it.glb", packed, [clip], info)
    gltf, accessor = files.read_glb(tmp_path / "it.glb")
    shares, (played, _) = files.glb_shares(tmp_path / "it.glb")["bend"], files.glb_clips(tmp_path / "it.glb")["bend"]
    parts = dict(files.glb_parts(gltf))
    assert list(parts) == list(packed.layers)
    for f in (0, 17, 60):
        world = np.zeros((len(NAMES), 4, 4))
        for j, parent in enumerate(sk.parents):
            own = np.eye(4)
            own[:3, :3], own[:3, 3] = pose.qmat(played[f, j]), sk.offsets[j]
            world[j] = own if parent < 0 else world[parent] @ own
        back = np.tile(np.eye(4), (len(NAMES), 1, 1))
        back[:, :3, 3] = -sk.positions
        matrices = world @ back
        for name, layer in packed.layers.items():
            attributes, V = parts[name]["attributes"], accessor(parts[name]["attributes"]["POSITION"]).astype(float)
            left = 0.0
            for k, target in enumerate(parts[name].get("targets", ())):
                move = accessor(target["POSITION"])
                V, left = V + shares[name][f, k] * move, left + np.linalg.norm(move, axis=1).max() * reduce.SHARE_BOUND
            bind = files.glb_bind(gltf, accessor, parts[name])
            V, left = V @ bind, left * np.linalg.norm(bind[0])
            got = pose.skin(V, accessor(attributes["JOINTS_0"]), accessor(attributes["WEIGHTS_0"]), matrices)
            off = np.linalg.norm(got - pose.skinned(layer, matrices), axis=1).max()
            assert off < 1e-5 + (f not in (0, 60)) * left


def test_a_surface_posed_in_many_frames_has_its_shapes():
    m = shaped(skeleton())
    stack = np.tile(np.eye(4), (3, len(NAMES), 1, 1))
    stack[1, 3, :3, :3], stack[2, 4, :3, :3] = pose.qmat(turn([0, 0, 1], 90)), pose.qmat(turn([0, 0, 1], -50))
    for P, matrices in zip(pose.Surface(m).each(stack), stack):
        assert np.allclose(P, pose.skinned(m.layers["muscles"], matrices), atol=1e-7)


def test_contact_points_and_support_distances_follow_the_same_shapes_as_the_surface():
    sk = skeleton()
    m = shaped(sk)
    m.layers["more"] = shaped(sk, 15).layers["muscles"]
    m.layers["plain"] = dataclasses.replace(m.layers["more"], shapes=None, drive=None)
    whole = pose.Surface(m)
    M = np.tile(np.eye(4), (len(NAMES), 1, 1))
    M[3, :3, :3], M[4, :3, :3] = pose.qmat(turn([0, 0, 1], 60)), pose.qmat(turn([0, 0, 1], -90))
    M[:, :3, 3] = np.random.default_rng(92).normal(size=(len(M), 3))
    expected = np.concatenate([pose.skinned(la, M) for la in m.layers.values()])
    direction = np.array([0.6, 0.0, -0.8])
    np.testing.assert_allclose(whole.along(M, direction), expected @ direction, atol=1e-12)
    np.testing.assert_allclose(whole.lowest(M, direction), expected[(expected @ direction).argmin()], atol=1e-12)
    for own in (np.array([68, 0, 11, 12, 68, 94, 151, -67]), expected[:, 0] > 0, slice(None, None, -3)):
        np.testing.assert_allclose(whole.skinned(own, M), expected[own], atol=1e-12)
        np.testing.assert_allclose(whole.subset(sk, own).posed(M), expected[own], atol=1e-12)
    picks = list(zip(m.layers.values(), (slice(1, None, 2), np.arange(60) % 3 > 0, np.array([33, 2]))))
    cut = pose.Skinned.of(sk, picks)
    points = np.concatenate([pose.skinned(la, M, own) for la, own in picks])
    np.testing.assert_allclose(cut.posed(M), points, atol=1e-12)
    np.testing.assert_allclose(cut.along(M, direction), points @ direction, atol=1e-12)


def test_floor_and_anchor_pick_the_lowest_point_of_the_deformed_arm():
    sk = skeleton()
    m = shaped(sk)
    q = np.tile(pose.IDENTITY, (len(NAMES), 1))
    q[3] = turn([0, 0, 1], 60)
    world = pose.world_matrices(sk, q)
    matrices = pose.skin_matrices(sk, world)
    region = anchors.Anchor("arm", region=(1, 3))
    layer = m.layers["muscles"]
    own = region.skin(sk, layer)
    point = np.flatnonzero(own)[-1]
    layer.shapes[point, 0, 1] = -2
    expected = pose.skinned(layer, matrices)
    assert expected[:, 1].argmin() == point
    np.testing.assert_allclose(region.surface(sk, m.layers, world), expected[own], atol=1e-12)
    for step in (1, 3):
        on = slice(None, None, step)
        (floor,) = placing.on_the_floor(sk, m.layers, q[None], [0.0], step=step)
        assert floor[1] == pytest.approx(-expected[on, 1].min(), abs=1e-12)


def test_what_changed_since_is_left_out(tmp_path, monkeypatch):
    monkeypatch.setattr(forms, "FITTED", tmp_path)
    V, F = np.random.default_rng(0).normal(size=(9, 3)), np.arange(9).reshape(3, 3)
    joints, weights = np.zeros((9, 4), np.uint8), np.tile(np.float32([1, 0, 0, 0]), (9, 1))
    own = form(skeleton())
    region = {"names": np.array(["a", "b"]), "shapes": np.ones((2, 18, 3), np.float32), "joints": np.array(["lower_r"]),
              "poses": own.poses, "scale": own.scale, "width": own.width, "offset": own.offset,
              "factors": own.factors}  # fmt: skip
    data = {f"form/arm/{key}": value for key, value in region.items()}
    for name, of in (("a", forms.digest(V, F)), ("b", "another")):
        data |= {
            f"{name}/of": of,
            f"{name}/V": V.astype(np.float32),
            f"{name}/joints": joints,
            f"{name}/weights": weights,
        }
    data |= {"c/of": forms.digest(V, F), "c/V": V.astype(np.float32) + 1}
    data["skeleton"] = forms.skeleton_key(skeleton())
    data |= {"structures": np.array(["a", "b", "c"]), "regions": np.array(["arm"])}
    said, meshes = [], {n: [(n, V, F)] for n in "abc"}
    np.savez(tmp_path / "male.npz", version=forms.VERSION - 1, **data)
    found = forms.load(skeleton(), meshes, said.append, "male")
    assert found.changed == ["a", "b", "c"] and not found.rest and "another version" in said.pop()
    np.savez(tmp_path / "male.npz", version=forms.VERSION, **data)
    other = skeleton()
    other.positions[3, 1] += 0.006
    changed = skeleton()
    changed.axes["lower_r"]["bend"] = np.array([1.0, 0.0, 0.0])
    for wrong in (other, changed):
        found = forms.load(wrong, meshes, said.append, "male")
        assert found.changed == ["a", "b", "c"] and not found.rest and not found.moves and "skeleton" in said.pop()
    found = forms.load(skeleton(), meshes, said.append, "male")
    assert found.changed == ["b"] and list(found.rest) == ["a", "c"] and "b" in said[0]
    assert found.limb("a") == 1 and found.limb("b") == found.limb("c") == 0
    assert list(found.weights) == ["a"] and not found.shapes("c", "r", V, F).any()
    shapes = found.shapes("a", "l", V, F)
    assert shapes.shape == (9, 4, 6) and not shapes[:, :2].any() and np.allclose(shapes[:, 2, 0], -1)
    data["form/arm/names"] = np.array(["a", "b", "c"])
    data["form/arm/shapes"] = np.arange(2 * 27 * 3, dtype=np.float32).reshape(2, 27, 3)
    np.savez_compressed(tmp_path / "male.npz", version=forms.VERSION, **data)
    moves = forms.load(skeleton(), meshes, said.append, "male").moves
    assert moves["a", "arm"].base is moves["c", "arm"].base
    np.testing.assert_array_equal(moves["a", "arm"], data["form/arm/shapes"][:, :9])
    np.testing.assert_array_equal(moves["c", "arm"], data["form/arm/shapes"][:, 18:])
    with pytest.raises(FileNotFoundError):
        np.load(tmp_path / "female.npz")


def test_the_binding_distinguishes_the_order_of_rotations():
    sk = skeleton()
    axes = sk.axes["lower_r"]
    axes["turn"] = np.array([1.0, 0.0, 0.0])
    first = forms.skeleton_key(sk)
    sk.axes["lower_r"] = dict(reversed(axes.items()))
    assert first != forms.skeleton_key(sk)


def test_a_surface_that_slides_along_itself_is_where_it_was():
    pytest.importorskip("warp")
    from .test_tissue_equilibrium import box

    V, F = box([0, 0, 0], [0.1, 0.06, 0.004], (20, 12, 1))
    inner = ((V[:, :2] > 0.001) & (V[:, :2] < [0.099, 0.059])).all(1)
    slid = V + inner[:, None] * np.random.default_rng(0).uniform(-0.002, 0.002, V.shape) * [1, 1, 0]
    area = np.ones(2 * len(V))
    both = np.concatenate([F, F + len(V)])
    Y = np.concatenate([V, V + [0, 0, 0.005]])
    Z = np.concatenate([slid, V + [0, 0, 0.005]])
    assert forms.off(Y, Z, area)[1] > 0.002 and forms.between(Y, Z, [both[: len(F)], both[len(F) :]], area)[1] < 1e-9
    thick = V + (V[:, 2] > 0.002)[:, None] * [0, 0, 0.003]
    assert forms.between(V, thick, [F], area[: len(V)])[1] == pytest.approx(0.003, abs=1e-9)


def test_a_point_that_faces_unlike_what_lies_round_it_is_where_it_is():
    side = np.linspace(-0.01, 0.01, 5)
    V = np.array([[x, y, 0.0] for x in side for y in side])
    F = np.array([f for i in range(4) for j in range(4) for a in [5 * i + j]
                  for f in ((a, a + 5, a + 6), (a, a + 6, a + 1))])  # fmt: skip
    foot = 2e-5 * np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]]) + [0.0021, 0.0011, 0.0]
    n = len(V)
    V = np.concatenate([V, foot, [[0.0021, 0.0011, 0.001]]])
    F = np.concatenate([F, [[n + k, n + (k + 1) % 4, n + 4] for k in range(4)]])
    assert forms.between(V, V, [F], np.ones(len(V)))[1] < 1e-12
