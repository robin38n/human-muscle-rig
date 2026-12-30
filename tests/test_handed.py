from types import SimpleNamespace

import numpy as np

from pipeline import graph, handed, laid, meshops, rig

from .shapes import box
from .test_pose_skin import eased_skeleton
from .test_strung import moved, tube

RINGS, SIDES = 60, 10
FRONT = 0.05


def turns(line):
    step = np.diff(line, axis=0)
    step /= np.linalg.norm(step, axis=1)[:, None]
    return np.degrees(np.arccos(np.clip((step[1:] * step[:-1]).sum(axis=1), -1, 1)))


def middle(P):
    return P[: RINGS * SIDES].reshape(RINGS, SIDES, 3).mean(axis=1)


def cord(begin=0.8, end=1.2):
    return tube(np.array([0.0, begin, FRONT]), np.array([0.0, end, FRONT]), 0.01, RINGS, SIDES)


def test_a_muscle_handed_over_along_the_bone_bends_in_a_curve_where_a_step_makes_a_corner():
    sk = eased_skeleton(1)
    V, _ = cord()
    step = np.where(V[:, 1:2] < 1, [[1.0, 0, 0, 0]], [[0, 0.7, 0, 0.3]])
    W = handed.over(step, V, sk, 1, -0.1, 0.1, halfway=1)
    assert np.allclose(W.sum(axis=1), 1) and (W >= 0).all()
    assert np.allclose(W[V[:, 1] < 0.9], [1, 0, 0, 0]) and np.allclose(W[V[:, 1] > 1.1], [0, 0.7, 0, 0.3])
    corner, curve = (turns(middle(moved(sk, V, X, limb={"flexion": -90})[0])).max() for X in (step, W))
    assert corner > 40 and curve < 12


def test_points_at_one_height_are_handed_over_alike_whatever_their_weights_were():
    sk = eased_skeleton(1)
    points = np.array([[x, 1.02, z] for x in (-0.1, 0.1) for z in (-0.05, 0.05)])
    W = handed.over(np.random.default_rng(0).dirichlet(np.ones(4), 4), points, sk, 1, -0.1, 0.1, halfway=0.5)
    assert np.ptp(W[:, [1, 3]].sum(axis=1)) < 1e-12 and np.ptp(W[:, 2]) < 1e-12


def row(z):
    return np.array([[0.0, y, z] for y in (0.9, 0.96, 1.0, 1.04, 1.1)]), np.tile([1.0, 0, 0, 0], (5, 1))


def test_the_half_way_joint_can_carry_a_muscle_alone_in_the_middle():
    points, W = row(0.0)
    W = handed.over(W, points, eased_skeleton(1), 1, -0.1, 0.1, halfway=2)
    assert np.allclose(W.sum(axis=1), 1) and (W >= 0).all()
    assert np.allclose(W[[0, 2, 4]], [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0]])


def test_the_side_a_limb_folds_to_is_handed_over_along_a_span_of_its_own():
    sk, crook = eased_skeleton(1), {"span": [-0.03, 0.03], "deep": 0.04}
    folded = moved(sk, np.array([[0.0, 1.5, 0.0]]), np.array([[0, 1.0, 0, 0]]), limb={"flexion": 60})[0][0]
    for z, same in ((-0.05, True), (0.05, False)):
        points, W = row(np.sign(folded[2]) * z)
        plain, own = (handed.over(W, points, sk, 1, -0.1, 0.1, crook=at)[:, 1] for at in (None, crook))
        assert np.allclose(own, plain if same else [0, 0, 0.5, 1, 1])


def test_a_muscle_turns_with_a_bone_step_by_step_along_its_own_span():
    sk, points = eased_skeleton(1), np.array([[0.05, y, 0.0] for y in (0.9, 1.25, 1.5, 1.75, 2.1)])
    W = handed.turned(np.tile([0.2, 0.3, 0.1, 0.4], (5, 1)), points, sk, 1, 0.0, 1.0)
    assert np.allclose(W[:, 0], [1, 0.5, 0, 0, 0]) and np.allclose(W[:, 2], [0, 0.5, 1, 0.5, 0])
    assert np.allclose(W[:, 1], 3 / 4 * W[:, 3]) and np.allclose(W[:, [1, 3]].sum(axis=1), [0, 0, 0, 0.5, 1])
    longer = handed.turned(np.tile([1.0, 0, 0, 0], (5, 1)), points, sk, 1, 0.0, 1.5)
    assert np.allclose(longer[3], [0, 0, 1, 0]) and np.allclose(longer.sum(axis=1), 1)


def test_turning_leaves_the_share_of_the_joints_higher_up():
    names, axes = ["arm", "elbow_r", "turn_r", "hand_r"], {"elbow_r": {}, "turn_r": {}, "hand_r": {}, "arm": {}}
    places = np.array([[0.0, 0, 0], [0.0, 1, 0], [0.0, 1, 0], [0.0, 2, 0]])
    sk = rig.Skeleton(names, [-1, 0, 1, 2], places, axes, {}, np.arange(4), {}, {})
    spec = {"turned": [{"joint": "turn", "span": [0.0, 1.0], "muscles": ["cord"]}]}
    V, F = cord(0.8, 1.5)
    W = handed.settled(sk, spec, {"cord": [(None, V, F)]}, {("cord", None): np.tile([0.3, 0.7, 0, 0], (len(V), 1))})
    along = np.clip(V[:, 1] - 1, 0, 1)
    assert np.allclose(W["cord", None][:, :3], np.stack([np.full(len(V), 0.3), 0.7 * (1 - along), 0.7 * along], 1))


def test_a_muscle_handed_to_a_riding_joint_reaches_its_end_straight_and_turns_only_on_the_bone():
    head = np.array([0.0, 1.05, FRONT])
    names, bends = ["trunk", "limb_r", "head_r"], {"flexion": np.array([1.0, 0.0, 0.0])}
    places, axes = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], head]), {"trunk": {}, "limb_r": bends, "head_r": {}}
    sk = rig.Skeleton(names, [-1, 0, 1], places, axes, {}, np.arange(3), {}, keeps={2: 0})
    V, F = cord(0.6, 1.08)
    hinge = {"muscles": ["cord"], "joint": "limb"}
    spec = {"over": [hinge | {"span": [-0.4, 0.05], "rider": "head"}, hinge | {"span": [0.05, 0.07]}]}
    W = handed.settled(sk, spec, {"cord": [(None, V, F)]}, {("cord", None): np.tile([1.0, 0, 0], (len(V), 1))})
    W, free = W["cord", None], np.linspace(0.6, 1.08, RINGS) < 1.05
    for angle in (60, 90, 120):
        P, M = moved(sk, V, W, limb_r={"flexion": angle})
        assert turns(middle(P)[free]).max() < 3
        assert np.allclose(P[-1], V[-1] @ M[1][:3, :3].T + M[1][:3, 3])


def test_a_point_between_two_joints_of_a_chain_goes_with_the_joints_between_them():
    W = np.array([[0.5, 0, 0, 0.5, 0], [0.25, 0, 0, 0.55, 0.2], [0, 0.4, 0.6, 0, 0]])
    placed = handed.between(W, [0, 1, 2, 3])
    assert np.allclose(placed[0], [0, 0.5, 0.5, 0, 0])
    assert np.allclose(placed.sum(axis=1), 1) and np.allclose(placed[:, 4], W[:, 4])
    assert np.allclose(placed @ [0, 1, 2, 3, 0], W @ [0, 1, 2, 3, 0])
    assert np.allclose(placed[2], W[2])


def sheets():
    V, F = box((0, 0, 0), (0.2, 0.2, 0.002))
    for _ in range(3):
        at, ways = {}, []
        for a, b, c in F:
            sides = [tuple(sorted(pair)) for pair in ((a, b), (b, c), (c, a))]
            ab, bc, ca = (at.setdefault(side, len(V) + len(at)) for side in sides)
            ways += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        V, F = np.concatenate([V, [(V[a] + V[b]) / 2 for a, b in at]]), np.array(ways)
    return [(V, F), (V + [0, 0, 0.003], F)]


def shares(V, dent):
    ramp = np.clip(V[:, 0] / 0.2, 0, 1) + dent * (np.linalg.norm(V[:, :2] - 0.1, axis=1) < 0.026)
    return np.stack([1 - ramp, ramp], axis=1)


def test_evening_keeps_a_ramp_and_takes_a_dent_out_of_both_sheets():
    parts = sheets()
    V = np.concatenate([points for points, _ in parts])
    inside = (np.abs(V[:, :2] - 0.1) < 0.06).all(axis=1)
    ramp, dented = shares(V, 0), shares(V, 0.3)
    assert np.abs(handed.evened(parts, ramp, 0.04, 30) - ramp)[inside].max() < 0.01
    now = handed.evened(parts, dented, 0.04, 30)
    assert np.allclose(now.sum(axis=1), 1) and (now >= 0).all()
    assert np.abs(now - ramp)[inside].max() < 0.1 < 0.3


def test_evened_weights_are_the_least_of_staying_and_of_being_like_those_around():
    V, F = meshops.merge(sheets())
    held, dented = V[:, 0] > 0.19, shares(V, 0.3)
    area = np.bincount(F.ravel(), np.repeat(meshops.face_areas(V, F) / 3, 3), len(V))
    broad, like = laid._broadly(V, area), laid._from_around(V, area, 0.04)
    apart = np.eye(len(V))
    np.subtract.at(apart, (like.row(), like.to), like.value)
    stay = broad * np.where(held, handed.HELD, 1.0)
    whole = np.diag(stay) + 30 * apart.T @ (broad[:, None] * apart)
    expected = np.maximum(np.linalg.solve(whole, stay[:, None] * dented), 0)
    expected /= expected.sum(axis=1, keepdims=True)
    assert isinstance(like, graph.Rows)
    assert np.allclose(handed.evened(sheets(), dented, 0.04, 30, held), expected, rtol=0, atol=1e-9)


def test_points_held_while_evening_stay_and_their_order_does_not_matter():
    parts = sheets()
    V = np.concatenate([points for points, _ in parts])
    dented, held = shares(V, 0.3), np.linalg.norm(V[:, :2] - 0.1, axis=1) < 0.001
    now = handed.evened(parts, dented, 0.04, 30, held)
    assert held.any() and np.abs(now - dented)[held].max() < 0.01
    (P, F), other = parts
    order = np.random.default_rng(1).permutation(len(P))
    back = np.argsort(order)
    mixed = np.r_[order, len(P) + np.arange(len(P))]
    again = handed.evened([(P[order], back[F]), other], dented[mixed], 0.04, 30, held[mixed])
    assert np.abs(again - now[mixed]).max() < 1e-3


def test_only_the_muscle_named_is_evened_and_only_near_its_joint_and_off_the_held_bone():
    V, F = sheets()[0]
    bone, dented = box((0.07, 0.07, -0.01), (0.105, 0.105, 0)), shares(V, 0.3)
    skeleton = SimpleNamespace(index=["thigh_r"].index, positions=np.array([[0.0, 0.1, 0.0]]))
    meshes = {"muscle": [(None, V, F)], "other": [(None, V, F)], "bone": [(None, *bone)]}
    given = {("muscle", None): dented, ("other", None): dented}

    def changed(within):
        near = {"joint": "thigh", "within": within}
        spec = {"evened": [{"muscles": ["muscle"], "near": near, "reach": 0.04, "much": 30, "held": ["bone"]}]}
        now = handed.settled(skeleton, spec, meshes, given)
        assert now["other", None] is dented
        return np.abs(now["muscle", None] - dented).max(axis=1)

    on_bone = (np.abs(V - [0.0875, 0.0875, 0]) <= [0.0175, 0.0175, 0.003]).all(axis=1)
    dent, all_over = np.linalg.norm(V[:, :2] - 0.1, axis=1) < 0.026, changed(1)
    assert (on_bone & dent).sum() > 2 and all_over[on_bone].max() < 0.01 < 0.1 < all_over[dent & ~on_bone].max()
    assert changed(0.05)[np.linalg.norm(V - [0, 0.1, 0], axis=1) > 0.05].max() < 0.01
