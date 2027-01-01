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


def test_the_end_follows_the_bone_across_the_joint_and_the_far_end_keeps_its_weights():
    sk = eased_skeleton(1)
    V, F = cord()
    support = box((-0.02, 1.20, 0.02), (0.02, 1.21, 0.08))
    old, bone = (np.tile(w, (len(V), 1)) for w in ([1.0, 0, 0, 0], [0.0, 1, 0, 0]))
    W = handed.anchored(old, [(V, F)], sk, 1, [support], 0.032, 1.75, 0.03, 3, 0.15)
    assert np.allclose(W.sum(axis=1), 1) and (W >= 0).all()
    assert W[:, 2].max() > 0
    for angle in (60, 150):
        P, Q = (moved(sk, V, shares, limb={"flexion": angle})[0] for shares in (W, bone))
        assert np.linalg.norm(P - Q, axis=1)[V[:, 1] > 1.197].max() < 0.0002
        assert np.linalg.norm(P - V, axis=1)[V[:, 1] < 0.85].max() < 1e-8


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
    sk, crook = eased_skeleton(1), {"span": [-0.03, 0.03], "deep": [0, 0.04]}
    folded = moved(sk, np.array([[0.0, 1.5, 0.0]]), np.array([[0, 1.0, 0, 0]]), limb={"flexion": 60})[0][0]
    for z, same in ((-0.05, True), (0.05, False)):
        points, W = row(np.sign(folded[2]) * z)
        plain, own = (handed.over(W, points, sk, 1, -0.1, 0.1, crook=at)[:, 1] for at in (None, crook))
        assert np.allclose(own, plain if same else [0, 0, 0.5, 1, 1])


def test_the_span_changes_across_the_muscle_from_one_depth_to_another():
    sk, crook = eased_skeleton(1), {"span": [-0.03, 0.03], "deep": [-0.01, 0.03]}
    points, W = row(0.0)
    inward = handed.place(sk.positions[1] + np.eye(3), sk, 1)[1]
    for deep, end in ((-0.02, 0.1), (0.01, 0.065), (0.04, 0.03)):
        found = handed.over(W, points + deep * inward, sk, 1, -0.1, 0.1, crook=crook)
        assert np.allclose(found, handed.over(W, points, sk, 1, -end, end))


def test_a_muscle_turns_with_a_bone_step_by_step_along_its_own_span_and_the_next_bone_keeps_its_share():
    sk, points = eased_skeleton(1), np.array([[0.05, y, 0.0] for y in (0.9, 1.25, 1.5, 1.75, 2.1)])
    W = handed.turned(np.tile([0.2, 0.3, 0.1, 0.4], (5, 1)), points, sk, 1, 0.0, 1.0)
    steps = [[1, 0, 0], [0.5, 0.5, 0], [0, 1, 0], [0, 0.5, 0.5], [0, 0, 1]]
    assert np.allclose(W[:, [0, 2, 1]], 0.6 * np.array(steps)) and np.allclose(W[:, 3], 0.4)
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


def kneed(more, x=(0.0,)):
    sk = eased_skeleton(1)
    names, bends = ["trunk_r", "limb_r", "limb_ease1_r", "tip_r", "cap_r"], {"flexion": np.array([1.0, 0.0, 0.0])}
    sk = rig.replace(sk, names=names, parents=[*sk.parents, 0], positions=sk.positions[[0, 1, 2, 3, 1]],
                     axes={n: bends if n == "limb_r" else {} for n in names})  # fmt: skip
    points = np.array([[at, y, 0.05] for y in (0.85, 0.95, 1.02, 1.06, 1.2) for at in x])
    bone = box((-0.02, 0.5, 0.0), (0.02, 1.5, 0.05))
    meshes = {"bone": [(None, *bone)], "muscle": [(None, points, np.zeros((0, 3), int))]}
    given = {("muscle", None): np.tile([1.0, 0, 0, 0, 0], (len(points), 1))}
    return handed.settled(sk, more, meshes, given)["muscle", None].reshape(5, len(x), 5)


HINGE = {"muscles": ["muscle"], "joint": "limb", "rider": "cap", "span": [-0.1, 0]}


def test_a_muscle_handed_to_a_gliding_bone_runs_on_to_the_limb():
    W = kneed({"over": [HINGE | {"onward": [0.04, 0.08]}]})[:, 0]
    assert np.allclose(W[[0, 2, 3, 4]], [[1, 0, 0, 0, 0], [0, 0, 0, 0, 1], [0, 0.5, 0, 0, 0.5], [0, 1, 0, 0, 0]])


def test_what_lies_close_to_a_bone_is_lifted_over_it_by_the_half_turn():
    lift = {"bones": ["bone"], "within": 0.04, "much": 0.5, "until": [0.03, 0.05]}
    W = kneed({"over": [HINGE | {"lifted": lift}]}, x=(0.0, 0.04, 0.08))
    assert np.allclose(W.sum(axis=2), 1)
    assert np.allclose(W[2, :, 2], [0.5, 0.25, 0], atol=0.02) and np.allclose(W[2, :, 4], [0.5, 0.75, 1], atol=0.02)
    assert np.allclose(W[4, :, 4], 1)


def test_a_band_goes_with_the_bone_beside_it_by_how_close_it_lies():
    draw = {"muscles": ["muscle"], "joint": "limb", "to": "cap", "bones": ["bone"], "within": 0.04, "much": 0.8,
            "until": [0.03, 0.05]}  # fmt: skip
    W = kneed({"drawn": [draw]}, x=(0.0, 0.04, 0.08))
    assert np.allclose(W[2, :, 4], [0.8, 0.4, 0], atol=0.02) and np.allclose(W[2, :, 0], [0.2, 0.6, 1], atol=0.02)
    assert np.allclose(W[4, :, 0], 1)


def test_a_muscle_spans_from_the_bone_it_comes_from_to_the_tendon_it_ends_on():
    sk = eased_skeleton(1)
    sk.names[1], sk.axes["limb_r"] = "limb_r", sk.axes["limb"]
    bone, tendon = (box((-0.02, 0.5, near), (0.02, 1.2, near + 0.04)) for near in (-0.02, 0.09))
    points = np.array([[0.0, y, z] for y in (0.9, 0.95, 1.0) for z in (0.02, 0.04, 0.06, 0.09)])
    meshes = {"bone": [(None, *bone)], "tendon": [(None, *tendon)]}
    meshes["muscle"] = [(None, points, np.zeros((0, 3), int))]
    hinge = {"muscles": ["muscle"], "joint": "limb", "span": [-0.2, 0.05]}
    stays = {"stays": {"bones": ["bone"], "against": ["tendon"], "until": [-0.05, 0]}}
    given = {("muscle", None): np.tile([1.0, 0, 0, 0], (len(points), 1))}
    free, held = (
        handed.settled(sk, {"over": [hinge | more]}, meshes, given)["muscle", None][:, 1].reshape(3, 4)
        for more in ({}, stays)
    )
    assert np.allclose(held[:2] / free[:2], [0, 2 / 7, 4 / 7, 1], atol=0.04)
    assert np.allclose(held[2], free[2])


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


def test_a_sheet_goes_again_with_neighbours_of_the_chain_only_after_evening():
    (V, F), _ = sheets()
    stage = 2 * shares(V, 0.2)[:, 1].clip(0, 1)
    given = {("sheet", None): np.stack([np.clip(1 - np.abs(stage - k), 0, 1) for k in range(3)], axis=1)}
    meshes, bone = {"sheet": [(None, V, F)]}, box((1, 1, 1), (1.01, 1.01, 1.01))
    evening = {"muscles": ["sheet"], "chain": ["0", "1", "2"], "reach": 0.04, "much": 30, "held": ["bone"]}
    once, again = (
        handed.settled(
            SimpleNamespace(index=int), {"evened": [evening | more]}, meshes | {"bone": [(None, *bone)]}, given
        )
        for more in ({}, {"again": True})
    )
    once, again = once["sheet", None], again["sheet", None]
    assert np.allclose(again @ [0, 1, 2], once @ [0, 1, 2]) and np.allclose(again.sum(axis=1), 1)
    assert once.min(axis=1).max() > 0.01 and np.allclose(again.min(axis=1), 0)


def test_what_lies_on_a_held_bone_keeps_the_shares_it_was_given():
    (V, F), _ = sheets()
    mixed, bone = np.tile([0.3, 0.2, 0.5], (len(V), 1)), box((0.15, 0, -0.01), (0.2, 0.2, 0))
    evening = {"muscles": ["sheet"], "chain": ["0", "1", "2"], "again": True, "reach": 0.02, "much": 5}
    meshes = {"sheet": [(None, V, F)], "bone": [(None, *bone)]}
    spec = {"evened": [evening | {"held": ["bone"]}]}
    now = handed.settled(SimpleNamespace(index=int), spec, meshes, {("sheet", None): mixed})["sheet", None]
    on, off = V[:, 0] > 0.16, V[:, 0] < 0.05
    assert on.any() and np.allclose(now[on], mixed[on], atol=1e-3)
    assert np.allclose(now[off].min(axis=1), 0)


def test_the_shares_change_step_by_step_beside_a_held_bone():
    (V, F), _ = sheets()
    mixed, bone = np.tile([0.3, 0.2, 0.5], (len(V), 1)), box((0.134, 0, -0.01), (0.2, 0.2, 0))
    evening = {"muscles": ["sheet"], "chain": ["0", "1", "2"], "reach": 0.02, "much": 0, "held": ["bone"]}
    meshes = {"sheet": [(None, V, F)], "bone": [(None, *bone)]}
    now = handed.settled(SimpleNamespace(index=int), {"evened": [evening]}, meshes, {("sheet", None): mixed})
    least = now["sheet", None].min(axis=1)
    assert np.allclose(least[V[:, 0] > 0.14], 0.2, atol=1e-3) and np.allclose(least[V[:, 0] < 0.11], 0)
    beside = np.isclose(V[:, 0], 0.125)
    assert beside.any() and ((least[beside] > 0.05) & (least[beside] < 0.15)).all()


def test_a_muscle_evened_beside_another_goes_with_it_and_leaves_it_alone():
    (V, F), (U, _) = sheets()
    inside, bone = (np.abs(V[:, :2] - 0.1) < 0.06).all(axis=1), box((1, 1, 1), (1.01, 1.01, 1.01))
    meshes, ramp = {"muscle": [(None, V, F)], "sheet": [(None, U, F)], "bone": [(None, *bone)]}, shares(U, 0)
    half = shares(V, 0)[:, 1] / 2
    given = {("muscle", None): np.stack([1 - half, half], axis=1), ("sheet", None): ramp}
    alone, off = {"muscles": ["muscle"], "reach": 0.04, "much": 30, "held": ["bone"]}, {}
    for name, more in (("alone", {}), ("beside", {"beside": ["sheet"]})):
        now = handed.settled(None, {"evened": [alone | more]}, meshes, given)
        assert now["sheet", None] is ramp
        off[name] = np.abs(now["muscle", None] - shares(V, 0))[inside].mean()
    assert off["beside"] < off["alone"] / 2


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


def test_a_point_beside_both_bones_takes_the_half_turn_but_the_belly_follows_its_own_limb():
    sk = eased_skeleton(1)
    W = np.tile([0.3, 0.1, 0.5, 0.1], (6, 1))
    above = np.array([0.001, 0.001, 0.010, 0.010, 0.010, 0.010])
    below = np.array([0.001, 0.015, 0.001, 0.003, 0.008, 0.015])
    X = handed.at_hinge(W, sk, 1, above, below)
    np.testing.assert_array_equal(W, np.tile([0.3, 0.1, 0.5, 0.1], (6, 1)))
    np.testing.assert_allclose(X.sum(axis=1), 1)
    assert (X >= 0).all()
    np.testing.assert_allclose(X[0], [0, 0, 1, 0])
    np.testing.assert_allclose(X[1:4], W[1:4])
    np.testing.assert_allclose(X[4], [0.55, 0.1, 0.25, 0.1])
    np.testing.assert_allclose(X[5], [0.8, 0.1, 0, 0.1])
