import copy
import dataclasses

import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial import cKDTree

from pipeline import catalog, forms, laid, meshops, model, native, pose, rays, rig
from pipeline.checks import body, raised
from pipeline.paths import BODIES, build_of

from .shapes import box, crossings_by_hand
from .test_shade import _fine

RADIUS, THICK, OUT = 0.10, 0.006, 0.0015
BEGIN, END = 0.65 * np.pi, 1.05 * np.pi
LOOK = 0.003
ARMS = "upper_arm_r", "upper_arm_l"
RAISED = {"flexion": 175}, {"flexion": 150, "rotation": 30}, {"abduction": 150, "rotation": 45}


def skeleton():
    names = ["trunk", "arm_r", "between_r"]
    axes = {
        "trunk": {},
        "arm_r": {"swing": np.array([0.0, 1.0, 0.0])},
        "between_r": {"swing": np.array([0.0, 1.0, 0.0])},
    }
    return rig.Skeleton(names, [-1, 0, 0], np.zeros((3, 3)), axes, {}, np.arange(3), {})


def trunk():
    turn, rows = np.linspace(0, 2 * np.pi, 49)[:-1], np.linspace(-0.07, 0.07, 11)
    V = [(np.cos(a) * RADIUS, y, np.sin(a) * RADIUS) for y in rows for a in turn] + [(0, -0.07, 0), (0, 0.07, 0)]
    F = []
    for r in range(10):
        for k in range(48):
            a, b = r * 48 + k, r * 48 + (k + 1) % 48
            F += [(a, a + 48, b), (b, a + 48, b + 48)]
    F += [(480 + 48, k, (k + 1) % 48) for k in range(48)] + [(480 + 49, 480 + (k + 1) % 48, 480 + k) for k in range(48)]
    return np.array(V), np.array(F)


def muscle():
    along, rows = np.linspace(BEGIN, END, 21), np.linspace(-0.03, 0.03, 7)
    V = np.array([[np.cos(a) * r, y, np.sin(a) * r] for r in (RADIUS + OUT, RADIUS + OUT + THICK)
                  for a in along for y in rows])  # fmt: skip
    F, n = [], 21 * 7
    for side, base in enumerate((0, n)):
        for i in range(20):
            for j in range(6):
                a, b, c, d = (base + p * 7 + q for p, q in ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)))
                F += [(a, c, b), (b, c, d)] if side else [(a, b, c), (b, d, c)]
    rim = [i * 7 for i in range(21)] + [20 * 7 + j for j in range(1, 7)] + [i * 7 + 6 for i in range(19, -1, -1)]
    rim += [j for j in range(5, 0, -1)]
    for a, b in zip(rim, rim[1:] + rim[:1]):
        F += [(a, a + n, b), (b, a + n, b + n)]
    return V, np.array(F), np.tile(np.repeat(np.linspace(0, 1, 21), 7), 2)


def test_a_laid_muscle_neither_sinks_into_what_is_beneath_nor_stands_off_it():
    sk, (V, F, share) = skeleton(), muscle()
    W = np.stack([1 - share, share, 0 * share], axis=1)

    def bar(angle):
        P, F = _fine(*box((RADIUS - 0.002, -0.035, -0.002), (RADIUS + 0.012, 0.035, 0.002)))
        c, s = np.cos(angle), np.sin(angle)
        return P @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), F

    bone = {"spine": [("spine", *bar(BEGIN))], "humerus": [("humerus", *bar(END))]}
    spec = {"joints": ["trunk", "arm_r", "between_r"], "closed": 0.008, "trunk": True,
            "ends": [{"bones": ["spine"], "within": 0.003, "joints": ["trunk"]},
                     {"bones": ["humerus"], "within": 0.003, "joints": ["arm_r"]}]}  # fmt: skip
    specs = [{}] + [{"arm_r": {"swing": a}, "between_r": {"swing": a / 2}} for a in (-60, -30, 30)]
    M = np.array([pose.matrices(sk, spec) for spec in specs])
    P, faces = trunk()
    under = [(P, faces, np.tile([1.0, 0.0, 0.0], (len(P), 1)))]
    out = laid.weights(sk, spec, [(V, F)], W, under, bone, M)
    assert np.allclose(out.sum(axis=1), 1, atol=1e-6) and (out >= 0).all()
    assert np.allclose(out[(share < 0.02) | (share > 0.98)], W[(share < 0.02) | (share > 0.98)])

    def off(weights):
        return np.stack([np.linalg.norm(laid.posed(V, weights, m)[: 21 * 7, [0, 2]], axis=1) for m in M]) - RADIUS

    def sunk(weights):
        return np.maximum(-off(weights), 0).mean(axis=1)

    assert sunk(W)[1] > 0.006
    assert (sunk(out)[1:] < 0.35 * sunk(W)[1:]).all() and off(out).max() < 0.004


def test_an_end_does_not_hold_a_muscle_where_it_only_passes_over_the_bone():
    sk, (V, F, share) = skeleton(), muscle()
    passes, there = np.abs(share - 0.4) < 0.01, share > 0.98
    arm = np.where(passes, 1, share)
    W = np.stack([1 - arm, arm, 0 * arm], axis=1)
    sk.positions[2] = V[passes].mean(axis=0)

    def spot(own):
        return _fine(*box(V[own].min(axis=0) - 0.001, V[own].max(axis=0) + 0.001))

    bone = {"spine": [("spine", *spot(share < 0.02))], "humerus": [("humerus", *spot(own)) for own in (passes, there)]}
    ends = [{"bones": ["spine"], "within": 0.003, "joints": ["trunk"]},
            {"bones": ["humerus"], "within": 0.003, "joints": ["arm_r"]}]  # fmt: skip
    spec = {"joints": ["trunk", "arm_r", "between_r"], "closed": 0.008, "trunk": True, "ends": ends, "fair": 40}
    M = np.array([pose.matrices(sk, {"arm_r": {"swing": angle}}) for angle in (0, -40, 40)])
    P, faces = trunk()
    under = [(P, faces, np.tile([1.0, 0.0, 0.0], (len(P), 1)))]
    held = laid.weights(sk, spec, [(V, F)], W, under, bone, M)
    ends[1]["clear"] = {"between_r": 0.05}
    free = laid.weights(sk, spec, [(V, F)], W, under, bone, M)
    assert np.allclose(held[passes | there], W[passes | there]) and np.allclose(free[there], W[there])
    assert free[passes, 1].mean() < 0.8


def test_a_joint_that_moves_as_another_one_takes_no_part_and_gets_the_shares_that_lie_nearest_to_it():
    sk, (V, F, share) = skeleton(), muscle()
    sk.names[2], sk.parents[2], sk.axes["twin_r"] = "twin_r", 1, {}
    W = np.stack([1 - share, share / 2, share / 2], axis=1)
    bone = {}
    for name, own in (("spine", share < 0.02), ("humerus", share > 0.98)):
        bone[name] = [(name, *_fine(*box(V[own].min(axis=0) - 0.001, V[own].max(axis=0) + 0.001)))]
    spec = {"joints": ["trunk", "arm_r"], "closed": 0.008, "trunk": True,
            "ends": [{"bones": ["spine"], "within": 0.003, "joints": ["trunk"]},
                     {"bones": ["humerus"], "within": 0.003, "joints": ["arm_r", "twin_r"]}]}  # fmt: skip
    M = np.array([pose.matrices(sk, {"arm_r": {"swing": angle}}) for angle in (0, -40, 40)])
    P, faces = trunk()
    asked = [(V, F)], W, [(P, faces, np.tile([1.0, 0.0, 0.0], (len(P), 1)))], bone, M
    assert laid.weights(sk, spec, *asked)[:, 2].max() > 0.1
    spec["instead"] = {"twin_r": "arm_r"}
    out = laid.weights(sk, spec, *asked)
    assert not out[:, 2].any() and np.allclose(out.sum(axis=1), 1, atol=1e-6)
    assert np.allclose(out[share > 0.98], [0, 1, 0]) and np.allclose(W[share > 0.98], [0, 0.5, 0.5])
    sk.positions[2] = V[share > 0.8].mean(axis=0)
    near = np.linalg.norm(V - sk.positions[2], axis=1) < np.linalg.norm(V - sk.positions[1], axis=1)
    back = laid.weights(sk, spec, *asked)
    assert near.any() and not near.all() and np.array_equal(back[:, 0], out[:, 0])
    assert np.array_equal(back[:, 2], out[:, 1] * near) and np.array_equal(back[:, 1], out[:, 1] * ~near)


def test_a_sheet_is_held_to_its_neighbour_as_firmly_as_it_is_told():
    sk, (V, F, share) = skeleton(), muscle()
    W = np.stack([1 - share, share, 0 * share], axis=1)
    bone = {}
    for name, own in (("spine", share < 0.02), ("humerus", share > 0.98)):
        bone[name] = [(name, *_fine(*box(V[own].min(axis=0) - 0.001, V[own].max(axis=0) + 0.001)))]
    spec = {"joints": ["trunk", "arm_r"], "closed": 0.008, "trunk": True,
            "ends": [{"bones": ["spine"], "within": 0.003, "joints": ["trunk"]},
                     {"bones": ["humerus"], "within": 0.003, "joints": ["arm_r"]}]}  # fmt: skip
    M = np.array([pose.matrices(sk, {"arm_r": {"swing": angle}}) for angle in (0, -40, 40)])
    P, faces = trunk()
    still = lambda points: np.tile([1.0, 0.0, 0.0], (len(points), 1))  # noqa: E731
    middle = np.abs(share - 0.5) < 0.05
    beside = [(V[middle], F, still(V[middle]))]
    loose, firm = (
        laid.weights(sk, spec | more, [(V, F)], W, [(P, faces, still(P))], bone, M, beside=beside)
        for more in ({"pull": 0.01}, {"pull": 10})
    )
    assert firm[middle, 1].mean() < 0.1 * loose[middle, 1].mean()


def test_a_sheet_that_goes_round_a_joint_begins_turned_along_with_it():
    V, _, share = muscle()
    W = np.stack([1 - share, share, 0 * share], axis=1)
    there = share > 0.95
    lies = V[share < 0.35]
    out = laid.turned(V, W, lies, there, ([0], [1]), [2])
    assert np.allclose(out.sum(axis=1), 1) and np.array_equal(out[there], W[there])
    assert np.allclose(out[share < 0.3], [1, 0, 0])
    between = (share > 0.45) & (share < 0.9)
    assert out[between, 2].max() > 0.9 and out[between, 0].min() < 0.1
    assert (np.diff([out[np.abs(share - s) < 0.01, 1].mean() for s in np.linspace(0.4, 1, 13)]) >= 0).all()


def test_a_laid_muscle_is_to_be_thinner_where_it_is_stretched():
    V, F, _ = muscle()
    sheet = laid.Sheet([(V, F)])
    middle = np.isin(sheet.through[:, 0], [i * 7 + j for i in range(5, 16) for j in range(2, 5)])
    assert middle.sum() == 33 and np.allclose(sheet.thick[middle], THICK, atol=2e-4)
    longer, half = V * [1, 2, 1], V.copy()
    n = 21 * 7
    half[n:] = (V[:n] + V[n:]) / 2
    turned = np.concatenate([V[n:], V[:n]])
    thick = sheet.thickness(np.stack([longer, half * [1, 2, 1], turned], axis=1))[middle] / sheet.thick[middle, None]
    assert np.allclose(thick, [2, 1, -1], atol=0.06)


def test_face_normals_need_one_triple_for_each_vertex_and_pose():
    V, F, _ = muscle()
    sheet = laid.Sheet([(V, F)])
    for engine in (sheet.in_c, None):
        sheet.in_c = engine
        for x in (V, V[None], V[:-1, None], V[:, None, :2], V[:, None, None]):
            with pytest.raises(ValueError, match="three coordinates per vertex and pose"):
                sheet.crosses(x)
        assert sheet.crosses(V[:, None]).shape == (len(F), 1, 3)


def test_enclosed_volume_and_its_gradient_follow_only_changes_of_bulk():
    V, F, _ = muscle()
    sheet = laid.Sheet([(V, F)])
    rest = sheet.rest_volume()
    assert rest == pytest.approx(meshops.volume(V, F))
    x = np.stack([V, V * [2, 0.5, 1], V * 1.2], axis=1) + [2, -3, 5]
    sizes, gradient = sheet.volume(x, sheet.crosses(x))
    np.testing.assert_allclose(sizes / rest, [1, 1, 1.2**3])
    assert np.allclose(gradient.sum(axis=0), 0)
    assert np.allclose(np.cross(x, gradient).sum(axis=0), 0)
    direction = np.random.default_rng(42).normal(size=x.shape)
    h = 1e-7
    before, after = [sheet.volume(p, sheet.crosses(p))[0] for p in (x - h * direction, x + h * direction)]
    np.testing.assert_allclose((after - before) / (2 * h), (gradient * direction).sum(axis=(0, 2)), rtol=1e-6)


def test_only_a_closed_outward_surface_can_be_kept_at_its_rest_volume():
    V, F, _ = muscle()
    turned = F.copy()
    turned[0] = turned[0, ::-1]
    for wrong in (F[1:], turned):
        with pytest.raises(ValueError, match="closed surface"):
            laid.Sheet([(V, wrong)]).rest_volume()
    with pytest.raises(ValueError, match="positive volume"):
        laid.Sheet([(V, F[:, ::-1])]).rest_volume()
    with pytest.raises(ValueError, match="one connected surface"):
        laid.Sheet([(V, F), (V + [1, 0, 0], F)]).rest_volume()


def test_stiffening_edges_leaves_the_springs_across_the_sheet_alone():
    V, F, _ = muscle()
    base = laid.Sheet([(V, F)])
    stronger = laid.Sheet([(V, F)], edge_stiffness=3)
    edges = np.unique(np.sort(np.stack([F.ravel(), np.roll(F, -1, axis=1).ravel()], axis=1), axis=1), axis=0)
    assert np.array_equal(stronger.pairs[: len(edges)], edges)
    assert np.array_equal(stronger.cost[: len(edges)], 3 * base.cost[: len(edges)])
    assert np.array_equal(stronger.cost[len(edges) :], base.cost[len(edges) :])
    assert np.array_equal(stronger.stiff, base.stiff)


def _laid_along_trunk(**options):
    V, F, _ = muscle()
    sheet = laid.Sheet([(V, F)])
    M = np.eye(4)[None, None]
    W, held = np.ones((len(V), 1)), np.zeros(len(V), bool)
    P, faces = trunk()
    under = [(P, faces, np.ones((len(P), 1)))]
    beneath = laid.Beneath(under, M, V.min(axis=0) - 0.03, V.max(axis=0) + 0.03, 0.008, True)
    return laid.Fit(sheet, beneath, M, W, [0], held, contact=laid.CONTACT,
                    volume=laid.VOLUME, fair=laid.FAIR, **options)  # fmt: skip


def test_pulling_a_laid_muscle_back_to_its_volume_costs_the_squared_relative_change():
    free, kept = _laid_along_trunk(), _laid_along_trunk(enclosed=20)
    V, F, _ = muscle()
    rest, surface = meshops.volume(V, F), meshops.face_areas(V, F).sum()

    def cost(P):
        return 20 * surface * (meshops.volume(P, F) / rest - 1) ** 2

    for scale in (0.97, 1.03):
        P = V * scale
        h = 1e-6
        expected = (cost(P + h * V) - cost(P - h * V)) / (2 * h)
        change = kept._pulled(P[:, None], slice(1)) - free._pulled(P[:, None], slice(1))
        assert (change[:, 0] * V).sum() == pytest.approx(expected, rel=1e-6)


def test_stiffening_a_join_only_pulls_the_vertices_next_to_the_other_muscle():
    V, _, _ = muscle()
    beside = np.array([3]), V[[3], None] + [0.006, 0, 0], np.array([0.004])

    def pulled(**options):
        return _laid_along_trunk(beside=beside, **options)._pulled(V[:, None], slice(1))

    free = pulled(beside_stiffness=0)
    join = pulled() - free
    assert np.flatnonzero(join[:, 0].any(axis=1)).tolist() == [3]
    assert join[3, 0, 0] < 0
    np.testing.assert_allclose(pulled(beside_stiffness=3 * laid.TOGETHER) - free, 3 * join)


def test_points_are_carried_where_they_are_to_go_by_the_joints_that_go_there():
    V = np.array([[-0.08, 1.2, 0.0], [-0.06, 1.2, 0.0], [-0.04, 1.2, 0.0]])
    still, up, out = np.eye(4), np.eye(4), np.eye(4)
    up[1, 3], out[0, 3] = 0.04, -0.04
    matrices = np.array([[still, still, still], [still, up, out]])
    goes = np.stack([V, V + [-0.01, 0.02, 0]], axis=1)
    W = laid.carried_to(V, goes, matrices, [0, 1, 2], np.ones(2))
    assert np.allclose(W, [0.25, 0.5, 0.25], atol=0.01)


def blade():
    names, still = ["spine_05", "blade_angle_r"], {"up": np.array([0.0, 1.0, 0.0])}
    at = np.array([[0.0, 0.0, 0.0], [-0.08, 0.0, 0.0]])
    return rig.Skeleton(names, [-1, 0], at, {name: still for name in names}, {}, np.arange(2), {})


def went(*ways):
    M = np.tile(np.eye(4), (len(ways), 2, 1, 1))
    M[:, 1, :2, 3] = ways
    return M


EDGE = {"with": "blade_angle_r", "joints": ["blade_angle_r"], "share": 0.7, "begins": 0.05, "pull": 100, "aside": 0.5,
        "outward": 0, "slack": 0.01, "in": [0.02, 0.04], "out": 0.04, "down": 0.05, "fades": 0.30,
        "stays": [0.05, 0.07], "lies": [0.01, 0.03]}  # fmt: skip


def test_all_that_lies_behind_a_cover_counts_as_within_it_while_the_trunk_is_upright():
    (V, F), M = plate((-0.10, -0.05, -0.012), (-0.02, 0.05, -0.006)), went((0, 0), (0, 0))
    M[1, 0, :3, :3] = [[1, 0, 0], [0, 0.6, -0.8], [0, 0.8, 0.6]]
    hides, W = laid.upright(blade(), M), np.tile([0.0, 1.0], (len(V), 1))
    assert hides.tolist() == [True, False]
    lo, hi = np.array([-0.12, -0.07, -0.06]), np.array([0.0, 0.07, 0.03])
    off = laid.Beneath([(V, F, W)], M, lo, hi, 0.004, False, hides)
    places = [(-0.06, 0.0, z) for z in (0.01, -0.009, -0.04)]
    (before, within, behind), way = off.at(places)
    assert np.allclose(before, 0.016, atol=0.002) and within < 0
    assert behind < -0.025 and way[2, 2] > 0.9
    assert (off.at(places, 1)[0] == laid.FAR).all()


def test_a_cover_holds_down_what_lies_beneath_it_and_nothing_beside_it():
    (V, F), M = plate((-0.10, -0.05, -0.012), (-0.02, 0.05, -0.006)), went((0, 0))
    lo, hi = np.array([-0.12, -0.07, -0.06]), np.array([0.02, 0.07, 0.03])
    above = laid.Beneath([(V, F, np.tile([0.0, 1.0], (len(V), 1)))], M, lo, hi, 0.004, False, np.array([True]))
    share = laid.under_the_cover(np.array([(x, 0.0, 0.0) for x in (-0.06, -0.018, -0.0135, -0.008, 0.01)]), above)
    assert np.allclose(share[:2], 1) and 0 < share[2] < 1 and np.allclose(share[3:], 0)


def test_an_edge_is_to_go_up_as_far_as_the_bone_it_lies_at_and_out_no_further():
    V = plate((-0.16, -0.15, 0.0), (-0.02, 0.0, 0.006))[0]
    below, out = laid.below_upper_edge(V), -0.08 - V[:, 0]
    moved = np.array([[0.0, -0.02, 0.0, 0.0], [0.0, 0.04, 0.04, -0.02]])
    still = np.array([True, True, False, True])
    own, axis, least, rate = laid.risen(V, np.ones(len(V)), moved, below, out, EDGE, still)
    assert (rate > 0).all() and (least[:, 2] == -np.inf).all()
    assert below[own].max() < 0.05 and out[own].max() < 0.04 and out[own].min() > -0.04
    corner = [np.flatnonzero((axis == k) & (np.abs(out[own]) < 1e-6) & (below[own] < 1e-6))[0] for k in (0, 1)]
    aside, up = (least[row] - V[own[row], k] for k, row in enumerate(corner))
    assert np.allclose(aside[[0, 1, 3]], [0, -0.02, 0]) and np.allclose(up[[0, 1, 3]], [-0.01, 0.04, -0.03])
    assert np.isclose(rate[corner[0]], 0.5 * rate[corner[1]])


def test_an_edge_goes_up_too_where_the_bone_slides_outwards_from_under_it():
    V = plate((-0.16, -0.15, 0.0), (-0.02, 0.0, 0.006))[0]
    below, out, still = laid.below_upper_edge(V), -0.08 - V[:, 0], np.ones(3, bool)
    moved = np.array([[-0.05, 0.05, -0.05], [0.0, 0.0, 0.04]])
    low, high = (laid.risen(V, np.ones(len(V)), moved, below, out, EDGE | {"outward": by}, still)[2] for by in (0, 0.3))
    more = (high - low)[: len(low) // 2].max(axis=0)
    assert np.allclose(more, [0.015 + 0.01 * 0.015 / laid.RAISED, 0, 0.015])
    assert np.array_equal(low[len(low) // 2 :], high[len(low) // 2 :])


def drawn_up(more, *pegs):
    sk, (V, F) = blade(), plate((-0.13, -0.15, -0.010), (-0.03, 0.0, -0.004), 0.01)
    spec = {"joints": ["spine_05", "blade_angle_r"], "closed": 0.004, "fair": 10, "rounds": 1, "stay": 60, **more}
    spec |= {"ends": [{"bones": ["spine"], "within": 0.004, "joints": ["spine_05"]}]}
    ends = ((-0.13, -0.18, -0.010), (-0.03, -0.15, -0.004)), *pegs
    bone = {"spine": [("spine", *_fine(*box(*corners))) for corners in ends]}
    ribs = plate((-0.15, -0.20, 0.0), (0.0, 0.06, 0.006))
    under = [(*ribs, np.tile([1.0, 0.0], (len(ribs[0]), 1)))]
    W, M = np.tile([1.0, 0.0], (len(V), 1)), went((0, 0), (0, 0.03))
    out = laid.weights(sk, spec, [(V, F)], W, under, bone, M)
    assert np.allclose(out.sum(axis=1), 1)
    return V, laid.posed(V, out, M[1])[:, 1] - V[:, 1]


def test_the_edge_of_a_sheet_goes_up_with_the_bone_and_what_lies_deeper_stays():
    V, up = drawn_up({"even": 0.018, "rises": EDGE})
    corner = (np.abs(V[:, 0] + 0.08) < 0.011) & (V[:, 1] > -0.011)
    assert up[corner].min() > 0.027 and up[V[:, 1] < -0.075].max() < 0.001
    assert drawn_up({"even": 0.018})[1].max() < 1e-6


def test_a_single_point_on_the_bone_does_not_hold_back_a_sheet_that_is_to_run_evenly():
    peg = (-0.081, -0.031, -0.011), (-0.079, -0.029, -0.003)
    (V, even), (_, held) = (drawn_up({"rises": EDGE, **more}, peg) for more in ({"even": 0.018}, {}))
    at = np.linalg.norm(V[:, :2] - [-0.08, -0.03], axis=1)
    beside = np.isclose(at, 0.01)
    assert held[at < 1e-6].max() == 0 and held[beside].min() > 0.005
    assert np.abs(even[at < 1e-6] - even[beside].mean()).max() < 0.002


def test_a_sheet_feels_what_is_beneath_it_all_over_its_faces():
    V, F = (
        np.array([[0.0, 0, 0], [0.03, 0, 0], [0, 0.03, 0], [0.01, 0.01, 0.01]]),
        [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
    )
    parts = [(V, np.array(F))]
    for touches in (laid.MIDDLE, laid.SPREAD):
        sheet, inside = laid.Sheet(parts, touches), touches @ V[F[0]]
        assert np.allclose(touches.sum(axis=1), 1) and np.allclose(sheet.shares.sum(), sheet.area.sum())
        assert np.allclose(sheet.spots(V)[len(V) :: len(F)], inside) and len(sheet.facing) == len(sheet.shares)


@pytest.mark.skipif(laid._in_c() is None, reason="needs a C compiler")
@pytest.mark.parametrize("enclosed", [0.0, 100.0])
def test_the_forces_worked_out_in_c_are_those_of_numpy(monkeypatch, enclosed):
    under, M = [(*trunk(), np.ones((len(trunk()[0]), 1)))], np.tile(np.eye(4), (5, 1, 1, 1))

    costs = {"contact": laid.CONTACT, "volume": laid.VOLUME, "fair": laid.FAIR, "enclosed": enclosed}

def test_an_even_ramp_costs_an_even_sheet_nothing_but_a_tear_does():
    (V, F, share), n = muscle(), 21 * 7
    even, mean = laid.Sheet([(V, F)], even=0.018), laid.Sheet([(V, F)])
    across = V[:, 1] / np.ptp(V[:, 1])
    notched, torn = across.copy(), (share > 0.5).astype(float)
    notched[[70, 70 + n]] += 0.2
    for ramp in (share, across):
        assert _uneven(even, ramp) < 2e-5 and _uneven(even, ramp) < 0.06 * _uneven(mean, ramp)
    assert _uneven(even, notched) > 15 * _uneven(even, across)
    assert _uneven(even, torn) > 1000 * _uneven(even, share)


def test_a_point_among_tiny_faces_is_held_as_even_as_the_ones_around_it():
    V, F, _ = muscle()
    for near in (65, 71, 73, 79):
        V[near] = V[72] + 0.02 * (V[near] - V[72])
    even = laid.Sheet([(V, F)], even=0.018)
    usual = np.median(even.area)
    assert even.area[72] < 0.2 * usual and even.weigh[72] > 0.5 * usual
    assert (even.weigh >= even.area).all()


def _sticking_out(sheet, x, reach):
    around = laid._from_around(sheet.V, sheet.area, reach)
    return np.linalg.norm(x - np.stack([around @ x[:, p] for p in range(x.shape[1])], axis=1), axis=2)


class Asked:
    def __init__(self, poses=10, joints=9, even=0.018, seed=0):
        (V, F, _), (P, faces), rng = muscle(), trunk(), np.random.default_rng(seed)
        self.sheet, self.held, self.joints = laid.Sheet([(V, F)], laid.SPREAD, even), V[:, 0] > 0.09, np.arange(joints)
        self.M = np.tile(np.eye(4), (poses, joints, 1, 1))
        angle = rng.normal(scale=0.2, size=(poses, joints)) * (self.joints > 0)
        self.M[..., 0, 0] = self.M[..., 2, 2] = np.cos(angle)
        self.M[..., 0, 2], self.M[..., 2, 0] = np.sin(angle), -np.sin(angle)
        self.W, bound = rng.random((len(V), joints)) ** 3, rng.random((len(P), joints)) ** 9
        self.W /= self.W.sum(axis=1, keepdims=True)
        lo, hi = V.min(axis=0) - laid.ROOM, V.max(axis=0) + laid.ROOM
        self.beneath, self.above = (
            laid.Beneath([(P * out, faces, bound)], self.M, lo, hi, 0.008, True) for out in (1, 1.12)
        )
        own = np.arange(0, len(V), 3)
        low = rng.normal(scale=0.05, size=(2 * len(own), poses))
        low[rng.random(low.shape) < 0.2] = -np.inf
        self.trunk, self.how = rng.random(len(V)), {
            "contact": (2e6, 1.2e4, 8e6), "volume": laid.VOLUME, "fair": laid.FAIR, "stands": 0.002, "settled": 2e6,
            "stay": 0.6 * rng.random(len(V)), "pull": laid.TOGETHER,
            "beside": (own, V[own, None] + rng.normal(scale=0.002, size=(len(own), poses, 3)), np.full(len(own), 1e-3)),
            "rises": (np.tile(own, 2), np.repeat([1, 0], len(own)), low, 300 * rng.random(2 * len(own))),
            "flat": (3.0, 0.02), "covered": rng.random(len(V)),
        }  # fmt: skip

    def found(self, start=None):
        asked = self.sheet, self.M, self.joints, self.held, self.W, self.W if start is None else start
        return laid.searched(*asked, self.beneath, self.above, self.trunk, **self.how)

    def at(self, w):
        return np.einsum("nj,pjab,nb->npa", w, self.M[:, :, :3], np.c_[self.sheet.V, np.ones(len(w))])

    def cost(self, w):
        sheet, how, x = self.sheet, self.how, self.at(w)
        (sink, lift, against), (thinner, thicker) = how["contact"], how["volume"]
        deep, deeper = how.get("deep", (1, 0))
        sunk = lambda under: np.maximum(under, 0) ** 2 + deeper * np.maximum(under - deep, 0) ** 2  # noqa: E731
        i, j = sheet.pairs.T
        change = np.linalg.norm(x[i] - x[j], axis=2) - sheet.length[:, None]
        over = np.maximum(change + sheet.length[:, None] * (1 - laid.SEARCH["taut"]), 0)
        longer = change**2 + laid.SEARCH["tauter"] * over**2
        each = [sheet.cost[:, None] * np.where(change > 0, longer, sheet.short[:, None] * change**2)]
        change = sheet.thickness(x) - sheet.thick[:, None]
        each.append(sheet.stiff[:, None] * np.where(change < 0, thinner, thicker) * change**2)
        rest, spots, shares = sheet.spots(sheet.V), sheet.spots(x), sheet.shares[:, None]
        (off, way), covered = self.beneath.at(rest), self.above.at(rest)[0]
        inner = np.einsum("ij,ij->i", sheet.facing, way) < laid.FACING * np.linalg.norm(way, axis=1)
        least = np.where(inner, np.minimum(off, laid.LEAST), np.minimum(laid.OUTSIDE[0] * off, laid.OUTSIDE[1]))
        most = np.maximum(np.minimum(off, how["stands"]), laid.MOST) + laid.SLACK
        now, up = (np.stack([field.at(spots[:, p], p)[0] for p in range(x.shape[1])], axis=1)
                      for field in (self.beneath, self.above))  # fmt: skip
        each.append(shares * sink * sunk(least[:, None] - now))
        lifts = inner * (lift + how["settled"] * sheet.spots(self.trunk))
        each.append(shares * lifts[:, None] * np.maximum(now - most[:, None], 0) ** 2)
        under = np.minimum(laid.OUTSIDE[0] * covered, laid.OUTSIDE[1])
        hold = ~inner * against * sheet.spots(how["covered"])
        each.append(shares * hold[:, None] * sunk(under[:, None] - up))
        own, theirs, away = how["beside"]
        tie = how["pull"] / laid.OUT**2 * sheet.area[own]
        each.append(tie[:, None] * (np.linalg.norm(x[own] - theirs, axis=2) - away[:, None]) ** 2)
        own, axis, low, rate = how["rises"]
        each.append(rate[:, None] * np.maximum(low - x[own, :, axis], 0) ** 2)
        much, reach = how["flat"]
        still, now = (_sticking_out(sheet, points, reach) for points in (sheet.V[:, None], x))
        each.append(much / laid.OUT**2 * sheet.weigh[:, None] * np.maximum(now - still, 0) ** 2)
        total = sum(some.sum() for some in each) / x.shape[1]
        apart = w - np.stack([sheet.like @ column for column in w.T], axis=1)
        for much, off in ((how["fair"] * sheet.weigh, apart), (how["stay"] * sheet.area, w - self.W)):
            turned = np.einsum("nj,pjab,nb->npa", off, self.M[:, :, :3], np.c_[sheet.V, np.ones(len(w))])
            alike = (turned**2).sum(axis=2).mean(axis=1) + laid.SEARCH["unlike"] ** 2 * (off**2).sum(axis=1)
            total += (much / laid.OUT**2 * alike).sum()
        return total


@pytest.fixture(scope="module")
def asked():
    return Asked()


def test_the_search_ends_where_no_shift_between_two_joints_of_a_point_would_help(asked, monkeypatch):
    monkeypatch.setattr(laid, "STEPS", ((300, 0), (300, laid.KEPT)))
    monkeypatch.setitem(laid.SEARCH, "ridge", 1e-6)
    w, rng, by = asked.found(), np.random.default_rng(1), 1e-3
    assert np.array_equal(w[asked.held], asked.W[asked.held]) and np.allclose(w.sum(axis=1), 1) and (w >= 0).all()
    assert (np.count_nonzero(w[~asked.held], axis=1) <= laid.KEPT).all()
    cost, begun = asked.cost(w), asked.cost(asked.W)
    assert cost < begun
    aslant = []
    for i in rng.choice(np.flatnonzero(~asked.held & ((w > 10 * by).sum(axis=1) > 1)), 80, replace=False):
        one, other = rng.permutation(np.flatnonzero(w[i] > 10 * by))[:2]
        shifted = np.repeat(w[None], 2, axis=0)
        shifted[0, i, [one, other]] += [by, -by]
        shifted[1, i, [one, other]] += [-by, by]
        more, less = (asked.cost(some) - cost for some in shifted)
        assert more + less > 0, i
        aslant.append(abs(more - less) / (more + less))
    assert np.median(aslant) < 0.05 and np.mean(np.array(aslant) < 1) > 0.95


def test_what_the_search_finds_hangs_neither_on_the_start_nor_on_the_last_bits(asked):
    w, rng = asked.found(), np.random.default_rng(2)
    assert np.array_equal(w, asked.found())
    shaken = asked.found(asked.W * (1 + 1e-9 * rng.standard_normal(asked.W.shape)))
    assert np.abs(asked.at(w) - asked.at(shaken)).max() < 1e-8
    begun, other = (
        asked.cost(asked.found(start)) for start in (asked.W, np.eye(len(asked.joints))[asked.W.argmax(axis=1)])
    )
    assert np.isclose(begun, other, rtol=0.1)


@pytest.mark.parametrize("seed", range(3))
def test_what_lies_deep_is_pushed_out_harder(seed):
    plain, asked = Asked(seed=seed), Asked(seed=seed)
    asked.how["deep"] = 0.001, 5.0
    before, w = plain.found(), asked.found()
    assert np.array_equal(w, asked.found())
    assert asked.cost(w) < asked.cost(before)
    deep_inside, deep_before = (asked.cost(each) - plain.cost(each) for each in (w, before))
    assert 0 < deep_inside < 0.9 * deep_before
    shaken = asked.W * (1 + 1e-9 * np.random.default_rng(seed).standard_normal(asked.W.shape))
    for start, within in ((shaken, 1e-4), (before, 1e-2)):
        assert np.isclose(asked.cost(asked.found(start)), asked.cost(w), rtol=within)


def test_a_point_with_room_for_another_joint_takes_the_one_around_it_that_helps(asked, monkeypatch):
    monkeypatch.setattr(laid, "STEPS", ((300, 0), (300, laid.KEPT)))
    monkeypatch.setitem(laid.SEARCH, "ridge", 1e-6)
    monkeypatch.setitem(asked.how, "blend", 20)
    monkeypatch.setitem(asked.how, "fills", True)
    w, by, like = asked.found(), 1e-3, asked.sheet.like
    cost, used, around = asked.cost(w), w > 0, np.zeros(w.shape, bool)
    np.logical_or.at(around, like.row(), used[like.to])
    room = ~asked.held & (used.sum(axis=1) < laid.KEPT)
    left = np.argwhere(room[:, None] & around & ~used)
    assert len(left) > 20
    for i, j in left:
        more = w.copy()
        more[i] *= 1 - by
        more[i, j] += by
        assert asked.cost(more) > cost, (i, j)


def test_a_search_that_runs_away_goes_back_and_takes_smaller_steps(asked, monkeypatch):
    usual = asked.cost(asked.found())
    monkeypatch.setitem(laid.SEARCH, "stride", 0.02)
    assert asked.cost(asked.found()) < 1.3 * usual


def test_neighbours_are_moved_by_the_same_joints(asked, monkeypatch):
    i, j = asked.sheet.pairs[~asked.held[asked.sheet.pairs].any(axis=1)].T

    def found(blend):
        monkeypatch.setitem(asked.how, "blend", blend)
        w = asked.found()
        return ((w[i] > 0) != (w[j] > 0)).sum(axis=1).mean(), asked.cost(w)

    (alone, cost), (together, more) = found(0), found(20)
    assert together < 0.5 * alone and more < 1.01 * cost


def test_no_point_sticks_out_of_its_surroundings_where_something_beneath_comes_up():
    V, F = plate((-0.05, -0.05, 0.0), (0.05, 0.05, 0.006))
    sheet, held = laid.Sheet([(V, F)], laid.SPREAD, 0.018), np.abs(V[:, :2]).max(axis=1) > 0.049
    P, faces = _fine(*box((-0.006, -0.006, -0.02), (0.006, 0.006, -0.001)))
    M, W = went((0, 0), (0, 0)), np.tile([1.0, 0.0], (len(V), 1))
    M[1, 1, 2, 3] = 0.010
    peg = [(P, faces, np.tile([0.0, 1.0], (len(P), 1)))]
    beneath = laid.Beneath(peg, M, V.min(axis=0) - laid.ROOM, V.max(axis=0) + laid.ROOM, 0.004, False)
    still = _sticking_out(sheet, V[:, None], 0.02)

    def most(flat):
        w = laid.searched(sheet, M, [0, 1], held, W, W, beneath, flat=(flat, 0.02))
        return (_sticking_out(sheet, laid.posed(V, w, M[1])[:, None], 0.02) - still).max()

    assert most(0) > 0.003 and most(100) < 0.001


def test_a_sheet_keeps_the_room_it_has_at_rest_above_what_comes_up():
    V, F = plate((-0.05, -0.05, 0.0), (0.05, 0.05, 0.006))
    sheet, held = laid.Sheet([(V, F)], laid.SPREAD, 0.018), np.abs(V[:, :2]).max(axis=1) > 0.049
    P, faces = _fine(*box((-0.02, -0.02, -0.02), (0.02, 0.02, -0.004)))
    M, W = went((0, 0), (0, 0)), np.tile([1.0, 0.0], (len(V), 1))
    M[1, 1, 2, 3] = 0.010
    peg = [(P, faces, np.tile([0.0, 1.0], (len(P), 1)))]
    beneath = laid.Beneath(peg, M, V.min(axis=0) - laid.ROOM, V.max(axis=0) + laid.ROOM, 0.004, False)
    above = (V[:, 2] < 0.001) & (np.abs(V[:, :2]).max(axis=1) < 0.015)

    def room(**keeps):
        w = laid.searched(sheet, M, [0, 1], held, W, W, beneath, contact=(1e7, 0), **keeps)
        return np.median(laid.posed(V, w, M[1])[above, 2]) - 0.006

    assert room() < 0.0012 and room(keeps=0.003) > 0.0016


def test_a_sheet_that_is_drawn_out_gives_way_all_along_instead_of_at_one_place(monkeypatch):
    sk, (V, F, share) = skeleton(), muscle()
    W = np.stack([share < 0.5, share >= 0.5, 0 * share], axis=1).astype(float)
    bone = {}
    for name, own in (("spine", share < 0.02), ("humerus", share > 0.98)):
        bone[name] = [(name, *_fine(*box(V[own].min(axis=0) - 0.001, V[own].max(axis=0) + 0.001)))]
    spec = {"joints": ["trunk", "arm_r", "between_r"], "closed": 0.008, "trunk": True, "fair": 0.01,
            "ends": [{"bones": ["spine"], "within": 0.003, "joints": ["trunk"]},
                     {"bones": ["humerus"], "within": 0.003, "joints": ["arm_r"]}]}  # fmt: skip
    M = np.array(
        [pose.matrices(sk, {"arm_r": {"swing": angle}, "between_r": {"swing": angle / 2}}) for angle in (0, 60)]
    )
    P, faces = trunk()
    under, sheet = [(P, faces, np.tile([1.0, 0.0, 0.0], (len(P), 1)))], laid.Sheet([(V, F)])

    def longest():
        x = laid.posed(V, laid.weights(sk, spec, [(V, F)], W, under, bone, M), M[1])
        i, j = sheet.pairs.T
        return (np.linalg.norm(x[i] - x[j], axis=1) / sheet.length).max()

    taut = longest()
    monkeypatch.setitem(laid.SEARCH, "tauter", 0.0)
    assert taut < 0.8 * longest()


@pytest.mark.parametrize("whole", [False, True])
def test_a_field_rises_by_no_more_than_the_way_it_is_gone(whole):
    (P, faces), M = trunk(), np.tile(np.eye(4), (2, 1, 1, 1))
    M[1, 0, :3, :3] = [[0.6, 0, 0.8], [0, 1, 0], [-0.8, 0, 0.6]]
    fields = laid.Beneath([(P, faces, np.ones((len(P), 1)))], M, P.min(0), P.max(0) + 0.05, 0.008, whole).fields
    assert all(np.abs(np.diff(fields, axis=axis)).max() < laid.H * (1 + 1e-5) for axis in (1, 2, 3))


def test_half_a_trunk_gives_the_field_of_the_whole():
    (P, faces), M = trunk(), np.eye(4)[None, None]
    P = P * [1, 1, 1.5] + [0, 0, 0.01]
    beneath = laid.Beneath(
        [(P, faces, np.ones((len(P), 1)))], M, P.min(axis=0) - 0.03, P.max(axis=0) + 0.03, 0.02, True
    )
    half, h = voxel.surface(P, faces, beneath.grid), laid.H
    shut = voxel.filled(voxel.within(np.concatenate([half, half[::-1]]), 0.02, h))
    whole = voxel.sdf(~voxel.within(~shut, 0.02, h), h)
    assert np.array_equal(beneath.fields[0], whole[: len(half) + 1])
    assert whole[len(half), whole.shape[1] // 2].min() < -0.05


@pytest.mark.parametrize("compiled", [False, True])
def test_the_extra_pull_to_the_trunk_is_the_same_as_a_second_pass(monkeypatch, compiled):
    if not compiled:
        monkeypatch.setattr(native, "compiled", lambda *_: None)
    sheet = laid.Sheet([muscle()[:2]])
    if compiled and not sheet.in_c:
        pytest.skip("needs a C compiler")
    under = [(*trunk(), np.ones((len(trunk()[0]), 1)))]
    M = np.tile(np.eye(4), (5, 1, 1, 1))
    beneath = laid.Beneath(under, M, sheet.V.min(0) - 0.03, sheet.V.max(0) + 0.03, 0.008, True)
    weights = np.ones((len(sheet.V), 1))
    spine = np.linspace(0, 1, len(sheet.V))
    costs = {"contact": laid.CONTACT, "volume": laid.VOLUME, "fair": laid.FAIR}
    fit = laid.Fit(sheet, beneath, M, weights, [0], np.zeros(len(sheet.V), bool), trunk=spine, settled=2, **costs)
    x = sheet.V[:, None] + np.random.default_rng(42).normal(scale=0.01, size=(len(sheet.V), 5, 3))
    part = slice(0, 5)
    together = fit._pulled(x, part)
    fit.settled = None
    assert not np.array_equal(fit._pulled(x, part), together)
    most = fit.presses[0][2]
    fit.presses.append((beneath, np.full_like(most, -np.inf), most, 0.0, 2, sheet.shares * (sheet.places @ spine)))
    assert np.array_equal(fit._pulled(x, part), together)


@pytest.fixture(scope="module", params=BODIES)
def built(request):
    import pickle

    stored = build_of(request.param) / "model.pkl"
    if not stored.exists():
        pytest.skip("build the model first")
    return pickle.loads(stored.read_bytes())


def test_the_searches_ask_for_no_pose_far_beyond_the_range_of_a_joint(built):
    flat = built.skeleton.config["binding"]["laid"]
    asked = [
        *flat["poses"],
        *(at for s in flat["sheets"].values() for key in ("poses", "also") for at in s.get(key, ())),
    ]
    motion, together = pose.Motion(built.skeleton, []), limits.Together(built.skeleton)
    past = together.excess_of(np.array([motion.solve(at) for at in asked]))
    assert past[:, [rule == limits.RANGE for rule, _ in together.terms]].max() < 6


def test_no_broad_muscle_stands_off_the_body_like_a_wing_or_lets_the_ribs_through(built):
    lying, sk = body.Lying(built), built.skeleton
    assert set(lying.sheets.names) == {
        f"{name}_{side}" for name in ("latissimus_dorsi", "trapezius", "pectoralis_major", "deltoid") for side in "rl"
    }
    arms = [{"abduction": 80}, {"abduction": 120, "rotation": 30}, {"abduction": 150, "rotation": 40}, {"flexion": 160},
            {"abduction": 90, "horizontal": 60}]  # fmt: skip
    specs = [{"upper_arm": arm} for arm in arms]
    specs.append({"upper_arm": {"flexion": 160, "rotation": -60}, "shoulder": {"elevation": 21}})
    stack = np.array([pose.matrices(sk, spec) for spec in specs])
    for spec, ((share, name), (through, other), _) in zip(specs, lying(stack)):
        assert share <= body.LYING_LIMIT, (spec, name, round(share, 3))
        assert through <= body.THROUGH_LIMIT, (spec, other, round(through, 3))


def test_lite_receives_the_same_vertices_as_the_full_model_before_the_edge_is_lifted(built):
    for name, (points, joints, weights) in built.not_ridden.items():
        instance = next(i for i in built.instances if i.structure.id == name and i.side == "r")
        layer = built.layers[instance.structure.layer]
        assert np.array_equal(points, layer.V[layer.cell == instance.cell])
        assert len(points) == len(joints) == len(weights)


def test_the_deltoid_keeps_its_bulk_all_round_the_shoulder(built):
    layer, sk = built.layers["muscles"], built.skeleton
    cells = [
        next(i.cell for i in built.instances if i.id == f"deltoid_{part}_r")
        for part in ("anterior", "lateral", "posterior")
    ]
    faces = [layer.F[layer.cell[layer.F[:, 0]] == cell].astype(np.int64) for cell in cells]
    rest = layer.V.astype(np.float64)
    for spec, least in (
        ({"shoulder": {"elevation": 21}, "upper_arm": {"flexion": 160, "rotation": -60}}, (0.7, 0.7, 0.8)),
        ({"shoulder": {"elevation": 7}, "upper_arm": {"abduction": 148, "rotation": 45}}, (0.7, 0.6, 0.7)),
        ({"upper_arm": {"abduction": 80}}, (0.85, 0.8, 0.85)),
        ({"scapula": {"elevation": -5}, "upper_arm": {"flexion": -130, "abduction": 8}}, (0.6, 0.55, 0.35)),
    ):
        V = pose.skinned(layer, pose.matrices(sk, spec))
        left = [meshops.volume(V, F) / meshops.volume(rest, F) for F in faces]
        assert (np.array(left) >= least).all(), (spec, np.round(left, 2))


def test_the_chest_stays_closed_under_raised_arms(built):
    layer, sk = built.layers["muscles"], built.skeleton
    rest = layer.V.astype(np.float64)
    upper, lower = (
        np.flatnonzero(layer.cell == next(i.cell for i in built.instances if i.id == f"pectoralis_major_{part}_r"))
        for part in ("clavicular", "sternocostal")
    )
    away, nearest = cKDTree(rest[lower]).query(rest[upper])
    beside = away < 0.0025
    upper, lower = upper[beside], lower[nearest[beside]]
    faces = layer.F[layer.cell[layer.F[:, 0]] == layer.cell[upper[0]]].astype(np.int64)
    for spec in (
        {"shoulder": {"elevation": 21}, "upper_arm": {"flexion": 157, "abduction": -6, "rotation": -6}},
        {"shoulder": {"elevation": 21}, "upper_arm": {"flexion": 11, "abduction": 143, "rotation": 53}},
        {"upper_arm": {"flexion": 160, "abduction": 10, "rotation": -20}},
    ):
        V = pose.skinned(layer, pose.matrices(sk, spec))
        assert np.median(np.linalg.norm(V[upper] - V[lower], axis=1)) < 0.008, spec
        assert meshops.volume(V, faces) > 0.85 * meshops.volume(rest, faces), spec


def test_the_chest_goes_round_the_head_of_the_humerus_to_a_raised_arm(built):
    sk = built.skeleton
    *_, F = rays.joined(built)
    cell = np.concatenate([layer.cell[layer.F[:, 0]] for layer in built.layers.values()])
    bone = np.isin(cell, [i.cell for i in built.instances if i.structure.id == "humerus"])
    for spec in (
        {"shoulder": {"elevation": 21}, "upper_arm": {"flexion": 11, "abduction": 143, "rotation": 53}},
        {"upper_arm": {"abduction": 148, "rotation": 45}},
    ):
        M = pose.matrices(sk, spec)
        P = rays.placed(built, M)
        head = [(M[j] @ np.append(sk.positions[j], 1))[:3] for j in map(sk.index, ("upper_arm_r", "upper_arm_l"))]
        near = (np.linalg.norm(P[F].mean(axis=1)[:, None] - head, axis=2) < 0.04).any(axis=1) & bone
        for elevation in (5, -15):
            seen, _ = rays.first_hits(P, F, rays.looking({"azimuth": 0, "elevation": elevation}), LOOK)
            assert near[seen].sum() / 2 * LOOK**2 < 1.5e-4, (spec, elevation)


def _posed(built, spec):
    *_, F = rays.joined(built)
    name = {i.cell: i.structure.id for i in built.instances}
    cell = np.concatenate([layer.cell[layer.F[:, 0]] for layer in built.layers.values()])
    P = rays.placed(built, pose.matrices(built.skeleton, spec))
    return P, F, np.array([name.get(c, "") for c in cell])


@pytest.mark.parametrize("arm", RAISED)
def test_the_shoulder_blade_stays_on_the_ribs_under_a_raised_arm(built, arm):
    rest, F, name = _posed(built, {})
    P = _posed(built, {"upper_arm": arm})[0]
    ribs, blade = (np.unique(F[name == of]) for of in ("ribs", "scapula"))
    blade = blade[rest[blade, 0] < 0]
    low = blade[np.argsort(rest[blade, 1])[:12]]
    assert cKDTree(P[ribs]).query(P[low].mean(axis=0))[0] < 0.030


@pytest.mark.parametrize("arm", RAISED)
def test_the_trapezius_runs_smooth_over_the_edge_of_latissimus(built, arm):
    P, F, name = _posed(built, {"upper_arm": arm})
    met, _ = rays.first_hits(P, F, rays.looking({"azimuth": 180, "elevation": 0}), LOOK)
    met = np.unique(met)
    (x, y, z), of = P[F[met]].mean(axis=1).T, name[met]
    trapezius, latissimus = np.char.startswith(of, "trapezius"), of == "latissimus_dorsi"
    for middle in np.arange(0.036, 0.1, 0.008):
        column = np.abs(np.abs(x) - middle) < 0.005
        edge = np.quantile(y[column & latissimus], 0.99)
        high = np.arange(edge - 0.06, edge + 0.08, 0.004)
        own = column & (trapezius | latissimus)
        at = [own & (np.abs(y - height) < 0.005) for height in high]
        out = np.array([-z[k].mean() if k.any() else np.nan for k in at])
        rise = out[9:-9] - (out[:-18] + out[18:]) / 2
        assert np.nanmax(rise) < 0.0135, middle


def test_hardly_a_rib_shows_beside_the_blades_lower_corner_in_a_shrug_or_a_hang(built):
    for arm in (raised.SHRUG, raised.HANG):
        assert raised.measure(built, arm)["corner"] < raised.LIMITS["corner"]


def test_the_rhomboids_are_a_sheet_without_a_hole(built):
    layer, cell = built.layers["muscles"], next(i.cell for i in built.instances if i.id == "rhomboids_r")
    corners = np.unique(layer.V, axis=0, return_inverse=True)[1].ravel()
    F = corners[layer.F[layer.cell[layer.F[:, 0]] == cell]]
    edges = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    assert len(np.unique(F)) - len(edges) + len(F) == 2


@pytest.mark.parametrize("arm", [{"abduction": 90}, {"abduction": 119, "horizontal": -28, "rotation": 68}])
def test_no_light_comes_through_beside_a_raised_arm(built, arm):
    P, F, _ = _posed(built, {"upper_arm": arm})
    front = rays.looking({"azimuth": 0, "elevation": 0})
    axes, found = rays.across(front, LOOK), crossings_by_hand(P, F, front, LOOK)
    row, column = found.i, found.j
    first = [int(k.min()) - 1 for k in (row, column)]
    figure = np.zeros([int(k.max()) - low + 2 for k, low in zip((row, column), first)], bool)
    figure[row.astype(int) - first[0], column.astype(int) - first[1]] = True
    light, count = ndimage.label(~figure)
    size = ndimage.sum_labels(~figure, light, range(1, count + 1)) * LOOK**2
    places = np.array(ndimage.center_of_mass(~figure, light, range(1, count + 1))) + first
    arms = [pose.matrices(built.skeleton, {"upper_arm": arm})[k] for k in map(built.skeleton.index, ARMS)]
    joints = [axes[:2] @ (M @ np.append(built.skeleton.positions[built.skeleton.index(name)], 1))[:3]
              for M, name in zip(arms, ARMS)]  # fmt: skip
    near = (np.linalg.norm(places[:, None] - joints, axis=2) * LOOK < 0.14).any(axis=1)
    assert size[near & (light[0, 0] != np.arange(1, count + 1))].sum() < 0.3e-4


def _in_a_hang(built, muscle):
    layer, cell = built.layers["muscles"], next(i.cell for i in built.instances if i.id == f"{muscle}_r")
    own, F = np.flatnonzero(layer.cell == cell), layer.F[layer.cell[layer.F[:, 0]] == cell]
    hang = {"shoulder": {"elevation": 21}, "upper_arm": {"flexion": 157, "abduction": -6, "rotation": -6}}
    rest, matrices = layer.V[own].astype(np.float64), pose.matrices(built.skeleton, hang)
    return rest, pose.skinned(layer, matrices, own), np.searchsorted(own, F)


def test_teres_minor_runs_straight_to_a_raised_arm(built):
    rest, hanging, _ = _in_a_hang(built, "teres_minor")
    place = np.argsort(np.argsort(rest @ np.linalg.svd(rest - rest.mean(axis=0))[2][0])) / len(rest)

    def bent(V):
        first, belly, last = (V[(place >= a) & (place < b)].mean(axis=0) for a, b in ((0, 0.2), (0.4, 0.6), (0.8, 1)))
        return np.linalg.norm(np.cross(belly - first, last - first)) / np.linalg.norm(last - first)

    assert bent(hanging) < bent(rest) + 0.008


def test_serratus_keeps_its_outer_side_out_under_a_raised_blade(built):
    _, hanging, F = _in_a_hang(built, "serratus_anterior")
    _, inside = rays.first_hits(hanging, F, rays.looking({"azimuth": 270, "elevation": 0}), LOOK)
    assert inside.sum() * LOOK**2 < 3e-4


def test_the_first_slip_of_serratus_stays_on_the_ribs_in_a_shrug(built):
    sk, (muscles, bones) = built.skeleton, (built.layers[name] for name in ("muscles", "bones"))
    cell = {i.id: i.cell for i in built.instances}
    slip, ribs = (np.flatnonzero(layer.cell == cell[name])
                  for layer, name in ((muscles, "serratus_anterior_r"), (bones, "ribs_r")))  # fmt: skip
    angle, top = (sk.positions[sk.index(name)] for name in ("blade_angle_r", "blade_top_r"))
    V = muscles.V[slip]
    slip = slip[(V[:, 1] > top[1] - 0.03) & (V[:, 2] > angle[2] + 0.07)]
    assert len(slip) > 10
    matrices = pose.matrices(sk, {"scapula": {"elevation": 10}, "shoulder": {"elevation": 20}})
    went = [pose.skinned(layer, matrices, own) - layer.V[own] for layer, own in ((muscles, slip), (bones, ribs))]
    beneath = cKDTree(bones.V[ribs]).query(muscles.V[slip])[1]
    assert np.linalg.norm(went[0] - went[1][beneath], axis=1).max() < 0.015


def _two_sheets():
    names = ["spine_05", "upper_arm_r", "forearm_r", "upper_arm_l", "forearm_l"]
    sheets = {"wrap": {"under": ["core"], "trunk": True}}
    sk = rig.Skeleton(
        names, [-1, 0, 1, 0, 3], np.zeros((5, 3)), {}, {}, np.arange(5), {"binding": {"laid": {"sheets": sheets}}}
    )
    turns = np.array([pose.quat([0, 0, 1], angle) for angle in (0, 60, 120)])
    drive = forms.Forms([forms.Form.of("arm", sk, ["forearm_r"], turns[:, None], np.eye(3)[:, 1:])])
    stack = np.tile(np.eye(4), (3, 5, 1, 1))
    stack[:, 2, :3, :3] = pose.qmat(turns)
    m = model.Model(sk)
    points, F, _ = muscle()
    for cell, (name, size) in enumerate((("core", 0.9), ("wrap", 1.0))):
        V = points * [size, 1, size]
        part = catalog.Structure(name, cell, "muscles", "paired", "", {})
        m.instances.append(model.Instance(f"{name}_r", part, cell, "r"))
        joints = np.zeros((len(V), 1), np.uint16)
        N, weights = meshops.vertex_normals(V, F), np.ones_like(joints, float)
        m.layers[name] = model.Layer(name, V, N, None, joints, weights, F, np.full(len(V), cell), None)

    for k, layer in enumerate(m.layers.values()):
        layer.shapes = np.zeros((len(layer.V), 2, 6), np.float32)
        scale = (0.15, 0.4)[k]
        layer.shapes[:, k, :3] = layer.V * [scale, 0, scale]
        layer.drive = drive
    return m, stack


def test_the_lying_check_sees_shapes_of_the_muscle_and_what_lies_under_it():
    m, stack = _two_sheets()
    layers = {k: dataclasses.replace(layer, shapes=None, drive=None) for k, layer in m.layers.items()}
    plain = body.Lying(dataclasses.replace(m, layers=layers))(stack)
    assert all(through[0] == apart[0] == 0 for apart, through in plain)
    lying = body.Lying(m)
    rest, through, lifted = lying(stack)
    assert rest == plain[0]
    assert through[1][0] > body.THROUGH_LIMIT
    assert lifted[0][0] > body.LYING_LIMIT
    _, own, under, *_ = lying.muscles[0]
    for part, layer in ((own, m.layers["wrap"]), (under, m.layers["core"])):
        np.testing.assert_allclose(list(part.each(stack)), [pose.skinned(layer, M) for M in stack], atol=1e-12)


@pytest.mark.parametrize("step", [1, 3])
def test_obstacles_and_contact_probes_follow_the_deformed_surface(step):
    m, stack = _two_sheets()
    surface = pose.Body(m, step=step)
    for matrices in stack:
        expected = np.concatenate([pose.skinned(layer, matrices)[::step] for layer in m.layers.values()])
        mask = np.arange(len(expected)) % 3 != 0
        for pick in (mask, np.flatnonzero(mask)[::-1], np.array([], int)):
            np.testing.assert_allclose(surface._subset(pick).posed(matrices), expected[pick], atol=1e-12)


def test_repeated_contact_probes_keep_the_points_below_the_joint_and_update_their_shape():
    m, stack = _two_sheets()
    sk = m.skeleton
    layer = m.layers["wrap"]
    forearm = sk.index("forearm_r")
    layer.joints[:, 0] = forearm
    surface = pose.Body(m, step=3, probes=len(layer.V))

    class Obstacle:
        def query(self, points, distance_upper_bound):
            self.points = points
            return np.full(len(points), np.inf), None

    obstacle = Obstacle()
    for angle, matrices in zip((0, 60, 120), stack):
        q = np.tile(pose.quat([0, 0, 1], 0), (len(sk.names), 1))
        q[forearm] = pose.quat([0, 0, 1], angle)
        assert not surface.touches(q, sk.index("upper_arm_r"), (obstacle, None))
        expected = pose.skinned(layer, matrices)[::3]
        np.testing.assert_allclose(obstacle.points, expected, atol=1e-12)


def test_a_moving_obstacle_follows_the_trial_rotation_even_when_bound_to_the_trunk():
    m, _ = _two_sheets()
    sk = m.skeleton
    trunk, arm = m.layers.values()
    joint, below = sk.index("upper_arm_r"), sk.index("forearm_r")
    arm.joints[:, 0] = below
    arm.V[:] = [0, 0, 0.1]
    arm.shapes[:] = 0
    trunk.V[:] = [0, 0, 0.2]
    trunk.shapes[:] = 0
    trunk.shapes[:, 0, 2] = -0.1
    surface = pose.Body(m)
    q = np.tile(pose.IDENTITY, (len(sk.names), 1))
    obstacle = surface.obstacle(q, [joint])
    for angle, expected in ((0, False), (60, True), (120, False), (60, True)):
        q[below] = pose.quat([0, 0, 1], angle)
        assert surface.touches(q, joint, obstacle) == expected


def test_a_secondary_joint_weight_can_bring_the_obstacle_into_contact():
    m, _ = _two_sheets()
    sk = m.skeleton
    trunk, arm = m.layers.values()
    joint, below = sk.index("upper_arm_r"), sk.index("forearm_r")
    for layer in (trunk, arm):
        layer.shapes = layer.drive = None
    trunk.V[:] = [0.1, 0, 0]
    trunk.joints = np.tile([0, below], (len(trunk.V), 1))
    trunk.weights = np.tile([0.75, 0.25], (len(trunk.V), 1))
    arm.V[:] = [-0.05, 0, 0]
    arm.joints = np.tile([below, 0], (len(arm.V), 1))
    arm.weights = np.tile([1.0, 0.0], (len(arm.V), 1))
    surface = pose.Body(m)
    q = np.tile(pose.IDENTITY, (len(sk.names), 1))
    obstacle = surface.obstacle(q, [joint])
    assert not surface.touches(q, joint, obstacle)
    q[joint] = pose.quat([0, 0, 1], 180)
    assert surface.touches(q, joint, obstacle)


def test_a_joint_sweep_keeps_the_shapes():
    m, stack = _two_sheets()
    faces = body.Faces(m)
    for cell, layer in enumerate(m.layers.values()):
        part = faces.only(faces.cell == cell)
        for M, P in zip(stack, part.surface.each(stack)):
            np.testing.assert_allclose(P, pose.skinned(layer, M), atol=1e-12)


def test_a_volume_extreme_keeps_the_shapes():
    m, stack = _two_sheets()
    for M, (_, _, volume) in zip(stack, body.Faces(m)(stack)):
        for cell, layer in enumerate(m.layers.values()):
            posed = pose.skinned(layer, M)
            expected = meshops.volume(posed, layer.F) / meshops.volume(layer.V, layer.F)
            assert volume[cell] == pytest.approx(expected)


def test_the_check_finds_a_muscle_that_stands_off(built):
    sk = built.skeleton

    def by_height(V):
        return np.where(V[:, 1] > np.quantile(V[:, 1], 0.67), sk.index("upper_arm_r"), sk.index("spine_03"))

    lying = body.Lying(_bound(built, "latissimus_dorsi_r", by_height))
    (share, found), *_ = lying(pose.matrices(sk, {"upper_arm_r": {"abduction": 120}})[None])[0]
    assert found == "latissimus_dorsi_r" and share > 3 * body.LYING_LIMIT


def test_the_check_finds_what_comes_through_a_muscle(built):
    sk, spare = built.skeleton, built.skeleton.index("toes_l")
    lying, still = body.Lying(_bound(built, "latissimus_dorsi_r", lambda V: spare)), pose.matrices(sk, {})[None]
    assert lying(still)[0][1][0] < 0.01 and lying(still)[0][2][0] == 0
    still[0, spare, :3, 3] = 0.0075, 0, 0.013
    _, (share, found), (hole, bare) = lying(still)[0]
    assert found == bare == "latissimus_dorsi_r"
    assert share > 1.5 * body.THROUGH_LIMIT and hole > 20 * body.HOLE_LIMIT


@pytest.mark.parametrize(
    "spec",
    [
        {"spine": {"flexion": [5, 3, -3, -9, -10]}, "scapula": {"protraction": -20, "elevation": -8},
         "upper_arm": {"flexion": 55, "horizontal": 20}},
        {"spine": {"rotation": [3, 4, 6, 18, 14], "flexion": -15}, "scapula_r": {"protraction": 17},
         "upper_arm_r": {"flexion": 65, "horizontal": 35, "rotation": -20},
         "scapula_l": {"protraction": -11, "elevation": -7}, "upper_arm_l": {"flexion": 70, "abduction": -15}},
        {"spine": {"rotation": [3, 4, 6, 17, 12]}, "scapula": {"elevation": -7},
         "upper_arm": {"abduction": 75, "flexion": -40}},
        {"scapula": {"elevation": 20, "protraction": 15}},
    ],
    ids=["arched", "turned across", "turned out", "blades up and forward"],
)  # fmt: skip
def test_no_rib_shows_through_latissimus(built, spec):
    assert body.Lying(built)(pose.matrices(built.skeleton, spec)[None])[0][2][0] <= body.HOLE_LIMIT


@pytest.mark.parametrize(
    "spec",
    [
        {"scapula": {"elevation": -7, "protraction": -8}, "upper_arm": {"flexion": -71, "rotation": -25}},
        {"spine": {"flexion": [5, 6, 7, 7, 7]}, "scapula": {"elevation": -8, "protraction": -8},
         "upper_arm": {"horizontal": -3, "flexion": -86, "abduction": 9, "rotation": -20}},
    ],
    ids=["arms far back", "arms far back, trunk rounded"],
)  # fmt: skip
def test_nothing_shows_through_trapezius(built, spec):
    assert body.Lying(built)(pose.matrices(built.skeleton, spec)[None])[0][2][0] <= body.HOLE_LIMIT


def test_what_shows_apart_of_a_covered_part_counts_as_flecks():
    under, over, peg = (
        box((-0.05, -0.05, 0.004), (0.05, 0.05, 0.006)),
        box((-0.05, -0.05, 0.0), (0.05, 0.0, 0.002)),
        box((0.0, -0.03, -0.004), (0.01, -0.02, 0.005)),
    )
    V, F = meshops.merge([over, under])
    covered = np.arange(len(F)) >= len(over[1])
    assert body.flecks(V, F, covered) == 0
    V, F = meshops.merge([over, under, peg])
    covered = np.arange(len(F)) >= len(over[1])
    assert body.flecks(V, F, covered) == pytest.approx(1e-4, rel=0.25)


def test_the_middle_trapezius_stays_beneath_the_lower_one(built):
    sk = built.skeleton
    motion = pose.Motion(sk, [])
    motion.poses = {}
    clips = [{"name": "rest", "times": [0], "rotations": np.tile(pose.IDENTITY, (1, len(sk.names), 1))}]
    ok, detail = body.check_flecks(built, clips, motion)
    assert ok and " 0 mm2 " in detail
    layer = copy.copy(built.layers["muscles"])
    middle = np.flatnonzero(layer.cell == next(i.cell for i in built.instances if i.id == "trapezius_middle_r"))
    lowest = middle[np.argsort(layer.V[middle, 1])[:12]]
    layer.V = layer.V.copy()
    layer.V[lowest] -= [0, 0, 0.020]
    pushed = dataclasses.replace(built, layers={**built.layers, "muscles": layer})
    ok, detail = body.check_flecks(pushed, clips, motion)
    assert not ok and "trapezius_lower_r" in detail


def test_a_shape_can_push_the_middle_trapezius_through_the_lower_one(built):
    sk, layer = built.skeleton, copy.copy(built.layers["muscles"])
    joint = "forearm_r"
    turns = np.array([pose.IDENTITY, pose.quat(sk.axes[joint]["flexion"], 60)])
    form = forms.Form.of("test", sk, [joint], turns[:, None], np.array([[0.0], [1.0]]))
    layer.drive, layer.shapes = forms.Forms([form]), np.zeros((len(layer.V), 1, 6), np.float32)
    middle = np.flatnonzero(layer.cell == next(i.cell for i in built.instances if i.id == "trapezius_middle_r"))
    layer.shapes[middle[np.argsort(layer.V[middle, 1])[:12]], 0, 2] = -0.012
    shaped = dataclasses.replace(built, layers={**built.layers, "muscles": layer})
    motion = pose.Motion(sk, [])
    motion.poses = {}
    q = np.tile(pose.IDENTITY, (1, len(sk.names), 1))
    clip = {"name": "turn", "times": [0], "rotations": q}
    assert body.check_flecks(shaped, [clip], motion)[0]
    q[0, sk.index(joint)] = turns[1]
    ok, detail = body.check_flecks(shaped, [clip], motion)
    assert not ok and "trapezius_lower_r" in detail
