"""Broad muscles laid over what is beneath them (pipeline/laid.py), and the check that none stands off it."""

import copy
import dataclasses

import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial import cKDTree

from pipeline import laid, meshops, native, pose, rays, rig
from pipeline.checks import body
from pipeline.paths import BODIES, build_of

from .shapes import box
from .test_shade import _fine

RADIUS, THICK, OUT = 0.10, 0.006, 0.0015  # a round trunk, and a flat muscle 1.5 mm off it
BEGIN, END = 0.65 * np.pi, 1.05 * np.pi  # the angles round the trunk between which it lies
LOOK = 0.003  # metres between the looks at the built model
ARMS = "upper_arm_r", "upper_arm_l"
RAISED = {"flexion": 175}, {"flexion": 150, "rotation": 30}, {"abduction": 150, "rotation": 45}


def skeleton():
    """A trunk and an arm at its side, and a joint between the two that turns half as far."""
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
    """A sheet round a fifth of the trunk, on its right side."""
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
    """The arm at its end swings round the trunk: with weights that run evenly from one end to the other, points between
    go straight through; laid, they go round with it."""
    sk, (V, F, share) = skeleton(), muscle()
    W = np.stack([1 - share, share, 0 * share], axis=1)

    def bar(angle):
        """A bone across the muscle at an angle round the trunk."""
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
    assert np.allclose(out[(share < 0.02) | (share > 0.98)], W[(share < 0.02) | (share > 0.98)])  # its ends are held

    def off(weights):
        return np.stack([np.linalg.norm(laid.posed(V, weights, m)[: 21 * 7, [0, 2]], axis=1) for m in M]) - RADIUS

    def sunk(weights):
        return np.maximum(-off(weights), 0).mean(axis=1)

    assert sunk(W)[1] > 0.006  # as given it cuts through the trunk, 12 mm deep in the middle
    # three joints cannot take it all the way round, but it lies as near to that as they let it
    assert (sunk(out)[1:] < 0.35 * sunk(W)[1:]).all() and off(out).max() < 0.004


def test_a_sheet_that_goes_round_a_joint_begins_turned_along_with_it():
    """From the trunk, where it lies on it, to its end on the arm, by the joint between the two."""
    V, _, share = muscle()
    W = np.stack([1 - share, share, 0 * share], axis=1)
    there = share > 0.95
    lies = V[share < 0.35]
    out = laid.turned(V, W, lies, there, ([0], [1]), [2])
    assert np.allclose(out.sum(axis=1), 1) and np.array_equal(out[there], W[there])
    assert np.allclose(out[share < 0.3], [1, 0, 0])  # nothing of the arm where it lies on the trunk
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
    # twice as tall, then half as thick as well, then turned inside out
    turned = np.concatenate([V[n:], V[:n]])
    thick = sheet.thickness(np.stack([longer, half * [1, 2, 1], turned], axis=1))[0][middle] / sheet.thick[middle]
    assert np.allclose(thick, [2, 1, -1], atol=0.06)


@pytest.mark.skipif(laid._in_c() is None, reason="needs a C compiler")
def test_the_forces_worked_out_in_c_are_those_of_numpy(monkeypatch):
    under, M = [(*trunk(), np.ones((len(trunk()[0]), 1)))], np.tile(np.eye(4), (5, 1, 1, 1))

    costs = {"contact": laid.CONTACT, "volume": laid.VOLUME, "fair": laid.FAIR}

    def pulled():
        sheet = laid.Sheet([muscle()[:2]])
        beneath = laid.Beneath(under, M, sheet.V.min(axis=0) - 0.03, sheet.V.max(axis=0) + 0.03, 0.008, True)
        fit = laid.Fit(sheet, beneath, M, np.ones((len(sheet.V), 1)), [0], np.zeros(len(sheet.V), bool), **costs)
        x = sheet.V[:, None] + np.random.default_rng(0).normal(scale=0.01, size=(len(sheet.V), 5, 3))
        x[:2] += 1  # beyond the lattice
        return fit._pulled(x, slice(0, 5))

    fast = pulled()
    monkeypatch.setattr(native, "compiled", lambda *_: None)
    assert np.array_equal(fast, pulled()) and np.abs(fast).min(axis=(0, 1)).all()


@pytest.fixture(scope="module", params=BODIES)
def built(request):
    import pickle

    stored = build_of(request.param) / "model.pkl"
    if not stored.exists():
        pytest.skip("build the model first")
    return pickle.loads(stored.read_bytes())


def test_no_broad_muscle_stands_off_the_body_like_a_wing_or_lets_the_ribs_through(built):
    """Strung in straight lines latissimus had up to 5.4 % of its inner side 18 mm off with most of the arms so; with
    sinking in at a hundredth of its cost, a fifth to a quarter of the looks at it in a hang met ribs."""
    lying, sk = body.Lying(built), built.skeleton
    assert {name for name, *_ in lying.muscles} == {
        f"{name}_{side}" for name in ("latissimus_dorsi", "trapezius", "pectoralis_major", "deltoid") for side in "rl"
    }
    arms = [{"abduction": 80}, {"abduction": 120, "rotation": 30}, {"abduction": 150, "rotation": 40}, {"flexion": 160},
            {"abduction": 90, "horizontal": 60}]  # fmt: skip
    specs = [{"upper_arm": arm} for arm in arms]
    specs.append({"upper_arm": {"flexion": 160, "rotation": -60}, "shoulder": {"elevation": 21}})
    stack = np.array([pose.matrices(sk, spec) for spec in specs])
    for spec, ((share, name), (through, other)) in zip(specs, lying(stack)):
        assert share <= body.LYING_LIMIT, (spec, name, round(share, 3))
        assert through <= body.THROUGH_LIMIT, (spec, other, round(through, 3))


def test_the_deltoid_keeps_its_bulk_all_round_the_shoulder(built):
    """Its parts, front to back, by their volume at rest. Held to their thickness alone they had 0.56, 0.53 and 0.84
    left in a hang, 0.63, 0.39 and 0.59 with the arms spread overhead, and of the back 0.11 with the arm far behind."""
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
        V = pose.skin(rest, layer.joints, layer.weights, pose.matrices(sk, spec))
        left = [meshops.volume(V, F) / meshops.volume(rest, F) for F in faces]
        assert (np.array(left) >= least).all(), (spec, np.round(left, 2))


def test_the_chest_stays_closed_under_raised_arms(built):
    """Points of the pectoral's clavicular and sternal heads that touch at rest. Each strung by itself they came 28 mm
    apart in a hang, with ribs bare between them, and of the clavicular head 0.46 was left."""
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
        V = pose.skin(rest, layer.joints, layer.weights, pose.matrices(sk, spec))
        assert np.median(np.linalg.norm(V[upper] - V[lower], axis=1)) < 0.008, spec
        assert meshops.volume(V, faces) > 0.85 * meshops.volume(rest, faces), spec


def test_the_chest_goes_round_the_head_of_the_humerus_to_a_raised_arm(built):
    """Seen from the front and a little from below. As it was strung it ran through it: in a wide hang 7 cm2 of the bone
    lay bare before the armpit, and beside the deltoid the chest left a gap."""
    sk = built.skeleton
    V, joints, weights, F = rays.joined(built)
    cell = np.concatenate([layer.cell[layer.F[:, 0]] for layer in built.layers.values()])
    bone = np.isin(cell, [i.cell for i in built.instances if i.structure.id == "humerus"])
    for spec in (
        {"shoulder": {"elevation": 21}, "upper_arm": {"flexion": 11, "abduction": 143, "rotation": 53}},
        {"upper_arm": {"abduction": 148, "rotation": 45}},
    ):
        M = pose.matrices(sk, spec)
        P = pose.skin(V, joints, weights, M)
        head = [(M[j] @ np.append(sk.positions[j], 1))[:3] for j in map(sk.index, ("upper_arm_r", "upper_arm_l"))]
        near = (np.linalg.norm(P[F].mean(axis=1)[:, None] - head, axis=2) < 0.04).any(axis=1) & bone
        for elevation in (5, -15):
            seen, _ = rays.first_hits(P, F, rays.looking({"azimuth": 0, "elevation": elevation}), LOOK)
            assert near[seen].sum() / 2 * LOOK**2 < 1.5e-4, (spec, elevation)


def _posed(built, spec):
    """The points of all layers in a pose, their faces, and the structure of every face."""
    V, joints, weights, F = rays.joined(built)
    name = {i.cell: i.structure.id for i in built.instances}
    cell = np.concatenate([layer.cell[layer.F[:, 0]] for layer in built.layers.values()])
    P = pose.skin(V, joints, weights, pose.matrices(built.skeleton, spec))
    return P, F, np.array([name.get(c, "") for c in cell])


@pytest.mark.parametrize("arm", RAISED)
def test_the_shoulder_blade_stays_on_the_ribs_under_a_raised_arm(built, arm):
    """Its lower angle, by the nearest rib. Turned right as bone pins found it in others it stood 38 mm off, and the
    muscles on it pushed latissimus out: with the arms up the trunk was 4 cm broader."""
    rest, F, name = _posed(built, {})
    P = _posed(built, {"upper_arm": arm})[0]
    ribs, blade = (np.unique(F[name == of]) for of in ("ribs", "scapula"))
    blade = blade[rest[blade, 0] < 0]
    low = blade[np.argsort(rest[blade, 1])[:12]]
    assert cKDTree(P[ribs]).query(P[low].mean(axis=0))[0] < 0.030


@pytest.mark.parametrize("arm", RAISED)
def test_the_trapezius_runs_smooth_over_the_edge_of_latissimus(built, arm):
    """How far it rises, seen from behind, over the middle between what lies 36 mm above and below. Laid on latissimus
    with all its thickness it rose by 16 mm in a wave, at rest by 10."""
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
        assert np.nanmax(rise) < 0.0125, middle


def test_the_rhomboids_are_a_sheet_without_a_hole(built):
    """The trapezius over them took their place where the source lets the two overlap: a tunnel and a notch."""
    layer, cell = built.layers["muscles"], next(i.cell for i in built.instances if i.id == "rhomboids_r")
    corners = np.unique(layer.V, axis=0, return_inverse=True)[1].ravel()
    F = corners[layer.F[layer.cell[layer.F[:, 0]] == cell]]
    edges = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    assert len(np.unique(F)) - len(edges) + len(F) == 2


@pytest.mark.parametrize("arm", [{"abduction": 90}, {"abduction": 119, "horizontal": -28, "rotation": 68}])
def test_no_light_comes_through_beside_a_raised_arm(built, arm):
    """From the front, under either shoulder. Beside teres major 1.8 cm2 of what lies behind the figure showed, as
    latissimus ran from the arm to the ribs in a line of its own."""
    P, F, _ = _posed(built, {"upper_arm": arm})
    axes = rays.across(rays.looking({"azimuth": 0, "elevation": 0}), LOOK)
    row, column, *_ = rays._laid(axes @ rays._corners(P, F), None, 0)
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
    """The right one of a muscle by itself: its points at rest and in a hang, and its faces."""
    layer, cell = built.layers["muscles"], next(i.cell for i in built.instances if i.id == f"{muscle}_r")
    own, F = np.flatnonzero(layer.cell == cell), layer.F[layer.cell[layer.F[:, 0]] == cell]
    hang = {"shoulder": {"elevation": 21}, "upper_arm": {"flexion": 157, "abduction": -6, "rotation": -6}}
    rest, matrices = layer.V[own].astype(np.float64), pose.matrices(built.skeleton, hang)
    return rest, pose.skin(rest, layer.joints[own], layer.weights[own], matrices), np.searchsorted(own, F)


def test_teres_minor_runs_straight_to_a_raised_arm(built):
    """Handed over by its distance from the joint, its belly swung out before it in a hang, through latissimus."""
    rest, hanging, _ = _in_a_hang(built, "teres_minor")
    place = np.argsort(np.argsort(rest @ np.linalg.svd(rest - rest.mean(axis=0))[2][0])) / len(rest)

    def bent(V):
        """Metres from the middle of its belly to the line between the middles of its ends."""
        first, belly, last = (V[(place >= a) & (place < b)].mean(axis=0) for a, b in ((0, 0.2), (0.4, 0.6), (0.8, 1)))
        return np.linalg.norm(np.cross(belly - first, last - first)) / np.linalg.norm(last - first)

    assert bent(hanging) < bent(rest) + 0.008


def test_serratus_keeps_its_outer_side_out_under_a_raised_blade(built):
    """Strung, it crossed itself under the lower angle: seen from the side 27 cm2 of it faced inwards in a hang."""
    _, hanging, F = _in_a_hang(built, "serratus_anterior")
    _, inside = rays.first_hits(hanging, F, rays.looking({"azimuth": 270, "elevation": 0}), LOOK)
    assert inside.sum() * LOOK**2 < 3e-4


def test_the_first_slip_of_serratus_stays_on_the_ribs_in_a_shrug(built):
    """Held by nothing at the ribs it went up with the blade, 5 cm, and came out above the collarbone."""
    sk, (muscles, bones) = built.skeleton, (built.layers[name] for name in ("muscles", "bones"))
    cell = {i.id: i.cell for i in built.instances}
    slip, ribs = (np.flatnonzero(layer.cell == cell[name])
                  for layer, name in ((muscles, "serratus_anterior_r"), (bones, "ribs_r")))  # fmt: skip
    angle, top = (sk.positions[sk.index(name)] for name in ("blade_angle_r", "blade_top_r"))
    V = muscles.V[slip]
    slip = slip[(V[:, 1] > top[1] - 0.03) & (V[:, 2] > angle[2] + 0.07)]
    assert len(slip) > 10
    matrices = pose.matrices(sk, {"scapula": {"elevation": 10}, "shoulder": {"elevation": 20}})
    went = [pose.skin(layer.V[own].astype(np.float64), layer.joints[own], layer.weights[own], matrices) - layer.V[own]
            for layer, own in ((muscles, slip), (bones, ribs))]  # fmt: skip
    beneath = cKDTree(bones.V[ribs]).query(muscles.V[slip])[1]
    assert np.linalg.norm(went[0] - went[1][beneath], axis=1).max() < 0.015


def test_the_check_finds_a_muscle_that_stands_off(built):
    """Points of latissimus that follow the arm alone fly off with it."""
    lying, sk = body.Lying(built), built.skeleton
    k = next(k for k, (name, *_) in enumerate(lying.muscles) if name == "latissimus_dorsi_r")
    name, own, *rest = lying.muscles[k]
    joints = np.full((len(own.V), 1), sk.index("spine_03"), np.uint16)
    joints[own.V[:, 1] > np.quantile(own.V[:, 1], 0.67)] = sk.index("upper_arm_r")
    lying.muscles[k] = name, pose.Skinned(sk, own.V, joints, np.ones((len(own.V), 1))), *rest
    (share, found), _ = lying(pose.matrices(sk, {"upper_arm_r": {"abduction": 120}})[None])[0]
    assert found == "latissimus_dorsi_r" and share > 3 * body.LYING_LIMIT


def test_the_check_finds_what_comes_through_a_muscle(built):
    """Latissimus drawn 15 mm in towards the spine: ribs and flank lie before it."""
    lying, sk = body.Lying(built), built.skeleton
    k = next(k for k, (name, *_) in enumerate(lying.muscles) if name == "latissimus_dorsi_r")
    name, own, *rest = lying.muscles[k]
    inward = own.V * [-1, 0, -1]
    inward /= np.linalg.norm(inward, axis=1, keepdims=True)
    still = pose.matrices(sk, {})[None]
    assert lying(still)[0][1][0] < 0.01  # as it is nothing comes through at rest
    lying.muscles[k] = name, pose.Skinned(sk, own.V + 0.015 * inward, own.joints, own.weights), *rest
    _, (share, found) = lying(still)[0]
    assert found == "latissimus_dorsi_r" and share > 1.5 * body.THROUGH_LIMIT


def test_what_shows_apart_of_a_covered_part_counts_as_flecks():
    """A plate lies over the lower half of another, seen from behind; a peg of the covered one goes through it."""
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
    """The parts shared their cells by depth once: 65 to 100 mm2 of the middle one showed in the lower, at rest too."""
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
    layer.V[lowest] -= [0, 0, 0.012]
    pushed = dataclasses.replace(built, layers={**built.layers, "muscles": layer})
    ok, detail = body.check_flecks(pushed, clips, motion)
    assert not ok and "trapezius_lower_r" in detail
