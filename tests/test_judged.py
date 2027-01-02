from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial import cKDTree

from pipeline import anchors, judged, native, pose, props, rays, shapes, space, trace
from pipeline.checks import body, holds

from .shapes import _muscles, box, chain_skeleton, crossings_by_hand, sphere
from .test_space import pickled
from .test_verify import armed_trunk


def _postures(skeleton, count, most, seed=5):
    rng = np.random.default_rng(seed)
    turns = rng.normal(size=(count, len(skeleton.names), 3))
    turns *= np.radians(rng.uniform(0, most, turns.shape[:2]))[..., None] / np.linalg.norm(turns, axis=2, keepdims=True)
    half = np.linalg.norm(turns, axis=2, keepdims=True) / 2
    q = np.concatenate([turns * np.sinc(half / np.pi) / 2, np.cos(half)], axis=2)
    return pose.skin_matrices(skeleton, pose.world_matrices(skeleton, q))


def _limp(size=(0.09, 16, 24)):
    skeleton, rng = chain_skeleton(4, 0.15), np.random.default_rng(0)
    V, F = sphere(*size)
    V = np.concatenate([V * (1, 1.4, 0.8) + (0, 0.15 * j, 0.05 * (j % 2)) for j in range(4)])
    F = np.concatenate([F + j * (len(V) // 4) for j in range(4)])
    F = F[rng.random(len(F)) > 0.02]
    F[::97] = F[::97, ::-1]
    m = _muscles(skeleton, V, F, V, np.arange(len(V)) * 4 // len(V))
    layer, near = m.layers["muscles"], np.clip(V[:, 1] / 0.15, 0, 2.999)
    blended = rng.random(len(V)) < 0.8
    layer.joints[blended, 0], layer.joints[blended, 1] = near[blended], near[blended] + 1
    layer.weights[blended, 1] = share = (near % 1)[blended] * (rng.random(blended.sum()) < 0.9)
    layer.weights[blended, 0] = 1 - share
    layer.cell[:] = 128 + 2 * (np.arange(len(V)) * 4 // len(V))
    return m


def _of_wide_faces():
    return _limp((0.6, 6, 8))


def _built():
    return space.load()[0]


BODIES = [(_limp, 12, 90), pytest.param(_built, 3, 35, marks=pickled)]
SEEN = [*BODIES, (_of_wide_faces, 2, 90)]


@pytest.mark.parametrize("made, count, most", SEEN)
def test_the_rays_that_meet_a_back_first_are_those_of_a_search_through_every_face(made, count, most):
    surface = pose.Surface(m := made())
    stack = _postures(m.skeleton, count, most)
    found = judged.Figure(surface).seen_through(stack)
    assert found.tolist() == [list(rays.see_through(P, surface.faces, fronts=False)[:2]) for P in surface.each(stack)]
    assert (found[:, 0] > 0).any() and (found[:, 1] > 1000).all()


@pytest.mark.parametrize("made, count, most", SEEN)
def test_the_finer_count_meets_the_same_backs_as_the_first_one_on_the_same_rays(made, count, most, monkeypatch):
    surface = pose.Surface(m := made())
    figure, stack, found = judged.Figure(surface), _postures(m.skeleton, count, most), []
    monkeypatch.setattr(rays, "STEP", rays.FINE_STEP)
    for doubt in (1, -1):
        monkeypatch.setattr(rays, "DOUBT", doubt)
        found.append(figure.seen_through(stack))
    assert found[0].tolist() == found[1].tolist() and (found[0] > 0).any(axis=0).all()


def _enclosed(V, F, cell):
    a, b, c = (V[F[:, k]] for k in range(3))
    count = np.maximum(np.bincount(cell), 1)
    middle = np.stack([np.bincount(cell, axis) / 3 / count for axis in (a + b + c).T], axis=1)[cell]
    return np.bincount(cell, np.einsum("ij,ij->i", a - middle, np.cross(b - middle, c - middle)))


def _by_hand(V, F, joints, at_rest, matrices):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    ratio = np.linalg.norm(n, axis=1) / np.linalg.norm(at_rest, axis=1)
    low, high = body.STRETCH_LIMIT
    turned = np.einsum("nij,nj->ni", matrices[joints, :3, :3], at_rest)
    return (ratio < low) | (ratio > high), np.einsum("ij,ij->i", turned, n) < 0


@pytest.mark.parametrize("made, count, most", BODIES)
def test_faces_are_stretched_flipped_and_enclose_what_they_do_one_by_one(made, count, most):
    faces = body.Faces(m := made())
    V, F, stack = faces.surface.V, faces.F, _postures(m.skeleton, count, most)
    at_rest, joints = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), faces.surface.joints[F[:, 0], 0]
    cells, enclosed, seen = np.unique(faces.cell), _enclosed(V, F, faces.cell)[np.unique(faces.cell)], 0
    for matrices, P, shares in zip(stack, faces.surface.each(stack), faces.folds.shares(stack)):
        distorted, flipped, volume = faces.judged(matrices)
        for found, own in zip((distorted, flipped), _by_hand(P, F, joints, at_rest, matrices)):
            assert np.array_equal(found, own & faces.counted)
        by_hand = _enclosed(P, F, faces.cell)[cells] / enclosed
        np.testing.assert_allclose([volume[c] for c in cells], by_hand, rtol=1e-9)
        kinds = [distorted.sum() / faces.counted.sum(), flipped.sum() / faces.counted.sum()]
        assert shares[:2].tolist() == kinds and min(volume.values()) == shares[3] and max(volume.values()) == shares[5]
        assert volume[int(shares[2])] == pytest.approx(shares[3]) and volume[int(shares[4])] == pytest.approx(shares[5])
        seen += np.array([kind.sum() for kind in (distorted, flipped)])
    assert seen.all()


def _touching():
    m = _spheres()[0]
    m.layers["muscles"].V *= np.float32(0.4)
    return m


def _crossing_by_hand(P, F, a, b):
    between, across = P[b] - P[a], np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    normals = sum(np.stack([np.bincount(F[:, k], axis, len(P)) for axis in across.T], axis=1) for k in range(3))[a]
    gap = np.einsum("ij,ij->i", between, normals / np.linalg.norm(normals, axis=1, keepdims=True))
    return (gap < -body.CROSSING) & (np.linalg.norm(between, axis=1) < body.FACING)


@pytest.mark.parametrize("made, count, most", [(_touching, 12, 25), pytest.param(_built, 3, 35, marks=pickled)])
def test_points_cross_that_have_come_behind_the_face_of_their_neighbour(made, count, most):
    contacts = body.Contacts(m := made())
    surface, seen = contacts.surface, 0
    stack = _postures(m.skeleton, count, most)
    for matrices, P, share in zip(stack, surface.each(stack), contacts.judged.shares(stack), strict=True):
        by_hand = _crossing_by_hand(P, surface.faces, contacts.a, contacts.b)
        assert np.array_equal(contacts.judged.crossing(matrices), by_hand) and share == by_hand.mean()
        seen += by_hand.sum()
    assert seen > 20 and len(contacts.a) > 200


def _depths_by_hand(limbs, matrices):
    s = limbs.surface
    M = np.einsum("nk,nkij->nij", s.weights, matrices[s.joints])
    P = np.einsum("nij,nj->ni", M[:, :3, :3], s.V) + M[:, :3, 3]
    distance, nearest = cKDTree(P[limbs.trunk]).query(P[limbs.points], distance_upper_bound=limbs.reach)
    near, depth = np.isfinite(distance), np.zeros(len(limbs.points))
    T = M[limbs.trunk[nearest[near]]]
    back = np.linalg.solve(T[:, :3, :3], (P[limbs.points[near]] - T[:, :3, 3])[..., None])[..., 0]
    off = np.linalg.norm(back - s.V[limbs.trunk[nearest[near]]], axis=1)
    field = ndimage.map_coordinates(limbs.depth_field, (limbs.grid.index(back) - limbs.corner).T, order=1, cval=0.0)
    depth[near] = np.where(np.abs(off / distance[near] - 1) < body.TURNED, field, 0)
    return depth


def _armed():
    m = armed_trunk()
    layer = m.layers["muscles"]
    share = np.random.default_rng(0).uniform(0, 0.2, (len(layer.V), 2))
    layer.joints[:, 1:3] = 0, 1
    layer.weights[:, 1:3], layer.weights[:, 0] = share, 1 - share.sum(axis=1)
    return (m,)


@pytest.mark.parametrize("made, count, most", [(_armed, 20, 40), pytest.param(space.load, 4, 35, marks=pickled)])
def test_limbs_lie_as_deep_in_the_trunk_as_the_nearest_of_all_its_points_says(made, count, most):
    limbs, deep = body.Limbs(*made()), 0
    stack = _postures(limbs.skeleton, count, most)
    for matrices, depths, found in zip(stack, limbs(stack), limbs.judged.deepest(stack)):
        np.testing.assert_allclose(depths, _depths_by_hand(limbs, matrices), rtol=0, atol=1e-12)
        for own, k, depth in zip(limbs.parts.values(), found[::2].astype(int), found[1::2]):
            assert depth == depths[own].max(initial=0) and (depth == 0 or own[k] and depths[k] > depth - 1e-8)
        deep += (depths > 0.01).sum()
    assert deep > 100


BAR = props.Prop("bar", "cylinder", (0.0, 0.2, 0.0), axis="x", radius=0.02, length=0.5)
HOOP = props.Prop("hoop", "ring", (0.0, 0.6, 0.0), strap=0.3, radius=0.1, tube=0.014)
SHAPES = [
    None,
    BAR,
    HOOP,
    props.Prop("bent", "cylinder", (0.0, 0.3, 0.02), axis="z", radius=0.03, length=0.4, bend=0.1),
    props.Prop("block", "box", (0.1, 0.1, 0.0), size=(0.2, 0.3, 0.1)),
    HOOP.held(np.array([0.05, 0.3, 0.1]), np.array([0.1, 0.2, 1.0]), np.array([1.0, 0.1, 0.0]), 12.0),
]


@pytest.mark.parametrize("made, count, most", BODIES)
def test_the_depth_in_a_prop_the_gap_to_it_and_the_lowest_point_are_those_of_all_points(made, count, most):
    figure, rng = judged.Figure(pose.Surface(m := made())), np.random.default_rng(4)
    V, stack = figure.surface.V, _postures(m.skeleton, count, most)
    stack[:, :, 1, 3] -= np.quantile(V[:, 1], 0.4) - 0.1
    first = next(iter(figure.surface.each(stack)))
    middles = [V[shapes.distances(shape, first).argmin()] for shape in SHAPES[-3:]]
    masks = [np.linalg.norm(V - middle, axis=1) < reach for middle, reach in zip(middles, (0.05, 0.1, 0.2))]
    regions = [judged.Region(figure, mask) for mask in masks]
    each, n = np.arange(count), len(SHAPES)
    shown = np.stack([np.repeat(each, n), np.tile(np.arange(n), count)], axis=1)
    soft = np.array([(k, region) for k in range(count * n) for region in range(k % 3)])
    gaps = np.stack([np.repeat(np.arange(count * n), 3), np.tile(np.arange(3), count * n)], axis=1)
    rests, ways = np.stack([np.repeat(each, 3), np.tile(np.arange(3), count)], axis=1), rng.normal(size=(3 * count, 3))
    table = np.array([shapes.numbers(shape) for shape in SHAPES])
    deep, away, low = judged.pressed(figure, regions, stack, table, shown, soft, gaps, rests, ways)
    away, low, ways = away.reshape(count, n, 3), low.reshape(count, 3, 3), ways.reshape(count, 3, 3)
    for f, P in enumerate(figure.surface.each(stack)):
        for k, shape in enumerate(SHAPES):
            off = shapes.distances(shape, P)
            own = np.any([np.zeros(len(P), bool), *masks[: (f * n + k) % 3]], axis=0)
            by_hand = [-off[~own].min(initial=0), -off[own].min(initial=0)]
            np.testing.assert_allclose(deep[f * n + k], by_hand, rtol=0, atol=1e-12)
            np.testing.assert_allclose(away[f, k], [off[mask].min() for mask in masks], rtol=0, atol=1e-12)
        for mask, way, found in zip(masks, ways[f], low[f]):
            assert found @ way == pytest.approx((P[mask] @ way).min(), abs=1e-12)
            assert np.abs(P[mask] - found).max(axis=1).min() < 1e-12
    assert (deep > 0).any(axis=0).all()


def _from_faces(x, A, B, C):
    def from_edges(a, b):
        way = b - a
        share = np.clip(np.einsum("ij,ij->i", x - a, way) / np.maximum(np.einsum("ij,ij->i", way, way), 1e-30), 0, 1)
        return np.linalg.norm(x - a - share[:, None] * way, axis=1)

    normal = np.cross(B - A, C - A)
    size = np.maximum(np.einsum("ij,ij->i", normal, normal), 1e-30)
    v = np.einsum("ij,ij->i", np.cross(x - A, C - A), normal) / size
    w = np.einsum("ij,ij->i", np.cross(B - A, x - A), normal) / size
    over = (v >= 0) & (w >= 0) & (v + w <= 1)
    plane = np.abs(np.einsum("ij,ij->i", x - A, normal)) / np.sqrt(size)
    return np.where(over, plane, np.minimum(np.minimum(from_edges(A, B), from_edges(B, C)), from_edges(C, A))).min()


def _crossings(start, end, V, F):
    start, d = start + (1.234e-7, 2.345e-7, 3.456e-7), end - start
    a = V[F[:, 0]]
    e1, e2 = V[F[:, 1]] - a, V[F[:, 2]] - a
    h = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = start - a
    u = np.einsum("ij,ij->i", s, h) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    return np.sort(t[ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)])


def _cored(P, F, cores, own):
    deepest = [(0.0, 0), (0.0, 0)]

    def met(a, b):
        return _crossings(a, b, P, F)

    for points, radius in cores:
        inside = len(met(points[0], points[0] + [0.0, 9.0, 0.0])) % 2 == 1
        for a, b in zip(points, points[1:]):
            cuts = [0.0, *met(a, b), 1.0]
            for k, (low, high) in enumerate(zip(cuts, cuts[1:])):
                if (k % 2 == 0) != inside:
                    continue
                many = max(2, int(np.ceil((high - low) * np.linalg.norm(b - a) / 0.002)) + 1)
                shares = np.linspace(low, high, many)
                offs = [_from_faces(a + share * (b - a), *P[F].transpose(1, 0, 2)) for share in shares]
                at = int(np.argmax(offs))
                shares = [*shares, *np.linspace(shares[max(at - 1, 0)], shares[min(at + 1, many - 1)], 21)]
                for share in shares:
                    x = a + share * (b - a)
                    metres = radius + _from_faces(x, *P[F].transpose(1, 0, 2))
                    point = int(np.argmin(np.linalg.norm(P - x, axis=1)))
                    deepest[int(own[point])] = max(deepest[int(own[point])], (metres, -point))
            inside ^= len(cuts) % 2 == 1
    return deepest


def _closed():
    skeleton = chain_skeleton(4, 0.15)
    V, F = sphere(0.09, 14, 20)
    V = np.concatenate([V * (1, 1.4, 0.8) + (0, 0.15 * j, 0.0) for j in range(4)])
    F = np.concatenate([F + j * (len(V) // 4) for j in range(4)])[:, ::-1]
    return skeleton, V, _muscles(skeleton, V, F, V, np.arange(len(V)) * 4 // len(V))


def test_a_band_goes_as_deep_into_a_closed_body_as_a_search_through_all_its_faces_and_points_says():
    skeleton, _, m = _closed()
    figure, stack, rng, end = judged.Figure(pose.Surface(m)), _postures(skeleton, 8, 40), np.random.default_rng(3), 0.02
    frames, lines = np.repeat(np.arange(8), 6), rng.uniform((-0.2, -0.2, -0.2), (0.2, 0.6, 0.2), (48, 2, 3))
    found, posed = judged.threaded(figure, stack, frames, lines, end), list(figure.surface.each(stack))
    for deep, frame, (a, b) in zip(found, frames, lines):
        cuts, long = _crossings(a, b, posed[frame], np.asarray(figure.surface.faces)), np.linalg.norm(b - a)
        shares = np.linspace(0, 1, max(2, int(np.ceil(long / 0.005)) + 1))
        within = (np.searchsorted(cuts, shares, side="right") % 2 == 1) & (shares * long <= long - end)
        offs = cKDTree(posed[frame]).query(a + shares[within, None] * (b - a))[0]
        np.testing.assert_allclose(deep, offs.max(initial=0), rtol=0, atol=1e-12)
    assert (found > 0.02).any() and (found == 0).any()


def test_a_band_through_the_body_is_refused_and_one_beside_it_is_not():
    skeleton, _, m = _closed()
    figure, q = judged.Figure(pose.Surface(m)), np.tile([0.0, 0.0, 0.0, 1.0], (len(skeleton.names), 1))
    band = props.Prop("band", "band", (0.0, 0.15, -0.5), anchor="end", length=0.3, longest=2.0, radius=0.006)
    poses = [("still", q, np.zeros(3), "tied", None)]
    for end, through in (((0.0, 0.15, 0.5), True), ((0.5, 0.15, -0.5), False)):
        named, values = {"end": SimpleNamespace(point=lambda world, end=end: np.array(end))}, {}
        passed, said = holds.check_bands(m, named, {"tied": {"band": band}}, poses, [], figure, values)
        assert passed != through and ("through the body" in said) == through
        assert (values["still"]["band_body"] > holds.BAND_LIMITS["sunk"]) == through


def test_a_band_is_measured_against_a_ring_where_the_hand_holds_it():
    skeleton, _, m = _closed()
    figure, q = judged.Figure(pose.Surface(m)), np.tile([0.0, 0.0, 0.0, 1.0], (len(skeleton.names), 1))
    ring = props.Prop("ring", "ring", (1.0, 1.0, 0.0), strap=0.4, radius=0.1, tube=0.014)
    grip = ring.grip((0.2, 0.0), 20)
    way = {"joint": 0, "along": (0.0, 0.0, 1.0), "back": (1.0, 0.0, 0.0)}
    hand = anchors.Anchor("palm_r", offset=tuple(grip), **way)
    far = anchors.Anchor("false_grip_r", offset=tuple(grip + [0.0, 0.0, 5.0]), **way)
    target = {"kind": "point", "prop": "ring", "point": grip.tolist(), "tilt": 20}
    hold, elsewhere = {"palm_r": target}, {"false_grip_r": target}
    held = ring.held(grip, hand.along, hand.back, 20).centre - [0.0, 0.1, 0.0]
    clip = np.stack([q, q]), np.zeros((2, 3)), [{"time": 0.0, "hold": hold}], "both", False
    for at, met in ((held, True), (np.array([1.0, 1 - 0.4 - 0.2, 0.0]), False)):
        band = props.Prop(
            "band", "band", tuple(at - [0.0, 0.0, 0.3]), anchor="end", length=0.3, longest=2, radius=0.006
        )
        end = SimpleNamespace(point=lambda world, at=at: at + [0.0, 0.0, 0.3])
        named, values = {"palm_r": hand, "false_grip_r": far, "end": end}, {}
        poses = [(name, q, np.zeros(3), "both", by) for name, by in (("still", hold), ("by the other", elsewhere))]
        setups = {"both": {"ring": ring, "band": band}}
        passed, said = holds.check_bands(m, named, setups, poses, [("moving", *clip)], figure, values)
        assert passed != met and ("through the ring" in said or "through ring" in said) == met, said
        sunk = [values[name]["band_props"] > holds.BAND_LIMITS["sunk"] for name in ("still", "clip moving")]
        assert sunk == [met, met] and values["by the other"]["band_props"] <= holds.BAND_LIMITS["sunk"]


def test_the_core_of_a_prop_goes_as_deep_through_a_closed_body_as_a_search_through_all_its_faces_says():
    skeleton, V, m = _closed()
    figure, stack, solid = judged.Figure(pose.Surface(m)), _postures(skeleton, 6, 40), SHAPES[1:]
    own = V[:, 0] > 0.02
    cores = np.stack([np.repeat(np.arange(6), len(solid)), np.tile(np.arange(len(solid)), 6)], axis=1)
    soft = np.stack([np.arange(0, len(cores), 2), np.zeros(len(cores) // 2, int)], axis=1)
    sets = [shape.cores() for shape in solid]
    deep, points = judged.cored(figure, [judged.Region(figure, own)], stack, sets, cores, soft)
    posed, faces = list(figure.surface.each(stack)), np.asarray(figure.surface.faces)
    for n, (frame, shape) in enumerate(cores):
        by_hand = _cored(posed[frame], faces, sets[shape], own if n % 2 == 0 else np.zeros(len(V), bool))
        np.testing.assert_allclose(deep[n], [metres for metres, _ in by_hand], rtol=0, atol=1e-9)
        for metres, point, (_, other) in zip(deep[n], points[n], by_hand):
            assert metres == 0 or np.allclose(posed[frame][point], posed[frame][-other], atol=0.03)
    assert (deep > 0).any(axis=0).all() and (deep == 0).any(axis=0).all()


def _come_through(P, faces, below, step, through):
    (looks, late), most = np.zeros((2, len(faces)), int), 0
    every = np.concatenate([faces, below])
    for direction in rays.DIRECTIONS[rays.VIEWED]:
        found = crossings_by_hand(P, every, direction, step)
        line = (found.i - found.i.min()) * (found.j.max() - found.j.min() + 1) + (found.j - found.j.min())
        depth, behind, face = np.rint(found.depth * 1e7).astype(np.int64), found.behind, found.face
        place = line * 10**9 + depth - depth.min(initial=0)
        own, under = ~behind & (face < len(faces)), np.sort(place[~behind & (face >= len(faces))])
        looks += np.bincount(face[own], minlength=len(faces))
        last = np.searchsorted(under, place[own]) - 1
        met = (last >= 0) & (place[own] - np.append(under, 0)[last] < through * 1e7)
        late += np.bincount(face[own][met], minlength=len(faces))
        most = max(most, met.sum())
    return looks, late, most


def _spheres():
    skeleton, rng = chain_skeleton(3, 0.05), np.random.default_rng(3)
    (V, F), (U, G) = sphere(0.08, 16, 24), sphere(0.076, 20, 30)
    points, faces = np.concatenate([V, U]), np.concatenate([F, G + len(V)])
    m = _muscles(skeleton, points, faces, points, np.repeat([0, 2], [len(V), len(U)]))
    m.layers["muscles"].cell[len(V) :] = 130
    m.layers["muscles"].weights[:, 1] = share = rng.uniform(0, 0.3, len(points))
    m.layers["muscles"].joints[:, 1], m.layers["muscles"].weights[:, 0] = 1, 1 - share
    return m, (V, F), (U, G + len(V))


def _sheets_of_spheres():
    m, (V, F), (U, G) = _spheres()
    skeleton, surface = m.skeleton, pose.Surface(m)
    under, inner = np.arange(len(V), len(V) + len(U)), np.arange(0, len(V), 2)
    away, home = cKDTree(surface.V[under]).query(surface.V[inner])
    sheets = judged.Sheets(judged.Figure(surface), 1, skeleton.positions[1], body.THROUGH, body.LOOKS)
    sheets.add(*(given := ("both", np.arange(len(V)), inner, under[home], away, under, F, G)))
    return skeleton, sheets, [given], (12, 25)


def _sheets_of_the_built():
    given, add = [], judged.Sheets.add
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(judged.Sheets, "add", lambda own, *some: given.append((own, some)) or add(own, *some))
        lying = body.Lying(_built())
    return lying.skeleton, lying.sheets, [some for own, some in given if own is lying.sheets], (2, 35)


@pytest.mark.parametrize("made", [_sheets_of_spheres, pytest.param(_sheets_of_the_built, marks=pickled)])
def test_a_broad_muscle_stands_off_and_lets_through_what_a_search_through_all_beneath_it_finds(made):
    skeleton, sheets, given, (count, most) = made()
    surface, trunk = sheets.figure.surface, sheets.trunk
    stack, still = _postures(skeleton, count, most), pose.matrices(skeleton, {})[None]
    off = np.random.default_rng(1).uniform(0.001, 0.02, (count, len(given)))
    found, place, seen = sheets.shares(stack, off), skeleton.positions[trunk], np.zeros(3, int)
    for n, (_, _, inner, _, away, under, faces, below) in enumerate(given):
        _, late, _ = _come_through(surface.V - place, faces, below, body.LOOKS, body.THROUGH)
        faces = faces[late == 0]
        for matrices, P, limit, shares in zip(stack, surface.each(stack), off[:, n], found[:, n]):
            assert shares[0] == (cKDTree(P[under]).query(P[inner])[0] - away > limit).mean()
            P = (P - matrices[trunk, :3] @ [*place, 1.0]) @ matrices[trunk, :3, :3]
            looks, late, most_met = _come_through(P, faces, below, body.LOOKS, body.THROUGH)
            assert shares[1:].tolist() == [late.sum() / max(looks.sum(), 1), most_met]
            seen += shares > 0
    assert seen.all() and (sheets.shares(still, off[:1])[..., 1] == 0).all()


def test_only_what_nothing_hides_is_seen_through_a_broad_muscle():
    skeleton = chain_skeleton(3, 0.05)
    boxes = ((-0.05, -0.05, 0), (0.05, 0.05, 0.006)), ((-0.02, -0.02, -0.02), (0.02, 0.02, -0.001)), (
        (0.0002, -0.05, 0.02), (0.05, 0.05, 0.022))  # fmt: skip
    parts = [box(*corners) for corners in boxes]
    V, joints = np.concatenate([V for V, _ in parts]), np.repeat([0, 2, 0], 8)
    own, below, hides = (F + 8 * n for n, (_, F) in enumerate(parts))
    surface = pose.Surface(_muscles(skeleton, V, np.concatenate([own, below, hides]), V, joints))
    stack = pose.matrices(skeleton, {})[None].repeat(2, 0)
    stack[1, 2, 2, 3] = 0.010

    def seen(*hides):
        sheets = judged.Sheets(judged.Figure(surface), 1, skeleton.positions[1], 0.012, 0.001, (0,))
        first = np.arange(1), np.array([8]), np.ones(1), np.arange(8, 16)
        sheets.add("plate", np.arange(24), *first, own, below, *hides)
        return sheets.shares(stack, np.full((2, 1), np.inf))[:, 0, 2] * 0.001**2

    assert seen() == pytest.approx([0, 0.0016], rel=0.06) and seen(hides) == pytest.approx([0, 0.0008], rel=0.06)


def _judging():
    faces, limbs = body.Faces(m := _limp()), body.Limbs(*_armed())
    stack = _postures(m.skeleton, 40, 90)
    yield from ((judge, stack) for judge in (faces.figure.seen_through, faces.folds.shares))
    yield from ((judge, _postures(limbs.skeleton, 40, 40)) for judge in (limbs.judged.deepest, limbs.judged.depths))
    skeleton, sheets, *_ = _sheets_of_spheres()
    yield (
        lambda stack: sheets.shares(stack, np.full((len(stack), 1), 0.01)),
        _postures(skeleton, 40, 25),
    )


def _found():
    return [judge(stack).tobytes() for judge, stack in _judging()]


def test_the_kernels_find_the_same_bits_with_plain_arrays_as_with_the_lanes_of_this_processor(monkeypatch):
    with_lanes = _found()
    monkeypatch.setattr(native, "COMPILE", (*native.COMPILE, "--cfg", "plain"))
    monkeypatch.setattr(native, "compiled", trace.once(native.compiled.__wrapped__))
    assert _found() == with_lanes


def test_a_frame_is_judged_alike_alone_among_others_and_after_any_other(monkeypatch):
    for judge, stack in _judging():
        together, back = judge(stack), judge(stack[::-1])
        assert back[::-1].tobytes() == together.tobytes()
        assert np.concatenate([judge(one[None]) for one in stack[:4]]).tobytes() == together[:4].tobytes()
        monkeypatch.setattr(judged.parallel, "cores", lambda: 1)
        assert judge(stack).tobytes() == together.tobytes()
        monkeypatch.undo()
