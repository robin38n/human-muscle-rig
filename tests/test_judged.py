import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial import cKDTree

from pipeline import judged, native, pose, rays, space, trace
from pipeline.checks import body

from .shapes import _muscles, chain_skeleton, sphere
from .test_space import pickled
from .test_verify import armed_trunk


def _postures(skeleton, count, most, seed=5):
    rng = np.random.default_rng(seed)
    turns = rng.normal(size=(count, len(skeleton.names), 3))
    turns *= np.radians(rng.uniform(0, most, turns.shape[:2]))[..., None] / np.linalg.norm(turns, axis=2, keepdims=True)
    half = np.linalg.norm(turns, axis=2, keepdims=True) / 2
    q = np.concatenate([turns * np.sinc(half / np.pi) / 2, np.cos(half)], axis=2)
    return pose.skin_matrices(skeleton, pose.world_matrices(skeleton, q))


def _limp(seed=0):
    skeleton, rng = chain_skeleton(4, 0.15), np.random.default_rng(seed)
    V, F = sphere(0.09, 16, 24)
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


def _built():
    return space.load()[0]


BODIES = [(_limp, 12, 90), pytest.param(_built, 3, 35, marks=pickled)]


@pytest.mark.parametrize("made, count, most", BODIES)
def test_the_rays_that_meet_a_back_first_are_those_of_a_search_through_every_face(made, count, most):
    surface = pose.Surface(m := made())
    stack = _postures(m.skeleton, count, most)
    found = judged.Figure(surface).seen_through(stack)
    assert found.tolist() == [list(rays.see_through(P, surface.faces, fronts=False)[:2]) for P in surface.each(stack)]
    assert (found[:, 0] > 0).any() and (found[:, 1] > 1000).all()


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


def _come_through(P, faces, below, step, through):
    looks, late = np.zeros((2, len(faces)), int)
    corners = rays._corners(P, np.concatenate([faces, below]))
    for direction in rays.DIRECTIONS[rays.VIEWED]:
        line, depth, behind, face = rays._crossings(corners, direction, step)
        place = line * 10**9 + depth - depth.min(initial=0)
        own, under = ~behind & (face < len(faces)), np.sort(place[~behind & (face >= len(faces))])
        looks += np.bincount(face[own], minlength=len(faces))
        last = np.searchsorted(under, place[own]) - 1
        met = (last >= 0) & (place[own] - np.append(under, 0)[last] < through * 1e7)
        late += np.bincount(face[own][met], minlength=len(faces))
    return looks, late


def _sheets_of_spheres():
    skeleton, rng = chain_skeleton(3, 0.05), np.random.default_rng(3)
    (V, F), (U, G) = sphere(0.08, 16, 24), sphere(0.076, 20, 30)
    points, faces = np.concatenate([V, U]), np.concatenate([F, G + len(V)])
    m = _muscles(skeleton, points, faces, points, np.repeat([0, 2], [len(V), len(U)]))
    m.layers["muscles"].cell[len(V) :] = 130
    m.layers["muscles"].weights[:, 1] = share = rng.uniform(0, 0.3, len(points))
    m.layers["muscles"].joints[:, 1], m.layers["muscles"].weights[:, 0] = 1, 1 - share
    surface = pose.Surface(m)
    under, inner = np.arange(len(V), len(points)), np.arange(0, len(V), 2)
    away, home = cKDTree(surface.V[under]).query(surface.V[inner])
    sheets = judged.Sheets(judged.Figure(surface), 1, skeleton.positions[1], body.THROUGH, body.LOOKS)
    sheets.add(*(given := ("both", np.arange(len(V)), inner, under[home], away, under, F, G + len(V))))
    return skeleton, sheets, [given], (12, 25)


def _sheets_of_the_built():
    given, add = [], judged.Sheets.add
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(judged.Sheets, "add", lambda own, *some: given.append(some) or add(own, *some))
        lying = body.Lying(_built())
    return lying.skeleton, lying.sheets, given, (2, 35)


@pytest.mark.parametrize("made", [_sheets_of_spheres, pytest.param(_sheets_of_the_built, marks=pickled)])
def test_a_broad_muscle_stands_off_and_lets_through_what_a_search_through_all_beneath_it_finds(made):
    skeleton, sheets, given, (count, most) = made()
    surface, trunk = sheets.figure.surface, sheets.trunk
    stack, still = _postures(skeleton, count, most), pose.matrices(skeleton, {})[None]
    off = np.random.default_rng(1).uniform(0.001, 0.02, (count, len(given)))
    found, place, seen = sheets.shares(stack, off), skeleton.positions[trunk], np.zeros(2, int)
    for n, (_, _, inner, _, away, under, faces, below) in enumerate(given):
        _, late = _come_through(surface.V - place, faces, below, body.LOOKS, body.THROUGH)
        faces = faces[late == 0]
        for matrices, P, limit, shares in zip(stack, surface.each(stack), off[:, n], found[:, n]):
            assert shares[0] == (cKDTree(P[under]).query(P[inner])[0] - away > limit).mean()
            P = (P - matrices[trunk, :3] @ [*place, 1.0]) @ matrices[trunk, :3, :3]
            looks, late = _come_through(P, faces, below, body.LOOKS, body.THROUGH)
            assert shares[1] == late.sum() / max(looks.sum(), 1)
            seen += shares > 0
    assert seen.all() and (sheets.shares(still, off[:1])[..., 1] == 0).all()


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
