import numpy as np
import pytest

from pipeline import meshops
from tests.shapes import box, sphere, with_blender


def test_weld_merges_duplicate_vertices():
    V, F = box((0, 0, 0), (1, 1, 1))
    soup_V = V[F].reshape(-1, 3)  # every triangle gets its own three vertices
    soup_F = np.arange(len(soup_V)).reshape(-1, 3)
    W, G = meshops.weld(soup_V, soup_F)
    assert len(W) == 8
    assert meshops.edge_stats(G) == (0, 0)
    assert np.isclose(meshops.volume(W, G), 1.0)


def test_rows_told_apart_as_numbers_are_those_that_numpy_finds():
    rng = np.random.default_rng(0)
    wide = rng.integers(-(2**40), 2**40, (300, 3))[rng.integers(0, 300, 900)]  # too wide for one number of 63 bits
    for rows in (rng.integers(-3, 4, (500, 3)), rng.integers(0, 9, (200, 2)), wide, np.zeros((0, 2), int)):
        _, first, inverse = np.unique(rows, axis=0, return_index=True, return_inverse=True)
        found = meshops.unique_rows(rows)
        assert np.array_equal(found[0], first) and np.array_equal(found[1], inverse.reshape(-1))


def test_the_rim_of_an_open_mesh_is_its_edges_with_a_face_on_one_side():
    V, F = sphere(radius=0.1)
    assert len(meshops.rim(F, len(V))) == 0
    F = np.concatenate([F[V[F].mean(axis=1)[:, 2] < 0.03], F[:1]])  # a hole, and a face that lies there twice
    edges = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2)
    there = set(map(tuple, edges.tolist()))
    expected = [edge for edge in edges.tolist() if tuple(edge[::-1]) not in there]
    assert meshops.rim(F, len(V)).tolist() == expected and len(expected) > 10
    _, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    for faces in (F, F.astype(np.uint32)):
        assert meshops.edge_stats(faces) == ((count == 1).sum(), (count > 2).sum()) != (0, 0)


def test_orient_outward_flips_inverted_component():
    V, F = box((0, 0, 0), (1, 2, 3))
    assert np.isclose(meshops.volume(V, meshops.orient_outward(V, F[:, [0, 2, 1]])), 6.0)


def test_drop_debris_removes_tiny_component():
    big = box((0, 0, 0), (1, 1, 1))
    speck = box((5, 5, 5), (5.001, 5.001, 5.001))
    V, F = meshops.drop_debris(*meshops.merge([big, speck]))
    assert len(V) == 8


def test_symmetrize_is_closed_and_mirror_symmetric():
    V, F = sphere(radius=0.1, center=(0.02, 0.0, 0.0))  # off-centre: the right half is the smaller one
    S, G = meshops.symmetrize_x(V, F)
    assert meshops.edge_stats(G) == (0, 0)
    assert meshops.volume(S, G) > 0
    mirrored = np.round(S * [-1, 1, 1], 9)
    assert {tuple(p) for p in np.round(S, 9)} == {tuple(p) for p in mirrored}
    assert S[:, 0].min() < -0.07 and np.isclose(S[:, 0].max(), -S[:, 0].min())


def test_symmetrize_leaves_no_wall_in_the_midline():
    S, G = meshops.symmetrize_x(*box((-1, 0, 0), (0, 1, 1)))  # one of its sides lies there
    assert meshops.edge_stats(G) == (0, 0) and len(G) == 20
    assert np.isclose(meshops.volume(S, G), 2.0)


def test_mirror_keeps_outward_orientation():
    V, F = box((0.1, 0, 0), (0.4, 1, 1))
    Vm, Fm = meshops.mirror_x(V, F)
    assert np.isclose(meshops.volume(Vm, Fm), meshops.volume(V, F))


@with_blender
def test_the_faces_between_two_lines_fill_what_lies_between_them():
    def area(Q):
        return (Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1]).sum() / 2

    turn = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    around = 3 * np.stack([np.cos(turn), np.sin(turn)], axis=1)
    notched = np.array([[-1, -1], [1, -1], [1, 1], [0, -0.5], [-1, 1]], float)  # the next point is not always in sight
    P = np.concatenate([around, notched])
    outer, inner = np.arange(24), np.arange(24, 29)
    F = meshops.between(P, outer, inner)
    each = np.array([area(P[f]) for f in F])
    assert (each > 0).all() and each.sum() == pytest.approx(area(around) - area(notched))
    lines = {frozenset(e) for line in (outer, inner) for e in zip(line.tolist(), np.roll(line, -1).tolist())}
    assert {frozenset(e) for e in meshops.rim(F, len(P)).tolist()} == lines
    with pytest.raises(ValueError):
        meshops.between(np.concatenate([around, notched + [2.5, 0]]), outer, inner)


def test_vertex_normals_are_unit_even_when_faces_cancel():
    # two coincident triangles facing opposite ways: their normals cancel at every vertex
    V = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    F = np.array([[0, 1, 2], [0, 2, 1]])
    N = meshops.vertex_normals(V, F)
    assert np.allclose(np.linalg.norm(N, axis=1), 1.0)
    Vs, Fs = sphere()
    assert np.allclose(np.einsum("ij,ij->i", meshops.vertex_normals(Vs, Fs), Vs), 1.0, atol=0.02)


def test_the_edges_two_faces_share_come_with_both_and_the_neighbours_they_make():
    V, F = box((0, 0, 0), (1, 1, 1))
    edges, faces = meshops.adjacent(F)
    assert len(edges) == 3 * len(F) // 2 and len(np.unique(edges, axis=0)) == len(edges)
    for edge, (a, b) in zip(edges, faces):
        assert a != b and np.isin(edge, F[a]).all() and np.isin(edge, F[b]).all()
    assert len(meshops.adjacent(F[:1])[0]) == 0  # an open edge has one face
    mean, own = (meshops.neighbour_mean(edges, len(V) + 1, own=own) for own in (False, True))
    for k in range(len(V)):
        beside = np.unique(edges[(edges == k).any(axis=1)])
        assert np.allclose(own[[k]] @ np.append(V, [[9, 9, 9]], axis=0), V[beside].mean(axis=0))
        assert np.allclose(mean[[k]] @ np.append(V, [[9, 9, 9]], axis=0), V[beside[beside != k]].mean(axis=0))
    assert mean[[len(V)]].sum() == 0  # a point without neighbours


def test_the_stretch_of_a_face_is_the_most_and_the_least_it_is_drawn_out_in_its_plane():
    V, F = sphere()
    turn = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    assert np.allclose(meshops.stretches(V, 1.5 * V @ turn, F), 1.5)
    flat, face = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2], [0, 1, 1]])
    drawn = flat * [2.0, 0.5, 1.0] @ turn
    assert np.allclose(meshops.stretches(flat, drawn, face), [[2.0, 0.5], [1.0, 1.0]])  # the second has no area


def test_turned_edges_leave_faces_even_and_the_mesh_its_own_mirror_image():
    V, F = meshops.symmetrize_x(*sphere(0.05))
    V = V @ np.array([[1.0, 0, 0], [0, 1, 0], [0, 1.6, 1]])  # sheared: half of the quads have the longer diagonal

    def even(V, F):
        """4√3 times the area by the sum of the squared edges: 1 for equal sides, 0 for a needle."""
        sides = np.linalg.norm(V[F] - np.roll(V[F], 1, axis=1), axis=2)
        return 4 * np.sqrt(3) * meshops.face_areas(V, F) / (sides**2).sum(axis=1)

    W, G = meshops.evened(V, F, np.ones(len(V), bool))
    assert len(G) == len(F) and meshops.edge_stats(G) == (0, 0)
    assert np.median(even(W, G)) > 0.8 > 0.6 > np.median(even(V, F))
    assert np.isclose(meshops.volume(W, G), meshops.volume(V, F), rtol=0.01)
    rows = {tuple(np.round(p, 7) + 0.0) for p in W}
    assert rows == {tuple(np.round(p * [-1, 1, 1], 7) + 0.0) for p in W}
    kept = meshops.evened(V, F, np.zeros(len(V), bool))
    assert len(kept[1]) == len(F) and np.isclose(np.median(even(*kept)), np.median(even(V, F)))
