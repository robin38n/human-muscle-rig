import numpy as np
import pytest

from pipeline import closed, meshops, native
from tests.shapes import box, sphere


@pytest.mark.parametrize("compiled", [native.compiled, lambda *_: None], ids=["compiled", "in numpy"])
def test_an_obj_file_of_triangles_is_read_and_one_with_other_faces_refused(monkeypatch, compiled):
    monkeypatch.setattr(native, "compiled", compiled)
    points = b"# 1 2\nv 0.1 -2 3e-3\nv 1 0 0\nvn 0 0 1\nv 0 1.25 0\n"
    V, F = meshops.load_obj(points + b"g part\nf 3//1 1//1 2//1 \nf 1//3 2//3 3//3 \n")
    assert np.array_equal(V, [[0.1, -2, 0.003], [1, 0, 0], [0, 1.25, 0]]) and np.array_equal(F, [[2, 0, 1], [0, 1, 2]])
    for other in (b"f 1//1 2//2 3//3 1//1\n", b"f 1 2 3 1 2 3\n", b"f -3//1 -2//1 -1//1\n", b"f 1//1 2//2\n"):
        with pytest.raises(ValueError, match="triangle"):
            meshops.load_obj(points + other)


def test_two_bodies_pinched_together_along_an_edge_are_parted():
    V, F = meshops.weld(*meshops.merge([box((0, 0, 0), (1, 1, 1)), box((1, 1, 0), (2, 2, 1))]))
    assert meshops.edge_stats(F) == (0, 1)
    W, G = closed.unpinned(V, F)
    assert meshops.edge_stats(G) == (0, 0)
    assert meshops.volume(W, G) == pytest.approx(2, abs=0.001)


def test_a_loose_face_on_a_closed_mesh_goes_and_the_mesh_stays_as_it_was():
    V, F = sphere(radius=0.1)
    a, b, c = F[0]
    d = next(p for face in F[1:] if {a, b} <= set(face) for p in face if p not in (a, b))
    W, G = closed.unpinned(V, np.concatenate([F, [[a, c, d]]]))
    assert np.array_equal(W, V) and np.array_equal(G, F)
    around_a_hole, flap = F[1:], [*F[1][:2], len(V)]
    G = closed.unpinned(np.concatenate([V, [[0, 0.2, 0]]]), np.concatenate([around_a_hole, [flap]]))[1]
    assert np.array_equal(G, around_a_hole)


def test_weld_merges_duplicate_vertices():
    V, F = box((0, 0, 0), (1, 1, 1))
    soup_V = V[F].reshape(-1, 3)
    soup_F = np.arange(len(soup_V)).reshape(-1, 3)
    W, G = meshops.weld(soup_V, soup_F)
    assert len(W) == 8
    assert meshops.edge_stats(G) == (0, 0)
    assert np.isclose(meshops.volume(W, G), 1.0)


def test_rows_told_apart_as_numbers_are_those_that_numpy_finds():
    rng = np.random.default_rng(0)
    wide = rng.integers(-(2**40), 2**40, (300, 3))[rng.integers(0, 300, 900)]
    for rows in (rng.integers(-3, 4, (500, 3)), rng.integers(0, 9, (200, 2)), wide, np.zeros((0, 2), int)):
        _, first, inverse = np.unique(rows, axis=0, return_index=True, return_inverse=True)
        found = meshops.unique_rows(rows)
        assert np.array_equal(found[0], first) and np.array_equal(found[1], inverse.reshape(-1))


def test_points_at_the_same_place_get_the_number_that_numpy_gives_them():
    points = np.random.default_rng(2).choice([-1.5, -0.0, 0.0, 0.25, 7e-9], (400, 3))
    for given in (points, points.astype(np.float32)):
        places, expected = np.unique(given + 0.0, axis=0, return_inverse=True)
        first, inverse = meshops.places(given)
        assert np.array_equal(given[first], places) and np.array_equal(inverse, expected.reshape(-1))


def test_the_rim_of_an_open_mesh_is_its_edges_with_a_face_on_one_side():
    V, F = sphere(radius=0.1)
    assert len(meshops.rim(F, len(V))) == 0
    F = np.concatenate([F[V[F].mean(axis=1)[:, 2] < 0.03], F[:1]])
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
    V, F = sphere(radius=0.1, center=(0.02, 0.0, 0.0))
    S, G = meshops.symmetrize_x(V, F)
    assert meshops.edge_stats(G) == (0, 0)
    assert meshops.volume(S, G) > 0
    mirrored = np.round(S * [-1, 1, 1], 9)
    assert {tuple(p) for p in np.round(S, 9)} == {tuple(p) for p in mirrored}
    assert S[:, 0].min() < -0.07 and np.isclose(S[:, 0].max(), -S[:, 0].min())


def test_symmetrize_leaves_no_wall_in_the_midline():
    S, G = meshops.symmetrize_x(*box((-1, 0, 0), (0, 1, 1)))
    assert meshops.edge_stats(G) == (0, 0) and len(G) == 20
    assert np.isclose(meshops.volume(S, G), 2.0)


def test_mirror_keeps_outward_orientation():
    V, F = box((0.1, 0, 0), (0.4, 1, 1))
    Vm, Fm = meshops.mirror_x(V, F)
    assert np.isclose(meshops.volume(Vm, Fm), meshops.volume(V, F))


def test_vertex_normals_are_unit_even_when_faces_cancel():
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
    assert len(meshops.adjacent(F[:1])[0]) == 0
    mean, own = (meshops.neighbour_mean(edges, len(V) + 1, own=own) for own in (False, True))
    for k in range(len(V)):
        beside = np.unique(edges[(edges == k).any(axis=1)])
        assert np.allclose(own[[k]] @ np.append(V, [[9, 9, 9]], axis=0), V[beside].mean(axis=0))
        assert np.allclose(mean[[k]] @ np.append(V, [[9, 9, 9]], axis=0), V[beside[beside != k]].mean(axis=0))
    assert mean[[len(V)]].sum() == 0
