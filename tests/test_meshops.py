import numpy as np
import pytest
from scipy.sparse import coo_matrix, diags, identity
from scipy.sparse.csgraph import connected_components

from pipeline import closed, meshops
from tests.shapes import box, sphere


def test_an_obj_file_of_triangles_is_read_and_one_with_other_faces_refused():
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


def test_one_point_is_kept_of_each_cell_the_first_over_the_faces_with_fewest_steps():
    rng = np.random.default_rng(7)
    V = (rng.random((300, 1, 3)) * 0.1 + rng.random((300, 3, 3)) * rng.random((300, 1, 1)) * 0.02).reshape(-1, 3)
    F = np.arange(len(V)).reshape(-1, 3)
    corners = V[F]
    steps = [max(int(np.ceil(np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1).max() / 0.001)), 1) for c in corners]
    held = {}
    for face in sorted(range(len(F)), key=lambda face: steps[face]):
        n = steps[face]
        for i in range(n):
            for j in range(n - i):
                a, b = (i + 1 / 3) / n, (j + 1 / 3) / n
                point = np.array([a, b, 1 - a - b]) @ corners[face]
                held.setdefault(tuple(np.floor(point / 0.004).astype(int).tolist()), (point, face))
    points, normals = meshops.one_a_cell(V, F, 0.004)
    assert len(points) > 2 * len(F)
    assert np.allclose(points, [held[cell][0] for cell in sorted(held)], rtol=0, atol=1e-15)
    a, b, c = corners[[held[cell][1] for cell in sorted(held)]].transpose(1, 0, 2)
    expected = np.cross(b - a, c - a)
    assert np.allclose(normals, expected / np.linalg.norm(expected, axis=1)[:, None], rtol=0, atol=1e-12)


def test_rows_told_apart_as_numbers_are_those_that_numpy_finds():
    rng = np.random.default_rng(0)
    wide = rng.integers(-(2**40), 2**40, (300, 3))[rng.integers(0, 300, 900)]
    far = rng.choice([-(2**63), -1, 0, 5, 2**63 - 1], (400, 4))
    for rows in (rng.integers(-3, 4, (500, 3)), rng.integers(0, 9, (200, 2)), wide, far, np.zeros((0, 2), int)):
        _, first, inverse = np.unique(rows, axis=0, return_index=True, return_inverse=True)
        found = meshops.unique_rows(rows)
        assert np.array_equal(found[0], first) and np.array_equal(found[1], inverse.reshape(-1))


def test_points_at_the_same_place_get_the_number_that_numpy_gives_them():
    points = np.random.default_rng(2).choice([-1.5, -0.0, 0.0, 0.25, 7e-9], (400, 3))
    for given in (points, points.astype(np.float32)):
        places, expected = np.unique(given + 0.0, axis=0, return_inverse=True)
        first, inverse = meshops.places(given)
        assert np.array_equal(given[first], places) and np.array_equal(inverse, expected.reshape(-1))


def scattered(seed, n=300, faces=220):
    F = np.random.default_rng(seed).integers(0, n, (faces, 3))
    return F, np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])


def test_parts_of_a_mesh_have_the_numbers_that_scipy_gives_them():
    for seed, faces in ((0, 60), (1, 220), (2, 900)):
        F, edges = scattered(seed, faces=faces)
        graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(300, 300))
        count, labels = connected_components(graph, directed=False)
        found = meshops.components(F.astype(np.uint32), 300)
        assert np.array_equal(found, labels[F[:, 0]]) and labels.max() + 1 == count


def test_the_neighbour_means_are_those_of_scipy_to_the_last_bit():
    rng = np.random.default_rng(3)
    pairs = np.concatenate([scattered(3, faces=300)[1], [[5, 5], [7, 8], [8, 7]]])
    for own in (False, True):
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(310, 310))
        graph = (graph + graph.T).tocsr()
        graph = graph + identity(310, format="csr") if own else graph
        expected = diags(1.0 / np.maximum(graph.sum(axis=1).A1, 1)) @ graph
        mean = meshops.neighbour_mean(pairs, 310, own=own)
        for shape in ((310,), (310, 1), (310, 3), (310, 29)):
            values = rng.normal(size=shape)
            assert (mean @ values).tobytes() == (expected @ values).tobytes()
            assert (mean @ values.astype(np.float32)).tobytes() == (expected @ values.astype(np.float32)).tobytes()
        rows = np.array([309, 5, 0, 5])
        assert np.array_equal(np.unique(mean[rows].indices), np.unique(expected[rows].indices))
        assert (mean[rows] @ values).tobytes() == (expected[rows] @ values).tobytes()
    with pytest.raises(ValueError, match="rows against"):
        mean @ values[:-1]


def test_the_shared_edges_come_in_their_order_with_the_faces_in_the_order_given():
    F = np.concatenate([scattered(4, n=12, faces=40)[0], sphere(radius=0.1)[1][:30]])
    halves = [(sorted((face[k], face[(k + 1) % 3])), k, i) for k in range(3) for i, face in enumerate(F.tolist())]
    halves.sort(key=lambda half: half[0])
    expected = [(tuple(b[0]), (a[2], b[2])) for a, b in zip(halves, halves[1:]) if a[0] == b[0]]
    edges, faces = meshops.adjacent(F)
    assert [(tuple(e), tuple(f)) for e, f in zip(edges.tolist(), faces.tolist())] == expected


def test_what_is_worked_out_face_by_face_is_what_numpy_gives():
    V = np.random.default_rng(6).normal(size=(200, 3))
    F = scattered(6, n=200, faces=900)[0]
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    assert meshops.face_areas(V, F).tobytes() == (np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2).tobytes()
    assert np.isclose(meshops.volume(V, F), np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6, rtol=1e-12, atol=0)
    assert meshops.face_areas(V.astype(np.float32), F).dtype == np.float32
    proper = F[[len(set(face)) == 3 for face in F.tolist()]]
    assert np.array_equal(meshops.drop_degenerate(F), proper) and len(proper) < len(F)
    renumbered = np.arange(200) // 3
    expected = [face for face in renumbered[F].tolist() if len(set(face)) == 3]
    assert meshops.drop_degenerate(F, renumbered).tolist() == expected
    used, faces = np.unique(F[:7], return_inverse=True)
    for found, wanted in zip(meshops.compact(V, F[:7]), (V[used], faces.reshape(-1, 3))):
        assert np.array_equal(found, wanted)
    assert np.array_equal(F, scattered(6, n=200, faces=900)[0])


def cut_one_by_one(V, F):
    inside = V[:, 0] <= 0
    points, made, faces = [], {}, []

    def cut(i, j):
        if (key := (min(i, j), max(i, j))) not in made:
            p = V[i] + V[i, 0] / (V[i, 0] - V[j, 0]) * (V[j] - V[i])
            made[key] = len(V) + len(points)
            points.append([0.0, *p[1:]])
        return made[key]

    for face in F.tolist():
        held = inside[face].sum()
        if held in (1, 2):
            k = list(inside[face]).index(held == 1)
            a, b, c = face[k], face[(k + 1) % 3], face[(k + 2) % 3]
            if held == 1:
                faces.append((a, cut(a, b), cut(a, c)))
            else:
                ab, ac = cut(b, a), cut(c, a)
                faces.extend([(ab, b, c), (ab, c, ac)])
    all_faces = np.concatenate([F[inside[F].sum(axis=1) == 3], np.array(faces, np.int64).reshape(-1, 3)])
    return meshops.compact(np.concatenate([V, np.reshape(points, (-1, 3))]), meshops.drop_degenerate(all_faces))


def test_a_mesh_cut_at_the_midline_is_cut_as_triangle_for_triangle():
    V, F = sphere(radius=0.1, center=(0.013, 0.0021, 0.0))
    on_it = V.copy()
    on_it[np.abs(on_it[:, 0]) < 0.02, 0] = 0.0
    for points, faces in ((V, F), (on_it, F), (V + [1.0, 0, 0], F), (V - [1.0, 0, 0], F)):
        for found, expected in zip(meshops.clip_halfspace_x(points, faces), cut_one_by_one(points, faces)):
            assert found.dtype == expected.dtype and found.tobytes() == expected.tobytes()


def test_the_rim_of_an_open_mesh_is_its_edges_with_a_face_on_one_side():
    V, F = sphere(radius=0.1)
    assert len(meshops.rim(F, len(V))) == 0
    F = np.concatenate([F[V[F].mean(axis=1)[:, 2] < 0.03], F[:1]])
    edges = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2)
    there = set(map(tuple, edges.tolist()))
    expected = [edge for edge in edges.tolist() if tuple(edge[::-1]) not in there]
    assert meshops.rim(F, len(V)).tolist() == expected and len(expected) > 10
    unique, which, count = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    for faces in (F, F.astype(np.uint32)):
        assert meshops.edge_stats(faces) == ((count == 1).sum(), (count > 2).sum()) != (0, 0)
        assert meshops.edge_counts(faces)[0] == len(unique)
        found, its = meshops.edges_of(faces)
        assert np.array_equal(found, unique) and np.array_equal(its, which.reshape(-1, 3))
        assert found.dtype == faces.dtype


def test_orient_outward_flips_inverted_component():
    V, F = box((0, 0, 0), (1, 2, 3))
    assert np.isclose(meshops.volume(V, meshops.orient_outward(V, F[:, [0, 2, 1]])), 6.0)


def test_a_mesh_in_one_part_has_no_debris():
    V, F = sphere(radius=0.1)
    assert all(np.array_equal(kept, given) for kept, given in zip(meshops.drop_debris(V, F, 0.5), (V, F)))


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


def _normals_by_hand(V, F):
    faces = [np.cross(V[b] - V[a], V[c] - V[a]) for a, b, c in F]
    N = np.zeros_like(V)
    for k in range(3):
        for face, turned in zip(F, faces):
            N[face[k]] += turned
    lost = np.linalg.norm(N, axis=1) < 1e-12
    for k in range(3):
        for face, turned in zip(F, faces):
            if lost[face[k]]:
                N[face[k]] = turned
    N[np.linalg.norm(N, axis=1) < 1e-12] = (0.0, 1.0, 0.0)
    return N / np.linalg.norm(N, axis=1, keepdims=True)


def test_vertex_normals_are_those_summed_face_by_face_to_the_last_bit():
    rng = np.random.default_rng(2)
    V = rng.random((60, 3))
    F = rng.integers(0, 50, (200, 3))
    F = np.concatenate([F, [[50, 51, 52], [50, 52, 51], [53, 53, 54]]])
    expected = _normals_by_hand(V, F)
    assert np.array_equal(meshops.vertex_normals(V, F), expected)
    assert (expected[54:] == (0, 1, 0)).all() and np.allclose(np.linalg.norm(expected, axis=1), 1.0)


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
