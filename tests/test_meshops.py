import numpy as np

from pipeline import meshops
from tests.shapes import box, sphere


def test_weld_merges_duplicate_vertices():
    V, F = box((0, 0, 0), (1, 1, 1))
    soup_V = V[F].reshape(-1, 3)  # every triangle gets its own three vertices
    soup_F = np.arange(len(soup_V)).reshape(-1, 3)
    W, G = meshops.weld(soup_V, soup_F)
    assert len(W) == 8
    assert meshops.edge_stats(G) == (0, 0)
    assert np.isclose(meshops.volume(W, G), 1.0)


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


def test_mirror_keeps_outward_orientation():
    V, F = box((0.1, 0, 0), (0.4, 1, 1))
    Vm, Fm = meshops.mirror_x(V, F)
    assert np.isclose(meshops.volume(Vm, Fm), meshops.volume(V, F))


def test_vertex_normals_are_unit_even_when_faces_cancel():
    # two coincident triangles facing opposite ways: their normals cancel at every vertex
    V = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    F = np.array([[0, 1, 2], [0, 2, 1]])
    N = meshops.vertex_normals(V, F)
    assert np.allclose(np.linalg.norm(N, axis=1), 1.0)
    Vs, Fs = sphere()
    assert np.allclose(np.einsum("ij,ij->i", meshops.vertex_normals(Vs, Fs), Vs), 1.0, atol=0.02)
