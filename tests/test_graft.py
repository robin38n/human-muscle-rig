"""The thinned skin's repairs (pipeline/graft.py)."""

import numpy as np

from pipeline import graft, meshops

from .shapes import box, sphere, with_blender


@with_blender
def test_two_folds_that_share_an_edge_have_met():
    one, two = box((-2, 0, 0), (-1, 1, 1)), box((-1, 1, 0), (0, 2, 1))  # they touch along one edge alone
    V, F = meshops.weld(*meshops.merge([one, two]))
    assert meshops.edge_stats(F) == (0, 1)
    assert V[graft._met(V, F)].tolist() == [[-1, 1, 0], [-1, 1, 1]]
    assert not len(graft._met(*one))


@with_blender
def test_the_regions_get_the_triangles_asked_for_and_their_border_none_beside():
    V, F = sphere(0.2, rings=200, segments=400)
    owner = lambda P: np.where(P[:, 1] > 0, 6, 0)  # noqa: E731
    asked = (1000, 0, 0, 0, 0, 0, 2500)
    thin, G = graft._decimated(V, F, owner, asked)
    assert abs(len(G) - sum(asked)) < 0.12 * sum(asked)  # the halves are cut and joined along the midline
    upper = (thin[G][:, :, 1] > 0).all(axis=1).sum()
    assert 0.55 < upper / len(G) < 0.75  # 0.71 asked, less the strip of the lower half that goes with it
    zone = graft._zones(V, owner, len(asked))
    assert (zone[V[:, 1] > 0] == 6).all() and (zone[V[:, 1] < -2 * graft.SEAM] == 0).all()
    assert (zone[(V[:, 1] <= 0) & (V[:, 1] > -0.5 * graft.SEAM)] == 6).all()


def test_a_point_a_hair_off_the_midline_goes_onto_it():
    V = np.array([[0, 0, 0], [0, 2, 0], [-0.0003, 1, 0], [-1, 1, 0], [-0.5, 3, 0]], float)
    F = np.array([[0, 1, 2], [0, 2, 3], [2, 1, 3], [1, 4, 3]])
    W, G = graft._onto_midline(V, F)
    assert len(G) == 3 and W[:, 0].max() == 0 and (W[:, 0] == 0).sum() == 3
    whole = meshops.symmetrize_x(W, G)[1]
    assert len(whole) == 6 and meshops.edge_stats(whole)[1] == 0
    far = V * [1000, 1, 1]
    assert len(graft._onto_midline(far, F)[1]) == 4


def test_two_points_of_the_midline_in_one_place_become_one():
    # a fan of three faces on the right side, whose border along the midline has a point twice
    V = np.array([[0, 0, 0], [0, 1, 0], [0, 1 + 2e-6, 0], [0, 2, 0], [-1, 1, 0]], float)
    F = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4]])
    W, G = graft._onto_midline(V, F)
    assert len(W) == 4 and len(G) == 2
    assert meshops.edge_stats(meshops.symmetrize_x(W, G)[1])[1] == 0


class _Flat:
    """A dense surface that lies in the plane z = 0."""

    def normal(self, points):
        return np.tile([0.0, 0.0, 1.0], (len(points), 1))


def test_a_needle_is_turned_and_an_even_face_is_not():
    # two flat faces beside an edge much longer than they are high, and two halves of a square
    needles = np.array([[-3, 0, 0], [-1, 0, 0], [-2, 0.1, 0], [-2, -0.1, 0]], float)
    square = np.array([[-3, 5, 0], [-2, 6, 0], [-3, 6, 0], [-2, 5, 0]], float)
    V = np.concatenate([needles, square])
    F = np.array([[0, 1, 2], [1, 0, 3], [4, 5, 6], [5, 4, 7]])
    turned, count = graft._turned(V, F, _Flat(), np.zeros(len(V), bool))
    assert count == 1
    edges = {tuple(sorted(e)) for f in turned.tolist() for e in zip(f, f[1:] + f[:1])}
    assert (2, 3) in edges and (0, 1) not in edges  # the short way across
    assert (4, 5) in edges
    kept, count = graft._turned(V, F, _Flat(), np.ones(len(V), bool))  # points that stay as they are keep their edges
    assert count == 0 and np.array_equal(kept, F)


def test_the_short_side_of_a_needle_goes_and_the_skin_stays_closed():
    V, F = sphere(0.2, rings=20, segments=40)
    V, F = meshops.compact(V, F[(V[F][:, :, 0] <= 1e-9).all(axis=1)])
    V[np.abs(V[:, 0]) < 1e-9, 0] = 0.0
    inner = np.flatnonzero(V[:, 0] < -0.1)
    i = inner[0]
    j = next(int(k) for k in F[(F == i).any(axis=1)].ravel() if k != i)
    V[j] = V[i] + 0.03 * (V[j] - V[i])  # two points almost at one place, with needles to all round them
    kept, G = graft._merged(V, F, np.zeros(len(V), bool))
    assert len(kept) == len(V)  # points that may not go stay
    P, G = graft._merged(V, F, V[:, 0] < -0.05)
    assert len(P) == len(V) - 1 and len(G) == len(F) - 2
    assert np.linalg.norm(P - (V[i] + V[j]) / 2, axis=1).min() < 1e-12
    whole = meshops.symmetrize_x(P, G)[1]
    assert meshops.edge_stats(whole) == (0, 0)
