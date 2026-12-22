"""The thinned skin's repairs (pipeline/graft.py)."""

import numpy as np

from pipeline import graft, meshops

from .shapes import box, with_blender


@with_blender
def test_two_folds_that_share_an_edge_have_met():
    one, two = box((-2, 0, 0), (-1, 1, 1)), box((-1, 1, 0), (0, 2, 1))  # they touch along one edge alone
    V, F = meshops.weld(*meshops.merge([one, two]))
    assert meshops.edge_stats(F) == (0, 1)
    assert V[graft._met(V, F)].tolist() == [[-1, 1, 0], [-1, 1, 1]]
    assert not len(graft._met(*one))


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
