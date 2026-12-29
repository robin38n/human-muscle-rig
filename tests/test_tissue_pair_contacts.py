"""Masking a bone inside one muscle leaves contact with other muscles intact."""

import numpy as np

from pipeline import meshops
from pipeline.tissue import equilibrium, measure, touch

from .test_tissue_equilibrium import box


def _three():
    # Two triangles of flesh at x=-1 and x=+1 and a face of bone at z=0.
    X = np.array(
        [[-1, -1, -1], [-1, 1, -1], [-1, 0, 1], [1, -1, -1], [1, 1, -1], [1, 0, 1], [-5, -4, 0], [5, -4, 0], [0, 6, 0]],
        float,
    )
    body = np.repeat(np.arange(3), 3)
    s = object.__new__(equilibrium.System)
    s.on = touch.Surfaces.of(X, np.arange(9).reshape(3, 3), body, body == 2, np.full((9, 1), -1), np.full(9, 0.15))
    s.on.bare = np.zeros(3, bool)
    return X, s


def test_a_face_is_left_out_of_contact_with_just_the_body_around_it():
    X, s = _three()
    on = s.on
    bone = np.array([False, False, True])
    clear = np.zeros(3, bool)

    def crossed():
        return measure.between(on, measure.crossings(on, X))

    def near():
        faces, edges, *_ = touch.about(on, X, 10.0)
        return [set(tuple(x) for x in np.sort(on.body[p[:, [0, 2]]], axis=1)) for p in (faces, edges)]

    assert crossed() == {(0, 2): 2, (1, 2): 2}
    assert all((0, 2) in q and (1, 2) in q for q in near())
    assert s.cover(clear, {0: bone})
    assert not s.cover(clear, {0: bone.copy()})
    assert crossed() == {(1, 2): 2}
    assert all((0, 2) not in q and (1, 2) in q for q in near())
    assert s.cover(clear, {1: bone})
    assert crossed() == {(0, 2): 2}
    assert all((0, 2) in q and (1, 2) not in q for q in near())
    assert s.cover(bone, {1: bone})
    assert not crossed()
    assert all((0, 2) not in q and (1, 2) not in q for q in near())
    assert s.cover(clear)
    assert crossed() == {(0, 2): 2, (1, 2): 2}


def test_the_other_body_is_stopped_before_it_enters_the_bone():
    X, s = _three()
    X[:6, 2] += 2
    D = np.zeros_like(X)
    s.cover(np.zeros(3, bool), {0: np.array([False, False, True])})
    D[:3, 2] = -2
    assert touch.safe_step(s.on, X, D) == 1
    D[3:6, 2] = -2
    assert 0 < touch.safe_step(s.on, X, D) < 1


def test_a_bone_inside_one_body_still_holds_back_another():
    # The first block surrounds the top of the bone and crosses its sides. The second just clears the top.
    first = box([-2, -2, 0.8], [2, 2, 1.5], (1, 1, 1))
    other = box([-0.1, -0.1, 1.05], [0.1, 0.1, 1.1], (1, 1, 1))
    bone = box([-1, -1, -1], [1, 1, 1], (4, 4, 1))
    P, F = meshops.merge([first, other, bone])
    body = np.repeat(np.arange(3), [len(q[0]) for q in (first, other, bone)])
    s = object.__new__(equilibrium.System)
    s.yields, s.tight = np.zeros(len(P), bool), (None, None)
    s.on = on = touch.Surfaces.of(P, F, body, body == 2, np.full((len(P), 1), -1), np.full(len(P), 0.15))
    on.bare = body[F[:, 0]] == 2
    top = on.bare & (P[F, 2] == 1).all(1)
    assert s.uncover(np.zeros(len(F), bool), P)
    assert s.through and not on.bare[top].any()
    assert set(on.inside) == {0} and on.inside[0][top].all()
    assert not len(measure.crossings(on, P))
    D = np.zeros_like(P)
    D[body == 1, 2] = -0.1
    assert 0 < touch.safe_step(on, P, D) < 1
    s.cover(on.all_bare())
    assert touch.safe_step(on, P, D) == 1


def test_pair_filter_uses_surface_numbers_even_when_only_some_points_take_part():
    _, s = _three()
    # The points are numbered in the search, not on the surface. Both orders of the pair occur.
    used = np.array([[1], [4], [8]])
    pairs = np.array([[2, 1], [1, 2], [2, 0], [0, 2]])
    bone = np.array([False, False, True])
    for body, kept in ((0, [0, 1]), (1, [2, 3])):
        s.cover(np.zeros(3, bool), {body: bone})
        assert np.array_equal(s.on.retained(pairs, 0, 2, used), pairs[kept])
    s.cover(np.zeros(3, bool), {0: bone, 1: bone})
    assert s.on.retained(pairs, 0, 2, used).shape == (0, 2)
