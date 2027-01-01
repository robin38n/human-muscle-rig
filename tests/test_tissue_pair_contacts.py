import numpy as np

from pipeline import meshops
from pipeline.tissue import equilibrium, measure, touch

from .evaluated import step
from .test_tissue_equilibrium import box


def _three():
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
        faces, edges, *_ = touch.near(on, X, 10.0)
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


def test_flesh_that_gives_passes_the_walls_that_leave_it_too_little_room_and_other_flesh_does_not():
    X, s = _three()
    on, clear, bone = s.on, np.zeros(3, bool), np.array([False, False, True])
    on.gives[:3] = True
    assert s.cover(clear, None, bone) and not s.cover(clear, None, bone.copy())
    assert measure.between(on, measure.crossings(on, X)) == {(1, 2): 2}
    faces, edges, *_ = touch.near(on, X, 10.0)
    for pairs in (faces, edges):
        met = {tuple(sorted(q)) for q in on.body[pairs[:, [0, 2]]].tolist()}
        assert (0, 2) not in met and (1, 2) in met and (0, 1) in met
    s.uncover(clear, X, bone)
    assert s.through == 2 and on.bare[2]
    X[3:6, 2] += 2
    assert s.uncover(clear, X, bone) and not s.through and not on.bare.any()
    assert s.uncover(clear, X, clear) and s.through == 2 and on.bare[2]


def test_the_other_body_is_stopped_before_it_enters_the_bone():
    X, s = _three()
    X[:6, 2] += 2
    D = np.zeros_like(X)
    s.cover(np.zeros(3, bool), {0: np.array([False, False, True])})
    D[:3, 2] = -2
    assert step(s.on, X, D) == 1
    D[3:6, 2] = -2
    assert 0 < step(s.on, X, D) < 1


def test_a_bone_inside_one_body_still_holds_back_another():
    first = box([-2, -2, 0.8], [2, 2, 1.5], (1, 1, 1))
    other = box([-0.1, -0.1, 1.05], [0.1, 0.1, 1.1], (1, 1, 1))
    bone = box([-1, -1, -1], [1, 1, 1], (4, 4, 1))
    P, F = meshops.merge([first, other, bone])
    body = np.repeat(np.arange(3), [len(q[0]) for q in (first, other, bone)])
    s = object.__new__(equilibrium.System)
    s.on = on = touch.Surfaces.of(P, F, body, body == 2, np.full((len(P), 1), -1), np.full(len(P), 0.15))
    on.bare = body[F[:, 0]] == 2
    top = on.bare & (P[F, 2] == 1).all(1)
    assert s.uncover(np.zeros(len(F), bool), P)
    assert s.through and not on.bare[top].any()
    assert set(on.inside) == {0} and on.inside[0][top].all()
    assert not len(measure.crossings(on, P))
    D = np.zeros_like(P)
    D[body == 1, 2] = -0.1
    assert 0 < step(on, P, D) < 1
    s.cover(on.all_bare())
    assert step(on, P, D) == 1


def test_what_is_uncovered_presses_even_if_crossings_were_sought_in_between():
    V, F = meshops.merge([box([0, 0, 0], [1, 1, 1], (2, 2, 2)), box([0, 0, 1.05], [1, 1, 2], (2, 2, 2))])
    body = np.repeat([0, 1], len(V) // 2)
    on = touch.Surfaces.of(V, F, body, body == 1, np.full((len(V), 1), -1), np.full(len(V), 0.1))
    on.bare = body[F[:, 0]] == 1
    assert not len(on.lists.pressing(V)[0])
    on.bare = np.zeros(len(F), bool)
    assert not len(measure.crossings(on, V))
    assert len(on.lists.pressing(V)[0]) > 5
