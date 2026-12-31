from types import SimpleNamespace

import numpy as np

from pipeline import graph, handed, laid, meshops

from .shapes import box


def sheet():
    V, F = box((0, 0, 0), (0.2, 0.2, 0.002))
    for _ in range(3):
        at, ways = {}, []
        for a, b, c in F:
            sides = [tuple(sorted(pair)) for pair in ((a, b), (b, c), (c, a))]
            ab, bc, ca = (at.setdefault(side, len(V) + len(at)) for side in sides)
            ways += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        V, F = np.concatenate([V, [(V[a] + V[b]) / 2 for a, b in at]]), np.array(ways)
    return V, F


def shares(V, dent):
    ramp = np.clip(V[:, 0] / 0.2, 0, 1) + dent * (np.linalg.norm(V[:, :2] - 0.1, axis=1) < 0.026)
    return np.stack([1 - ramp, ramp], axis=1)


def test_evening_keeps_a_ramp_and_takes_a_dent_out():
    V, F = sheet()
    inside, ramp = (np.abs(V[:, :2] - 0.1) < 0.06).all(axis=1), shares(V, 0)
    assert np.abs(handed.evened([(V, F)], ramp, 0.04, 30) - ramp)[inside].max() < 0.01
    now = handed.evened([(V, F)], shares(V, 0.3), 0.04, 30)
    assert np.allclose(now.sum(axis=1), 1) and (now >= 0).all()
    assert np.abs(now - ramp)[inside].max() < 0.1


def test_evened_weights_are_the_least_of_staying_and_of_being_like_those_around():
    V, F = sheet()
    held, dented = V[:, 0] > 0.19, shares(V, 0.3)
    area = np.bincount(F.ravel(), np.repeat(meshops.face_areas(V, F) / 3, 3), len(V))
    broad, like = laid._broadly(V, area), laid._from_around(V, area, 0.04)
    apart = np.eye(len(V))
    np.subtract.at(apart, (like.row(), like.to), like.value)
    stay = broad * np.where(held, handed.HELD, 1.0)
    whole = np.diag(stay) + 30 * apart.T @ (broad[:, None] * apart)
    expected = np.maximum(np.linalg.solve(whole, stay[:, None] * dented), 0)
    expected /= expected.sum(axis=1, keepdims=True)
    assert isinstance(like, graph.Rows)
    assert np.allclose(handed.evened([(V, F)], dented, 0.04, 30, held), expected, rtol=0, atol=1e-9)


def test_only_the_muscle_named_is_evened_and_only_near_its_joint_and_off_the_held_bone():
    V, F = sheet()
    bone, dented = box((0.07, 0.07, -0.01), (0.105, 0.105, 0)), shares(V, 0.3)
    skeleton = SimpleNamespace(index=["thigh_r"].index, positions=np.array([[0.0, 0.1, 0.0]]))
    meshes = {"muscle": [(None, V, F)], "other": [(None, V, F)], "bone": [(None, *bone)]}
    given = {("muscle", None): dented, ("other", None): dented}

    def changed(within):
        near = {"joint": "thigh", "within": within}
        spec = {"evened": [{"muscles": ["muscle"], "near": near, "reach": 0.04, "much": 30, "held": ["bone"]}]}
        now = handed.settled(skeleton, spec, meshes, given)
        assert now["other", None] is dented
        return np.abs(now["muscle", None] - dented).max(axis=1)

    on_bone = (np.abs(V - [0.0875, 0.0875, 0]) <= [0.0175, 0.0175, 0.003]).all(axis=1)
    dent, all_over = np.linalg.norm(V[:, :2] - 0.1, axis=1) < 0.026, changed(1)
    assert (on_bone & dent).sum() > 2 and all_over[on_bone].max() < 0.01 < 0.1 < all_over[dent & ~on_bone].max()
    assert changed(0.05)[np.linalg.norm(V - [0, 0.1, 0], axis=1) > 0.05].max() < 0.01
