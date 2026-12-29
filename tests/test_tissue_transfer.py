"""Weights and shapes found back from surfaces that were made with some, and the order of shape and skinning."""

import types

import numpy as np
import pytest

from pipeline import forms, meshops, skin
from pipeline.tissue import fit, transfer

from .test_tissue_equilibrium import box


def _turn(degrees, about):
    a = np.radians(degrees)
    T = np.eye(4)
    T[:3, :3] = [[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]
    T[:3, 3] = about - T[:3, :3] @ about
    return T


def _limb():
    """A bar along y over a joint at its middle: joints trunk, upper, lower and hand, which goes with lower."""
    X, F = box([0.0, 0.0, 0.0], [0.04, 0.4, 0.04], (2, 20, 2))
    joint, parents = np.array([0.02, 0.2, 0.02]), [-1, 0, 1, 2]
    t = np.clip((0.26 - X[:, 1]) / 0.12, 0, 1)
    W = np.zeros((len(X), 4))
    W[:, 0], W[:, 1], W[:, 2] = 0.25 * (1 - t), 0.75 * (1 - t), t
    W[X[:, 1] < 0.08] = [0, 0, 0.4, 0.6]
    matrices = [np.stack([np.eye(4), np.eye(4), _turn(a, joint), _turn(a, joint)]) for a in (0, 30, 60, 90, 120)]
    return X, F, W, parents, matrices


def test_weights_are_found_back_and_joints_that_move_alike_keep_their_shares():
    X, F, W, parents, matrices = _limb()
    samples = [transfer.Sample(M, transfer.skinned(X, W, M)) for M in matrices]
    assert transfer.groups(samples).tolist() == [0, 0, 1, 1]
    start = W.copy()
    moved = (X[:, 1] > 0.1) & (X[:, 1] < 0.3)
    start[moved, 2] = 0.5
    start[moved, 0], start[moved, 1] = 0.125, 0.375
    found = transfer.fit_weights(X, F, start, samples, parents, smooth=1e-9, stay=1e-10, rounds=3000)
    assert np.allclose(found.sum(1), 1) and found.min() >= 0 and ((found > 0).sum(1) <= skin.MAX_INFLUENCES).all()
    off = max(np.linalg.norm(transfer.skinned(X, found, s.matrices) - s.Y, axis=1).max() for s in samples)
    assert off < 1e-4
    upper = moved & (found[:, :2].sum(1) > 1e-3)
    assert np.allclose(found[upper, 0] / found[upper, :2].sum(1), 0.25)  # trunk and upper as they were to each other


def test_a_share_that_a_point_had_none_of_goes_to_the_joint_nearest_to_its_own():
    parents, number = np.array([-1, 0, 1, 2]), np.array([0, 0, 1, 1])  # trunk, upper, lower and hand
    assert transfer._steps(parents)[2].tolist() == [2, 1, 0, 1]
    W = np.array([[0.0, 0, 1, 0], [0, 0, 0, 1], [0.6, 0.2, 0.2, 0]])
    found = transfer._spread(np.array([[0.3, 0.7], [0.2, 0.8], [0.4, 0.6]]), W, number, parents)
    assert np.allclose(found, [[0, 0.3, 0.7, 0], [0, 0.2, 0, 0.8], [0.3, 0.1, 0.6, 0]])


def test_a_point_that_a_bone_holds_keeps_to_its_joint():
    X, F, W, parents, matrices = _limb()
    samples = [transfer.Sample(M, transfer.skinned(X, W, M)) for M in matrices]
    p = int(np.abs(X[:, 1] - 0.2).argmin())
    found = transfer.fit_weights(X, F, W, samples, parents, fixed={p: 2})
    assert found[p, 2:].sum() == pytest.approx(1)


def test_shapes_make_up_for_what_the_weights_leave():
    X, F, W, parents, matrices = _limb()
    bump = np.zeros_like(X)
    bump[:, 2] = 0.012 * np.exp(-(((X[:, 1] - 0.2) / 0.05) ** 2))
    angles = np.array([[0.0], [30], [60], [90], [120]])
    take = lambda a: (np.asarray(a) / 120) ** 2  # noqa: E731
    samples = [transfer.Sample(M, transfer.skinned(X, W, M, take(a[0]) * bump)) for M, a in zip(matrices, angles)]
    D, c = transfer.fit_shapes(X, W, samples, 1, np.ones(len(X)))
    for s, own in zip(samples, c):
        assert np.linalg.norm(transfer.skinned(X, W, s.matrices, np.tensordot(own, D, 1)) - s.Y, axis=1).max() < 1e-5


def test_a_place_that_is_heeded_three_times_counts_as_if_it_were_there_three_times():
    X, F, W, parents, matrices = _limb()
    rng, area = np.random.default_rng(3), np.ones(len(X))
    samples = [transfer.Sample(M, transfer.skinned(X, W, M, rng.normal(0, 0.003, X.shape))) for M in matrices]
    start, heed = rng.normal(size=(len(samples), 2)), np.ones((len(samples), len(X)))
    heed[2] = 3.0
    D, c = transfer.fit_shapes(X, W, samples, 2, area, heed, start)
    three = [0, 1, 2, 2, 2, *range(3, len(samples))]
    E, e = transfer.fit_shapes(X, W, [samples[k] for k in three], 2, area, start=start[three])
    assert np.allclose(D, E, atol=1e-9) and np.allclose(c[three], e, atol=1e-6)
    off = lambda D, c: np.linalg.norm(transfer.skinned(X, W, matrices[2], np.tensordot(c[2], D, 1)) - samples[2].Y)  # noqa: E731
    assert off(D, c) < 0.8 * off(*transfer.fit_shapes(X, W, samples, 2, area, start=start))


def test_the_fewest_that_do_are_found_by_halves():
    for most in (1, 2, 5, 16):
        for need in range(1, most + 2):
            asked = []
            tried = lambda n: asked.append(n) or (n >= need, n)  # noqa: B023, E731
            assert fit._fewest(most, tried) == min(need, most) and len(asked) <= 5 and len(set(asked)) == len(asked)


def test_a_thin_muscle_that_hardly_counts_among_all_gets_a_shape_of_its_own():
    X, F, W, parents, _ = _limb()
    matrices = [np.tile(np.eye(4), (4, 1, 1))] * 5  # nothing turns, so that both keep their volume
    V, G = box([0.06, 0.18, 0.0], [0.07, 0.23, 0.002], (1, 3, 1))
    n, both = len(X), np.concatenate([X, V])
    weights, faces = np.concatenate([W, np.tile(W[X[:, 1].argmax()], (len(V), 1))]), [F, G + len(X)]
    area = np.concatenate(
        [np.bincount(f.ravel(), np.repeat(meshops.face_areas(v, f) / 3, 3)) for v, f in ((X, F), (V, G))]
    )
    assert area[n:].sum() < 0.03 * area.sum()
    bump, off = np.zeros((2, len(both), 3))
    bump[:n, 2] = 0.012 * np.exp(-(((X[:, 1] - 0.2) / 0.05) ** 2))
    off[n:, 0] = 0.004
    # what the thin one does the thick one says nothing of
    c = np.array([[0, 0], [0.1, 1], [0.3, 0], [0.6, 1], [1, 0.0]])
    Y = [transfer.skinned(both, weights, M, np.tensordot(one, [bump, off], 1)) for M, one in zip(matrices, c)]
    t = types.SimpleNamespace(names=["thick", "thin"], at={"thick": slice(0, n), "thin": slice(n, None)}, Y=Y)
    t.some, t.matrices, t.fixed = range(5), matrices, {"thick": {0: 1}, "thin": {}}
    D, taken = fit._shapes(t, both, weights, faces, area)
    assert len(D) == taken.shape[1] == 2 and D[1, n:].any() and not D[1, :n].any() and not D[:, 0].any()
    for M, take, there in zip(matrices, taken, Y):
        P = transfer.skinned(both, weights, M, np.tensordot(take, D, 1))
        assert forms.between(P, there, faces, area)[1] < fit.ENOUGH * forms.LARGEST


def test_a_point_keeps_only_the_shapes_it_cannot_do_without():
    """Half of the points need one of three shapes and the other half another; all hardly need the third."""
    rng = np.random.default_rng(5)
    X, W = rng.uniform(-0.05, 0.05, (40, 3)), np.tile([[1.0, 0.0]], (40, 1))
    D = (
        rng.normal(0, 0.01, (3, 40, 3))
        * np.stack([np.arange(40) < 20, np.arange(40) >= 20, np.full(40, 0.005)])[..., None]
    )
    c, still = rng.uniform(-1, 1, (12, 3)), np.tile(np.eye(4), (2, 1, 1))
    samples = [transfer.Sample(still, X + np.tensordot(take, D, 1)) for take in c]
    left = transfer.thinned(X, W, samples, D, c, 0.0002)
    assert np.array_equal(
        np.abs(left).max(2) > 0, np.stack([np.arange(40) < 20, np.arange(40) >= 20, np.zeros(40, bool)])
    )
    off = np.linalg.norm(np.tensordot(c, left - D, 1), axis=2)
    assert np.sqrt((off**2).mean(0)).max() <= 0.0002
    assert np.allclose(transfer.thinned(X, W, samples, D, c, 0.0), D, atol=1e-5)


def test_a_shape_turns_with_the_joint_that_carries_its_point():
    """A millimetre on a point of a joint turned by 90 degrees, taken by 0, a half and all (specification 4.4)."""
    X, W, d = np.array([[0.02, 0.1, 0.02]]), np.array([[0.0, 1.0]]), np.array([[0.0, 0.0, 0.001]])
    M = np.stack([np.eye(4), _turn(90, np.zeros(3))])
    base = transfer.skinned(X, W, M)
    for share in (0.0, 0.5, 1.0):
        off = transfer.skinned(X, W, M, share * d) - base
        assert np.linalg.norm(off - [0, -0.001 * share, 0]) <= 1e-5  # what pointed forward points down
