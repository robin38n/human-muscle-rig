"""A sleeve that goes round what it is given, and holds in a system what would lift off."""

import numpy as np

from pipeline import meshops
from pipeline.tissue import equilibrium, wrap

from .test_tissue_equilibrium import MU, box, soft

HALF = 0.006  # metres, half the width of a bar thin enough to bow out when it is shortened by a tenth


def _in_a_sleeve():
    V, F = box([-HALF, 0.0, -HALF], [HALF, 0.1, HALF], (2, 14, 2))
    return V, F, wrap.sleeve(V, np.array([0.0, 0.01, 0.0]), np.array([0.0, 0.09, 0.0]))


def test_a_sleeve_lies_outside_of_all_it_goes_round_and_looks_inwards():
    V, _, (W, G, rim) = _in_a_sleeve()
    V = V[(V[:, 1] > 0.01) & (V[:, 1] < 0.09)]
    rows = W.reshape(-1, wrap.ROUND, 3)
    for row in rows:  # every corner of the bar lies inside every side of each row
        a, b = row[:, [0, 2]], np.roll(row[:, [0, 2]], -1, axis=0)
        normal = np.stack([b[:, 1] - a[:, 1], a[:, 0] - b[:, 0]], 1)
        normal *= np.sign((normal * a).sum(1))[:, None] / np.linalg.norm(normal, axis=1)[:, None]
        assert (V[:, [0, 2]] @ normal.T <= (normal * a).sum(1) - 0.5 * wrap.OFF).all()
    assert np.linalg.norm(W[:, [0, 2]], axis=1).max() < 2 * HALF
    normal = meshops.vertex_normals(W, G)
    assert (np.einsum("ij,ij->i", normal[:, [0, 2]], W[:, [0, 2]]) < 0).all()
    assert rim.sum() == 2 * wrap.ROUND and np.ptp(W[rim, 1]) > 0.07


def test_a_sleeve_held_along_an_edge_is_held_once_a_row_where_the_bone_is_nearest():
    _, _, (W, _, _) = _in_a_sleeve()
    held = wrap.edge(np.linalg.norm(W[:, [0, 2]] - [0.02, 0.02], axis=1))
    assert (held.reshape(-1, wrap.ROUND).sum(1) == 1).all()
    assert (W[held][:, [0, 2]] > HALF).all()  # the corner of the bar on that side


def test_a_sleeve_holds_back_a_bar_that_its_ends_push_out():
    """The bar's ends come together by a tenth of its length: by itself it bows out, in the sleeve far less."""
    bowed = []
    for held in (False, True):
        V, F, (W, G, rim) = _in_a_sleeve()
        V = V + 0.0004 * np.sin(np.pi * V[:, 1:2] / 0.1) * [1, 0, 0]  # so that it knows which way
        bar = soft("bar", V, F, 0.006)
        low, high = V[:, 1] < 0.001, V[:, 1] > 0.099
        bar.bound = np.where(low, 0, np.where(high, 1, -1))
        far = box([0.5, 0.0, 0.0], [0.51, 0.01, 0.01], (1, 1, 1))
        bones = [equilibrium.Bone("low", *far), equilibrium.Bone("high", far[0] + [0.1, 0, 0], far[1])]
        softs = [bar]
        if held:
            softs.append(equilibrium.thin("sleeve", W, G, 0.001, 300 * MU, np.where(rim, 0, -1)))
        system = equilibrium.System(softs, bones, MU, 0.0003)

        def path(s):
            T = np.tile(np.eye(4), (2, 1, 1))
            T[1, 1, 3] = -0.01 * s
            return T

        s, x, last = list(system.follow(path, system.X, step=0.1))[-1]
        assert s == 1.0 and last.settled and last.gap > 0
        middle = np.abs(V[:, 1] - 0.05) < 0.006
        bowed.append(system.points(x, path(1.0))[: len(V)][middle, 0].mean())
    assert bowed[0] > 2 * bowed[1] and bowed[0] > 0.004
