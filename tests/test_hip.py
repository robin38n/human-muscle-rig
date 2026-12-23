"""The hip of the built models, bent."""

import pickle

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pipeline import pose
from pipeline.paths import BODIES, build_of


def outside(points, V, F):
    """How far (metres) points lie outside the nearest of the faces F, and their distance from it."""
    corners = V[F]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    share = np.array([(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 0, 1), (1, 1, 1)], float)
    on = np.einsum("sc,fcx->sfx", share / share.sum(axis=1, keepdims=True), corners).reshape(-1, 3)
    distance, nearest = cKDTree(on).query(points)
    return ((points - on[nearest]) * normals[nearest % len(F)]).sum(axis=1), distance


@pytest.mark.parametrize("body", BODIES)
def test_the_tensor_stays_beneath_the_iliotibial_tract_as_the_hip_bends(body):
    """Its end went only 0.6 of the way with the thigh: at 90 degrees a fifth of it stood out through the tract, by up
    to 8 mm, and at 115 its tip curled over the thigh."""
    stored = build_of(body) / "model.pkl"
    if not stored.exists():
        pytest.skip("build the model first")
    m = pickle.loads(stored.read_bytes())
    cell = {i.id: i.cell for i in m.instances}
    muscles, sheets = m.layers["muscles"], m.layers["connective"]
    tensor = np.flatnonzero(muscles.cell == cell["tensor_fasciae_latae_r"])
    F = sheets.F[sheets.cell[sheets.F[:, 0]] == cell["iliotibial_tract_r"]].astype(int)
    a, b, c = (sheets.V[F[:, k]] for k in range(3))
    F = F[np.cross(b - a, c - a)[:, 0] < 0]  # the tract's outer side, on the right
    under = outside(muscles.V[tensor], sheets.V, F)[0] < 0.0005
    motion = pose.Motion(m.skeleton, [])
    for flexion in (60, 90, 115, 130):
        q = motion.solve({"thigh_r": {"flexion": flexion}})
        S = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q))
        P, tract = (pose.skin(layer.V, layer.joints, layer.weights, S) for layer in (muscles, sheets))
        out, distance = outside(P[tensor], tract, F)
        through = under & (out > 0.001) & (distance < 0.03) & (out > 0.6 * distance)
        assert through.sum() < 0.1 * under.sum() and out[through].max(initial=0) < 0.005, flexion
