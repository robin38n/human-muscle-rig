"""Baked ambient occlusion per vertex, from the voxel lattice of the rest pose."""

import numpy as np
from scipy import ndimage

DISTANCES = np.array([0.003, 0.006, 0.010, 0.015, 0.021, 0.028])  # sample distances along each ray (m)
RAYS = 24
START = 0.0015  # lift off the surface so a vertex does not shadow itself


def _hemisphere(n):
    """Cosine-weighted directions around +z."""
    i = np.arange(n) + 0.5
    r, phi = np.sqrt(i / n), i * np.pi * (3 - np.sqrt(5))
    return np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1 - r * r)], axis=1)


def occlusion(points, normals, occupied, grid):
    """Fraction of sky visible from each vertex, 0 (buried) to 1 (open). `occupied` is on the half-body grid."""
    p = np.array(points, np.float64)
    n = np.array(normals, np.float64)
    flip = p[:, 0] > 0  # the lattice holds the right half: mirror left-side vertices onto it
    p[flip, 0] *= -1
    n[flip, 0] *= -1
    # tangent frame per vertex
    helper = np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    t = np.cross(n, helper)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    b = np.cross(n, t)
    density = ndimage.gaussian_filter(occupied.astype(np.float32), 0.6)
    visible = np.zeros(len(p))
    for d in _hemisphere(RAYS):
        direction = d[0] * t + d[1] * b + d[2] * n
        blocked = np.zeros(len(p))
        for dist in DISTANCES:
            q = p + n * START + direction * dist
            hit = ndimage.map_coordinates(density, grid.index(q).T, order=1, mode="nearest") > 0.5
            blocked = np.maximum(blocked, hit * (1 - dist / (DISTANCES[-1] * 1.5)))  # near blockers count more
        visible += 1 - blocked
    return visible / RAYS
