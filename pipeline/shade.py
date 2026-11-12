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


def density(occupied):
    """Occupancy of the half-body lattice, softened for sampling. Compute once and pass to `occlusion`."""
    return ndimage.gaussian_filter(occupied.astype(np.float32), 0.6)


def occlusion(points, normals, density, grid):
    """Fraction of sky visible from each vertex, 0 (buried) to 1 (open)."""
    p = np.array(points, np.float64)
    n = np.array(normals, np.float64)
    flip = p[:, 0] > 0  # the lattice holds the right half: mirror left-side vertices onto it
    p[flip, 0] *= -1
    n[flip, 0] *= -1
    # tangent frame per vertex
    helper = np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    t = np.cross(n, helper)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    b = np.cross(n, t)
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


def border_field(label, radius=2, blur=1.2):
    """Where two soft-tissue structures meet on the lattice, blurred. Compute once and pass to `borders`."""
    big = np.iinfo(label.dtype).max
    size = 2 * radius + 1
    highest = ndimage.maximum_filter(label, size=size)
    lowest = ndimage.minimum_filter(np.where(label == 0, big, label), size=size)
    interface = (lowest != big) & (highest != lowest)
    return ndimage.gaussian_filter(interface.astype(np.float32), blur)


def borders(points, field, grid):
    """Closeness of each vertex to a border between two soft-tissue structures, 0 (far) to 1 (on it).

    Darkening these borders draws the line between neighbouring muscles even where their surfaces are flush.
    """
    p = np.array(points, np.float64)
    p[:, 0] = -np.abs(p[:, 0])
    return np.clip(ndimage.map_coordinates(field, grid.index(p).T, order=1, mode="nearest") * 1.6, 0, 1)
