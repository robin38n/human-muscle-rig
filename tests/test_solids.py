import numpy as np
import pytest

from pipeline import meshops, solids, voxel

from .shapes import sphere, with_blender

GRID = solids.lattice([-0.02] * 3, [0.02] * 3)


def _ball(centre, radius):
    return np.sqrt(sum((v - c) ** 2 for v, c in zip(solids.coords(GRID), centre))) - radius


def _volume(field):
    return float(np.clip(0.5 - field / GRID.h, 0, 1).sum()) * GRID.h**3


def test_joining_adds_a_crease_and_nothing_else():
    a, b, r, k = _ball([-0.005, 0, 0], 0.009), _ball([0.005, 0, 0], 0.009), 0.009, 0.003
    field, both = solids.joined(a, b, k), np.minimum(a, b)
    apart = np.abs(a - b) >= k
    assert np.allclose(field[apart], both[apart], atol=1e-7)
    assert (field <= both + 1e-7).all() and 0.9 * k / 4 < (both - field).max() < k / 4 + 1e-7
    assert np.allclose(field, solids.joined(b, a, k), atol=1e-7)
    lens = np.pi * (2 * r - 0.01) ** 2 * (0.01**2 + 4 * 0.01 * r) / (12 * 0.01)
    union = 2 * 4 / 3 * np.pi * r**3 - lens
    assert _volume(both) == pytest.approx(union, rel=0.01)
    assert union * 1.005 < _volume(field) < union * 1.05


def test_what_is_taken_away_leaves_nothing_of_itself():
    ball, below = _ball([0, 0, 0], 0.012), solids.coords(GRID)[1]
    field = solids.without(ball, below, 0.002)
    assert (np.broadcast_to(below, GRID.shape)[field < 0] > 0).all() and (field >= ball - 1e-7).all()
    half = 2 / 3 * np.pi * 0.012**3
    assert half * 0.95 < _volume(field) < half
    assert _volume(solids.without(ball, below, 1e-5)) == pytest.approx(half, rel=0.01)


@with_blender
def test_the_distance_to_a_mesh_is_exact_near_it():
    mesh = sphere(0.012, 60, 120, (0.001, 0.002, 0.003))
    field, exact = solids.distance(mesh, GRID, voxel.voxelize(*mesh, GRID)), _ball([0.001, 0.002, 0.003], 0.012)
    near = np.abs(exact) < GRID.h
    assert np.abs(field - exact)[near].max() < 0.00003
    assert np.abs(field - exact).max() < GRID.h and np.array_equal(field[~near] < 0, exact[~near] < 0)
    V, F = voxel.mesh(field, GRID)
    assert meshops.edge_stats(F) == (0, 0)
    assert meshops.volume(V, F) == pytest.approx(meshops.volume(*mesh), rel=0.002)
