"""Solids by their signed distance (solids.py), against volumes and distances that formulas give."""

import numpy as np
import pytest

from pipeline import meshops, solids, voxel

from .shapes import sphere, with_blender

GRID = solids.lattice([-0.02] * 3, [0.02] * 3)
TILTED = np.linalg.qr(np.array([[1.0, 0.4, -0.2], [0.3, 1.0, 0.5], [-0.1, 0.2, 1.0]]))[0]  # three unit vectors


def _ball(centre, radius):
    return np.sqrt(sum((v - c) ** 2 for v, c in zip(solids.coords(GRID), centre))) - radius


def _volume(field):
    """Of what a signed distance encloses; a voxel on the border counts by the share of it that lies within."""
    return float(np.clip(0.5 - field / GRID.h, 0, 1).sum()) * GRID.h**3


def test_a_lattice_up_to_the_midline_ends_there():
    whole, half = (solids.lattice([-0.0301, 0, 0], [0.01, 0.02, 0.02], midline=m) for m in (False, True))
    assert whole.h == half.h == solids.FINE and whole.origin[0] < -0.0301
    assert whole.centers(0)[-1] > 0.01 and half.centers(0)[-1] == -half.h / 2
    assert whole.lo == half.lo and whole.shape[1:] == half.shape[1:]


def test_a_cone_is_a_frustum_between_two_half_balls():
    start, end, r0, r1 = np.array([-0.008, -0.004, 0.002]), np.array([0.007, 0.006, -0.003]), 0.008, 0.005
    frustum = np.pi * np.linalg.norm(end - start) * (r0**2 + r0 * r1 + r1**2) / 3
    assert _volume(solids.cone(GRID, start, end, r0, r1)) == pytest.approx(
        frustum + 2 * np.pi * (r0**3 + r1**3) / 3, rel=0.01
    )


def test_a_cone_without_length_is_a_ball():
    centre = np.array([0.003, -0.002, 0.001])
    assert np.allclose(solids.cone(GRID, centre, centre + 1e-6, 0.009, 0.009), _ball(centre, 0.009), atol=2e-6)


def test_an_ellipsoid_has_the_size_of_its_radii():
    centre, radii = np.array([0.002, 0.001, -0.003]), np.array([0.005, 0.009, 0.013])
    field = solids.ellipsoid(GRID, centre, radii, TILTED)
    assert _volume(field) == pytest.approx(4 / 3 * np.pi * np.prod(radii), rel=0.01)
    for axis, radius in zip(TILTED, radii):  # its tips lie along its own axes
        inside, outside = (voxel.sample(field, GRID, [centre + axis * (radius + d)])[0] for d in (-0.001, 0.001))
        assert inside < 0 < outside
    assert np.allclose(solids.ellipsoid(GRID, centre, [0.009] * 3, TILTED), _ball(centre, 0.009), atol=2e-6)


def test_an_ellipsoid_placed_on_the_source_goes_with_the_body():
    radii = np.array([0.005, 0.007, 0.009])
    carried = solids.ellipsoid(GRID, [0, 0.002, 0], radii, np.eye(3), lambda x: [v / 1.2 + 0.001 for v in x])
    assert _volume(carried) == pytest.approx(4 / 3 * np.pi * np.prod(radii) * 1.2**3, rel=0.01)
    inside = np.argwhere(carried < 0)
    assert np.allclose(GRID.world(inside).mean(axis=0), (np.array([0, 0.002, 0]) - 0.001) * 1.2, atol=5e-5)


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
    assert np.abs(field - exact)[near].max() < 0.00003  # a twentieth of a voxel
    assert np.abs(field - exact).max() < GRID.h and np.array_equal(field[~near] < 0, exact[~near] < 0)
    V, F = voxel.mesh(field, GRID)
    assert meshops.edge_stats(F) == (0, 0)
    assert meshops.volume(V, F) == pytest.approx(meshops.volume(*mesh), rel=0.002)
