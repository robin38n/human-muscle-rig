import functools

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from pipeline import bp3d, eyes, lattice, lids, meshops

from .shapes import needs_source, with_blender

OWN = lids.spec()


def test_the_margins_run_from_corner_to_corner_as_high_as_given():
    upper, lower = lids.margins()
    for line, (at, height) in ((upper, OWN["upper"]), (lower, OWN["lower"])):
        assert np.allclose(line[[0, -1]], [OWN["inner"][:2], OWN["outer"][:2]])
        assert np.interp(at, *line.T) == pytest.approx(height, abs=1e-5)
    assert (upper[1:-1, 1] > lower[1:-1, 1]).all() and (np.diff(upper[:, 0]) > 0).all()
    one, other = (np.arctan2(*np.abs(line[j] - line[k])[::-1]) for line, j, k in ((upper, 0, 40), (lower, 0, 40)))
    assert 30 < np.degrees(one + other) < 60


def test_the_look_is_calm():
    rim, over, under = eyes.shape()["limbus"], *(abs(np.interp(0, *line.T)) for line in lids.margins())
    assert 0.001 < rim - over < 0.002
    assert 0 < rim - under < 0.0005
    assert OWN["inner"][1] < OWN["outer"][1]
    assert 0.026 < np.linalg.norm(OWN["outer"] - OWN["inner"]) < 0.029


def test_the_opening_is_measured_from_its_margins():
    upper, _ = lids.margins()
    middle = upper[400]
    way = np.array([-(upper[401] - upper[399])[1], (upper[401] - upper[399])[0]])
    way /= np.linalg.norm(way)
    off = np.array([-0.002, -0.0005, 0, 0.0005, 0.002])
    assert np.allclose(lids.opening(middle + off[:, None] * way), -off, atol=2e-5)
    assert lids.opening(np.array([[0.05, 0.0]]))[0] < -0.03
    assert lids.opening(OWN["inner"][:2] + [[0.001, 0.0001]])[0] > 0


def test_the_skin_of_the_lids_is_read_off_its_net_as_scipy_reads_it():
    rng = np.random.default_rng(1)
    axes = np.sort(rng.random(30)), np.sort(rng.random(20))
    values, points = rng.normal(size=(30, 20)), rng.random((40, 50, 2)) * 1.2 - 0.1
    points[0, :30] = np.stack([axes[0], axes[1][np.arange(30) % 20]], axis=1)
    expected = RegularGridInterpolator(axes, values, bounds_error=False)(points)
    assert np.allclose(lids.on_net(axes, values, points), expected, rtol=0, atol=1e-14, equal_nan=True)
    assert 0 < np.isnan(expected).sum() < expected.size


def _off_eye(P):
    return np.minimum(*eyes._distances(lids.back(P).T))


def test_the_face_between_the_lids_is_the_eye_s_and_closes_its_corners():
    P = np.array([[0, 0], [0.004, 0.001], [-0.005, -0.001], [0.009, 0.001]])
    off = _off_eye(np.c_[P, lids.face(P)])
    assert np.allclose(off, lids.OVER_EYE, atol=5e-5)
    ends = np.array([OWN["inner"][:2], OWN["outer"][:2]])
    assert np.allclose(lids.face(ends), [OWN["inner"][2] - 0.0005, OWN["outer"][2] - 0.0005], atol=2e-4)


@functools.cache
def _made():
    return lids.Lids(*bp3d.load(*lattice.SKIN))


@needs_source
@with_blender
def test_a_lid_lies_on_the_eye_as_thick_as_lids_are():
    upper, lower = lids.margins()
    for line, way in ((upper, 1), (lower, -1)):
        for off, least, most in ((0.001, 0.0016, 0.0024), (0.0025, 0.0021, 0.0034)):
            P = np.array([[x, np.interp(x, *line.T) + way * off] for x in np.linspace(-0.006, 0.007, 14)])
            thick = _off_eye(np.c_[P, _made().height(P)])
            assert (least < thick).all() and (thick < most).all(), (way, off, thick * 1000)


@needs_source
@with_blender
def test_a_centimetre_off_the_lids_the_skin_is_the_source_s():
    made = _made()
    V, F = made.skin()
    new = np.unique(F[F.min(axis=1) >= len(made.V)])
    beyond = new[lids.beyond(lids.place(V[new])) > lids.EDGE[1]]
    find = meshops.triangle_tree(made.V, made.F).find_nearest
    assert len(beyond) > 100 and max(find(p)[3] for p in V[beyond]) < 1e-5
    assert np.array_equal(V[: len(made.V)], made.V)
    left = lids.place(V[F[F.max(axis=1) < len(made.V)]].mean(axis=1))
    assert not ((lids.opening(left) > 0) & (left[:, 2] > -0.012)).any()
