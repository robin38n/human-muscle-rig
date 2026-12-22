"""The lids (lids.py): their margins where catalog/sheets.yaml has them, lying on the eye as thick as lids are, and
passing into the skin of the source."""

import functools

import numpy as np
import pytest

from pipeline import bp3d, eyes, geometry, lids, meshops

from .shapes import needs_source, with_blender

OWN = lids.spec()


def test_the_margins_run_from_corner_to_corner_as_high_as_given():
    upper, lower = lids.margins()
    for line, (at, height) in ((upper, OWN["upper"]), (lower, OWN["lower"])):
        assert np.allclose(line[[0, -1]], [OWN["inner"][:2], OWN["outer"][:2]])
        assert np.interp(at, *line.T) == pytest.approx(height, abs=1e-5)
    assert (upper[1:-1, 1] > lower[1:-1, 1]).all() and (np.diff(upper[:, 0]) > 0).all()
    one, other = (np.arctan2(*np.abs(line[j] - line[k])[::-1]) for line, j, k in ((upper, 0, 40), (lower, 0, 40)))
    assert 30 < np.degrees(one + other) < 60  # the corners are pointed: measured, 36 to 39 degrees


def test_the_look_is_calm():
    rim, over, under = eyes.shape()["limbus"], *(abs(np.interp(0, *line.T)) for line in lids.margins())
    assert 0.001 < rim - over < 0.002  # the upper lid covers a millimetre or two of the iris
    assert 0 < rim - under < 0.0005  # the lower one touches its edge
    assert OWN["inner"][1] < OWN["outer"][1]
    assert 0.026 < np.linalg.norm(OWN["outer"] - OWN["inner"]) < 0.029  # KES: 28.6 mm (1.8) in men


def test_the_opening_is_measured_from_its_margins():
    upper, _ = lids.margins()
    middle = upper[400]
    way = np.array([-(upper[401] - upper[399])[1], (upper[401] - upper[399])[0]])
    way /= np.linalg.norm(way)
    off = np.array([-0.002, -0.0005, 0, 0.0005, 0.002])
    assert np.allclose(lids.opening(middle + off[:, None] * way), -off, atol=2e-5)
    assert lids.opening(np.array([[0.05, 0.0]]))[0] < -0.03
    corner = OWN["inner"][:2] + [[0.001, 0.0001]]  # the caruncle is no part of the eye that is seen
    assert lids.opening(corner)[0] > 0 > lids.white(corner)[0] and lids.white(np.zeros((1, 2)))[0] > 0.004


def test_the_face_between_the_lids_is_the_eye_s_and_closes_its_corners():
    P = np.array([[0, 0], [0.004, 0.001], [-0.005, -0.001], [0.009, 0.001]])
    off = eyes.distance(lids.back(np.c_[P, lids.face(P)]).T)
    assert np.allclose(off, lids.OVER_EYE, atol=5e-5)
    ends = np.array([OWN["inner"][:2], OWN["outer"][:2]])
    assert np.allclose(lids.face(ends), [OWN["inner"][2] - 0.0005, OWN["outer"][2] - 0.0005], atol=2e-4)


@functools.cache
def _made():
    return lids.Lids(*bp3d.load(*geometry.SKIN))


@needs_source
@with_blender
def test_a_lid_lies_on_the_eye_as_thick_as_lids_are():
    upper, lower = lids.margins()
    for line, way in ((upper, 1), (lower, -1)):
        for off, least, most in ((0.001, 0.0016, 0.0024), (0.0025, 0.0021, 0.0034)):
            P = np.array([[x, np.interp(x, *line.T) + way * off] for x in np.linspace(-0.006, 0.007, 14)])
            thick = eyes.distance(lids.back(np.c_[P, _made().height(P)]).T)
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
    assert np.array_equal(V[: len(made.V)], made.V)  # its own points first and where they were
    left = lids.place(V[F[F.max(axis=1) < len(made.V)]].mean(axis=1))
    assert not ((lids.opening(left) > 0) & (left[:, 2] > -0.012)).any()  # nothing of its rim is left before the eye


@needs_source
@with_blender
def test_the_mesh_of_the_finished_skin_has_its_edges_along_the_margins():
    P, F, rim = _made().mesh()
    a, b, c = P[F].transpose(1, 0, 2)
    assert (np.cross(b - a, c - a)[:, 2] < 0).all()  # as a mirror image has it: no face folds over another
    edges = meshops.rim(F, len(P))
    assert {tuple(e) for e in edges.tolist()} == set(zip(rim.tolist(), np.roll(rim, -1).tolist()))
    within = lids.opening(P)
    crossing = (within[F] > 1e-6).any(axis=1) & (within[F] < -1e-6).any(axis=1)
    assert not crossing.any() and (np.abs(within) < 1e-6).sum() == 2 * lids.COLUMNS
    assert eyes.distance(lids.back(P).T).min() > 0.0002  # all of it before the eye
    assert len(F) < 1300
