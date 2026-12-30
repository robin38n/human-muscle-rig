import numpy as np

from pipeline import meshops, older
from tests import shapes


def _bone(centre):
    half = np.array([0.02, 0.05, 0.035])
    return shapes.box(np.subtract(centre, half), np.add(centre, half))


def _turned(V, degrees, shift):
    a = np.radians(degrees)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return V @ R.T + shift


def test_what_lies_between_two_moved_bones_goes_along():
    low, high = _bone((0, 0.9, 0)), _bone((0, 1.2, 0))
    moved = [(_turned(low[0], 0, [0.01, 0, 0]), low[1]), (_turned(high[0], 0, [0.01, 0.02, 0]), high[1])]
    warp = older.carry([(True, low, moved[0]), (True, high, moved[1])])
    between = warp(np.array([[0.0, 0.9, 0.0], [0.0, 1.05, 0.0], [0.0, 1.2, 0.0]]))
    assert np.allclose(between, [[0.01, 0.9, 0], [0.01, 1.06, 0], [0.01, 1.22, 0]], atol=0.002)


def test_a_bone_is_laid_onto_its_namesake():
    V, F = _bone((0, 1, 0))
    U = _turned(V - [0, 1, 0], 8, [0.012, 1.01, -0.015])
    R, t = older._laid(meshops.one_a_cell(V, F, 0.004)[0], older._Surface(U, F), meshops.one_a_cell(U, F, 0.004)[0])
    assert np.abs(V @ R.T + t - U).max() < 0.002
