"""The map from BodyParts3D 3.0 onto 4.0 (older.py), on small shapes instead of the releases."""

import numpy as np

from pipeline import older
from tests import shapes


def _bone(centre):
    """A box longer than wide and wider than deep, so that it fits onto itself one way only."""
    half = np.array([0.02, 0.05, 0.035])
    return shapes.box(np.subtract(centre, half), np.add(centre, half))


def _turned(V, degrees, shift):
    a = np.radians(degrees)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return V @ R.T + shift


def test_what_lies_between_two_moved_bones_goes_along(monkeypatch):
    low, high = _bone((0, 0.9, 0)), _bone((0, 1.2, 0))
    moved = [(_turned(low[0], 0, [0.01, 0, 0]), low[1]), (_turned(high[0], 0, [0.01, 0.02, 0]), high[1])]
    monkeypatch.setattr(older, "_shared_parts", lambda: iter([(True, low, moved[0]), (True, high, moved[1])]))
    older.carry.cache_clear()
    try:
        between = older.carry()(np.array([[0.0, 0.9, 0.0], [0.0, 1.05, 0.0], [0.0, 1.2, 0.0]]))
    finally:
        older.carry.cache_clear()
    assert np.allclose(between, [[0.01, 0.9, 0], [0.01, 1.06, 0], [0.01, 1.22, 0]], atol=0.002)


def test_a_bone_is_laid_onto_its_namesake():
    V, F = _bone((0, 1, 0))
    U = _turned(V - [0, 1, 0], 8, [0.012, 1.01, -0.015])
    R, t = older._laid(older._spread(V, F, 0.004)[0], older._Surface(U, F), older._spread(U, F, 0.004)[0])
    assert np.abs(V @ R.T + t - U).max() < 0.002
