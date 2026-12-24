"""The relief that the skin takes from the source's and from the muscle beneath (pipeline/relief.py)."""

import numpy as np

from pipeline import relief, voxel

from .shapes import box

HIGH = 0.0008  # metres of the ridges below


def _flank(ridges, gone=1.0, lo=(-0.2, 0.0, -0.1)):
    """The relief of a flank at x = -0.10 that stands out by `ridges(y)` metres, for a skin that lies 5 mm within it, at
    heights along it: (heights, points, ways out, the source)."""
    grid = voxel.Grid.around(lo, [0.0, 0.4, 0.1], 0.00125, pad=0)
    x, y, _ = np.meshgrid(*(grid.centers(axis) for axis in range(3)), indexing="ij", sparse=True)
    off = np.broadcast_to(-0.10 - ridges(y) - x, grid.shape).astype(np.float32)
    heights = np.linspace(0.1, 0.3, 401)
    V = np.stack([np.full(401, -0.095), heights, np.zeros(401)], axis=1)
    return heights, V, np.tile([-1.0, 0.0, 0.0], (401, 1)), relief.Source(off, np.full(grid.shape, gone), grid)


def _ridged(long, gone=1.0):
    """That of ridges `long` metres apart up and down it, over a bulge by 3 mm over 40 cm."""
    y, V, N, skin = _flank(lambda y: 0.003 * np.sin(np.pi * y / 0.4) + HIGH * np.cos(2 * np.pi * y / long), gone)
    return y, *skin(V, N)


def _waves(y, long, values):
    """What of the values goes up and down as ridges so far apart do, and what a quarter of the way after them."""
    waves = np.stack([np.cos(2 * np.pi * y / long), np.sin(2 * np.pi * y / long), np.ones(len(y))], axis=1)
    return np.linalg.lstsq(waves, values, rcond=None)[0][:2]


def _share(long):
    """How much of ridges so far apart are its short forms."""
    y, rise, _ = _ridged(long)
    return _waves(y, long, rise)[0] / HIGH


def test_the_short_forms_are_the_furrows_between_muscles_and_neither_the_lattice_s_steps_nor_the_body_s_form():
    assert min(_share(0.03), _share(0.04), _share(0.05)) > 0.55
    assert _share(0.008) < 0.1 and _share(0.2) < 0.1
    y, rise, _ = _ridged(0.02)
    assert abs(rise.mean()) < 1e-4  # nor the bulge by 3 mm over 40 cm


def test_the_light_goes_with_the_relief():
    y, rise, tilt = _ridged(0.02)
    slope = -2 * np.pi / 0.02 * _waves(y, 0.02, rise)[0]
    assert np.isclose(_waves(y, 0.02, tilt[:, 1])[1], slope, rtol=0.15)
    assert np.allclose(tilt[:, 0], 0)  # it turns the normal along the skin alone


def test_where_the_skin_is_still_the_source_s_or_looks_another_way_nothing_is_added():
    assert not _ridged(0.02, gone=0.0)[1].any()
    skin = _flank(lambda y: HIGH * np.cos(2 * np.pi * y / 0.02))[3]
    V = np.array([[-0.095, 0.2, 0.0], [0.095, 0.2, 0.0], [-0.095, 0.2, 0.0], [-0.07, 0.2, 0.0]])
    rise, _ = skin(V, np.array([[-1.0, 0, 0], [1, 0, 0], [0, 0, 1], [-1, 0, 0]]))
    assert rise[0] > 0.0003 and np.isclose(rise[0], rise[1])  # alike on both sides
    assert rise[2] == 0 and rise[3] == 0  # square to the source's skin, and 3 cm off it


def test_beside_a_fold_where_the_source_s_arm_lies_against_its_trunk_there_is_none():
    skin = _flank(lambda y: HIGH * np.cos(2 * np.pi * y / 0.04) - 0.02 * np.exp(-(((y - 0.2) / 0.008) ** 2)))[3]
    V = np.array([[-0.1, y, 0.0] for y in (0.19, 0.21, 0.28, 0.12)])
    rise, _ = skin(V, np.tile([-1.0, 0.0, 0.0], (4, 1)))
    assert not rise[:2].any() and (np.abs(rise[2:]) > 0.0003).all()


def test_the_whole_relief_of_the_source_keeps_its_volume_and_loses_where_it_lies():
    """A muscle that bulges by 6 mm over 12 cm, on a skin 9 mm farther out than the source's."""
    y, V, N, skin = _flank(lambda y: 0.006 * np.exp(-(((y - 0.2) / 0.03) ** 2)))
    off, counts = skin.over(V - [0.014, 0, 0], N)
    assert np.allclose(counts, 1) and np.isclose(off[200], -0.003, atol=3e-4) and np.isclose(off[0], -0.009, atol=3e-4)

    def evened(values, metres):
        kernel = np.exp(-0.5 * ((np.arange(-400, 401) * (y[1] - y[0])) / metres) ** 2)
        kernel /= kernel.sum()
        wide = np.concatenate([values[:1].repeat(400, axis=0), values, values[-1:].repeat(400, axis=0)])
        return np.stack([np.convolve(column, kernel, "valid") for column in wide.T], axis=1)

    level = relief.level(evened, (off < -0.006).astype(float), off)
    whole = off - level
    assert 0.004 < whole[200] - whole[[0, -1]].mean() < 0.0062 and np.abs(level + 0.009).max() < 0.002


def test_the_belly_shows_the_furrows_of_the_muscle_beneath():
    """Two plates 14 mm apart, as the two bellies of a muscle, under a skin that lies 7 mm over them."""
    P, F = box((-0.15, 0.0, -0.02), (-0.007, 0.3, 0.0))
    Q, G = box((0.007, 0.0, -0.02), (0.15, 0.3, 0.0))
    P, F = np.concatenate([P, Q]), np.concatenate([F, G + len(P)])
    V = np.array([[x, 0.15, 0.007] for x in (0.0, -0.024, 0.024, -0.006, 0.1)])
    N = np.tile([0.0, 0.0, 1.0], (5, 1))
    rise, tilt = relief.Beneath(P, F, V)(V, N)
    assert rise[0] < -0.0001 < 0 < rise[1] == rise[2]  # alike on both sides, to the last bit
    assert tilt[3, 0] < -0.02 and np.allclose(tilt[:, 2], 0)
    assert not relief.Beneath(P, F, V)(V, -N)[0].any()  # it looks forwards


def test_no_furrow_goes_deeper_and_no_bulge_higher_than_it_may():
    asked = np.array([-0.004, -0.0005, 0.0005, 0.02])
    taken = asked * relief.within(asked, np.full(4, 0.001), np.full(4, 0.005))
    assert -0.001 < taken[0] < -0.0009 and np.allclose(taken[1:3], asked[1:3], rtol=0.02) and 0.0049 < taken[3] < 0.005
