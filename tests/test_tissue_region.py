"""The reference load, by which the flesh shortens as the tissue itself says it has."""

import numpy as np
import pytest

from pipeline.tissue import cage, cells, equilibrium, fibres, region

from .test_tissue_equilibrium import box

LONG, HALF = 0.16, 0.005  # metres, of a bar thin enough to bow out when its ends come together


@pytest.fixture(scope="module")
def bar():
    """A Region of one muscle, a bar that is bound to two bones by its ends."""
    V, F = box([-HALF, 0.0, -HALF], [HALF, LONG, HALF], (2, 24, 2))
    V = V + 0.0004 * np.sin(np.pi * V[:, 1:2] / LONG) * [1, 0, 0]  # so that it knows which way to bow
    own = cage.around(V, F, 0.005)
    low, high = V[:, 1] < 0.001, V[:, 1] > LONG - 0.001
    ends = [np.unique(own.nodes[on]) for on in (low, high)]
    way = fibres.of(own, ends[0], np.setdiff1d(ends[1], ends[0]), tendon=0.0)
    bound = np.where(low, 0, np.where(high, 1, -1))
    body = cells.Cells(own.X, own.corners, own.filled, *region._material(own, way))
    far = box([0.5, 0.0, 0.0], [0.51, 0.01, 0.01], (1, 1, 1))
    bones = [equilibrium.Bone("low", *far), equilibrium.Bone("high", far[0] + [0.1, 0, 0], far[1])]
    soft = equilibrium.Soft("bar", V, F, body, own.nodes, own.share, own.cell, np.full(len(own.X), -1), bound)
    system = equilibrium.System([soft], bones, region.MU, region.REACH)
    return region.Region(system, ["bar"], ["low", "high"], None, {"bar": own}, {"bar": way},
                         evens={"bar": fibres.Even(own, way)}, crossed={"bar": np.array([1.0])})  # fmt: skip


def _come_together(share):
    def path(s):
        T = np.tile(np.eye(4), (2, 1, 1))
        T[1, 1, 3] = -share * s * LONG
        return T

    return path


def test_flesh_whose_ends_come_together_stays_straight_under_the_reference_load(bar):
    system, bowed, path = bar.system, {}, _come_together(0.15)
    for load in (None, region.Taut(bar, bar.none(), [0.0], [90.0])):
        system.begin()
        bar.hold(bar.none())
        s, x, last = list(system.follow(path, system.X, step=0.1, load=load))[-1]
        assert s == 1.0 and last.settled, last.why
        middle = np.abs(system.rest[: system.soft_points, 1] - LONG / 2) < 0.006
        bowed[load is None] = system.points(x, path(1.0))[: system.soft_points][middle, 0].mean()
    assert bowed[False] < 0.2 * bowed[True] and bowed[True] > 0.008
    # it is as much shorter as its ends came together and its tone more, and pulls on both
    flesh = load.r[bar.cages["bar"].kept]
    assert np.median(flesh) == pytest.approx(0.85 * (1 - region.TONE), abs=0.01)
    pull = system.reactions(x, path(1.0))
    assert pull["low"][0][1] > 0 > pull["high"][0][1]


def test_flesh_that_is_longer_than_at_rest_does_nothing_by_itself(bar):
    system, load = bar.system, region.Taut(bar, bar.none(), [0.0], [90.0])
    system.begin()
    bar.hold(bar.none())
    *_, (_, x, last) = system.follow(_come_together(-0.1), system.X, step=0.25, load=load)
    assert last.settled and (load.r > 0.995).all()
    assert load(system.X, 0.0, 1e-3) is None  # at rest nothing asks for a change
    assert load(system.X, 0.1, 1e-3) is not None and load.r.min() > 1 - region.TONE  # and it comes in bit by bit


def test_an_activation_shortens_all_flesh_alike(bar):
    assert np.allclose(bar.under(0.0), 1) and np.allclose(bar.under("passive"), 1)
    assert np.allclose(bar.under(1.0), region.LEAST) and np.allclose(bar.under(0.5), (1 + region.LEAST) / 2)
