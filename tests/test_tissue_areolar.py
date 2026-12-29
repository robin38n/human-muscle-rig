"""What lies between neighbours: it closes what parts, and lets them glide."""

import numpy as np
import pytest

from pipeline.tissue import areolar, equilibrium

from .test_tissue_equilibrium import MU, box, moved, soft

GAP = 0.001


@pytest.fixture
def pair():
    """A flat muscle over a wide plate of bone, a millimetre off it: (System, its Areolar)."""
    V, F = box([0.001, 0.001, GAP], [0.079, 0.021, 0.009], (12, 3, 1))
    ends = lambda X: np.where((X[:, 0] < 0.012) | (X[:, 0] > 0.068), 0, -1)  # noqa: E731
    muscle = soft("muscle", V, F, 0.008, ends)
    held = equilibrium.Bone("held", *box([0.0, 0.0, 0.05], [0.01, 0.01, 0.06], (1, 1, 1)))
    plate = equilibrium.Bone("plate", *box([-0.06, -0.06, -0.01], [0.14, 0.08, 0.0], (20, 14, 1)))
    system = equilibrium.System([muscle], [held, plate], MU, 0.0003)
    system.areolar = areolar.Areolar(system.on, system.rest, 1, [0, 1, 2], np.ones(len(system.rest), bool))
    return system, system.areolar


def _off(system, way):
    """The points with the plate moved, and the Pull there."""
    P = system.points(system.X, moved((0, 0, 0), way)(1.0))
    system.areolar.look(P)
    return P, system.areolar.glide(P)


def test_a_neighbour_that_parts_is_drawn_by_the_pressure_over_the_surface_that_faced_it(pair):
    system, between = pair
    P, pull = _off(system, (0, 0, 0))
    assert pull.pressed(P)[0] == 0 and not pull.pressed(P)[1].any()  # nothing at rest
    assert (system.rest[between.points, 2] == GAP).all()
    for part in (0.003, 0.007):  # and no more where the gap is wider
        P, pull = _off(system, (0, 0, -part))
        _, g, _ = pull.pressed(P)
        # its corners look aside too much to count wholly
        assert -g[:, 0].sum(0) == pytest.approx([0, 0, -areolar.PULL * 0.078 * 0.020], rel=0.02, abs=1e-9)
        assert not g[:, 1:].any()  # the neighbour feels nothing of it but what is on its own surface
    P, pull = _off(system, (0, 0, -areolar.FAR - 0.001))
    assert not len(pull.pairs)


def test_nothing_holds_neighbours_against_gliding(pair):
    system, _ = pair
    P, pull = _off(system, (0, 0, -0.004))
    energy = pull.pressed(P)[0]
    for way in ((0.013, 0.007, -0.004), (-0.021, 0.0, -0.004)):
        Q = system.points(system.X, moved((0, 0, 0), way)(1.0))
        its = system.areolar.glide(Q)  # it finds the nearest place face by face from the last one
        assert its.pressed(Q)[0] == pytest.approx(energy, rel=1e-9)
        assert np.abs(its.pressed(Q)[1][:, 0, :2]).max() < 1e-9 * areolar.PULL
        assert np.abs(its.faces - pull.faces).max() > 0.004  # by now another face


def test_each_pull_glides_as_far_as_when_every_point_is_checked_on_every_stride(pair, monkeypatch):
    system, between = pair
    P, _ = _off(system, (0, 0, -0.004))
    which, face, _ = between.pulls
    P[between.points[which], 0] += 0.009 * (np.arange(len(face)) % 4)  # some stay, some cross several faces
    start = face.copy()
    together = between.glide(P)
    end = face.copy()
    face[:] = start
    strides = areolar.STRIDES
    monkeypatch.setattr(areolar, "STRIDES", 1)
    for step in range(strides):
        one = between.glide(P)
        if step == 0:
            assert (face == start).any() and (face != end).any()
    assert np.array_equal(face, end)
    assert np.array_equal(together.faces, one.faces)


def test_what_draws_neighbours_together_has_the_forces_and_the_stiffness_that_its_energy_asks_for(pair):
    system, _ = pair
    rng = np.random.default_rng(2)
    P, pull = _off(system, (0, 0, -0.0006))  # over which it is still coming in
    P = P + rng.normal(size=P.shape) * 1e-4
    D, h = rng.normal(size=P.shape) * 1e-4, 1e-3
    along = lambda P: np.einsum("mj,mj->", pull.pressed(P, False)[1][:, 0], D[pull.pairs[:, 0]])  # noqa: E731
    energy, _, H = pull.pressed(P)
    assert energy > 0
    ahead, back = (pull.pressed(P + s * h * D, False)[0] for s in (1, -1))
    assert (ahead - back) / (2 * h) == pytest.approx(along(P), rel=1e-5)
    own = D[pull.pairs[:, 0]]
    bends = (along(P + h * D) - along(P - h * D)) / (2 * h)
    assert np.einsum("mi,mij,mj->", own, H[:, :3, :3], own) == pytest.approx(bends, rel=1e-4)
    assert np.linalg.eigvalsh(H).min() > -1e-9 * np.abs(H).max() and not H[:, 3:].any()
    goes = np.zeros(len(P), bool)
    goes[pull.pairs[0, 0]] = True
    part = pull.part(goes, np.arange(len(P)))
    assert len(part.pairs) == 1 and pull.part(np.zeros(len(P), bool), np.arange(len(P))) is None
    assert np.array_equal(part.pressed(P)[1], pull.pressed(P)[1][:1])


def test_a_slack_muscle_follows_the_bone_that_it_lay_on(pair):
    system, between = pair
    path, gap = moved((0, 0, 0), (0, 0, -0.004)), {}
    for own in (None, between):
        system.areolar = own
        system.begin()
        *_, (s, x, last) = system.follow(path, system.X, step=0.25)
        assert s == 1.0 and last.settled, last.why
        P = system.points(x, path(1.0))
        middle = np.flatnonzero((np.abs(system.rest[:, 0] - 0.04) < 0.01) & (system.rest[:, 2] == GAP))
        gap[own is None] = (P[middle, 2] + 0.004).mean()
    assert gap[True] == pytest.approx(GAP + 0.004, abs=2e-4) and gap[False] < 0.6 * gap[True]
    assert system.reactions(x, path(1.0))["held"][0][2] < -0.1  # its ends are held against that
