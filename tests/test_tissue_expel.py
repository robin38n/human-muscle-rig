from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import meshops
from pipeline.tissue import equilibrium, expel, measure, touch

from .evaluated import layer
from .test_tissue_equilibrium import MU, box, soft

ANCHOR = [-0.06, -0.01, 0.0], [-0.04, 0.04, 0.02], (1, 1, 1)
ABOVE = [-0.02, 0.0, 0.03], [0.02, 0.03, 0.04], (1, 1, 1)
PLATE = [0.0, -0.01, -0.002], [0.03, 0.04, 0.0004]


def ridge():
    V, F = box([-0.0015, -0.01, -0.012], [0.0015, 0.04, 0.0005], (1, 16, 4))
    V[V[:, 2] > 0.0004, 0] *= 0.05
    return V, F


def beside(X):
    return np.where(X[:, 0] < -0.0165, 0, -1)


def over(X):
    return np.where(X[:, 2] > 0.013, 0, -1)


CASES = {
    "a plate deep in a block": (([-0.0305, 0.0005, 0.002], [0.0155, 0.0295, 0.014], (5, 3, 2)), 0.008, beside, ANCHOR,
                                box(*PLATE, (10, 10, 1)), 0.0045, 0),
    "a block on a blade": (([-0.0195, 0.0005, 0.002], [0.0195, 0.0295, 0.018], (4, 3, 2)), 0.008, over, ABOVE,
                           box([-0.00125, -0.01, -0.015], [0.00125, 0.04, 0.0005], (1, 12, 6)), 0.0045, 0),
    "a thin sheet on a plate": (([-0.0295, 0.0005, 0.002], [0.0155, 0.0295, 0.0055], (6, 3, 1)), 0.006, beside, ANCHOR,
                                box(*PLATE, (10, 10, 1)), 0.0032, 0.0022),
    "a tip that hangs over": (([-0.0255, 0.0005, 0.001], [0.0085, 0.0295, 0.0055], (5, 3, 1)), 0.006, beside, ANCHOR,
                              box(*PLATE, (10, 16, 1)), 0.0026, 0.0008),
    "a block on a sharp ridge": (([-0.0195, 0.0005, 0.002], [0.0195, 0.0295, 0.018], (4, 3, 2)), 0.008, over, ABOVE,
                                 ridge(), 0.0032, 0),
}  # fmt: skip


@pytest.mark.parametrize("name", CASES)
def test_it_comes_out_on_one_side(name):
    flesh, side, hold, to, bone, up, sags = CASES[name]
    block = soft("block", *box(*flesh), side, hold)
    bones = [equilibrium.Bone("anchor", *box(*to)), equilibrium.Bone("rim", *bone)]
    s, T = equilibrium.System([block], bones, MU, 0.0003), np.tile(np.eye(4), (2, 1, 1))
    T[1, 2, 3] = up
    x = s.placed(T)[0].copy()
    if sags:
        x[:, 2] -= sags * np.clip((x[:, 0] + 0.003) / 0.012, 0, 1)
    P, none = s.points(x, T), np.zeros(len(s.on.faces), bool)
    s.on.bare = s.on.rigid[s.on.faces[:, 0]] > 0
    s.meet(none, P)
    assert s.on.bare.any() and s.out is not None
    crossings = s.through
    assert not s.uncover(none, P)
    assert s.through == crossings
    _, inverse = np.unique(s.out.pairs[:, :3], axis=0, return_inverse=True)
    for k in range(inverse.max() + 1):
        ways = s.out.ways[inverse == k]
        assert (ways @ ways.T).min() > 0
    x, report = s._cleared(x, T, 1.0, none, None, None)
    s.cover(none)
    assert report.settled and not len(measure.crossings(s.on, s.points(x, T)))


@pytest.mark.parametrize("steps, residual, comes", [(None, 2e-5, True), (None, 0.5, False), (7, 2e-5, False)])
def test_a_rest_that_runs_out_of_steps_goes_on_from_where_it_is_if_little_is_left(steps, residual, comes):
    asked = []

    def settle(x, T, at, most, force, move, load, joint):
        asked.append((most, force, move))
        short = len(asked) == 1
        said = equilibrium.Report(at, not short, "", (steps or most) if short else 3, residual if short else 0.0)
        return x + 1, said

    nothing = SimpleNamespace(bare=np.zeros(1, bool))
    s = SimpleNamespace(by=(), given=(), through=0, met=None, on=nothing, settle=settle, points=lambda x, T: x,
                        uncover=lambda *_: False, _draw_out=lambda *_: None)  # fmt: skip
    x, report = equilibrium.System._cleared(s, 0, None, 1.0, np.zeros(1, bool), None, None)
    assert report.settled == comes and x == len(asked) == (2 if comes else 1)
    assert asked[-1] == (equilibrium.AFTER, equilibrium.FORCE, equilibrium.MOVE)


def test_a_rim_that_only_grazes_another_is_drawn_out_by_its_edges():
    V, F = box([-0.0195, 0.0005, 0.002], [0.0195, 0.0295, 0.018], (4, 3, 2))
    V[V[:, 2] < 0.0021, 0] *= 0.02
    W, G = box([-0.02, 0.0118, -0.012], [0.02, 0.0148, 0.0022], (8, 1, 4))
    W[W[:, 2] > 0.0021, 1] = 0.0133 + 0.02 * (W[W[:, 2] > 0.0021, 1] - 0.0133)
    block, bones = soft("block", V, F, 0.008, over), [equilibrium.Bone("anchor", *box(*ABOVE)), None]
    bones[1] = equilibrium.Bone("rim", W, G)
    s, T = equilibrium.System([block], bones, MU, 0.0003), np.tile(np.eye(4), (2, 1, 1))
    x = s.placed(T)[0]
    P, none = s.points(x, T), np.zeros(len(s.on.faces), bool)
    s.on.bare = s.on.rigid[s.on.faces[:, 0]] > 0
    s.uncover(none, P)
    s._draw_out(P, none)
    assert s.through and s.out is None
    s._draw_out(P, none, 1.0, s.met)
    assert len(s.out.pairs) and np.allclose(s.out.shares[:, :3].sum(1), 1) and (s.out.ways[:, 2] > 0.5).all()
    a, b, c = np.moveaxis(P[s.out.pairs[:, :3]], 1, 0)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    assert np.allclose(s.out.firm, area * equilibrium.CONTACT * s.stress / expel.CLEAR)
    x, report = s._cleared(x, T, 1.0, none, None, None)
    s.cover(none)
    assert report.settled and not len(measure.crossings(s.on, s.points(x, T)))


def test_a_short_graze_is_drawn_even_when_the_same_edge_is_drawn_elsewhere():
    block = box([-0.015, -0.01, 0], [0.015, 0.01, 0.008], (1, 1, 1))
    ridges = [box([a, -0.014, -0.008], [b, 0.014, 0.0002], (1, 5, 1)) for a, b in [(-0.005, -0.004), (0.002, 0.01)]]
    P, F = meshops.merge([block, *ridges])
    bone = np.arange(len(P)) >= len(block[0])
    on = touch.Surfaces.of(P, F, bone, bone, np.full((len(P), 1), -1), np.full(len(P), 0.0003))
    late, closed = bone[F[:, 0]], np.zeros(len(F), bool)
    found = measure.crossings(on, P)
    regular = expel.places(on, P, late, closed, MU)
    out = expel.places(on, P, late, closed, MU, found=found[::-1])

    def across(draw):
        return (P[draw.pairs[:, :3], 0] * draw.shares[:, :3]).sum(1)

    assert (across(regular) > 0).all()
    x = across(out)
    assert np.array_equal(x[x > 0], across(regular))
    assert np.allclose(x[x < 0], [-0.0045] * 6)
    assert (out.ways[x < 0, 2] > 0).all()
    bottom = (P[out.pairs[:, :3], 2] == 0).all(1)
    area = 0.03 * 0.02 / 2
    assert np.allclose(out.firm[bottom] * expel.CLEAR / MU, area / (len(expel._spread(expel.SIDE)) + 2))


@pytest.mark.parametrize("last", [1, 0], ids=["still caught", "out in the end"])
def test_the_last_rest_is_drawn_no_harder_than_at_first(monkeypatch, last):
    s, rests = object.__new__(equilibrium.System), []
    s.on = SimpleNamespace(bare=np.array([True]))

    def uncover(parted, P, tight):
        s.through = last if rests else 1
        return False

    monkeypatch.setattr(equilibrium, "DRAWN", 1)
    s.points = lambda x, T: x
    s.uncover, s._draw_out = uncover, lambda P, closed, times=1.0, found=None: setattr(s, "out", times)
    s.settle = lambda x, T, at, most, force, *_: rests.append((force, s.out)) or (x, equilibrium.Report(at, True))
    s._cleared(None, None, 1.0, np.array([False]), None, None)
    assert rests[-1] == (equilibrium.FORCE, 1.0) and s.out == 1.0


@pytest.mark.parametrize("release", ["never", "pressure", "last"])
def test_a_fold_left_after_strict_balance_gets_another_bounded_attempt(release):
    s = object.__new__(equilibrium.System)
    s.on = SimpleNamespace(bare=np.array([True]))
    s.points = lambda x, T: x
    s._draw_out = lambda P, closed, times=1.0, found=None: setattr(s, "out", times)
    rests = []

    def uncover(parted, P, tight):
        s.through = int(not P)
        return False

    def settle(x, T, at, most, force, *_):
        retry = any(f == equilibrium.FORCE for f, _ in rests)
        rests.append((force, s.out))
        released = release == "pressure" and retry and s.out == equilibrium.HARDEST
        if release == "last":
            released = sum(f == equilibrium.FORCE for f, _ in rests) == equilibrium.LAST
        return x or released, equilibrium.Report(at, True)

    s.uncover, s.settle = uncover, settle
    free, report = s._cleared(False, None, 1.0, np.array([False]), None, None)
    assert free is report.settled is (release != "never")
    assert s.through == int(not free)
    assert free or "crossing" in report.why
    assert [factor for force, factor in rests if force == equilibrium.FORCE] == [1.0] * (
        2 if release == "pressure" else equilibrium.LAST
    )
    assert rests[-1] == (equilibrium.FORCE, 1.0)


def test_a_contact_given_up_in_a_joint_is_restored_before_the_last_rest():
    flesh, side, hold, to, *_ = CASES["a block on a blade"]
    block = soft("block", *box(*flesh), side, hold)
    plate = box([-0.02, -0.01, -0.02], [0.02, 0.04, 0.003], (1, 1, 1))
    bones = [equilibrium.Bone("anchor", *box(*to)), equilibrium.Bone("plate", *plate)]
    s, T = equilibrium.System([block], bones, MU, 0.0003), np.tile(np.eye(4), (2, 1, 1))
    x, P = s.placed(T)
    point = int(P[: s.soft_points, 2].argmin())
    s.on.gives[point] = True
    given = equilibrium.Given(0.5, ("block", "plate"), [point, *s.on.faces[-1]], 1e-6, MU, joint=True)
    assert len(measure.crossings(s.on, P))
    s.begin([given])
    assert not len(measure.crossings(s.on, P))
    x, report = s._cleared(x, T, 1.0, np.zeros(len(s.on.faces), bool), None, None)
    assert report.settled and s.given == [given]
    s.begin()
    assert not len(measure.crossings(s.on, s.points(x, T)))


@pytest.mark.parametrize("native", [False, True])
def test_pressure_at_a_sharp_edge_uses_the_whole_bone_and_the_area_at_rest(native, monkeypatch):
    from pipeline.tissue import areolar

    if not native:
        monkeypatch.setattr(areolar, "_facing", lambda: None)
        monkeypatch.setattr(measure, "_rays", lambda: None)
    V, F = box([0.0, 0.0, 0.0], [0.01, 0.01, 0.01], (1, 1, 1))
    V[:, 0] += 4 * V[:, 1]
    F = F[np.argsort(V[F, 1].max(1), kind="stable")]
    X = np.array([[0.005, 0.0, 0.003], [0.006, 0.0, 0.003], [0.005, 0.0, 0.004]])
    P = np.concatenate([X, V])
    faces = np.concatenate([[[0, 1, 2]], F + 3])
    body = (np.arange(len(P)) >= 3).astype(np.int64)
    on = SimpleNamespace(faces=faces, body=body, rigid=body, tied=np.full((len(P), 1), -1))
    area = meshops.face_areas(P, faces)
    press = expel.Pressure(on, P, body[faces[:, 0]] > 0, area, MU)
    P[:3, 0] -= 0.007
    P[:3, 1] = 0.001
    assert press.at(P) is None
    P[:3] = X
    P[2, 2] += 0.001
    for height in (0.00055, -0.5 * expel.CLEAR):
        P[:3, 1] = height
        out = press.at(P)
        assert np.allclose(out.ways, [0.0, -1.0, 0.0])
        assert out.firm.sum() == pytest.approx(MU * area[0] / expel.CLEAR)
        _, g, H = layer(out, P)
        assert np.allclose(g.sum(0), 0.0)
        assert g[:3, 1].sum() == pytest.approx(MU * area[0] * (1 + height / expel.CLEAR))
        assert np.allclose(H, np.swapaxes(H, 1, 2))
    P[:3, 1] = -2 * expel.CLEAR
    assert press.at(P) is None


@pytest.mark.parametrize("slope", [0.1, 0.3, 0.8])
def test_pressure_has_one_direction_where_two_bone_faces_are_equally_near(slope):
    V = np.array([[0, -1, 0], [0, 1, 0], [-1, 0, slope], [1, 0, slope]])
    F = np.array([[0, 1, 2], [1, 0, 3]])
    press = expel.Creases(V, F, np.array([1, 0]))
    d = expel.CLEAR / 3
    normal = np.array([[slope, 0, 1], [-slope, 0, 1]]) / np.hypot(slope, 1)
    X = np.array([[0, 0, d * np.hypot(slope, 1)]] * 2)
    face, depth = np.array([0, 1]), np.full(2, -d)
    Q = meshops.on_triangles(X, V[F])
    np.testing.assert_allclose(X - Q, d * normal, atol=1e-14)
    out = press.outward(V, face, normal, Q, depth)
    np.testing.assert_allclose(out, [[0, 0, 1]] * 2, atol=1e-12)
    tangent = np.array([[-1, 0, slope], [1, 0, slope]]) / np.hypot(slope, 1)
    across = Q + slope * expel.CLEAR * tangent / 2
    near = press.outward(V, face, normal, across, depth)
    assert np.all((np.abs(near[:, 0]) < np.abs(normal[:, 0])) & (normal[:, 0] * near[:, 0] > 0))
    np.testing.assert_allclose(np.linalg.norm(near, axis=1), 1.0)
    away = Q + 2 * slope * expel.CLEAR * tangent
    np.testing.assert_array_equal(press.outward(V, face, normal, away, depth), normal)


@pytest.mark.parametrize("slope", [-0.5, 0, 2])
def test_pressure_does_not_mix_outer_flat_or_opposing_faces(slope):
    V = np.array([[0, -1, 0], [0, 1, 0], [-1, 0, slope], [1, 0, slope]], float)
    F = np.array([[0, 1, 2], [1, 0, 3]])
    ways = np.array([[slope, 0, 1], [-slope, 0, 1]]) / np.hypot(slope, 1)
    for wall in (np.arange(2), np.array([1]), np.array([], int)):
        press = expel.Creases(V, F, wall)
        face = np.arange(2)
        out = press.outward(V, face, ways, np.zeros_like(ways), np.zeros(2))
        np.testing.assert_array_equal(out, ways)


def test_an_edge_of_three_bone_faces_has_no_unique_neighbour():
    V = np.array([[0, -1, 0], [0, 1, 0], [-1, 0, 0.5], [1, 0, 0.5], [1, 0, 0.2]])
    F = np.array([[0, 1, 2], [1, 0, 3], [1, 0, 4]])
    press = expel.Creases(V, F, np.arange(3))
    assert not press.tangent.any()
