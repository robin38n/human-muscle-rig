"""Crossings, paths that have to back up, and the contact search."""

from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.tissue import equilibrium, expel, judge, measure, region, solve, touch

from .test_tissue_equilibrium import MU, box, moved, soft


def _block():
    V, F = box([0.001] * 3, [0.019] * 3, (3, 3, 3))
    block = soft("block", V, F, 0.005, lambda X: np.where(X[:, 2] < 0.002, 0, -1))
    # One large face covers the top of the block. No edge of it passes through the block.
    V = np.array([[-0.03, -0.03, 0.0192], [0.1, -0.03, 0.0192], [-0.03, 0.1, 0.0192]])
    return equilibrium.System([block], [equilibrium.Bone("plate", V, np.array([[0, 1, 2]]))], MU, 0.0005)


def test_an_old_release_in_a_joint_does_not_hide_a_crossing_in_the_open():
    s = _block()
    T = moved((0, 0, -0.001))(1)
    own = SimpleNamespace(
        system=s,
        names=["block"],
        matrices=lambda angles: T,
        gives={"block": np.ones(len(s.cells.corners))},
        shut=lambda *_: np.zeros(len(s.on.faces), bool),
    )
    top = int(s.rest[: s.soft_points, 2].argmax())
    given = equilibrium.Given(0.5, ("block", "plate"), [top, *s.on.faces[-1]], 1e-6, MU, joint=True)
    s.yields[top] = True
    place = solve.Place((1,), "reference", s.X, None, equilibrium.Report(1, True), [given])
    row = judge.judge(own, place)
    assert row["given in joints"] == 1 and not row["at joints"]
    assert row["crossings"] > 0 and judge.passes(row) == ["crossings"]


@pytest.mark.parametrize("x, joint", [(3.5, False), (1.8, True)])
def test_the_distance_to_a_joint_is_measured_at_the_crossing(x, joint):
    # The open triangle has sides below 3 mm. Its centre is 2.67 mm from the closed one.
    V = (
        np.array(
            [
                [x, 0.1, -1],
                [x, 0.1, 1],
                [5, 0.1, 1],
                [1, 0, 0],
                [3.8, 0, 0],
                [3.2, 1, 0],
                [0, 0, 0],
                [-1, 0, 0],
                [0, 1, 0],
            ]
        )
        * 0.001
    )
    F = np.arange(9).reshape(3, 3)
    body = np.repeat([0, 1], [3, 6])
    on = touch.Surfaces.of(V, F, body, body > 0, np.full((9, 1), -1), np.zeros(9))
    on.bare = np.array([False, False, True])
    found = measure.crossings(on, V)
    hit = found[(on.edges[found[:, 0]] == [0, 1]).all(1)]
    assert len(hit) == 1
    assert expel.at_joints(on, V, hit).tolist() == [joint]


def test_meeting_a_fully_closed_bone_forgets_cached_pairs():
    s = _block()
    P = s.rest
    assert len(s._pairs(P)[0][1])
    s.meet(s.on.rigid[s.on.faces[:, 0]] > 0, P)
    assert not len(s._pairs(P)[0][1])
    near = touch.about(s.on, P, s.on.reach)[0]
    assert not (near[:, 1] >= s.soft_points).any()


def test_a_new_path_without_shut_meets_the_bone_again():
    s = _block()
    s.cover(s.on.rigid[s.on.faces[:, 0]] > 0)
    T = moved((0, 0, -0.001))(1)
    assert s._unfit(s.X, s.points(s.X, T))


def test_a_rejected_target_leaves_the_contacts_pressures_and_load_at_the_start(monkeypatch):
    s = _block()
    T = moved((0, 0, 0.001))
    own = SimpleNamespace(
        system=s,
        reference=lambda x, angles: np.full_like(s.cells.volume, 1 - 0.1 * angles[0]),
        shapes=lambda r: (s.cells.S.copy(), s.cells.a.copy()),
    )
    load = region.Taut(own, np.ones_like(s.cells.volume), ((0,), "reference"), ((1,), "reference"))
    at_start = s._held_at(s.X, s.points(s.X, T(0)))

    def shut(t, how="closed"):
        return (s.on.rigid[s.on.faces[:, 0]] > 0) & (t[0, 2, 3] > 0.0009)

    def rejected(x, T, at, closed, load):
        s._hold(s._held_at(x * 1.01, s.points(x * 1.01, T)))
        s.through = 7
        load(x, at)
        return x, equilibrium.Report(at, False, "rejected")

    monkeypatch.setattr(s, "_cleared", rejected)
    monkeypatch.setattr(equilibrium, "LEAST", 0.5)  # return immediately after the failed step
    at, x, report = next(s.follow(T, s.X, step=1, most=1, load=load, shut=shut))
    assert at == 0 and not report.settled and report.why == "rejected"
    changed = {
        "faces": s.on.bare.any(),
        "through": bool(s.through),
        "tight": s.tight[0] is not None,
        "pressure": any(not np.allclose(p, q) for p, q in zip(s.pressures, at_start)),
        "load": not np.all(load.r == 1),
    }
    assert not any(changed.values()), changed


def test_a_barred_step_does_not_open_a_face_on_the_shorter_way(monkeypatch):
    s = _block()
    T = moved((0, 0, 0.001))

    def shut(t, how="closed"):
        return (s.on.rigid[s.on.faces[:, 0]] > 0) & (t[0, 2, 3] > 0.0009)

    monkeypatch.setattr(s, "_ahead", lambda x, P, d, D, bow, share: (d, D, share))
    monkeypatch.setattr(s, "allowed", lambda x, d, P, D, bow: 0.5 if D[-1, 2] > 0.0009 else 1.0)

    seen = []

    def rest(x, T, at, *args):
        seen.append((at, s.on.bare.any()))
        return x, equilibrium.Report(at, True)

    monkeypatch.setattr(s, "settle", rest)
    next(s.follow(T, s.X, step=1, most=1, shut=shut))
    assert seen[0] == (pytest.approx(0.45), False)


def test_sparse_grid_is_coarsened_before_the_cell_count_overflows():
    if touch._kernel("overlaps") is None:
        pytest.skip("needs a C compiler")
    # Two tiny boxes 75 cm apart. The initial grid has 2**21 cells on each axis.
    width = 2.0**-22
    low = np.array([[0.0] * 3, [width * (1.5 * (2**21 - 1) - 1)] * 3])
    A, B = np.arange(4).reshape(2, 2), np.arange(4, 8).reshape(2, 2)
    on = SimpleNamespace(body=np.repeat([0, 1], 4), rigid=np.zeros(8, np.int64), tied=np.full((8, touch.TIES), -1))
    found = touch._overlapping(low, low + width, A, low, low + width, B, False, on)
    assert found.tolist() == [[0, 0], [1, 1]]


def test_overlaps_keeps_the_order_with_rigid_edges_first_and_empty_groups(monkeypatch):
    if touch._kernel("overlaps") is None:
        pytest.skip("needs a C compiler")
    n = 780
    rng = np.random.default_rng(16)
    A = np.arange(2 * n).reshape(n, 2)
    body = rng.integers(0, 6, n).repeat(2)
    rigid = (body >= 3).astype(np.int64)
    tied = np.full((2 * n, touch.TIES), -1)
    tied[::7, 0] = 4
    low = rng.random((n, 3))
    high = low + 0.12
    on = SimpleNamespace(body=body, rigid=rigid, tied=tied)
    for same in (True, False):
        other = (low, high, A) if same else (low[256:], high[256:], A[256:])
        if not same:
            low[:256] -= 2
            high[:256] -= 2
        args = low, high, A, *other, same, on
        expected = touch._overlapping_by_hand(*args)
        for threads in (1, 2):
            monkeypatch.setattr(touch.parallel, "cores", lambda threads=threads: threads)
            assert np.array_equal(touch._overlapping(*args), expected)


def test_a_failed_rest_after_a_release_keeps_the_last_accepted_contact(monkeypatch):
    s = _block()
    T = moved((0, 0, -0.001))
    pair = np.array([s.rest[: s.soft_points, 2].argmax(), *s.on.faces[-1]])
    monkeypatch.setattr(s, "allowed", lambda *args: 0.0)
    monkeypatch.setattr(s, "_ahead", lambda x, P, d, D, bow, share: (d, D, share))
    monkeypatch.setattr(touch, "stopping", lambda *args: pair)
    monkeypatch.setattr(equilibrium, "TRIES", 0)
    monkeypatch.setattr(equilibrium, "LEAST", 0.5)

    def rejected(x, T, at, *args):
        assert len(s.given) == 1
        s._hold(s._held_at(x * 1.01, s.points(x * 1.01, T)))
        return x, equilibrium.Report(at, False, "rejected")

    monkeypatch.setattr(s, "settle", rejected)
    at, x, report = next(s.follow(T, s.X, step=1, most=1, yielding=True))
    assert at == 0 and not report.settled and "rejected" in report.why
    assert not s.given and np.array_equal(s.on.tied, s._tied)
    assert all(np.allclose(p, q) for p, q in zip(s.pressures, s._held_at(x, s.points(x, T(0)))))


def test_tight_includes_the_face_pointing_directly_away():
    # The upper triangle has its normal along z, the other bone is straight behind it.
    u = 2.0**-11
    V = np.array([[-u, -u, 0], [u, 0, 0], [0, u, 0]])
    F = np.array([[0, 1, 2]])
    W = np.array([[0, 0, -0.005], [0.002, 0, -0.005], [0, 0.002, -0.005]])
    s = SimpleNamespace(
        softs=[],
        first_face=[0, 1],
        bones=[equilibrium.Bone("top", V, F)],
        on=SimpleNamespace(faces=np.array([[0, 1, 2], [3, 4, 5]])),
    )
    own = SimpleNamespace(
        system=s, joints=[(0, 1)], bones=["top", "bottom"], half=SimpleNamespace(bones={"bottom": (W, F)})
    )
    T = np.tile(np.eye(4), (2, 1, 1))
    assert not region.Region.shut(own, T, "parted")[0]
    assert region.Region.shut(own, T, "tight")[0]
