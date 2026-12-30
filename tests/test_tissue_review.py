import json
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.tissue import equilibrium, expel, judge, measure, region, solve, touch

from .test_tissue_equilibrium import MU, box, moved, soft


def test_stretch_finds_a_long_thin_tetrahedron_even_when_its_volume_is_unchanged():
    F = np.tile(np.eye(3), (6, 6, 1, 1))
    F[0, 0] *= 3
    F[3, 5] = [[0, -0.5, 0], [4, 0, 0], [0, 0, 0.5]]
    F[4, 1] *= 30
    F[5, 3] *= 40
    volume = np.ones((6, 6))
    volume[4, 1] = 0
    out = judge._stretch(F, volume, [0, 2, 5, 6], ["first", "second"])
    assert out["muscle"] == "second" and out["cube"] == 1 and out["tetrahedron"] == 5
    assert out["principal stretches"] == pytest.approx([4, 0.5, 0.5])
    assert np.linalg.det(F[3, 5]) == pytest.approx(1)


def test_a_corner_is_measured_beside_its_neighbours_on_the_same_muscle():
    triangle = np.array([[-1.0, 0, 0], [1.0, 0, 0], [0, 0.1, 0]])
    rest = np.tile(triangle, (3, 1))
    edges = np.vstack([np.array([[0, 1], [0, 2], [1, 2]]) + i for i in (0, 3, 6)])
    P = rest[:, [1, 2, 0]] + [3, 4, 5]
    P[5, 0] += 2
    P[8, 0] += 100
    out = measure.corners(edges, np.arange(0, 10, 3), ["a", "b"], rest, P)
    assert set(out) == {"a", "b"}
    assert out["a"]["offset change"] == pytest.approx(0)
    assert out["b"]["point"] == 2 and out["b"]["offset change"] == pytest.approx(2)
    assert out["b"]["edge"] in ([0, 2], [1, 2])
    assert out["b"]["length at rest"] == pytest.approx(np.hypot(1, 0.1))
    assert out["b"]["length"] == pytest.approx(np.hypot(1, 2.1))


def _block():
    V, F = box([0.001] * 3, [0.019] * 3, (3, 3, 3))
    block = soft("block", V, F, 0.005, lambda X: np.where(X[:, 2] < 0.002, 0, -1))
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
    place = solve.Place((1,), "reference", s.X, None, equilibrium.Report(1, True, residual=0, move=0), [given])
    row = judge.judge(own, place)
    assert row["stretch"]["principal stretches"] == pytest.approx([1, 1, 1])
    assert row["given in joints"] == 1 and not row["at joints"]
    assert row["crossings"] > 0 and judge.passes(row) == ["crossings"]
    text = judge._failure(row, judge.passes(row))
    assert "block - plate" in text and not row["released"]
    row.update({"volume": 0.001, "inner volume": -0.025, "steps": 23, "residual": 4e-5, "gap": 1e-6})
    text = judge._failure(row, judge.passes(row))
    assert "inner volume -2.50% block" in text and "step 23" in text
    assert "residual 4e-05" in text and "gap 0.0010 mm" in text


def test_a_pose_without_room_writes_a_readable_failure_without_inventing_measurements(tmp_path, monkeypatch):
    s = _block()
    own = SimpleNamespace(
        system=s,
        names=["block"],
        matrices=lambda angles: moved((0, 0, 0))(1),
        gives={"block": np.ones(len(s.cells.corners))},
        shut=lambda *_: np.zeros(len(s.on.faces), bool),
    )
    report = equilibrium.Report(0, False, "no room", gap=np.inf)
    place = solve.Place((1,), "reference", s.X, None, report, source=((0,), "reference"))
    monkeypatch.setattr(solve, "kept_places", lambda _: (own, {place.id: place}))
    monkeypatch.setattr(judge, "arrive", lambda *_: 1.0)
    monkeypatch.setattr(judge, "BUILD", tmp_path)
    folder = tmp_path / "tissue" / "arm"
    folder.mkdir(parents=True)
    (row,), failed = judge.table("arm", expected=[place.id, ((2,), "reference")])
    assert not failed
    assert "not reached" in judge.passes(row) and np.isnan(row["residual"])
    report = json.loads((folder / "judged.json").read_text())
    assert report["missing"] == [{"angles": [2], "load": "reference"}]
    (saved,) = report["places"]
    assert not saved["reached"] and saved["why"] == "no room" and saved["at"] == 0
    assert saved["residual"] is saved["move"] is saved["gap"] is None
    assert saved["blocked"] and saved["volume"] is saved["least J"] is saved["slip"] is saved["corners"] is None
    assert judge.passes(saved) == ["not reached"]


def test_a_settled_pose_still_needs_finite_errors_within_the_limits():
    row = {
        "reached": True,
        "given": 0,
        "volume": -judge.VOLUME,
        "inner volume": judge.VOLUME,
        "element": judge.ELEMENT,
        "least J": 1.0,
        "crossings": 0,
        "slip": judge.SLIP,
        "residual": equilibrium.FORCE,
        "move": equilibrium.MOVE,
    }
    assert not judge.passes(row)
    for metric in ("residual", "move"):
        assert judge.passes(row | {metric: np.nextafter(row[metric], np.inf)}) == [metric]
    for metric in ("volume", "inner volume", "element", "least J", "slip", "residual", "move"):
        for value in (np.nan, np.inf, -np.inf):
            assert judge.passes(row | {metric: value}), (metric, value)
    restored = {"residual": equilibrium.FORCE, "move": equilibrium.MOVE}
    assert not judge.passes(row | {"restored": restored})
    assert judge.passes(row | {"restored": {"residual": equilibrium.FORCE}}) == ["restored move"]
    for bad in (np.nan, np.inf, -np.inf, np.nextafter(equilibrium.MOVE, np.inf), None):
        assert judge.passes(row | {"restored": restored | {"move": bad}}) == ["restored move"]
    for bad in (np.nan, np.inf, -np.inf, np.nextafter(equilibrium.FORCE, np.inf), None):
        assert judge.passes(row | {"restored": {"residual": bad}}) == ["restored residual"]
    force, move = judge.STRICT
    tight = row | {"residual": force, "move": move, "restored": {"residual": force, "move": move}}
    assert not judge.passes(tight, stricter=True)
    longer = tight | {"restored": {"residual": force, "move": 2 * move}}
    assert not judge.passes(longer)
    assert judge.passes(longer, stricter=True) == ["restored move"]
    for metric in ("residual", "move", "restored"):
        changed = tight | {metric: {"residual": 2 * force, "move": move} if metric == "restored" else 2 * tight[metric]}
        assert not judge.passes(changed)
        assert judge.passes(changed, stricter=True) == ["restored residual" if metric == "restored" else metric]


@pytest.mark.parametrize("x, joint", [(3.5, False), (1.8, True)])
def test_the_distance_to_a_joint_is_measured_at_the_crossing(x, joint):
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
    monkeypatch.setattr(equilibrium, "LEAST", 0.5)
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
        pytest.skip("needs Rust")
    width = 2.0**-22
    low = np.array([[0.0] * 3, [width * (1.5 * (2**21 - 1) - 1)] * 3])
    A, B = np.arange(4).reshape(2, 2), np.arange(4, 8).reshape(2, 2)
    on = SimpleNamespace(body=np.repeat([0, 1], 4), rigid=np.zeros(8, np.int64), tied=np.full((8, touch.TIES), -1))
    found = touch._overlapping(low, low + width, A, low, low + width, B, False, on)
    assert found.tolist() == [[0, 0], [1, 1]]


@pytest.mark.parametrize("n", [0, 1, 21, 22, 65, 66])
def test_overlap_search_with_odd_even_and_zero_median_box_widths(n):
    if touch._kernel("overlaps") is None:
        pytest.skip("needs Rust")
    low = np.zeros((n, 3))
    low[:, 0] = np.arange(n) % 4
    high = low.copy()
    high[: n // 2, 0] += np.arange(n // 2) % 5 + 1
    edge = np.arange(2 * n).reshape(n, 2)
    on = SimpleNamespace(
        body=np.arange(n).repeat(2), rigid=np.zeros(2 * n, np.int64), tied=np.full((2 * n, touch.TIES), -1)
    )
    args = low, high, edge, low, high, edge, True, on
    assert np.array_equal(touch._overlapping(*args), touch._overlapping_by_hand(*args))


def test_overlaps_keeps_the_order_with_rigid_edges_first_and_empty_groups(monkeypatch):
    if touch._kernel("overlaps") is None:
        pytest.skip("needs Rust")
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
    half = SimpleNamespace(bones={"bottom": (W, F)})
    own = region.Region(s, [], ["top", "bottom"], half, {}, {}, joints=[(0, 1)])
    T = np.tile(np.eye(4), (2, 1, 1))
    assert not own.shut(T, "parted")[0]
    assert own.shut(T, "tight")[0]


@pytest.mark.parametrize("links", [[(0, 2), (1, 2)], [(1, 2), (0, 2)], [(2, 1), (0, 1)]])
def test_three_bodies_that_meet_in_a_node_are_one_there_whichever_pair_comes_first(links):
    blocks = [_block().softs[0] for _ in range(3)]
    wide = len(blocks[0].cells.X)
    s = equilibrium.System(blocks, _block().bones, MU, 0.0005, [(wide * a, wide * b) for a, b in links])
    assert len({int(nodes[0]) for nodes in s.of_soft}) == 1 and s.n == 3 * wide - 2


def test_a_worker_forgets_the_order_of_elimination_of_its_last_way():
    s = _block()
    s._order, s._least = [np.arange(s.free.sum())[::-1]], 1.0
    s.begin()
    assert s._order is None and np.isinf(s._least)


def test_a_way_that_ends_has_the_contact_of_the_place_it_ends_at(monkeypatch):
    s, events = _block(), []
    monkeypatch.setattr(equilibrium, "PATIENCE", 1)
    monkeypatch.setattr(equilibrium, "ENOUGH", 2)
    monkeypatch.setattr(s, "allowed", lambda *_: 0.0)
    monkeypatch.setattr(s, "_ahead", lambda x, P, d, D, bow, share: (d, D, share))
    monkeypatch.setattr(s, "settle", lambda x, *_: events.append("rest") or (x, equilibrium.Report(0, True)))
    monkeypatch.setattr(s, "_let_by", lambda *_: events.append("by"))

    def shut(T, how="closed"):
        return (s.on.rigid[s.on.faces[:, 0]] > 0) & (T[0, 2, 3] > 0)

    at, _, report = next(s.follow(moved((0, 0, 0.001)), s.X, shut=shut))
    assert at == 0 and not report.settled and report.why == "the bones hardly get on"
    assert events == ["rest", "by"] and not s.on.bare.any()


def test_a_pose_that_was_not_reached_is_judged_where_its_bones_got_to():
    base = _block()
    block = base.softs[0]
    block.bound = np.zeros(len(block.V), int)
    block.weak = np.ones(len(block.V), bool)
    s = equilibrium.System([block], base.bones, MU, 0.0005)
    own = SimpleNamespace(system=s, names=["block"], gives={"block": np.ones(len(s.cells.corners))},
                          shut=lambda *_: np.zeros(len(s.on.faces), bool),
                          matrices=lambda angles: moved((0, 0, 0.01))(angles[0]))  # fmt: skip
    place = solve.Place((1,), "reference", s.X, None, equilibrium.Report(0.5, False), source=((0,), "reference"))
    row = judge.judge(own, place)
    assert row["slid of"] == "block on plate" and row["slid in joints"] == pytest.approx(0.005)
    assert "not reached" in judge.passes(row)
