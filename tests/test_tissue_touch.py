import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.tissue import touch
from pipeline.tissue.touch import EDGE, FACE

needs_compiler = pytest.mark.skipif(touch._kernel("press") is None, reason="needs Rust")
KINDS = pytest.mark.parametrize("kind", [FACE, EDGE])


def _pairs(n, seed, size=1.0):
    return np.random.default_rng(seed).uniform(-size, size, (n, 4, 3))


def _nearly_parallel(n, seed):
    rng = np.random.default_rng(seed)
    u, off = rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
    v = u + rng.normal(size=(n, 3)) * 10.0 ** rng.uniform(-9, -2, (n, 1))
    start = off + rng.uniform(-0.5, 0.5, (n, 1)) * u
    return np.stack([np.zeros((n, 3)), u, start, start + v], axis=1)


def _by_hand(kind, x, steps=60):
    s = np.linspace(0, 1, steps)
    if kind == EDGE:
        a = x[0] + s[:, None] * (x[1] - x[0])
        b = x[2] + s[:, None] * (x[3] - x[2])
    else:
        a = x[:1]
        u, v = (q.ravel() for q in np.meshgrid(s, s))
        on = u + v <= 1 + 1e-12
        b = x[1] + u[on, None] * (x[2] - x[1]) + v[on, None] * (x[3] - x[1])
    return np.linalg.norm(a[:, None] - b[None], axis=2).min()


@KINDS
def test_distances_are_those_of_the_nearest_places(kind):
    x = np.concatenate([_pairs(300, 1), _nearly_parallel(60, 2) if kind == EDGE else _pairs(60, 3, 0.1)])
    d = touch.distance(kind, x)
    dense = np.array([_by_hand(kind, one) for one in x])
    size = np.linalg.norm(x[:, 1:] - x[:, :1], axis=2).max(1)
    assert (d <= dense + 1e-9).all()
    assert (dense - d <= 0.04 * size).all()
    assert set(touch.case(kind, x)) == set(range(len(touch.CASES[kind])))


@KINDS
@pytest.mark.parametrize("parallel_below", [1e-12, 50.0])
def test_the_barriers_forces_and_stiffness_are_its_derivatives(kind, parallel_below):
    x = _pairs(400, 4)
    d = touch.distance(kind, x)
    x = x[d > 0.05]
    n = len(x)
    reach, weight, below = np.full(n, 2.5), np.linspace(1, 3, n), np.full(n, parallel_below)
    E, g, H = touch.barrier(kind, x, reach, weight, below, project=False)
    assert (E > 0).sum() > n / 2 and np.allclose(H, np.swapaxes(H, 1, 2), atol=1e-9 * np.abs(H).max())
    which, step = touch.case(kind, x), 1e-6
    for i, k in itertools.product(range(4), range(3)):
        move = np.zeros((4, 3))
        move[i, k] = step
        up, down = (touch.barrier(kind, x + s * move, reach, weight, below, project=False) for s in (1, -1))
        same = (touch.case(kind, x + move) == which) & (touch.case(kind, x - move) == which)
        size = np.abs(g).max((1, 2)) + 1e-9
        assert (np.abs((up[0] - down[0]) / (2 * step) - g[:, i, k]) < 2e-6 * size + 1e-7).all()
        slope, size = (up[1] - down[1]).reshape(n, 12) / (2 * step), np.abs(H).max((1, 2)) + 1e-9
        assert (np.abs(slope - H[:, 3 * i + k]).max(1)[same] < 1e-5 * size[same] + 1e-6).all()
    values = np.linalg.eigvalsh(touch.barrier(kind, x, reach, weight, below)[2])
    assert (values.min(1) >= -1e-9 * values.max(1) - 1e-12).all()


@needs_compiler
@KINDS
@pytest.mark.parametrize("project", [False, True])
def test_the_compiled_contact_is_that_of_numpy(kind, project):
    x = np.concatenate([_pairs(500, 5), _nearly_parallel(100, 6) if kind == EDGE else _pairs(100, 7, 0.3)])
    n, flat = len(x), x.reshape(-1, 3)
    pairs = np.arange(4 * n).reshape(n, 4)
    u, v = x[:, 1] - x[:, 0], x[:, 3] - x[:, 2]
    below = touch.PARALLEL * (u**2).sum(1) * (v**2).sum(1)
    assert np.allclose(touch.distances(kind, flat, pairs), touch.distance(kind, x), rtol=1e-9, atol=1e-12)
    expected = touch.barrier(kind, x, np.full(n, 1.5), np.ones(n), below, project)
    got = touch.pressed(kind, flat, pairs, np.full(n, 1.5), np.ones(n), below, project=project)
    first = touch.pressed(kind, flat, pairs, np.full(n, 1.5), np.ones(n), below, stiffness=False)
    for a, b in zip(first[:2], got[:2]):
        assert a.tobytes() == b.tobytes()
    whole = touch.barrier(kind, x, np.full(n, 1.5), np.ones(n), np.full(n, 1e-30), project)
    for mine, theirs, untouched in zip(expected, got, whole):
        size, most = (np.abs(q).reshape(n, -1).max(1) for q in (mine, untouched))
        assert (np.abs(mine - theirs).reshape(n, -1).max(1) <= 1e-6 * size + 1e-9 * most + 1e-15).all()
    move = _pairs(n, 8).reshape(-1, 3)
    slowest = touch.advance(kind, x, move.reshape(n, 4, 3), np.zeros(n)).min()
    assert touch.steps(kind, flat, move, pairs, np.zeros(n)) == pytest.approx(slowest, rel=1e-6)


@KINDS
@needs_compiler
def test_steps_match_individually_with_a_turn_and_relative_motion(kind):
    rng = np.random.default_rng(42)
    x = _pairs(360, 28, 0.003)
    if kind == EDGE:
        x = np.concatenate([x, 0.003 * _nearly_parallel(80, 14)])
    n = len(x)
    pairs = np.arange(4 * n, dtype=np.int64).reshape(-1, 4)
    move = _pairs(n, 32, 0.003) * rng.uniform(0, 1, (n, 1, 1)) ** 3
    move += rng.normal(0, 0.01, (n, 1, 3))
    bow = rng.uniform(0, 0.0004, n)
    spans = [slice(i, i + 1) for i in range(n)]
    expected = touch.advance(kind, x, move, bow)
    actual = touch.ways(kind, x.reshape(-1, 3), move.reshape(-1, 3), pairs, bow, runs=spans)
    assert (expected == 0).any() and (expected == 1).any() and ((expected > 0) & (expected < 1)).any()
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-11)


@KINDS
def test_no_pair_meets_on_the_way_a_step_allows_and_one_that_never_would_goes_all_of_it(kind):
    x, move = _pairs(400, 9), _pairs(400, 10, 2.0)
    t = touch.advance(kind, x, move, np.zeros(len(x)))
    start = touch.distance(kind, x)
    way = np.stack([touch.distance(kind, x + s * move) for s in np.linspace(0, 1, 400)])
    for share in np.linspace(0, 1, 50):
        d = touch.distance(kind, x + (share * t)[:, None, None] * move)
        assert (d >= 0.99 * touch.SLACK * start).all()
    clear = way.min(0) > 2 * touch.SLACK * start
    assert clear.sum() > 20 and (t[clear] == 1).all()
    assert (t < 1).sum() > 20


def _sheet(z, n=4, size=1.0):
    g = np.linspace(-size, size, n + 1)
    V = np.stack([*(q.ravel() for q in np.meshgrid(g, g, indexing="ij")), np.full((n + 1) ** 2, z)], axis=1)
    i, j = (q.ravel() for q in np.meshgrid(range(n), range(n), indexing="ij"))
    a = i * (n + 1) + j
    return V, np.concatenate([np.stack([a, a + n + 1, a + n + 2], 1), np.stack([a, a + n + 2, a + 1], 1)])


def _two(first, second, rigid=(False, False), tied=-1):
    V = np.concatenate([first[0], second[0]])
    F = np.concatenate([first[1], second[1] + len(first[0])])
    body = np.repeat([0, 1], [len(first[0]), len(second[0])])
    bond = np.full((len(V), 2), -1)
    bond[body == 0, 0] = tied
    return V, touch.Surfaces.of(V, F, body, np.array(rigid)[body], bond, np.full(len(V), 0.1))


def test_a_step_that_ends_apart_but_passes_through_is_stopped_on_its_way():
    V, on = _two(_sheet(0.0), _sheet(0.5, n=3))
    move = np.zeros_like(V)
    move[on.body == 1, 2] = -1.0
    share = touch.safe_step(on, V, move)
    assert 0.3 < share < 0.5
    assert (V + share * move)[on.body == 1, 2].min() >= 0.99 * touch.SLACK * 0.5
    assert touch.safe_step(on, V, -move) == 1.0
    V, joined = _two(_sheet(0.0), _sheet(0.5, n=3), tied=1)
    assert touch.safe_step(joined, V, move) == 1.0


def test_two_bones_are_not_asked_and_the_bow_of_a_turn_takes_from_the_way():
    V, on = _two(_sheet(0.0), _sheet(0.5, n=3), rigid=(True, True))
    move = np.zeros_like(V)
    move[on.body == 1, 2] = -1.0
    assert touch.safe_step(on, V, move) == 1.0
    V, on = _two(_sheet(0.0), _sheet(0.5, n=3), rigid=(False, True))
    assert touch.safe_step(on, V, move, bow=0.2) < touch.safe_step(on, V, move) - 0.1


def test_bounds_reused_to_predict_contacts_belong_only_to_that_move(monkeypatch):
    V, on = _two(_sheet(0.0), _sheet(0.5, n=3), rigid=(False, True))
    move = np.zeros_like(V)
    move[on.body == 1, 2] = -1.0
    for sign in (-1, 1):
        d = sign * move
        expected = touch.meeting(on, V, d, 0.1)
        checked = []
        share = touch.safe_step(on, V, d, 0.1, checked)
        assert bool(checked) == (share < 1) == (sign == 1)
        with monkeypatch.context() as m:
            m.setattr(touch, "ways", lambda *args: pytest.fail("the move was checked twice"))
            got = touch.meeting(on, V, d, 0.1, checked)
        assert len(got) == len(expected)
        for a, b in zip(got, expected):
            for one, other in zip(a, b):
                np.testing.assert_array_equal(one, other)


@needs_compiler
@KINDS
def test_curved_sweeps_give_the_same_times_as_explicit_clearance_in_each_batch(kind, monkeypatch):
    n = 2 * touch.RUN + 17
    x, move = (_pairs(n, seed).reshape(-1, 3) for seed in (13, 14))
    pairs = np.arange(4 * n).reshape(n, 4)
    rigid = np.zeros(len(x), np.int64)
    rigid[pairs[::3, 1 if kind == FACE else 2 :]] = 1
    rigid[pairs[1::3, : 1 if kind == FACE else 2]] = 2
    move[pairs[::7]] = 0.0
    on = SimpleNamespace(rigid=rigid, shortlist=None)
    empty = pairs[:0]
    found = (pairs, empty) if kind == FACE else (empty, pairs)
    monkeypatch.setattr(touch, "about", lambda *args: found)
    for bow in (0.0, 0.02, np.linspace(0.0, 0.08, len(x))):
        apart = touch._leeway(on, move, pairs, np.where(rigid, bow, 0.0))
        batches = touch.parallel.runs(n, touch.RUN)
        expected = np.concatenate([touch.ways(kind, x, move, pairs[s], apart[s]) for s in batches])
        for cores in (1, 2):
            monkeypatch.setattr(touch.parallel, "cores", lambda size=cores: size)
            [(which, _, times)] = touch._times(on, x, move, bow)
            assert which == kind
            np.testing.assert_array_equal(times, expected)


@needs_compiler
def test_the_grid_finds_the_pairs_that_every_box_against_every_box_does(monkeypatch):
    rng = np.random.default_rng(11)
    first, second = _sheet(0.0, 5), _sheet(0.02, 4, 0.8)
    V, on = _two(first, second)
    V = V + 0.03 * rng.uniform(-1, 1, V.shape)
    move = 0.1 * rng.uniform(-1, 1, V.shape)
    on.rigid[on.body == 1] = 1
    bow = np.where(on.rigid > 0, rng.uniform(0, 0.01, len(V)), 0.0)
    found = touch.near(on, V, 0.05, move)
    apart = touch._leeway(on, move, found[1], bow)
    monkeypatch.setattr(touch, "_kernel", lambda name: None)
    by_hand = touch.near(on, V, 0.05, move)
    assert apart.max() > 0 and np.allclose(apart, touch._leeway(on, move, found[1], bow), rtol=1e-12)
    assert len(found[0]) > 50 and len(found[1]) > 50
    for mine, theirs in zip(found, by_hand):
        assert np.array_equal(mine, theirs)


@needs_compiler
@pytest.mark.parametrize("a,b", [(0, 63), (63, 64), (64, 127), (127, 128), (128, 191), (64, 192)])
def test_ties_keep_their_body_numbers_across_words_and_beyond_the_mask(monkeypatch, a, b):
    V, on = _two(_sheet(0.0, 4), _sheet(0.01, 4))
    on.body[:] = np.where(on.body == 0, a, b)
    on.tied[::5, -1] = a
    on.tied[1::7, 3] = b
    found = touch.near(on, V, 0.02)
    monkeypatch.setattr(touch, "_kernel", lambda name: None)
    for mine, theirs in zip(found, touch.near(on, V, 0.02)):
        assert len(mine) > 0
        np.testing.assert_array_equal(mine, theirs)


@needs_compiler
@pytest.mark.parametrize("rigid", [(True, False), (False, True), (False, False)])
def test_pairs_with_many_shared_cells_are_returned_once_in_the_same_order(monkeypatch, rigid):
    V, on = _two(_sheet(0, 6), _sheet(0.01, 5), rigid)
    move = np.zeros_like(V)
    move[0::11] = [1.5, 0.5, 1.0]
    move[4::13] = [-1.0, -1.5, 1.0]
    move[6::17] = [0.5, 1.0, -1.5]
    found = touch.near(on, V, 0.02, move)
    monkeypatch.setattr(touch, "_kernel", lambda name: None)
    for mine, theirs in zip(found, touch.near(on, V, 0.02, move)):
        assert len(mine) > 0
        np.testing.assert_array_equal(mine, theirs)


@pytest.mark.parametrize("compiled", [True, False])
def test_every_box_that_touches_one_of_some_others_is_told(compiled, monkeypatch):
    if not compiled:
        monkeypatch.setattr(touch, "_kernel", lambda name: None)
    rng = np.random.default_rng(13)
    low, lowest = rng.uniform(0, 0.1, (9, 3)), rng.uniform(-0.3, 0.4, (4000, 3))
    high, highest = low + rng.uniform(0, 0.02, low.shape), lowest + rng.uniform(0, 0.05, lowest.shape)
    touched = ((lowest[:, None] <= high) & (highest[:, None] >= low)).all(2).any(1)
    told = touch.around(low, high, lowest, highest, 0.01)
    assert touched.any() and told[touched].all() and told.mean() < 0.5


def test_one_look_serves_a_whole_step_and_a_new_one_what_lies_beyond_it():
    rng = np.random.default_rng(12)
    V, on = _two(_sheet(0.0, 5), _sheet(0.02, 4, 0.8))
    V = V + 0.03 * rng.uniform(-1, 1, V.shape)
    move = 0.1 * rng.uniform(-1, 1, V.shape)
    looked = touch.about(on, V, 1e-9, move)
    as_set = lambda pairs: {tuple(p) for p in pairs.tolist()}  # noqa: E731
    for share in (0.0, 0.3, 1.0):
        there = V + share * move
        again = touch.about(on, there, touch.PAD)
        assert again[0] is looked[0]
        for mine, theirs in zip(touch.near(on, there, touch.PAD)[:2], again[:2]):
            assert as_set(mine) <= as_set(theirs)
    further = touch.about(on, V + 2 * move, 1e-9)
    assert further[0] is not looked[0]
    assert as_set(touch.near(on, V + 2 * move, 1e-9)[1]) <= as_set(further[1])


@needs_compiler
def test_shortlisted_pairs_survive_opposite_motion_and_expire_on_a_change_of_reach_or_grid():
    gap = 0.0004
    V, on = _two(_sheet(0.0, 3, 0.002), _sheet(gap, 4, 0.002))
    on.reach[:] = gap - touch.REUSE
    assert not len(touch.contacts(on, V, 1.0, False)[0])
    initial = on.shortlist
    assert len(initial[2][1]) < len(on.looked[3])
    V[on.body == 1, 2] -= 0.8 * touch.REUSE
    V[on.body == 0, 2] += 0.8 * touch.REUSE
    got = touch.contacts(on, V, 1.0)
    assert on.shortlist is initial and len(got[0])
    on.shortlist = None
    for before, after in zip(got, touch.contacts(on, V, 1.0)):
        np.testing.assert_array_equal(before, after)
    initial = on.shortlist
    on.reach[:] = gap / 4
    assert not len(touch.contacts(on, V, 1.0, False)[0])
    assert on.shortlist is not initial
    on.looked = None
    touch.about(on, V, on.reach)
    assert on.shortlist is None


@KINDS
@needs_compiler
def test_a_separating_plane_cannot_discard_a_pair_that_can_touch(kind):
    rng = np.random.default_rng(116)
    base = _pairs(2500, 29, 0.001)
    if kind == EDGE:
        base = np.concatenate([base, 0.001 * _nearly_parallel(200, 15)])
    flat = base.reshape(-1, 3)
    pairs = np.arange(len(flat), dtype=np.int64).reshape(-1, 4)
    reach = rng.uniform(0.0001, 0.0007, len(flat))
    indices = np.empty(len(pairs), np.int64)
    count = touch._kernel("possible")(kind, flat, pairs, reach, 2 * np.sqrt(3) * touch.REUSE, indices)
    far = np.ones(len(pairs), bool)
    far[indices[:count]] = False
    assert far.any() and not far.all()
    limit = reach[pairs[far]].min(1)
    for _ in range(25):
        x = flat + rng.choice([-touch.REUSE, touch.REUSE], flat.shape)
        assert (touch.distances(kind, x, pairs[far]) >= limit).all()


@needs_compiler
def test_a_second_large_contact_set_needs_only_one_search(monkeypatch):
    V, on = _two(_sheet(0, 9), _sheet(0.01, 9))
    original = touch._kernel
    calls = []

    def recorded(*args):
        calls.append(None)
        return original("contacts")(*args)

    monkeypatch.setattr(touch, "_kernel", lambda name: recorded if name == "contacts" else original(name))
    first = touch.contacts(on, V, 1.0, False)
    assert len(first[0]) > 2048
    calls.clear()
    second = touch.contacts(on, V, 1.0, False)
    assert len(calls) == 1
    for a, b in zip(first[:3], second[:3]):
        assert a.tobytes() == b.tobytes()


@needs_compiler
def test_the_contact_box_filter_keeps_every_pair_inside_its_shortest_reach():
    V, on = _two(_sheet(0.0), _sheet(0.0625))
    on.reach[:] = 0.0625
    on.reach[::4] *= 2
    for axis in range(3):
        X = np.roll(V, axis, axis=1)
        for apart in (0.0625, 0.0624, 0.0626):
            X[on.body == 1, (axis + 2) % 3] = apart
            candidates = touch.about(on, X, on.reach)
            kept = []
            for kind, pairs in enumerate(candidates[:2]):
                reach = on.reach[pairs].min(1)
                kept.append(pairs[touch.distances(kind, X, pairs) < reach])
            if apart == 0.0624:
                assert all(len(group) for group in kept)
            got = touch.contacts(on, X, 1.0, stiffness=False)[0]
            assert np.array_equal(got, np.concatenate(kept))


@needs_compiler
def test_shortlisted_times_keep_batch_boundaries_when_pairs_move_toward_contact(monkeypatch):
    monkeypatch.setattr(touch, "RUN", 17)
    gap = touch.REUSE / 4
    V, on = _two(_sheet(0.0, 3, 0.002), _sheet(gap, 4, 0.002))
    on.reach[:] = gap / 2
    touch.contacts(on, V, 1.0, False)
    move = np.zeros_like(V)
    move[on.body == 1, 2] = -1.5 * gap
    assert touch._within_shortlist(on, V, move, 0.0)
    assert not touch._within_shortlist(on, V, move, gap)
    assert not touch._within_shortlist(on, V, 2 * move, 0.0)
    assert not touch._within_shortlist(on, V + touch.REUSE, move, 0.0)
    short = list(touch._times(on, V, move, 0.0))
    assert min(t.min() for _, _, t in short) < 1
    assert any(len(on.shortlist[3][kind]) < len(pairs) for kind, pairs, _ in short)
    on.shortlist = None
    full = list(touch._times(on, V, move, 0.0))
    for (i, p, a), (j, q, b) in zip(short, full, strict=True):
        assert i == j and np.array_equal(p, q) and np.array_equal(a, b)
