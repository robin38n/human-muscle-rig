import numpy as np
import pytest
import warp as wp

from pipeline.tissue import contact, device, near, touch
from pipeline.tissue.elements import Vector
from pipeline.tissue.touch import EDGE, FACE

from .evaluated import contacts, step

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


def _overlapping(x, move, within, A, B, same, on):
    there = x + move
    low, high = np.minimum(x, there) - within / 2, np.maximum(x, there) + within / 2
    (lowA, highA), (lowB, highB) = ((low[of].min(1), high[of].max(1)) for of in (A, B))
    out = []
    for n, a in enumerate(A):
        m = np.flatnonzero((lowA[n] <= highB).all(1) & (highA[n] >= lowB).all(1))
        b = B[m]
        alike, shared = on.body[a[0]] == on.body[b[:, 0]], (b[:, :, None] == a).any((1, 2))
        joined = (on.tied[a].ravel()[None] == on.body[b[:, 0]][:, None]).any(1)
        joined |= (on.tied[b] == on.body[a[0]]).any((1, 2))
        bones = (on.rigid[a[0]] == 1) & (on.rigid[b[:, 0]] == 1)
        m = m[~(bones | joined | (alike & shared)) & ((m > n) | (not same))]
        out.append(np.stack([np.full(len(m), n), m], 1))
    return np.concatenate([np.empty((0, 2), np.int64), *out])


def _by_every_box(on, x, within, move=0.0):
    used = np.flatnonzero(on.area > 0)[:, None]
    faces = _overlapping(x, move, within, used, on.faces, False, on)
    edges = _overlapping(x, move, within, on.edges, on.edges, True, on)
    pairs = [
        np.concatenate([a[q[:, 0]], b[q[:, 1]]], 1)
        for a, b, q in ((used, on.faces, faces), (on.edges, on.edges, edges))
    ]
    return *pairs, faces, edges


@KINDS
def test_distances_are_those_of_the_nearest_places(kind):
    x = np.concatenate([_pairs(300, 1), _nearly_parallel(60, 2) if kind == EDGE else _pairs(60, 3, 0.1)])
    pairs = np.arange(4 * len(x)).reshape(-1, 4)
    d, shares, case = touch.nearest(kind, x.reshape(-1, 3), pairs)
    dense = np.array([_by_hand(kind, one) for one in x])
    size = np.linalg.norm(x[:, 1:] - x[:, :1], axis=2).max(1)
    assert (d <= dense + 1e-9).all()
    assert (dense - d <= 0.04 * size).all()
    assert set(case) == set(range(7 if kind == FACE else 9))
    assert np.array_equal(d, touch.distances(kind, x.reshape(-1, 3), pairs))
    first = [0] if kind == FACE else [0, 1]
    assert np.allclose(shares[:, first].sum(1), 1) and np.allclose(shares.sum(1), 0, atol=1e-6)
    far = np.linalg.norm(np.einsum("nk,nki->ni", shares, x), axis=1)
    some = case != 8 if kind == EDGE else slice(None)
    assert np.allclose(far[some], d[some], rtol=1e-9, atol=1e-9)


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
    share = step(on, V, move)
    assert 0.3 < share < 0.5
    assert (V + share * move)[on.body == 1, 2].min() >= 0.99 * touch.SLACK * 0.5
    assert step(on, V, -move) == 1.0
    V, joined = _two(_sheet(0.0), _sheet(0.5, n=3), tied=1)
    assert step(joined, V, move) == 1.0


def test_two_bones_are_not_asked_and_the_bow_of_a_turn_takes_from_the_way():
    V, on = _two(_sheet(0.0), _sheet(0.5, n=3), rigid=(True, True))
    move = np.zeros_like(V)
    move[on.body == 1, 2] = -1.0
    assert step(on, V, move) == 1.0
    V, on = _two(_sheet(0.0), _sheet(0.5, n=3), rigid=(False, True))
    assert step(on, V, move, np.where(on.rigid > 0, 0.2, 0.0)) < step(on, V, move) - 0.1


def test_what_a_move_meets_is_known_once_its_way_is():
    V, on = _two(_sheet(0.0), _sheet(0.5, n=3), rigid=(False, True))
    move = np.zeros_like(V)
    move[on.body == 1, 2] = -1.0
    for sign in (-1, 1):
        share, way = on.lists.advance(V, sign * move)
        pairs, shares, ways, gap, t = touch.meeting(on, V, sign * move, way)
        assert bool(len(pairs)) == (share < 1) == (sign == 1)
        if len(pairs):
            assert t.min() == share and gap.min() == pytest.approx(0.5)
            at = V[pairs] + t[:, None, None] * move[pairs]
            left = np.einsum("nk,nki,ni->n", shares, at, ways)
            assert (left > 0).all() and np.allclose(np.linalg.norm(ways, axis=1), 1)
            keys = np.stack([pairs[:, 0], pairs[:, 1] * (on.body[pairs[:, 0]] == on.body[pairs[:, 1]])], 1)
            assert len(np.unique(keys, axis=0)) == len(pairs)
            stopped = touch.stopping(on, V, sign * move)
            assert set(on.body[stopped]) == {0, 1}
        else:
            assert touch.stopping(on, V, sign * move) is None


def test_the_search_finds_the_pairs_that_every_box_against_every_box_does():
    rng = np.random.default_rng(11)
    first, second = _sheet(0.0, 5), _sheet(0.02, 4, 0.8)
    V, on = _two(first, second)
    V = V + 0.03 * rng.uniform(-1, 1, V.shape)
    move = 0.1 * rng.uniform(-1, 1, V.shape)
    on.rigid[on.body == 1] = 1
    found = touch.near(on, V, 0.05, move)
    assert len(found[0]) > 50 and len(found[1]) > 50
    for mine, theirs in zip(found, _by_every_box(on, V, 0.05, move)):
        assert np.array_equal(mine, theirs)


@pytest.mark.parametrize("a,b", [(0, 63), (63, 64), (64, 127), (127, 128), (128, 191), (64, 192), (1, 255)])
def test_ties_keep_their_body_numbers_across_words(a, b):
    V, on = _two(_sheet(0.0, 4), _sheet(0.01, 4))
    on.body[:] = np.where(on.body == 0, a, b)
    on.tied[::5, -1] = a
    on.tied[1::7, 3] = b
    for mine, theirs in zip(touch.near(on, V, 0.02), _by_every_box(on, V, 0.02)):
        assert len(mine) > 0
        np.testing.assert_array_equal(mine, theirs)


@pytest.mark.parametrize("rigid", [(True, False), (False, True), (False, False)])
def test_pairs_of_long_ways_are_returned_once_in_the_same_order(rigid):
    V, on = _two(_sheet(0, 6), _sheet(0.01, 5), rigid)
    move = np.zeros_like(V)
    move[0::11] = [1.5, 0.5, 1.0]
    move[4::13] = [-1.0, -1.5, 1.0]
    move[6::17] = [0.5, 1.0, -1.5]
    for mine, theirs in zip(touch.near(on, V, 0.02, move), _by_every_box(on, V, 0.02, move)):
        assert len(mine) > 0
        np.testing.assert_array_equal(mine, theirs)


def test_every_box_that_touches_one_of_some_others_is_told():
    rng = np.random.default_rng(13)
    low, x = rng.uniform(0, 0.1, (9, 3)), rng.uniform(-0.3, 0.4, (4000, 3))
    x = np.concatenate([x, x + rng.uniform(0, 0.05, x.shape)])
    high, items = low + rng.uniform(0, 0.02, low.shape), np.arange(8000).reshape(2, -1).T
    touched = ((x[:4000, None] <= high) & (x[4000:, None] >= low)).all(2).any(1)
    told = near.touching(device.given(x, Vector), device.given(items, wp.int32), low, high)
    assert touched.any() and np.array_equal(told, touched)


def test_one_look_serves_a_whole_step_and_a_new_one_what_lies_beyond_it():
    rng = np.random.default_rng(12)
    V, on = _two(_sheet(0.0, 5), _sheet(0.02, 4, 0.8))
    V = V + 0.03 * rng.uniform(-1, 1, V.shape)
    move = 0.1 * rng.uniform(-1, 1, V.shape)
    on.lists.advance(V, move)
    looked, as_set = on.lists.near, lambda pairs: {tuple(p) for p in pairs.tolist()}
    on.lists.surface.reach = device.given(np.full(len(V), 0.0004), wp.float64)
    for share in (0.0, 0.3, 1.0):
        on.lists.shortened(device.given(V + share * move, Vector))
        assert on.lists.near is looked
        faces, edges, *_ = _by_every_box(on, V + share * move, 0.0004)
        assert as_set(faces) | as_set(edges) <= as_set(looked.pairs.numpy())
    on.lists.advance(V + 2 * move, 0 * move)
    assert on.lists.near is not looked
    assert as_set(_by_every_box(on, V + 2 * move, 1e-9)[1]) <= as_set(on.lists.near.pairs.numpy())


def test_shortlisted_pairs_survive_opposite_motion_and_expire_on_a_change_of_ties():
    gap = 0.0004
    V, on = _two(_sheet(0.0, 3, 0.002), _sheet(gap, 4, 0.002))
    on.reach[:] = gap - touch.REUSE
    assert not len(contacts(on, V)[0])
    initial = on.lists.short
    assert len(initial) < on.lists.near.many
    V[on.body == 1, 2] -= 0.8 * touch.REUSE
    V[on.body == 0, 2] += 0.8 * touch.REUSE
    got = contacts(on, V)
    assert on.lists.short is initial and len(got[0])
    on.lists.before = None
    again = contacts(on, V)
    assert on.lists.short is not initial and len(again[0]) == len(got[0])
    assert again[1] == pytest.approx(got[1], rel=1e-12) and np.allclose(again[2], got[2], rtol=1e-12)
    on.tied[on.body == 0, 0] = 1
    on.retied()
    assert not len(contacts(on, V)[0])


@KINDS
def test_the_shortlist_keeps_every_pair_that_can_touch_before_it_is_made_again(kind):
    rng = np.random.default_rng(116)
    base = _pairs(2500, 29, 0.001)
    if kind == EDGE:
        base = np.concatenate([base, 0.001 * _nearly_parallel(200, 15)])
    flat = base.reshape(-1, 3)
    pairs = np.arange(len(flat), dtype=np.int64).reshape(-1, 4)
    reach, s = rng.uniform(0.0001, 0.0007, len(flat)), contact.Surface()
    s.pairs, s.reach, s.faces = (
        device.given(pairs, wp.int32),
        device.given(reach, wp.float64),
        len(pairs) * (kind == FACE),
    )
    count, found = device.zeros(1, wp.int32), device.zeros(len(pairs), wp.int32)
    given = device.given(flat, Vector), device.zeros(0, wp.int32), touch.ACROSS * touch.REUSE, count, found
    device.run(contact.closing, len(pairs), s, *given)
    far = np.ones(len(pairs), bool)
    far[found.numpy()[: device.number(count)]] = False
    assert far.any() and not far.all()
    limit = reach[pairs[far]].min(1)
    for _ in range(25):
        x = flat + rng.choice([-touch.REUSE, touch.REUSE], flat.shape)
        assert (touch.distances(kind, x, pairs[far]) >= limit).all()


def test_exactly_the_pairs_inside_their_shortest_reach_press():
    V, on = _two(_sheet(0.0), _sheet(0.0625))
    on.reach[:] = 0.0625
    on.reach[::4] *= 2
    for axis in range(3):
        X = np.roll(V, axis, axis=1)
        for apart in (0.0625, 0.0624, 0.0626):
            X[on.body == 1, (axis + 2) % 3] = apart
            kept = []
            for kind, pairs in enumerate(_by_every_box(on, X, on.reach[:, None])[:2]):
                kept.append(pairs[touch.distances(kind, X, pairs) < on.reach[pairs].min(1)])
            if apart == 0.0624:
                assert all(len(group) for group in kept)
            got = contacts(on, X)[0]
            assert sorted(map(tuple, got)) == sorted(map(tuple, np.concatenate(kept)))


def test_a_small_step_asks_only_the_shortlist_and_finds_the_same_times():
    gap = touch.REUSE / 4
    V, on = _two(_sheet(0.0, 3, 0.002), _sheet(gap, 4, 0.002))
    on.reach[:] = gap / 2
    contacts(on, V)
    move, lists = np.zeros_like(V), on.lists
    move[on.body == 1, 2] = -1.5 * gap
    assert lists._near_enough(move, 0.0) and not lists._near_enough(100 * move, 0.0)
    assert not lists._near_enough(move, 1.1 * touch.REUSE)
    share, way = lists.advance(V, move)
    assert len(way[1]) == len(lists.short) < lists.near.many and share < 1
    lists.before = None
    again, other = lists.advance(V, move)
    assert len(other[1]) == lists.near.many and again == share
    for mine, theirs in zip(lists.met(way), lists.met(other), strict=True):
        assert np.array_equal(mine, theirs)


def test_surfaces_used_on_one_device_can_be_used_on_the_other():
    V, on = _two(_sheet(0.0), _sheet(0.05, n=3))
    found = []
    for name in ("cpu", device.here().alias, "cpu"):
        with device.on(name):
            found.append(contacts(on, V))
    for other in found[1:]:
        assert len(other[0]) == len(found[0][0]) > 10 and np.allclose(other[2], found[0][2], rtol=1e-10)
