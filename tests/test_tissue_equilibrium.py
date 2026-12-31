import itertools

import numpy as np
import pytest

from pipeline import meshops
from pipeline.tissue import cage, cells, equilibrium, expel, law, measure, membrane, sheet, touch

MU = 1000.0


def test_a_step_only_returns_if_it_would_undo_most_of_the_previous_one():
    step = np.array([[0.0, 1.0, 0.0]])
    assert equilibrium._returning(step, -step)
    assert equilibrium._returning(step, -0.75 * step)
    assert not equilibrium._returning(step, -0.5 * step)
    assert not equilibrium._returning(step, -2.0 * step)
    assert not equilibrium._returning(step, step)
    assert not equilibrium._returning(step, np.roll(step, 1))
    assert not equilibrium._returning(step, np.zeros_like(step))


@pytest.mark.parametrize("count", [0, 1, 7, equilibrium.MET, equilibrium.MET + 10, 1024])
def test_the_same_elements_are_chosen_in_the_same_order_even_at_equal_cost(count):
    rng = np.random.default_rng(12)
    cost = np.zeros(1024)
    indices = rng.permutation(len(cost))[:count]
    cost[indices] = rng.uniform(1, 2, count)
    for rise in (cost, np.round(cost, decimals=1), np.where(cost > 0, 1.0, 0.0)):
        for worth in (0.0, 1.0, 1.5, 2.0):
            expected = np.argsort(-rise)[: equilibrium.MET]
            expected = expected[rise[expected] > worth]
            assert np.array_equal(equilibrium._largest_penalties(rise, worth), expected)


def box(low, high, n):
    low, high, V, F = np.asarray(low, float), np.asarray(high, float), [], []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        across = np.meshgrid(np.arange(n[u] + 1) / n[u], np.arange(n[v] + 1) / n[v], indexing="ij")
        g = np.stack(across, -1).reshape(-1, 2)
        i, j = (q.ravel() for q in np.meshgrid(np.arange(n[u]), np.arange(n[v]), indexing="ij"))
        a, wide = i * (n[v] + 1) + j, n[v] + 1
        quads = np.concatenate([np.stack([a, a + wide, a + wide + 1], 1), np.stack([a, a + wide + 1, a + 1], 1)])
        for side in (0, 1):
            P = np.empty((len(g), 3))
            P[:, axis], P[:, u], P[:, v] = side, g[:, 0], g[:, 1]
            F.append((quads if side else quads[:, [0, 2, 1]]) + sum(map(len, V)))
            V.append(P)
    V, F = meshops.weld(np.concatenate(V), np.concatenate(F))
    return low + V * (high - low), F


def soft(name, V, F, h, hold=lambda X: np.full(len(X), -1), mu=MU, bulk=50.0, m=(0, 1.0, 0), k=0.0, r=1.0):
    around = cage.around(V, F, h)
    shape = around.kept.shape
    m = np.broadcast_to(np.asarray(m, float), (*shape, 3))
    of = lambda value: np.full(shape, float(value))  # noqa: E731
    a, stiff = np.stack([m / r, m], axis=2), np.stack([of(k * mu), of(0)], axis=2)
    own = cells.Cells(around.X, around.corners, around.filled, law.matrix(of(mu), m, of(r)), a, stiff,
                      np.full(shape[0], bulk * mu), np.full(shape[0], 0.05 * bulk * mu))  # fmt: skip
    return equilibrium.Soft(name, V, F, own, around.nodes, around.share, around.cell, hold(around.X))


def moved(*ways):

    def at(s):
        T = np.tile(np.eye(4), (len(ways), 1, 1))
        T[:, :3, 3] = s * np.array(ways)
        return T

    return at


@pytest.mark.parametrize("fine", [3, 5, cage.FINE, 9])
def test_each_sample_falls_in_the_same_tetrahedron_in_every_cube(fine):
    at = np.indices((fine, fine, fine)).reshape(3, -1).T
    label, whole = cage._partition(fine)
    for start in ([0, 0, 0], [1, 2, 1], [4, 0, 3]):
        points = at + fine * np.array(start)
        number = cells.locate((points % fine + 0.5) / fine)[0]
        local = (points % fine) @ [fine * fine, fine, 1]
        np.testing.assert_array_equal(label[local], number)
        np.testing.assert_array_equal(whole, np.bincount(number, minlength=6))


def test_a_moving_bone_still_pushes_on_cells_with_zero_nodal_motion():
    system = object.__new__(equilibrium.System)
    system.n = 1
    system.cells = object.__new__(cells.Cells)
    system.cells.corners = np.array([[0, -1, -1, -1, -1, -1, -1, -1]])
    system.carry = np.eye(4, 1)
    spring = np.zeros((1, 12, 12))
    spring[0, :3, 3:6] = spring[0, 3:6, :3] = -np.eye(3)
    spring[0, :3, :3] = spring[0, 3:6, 3:6] = np.eye(3)
    state = equilibrium.State(0, None, None, np.ones((1, 24, 24)), [(np.arange(4)[None], spring)])
    surface = np.zeros((4, 3))
    surface[1] = (1, 2, 3)
    result = system._product(state, np.zeros((1, 3)), surface)
    np.testing.assert_array_equal(result, -surface[1:2])


def test_a_cage_carries_every_point_with_shares_that_are_never_negative():
    V, F = box([0.0013, 0.0021, 0.0032], [0.0313, 0.0521, 0.0232], (6, 10, 4))
    own = cage.around(V, F, 0.008)
    assert (own.share >= 0).all() and np.allclose(own.share.sum(1), 1)
    assert np.allclose((own.share[:, :, None] * own.X[own.nodes]).sum(1), V, atol=1e-12)
    found = own.described()
    assert found["volume"] == pytest.approx(meshops.volume(V, F), rel=0.03)
    R = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    A, t = R @ np.diag([1.2, 0.9, 1.1]), np.array([0.3, -2, 5])
    assert np.allclose((own.share[:, :, None] * (own.X @ A.T + t)[own.nodes]).sum(1), V @ A.T + t, atol=1e-8 * 0.05)
    cube, tet, share = own.find(np.array([[0.016, 0.03, 0.012], [0.5, 0.5, 0.5]]))
    assert cube[0] >= 0 and cube[1] == -1
    nodes = own.corners[cube[0]][cells.KUHN[tet[0]]]
    assert np.allclose(share[0] @ own.X[nodes], [0.016, 0.03, 0.012])


def test_parts_that_share_a_cube_without_touching_are_not_joined():
    one = box([0.001, 0.001, 0.001], [0.03, 0.03, 0.0035], (4, 4, 1))
    other = box([0.001, 0.001, 0.0065], [0.03, 0.03, 0.0075], (4, 4, 1))
    V, F = meshops.merge([one, other])
    own = cage.around(V, F, 0.008)
    first, second = (set(own.nodes[part].ravel()) for part in (slice(0, len(one[0])), slice(len(one[0]), None)))
    assert not first & second
    assert len(own.corners) == 2 * len(np.unique(own.low, axis=0))


def test_a_step_in_one_strand_cannot_make_a_hinge_with_a_separate_strand():
    one = box([0.0011, 0.0031, 0.0011], [0.0048, 0.0038, 0.0058], (2, 2, 2))
    other = box([0.0061, 0.0041, 0.0061], [0.0109, 0.0059, 0.0109], (2, 2, 2))
    V, F = meshops.merge([one, other])
    own = cage.around(V, F, 0.006, also=[[0.0055, 0.0025, 0.0055]])
    assert not set(own.nodes[: len(one[0])].ravel()) & set(own.nodes[len(one[0]) :].ravel())
    np.testing.assert_allclose(np.einsum("ni,nij->nj", own.share, own.X[own.nodes]), V, atol=1e-15)
    assert len(np.unique(own.cell)) == 2


@pytest.mark.parametrize("seed", range(6))
def test_nothing_in_a_cage_hangs_as_on_a_hinge(seed):
    rng, ways = np.random.default_rng(seed), []
    for _ in range(3):
        at = 0.02 + np.cumsum(rng.normal(size=(9, 3)) * 0.007, axis=0)
        ways.append(np.concatenate([a + np.linspace(0, 1, 60)[:, None] * (b - a) for a, b in zip(at, at[1:])]))
        ways.append(np.linspace([0.02, 0.02, 0.02], at[0], 60))
    V, F = box([0.0161, 0.0162, 0.0163], [0.0239, 0.0237, 0.0238], (2, 2, 2))
    own = cage.around(V, F, 0.008, also=np.concatenate(ways))
    m = np.zeros((*own.kept.shape, 3))
    m[..., 0] = 1
    stiff = np.zeros((*own.kept.shape, 2))
    S = law.matrix(np.full(own.kept.shape, MU), m, np.ones(own.kept.shape))
    bulk = np.full(len(own.corners), 50 * MU)
    body = cells.Cells(own.X, own.corners, own.filled, S, np.stack([m, m], 2), stiff, bulk, 0.05 * bulk)
    whole = np.zeros((own.X.size, own.X.size))
    for corners, part in zip(own.corners, cells.evaluate(body, own.X)[2]):
        rows = (np.maximum(corners, 0)[:, None] * 3 + np.arange(3)).ravel()
        whole[np.ix_(rows, rows)] += part
    values = np.linalg.eigvalsh(whole)
    assert (values[:6] < 1e-9 * values[-1]).all() and values[6] > 1e-9 * values[-1]


@pytest.fixture(scope="module")
def pressed():
    V, F = box([0.001, 0.001, 0.0005], [0.039, 0.039, 0.0395], (6, 6, 6))
    block = soft("block", V, F, 0.01, lambda X: np.where(X[:, 2] < 0.005, 0, -1))
    block.tied = np.full((len(V), 2), -1)
    block.tied[V[:, 2] < 0.01, 0] = 1
    floor = equilibrium.Bone("floor", *box([-0.02, -0.02, -0.01], [0.06, 0.06, -0.0002], (3, 3, 1)))
    plate = equilibrium.Bone("plate", *box([-0.021, -0.019, 0.0402], [0.061, 0.062, 0.05], (3, 3, 1)))
    system = equilibrium.System([block], [floor, plate], MU, 0.0005)
    path = moved((0, 0, 0), (0, 0, -0.01))
    return system, path, list(system.follow(path, system.X, step=0.1))


def test_a_pressed_block_comes_to_rest_without_being_passed(pressed):
    system, path, places = pressed
    assert [r.settled for *_, r in places] == [True] * len(places) and places[-1][0] == 1.0
    s, x, last = places[-1]
    assert last.residual <= equilibrium.FORCE and last.move <= equilibrium.MOVE
    P = system.points(x, path(1.0))
    top = P[: system.soft_points][system.rest[: system.soft_points, 2] > 0.039]
    assert 0 < 0.0302 - top[:, 2].max() < 0.0005
    assert last.gap > 0 and last.least_volume > 0.5
    J, mean = cells.volumes(system.cells, x)
    whole = (system.cells.volume * J).sum() / system.cells.volume.sum()
    assert abs(whole - 1) < 0.02
    assert np.ptp(P[: system.soft_points, 0]) > 1.02 * 0.038


def _bent(pressed, seed=0):
    system, path, places = pressed
    x = places[-1][1] + np.where(
        system.free[:, None], np.random.default_rng(seed).normal(size=system.X.shape) * 5e-6, 0
    )
    return system, x, system.points(x, path(1.0))


def test_a_loose_stop_needs_only_projected_cells_and_a_strict_one_needs_the_exact_tangent(pressed, monkeypatch):
    system, path, places = pressed
    _, x, _ = places[-1]
    P = system.points(x, path(1))
    both, soft = system.state(x, P), system.state(x, P, projected=True)
    assert soft.exact[0] is None and both.exact[0] is not None
    np.testing.assert_array_equal(soft.gradient, both.gradient)
    np.testing.assert_array_equal(soft.K, both.K)
    seen = []
    original = system.state

    def observe(*args, **kwargs):
        state = original(*args, **kwargs)
        if state.K is not None or state.exact is not None and state.exact[0] is not None:
            seen.append(state.exact[0] is not None)
        return state

    monkeypatch.setattr(system, "state", observe)
    for stop, exact in (
        ((equilibrium.NEAR, None), False),
        ((equilibrium.FORCE, None), True),
        ((equilibrium.NEAR, equilibrium.MOVE), True),
    ):
        seen.clear()
        system._come(x, path(1), 1.0, 1, *stop)
        assert seen and seen[0] == exact


def test_a_retry_can_still_project_the_cells_after_an_exact_step(pressed):
    system, path, places = pressed
    _, x, _ = places[-1]
    P = system.points(x, path(1))
    both = system.state(x, P)
    delayed = system.state(x, P, defer=True)
    assert delayed.K is None and np.array_equal(delayed.exact[0], both.exact[0])
    system._factorized(delayed, x, P)
    np.testing.assert_array_equal(delayed.K, both.K)
    direction = system._solved(-delayed.gradient)
    system._factorized(both, x, P)
    np.testing.assert_array_equal(direction, system._solved(-both.gradient))


def test_a_long_final_rest_tries_the_exact_stiffness_even_if_forces_are_still_large(pressed, monkeypatch):
    system, path, places = pressed
    _, x, _ = places[-1]
    monkeypatch.setattr(equilibrium, "SOON", 0)
    monkeypatch.setattr(system, "residual", lambda state: 2 * equilibrium.NEAR)
    asked = []

    def observe(state, x, P, near):
        asked.append((near, state.exact[0] is not None))
        raise StopIteration

    monkeypatch.setattr(system, "_stiffened", observe)
    for move in (None, equilibrium.MOVE):
        with pytest.raises(StopIteration):
            system._come(x, path(1), 1.0, 1, equilibrium.NEAR, move)
    assert asked == [(False, False), (True, True)]


def test_pressure_stiffness_of_separate_muscles_matches_the_individual_faces(monkeypatch):
    rng = np.random.default_rng(42)
    P = rng.normal(size=(500, 3))
    a = rng.integers(0, 300, size=(700, 3), dtype=np.int64)
    b = rng.integers(300, len(P), size=(500, 3), dtype=np.int64)
    turns = [(a, -2.37, None), (b[::3], 3.92, P[b[:, 0]].mean(0))]
    assert not equilibrium._pressure_turns(P, [])
    if equilibrium._kernel("pressure_turns") is None:
        pytest.skip("needs Rust")
    ((faces, stiffness),) = equilibrium._pressure_turns(P, turns)
    monkeypatch.setattr(equilibrium, "_kernel", lambda name: None)
    separate = equilibrium._pressure_turns(P, turns)
    np.testing.assert_array_equal(faces, np.concatenate([f for f, _ in separate]))
    np.testing.assert_array_equal(stiffness, np.concatenate([H for _, H in separate]))


def test_what_presses_and_what_a_body_encloses_are_those_of_numpy(pressed, monkeypatch):
    if touch._kernel("contacts") is None:
        pytest.skip("needs Rust")
    system, x, P = _bent(pressed)
    compiled = system.state(x, P), system._pressed(P, True)
    real, system._last = touch._kernel, (None, None)
    monkeypatch.setattr(touch, "_kernel", lambda name: None if name == "contacts" else real(name))
    monkeypatch.setattr(equilibrium, "_kernel", lambda name: None)
    by_hand = system.state(x, P), system._pressed(P, True)
    assert compiled[0].count == by_hand[0].count > 20 and np.array_equal(compiled[1][0], by_hand[1][0])
    for mine, theirs in zip(compiled[1][1:], by_hand[1][1:]):
        assert np.allclose(mine, theirs, atol=1e-9 * np.abs(theirs).max())
    assert compiled[0].energy == pytest.approx(by_hand[0].energy, rel=1e-12)
    assert np.allclose(compiled[0].gradient, by_hand[0].gradient, atol=1e-10 * np.abs(by_hand[0].gradient).max())


@pytest.mark.parametrize("stiff", [False, True])
def test_each_closed_surface_applies_its_pressure_to_the_same_nodes_as_the_full_mesh(stiff):
    V, F = box([0.001] * 3, [0.029] * 3, (3, 3, 3))
    blocks = [soft(str(i), V + [i * 0.06, 0, 0], F, 0.01) for i in range(3)]
    s = equilibrium.System(blocks, [], MU, 0.0005)
    for scale in (1.01, 0.99):
        x = scale * s.X
        P = s.points(x, np.empty((0, 4, 4)))
        state = s.state(x, P, stiffness=stiff)
        expected = np.zeros_like(P)
        for i, (faces, rest) in enumerate(s.whole):
            volume, own = equilibrium._enclosed(P, faces)
            expected += (s.firmness[2] * s.taken * (volume / rest - 1) + s.lent[i]) * own
            if stiff:
                np.testing.assert_array_equal(state.wide[i][1], s.carry.T @ own)
        assert len(s.whole) == 3 and expected.any()
        np.testing.assert_array_equal(state.pushed, expected)


@pytest.mark.parametrize("inside", [False, True])
@pytest.mark.parametrize("covered", [False, True])
def test_a_part_of_a_system_has_the_forces_of_the_whole_and_what_its_energy_changes_by(
    pressed, inside, covered, monkeypatch
):
    system, x, P = _bent(pressed)
    if covered:
        b = system.softs[0]
        skin = membrane.Membrane.of(sheet.Sheet.of(b.V, b.F, 0.001, 300 * MU))
        assert skin.pressed(P)[0] > 0
        monkeypatch.setattr(system, "membrane", skin)
        monkeypatch.setattr(system.cells, "padding", None)
        system.cells.support(system.stress)
        assert system.cells.padding.any()
    if inside:
        gives = np.zeros(len(system.cells.volume))
        monkeypatch.setattr(system, "content", cells.Content.of(system.cells, system.first_cell, gives))
    state = system.state(x, P)
    on = system.free & (np.linalg.norm(x - x[system.free].max(0), axis=1) < 0.02)
    part, nodes, points = system._part(on, x, P, state)
    assert 10 < on.sum() < system.free.sum() and np.array_equal(nodes[part.free], np.flatnonzero(on))
    own = part.state(x[nodes], P[points])
    assert np.allclose(own.gradient[part.free], state.gradient[on], atol=1e-11 * np.abs(state.gradient).max())
    d = np.where(on[:, None], np.random.default_rng(1).normal(size=x.shape) * 2e-6, 0)
    D = system.carry @ d
    assert np.allclose(part.carry @ d[nodes], D[points], atol=1e-18) and not np.delete(D, points, axis=0).any()
    whole = system.state(x + d, P + D, stiffness=False).energy - state.energy
    assert part.state(x[nodes] + d[nodes], P[points] + D[points], False).energy - own.energy == pytest.approx(
        whole, rel=1e-6
    )
    far = 400 * d
    assert part.allowed(x[nodes], far[nodes], P[points], part.carry @ far[nodes]) == pytest.approx(
        system.allowed(x, far, P, system.carry @ far), rel=1e-9)  # fmt: skip


def test_the_few_that_go_on_take_energy_off_and_leave_the_others_and_what_they_do_not_know(pressed, monkeypatch):
    system, x, P = _bent(pressed)
    rng, on = np.random.default_rng(2), system.free & (system.X[:, 0] > 0.03)
    way = np.where(on[:, None], rng.uniform(-1, 1, x.shape) * 4e-4, 0)
    way *= system.allowed(x, way, P, system.carry @ way)
    y, Q = x + way, P + system.carry @ way
    state, seen, real = system.state(y, Q), [], equilibrium.System._part

    def part(self, *given):
        seen.append(real(self, *given))
        return seen[-1]

    monkeypatch.setattr(equilibrium.System, "_part", part)
    monkeypatch.setattr(equilibrium, "LEVELS", ((5e-5, 60, 4), (2e-4, 5, 6)))
    monkeypatch.setattr(equilibrium, "LITTLE", 0.0)
    z, R = system._eased(y, Q, state, -way, 0.0)
    gone = np.abs(R - Q).max()
    assert len(seen) > 2 and system.state(z, R, stiffness=False).energy < state.energy
    outside = np.setdiff1d(np.arange(system.n), seen[0][1][seen[0][0].free])
    assert len(outside) and np.array_equal(z[outside], y[outside])
    assert np.allclose(R, Q + system.carry @ (z - y), atol=1e-12) and not len(measure.crossings(system.on, R))
    for share in (0.9, 0.5):
        z, R = system._eased(y, Q, state, -way, 0.0, room=share * gone)
        assert 0 < np.abs(R - Q).max() <= share * gone * (1 + 1e-9) or np.array_equal(R, Q)


def test_a_load_that_follows_the_form_comes_to_rest_with_it(pressed):
    system, path, places = pressed
    before, asked, shape = (system.cells.S, system.cells.a), [1.0], system.cells.volume.shape

    def load(x, s, still=0.0):
        r = 2 - np.ptp(x[:, 0]) / np.ptp(system.X[:, 0])
        if abs(r - asked[-1]) <= still:
            return None
        asked.append(r)
        across = np.broadcast_to([1.0, 0, 0], (*shape, 3))
        return np.ascontiguousarray(law.matrix(np.full(shape, MU), across, np.full(shape, r))), system.cells.a

    try:
        x, report = system.settle(places[-1][1], path(1.0), load=load)
        assert report.settled and report.residual <= equilibrium.FORCE and report.move <= equilibrium.MOVE
        assert len(asked) > 2 and asked[-1] < 0.99 and load(x, 1.0, equilibrium.STILL) is None
    finally:
        system.cells.S, system.cells.a = before


def test_steps_of_the_few_between_those_of_all_come_to_the_same_rest_in_no_more_of_these(pressed, monkeypatch):
    system, path, places = pressed
    x = places[-1][1] + np.where(system.free[:, None], 0.0004 * np.sin(300 * system.X[:, [1, 2, 0]]), 0)
    x = places[-1][1] + 0.3 * (x - places[-1][1])
    found, real, parts = [], equilibrium.System._part, []
    monkeypatch.setattr(equilibrium, "SOON", 0)
    monkeypatch.setattr(equilibrium.System, "_part", lambda self, *given: parts.append(1) or real(self, *given))
    for levels in ((), equilibrium.LEVELS):
        monkeypatch.setattr(equilibrium, "LEVELS", levels)
        system.begin()
        found.append(system.settle(x, path(1.0)))
    (one, first), (other, second) = found
    assert parts and first.settled and second.settled and second.steps <= first.steps
    assert np.abs(one - other).max() < 2e-6


def test_the_bones_are_pushed_apart_by_the_same_force(pressed):
    system, path, places = pressed
    system.begin()
    x, _ = system.settle(places[-1][1], path(1.0))
    force = system.reactions(x, path(1.0))
    down, up = force["floor"][0], force["plate"][0]
    assert up[2] > 0 and down[2] < 0
    assert np.linalg.norm(up + down) < 1e-3 * np.linalg.norm(up)


@pytest.mark.parametrize("looked", [False, True], ids=["", "with joints that close"])
def test_a_gap_too_narrow_for_the_tissue_is_said_and_not_passed_off_as_reached(looked):
    V, F = box([0.001, 0.001, 0.0005], [0.019, 0.019, 0.0195], (3, 3, 3))
    floor = equilibrium.Bone("floor", *box([-0.02, -0.02, -0.01], [0.04, 0.04, -0.0002], (2, 2, 1)))
    plate = equilibrium.Bone("plate", *box([-0.021, -0.019, 0.0202], [0.041, 0.042, 0.03], (2, 2, 1)))
    block = soft("block", V, F, 0.005, lambda X: np.where(X[:, 2] < 0.002, 0, -1))
    block.tied = np.where((V[:, 2] < 0.005)[:, None], [1, -1], -1)
    system = equilibrium.System([block], [floor, plate], MU, 0.0005)
    shut = (lambda T, how="closed": np.zeros(len(system.on.faces), bool)) if looked else None
    places = list(system.follow(moved((0, 0, 0), (0, 0, -0.03)), system.X, step=0.1, shut=shut))
    s, x, last = places[-1]
    assert not last.settled and last.why and 0.3 < s < 0.68
    assert last.gap > 0 and last.least_volume > 0
    assert all(r.settled for *_, r in places[:-1])


def test_bones_that_all_but_meet_are_let_through_the_tissue_and_met_again_as_they_part():
    V, F = box([0.001, 0.001, 0.0005], [0.019, 0.019, 0.0195], (3, 3, 3))
    floor = equilibrium.Bone("floor", *box([-0.02, -0.02, -0.01], [0.04, 0.04, -0.0002], (2, 2, 1)))
    plate = equilibrium.Bone("plate", *box([-0.021, -0.019, 0.0202], [0.041, 0.042, 0.03], (2, 2, 1)))
    block = soft("block", V, F, 0.005, lambda X: np.where(X[:, 2] < 0.002, 0, -1))
    block.tied = np.where((V[:, 2] < 0.005)[:, None], [1, -1], -1)
    system = equilibrium.System([block], [floor, plate], MU, 0.0005)

    def shut(T, how="closed"):
        return (np.arange(len(system.on.faces)) >= system.first_face[1]) & (0.0204 + T[1, 2, 3] < 0.012)

    path = moved((0, 0, 0), (0, 0, -0.018))
    s, x, last = list(system.follow(path, system.X, step=0.1, shut=shut))[-1]
    assert s == 1 and last.settled and system.on.bare.any()
    s, x, last = list(system.follow(path, x, start=1.0, stop=0.0, step=0.1, shut=shut))[-1]
    assert s == 0 and last.settled and not system.on.bare.any()
    assert np.abs(x - system.X).max() < 2e-4 and not len(measure.crossings(system.on, system.points(x, path(0.0))))


def test_what_bones_closed_on_is_drawn_out_of_them_as_soon_as_they_part():
    V, F = box([0.001, 0.001, 0.0005], [0.019, 0.019, 0.0195], (3, 3, 3))
    floor = equilibrium.Bone("floor", *box([-0.02, -0.02, -0.01], [0.04, 0.04, -0.0002], (2, 2, 1)))
    plate = equilibrium.Bone("plate", *box([-0.021, -0.019, 0.0202], [0.041, 0.042, 0.03], (2, 2, 1)))
    block = soft("block", V, F, 0.005, lambda X: np.where(X[:, 2] < 0.002, 0, -1))
    block.tied = np.where((V[:, 2] < 0.005)[:, None], [1, -1], -1)
    system = equilibrium.System([block], [floor, plate], MU, 0.0003)

    def shut(T, how="closed"):
        return (np.arange(len(system.on.faces)) >= system.first_face[1]) & (0.0204 + T[1, 2, 3] < 0.018)

    path = moved((0, 0, 0), (0, 0, -0.004))
    _, there, _ = list(system.follow(path, system.X, stop=0.4, step=0.1, shut=shut))[-1]
    s, x, last = list(system.follow(path, there, start=0.4, step=0.1, shut=shut))[-1]
    P = system.points(x, path(1.0))
    assert s == 1 and last.settled and P[: len(V), 2].max() > P[system.start[2] : system.start[3], 2].min() + 0.002
    s, x, last = list(system.follow(path, x, start=1.0, stop=0.4, step=0.1, shut=shut))[-1]
    P = system.points(x, path(0.4))
    assert s == 0.4 and last.settled and system.out is None and not system.on.bare.any()
    assert not len(measure.crossings(system.on, P)) and P[: len(V), 2].max() < 0.0188
    assert np.abs(x - there).max() < 5e-5


def test_flesh_that_gives_is_let_go_past_the_bone_it_lies_on_first_and_drawn_out_of_it_again():
    V, F = box([0.001, 0.001, 0.0005], [0.019, 0.019, 0.0025], (6, 6, 1))
    floor = equilibrium.Bone("floor", *box([-0.02, -0.02, -0.01], [0.04, 0.04, 0.0], (15, 15, 1)))
    plate = equilibrium.Bone("plate", *box([-0.021, -0.019, 0.0055], [0.041, 0.042, 0.02], (15, 15, 1)))
    system = equilibrium.System([soft("block", V, F, 0.005)], [floor, plate], MU, 0.0003)
    P, x, closed = system.rest.copy(), system.X, np.zeros(len(system.on.faces), bool)
    move, D, bow = np.zeros_like(x), np.zeros_like(P), np.zeros(len(P))
    D[system.start[2] : system.start[3], 2] = -0.004
    beds = lambda: {int(b) for b in system.on.tied[: len(V)].ravel() if b > 0}  # noqa: E731
    before = system.on.tied.copy()
    assert not system._let_by(x, P, move, D, bow, closed, closed)
    system.yields[: len(V)] = True
    assert not system._let_by(x, P, move, D, bow, closed, closed) and not beds()
    closed[system.first_face[1] :] = True
    assert system._let_by(x, P, move, D, bow, closed, closed) and beds() == {1}
    points = system.by[0][0]
    assert (np.linalg.norm(P[points] - P[points].mean(0), axis=1) < 2 * equilibrium.ROUND).all()
    assert system._let_by(x, P, move, D, bow, closed, closed) and beds() == {1, 2}
    system._held_again()
    assert np.array_equal(system.on.tied, before) and not system.by
    let = np.flatnonzero(V[:, 2] < 0.001)
    system.on.tied[let, 1] = 1
    P[: len(V), 2] -= 0.0015
    out = expel.places(system.on, P, ~closed & closed, ~closed & closed, MU, [(let, 1)])
    at = np.einsum("nk,nki->ni", out.shares[:, :3], P[out.pairs[:, :3]])
    assert (at[:, 2] < expel.CLEAR).all() and np.allclose(out.ways, [0, 0, 1], atol=1e-6)
    assert np.allclose(out.levels, np.minimum(expel.CLEAR, at[:, 2] + expel.STEP))
    assert expel.places(system.on, P, ~closed & closed, closed, MU, [(let, 1)]) is None


def test_the_forces_and_stiffness_of_what_draws_tissue_out_are_those_of_its_energy():
    rng = np.random.default_rng(2)
    P, ways = rng.normal(size=(9, 3)), rng.normal(size=(5, 3))
    ways /= np.linalg.norm(ways, axis=1, keepdims=True)
    shares = np.concatenate([rng.dirichlet(np.ones(3), 5), -np.ones((5, 1))], axis=1)
    pairs = np.array([[0, 1, 2, 8], [1, 2, 3, 8], [4, 5, 6, 7], [2, 5, 6, 7], [0, 3, 6, 8]])
    at = np.einsum("nk,nki,ni->n", shares[:, :3], P[pairs[:, :3]], ways)
    out = expel.Out(pairs, shares, ways, at + [0.3, 0.2, -0.1, 0.5, 0.1], rng.uniform(1, 2, 5))
    E, g, H = out.pressed(P)
    assert g[2].any() == 0 and H[2].any() == 0 and g[[0, 1, 3, 4]].any((1, 2)).all()
    assert np.allclose(g.sum(1), 0)
    d, e = rng.normal(size=P.shape), 1e-6
    d[7:] = 0
    slope = (out.pressed(P + e * d, False)[0] - out.pressed(P - e * d, False)[0]) / (2 * e)
    assert np.isclose(slope, np.einsum("nki,nki->", g, d[pairs]), rtol=1e-6)
    bend = (out.pressed(P + e * d, False)[1] - out.pressed(P - e * d, False)[1]) / (2 * e)
    assert np.allclose(bend.reshape(5, 12), np.einsum("nij,nj->ni", H, d[pairs].reshape(5, 12)), atol=1e-6)


def test_nothing_begins_where_surfaces_already_pass_through_each_other_or_an_element_is_inside_out():
    low, high = box([0.001, 0.001, 0.001], [0.019, 0.019, 0.019], (3, 3, 3)), box([0.021] * 3, [0.039] * 3, (3, 3, 3))
    stand = equilibrium.Bone("stand", *box([0.1, 0, 0], [0.11, 0.01, 0.01], (1, 1, 1)))
    softs = [soft(name, *mesh, 0.01, lambda X: np.where(X[:, 2] == X[:, 2].min(), 0, -1))
             for name, mesh in (("low", low), ("high", high))]  # fmt: skip
    system = equilibrium.System(softs, [stand], MU, 0.0005)
    path, x = moved((0, 0, 0)), system.X.copy()
    ((s, _, fine),) = system.follow(path, x, step=1.0)
    assert s == 1 and fine.settled
    x[system.of_soft[1]] -= 0.008
    system.softs[0].held[:], system.softs[1].held[:] = -1, -1
    system.held[:], system.free[:] = -1, True
    ((s, _, crossed),) = system.follow(path, x, step=1.0)
    assert s == 0 and not crossed.settled and "low and high" in crossed.why
    assert system.again(x, path(0.0)) is None
    x = system.X.copy()
    x[0] = x[7] + (x[7] - x[0])
    ((s, _, turned),) = system.follow(path, x, step=1.0)
    assert s == 0 and not turned.settled and "inside out" in turned.why


def _turning(angle, about):

    def at(s):
        c, w, T = np.cos(s * angle), np.sin(s * angle), np.tile(np.eye(4), (2, 1, 1))
        T[1, :2, :2] = [[c, -w], [w, c]]
        T[1, :3, 3] = about - T[1, :3, :3] @ about
        return T

    return at


def test_a_bone_that_swings_out_is_met_on_its_arc_though_the_straight_way_misses():
    V, F = box([0.069, 0.069, 0.001], [0.099, 0.099, 0.019], (4, 4, 3))
    block = soft("block", V, F, 0.01, lambda X: np.where(X[:, :2].sum(1) > 0.185, 0, -1))
    wall = equilibrium.Bone("wall", *box([0.2, 0.2, 0], [0.22, 0.22, 0.02], (1, 1, 1)))
    rod = equilibrium.Bone("rod", *box([0.0, -0.004, 0.004], [0.108, 0.004, 0.016], (10, 1, 1)))
    system = equilibrium.System([block], [wall, rod], MU, 0.0005)
    path = _turning(np.pi / 2, np.zeros(3))
    x, P = system.placed(path(0.0))
    D = system.points(x, path(1.0)) - P
    half = system.points(x, path(0.5))
    bow = np.linalg.norm(half - (P + D / 2), axis=1).max()
    assert touch.safe_step(system.on, P, D) == 1.0 and touch.safe_step(system.on, P, D, 1.5 * bow) < 1.0
    way = []
    stations = np.linspace(0.1, 0.9, 9)
    places = list(system.follow(path, system.X, step=0.05, stations=stations, most=0.05, log=way.append))
    assert len(places) == 10 and len(way) >= 20 and all(r.gap > 0 and r.least_volume > 0 for r in way)
    assert places[-1][0] == 1.0 and all(r.settled and r.gap > 0 and r.least_volume > 0 for *_, r in places)
    pushed = max(np.abs(y - system.X).max() for _, y, _ in places)
    assert pushed > 0.004


def _mirrored(body, hold):
    swap = [0, 2, 1, 3, 4, 6, 5, 7]
    ways = list(itertools.permutations(range(3)))
    twin = [ways.index(tuple({0: 0, 1: 2, 2: 1}[axis] for axis in way)) for way in ways]
    own, M = body.cells, np.array([-1.0, 1.0, 1.0])
    made = cells.Cells(own.X * M, own.corners[:, swap], own.volume[:, twin], own.S[:, twin] * np.outer(M, M),
                       own.a[:, twin] * M, own.k[:, twin], own.bulk, own.loose)  # fmt: skip
    return equilibrium.Soft("twin", body.V * M, body.F[:, [0, 2, 1]], made, body.nodes, body.share, body.cell, hold)


def test_what_is_built_and_loaded_as_a_mirror_image_comes_to_rest_as_one():
    V, F = box([0.021, 0.001, 0.0005], [0.049, 0.029, 0.0395], (4, 4, 6))
    right = soft("block", V, F, 0.01, lambda X: np.where(X[:, 2] < 0.005, 0, -1), m=(0.6, 0, 0.8), k=4, r=0.95)
    left = _mirrored(right, np.where(right.held >= 0, 1, -1))
    floor = box([0.0, -0.02, -0.02], [0.07, 0.06, -0.01], (3, 3, 1))
    plate = box([0.0, -0.02, 0.04], [0.07, 0.06, 0.05], (3, 3, 1))
    M, bones = np.array([-1.0, 1, 1]), []
    for V, F in (floor, plate):
        bones += [equilibrium.Bone("right", V, F), equilibrium.Bone("left", V * M - [0.002, 0, 0], F[:, [0, 2, 1]])]
    bones = [bones[0], bones[1], bones[2], bones[3]]
    for bone, name in zip(bones, ("floor right", "floor left", "plate right", "plate left")):
        bone.name = name
    system = equilibrium.System([right, left], bones, MU, 0.0005)
    path = moved((0, 0, 0), (0, 0, 0), (0.002, 0.001, -0.007), (-0.002, 0.001, -0.007))
    s, x, last = list(system.follow(path, system.X, step=0.1))[-1]
    assert s == 1.0 and last.settled
    ours, theirs = x[system.of_soft[0]], x[system.of_soft[1]] * M
    assert np.abs(ours - theirs).max() <= 1e-4
    force = system.reactions(x, path(1.0))
    ours, theirs = force["plate right"][0], force["plate left"][0] * M
    assert np.linalg.norm(ours - theirs) <= 0.005 * np.linalg.norm(ours)


def test_muscle_and_tendon_in_a_row_pull_as_two_springs():
    from .test_tissue_cells import block, settle

    row, soft_, stiff = block((40, 2, 2)), 1.0, 5.0
    tendon = row.X[row.corners][:, :, 0].mean(1) > 20
    mu = np.where(tendon, stiff, soft_)
    row.S = np.ascontiguousarray(mu[:, None, None, None] * np.broadcast_to(np.eye(3), row.S.shape))
    row.bulk, row.loose = 2 / 3 * mu, 0.05 * mu
    free = np.ones(row.X.shape, bool)
    ends = (row.X[:, 0] < 1e-9) | (row.X[:, 0] > 40 - 1e-9)
    free[ends, 0] = False
    middle = np.abs(row.X[:, 1:] - 1) < 1e-9
    free[middle.all(1), 1:] = False
    free[middle[:, 1] & (row.X[:, 1] > 2 - 1e-9), 2] = False
    longer = 0.02
    x = settle(row, row.X * [1 + longer / 40, 1, 1], free)
    pull = cells.evaluate(row, x, stiffness=False)[1][:, 0]
    left, right = pull[row.X[:, 0] < 1e-9].sum(), pull[row.X[:, 0] > 40 - 1e-9].sum()
    E = 2 * np.array([soft_, stiff])
    expected = longer / (20 / (E * 4)).sum()
    assert right == pytest.approx(expected, rel=0.005) and left == pytest.approx(-right, rel=0.001)


def test_a_bond_holds_its_points_to_the_bone_and_hands_its_force_on():
    V, F = box([0.001, 0.001, 0.0005], [0.029, 0.029, 0.0395], (4, 4, 6))
    block = soft("block", V, F, 0.01)
    low, high = V[:, 2] < 0.001, V[:, 2] > 0.039
    block.bound = np.where(low, 0, np.where(high, 1, -1))
    block.tied = np.where(low, 1, np.where(high, 2, -1))[:, None]
    floor = equilibrium.Bone("floor", *box([-0.02, -0.02, -0.01], [0.05, 0.05, 0.0], (2, 2, 1)))
    plate = equilibrium.Bone("plate", *box([-0.02, -0.02, 0.04], [0.05, 0.05, 0.05], (2, 2, 1)))
    system = equilibrium.System([block], [floor, plate], MU, 0.0003)
    path = moved((0, 0, 0), (0.004, 0, 0.008))
    s, x, last = list(system.follow(path, system.X, step=0.25, most=0.5))[-1]
    assert s == 1.0 and last.settled and 0 < last.slip <= 2e-4
    P = system.points(x, path(1.0))[: system.soft_points]
    assert np.abs(P[high] - V[high] - [0.004, 0, 0.008]).max() <= 2e-4 and np.abs(P[low] - V[low]).max() <= 2e-4
    force = system.reactions(x, path(1.0))
    down, up = force["floor"][0], force["plate"][0]
    assert up[2] < 0 < down[2] and np.linalg.norm(up + down) < 1e-3 * np.linalg.norm(up)


def test_an_end_of_a_few_points_is_held_as_well_as_a_wide_one():
    V, F = box([0.001, 0.001, 0.0005], [0.029, 0.029, 0.0395], (4, 4, 6))
    block = soft("block", V, F, 0.01)
    low, high = (V[:, 2] < 0.001) & (np.abs(V[:, :2] - 0.015) < 0.009).all(1), V[:, 2] > 0.039
    block.bound = np.where(low, 0, np.where(high, 1, -1))
    block.tied = np.where(V[:, 2] < 0.001, 1, np.where(high, 2, -1))[:, None]
    floor = equilibrium.Bone("floor", *box([-0.02, -0.02, -0.01], [0.05, 0.05, 0.0], (2, 2, 1)))
    plate = equilibrium.Bone("plate", *box([-0.02, -0.02, 0.04], [0.05, 0.05, 0.05], (2, 2, 1)))
    system = equilibrium.System([block], [floor, plate], MU, 0.0003)
    held = system.bonds[system.core, 0]
    few = held[low[held]]
    assert len(few) == equilibrium.HOLD < low.sum() == 9
    path = moved((0, 0, 0), (0.0, 0, 0.004))
    s, x, last = list(system.follow(path, system.X, step=0.25, most=0.5))[-1]
    off = np.linalg.norm(system.points(x, path(1.0))[held] - V[held] - np.outer(high[held], [0, 0, 0.004]), axis=1)
    assert s == 1.0 and last.settled and off.max() <= 2e-4 and last.slip == pytest.approx(off.max(), rel=1e-6)
    block.weak = low
    system = equilibrium.System([block], [floor, plate], MU, 0.0003)
    held = system.bonds[system.core, 0]
    assert not low[held].any() and high[held].any()


def test_a_contact_given_up_is_written_down_with_the_place_and_the_bodies():
    V, F = box([0.001, 0.001, 0.0005], [0.019, 0.019, 0.0195], (3, 3, 3))
    floor = equilibrium.Bone("floor", *box([-0.02, -0.02, -0.01], [0.04, 0.04, -0.0002], (2, 2, 1)))
    plate = equilibrium.Bone("plate", *box([-0.021, -0.019, 0.0202], [0.041, 0.042, 0.03], (2, 2, 1)))
    block = soft("block", V, F, 0.01, lambda X: np.where(X[:, 2] < 0.002, 0, -1))
    block.tied = np.where((V[:, 2] < 0.005)[:, None], [1, -1], -1)
    system = equilibrium.System([block], [floor, plate], MU, 0.0005)
    path = moved((0, 0, 0), (0, 0, -0.002))
    *_, (_, x, report) = system.follow(path, system.X, step=0.2)
    assert report.settled and report.contacts
    P = system.points(x, path(1.0))
    D = np.where((system.on.body == 2)[:, None], [0, 0, -0.001], 0.0)
    straight = np.zeros(len(P))
    for joint in (False, True):
        system.begin()
        system.yields[: system.soft_points] = joint
        assert not system._give_up(0.7, P, D, straight, equilibrium.CRUSHED) and not system.given
        before, count = touch.safe_step(system.on, P, D), 0
        while touch.safe_step(system.on, P, D) < 1:
            assert system._give_up(0.7, P, D, straight, 0.0)
            count += 1
            assert count < equilibrium.MOST_GIVEN
        assert before < 0.7 and count == len(system.given)
        for one in system.given:
            assert one.at == 0.7 and set(one.bodies) == {"block", "plate"} and one.joint == joint
            assert one.gap > 0 and len(one.points) == 4


def test_what_a_bone_is_said_not_to_press_on_it_does_not():
    V, F = box([0.001, 0.001, 0.0005], [0.019, 0.019, 0.0195], (3, 3, 3))
    under = box([-0.02, -0.02, -0.01], [0.04, 0.04, 0.0004], (2, 2, 1))
    for tied, pressed_ in ((None, True), (np.zeros((len(under[0]), 1), int), False)):
        floor = equilibrium.Bone("floor", *under, tied)
        system = equilibrium.System([soft("block", V, F, 0.01)], [floor], MU, 0.0005)
        state = system.state(system.X, system.points(system.X, np.eye(4)[None]), stiffness=False)
        assert (state.count > 0) == pressed_


def test_pushes_part_what_is_too_near_and_never_pull(monkeypatch):
    rng = np.random.default_rng(6)
    A = rng.normal(size=(12, 12))
    A, b = A @ A.T + np.eye(12), rng.normal(size=12)
    found = []
    for compiled in (True, False):
        if not compiled:
            monkeypatch.setattr(equilibrium, "_kernel", lambda name: None)
        f = equilibrium._pushed(A, b, rounds=2000)
        left = A @ f - b
        assert f.min() >= 0 and left.min() > -1e-4 and np.abs(f * left).max() < 1e-4
        found.append(f)
    assert np.allclose(*found, atol=1e-9)


def test_a_sealed_edge_can_have_a_second_closed_pair_of_faces():
    first = np.array([[0, 2, 1], [1, 2, 3], [0, 1, 3], [2, 0, 3]])
    F = np.concatenate([first, np.array([0, 1, 4, 5])[first]])
    assert np.array_equal(equilibrium._closed_surface(F), F)
    assert equilibrium._closed_surface(F[:-1]) is None


def test_a_free_triangle_on_two_sealed_edges_carries_no_pressure():
    F = np.array([[0, 2, 1], [1, 2, 3], [0, 1, 3], [2, 0, 3]])
    sealed = np.concatenate([F, np.array([0, 4, 5, 6])[F]])
    fin = np.array([[1, 0, 4]])
    with_fin = np.concatenate([sealed, fin])
    faces = equilibrium._closed_surface(with_fin)
    assert np.array_equal(faces, sealed)
    assert equilibrium._closed_surface(fin) is None
    assert equilibrium._closed_surface(np.concatenate([sealed[:-1], fin])) is None
    assert equilibrium._closed_surface(np.concatenate([sealed, [[1, 4, 7]]])) is None
    P = np.random.default_rng(6928).normal(size=(7, 3))
    volume, gradient = equilibrium._enclosed(P, faces)
    moved, after = equilibrium._enclosed(P + [1.0, -3.0, 0.6], faces)
    assert moved == pytest.approx(volume) and np.allclose(gradient, after)
    assert np.allclose(gradient.sum(0), 0.0)


def test_a_reversing_contact_uses_the_secant_only_if_it_shortens_the_next_step():
    step = np.array([1.0, -2.0, 0.0])
    assert equilibrium._shorter(step, 2 * step, -3 * step) == pytest.approx(0.2)
    assert equilibrium._shorter(step, 3 * step, -step) == pytest.approx(0.25)
    assert equilibrium._shorter(step, None, -step) == 0.5
    assert equilibrium._shorter(step, -step, -step) == 0.5
    assert equilibrium._shorter(step, step, step) is None
    assert equilibrium._shorter(4 * step, step, -step) is None
    assert equilibrium._shorter(step * 0, step, -step) is None


def test_a_failed_factor_stops_the_step_even_when_the_force_is_small(pressed, monkeypatch):
    s, path, places = pressed
    _, x, _ = places[-1]
    s.begin()

    def unsupported(*args):
        raise equilibrium.fronts.NotPositive("no support")

    monkeypatch.setattr(s, "_factorized", unsupported)
    _, report = s.settle(x, path(1.0))
    assert not report.settled
    assert report.why == equilibrium.UNRESISTED
    assert not np.isfinite(report.move)
