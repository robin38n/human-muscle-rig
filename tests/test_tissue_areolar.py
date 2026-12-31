import numpy as np
import pytest

from pipeline.tissue import areolar, equilibrium

from .test_tissue_equilibrium import MU, box, moved, soft

GAP = 0.001


def parallel_layers(d, cosine):
    face = np.arange(d.size, dtype=np.int64).reshape(d.shape)
    faces = np.arange(3 * d.size, dtype=np.int64).reshape(-1, 3)
    x = np.zeros((d.shape[1], 3))
    triangles = np.tile([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]], (d.size, 1, 1))
    triangles[:, :, 2] = d.ravel()[:, None]
    return areolar._shares(d, cosine, (triangles.reshape(-1, 3), faces, x, face))


def test_passing_a_shared_face_keeps_the_body_behind_it_hidden_at_contact():
    from types import SimpleNamespace

    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=float)
    tied = np.full((len(P), 2), -1)
    tied[1, 1] = 0
    on = SimpleNamespace(body=np.array([1, 1, 1, 0]), faces=np.array([[0, 1, 2]]), reach=np.full(4, GAP), tied=tied)
    at = np.array([3, 3, 3, 3])
    normal = np.tile([0, 0, -1.0], (len(at), 1))
    distance = np.array([[0, 0.01, 0.01, 1.0], [2, 2, 2, 2]]) * GAP
    cosine = np.array([[0, -1, 1, -1], [1, 1, 1, 1]], dtype=float)
    face = np.zeros_like(cosine, dtype=int)
    before = cosine.copy()
    areolar._at_seam(on, P, at, normal, distance, face, cosine)
    np.testing.assert_allclose(cosine[0], [1, 0.98, 1, -1])
    assert np.array_equal(parallel_layers(distance, cosine)[1][1], [0, 0, 0, 1])
    tied[1, 1] = 2
    cosine = before.copy()
    areolar._at_seam(on, P, at, normal, distance, face, cosine)
    assert np.array_equal(cosine, before)


@pytest.fixture
def pair():
    V, F = box([0.001, 0.001, GAP], [0.079, 0.021, 0.009], (12, 3, 1))
    ends = lambda X: np.where((X[:, 0] < 0.012) | (X[:, 0] > 0.068), 0, -1)  # noqa: E731
    muscle = soft("muscle", V, F, 0.008, ends)
    held = equilibrium.Bone("held", *box([0.0, 0.0, 0.05], [0.01, 0.01, 0.06], (1, 1, 1)))
    plate = equilibrium.Bone("plate", *box([-0.06, -0.06, -0.01], [0.14, 0.08, 0.0], (20, 14, 1)))
    system = equilibrium.System([muscle], [held, plate], MU, 0.0003)
    system.areolar = areolar.Areolar(system.on, system.rest, 1, [0, 1, 2], np.ones(len(system.rest), bool))
    return system, system.areolar


def _off(system, way):
    P = system.points(system.X, moved((0, 0, 0), way)(1.0))
    system.areolar.look(P)
    return P, system.areolar.glide(P)


def test_a_neighbour_that_parts_is_drawn_by_the_pressure_over_the_surface_that_faced_it(pair):
    system, between = pair
    P, pull = _off(system, (0, 0, 0))
    assert pull.pressed(P)[0] == 0 and not pull.pressed(P)[1].any()
    assert (system.rest[between.points, 2] == GAP).all()
    for part in (0.003, 0.007):
        P, pull = _off(system, (0, 0, -part))
        _, g, _ = pull.pressed(P)
        assert -g[:, 0].sum(0) == pytest.approx([0, 0, -areolar.PULL * 0.078 * 0.020], rel=0.02, abs=1e-9)
        assert not g[:, 1:].any()
    P, pull = _off(system, (0, 0, -areolar.FAR - 0.001))
    assert not len(pull.pairs)


def test_nothing_holds_neighbours_against_gliding(pair):
    system, _ = pair
    P, pull = _off(system, (0, 0, -0.004))
    energy = pull.pressed(P)[0]
    for way in ((0.013, 0.007, -0.004), (-0.021, 0.0, -0.004)):
        Q = system.points(system.X, moved((0, 0, 0), way)(1.0))
        its = system.areolar.glide(Q)
        assert its.pressed(Q)[0] == pytest.approx(energy, rel=1e-9)
        assert np.abs(its.pressed(Q)[1][:, 0, :2]).max() < 1e-9 * areolar.PULL
        assert np.abs(its.faces - pull.faces).max() > 0.004


def test_each_pull_glides_as_far_as_when_every_point_is_checked_on_every_stride(pair, monkeypatch):
    system, between = pair
    P, _ = _off(system, (0, 0, -0.004))
    which, face, _ = between.pulls
    P[between.points[which], 0] += 0.009 * (np.arange(len(face)) % 4)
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


@pytest.mark.skipif(areolar._glide() is None, reason="needs the native triangle projection")
def test_gliding_in_rust_keeps_every_face_and_force_from_numpy(pair, monkeypatch):
    s, layer = pair
    P, _ = _off(s, (0.0, 0.0, -0.003))
    which, face, _ = layer.pulls
    start, call = face.copy(), areolar._glide()
    called = []

    def glide(*args):
        called.append(len(args[-1]))
        call(*args)

    rng = np.random.default_rng(265)
    for step in (0, 1, areolar.STRIDES):
        monkeypatch.setattr(areolar, "STRIDES", step)
        for size in (0.0, 0.0001, 0.004, 0.02):
            Q = P + rng.normal(size=P.shape) * size
            face[:] = start
            monkeypatch.setattr(areolar, "_glide", lambda: None)
            slow = layer.glide(Q)
            expected = face.copy()
            face[:] = start
            monkeypatch.setattr(areolar, "_glide", lambda: glide)
            fast = layer.glide(np.asfortranarray(Q))
            assert face.tobytes() == expected.tobytes()
            for a, b in zip((slow.faces, *slow.pressed(Q)), (fast.faces, *fast.pressed(Q))):
                assert np.array_equal(a, b)
    assert called == [len(which)] * 12


@pytest.mark.skipif(areolar._glide() is None, reason="needs the native triangle projection")
def test_a_tied_face_and_a_gain_below_a_nanometre_leave_a_pull_where_it_was():
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0], [0, 0, 0.0]])
    faces = np.array([[0, 1, 2], [4, 1, 2]], np.int64)
    ring = np.array([[1, 0], [0, 1]], np.int64)
    face, points = np.array([0], np.int64), np.array([3], np.int64)
    for distance, expected in ((0.0, 0), (0.5e-9, 0), (2e-9, 1)):
        P[4, 2] = distance
        areolar._glide()(P, faces, ring, points, 1, 2, 1, face, np.empty(2, np.int64), np.empty(2), np.empty_like(face))
        assert face[0] == expected


@pytest.mark.skipif(areolar._glide() is None, reason="needs the native triangle projection")
def test_a_truncated_ring_can_leave_out_the_start_and_break_ties_by_the_ring_order():
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0], [0, 0, -0.5]])
    faces = np.array([[0, 1, 2], [4, 1, 2], [4, 1, 2]], np.int64)
    ring = np.array([[2, 1], [1, 0], [2, 0]], np.int64)
    face = np.array([0], np.int64)
    args = (
        P,
        faces,
        ring,
        np.array([3], np.int64),
        1,
        2,
        1,
        face,
        np.empty(2, np.int64),
        np.empty(2),
        np.empty_like(face),
    )
    areolar._glide()(*args)
    assert face[0] == 2
    areolar._glide()(*args)
    assert face[0] == 0


def test_what_draws_neighbours_together_has_the_forces_and_the_stiffness_that_its_energy_asks_for(pair):
    system, _ = pair
    rng = np.random.default_rng(2)
    P, pull = _off(system, (0, 0, -0.0006))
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


def test_rest_reports_the_force_left_after_refreshing_the_pulls(pair):
    system, _ = pair
    system.begin()
    T = moved((0, 0, 0), (0, 0, -0.004))(1.0)
    x, report = system.settle(system.X, T)
    assert report.settled
    system._hold()
    P = system._looked(system.points(x, T))
    measured = system.residual(system.state(x, P, stiffness=False))
    assert measured <= equilibrium.FORCE
    assert report.residual == pytest.approx(measured)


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
    assert system.reactions(x, path(1.0))["held"][0][2] < -0.1


def test_a_partial_face_leaves_the_rest_of_the_area_for_what_lies_behind_it():
    d = np.array([[0.004, 0.001, 0.003, 0.002, 0.020], [0.002, 0.004, 0.003, 0.005, 0.002]])
    cosine = np.array([[1.0, 0.3, 0.45, 0.6, 1.0], [0.45, 1.0, 0.45, 1.0, 0.0]])
    at, weight = parallel_layers(d, cosine)
    assert np.array_equal(at[0][0], [1, 0, 0, 0, 1])
    assert np.allclose(weight[0], [0.225, 0.0, 0.225, 0.6, 0.0])
    assert np.allclose(weight[1], [0.5, 1.0, 0.1125, 0.0, 0.0])
    assert (weight.sum(0) <= 1).all()


def test_only_the_nearest_surface_of_a_body_can_face_a_point():
    P = np.array(
        [
            [0.0, 0.0, 0.001],
            [1.0, 0.0, 0.001],
            [0.0, 1.0, 0.001],
            [0.0, 0.0, 0.004],
            [0.003, 0.0, 0.004],
            [0.0, 0.003, 0.004],
        ]
    )
    F = np.array([[0, 1, 2], *([[3, 4, 5]] * 8), [2, 0, 1]], np.int64)
    X = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.002], [0.0, 0.0, 0.5], [1.0, 0.0, 0.0]])
    out = np.tile([0.0, 0.0, 1.0], (len(X), 1))
    its = np.arange(len(F) - 1, -1, -1, dtype=np.int64)
    some = np.arange(3)
    for find in [None, areolar._facing()]:
        d, c, face = np.full(len(X), np.inf), np.zeros(len(X)), np.full(len(X), -1)
        if find:
            boxes = np.empty((2 * len(its), 6))
            find(P, F, its, len(its), boxes, X, out, some, len(some), areolar.FAR, d, c, face)
        else:
            areolar._nearest(P, F, its, X, out, some, d, c, face)
        assert np.array_equal(face, [0, 0, -1, -1])
        assert np.array_equal(d, [0.001, 0.001, np.inf, np.inf])
        assert np.array_equal(c, [1.0, -1.0, 0.0, 0.0])


@pytest.mark.skipif(areolar._facing() is None, reason="needs the native triangle search")
def test_a_refitted_tree_matches_all_triangles_within_reach(pair, monkeypatch):
    system, layer = pair
    find = areolar._facing()
    rng = np.random.default_rng(1284)
    for change in (0.0, 0.001, 0.004, 0.007):
        P = system.rest + rng.normal(size=system.rest.shape) * change
        monkeypatch.setattr(areolar, "_facing", lambda: None)
        slow = layer._before(P)
        monkeypatch.setattr(areolar, "_facing", lambda: find)
        fast = layer._before(np.asfortranarray(P))
        for a, b in zip(slow, fast, strict=True):
            assert np.array_equal(a, b)


def test_each_search_excludes_exactly_the_current_attachments(pair):
    system, layer = pair
    P = system.rest
    first = layer._before(P)
    points = layer.points[::2]
    body = system.on.body[system.on.faces[first[1], 0]]
    excluded = (body == 2) & np.isin(layer.points[first[0]], points)
    assert excluded.any() and not excluded.all()
    system.on.tied[points, -1] = 2
    for now, old in zip(layer._before(P), first):
        assert np.array_equal(now, old[~excluded])
    system.on.tied[points, -1] = -1
    for now, old in zip(layer._before(P), first):
        assert np.array_equal(now, old)


@pytest.mark.parametrize("dense", [False, True])
def test_two_facing_parts_of_one_body_hide_the_same_share_at_a_tie(monkeypatch, dense):
    from types import SimpleNamespace

    if dense:
        monkeypatch.setattr(areolar, "_facing", lambda: None)
    triangle = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], float) * GAP
    front = triangle + [0, 0, 1.5 * GAP]
    side = triangle[:, [2, 1, 0]] + [2 * GAP, 0, 0]
    back = triangle + [0, 0, 4 * GAP]
    V = np.concatenate([triangle, front, side, back])
    V[0] = 0.0
    on = SimpleNamespace(
        body=np.repeat([0, 1, 1, 2], 3),
        faces=np.arange(12, dtype=np.int64).reshape(-1, 3),
        tied=np.full((12, 1), -1),
        reach=np.full(12, GAP / 2),
        all_bare=lambda: None,
    )
    layer = areolar.Areolar(on, V, 1, [1, 2], np.arange(12) == 0)
    area = np.cross(V[1], V[2])[2] / 6

    def share(distance):
        V[3:6, 2] = distance
        _, face, force = layer._before(V)
        return force[face == 3].sum() / (area * areolar.PULL)

    assert share(GAP / 2) == 0
    assert share(2 * GAP) == pytest.approx(1 / 3)
    assert share(2 * GAP - 1e-12) == pytest.approx(1 / 3)
    assert share(2 * GAP + 1e-12) == pytest.approx(1 / 3)
    assert share(4 * GAP) == 1


@pytest.mark.skipif(areolar._facing() is None, reason="needs the native triangle search")
def test_a_second_projection_in_another_fold_agrees_with_a_search_of_all_the_faces():
    rng = np.random.default_rng(133)
    find = areolar._facing()
    rival = areolar.native.compiled("projection", "rival")
    V = rng.normal(size=(550, 3)) * 0.008
    F = rng.integers(0, len(V), size=(840, 3), dtype=np.int64)
    order = areolar.native.beside(V[F].mean(1))
    X = rng.normal(size=(95, 3)) * 0.011
    X[:3] = V[F[0]]
    out = rng.normal(size=X.shape)
    boxes = np.empty((2 * len(F), 6))
    far, face, cosine = np.full(len(X), np.inf), np.full(len(X), -1, np.int64), np.zeros(len(X))
    test = np.arange(len(X), dtype=np.int64)
    find(V, F, order, len(order), boxes, X, out, test, len(test), areolar.FAR, far, cosine, face)
    test = np.flatnonzero(face >= 0)
    second, weight = np.full(len(X), -1, np.int64), np.zeros(len(X))
    other, fraction = second.copy(), weight.copy()
    fold, amount = second.copy(), weight.copy()
    kin, portion = second.copy(), weight.copy()
    rival(V, F, order, boxes, X, test, face, far, areolar.FAR, second, weight, fold, amount)
    areolar._rivals(V, F, order, X, test, face, far, other, fraction, kin, portion)
    assert np.array_equal(kin, fold)
    assert np.array_equal(portion, amount)
    assert (weight > 0).any() and np.array_equal(other, second)
    assert np.array_equal(fraction, weight)


def test_refresh_keeps_the_small_pulls_as_well_as_the_large_ones(pair):
    _, layer = pair
    at = np.array([0, 1])
    faces = np.array([0, 1])
    which, face, force = layer.mixed((at, faces, np.array([1.0, 1e-6])), (at, faces, np.array([1.0, 1e-8])), 0.5)
    assert np.array_equal(which, at)
    assert np.array_equal(face, faces)
    assert np.array_equal(force, [1.0, 0.5 * (1e-6 + 1e-8)])


@pytest.mark.parametrize("first_balance", [12, None])
def test_exhausted_pull_updates_never_count_as_a_rest(pair, monkeypatch, first_balance):
    system, _ = pair
    system.begin()
    T = moved((0, 0, 0), (0, 0, 0))(1.0)
    calls = []

    def residual(x, P, force, share):
        calls.append(share)
        return 0.0 if len(calls) == first_balance else None

    monkeypatch.setattr(system, "_refreshed_residual", residual)
    _, report = system.settle(system.X, T, most=14)
    assert report.settled == (first_balance is not None)
    assert calls == [1.0] + [0.5] * ((first_balance or 14) - 1)


def test_motion_is_measured_after_the_neighbouring_pulls_have_been_refreshed(pair, monkeypatch):
    system, _ = pair
    system.begin()
    T = moved((0, 0, 0), (0, 0, 0))(1.0)
    solved = system._solved

    def restore(x, P, force, share):
        def again(rhs):
            step = solved(rhs)
            step[system.free, 2] += 2 * system.length * equilibrium.MOVE
            return step

        monkeypatch.setattr(system, "_solved", again)
        return 0.0

    monkeypatch.setattr(system, "_refreshed_residual", restore)
    monkeypatch.setattr(system, "_stepped", lambda *args: (None, 1.0))
    _, report = system.settle(system.X, T, most=3)
    assert not report.settled and report.residual <= equilibrium.FORCE and report.move > equilibrium.MOVE


def test_reversing_pulls_use_the_last_change_of_position_and_requested_step():
    old, step = np.array([3.0, 0.0]), np.array([1.0, 0.0])
    assert equilibrium._fraction(step, old, -step, 0.5) == 0.25
    assert equilibrium._fraction(step, old, -20 * step, 0.5) == 0.125
    assert equilibrium._fraction(3 * step, old, -step, 0.5) == 0.5
    assert equilibrium._fraction(-step, old, -step, 0.5) == 0.5
    assert equilibrium._fraction(step, old, old, 0.5) == 0.5
    assert equilibrium._fraction(step, old, step[::-1], 0.5) == 0.5


@pytest.mark.parametrize("balanced", [True, False])
def test_a_large_step_after_a_small_force_mixes_the_pulls_but_tests_the_full_load_again(pair, monkeypatch, balanced):
    system, layer = pair
    system.begin()
    T = moved((0, 0, 0), (0, 0, 0))(1.0)
    refresh, mix = system._refreshed_residual, layer.mixed
    events = []

    def update(*args):
        events.append("look")
        return refresh(*args)

    def damp(new, old, share):
        assert share == 0.5 and new is layer.pulls and old is not new
        events.append("mix")
        return mix(new, old, share)

    def solve(rhs):
        step = np.zeros_like(rhs)
        if events and events[-1] == "look" and (not balanced or events.count("look") < 3):
            step[system.free, 2] = 2 * system.length * equilibrium.MOVE
        return step

    def take(x, P, state, residual, asked):
        events.append("step")
        return (x, P, state), 1.0

    monkeypatch.setattr(system, "_refreshed_residual", update)
    monkeypatch.setattr(layer, "mixed", damp)
    monkeypatch.setattr(system, "_solved", solve)
    monkeypatch.setattr(system, "_stepped", take)
    _, report = system.settle(system.X, T, most=7)
    assert events == ["look", "step", "look", "mix", "step", "look"] + ([] if balanced else ["mix"])
    assert report.settled == balanced


def crease():
    P = np.array([[0, 0, -10], [0, 0, 10], [10, 0, 0], [0, 10, 0], [2, 2, 0]]) * 0.001
    F = np.array([[0, 1, 2], [1, 0, 3]], np.int64)
    body = np.array([1, 1, 1, 1, 0])
    on = areolar.touch.Surfaces.of(P, F, np.zeros(len(P), int), body, np.full((len(P), 1), -1), np.full(len(P), GAP))
    layer = areolar.Areolar(on, P, 1, [1], body == 0)
    layer.points = np.array([4], np.int64)
    layer.least, layer.gap = np.array([GAP]), np.zeros((1, 2))
    layer.pulls = np.array([0]), np.array([0], np.int64), np.array([1.0])
    return layer, P


def test_a_pull_turns_gradually_across_a_crease_and_does_not_double():
    layer, P = crease()
    forces = []
    for dx in (-1e-8, 0, 1e-8):
        P[-1, 0] = 0.002 + dx
        pull = layer.glide(P)
        assert len(pull.size) == 2 and sum(pull.size) == pytest.approx(1.0)
        forces.append(pull.pressed(P, False)[1].sum((0, 1)))
    assert np.allclose(forces, [0.5, 0.5, 0.0], atol=1e-5)
    layer.on.bare = np.array([False, True])
    pull = layer.glide(P)
    assert np.array_equal(pull.size, [1.0])
    assert np.allclose(pull.pressed(P, False)[1].sum((0, 1)), [0.0, 1.0, 0.0])


def test_a_pull_near_the_end_of_a_fold_is_continuous_when_both_projections_reach_an_edge():
    layer, P = crease()
    forces = []
    for dx in (-1e-8, 0, 1e-8):
        P[-1] = [0.003 + dx, 0.003, 0.008]
        pull = layer.glide(P)
        assert len(pull.size) == 2 and sum(pull.size) == pytest.approx(1.0)
        forces.append(pull.pressed(P, False)[1].sum((0, 1)))
    assert forces[1][0] == pytest.approx(forces[1][1])
    assert forces[1][2] > 0
    assert np.allclose(forces, forces[1], atol=1e-5)


@pytest.mark.parametrize("native", [False, True])
def test_either_face_of_the_same_nearest_edge_sees_the_fold(native, monkeypatch):
    if not native:
        monkeypatch.setattr(areolar, "_split", lambda: None)
    _, points = crease()
    P = np.vstack([points, [0.009, -0.01, 0.009]])
    P[4] = [0.003, 0.003, 0.008]
    F = np.array([[0, 1, 2], [1, 0, 3], [2, 1, 5]], np.int64)
    body = np.array([1, 1, 1, 1, 0, 1])
    on = areolar.touch.Surfaces.of(P, F, np.zeros(len(P), int), body, np.full((len(P), 1), -1), np.full(len(P), GAP))
    layer = areolar.Areolar(on, P, 1, [1], body == 0)
    face = np.array([0, 2], np.int64)
    points = np.array([4, 4], np.int64)
    i, other, share, keep = layer._between(P, points, face)
    np.testing.assert_array_equal(face, [0, 2])
    np.testing.assert_array_equal(i, [0, 1])
    np.testing.assert_array_equal(other, [1, 1])
    np.testing.assert_allclose(share, 0.5)
    np.testing.assert_allclose(keep, 0.5)
    on.bare = np.array([True, False, False])
    assert layer._between(P, points, face) is None


@pytest.mark.parametrize("native", [False, True])
def test_the_two_sides_of_a_hollow_can_meet_at_just_one_vertex(native, monkeypatch):
    if not native:
        monkeypatch.setattr(areolar, "_glide", lambda: None)
        monkeypatch.setattr(areolar, "_corner", lambda: None)
    P = np.array([[0, 0, 0], [8, 0, 0], [8, 0, 8], [0, 8, 8], [0, 8, 0], [3, 3, 1]]) * 0.001
    F = np.array([[0, 1, 2], [0, 3, 4]], np.int64)
    body = np.array([1, 1, 1, 1, 1, 0])
    on = areolar.touch.Surfaces.of(P, F, np.zeros(len(P), int), body, np.full((len(P), 1), -1), np.full(len(P), GAP))
    layer = areolar.Areolar(on, P, 1, [1], body == 0)
    layer.points = np.array([5], np.int64)
    layer.least, layer.gap = np.array([GAP]), np.zeros((1, 2))
    layer.pulls = np.array([0]), np.array([0], np.int64), np.array([1.0])
    for dx in (-1e-8, 0, 1e-8):
        P[-1, 0] = 0.003 + dx
        pull = layer.glide(P)
        assert len(pull.size) == 2 and sum(pull.size) == pytest.approx(1.0)
        np.testing.assert_allclose(pull.pressed(P, False)[1].sum((0, 1)), [0.5, 0.5, 0.0], atol=1e-5)
    layer.on.bare = np.array([False, True])
    assert np.array_equal(layer.glide(P).size, [1.0])
    layer.on.bare = None
    P[-1, 0] = 0.007
    assert np.array_equal(layer.glide(P).size, [1.0])


@pytest.mark.parametrize("native", [False, True])
def test_the_same_edge_keeps_the_same_pull_when_the_nearest_face_switches(native, monkeypatch):
    if not native:
        monkeypatch.setattr(areolar, "_corner", lambda: None)
        monkeypatch.setattr(areolar, "_split", lambda: None)
    P = np.array([[0, 0, 0], [13, 0, 0], [11, 3, -2], [12, -5, -0.2], [1.5, -5, 2.4], [2, 0, 2.4]]) * 0.001
    F = np.array([[0, 1, 2], [1, 0, 3], [3, 0, 4]], np.int64)
    body = np.array([1, 1, 1, 1, 1, 0])
    on = areolar.touch.Surfaces.of(P, F, np.zeros(len(P), int), body, np.full((len(P), 1), -1), np.full(len(P), GAP))
    layer = areolar.Areolar(on, P, 1, [1], body == 0)
    points, face = np.array([5, 5], np.int64), np.array([0, 1], np.int64)
    for y in (-5e-6, -8e-7, -7e-7, 0, 5e-6):
        P[-1, 1] = y
        rows, other, share, keep = layer._between(P, points, face)
        np.testing.assert_array_equal(rows, [0, 1])
        np.testing.assert_array_equal(other, [2, 2])
        assert 0 < share[0] < 0.5
        assert share[0] == pytest.approx(share[1])
        np.testing.assert_allclose(keep + share, 1)


@pytest.mark.parametrize("native", [False, True])
def test_the_pull_around_a_corner_remains_as_a_further_edge_comes_into_view(native, monkeypatch):
    if not native:
        monkeypatch.setattr(areolar, "_corner", lambda: None)
        monkeypatch.setattr(areolar, "_split", lambda: None)
    P = np.array([[-2, 2, 0], [0, 0, 0], [3, 0, 0], [0, -2, 1], [-1, 2, 2], [0.7, 0.5, 1]]) * 0.001
    F = np.array([[0, 1, 2], [2, 1, 3], [3, 1, 4]], np.int64)
    body = np.array([1, 1, 1, 1, 1, 0])
    on = areolar.touch.Surfaces.of(P, F, np.zeros(len(P), int), body, np.full((len(P), 1), -1), np.full(len(P), GAP))
    layer = areolar.Areolar(on, P, 1, [1], body == 0)
    point, face = np.array([5], np.int64), np.array([0], np.int64)

    def portions(y):
        P[-1, 1] = y
        rows, other, share, keep = layer._between(P, point, face)
        assert np.all(rows == 0)
        weights = np.bincount(other, share, minlength=len(F))
        weights[0] = keep[0]
        assert weights.sum() == pytest.approx(1.0)
        return weights

    a, b = portions(0.0005 + 1e-8), portions(0.0005 - 1e-8)
    assert a[1] == 0 < b[1] and a[2] > 0
    np.testing.assert_allclose(a, b, atol=2e-5)


def test_points_beyond_either_side_of_a_fold_do_not_join_its_pulls():
    layer, P = crease()
    for x, y in ((-0.002, 0.002), (0.002, -0.002), (0.002, 0.011)):
        P[-1, :2] = x, y
        assert np.array_equal(layer.glide(P).size, [1.0])


@pytest.mark.skipif(areolar._split() is None, reason="needs the native triangle projection")
def test_the_crease_shares_match_across_both_projectors(pair, monkeypatch):
    system, between = pair
    split = areolar._split()
    rng = np.random.default_rng(2160)
    for layer, points in ((between, system.rest), crease()):
        for scale in (0.0, 0.0007, 0.003):
            P = points + rng.normal(size=points.shape) * scale
            for bare in (None, np.arange(len(layer.on.faces)) % 3 == 1):
                layer.on.bare = bare
                face = np.arange(len(layer.on.faces), dtype=np.int64)
                query = rng.choice(layer.points, size=len(face)).astype(np.int64)
                if len(face) == 2:
                    query[:] = len(P) - 1
                monkeypatch.setattr(areolar, "_split", lambda: None)
                slow = layer._between(P, query, face)
                monkeypatch.setattr(areolar, "_split", lambda: split)
                fast = layer._between(np.asfortranarray(P), query, face)
                if slow is None:
                    assert fast is None
                else:
                    for a, b in zip(slow, fast, strict=True):
                        assert np.array_equal(a, b)


@pytest.mark.skipif(areolar._pulls() is None, reason="needs the native distance forces")
def test_pulls_against_faces_edges_and_corners_agree_with_the_full_derivatives(monkeypatch):
    rng = np.random.default_rng(2362)
    real = areolar._pulls()
    n = 4096
    P = rng.normal(size=(n, 3)) * 0.002
    triangle = rng.normal(size=(n, 3, 3)) * 0.003
    pairs = np.repeat(np.arange(n, dtype=np.int64)[:, None], 4, axis=1)
    sizes, least = rng.uniform(0, 0.02, n), rng.uniform(0, 0.004, n)
    pull = areolar.Pull(pairs, triangle, sizes, least)
    points = np.concatenate([P[:, None], triangle], axis=1)
    assert np.unique(areolar.touch.case(areolar.touch.FACE, points)).size == 7
    for use in (True, False):
        monkeypatch.setattr(areolar, "_pulls", lambda: None)
        d = areolar._distance(P, triangle)
        e, g, H = pull.pressed(P, use)
        monkeypatch.setattr(areolar, "_pulls", lambda: real)
        assert np.allclose(areolar._distance(P, triangle), d, atol=1e-16, rtol=1e-12)
        value, gradient, stiff = pull.pressed(np.asfortranarray(P), use)
        assert value == pytest.approx(e, rel=1e-13)
        assert np.allclose(gradient, g, atol=1e-14, rtol=1e-11)
        if use:
            assert np.allclose(stiff, H, atol=1e-10, rtol=1e-10)
        else:
            assert stiff is None


def test_a_rest_gap_is_slack_for_either_implementation_of_the_pulls(monkeypatch):
    rng = np.random.default_rng(9261)
    P = rng.normal(size=(256, 3)) * 0.002
    triangle = rng.normal(size=(256, 3, 3)) * 0.003
    pairs = np.repeat(np.arange(len(P), dtype=np.int64)[:, None], 4, axis=1)
    for kernel in (areolar._pulls(), None):
        monkeypatch.setattr(areolar, "_pulls", lambda kernel=kernel: kernel)
        pull = areolar.Pull(pairs, triangle, np.ones(len(P)), areolar._distance(P, triangle))
        e, g, H = pull.pressed(P)
        assert e == 0 and not g.any() and not H.any()


def test_a_hidden_surface_keeps_its_own_gap_when_the_neighbour_in_front_moves_away():
    from types import SimpleNamespace

    patch = np.array([[-0.01, -0.01, 0.0], [0.02, -0.01, 0.0], [-0.01, 0.02, 0.0]])
    V = np.concatenate([patch, patch + [0, 0, GAP], patch + [0, 0, 7 * GAP]])
    V[0] = 0.0
    on = SimpleNamespace(
        body=np.repeat(np.arange(3), 3),
        faces=np.arange(9, dtype=np.int64).reshape(-1, 3),
        tied=np.full((9, 1), -1),
        reach=np.full(9, GAP / 2),
        all_bare=lambda: None,
    )
    tissue = areolar.Areolar(on, V, 1, [1, 2], np.arange(9) == 0)
    tissue.look(V)
    assert np.array_equal(tissue.pulls[1], [1])
    V[3:6, 0] += 0.04
    V[6:, 2] = 3 * GAP
    tissue.look(V)
    assert np.array_equal(tissue.pulls[1], [2])
    E, g, H = tissue.glide(V).pressed(V)
    assert not E and not g.any() and not H.any()
    V[6:, 2] = 8 * GAP
    tissue.look(V)
    E, g, _ = tissue.glide(V).pressed(V)
    assert E > 0 and g[0, 0, 2] < 0


def test_a_corner_seen_from_three_bodies_shares_its_area_at_equal_distance():
    P = np.empty((9, 3))
    F = np.arange(9, dtype=np.int64).reshape(3, 3)
    x = np.zeros((1, 3))
    face = np.arange(3, dtype=np.int64)[:, None]

    def contributions(y):
        for k, v in enumerate([1, y, 1]):
            normal = np.eye(3)[k]
            first, second = np.eye(3)[(k + 1) % 3], np.eye(3)[(k + 2) % 3]
            P[F[k]] = (normal * v + np.array([-first - second, first - second, second])) * 0.001
        d = np.array([[1.0], [y], [1.0]]) * 0.001
        at, weights = areolar._shares(d, np.ones_like(d), (P, F, x, face))
        return weights[:, 0][np.argsort(at[0][:, 0])]

    np.testing.assert_allclose(contributions(1), np.full(3, 1 / 3))
    np.testing.assert_allclose(contributions(1 - 1.0e-7), contributions(1 + 1.0e-7), atol=1e-6)


def test_two_folds_share_the_direct_pull_when_both_faces_are_equally_near():
    from types import SimpleNamespace

    source = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float) * GAP
    left = np.array([[1, -1, 3], [3, -1, 1], [2, 1, 2]], float) * GAP / 2
    right = left * [-1, 1, 1]
    P = np.concatenate((source, left, right))
    on = SimpleNamespace(
        body=np.repeat([0, 1, 1], 3),
        faces=np.arange(9, dtype=np.int64).reshape(3, 3),
        tied=np.full((9, 1), -1),
        reach=np.full(9, GAP / 2),
        all_bare=lambda: None,
    )
    layer = areolar.Areolar(on, P, 1, [1], np.arange(9) == 0)

    def forces(x):
        P[0, 0] = x
        _, face, force = layer._before(P)
        return np.bincount(face, force, minlength=3)[1:]

    a = forces(0.0)
    assert a[0] == pytest.approx(a[1]) and a[1] > 0
    assert a.sum() == pytest.approx(GAP**2 * areolar.PULL / (6 * np.sqrt(2)))
    np.testing.assert_allclose(forces(1.0e-11), forces(-1.0e-11), rtol=1.0e-6, atol=0.0)


@pytest.mark.parametrize("native", [False, True])
def test_an_extra_edge_on_one_side_of_a_fold_leaves_the_force_balanced(native, monkeypatch):
    if not native:
        monkeypatch.setattr(areolar, "_glide", lambda: None)
        monkeypatch.setattr(areolar, "_corner", lambda: None)
        monkeypatch.setattr(areolar, "_split", lambda: None)
    P = np.array([[0, 0, -10], [0, 0, 10], [10, 0, 0], [0, 4, -10], [0, 4, 10], [2, 2, 0]]) * 0.001
    F = np.array([[0, 1, 2], [1, 0, 3], [1, 3, 4]], np.int64)
    body = np.array([1, 1, 1, 1, 1, 0])
    on = areolar.touch.Surfaces.of(P, F, np.zeros(len(P), int), body, np.full((len(P), 1), -1), np.full(len(P), GAP))
    layer = areolar.Areolar(on, P, 1, [1], body == 0)
    layer.points = np.array([5], np.int64)
    layer.least, layer.gap = np.array([GAP]), np.zeros((1, 2))
    for z in (-1e-9, 0, 1e-9):
        P[-1, 2] = z
        for face in range(3):
            layer.pulls = np.array([0]), np.array([face], np.int64), np.array([1.0])
            pull = layer.glide(P)
            assert pull.size.sum() == pytest.approx(1.0)
            np.testing.assert_allclose(pull.pressed(P, False)[1].sum((0, 1)), [0.5, 0.5, 0.0], atol=1e-6)


@pytest.mark.parametrize("native", [False, True])
def test_a_pull_in_a_three_way_corner_is_shared_across_both_competing_faces(native, monkeypatch):
    if not native:
        monkeypatch.setattr(areolar, "_corner", lambda: None)
        monkeypatch.setattr(areolar, "_split", lambda: None)
    P = np.array([[0, 0, 0], [8, 0, 0], [0, 0, 8], [0, 8, 0], [8, 0, 0], [0, 0, 8], [0, 8, 0], [2, 2, 2]]) * 0.001
    F = np.array([[0, 2, 1], [0, 4, 3], [0, 6, 5]], np.int64)
    body = np.array([1, 1, 1, 1, 1, 1, 1, 0])
    on = areolar.touch.Surfaces.of(P, F, np.zeros(len(P), int), body, np.full((len(P), 1), -1), np.full(len(P), GAP))
    layer = areolar.Areolar(on, P, 1, [1], body == 0)
    for dx in (-1e-10, 0, 1e-10):
        P[-1, 0] = 0.002 + dx
        face, point = np.arange(3, dtype=np.int64), np.full(3, 7, np.int64)
        i, adjacent, fraction, keep = layer._between(P, point, face)
        weights = np.diag(keep)
        np.add.at(weights, (i, adjacent), fraction)
        np.testing.assert_allclose(weights, 1 / 3, atol=1e-6)


@pytest.mark.parametrize("native", [False, True])
def test_a_farther_projection_in_the_same_plane_only_pulls_when_the_nearer_face_is_bare(native, monkeypatch):
    if not native:
        monkeypatch.setattr(areolar, "_corner", lambda: None)
        monkeypatch.setattr(areolar, "_split", lambda: None)
    P = np.array([[0, 0, 0], [8, 0, 0], [0, 0, 8], [0, 8, 0], [0, 0, 8], [0, 0, 8], [0, 5, 8], [2, 2, 2]]) * 0.001
    F = np.array([[0, 2, 1], [0, 3, 4], [0, 6, 5]], np.int64)
    body = np.array([1, 1, 1, 1, 1, 1, 1, 0])
    on = areolar.touch.Surfaces.of(P, F, np.zeros(len(P), int), body, np.full((len(P), 1), -1), np.full(len(P), GAP))
    layer = areolar.Areolar(on, P, 1, [1], body == 0)
    face, point = np.zeros(513, dtype=np.int64), np.full(513, 7, np.int64)
    rows, adjacent, fraction, keep = layer._between(P, point, face)
    np.testing.assert_array_equal(rows, np.arange(len(point)))
    np.testing.assert_array_equal(adjacent, 1)
    np.testing.assert_allclose(fraction, 0.5)
    np.testing.assert_allclose(keep, 0.5)
    on.bare = np.array([False, True, False])
    rows, adjacent, fraction, keep = layer._between(P, point, face)
    np.testing.assert_array_equal(rows, np.arange(len(point)))
    np.testing.assert_array_equal(adjacent, 2)
    assert np.all((0 < fraction) & (fraction < 0.5))
    np.testing.assert_allclose(fraction + keep, 1.0)


@pytest.mark.parametrize("dense", [False, True])
def test_one_facing_sheet_casts_the_same_shadow_across_a_crease(monkeypatch, dense):
    from types import SimpleNamespace

    if dense:
        monkeypatch.setattr(areolar, "_facing", lambda: None)
    P = (
        np.array(
            [
                [0, 0, 0],
                [0, 0, 1],
                [1, -1, 0],
                [2, 2, -6],
                [2, 2, 6],
                [2, -4, 0],
                [-4, 2, 0],
                [2.2, -4, -4],
                [2.2, 4, -4],
                [2.2, 0, 4],
            ]
        )
        * GAP
    )
    on = SimpleNamespace(
        body=np.repeat([0, 1, 2], [3, 4, 3]),
        faces=np.array([[0, 1, 2], [3, 4, 5], [4, 3, 6], [7, 8, 9]]),
        tied=np.full((10, 1), -1),
        reach=np.full(10, GAP / 2),
        all_bare=lambda: None,
    )
    layer = areolar.Areolar(on, P, 1, [1, 2], np.arange(len(P)) == 0)
    between = ((2.2 - 2) ** 2 + 2.2**2 + 2**2) / 2
    expected = (1 - 4 * (2.2**2 - 2**2) / between) / 2
    for shift in (-1e-12, 0, 1e-12):
        P[:3, 0] = [shift, shift, shift + GAP]
        _, face, force = layer._before(P)
        assert force.sum() == pytest.approx(areolar.PULL * GAP**2 / 6)
        assert force[face == 3].sum() / force.sum() == pytest.approx(expected)

    P[2, 1] = -0.7 * GAP
    along = []
    for shift in (-1e-12, 1e-12):
        P[:3, 0] = [shift, shift, shift + GAP]
        _, face, force = layer._before(P)
        along.append([force[face != 3].sum(), force[face == 3].sum()])
    assert np.min(along) > 0
    np.testing.assert_allclose(*along, rtol=1e-7, atol=0)


def test_the_spatial_order_of_faces_handles_tied_centres_and_partial_levels():
    ordered = areolar.native.compiled("projection", "ordered")
    rng = np.random.default_rng(311)
    for count in (*range(45), 127, 128, 129, 1997):
        centres = rng.integers(-2, 3, size=(count, 3)).astype(float)
        first, again = np.full(count, -1, np.int64), np.full(count, -1, np.int64)
        ordered(centres, first)
        ordered(centres, again)
        assert np.array_equal(np.sort(first), np.arange(count))
        assert np.array_equal(first, again)


@pytest.mark.parametrize("width", [1, areolar.RING, 100])
def test_the_nearby_faces_keep_their_order_skip_duplicates_and_pad_with_the_face_itself(width):
    rng = np.random.default_rng(31)
    for count in (0, 7, 73):
        triangles = rng.integers(0, 12, size=(count, 3), dtype=np.int64)
        found = np.full((count, width), -1, np.int64)
        areolar.native.compiled("projection", "ring")(triangles, 12, width, found.ravel())
        for i, face in enumerate(triangles):
            near = np.flatnonzero(np.isin(triangles, face).any(1))[:width]
            assert np.array_equal(found[i, : len(near)], near)
            assert np.all(found[i, len(near) :] == i)


@pytest.mark.parametrize("dense", [False, True])
def test_the_first_trace_of_a_face_at_a_corner_cannot_replace_the_pull_on_the_edge(monkeypatch, dense):
    if dense:
        monkeypatch.setattr(areolar, "_corner", lambda: None)
        monkeypatch.setattr(areolar, "_split", lambda: None)
    V = np.array([[-6, 5, -1], [1, -7, 2], [-4, 1, -4], [0, 6, 1], [11, 9, 2], [0, 0, 0]]) * 0.001
    F = np.array([[2, 0, 1], [3, 0, 2], [2, 4, 3]], np.int64)
    body = np.array([1, 1, 1, 1, 1, 0])
    on = areolar.touch.Surfaces.of(V, F, np.zeros(len(V), int), body, np.full((len(V), 1), -1), np.full(len(V), GAP))
    layer = areolar.Areolar(on, V, 1, [1], body == 0)

    def shares(y):
        P = V.copy()
        P[-1, 1] = y
        weights = np.array([1.0, 0.0, 0.0])
        if parts := layer._between(P, np.array([5]), np.array([0])):
            _, adjacent, fraction, keep = parts
            weights[0] = keep[0]
            np.add.at(weights, adjacent, fraction)
        np.testing.assert_allclose(weights.sum(), 1)
        return weights

    np.testing.assert_allclose(shares(-1e-10), shares(1e-10), atol=1e-6)
    before, after = shares(0.000102), shares(0.000104)
    assert before[2] == 0 < after[2] < after[1]
    assert 0 < before[1] - after[1] < 2 * after[2]


@pytest.mark.parametrize("dense", [False, True])
def test_the_pull_stays_on_both_sides_of_a_fold_when_one_side_has_a_second_edge(monkeypatch, dense):
    if dense:
        monkeypatch.setattr(areolar, "_corner", lambda: None)
        monkeypatch.setattr(areolar, "_split", lambda: None)
    V = np.array([[1, 0, -4], [0, 5, 0], [0, 0, 0], [5, 0, 0], [0, 0, 8], [2, 2, 0]]) * 0.001
    F = np.array([[0, 1, 2], [2, 1, 4], [3, 2, 4]], np.int64)
    body = np.array([1, 1, 1, 1, 1, 0])
    on = areolar.touch.Surfaces.of(V, F, np.zeros(len(V), int), body, np.full((len(V), 1), -1), np.full(len(V), GAP))
    layer = areolar.Areolar(on, V, 1, [1], body == 0)

    def portions(z, dx):
        P = V.copy()
        P[-1, 0] += dx
        P[-1, 2] = z
        face = np.array([1, 2], np.int64)
        i, adjacent, fraction, keep = layer._between(P, np.array([5, 5], np.int64), face)
        weights = np.zeros((2, 3))
        weights[[0, 1], face] = keep
        np.add.at(weights, (i, adjacent), fraction)
        np.testing.assert_allclose(weights.sum(1), 1)
        return weights

    for height in (0.00025, 0.0003, 0.00033):
        left, right = portions(height, 0)
        np.testing.assert_allclose(left, right, atol=1e-12)
        np.testing.assert_allclose(portions(height, -1e-10)[0], portions(height, 1e-10)[1], atol=1e-6)
    assert portions(0.00025, 0)[0, 0] > portions(0.0003, 0)[0, 0] > 0
    np.testing.assert_allclose(portions(0.00033, 0)[0], [0, 0.5, 0.5])
