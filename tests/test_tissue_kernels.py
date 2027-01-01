import numpy as np
import pytest
import warp as wp

from pipeline.tissue import contact, device, elements, layers, touch, volumes
from pipeline.tissue.elements import Matrix, Vector, f

from .evaluated import whole

NONE = {"pushed": (0, Vector), "curve": ((0, 0), Matrix), "points": ((0, 4), wp.int32)}
STEP = 1e-6


@pytest.fixture(params=["cpu", "cuda:0"], autouse=True)
def place(request):
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("no graphics card")
    with device.on(request.param):
        yield request.param


def test_small_systems_and_most_processes_stay_off_the_card(place, monkeypatch):
    monkeypatch.setattr(device, "_best", lambda: wp.get_device(place))
    assert [device.on_card(many) for many in (1, 12)] == ([0, 0] if place == "cpu" else [1, device.ON_CARD])
    for cubes, there in ((device.SMALL - 1, "cpu"), (device.SMALL, place)):
        with device.fit_for(cubes):
            assert device.here().alias == there
        assert device.here().alias == place


def nothing(name):
    return device.zeros(*NONE[name])


def number(array):
    return float(array.numpy()[0])


def shaken(rng, X, by=0.15):
    return X + by * rng.uniform(-1, 1, X.shape)


def slopes(energy, x):
    out = np.zeros_like(x)
    for at in np.ndindex(x.shape):
        there, back = x.copy(), x.copy()
        there[at] += STEP
        back[at] -= STEP
        out[at] = (energy(there) - energy(back)) / (2 * STEP)
    return out


def bends(force, x):
    out = np.zeros((x.size, x.size))
    for column, at in enumerate(np.ndindex(x.shape)):
        there, back = x.copy(), x.copy()
        there[at] += STEP
        back[at] -= STEP
        out[:, column] = ((force(there) - force(back)) / (2 * STEP)).ravel()
    return out


def near_to(a, b, within=1e-6):
    assert np.abs(a - b).max() <= within * max(np.abs(b).max(), 1e-12)


def positive(K):
    values, vectors = np.linalg.eigh(K)
    return (vectors * np.maximum(values, 0)) @ vectors.T


class Cube:
    def __init__(self, rng, **changed):
        X = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
        at = X[elements.KUHN]
        inverse = np.swapaxes(np.linalg.inv(at[:, 1:] - at[:, :1]), 1, 2)
        A = rng.normal(size=(6, 3, 3)) * 0.2 + np.eye(3)
        axes = rng.normal(size=(6, 2, 3))
        axes /= np.linalg.norm(axes, axis=2, keepdims=True)
        self.X, own = X, {
            "corners": np.arange(8), "inverse": inverse, "volume": np.full(6, 1 / 6), "shape": A @ np.swapaxes(A, 1, 2),
            "fibres": axes, "strength": rng.uniform(1, 9, (6, 2)), "bulk": 40.0, "loose": 3.0, "firm": 25.0,
            "padding": rng.uniform(0, 2, 6), "lift": 0.7, "lifts": rng.normal(size=6),
        } | changed  # fmt: skip
        kinds = {"corners": wp.int32, "inverse": Matrix, "shape": Matrix, "fibres": Vector}
        self.cubes = elements.Cubes()
        for name, value in own.items():
            setattr(self.cubes, name, device.given(np.asarray(value)[None], kinds.get(name, f)))

    def forces(self, x):
        energy, force = device.zeros(1, f), device.zeros((1, 8), Vector)
        device.run(elements.forces, 1, self.cubes, device.given(x, Vector), self.cubes.lift, energy, force)
        return number(energy), force.numpy()[0].copy()

    def stiffness(self, x):
        sharp, soft = (device.zeros((1, 36), Matrix) for _ in range(2))
        crooked, count, x = device.zeros(6, wp.int32), device.zeros(1, wp.int32), device.given(x, Vector)
        device.run(elements.stiffen, 1, self.cubes, x, self.cubes.lift, 3, sharp, soft, crooked, count)
        device.run(elements.straighten, int(number(count)), self.cubes, x, self.cubes.lift, crooked, soft)
        return [whole(K.numpy())[0] for K in (sharp, soft)]


@pytest.mark.parametrize("squeeze", [1.0, 0.5])
def test_the_elements_forces_and_stiffness_are_the_slopes_of_their_energy(squeeze):
    rng = np.random.default_rng(3)
    cube = Cube(rng)
    x = shaken(rng, cube.X * [1, 1, squeeze])
    near_to(cube.forces(x)[1], slopes(lambda y: cube.forces(y)[0], x))
    sharp, _ = cube.stiffness(x)
    near_to(sharp, bends(lambda y: cube.forces(y)[1], x))


def test_the_soft_stiffness_is_the_positive_part_of_every_tetrahedron():
    rng = np.random.default_rng(5)
    volume = np.zeros(6)
    volume[2] = 0.3
    cube = Cube(rng, volume=volume, loose=40.0)
    x = shaken(rng, cube.X * [1, 1, 0.6], 0.3)
    sharp, soft = cube.stiffness(x)
    assert np.linalg.eigvalsh(sharp).min() < -1e-3
    ways = np.zeros((9, 24))
    inverse = cube.cubes.inverse.numpy()[0, 2]
    for n, way in enumerate([-inverse.sum(0), *inverse]):
        for i in range(3):
            ways[3 * i : 3 * i + 3, 3 * elements.KUHN[2, n] + i] = way
    back = np.linalg.pinv(ways)
    near_to(soft, ways.T @ positive(back.T @ sharp @ back) @ ways, 1e-9)


def test_a_flat_cube_has_no_energy_to_speak_of():
    cube = Cube(np.random.default_rng(1))
    energy, force = cube.forces(cube.X * [1, 1, -1])
    assert np.isinf(energy) and not force.any()


def test_a_step_keeps_the_share_of_every_volume_that_it_promises():
    rng = np.random.default_rng(2)
    cube = Cube(rng)
    move = rng.normal(size=cube.X.shape)
    least = device.given(np.ones(1), f)
    x, d = device.given(cube.X, Vector), device.given(move, Vector)
    device.run(elements.keeps, 1, cube.cubes, x, d, least)
    seen = device.zeros((1, 6), Vector)
    ways = device.zeros((1, 6), Vector)
    for share, holds in ((number(least), True), (1.01 * number(least), False)):
        device.run(elements.stretches, 1, cube.cubes, device.given(cube.X + share * move, Vector), ways, seen)
        assert (seen.numpy()[0, :, 0].min() >= elements.KEPT - 1e-9) == holds


class Pairs:
    def __init__(self, kind, x, reach=1.0, rng=None):
        n = len(x)
        self.x, self.many = np.asarray(x, float), n
        own = self.own = contact.Surface()
        own.pairs = device.given(np.arange(4 * n).reshape(n, 4), wp.int32)
        own.sides = device.given(np.arange(2 * n).reshape(n, 2), wp.int32)
        own.faces, own.size = (n if kind == touch.FACE else 0), 2.0
        own.reach = device.given(np.full(4 * n, reach), f)
        own.area, own.edge_area = device.given(np.full(4 * n, 0.7), f), device.given(np.full(2 * n, 0.4), f)
        own.length = device.given(np.full(2 * n, 3.0), f)
        own.rigid = device.zeros(4 * n, wp.int32)

    def close(self, x, margin=0.0):
        count, found, X = (
            device.zeros(1, wp.int32),
            device.zeros(self.many, wp.int32),
            device.given(x.reshape(-1, 3), Vector),
        )
        device.run(contact.closing, self.many, self.own, X, device.zeros(0, wp.int32), margin, count, found)
        return np.sort(found.numpy()[: device.number(count)])

    def _pressed(self, x):
        which = device.given(np.arange(self.many), wp.int32)
        return self.many, self.own, device.given(x.reshape(-1, 3), Vector), which

    def press(self, x):
        told, pushed = device.zeros(3, f), device.zeros(4 * self.many, Vector)
        nothing_ = device.zeros(1, wp.int32), nothing("points"), nothing("curve"), nothing("curve")
        device.run(contact.press, *self._pressed(x), told, pushed, *nothing_)
        assert told.numpy()[elements.COUNT] == len(self.close(x))
        return number(told), pushed.numpy().reshape(x.shape).copy()

    def bend(self, x):
        count, points = device.zeros(1, wp.int32), device.zeros((self.many, 4), wp.int32)
        sharp, soft = (device.zeros((self.many, 10), Matrix) for _ in range(2))
        device.run(contact.bend, *self._pressed(x), device.zeros(0, f), nothing("pushed"), count, points, sharp, soft)
        return whole(sharp.numpy())[0], whole(soft.numpy())[0]


FACES = [[0.3, 0.3], [-0.4, -0.4], [1.5, -0.3], [-0.3, 1.5], [0.5, -0.4], [0.8, 0.8], [-0.4, 0.5]]
EDGES = [[0.5, 0.5, 90], [-0.3, 0.5, 80], [1.3, 0.5, 80], [0.5, -0.3, 80], [0.5, 1.3, 80], [-0.3, -0.3, 70],
         [-0.3, 1.3, 70], [1.3, -0.3, 70], [1.3, 1.3, 70], [0.4, 0.6, 1.0]]  # fmt: skip


def places(kind, rng):
    if kind == touch.FACE:
        corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
        out = [np.concatenate([[[a, b, 0.4]], corners]) for a, b in FACES]
    else:
        out = []
        for s, t, angle in EDGES:
            way = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle)), 0.0])
            out.append(np.array([[-s, 0, 0], [1 - s, 0, 0], -t * way + [0, 0, 0.4], (1 - t) * way + [0, 0, 0.4]]))
    return [x + 0.01 * rng.normal(size=x.shape) for x in out]


@pytest.mark.parametrize("kind", [touch.FACE, touch.EDGE])
def test_what_presses_is_the_slope_of_its_energy_in_every_place(kind):
    rng = np.random.default_rng(4)
    for x in places(kind, rng):
        one = Pairs(kind, x[None])
        x = x[None]
        near_to(one.press(x)[1], slopes(lambda y, one=one: one.press(y)[0], x))
        sharp, soft = one.bend(x)
        near_to(sharp, bends(lambda y, one=one: one.press(y)[1], x), 1e-5)
        led = np.kron(np.concatenate([-np.ones((3, 1)), np.eye(3)], 1), np.eye(3))
        back = np.linalg.pinv(led)
        near_to(soft, led.T @ positive(back.T @ sharp @ back) @ led, 1e-9)


@pytest.mark.parametrize("kind", [touch.FACE, touch.EDGE])
def test_only_what_is_near_enough_presses(kind):
    x = np.stack(places(kind, np.random.default_rng(6)))
    x = np.concatenate([x, x + 50 * (np.arange(4) <= kind)[None, :, None]])
    own = Pairs(kind, x)
    assert np.array_equal(own.close(x), np.arange(len(x) // 2))
    assert not len(own.close(x, -0.7)) and len(own.close(x, 100.0)) == len(x)


@pytest.mark.parametrize("kind", [touch.FACE, touch.EDGE])
def test_nothing_goes_through_on_the_way_that_contact_allows(kind):
    rng = np.random.default_rng(8)
    x = np.stack([p for p in places(kind, rng) for _ in range(40)])
    move = rng.normal(size=x.shape)
    own, times, found = Pairs(kind, x), device.zeros(len(x), f), device.zeros(len(x), wp.int32)
    told, pairs = device.given(np.array([1.0, 0.0]), f), np.arange(4 * len(x))
    given = device.given(x.reshape(-1, 3), Vector), device.given(move.reshape(-1, 3), Vector), device.zeros(0, f)
    device.run(contact.advance, len(x), own.own, *given, device.zeros(0, wp.int32), told, found, times)
    least, many = told.numpy()
    share = np.ones(len(x))
    share[found.numpy()[: int(many)]] = times.numpy()[: int(many)]
    assert 0 < share.min() == least < 1 and (share == 1).any()
    far = lambda part: touch.distances(kind, (x + part * move).reshape(-1, 3), pairs)  # noqa: E731
    begin, way = far(0.0), np.stack([far(part) for part in np.linspace(0, 1, 200)])
    for part in np.linspace(0, 1, 40):
        assert (far((part * share)[:, None, None]) >= 0.99 * contact.SLACK * begin).all()
    clear = way.min(0) > 2 * contact.SLACK * begin
    assert clear.sum() > 20 and (share[clear] == 1).all()


def layer(kernel, pairs, given, two=False):
    pairs = device.given(np.atleast_2d(pairs), wp.int32)

    def force(x):
        told, pushed = device.zeros(3, f), device.zeros(len(x), Vector)
        none = [nothing("curve")] * (1 + two)
        device.run(kernel, len(pairs), pairs, device.given(x, Vector), *given, told, pushed, *none)
        return number(told), pushed.numpy().copy()

    def bend(x):
        out, none = [device.zeros((len(pairs), 10), Matrix) for _ in range(1 + two)], device.zeros(0, f)
        device.run(kernel, len(pairs), pairs, device.given(x, Vector), *given, none, nothing("pushed"), *out)
        return [whole(one.numpy())[0] for one in out]

    return force, bend


def check(kernel, x, given, two=False, points=4, within=1e-6):
    force, bend = layer(kernel, [min(k, points - 1) for k in range(4)], given, two)
    x = np.asarray(x, float)
    assert force(x)[0] > 0
    near_to(force(x)[1], slopes(lambda y: force(y)[0], x), within)
    own = 3 * points
    near_to(bend(x)[0][:own, :own], bends(lambda y: force(y)[1], x), within)
    return bend(x)


def test_every_layer_pushes_down_the_slope_of_its_energy():
    rng = np.random.default_rng(9)
    number = lambda *v: device.given(np.array(v, float), f)  # noqa: E731
    flat = device.given(np.array([[[1.0, 0.2], [0.0, 0.9]]]), layers.Flat)
    sheet = np.array([[0, 0, 0], [1.3, 0.1, 0.2], [0.2, 1.4, -0.1]])
    check(layers.taut, sheet, (flat, number(3.0)), points=3)
    check(layers.taut, sheet * [1, 0.4, 1], (flat, number(3.0)), points=3)
    _, soft = check(layers.stretch, sheet * [0.6, 1, 1], (flat, number(3.0)), two=True, points=3)
    assert np.linalg.eigvalsh(soft).min() > -1e-9
    x = rng.normal(size=(4, 3))
    arms = device.given(np.array([[0.4, 0.8, -0.5, -0.7]]), layers.Arms)
    check(layers.folds, x, (arms, number(0.1), number(5.0)))


def test_what_opens_a_joint_pushes_flesh_and_bone_apart():
    x = np.random.default_rng(9).normal(size=(4, 3))
    given = (
        device.given(np.array([[0.2, 0.3, 0.5, -1.0]]), layers.Arms),
        device.given(np.array([[0.0, 0.6, 0.8]]), Vector),
        *(device.given(np.array([v]), f) for v in (4.0, 2.0)),
    )
    force, bend = layer(layers.opens, [0, 1, 2, 3], given)
    pushed = force(x)[1]
    near_to(pushed[:3], slopes(lambda y: force(y)[0], x)[:3])
    assert np.abs(pushed.sum(0)).max() < 1e-12 < np.abs(pushed[3]).max()
    near_to(bend(x)[0][:9, :9], bends(lambda y: force(y)[1], x)[:9, :9])


def test_a_fold_pushes_back_to_its_angle():
    x = np.array([[0, 0, 0], [1, 0, 0], [0.4, 1, 0.3], [0.6, -1, 0.5]], float)
    given = device.given(np.array([0.2]), f), device.given(np.array([1.5]), f)
    force, bend = layer(layers.bend, [0, 1, 2, 3], given)
    near_to(force(x)[1], slopes(lambda y: force(y)[0], x))
    slope = force(x)[1].ravel()
    near_to(bend(x)[0], np.outer(slope, slope) / (2 * force(x)[0]), 1e-9)


@pytest.mark.parametrize("at", [[0.2, 0.3, 0.5], [0.5, -0.6, 0.3], [-0.4, -0.5, 0.2]])
def test_loose_tissue_pulls_its_point_towards_the_face(at):
    faces = device.given(np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], float), Vector)
    for least in (0.05, np.linalg.norm([max(-v, 0) if k < 2 else v for k, v in enumerate(at)]) - 0.0004):
        given = faces, device.given(np.array([2.0]), f), device.given(np.array([least]), f)
        force, bend = layer(layers.pulls, [0, 0, 0, 0], given)
        x = np.array([at])
        near_to(force(x)[1], slopes(lambda y, force=force: force(y)[0], x), 1e-4)
        near_to(bend(x)[0][:3, :3], bends(lambda y, force=force: force(y)[1], x), 1e-4)


def test_pressure_pushes_and_turns_with_the_space_inside():
    rng = np.random.default_rng(7)
    X = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    faces, x = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]), shaken(rng, X, 0.1)
    own = volumes.Closed()
    own.faces, own.which = device.given(faces, wp.int32), device.zeros(4, wp.int32)
    own.middle = device.given(np.array([[0.2, 0.1, 0.3]]), Vector)
    own.nodes = device.given(np.stack([np.arange(4), *[np.full(4, -1)] * 3], 1), wp.int32)
    own.share = device.given(np.tile([1.0, 0, 0, 0], (4, 1)), f)

    def space(y):
        out = device.zeros(1, f)
        device.run(volumes.enclosed, 4, own, device.given(y, Vector), out)
        return number(out)

    def push(y):
        out = device.zeros(4, Vector)
        slopes_ = device.zeros((0, 0), Vector)
        device.run(volumes.pushing, 4, own, device.given(y, Vector), device.given(np.array([2.5]), f), out, slopes_)
        return out.numpy().copy()

    assert space(X) == pytest.approx(1 / 6)
    near_to(push(x), 2.5 * slopes(space, x))
    slope, d, turned = device.zeros((1, 4), Vector), rng.normal(size=x.shape), device.zeros(4, Vector)
    device.run(volumes.pushing, 4, own, device.given(x, Vector), device.zeros(1, f), nothing("pushed"), slope)
    near_to(2.5 * slope.numpy()[0], push(x), 1e-12)
    device.run(
        volumes.turning,
        4,
        own,
        device.given(x, Vector),
        device.given(np.array([2.5]), f),
        device.given(d, Vector),
        turned,
    )
    near_to(turned.numpy(), (push(x + STEP * d) - push(x - STEP * d)) / (2 * STEP))
