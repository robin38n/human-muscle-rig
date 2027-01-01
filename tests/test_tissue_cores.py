import threading
from concurrent.futures import Future
from unittest.mock import patch

import numpy as np
import pytest
import warp as wp

from pipeline.tissue import cells, device, fronts, sheet, solve, touch
from pipeline.tissue.elements import Matrix, f

from .evaluated import contacts, kept, layer, split
from .evaluated import elements as evaluated
from .test_tissue_cells import block
from .test_tissue_touch import _sheet, _two


@pytest.fixture(autouse=True)
def small_work_is_shared_too(monkeypatch):
    monkeypatch.setattr(device, "FEW", 4)
    monkeypatch.setattr(fronts, "LITTLE", 0)
    with device.on("cpu"):
        yield


@pytest.fixture
def alike(monkeypatch):
    def check(work):
        found = []
        for cores in ("1", "2", "6"):
            monkeypatch.setenv("PIPELINE_JOBS", cores)
            found.append([np.array(one) for one in work()])
        for other in found[1:]:
            assert all(np.array_equal(a, b) for a, b in zip(found[0], other, strict=True))
        return found[0]

    return check


@device.shared
def numbered(begin: int, out: wp.array(dtype=wp.int32)):
    k = begin + wp.tid()
    out[k] = k


@device.kernel
def summed(out: wp.array(dtype=f)):
    i, j = wp.tid()
    wp.atomic_add(out, 0, f(1.0) / f(1 + i + j))


@device.listing
def thirds(begin: int, count: wp.array(dtype=f), found: wp.array(dtype=wp.int32)):
    k = begin + wp.tid()
    if k % 3 == 1:
        slot = wp.int32(wp.atomic_add(count, 1, f(1.0)))
        wp.atomic_min(count, 0, f(100 - k))
        if slot < found.shape[0]:
            found[slot] = k


def test_a_task_keeps_its_number_in_every_range(alike):
    def work():
        line, total, count = device.zeros(50, wp.int32), device.zeros(1, f), device.zeros(2, f)
        found = device.zeros(50, wp.int32)
        device.run(numbered, 50, line)
        device.run(summed, (50, 7), total)
        count.numpy()[:] = [200.0, 0.0]
        device.listed(thirds, 50, count=count, lists=[found])
        return line.numpy(), total.numpy(), count.numpy(), found.numpy()[:17]

    line, total, count, found = alike(work)
    assert np.array_equal(line, np.arange(50)) and np.isclose(total[0], (1 / (1 + np.add.outer(line, range(7)))).sum())
    assert np.array_equal(found, np.arange(1, 50, 3)) and count.tolist() == [51.0, 17.0]


def test_a_list_without_room_says_how_much_it_lacks(monkeypatch):
    monkeypatch.setenv("PIPELINE_JOBS", "3")
    count, found = device.given(np.array([200.0, 0.0]), f), device.zeros(12, wp.int32)
    device.listed(thirds, 50, count=count, lists=[found])
    assert count.numpy()[1] > 12


def test_every_part_is_worked_on_once_and_a_failure_is_told(monkeypatch):
    monkeypatch.setenv("PIPELINE_JOBS", "4")
    seen = []
    device.share(seen.append, range(100))
    assert sorted(seen) == list(range(100))

    def fails(part):
        seen.append(part)
        if part == 3:
            raise ArithmeticError("three")

    with pytest.raises(ArithmeticError, match="three"):
        device.share(fails, range(8))


def test_what_lies_above_waits_for_all_below_it(monkeypatch):
    monkeypatch.setenv("PIPELINE_JOBS", "5")
    above, done, lock = np.array([4, 4, 5, 5, 6, 6, -1, -1, 7]), [], threading.Lock()

    def work(k):
        with lock:
            assert set(np.flatnonzero(above == k)) <= set(done)
            done.append(k)

    for _ in range(50):
        done.clear()
        device.climb(above, work)
        assert sorted(done) == list(range(9))


def test_elements_and_their_steps_have_the_same_bits_however_many_cores_share_them(alike):
    body = block((5, 4, 3), m=(0.6, 0.0, 0.8), k=5, move=0.15)
    rng = np.random.default_rng(3)
    x = body.X + 0.12 * rng.uniform(-1, 1, body.X.shape)
    energy, _, soft, exact = alike(lambda: evaluated(body, x))
    assert np.isfinite(energy) and not np.array_equal(soft, exact)
    move = rng.normal(size=x.shape)
    assert 0 < alike(lambda: [kept(body, x, move)])[0] < 1


def test_contacts_have_the_same_bits_and_order_however_many_cores_share_them(alike):
    rng = np.random.default_rng(11)
    V, on = _two(_sheet(0.0, 9), _sheet(0.06, 8, 0.9))
    V = V + 0.02 * rng.uniform(-1, 1, V.shape)
    move = 0.1 * rng.uniform(-1, 1, V.shape)

    def work():
        on.changed()
        on.lists.search.room = [1, 1, 1]
        least, (_, found, times, many) = on.lists.advance(V, move)
        on.changed()
        return *touch.near(on, V, 0.05, move), least, found.numpy()[:many], times.numpy()[:many], *contacts(on, V)

    faces, edges, *_, found, _, points, _, _, _, _ = alike(work)
    assert min(map(len, (faces, edges, found, points))) > 50


def test_a_layer_has_the_same_bits_however_many_cores_share_it(alike):
    V, F = _sheet(0.0, 6)
    one = sheet.Stretch.of(sheet.Sheet.of(V, F, 0.01, 2.0))
    alike(lambda: layer(one, V * [1.1, 0.8, 1.0] + 0.01 * np.sin(9 * V)))


def test_a_matrix_gathered_by_columns_has_the_same_bits_however_many_cores_share_it(alike):
    body, rng = block((5, 4, 3), m=(0.6, 0.0, 0.8), k=5), np.random.default_rng(9)
    free, many = body.X[:, 0] > 1e-9, 60
    nodes = np.array([body.corners[rng.integers(len(body.corners)), cells.KUHN[rng.integers(6)]] for _ in range(many)])
    unknowns = fronts.Unknowns(free, nodes, rng.dirichlet(np.ones(4), many))
    K, H = (q + np.swapaxes(q, 1, 2) for q in (rng.normal(size=(len(body.corners), 24, 24)), np.zeros((40, 12, 12))))
    H += rng.normal(size=(40, 1, 1)) * np.eye(12)
    pairs = rng.integers(0, many, (40, 4))
    given = [device.given(split(q), Matrix) for q in (K, H)]

    def work():
        matrix = fronts.Factor(fronts.Pattern(unknowns, body.corners, [pairs], fronts.Factor.TOGETHER))
        corners, own = device.given(body.corners, wp.int32), device.given(pairs, wp.int32)
        matrix.gather(corners, [given[0]] * 2, [(own, given[1], given[1])])
        return [matrix.blocks.values.numpy()]

    assert alike(work)[0].any()


def test_few_poses_share_the_cores_and_many_take_one_each(monkeypatch):
    class Pool:
        def __init__(self, *_, **__):
            self.asked = asked

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def submit(self, _, place, cores):
            self.asked.append(cores)
            done = Future()
            done.set_result((place, ""))
            return done

    class Work:
        own = starts = None

        def __init__(self, name, *_):
            self.name, self.busy = name, set()
            self.ways = [((k,), None) for k in range(many)]

        def ready(self):
            return [way for way in self.ways if way[0] not in self.busy]

        def job(self, place, _):
            return (place,)

        def came(self, place, *_):
            self.ways.remove((place, None))

        def places(self):
            return {}

    monkeypatch.setenv("PIPELINE_JOBS", "6")
    monkeypatch.setattr(device, "_best", lambda: wp.get_device("cpu"))
    monkeypatch.setattr(solve.rest, "load", lambda log: None)
    monkeypatch.setattr(solve, "_Work", Work)
    for many, cores in ((1, {6}), (2, {3}), (9, {1})):
        asked = []
        with patch.object(solve, "ProcessPoolExecutor", Pool):
            solve.run(["arm"])
        assert len(asked) == many and set(asked[: many // 6 * 6 or many]) == cores
