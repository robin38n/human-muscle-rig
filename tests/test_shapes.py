import numpy as np
import pytest

from pipeline import props, shapes

BAR = {"kind": "cylinder", "at": (0.1, 1.2, -0.2), "radius": 0.02, "length": 1.4}
RING = props.Prop("ring", "ring", (0.1, 2.4, 0.0), strap=0.6, radius=0.1, tube=0.014)
HELD = RING.held(np.array([0.2, 1.7, 0.1]), np.array([0.1, 0.2, 1.0]), np.array([1.0, 0.1, 0.0]), 12.0)
BOX = props.Prop("box", "box", (0.1, 0.3, -0.2), size=(0.4, 0.6, 0.8))


@pytest.mark.parametrize("shape", [None, BOX, RING, HELD, *(props.Prop("bar", axis=a, bend=0.2, **BAR) for a in "xyz")])
def test_the_way_out_of_a_shape_is_the_way_on_which_the_distance_grows(shape):
    P = np.random.default_rng(3).uniform(-1, 1, (4000, 3)) * (1.0, 1.0, 0.6) + (0.1, 1.2, -0.2)
    ways, by, h = shapes.ways_out(shape, P), [], 1e-6
    for step in h * np.eye(3):
        by.append((shapes.distances(shape, P + step) - shapes.distances(shape, P - step)) / (2 * h))
    assert ways == pytest.approx(np.stack(by, axis=1), abs=1e-6)
    assert np.linalg.norm(ways, axis=1) == pytest.approx(1.0)


def test_the_floor_is_as_far_as_a_point_is_high():
    P = np.random.default_rng(0).normal(size=(9, 3))
    assert np.array_equal(shapes.distances(None, P), P[:, 1])


def test_a_point_moved_off_a_face_an_edge_or_a_corner_of_a_box_is_as_far_off_it():
    rng = np.random.default_rng(1)
    for side in np.array(list(np.ndindex(3, 3, 3))) - 1.0:
        on = rng.uniform(-1, 1, 3) * BOX.half
        if not side.any():
            assert shapes.distances(BOX, BOX.at + on)[0] == pytest.approx(-(BOX.half - np.abs(on)).min())
            continue
        on = np.where(side, side * BOX.half, on)
        for off in (0.0, 0.05, 2.0):
            moved = BOX.at + on + off * side / np.linalg.norm(side)
            assert shapes.distances(BOX, moved)[0] == pytest.approx(off, abs=1e-12)


@pytest.mark.parametrize("shape", [
    *(props.Prop("bar", axis=axis, bend=bend, **BAR) for axis in "xyz" for bend in (0.0, 0.2)), RING, HELD,
], ids=lambda shape: type(shape).__name__ + getattr(shape, "axis", "") + str(getattr(shape, "bend", "")))  # fmt: skip
def test_a_point_beside_the_core_of_a_bar_or_ring_is_as_far_off_as_it_was_moved(shape):
    points, radius = shape.cores()[0]
    rng = np.random.default_rng(2)
    middles, ways = (points[1:] + points[:-1]) / 2, np.diff(points, axis=0)
    aside = np.cross(ways, rng.normal(size=ways.shape))
    aside *= 0.5 * radius / np.linalg.norm(aside, axis=1, keepdims=True)
    chord = np.linalg.norm(ways, axis=1).max()
    sagitta = chord**2 / radius if len(ways) > 1 else 0.0
    assert shapes.distances(shape, middles) == pytest.approx(-radius, abs=sagitta + 1e-12)
    assert shapes.distances(shape, middles + aside) == pytest.approx(-0.5 * radius, abs=sagitta + 1e-12)
    assert shapes.distances(shape, middles + 3 * aside) == pytest.approx(0.5 * radius, abs=sagitta + 1e-12)


def _by_hand(points, p):
    pairs = [(a, b) for a in points for b in points if np.linalg.norm(b - a) > 1e-9]
    outer = [
        (a, b) for a, b in pairs if all((b - a)[0] * (c - a)[1] - (b - a)[1] * (c - a)[0] > -1e-12 for c in points)
    ]
    solid = any(abs((b - a)[0] * (c - a)[1] - (b - a)[1] * (c - a)[0]) > 1e-9 for a, b in pairs for c in points)
    off = [((b - a)[0] * (p - a)[1] - (b - a)[1] * (p - a)[0]) / np.linalg.norm(b - a) for a, b in outer]
    if solid and min(off) >= 0:
        return min(off)
    shares = [(a, b, np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)) for a, b in pairs]
    return -min([np.linalg.norm(p - a - s * (b - a)) for a, b, s in shares] + [np.linalg.norm(p - points[0])])


def test_a_point_is_as_far_within_the_outline_of_others_as_by_hand():
    rng = np.random.default_rng(3)
    seen = set()
    for n in (1, 2, 3, 4, 12) * 12:
        for points in (
            rng.normal(size=(n, 2)),
            np.round(rng.normal(size=(n, 2))),
            np.outer(rng.normal(size=n), (3, 4)),
        ):
            p = rng.normal(size=2)
            off, out = shapes.within(points, p)
            assert off == pytest.approx(_by_hand(points, p), abs=1e-12)
            moved, _ = shapes.within(points, p + 1e-6 * out)
            assert moved == pytest.approx(off - 1e-6, abs=1e-9)
            seen.add(off > 0)
    assert seen == {True, False}


def test_between_two_rims_as_near_the_same_one_is_taken_however_the_last_bit_falls():
    square, rng = np.array([[-1.0, -2], [1, -2], [1, 2], [-1, 2]]), np.random.default_rng(4)
    for _ in range(50):
        off, out = shapes.within(square + rng.uniform(-1e-13, 1e-13, (4, 2)), (0.0, 0.0))
        assert off == pytest.approx(1.0) and out == pytest.approx([1.0, 0.0])
