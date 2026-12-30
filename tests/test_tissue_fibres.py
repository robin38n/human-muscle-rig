import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage

from pipeline.tissue import cage, cells, fibres, judge, region

from .test_tissue_equilibrium import box


def _bar():
    V, F = box([0.0, 0.0011, 0.0013], [0.08 - 1e-9, 0.0289, 0.0287], (10, 4, 4))
    own = cage.around(V, F, 0.01)
    return own, np.flatnonzero(own.X[:, 0] < 1e-6), np.flatnonzero(own.X[:, 0] > 0.08 - 1e-6)


def test_local_voxels_give_the_same_nearest_points_as_the_whole_grid_including_ties():
    if cage._nearby() is None:
        pytest.skip("needs a C compiler")
    own, _, _ = _bar()
    rng = np.random.default_rng(42)
    for shape in ((17, 15, 11), (11, 1, 21)):
        own.member = rng.integers(-4, 1, shape, dtype=np.int32)
        at = np.array(list(np.ndindex(shape)))
        expected = ndimage.distance_transform_edt(own.member < 0, return_distances=False, return_indices=True)
        np.testing.assert_array_equal(own._closest(at), expected[(slice(None), *at.T)].T)
        assert own._nearest is None
    own.member[:] = -1
    own.member[0, 0, 0] = 0
    np.testing.assert_array_equal(own._closest(at), np.zeros_like(at))
    assert own._nearest is not None


def test_a_voxel_can_hold_points_on_both_sides_of_a_tetrahedron_face():
    own, _, _ = _bar()
    points = np.array([[0.0251, 0.0058, 0.0054], [0.0258, 0.0051, 0.0054]])
    at = np.floor(points / own.grid.h)
    assert np.array_equal(at[0], at[1])
    placed, cube, tet, share, off = own.within(points)
    assert cube[0] == cube[1] and tet[0] != tet[1]
    assert np.array_equal(placed, points) and not off.any()
    nodes = own.corners[cube[:, None], cells.KUHN[tet]]
    assert np.all(share >= 0)
    np.testing.assert_allclose(np.einsum("nk,nki->ni", share, own.X[nodes]), points, rtol=0, atol=1e-16)


def test_returning_to_the_side_preserves_a_fibres_progress_along_it():
    own, _, _ = _bar()
    points = np.array([[0.0251, -0.003, 0.0151], [0.0256, -0.003, 0.0151]])
    placed, cube, tet, share, off = own.within(points)
    assert (off > 0).all() and own.kept[cube, tet].all()
    assert np.array_equal(placed[:, [0, 2]], points[:, [0, 2]])
    np.testing.assert_allclose(placed[:, 1] - points[:, 1], off)
    nodes = own.corners[cube[:, None], cells.KUHN[tet]]
    np.testing.assert_allclose(np.einsum("nk,nki->ni", share, own.X[nodes]), placed, rtol=0, atol=1e-16)


def test_the_field_of_a_straight_block_rises_evenly_along_it():
    own, start, stop = _bar()
    found = fibres.of(own, start, stop)
    assert np.abs(found.potential - own.X[:, 0] / 0.08).max() <= 1e-5
    angle = np.degrees(np.arccos(np.clip(np.abs(found.direction[found.clear][:, 0]), 0, 1)))
    assert found.clear.sum() == own.kept.sum() and np.percentile(angle, 95) <= 0.1
    assert (found.direction[found.clear][:, 0] > 0).all()
    assert np.allclose(found.section, own.described()["volume"] / 0.08, rtol=1e-6) and not found.tendon.any()


def test_fibres_leave_a_long_side_at_a_slant_and_run_everywhere():
    V, F = box([0.0, 0.0, 0.0], [0.16 - 1e-9, 0.02 - 1e-9, 0.02 - 1e-9], (16, 4, 4))
    own = cage.around(V, F, 0.005)
    lies = np.flatnonzero((own.X[:, 1] < 0.006) & (own.X[:, 0] > 0.02) & (own.X[:, 0] < 0.09))
    found = fibres.of(own, lies, np.flatnonzero(own.X[:, 0] > 0.15))
    angle = np.degrees(np.arccos(np.clip(found.direction[..., 0], -1, 1)))[own.kept]
    assert found.clear[own.kept].all() and np.median(angle) < 10 and np.percentile(angle, 90) < 45
    _, steep = fibres.harmonic(own, lies, np.flatnonzero(own.X[:, 0] > 0.15))
    assert (np.linalg.norm(steep, axis=2)[own.kept] < 0.3).mean() > 0.1


def test_every_line_from_inside_the_block_reaches_its_far_end():
    own, start, stop = _bar()
    found = fibres.of(own, start, stop)
    g = np.linspace(0.004, 0.026, 6)
    points = np.array([[0.001, y, z] for y in g for z in g])
    ways = fibres.lines(own, found, points)
    np.testing.assert_array_equal([way[0] for way, *_ in ways], points)
    assert all(np.all(np.diff(way[:, 0]) > 0) for way, *_ in ways)
    assert all(end for _, end, _ in ways) and max(off for *_, off in ways) == 0
    assert max(np.ptp(way[:, 1:], axis=0).max() for way, *_ in ways) < 1e-6


def test_counting_fibres_without_storing_the_paths_gives_the_same_end_for_each_one():
    own, start, stop = _bar()
    found = fibres.of(own, start, stop)
    points = [[x, 0.015, 0.015] for x in (0.001, 0.064, 0.069, 0.075)]
    for steps in (0, 1, 25, 100):
        reached = fibres.arrivals(own, found, points, most=steps)
        lines = fibres.lines(own, found, points, most=steps)
        np.testing.assert_array_equal(reached, [end for _, end, _ in lines])
        assert reached[-1] and (reached.all() if steps == 100 else not reached[0])


def test_a_part_that_no_end_holds_has_no_direction():
    one, other = (
        box([0.001, 0.001, 0.001], [0.079, 0.019, 0.019], (8, 2, 2)),
        box([0.001, 0.001, 0.041], [0.079, 0.019, 0.059], (8, 2, 2)),
    )
    V, F = np.concatenate([one[0], other[0]]), np.concatenate([one[1], other[1] + len(one[0])])
    own = cage.around(V, F, 0.01)
    low = own.X[:, 2] < 0.03
    found = fibres.of(own, np.flatnonzero(low & (own.X[:, 0] < 0.005)), np.flatnonzero(low & (own.X[:, 0] > 0.075)))
    above = own.X[np.maximum(own.corners, 0)][:, :, 2].max(1) > 0.03
    assert found.clear[~above].any() and not found.clear[above].any()
    assert np.isnan(found.potential[~low]).all()


def test_a_tendon_thinner_than_what_tells_the_filling_still_joins_the_two_ends():
    ends_ = (
        box([0.001, 0.001, 0.001], [0.025, 0.029, 0.029], (3, 3, 3)),
        box([0.115, 0.001, 0.001], [0.139, 0.029, 0.029], (3, 3, 3)),
    )
    strand = box([0.024, 0.0141, 0.0141], [0.116, 0.0147, 0.0147], (6, 1, 1))
    parts = [ends_[0], strand, ends_[1]]
    V = np.concatenate([p[0] for p in parts])
    F = np.concatenate([p[1] + s for p, s in zip(parts, np.cumsum([0, *(len(p[0]) for p in parts)]))])
    own = cage.around(V, F, 0.01)
    assert own.kept.any(1).all()
    found = fibres.of(own, np.flatnonzero(own.X[:, 0] < 0.005), np.flatnonzero(own.X[:, 0] > 0.135))
    assert not np.isnan(found.potential).any()
    thin = own.kept & (np.abs(own.middle[..., 0] - 0.07) < 0.02)
    assert (found.tendon[thin] > 0.9).all() and 0.1 < found.fleshy < 0.6
    thick = own.kept & (own.middle[..., 0] < 0.02)
    assert (found.tendon[thick & (own.fill > 0.9)] < 0.5).any()


def test_a_tendon_that_was_lost_is_bridged_and_one_too_far_is_not_guessed():
    one, other = (
        box([0.001, 0.001, 0.001], [0.03, 0.02, 0.02], (3, 2, 2)),
        box([0.042, 0.001, 0.001], [0.07, 0.02, 0.02], (3, 2, 2)),
    )
    V, F = np.concatenate([one[0], other[0]]), np.concatenate([one[1], other[1] + len(one[0])])
    ends = {"from": {"a": np.flatnonzero(V[:, 0] < 0.002)}, "to": {"b": np.flatnonzero(V[:, 0] > 0.069)}}
    also, gaps = region._bridged(V, F, ends, 0.0007)
    assert np.allclose(gaps, [0.012]) and also[:, 0].min() >= 0.03 - 1e-9 and also[:, 0].max() <= 0.042 + 1e-9
    for places, joined in ((also, True), ((), False)):
        own = cage.around(V, F, 0.008, also=places)
        phi = fibres.of(own, np.flatnonzero(own.X[:, 0] < 0.004), np.flatnonzero(own.X[:, 0] > 0.066)).potential
        assert joined == (not np.isnan(phi).any())
    far = V + np.where(V[:, :1] > 0.035, [0.05, 0, 0], 0)
    with pytest.raises(ValueError, match="62 mm from the rest"):
        region._bridged(far, F, ends, 0.0007)
    whole = {"from": {"a": np.arange(len(V))}, "to": {"b": np.arange(len(V))}}
    assert not region._bridged(V, F, whole, 0.0007)[1]


def test_a_point_is_fixed_only_where_a_fibre_could_follow_the_whole_movement():

    class Half:
        bones = {"upper": None, "lower": None}

    low = [[0.01, -0.03, 0.0], [0.012, -0.03, 0.0], [0.01, -0.032, 0.0]]
    V = np.array([[0.01, y, 0.0] for y in np.linspace(0.2, 0.01, 20)] + low)
    turn, lower = np.radians(np.linspace(0, 140, 8)), np.tile(np.eye(4), (8, 1, 1))
    lower[:, 0, 0] = lower[:, 1, 1] = np.cos(turn)
    lower[:, 1, 0] = np.sin(turn)
    lower[:, 0, 1] = -lower[:, 1, 0]
    ends = {"from": {"upper": np.arange(20)}, "to": {"lower": np.arange(20, 23)}}
    out = region._lasting(Half, V, ends, {"upper": np.tile(np.eye(4), (8, 1, 1)), "lower": lower})
    far = np.einsum("qij,j->qi", lower[:, :3, :3], V[20:].mean(0))
    share = np.linalg.norm(V[:20, None] - far, axis=2)
    share /= share[:, :1]
    fits = (share.max(1) <= region.LONGEST) & (share.min(1) >= region.SHORTEST)
    assert 5 < fits.sum() < 18 and np.array_equal(out["from"]["upper"], np.flatnonzero(fits))
    assert V[:20][fits, 1].min() > V[:20][~fits, 1].max() and len(out["to"]["lower"]) == 3


def test_a_point_that_another_bone_runs_into_is_no_end():

    class Half:
        bones = {"upper": box([-0.005, 0.0, -0.005], [0.005, 0.2, 0.005], (1, 6, 1)),
                 "lower": box([-0.005, -0.2, -0.005], [0.005, -0.001, 0.005], (1, 6, 1))}  # fmt: skip

    points = np.array([[0.012, 0.15, 0.0], [0.012, 0.004, 0.0], [0.012, -0.012, 0.0]])
    turn, lower = np.radians(np.linspace(0, 120, 9)), np.tile(np.eye(4), (9, 1, 1))
    lower[:, 0, 0] = lower[:, 1, 1] = np.cos(turn)
    lower[:, 1, 0] = np.sin(turn)
    lower[:, 0, 1] = -lower[:, 1, 0]
    placed = {"upper": np.tile(np.eye(4), (9, 1, 1)), "lower": lower}
    far = region._nearest_bone(Half, points, "upper", ["lower"], placed)
    assert far[0] > 0.05 and far[1] < region.CLEFT and far[2] == 0
    still = region._nearest_bone(Half, points, "upper", ["lower"], {name: T[:1] for name, T in placed.items()})
    assert still[2] > region.CLEFT


def test_approaching_a_bone_agrees_with_the_nearest_distance_in_every_pose():
    bones = {
        "left": box([-0.028, -0.02, -0.008], [-0.01, 0.02, 0.008], (2, 4, 2)),
        "right": box([0.007, -0.02, -0.01], [0.02, 0.02, 0.01], (2, 4, 2)),
    }
    rng = np.random.default_rng(42)
    points = rng.uniform(-0.04, 0.04, (530, 3))
    placed = {name: np.tile(np.eye(4), (6, 1, 1)) for name in ("own", *bones)}
    for path in placed.values():
        path[:4, :3, 3] = rng.uniform(-0.015, 0.015, (4, 3))
    args = SimpleNamespace(bones=bones), points, "own", list(bones), placed
    for deep in (True, False):
        gap = region._nearest_bone(*args, deep=deep)
        assert np.isinf(gap).any() and np.any(gap < region.CLEFT)
        if deep:
            assert np.any(gap < 0)
        offset = rng.uniform(-0.01, 0.01, len(points)) if deep else None
        total = gap + offset if deep else gap
        threshold = np.minimum(total, 0.03)
        for limit in (region.CLEFT, threshold, np.nextafter(threshold, np.inf), np.nextafter(threshold, -np.inf)):
            got = region._approaches(*args, limit, offset=offset)
            assert np.array_equal(got, total < limit)


def test_zero_gap_is_strictly_less_than_the_first_positive_distance():
    V, F = box([-0.028, -0.02, -0.008], [-0.01, 0.02, 0.008], (2, 4, 2))
    placed = {name: np.eye(4)[None] for name in ("own", "bone")}
    args = SimpleNamespace(bones={"bone": (V, F)}), V, "own", ["bone"], placed
    on = region._nearest_bone(*args) == 0
    assert on.any() and not region._approaches(*args, 0).any()
    assert np.array_equal(region._approaches(*args, np.nextafter(0.0, 1.0)), on)


def test_a_value_spreads_along_the_fibres_and_hardly_across_them():
    V, F = box([0.0, 0.0011, 0.0013], [0.24 - 1e-9, 0.1589, 0.0087], (24, 16, 1))
    own = cage.around(V, F, 0.01)
    found = fibres.of(own, np.flatnonzero(own.X[:, 0] < 1e-6), np.flatnonzero(own.X[:, 0] > 0.24 - 1e-6), tendon=0.0)
    even, middle = fibres.Even(own, found), own.X[np.maximum(own.corners, 0)][:, cells.KUHN].mean(2)
    on = own.kept & (own.filled > 0)
    assert np.allclose(even(np.full(on.shape, 0.8))[on], 0.8)
    waves = lambda axis, long: 1 + 0.2 * np.cos(2 * np.pi * middle[..., axis] / long)  # noqa: E731
    along, across = even(waves(0, 0.08)), even(waves(1, 0.158))
    assert np.abs(along - 1)[on].max() < 0.02
    assert np.corrcoef(across[on], waves(1, 0.158)[on])[0, 1] > 0.99 and np.ptp(across[on]) > 0.25
    again = pickle.loads(pickle.dumps(even))
    assert np.array_equal(again(waves(0, 0.08)), along)


def test_what_is_tendon_has_no_say_in_what_spreads():
    own, start, stop = _bar()
    found = fibres.of(own, start, stop, tendon=1.0)
    assert np.allclose(fibres.Even(own, found)(np.full(own.kept.shape, 0.5)), 1.0)


def test_counting_fibres_keeps_the_nearest_voxels_for_one_muscle_at_a_time(monkeypatch):
    monkeypatch.setattr(cage, "_nearby", lambda: None)
    own, start, stop = _bar()
    arm = SimpleNamespace(cages={"bar": own}, fibres={"bar": fibres.of(own, start, stop)})
    assert judge.arrive(arm, "bar") == 1.0 and own._nearest is None
    own.within(np.full((1, 3), -1.0))
    before = own._nearest
    assert before is not None and judge.arrive(arm, "bar") == 1.0 and own._nearest is before
