import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial import cKDTree

from pipeline import closed, evened, holes, meshops, parallel, voxel
from pipeline.lattice import SURFACE_OFFSET, H
from tests.shapes import with_blender

SHAPE = (70, 60, 24)
GRID = voxel.Grid((0, 0, 0), SHAPE, H)
X, Y, Z = (GRID.centers(a).reshape([-1 if a == b else 1 for b in range(3)]) for a in range(3))


def _field(solid):
    return voxel.sdf(solid, H)


def _mesh(field):
    return voxel.mesh(field, GRID, level=SURFACE_OFFSET)


def _rim(field):
    rows = field[10:-10, :, SHAPE[2] // 2]
    last = SHAPE[1] - 1 - np.argmax(rows[:, ::-1] < SURFACE_OFFSET, axis=1)
    here, beyond = (rows[np.arange(len(rows)), last + step] for step in (0, 1))
    return (last + (SURFACE_OFFSET - here) / (beyond - here)) * H


@pytest.fixture(scope="module")
def toothed():
    teeth = 0.045 + H * np.sign(np.sin(2 * np.pi * X / 0.010))
    solid = np.broadcast_to(
        (X > 4 * H) & (X < 66 * H) & (Y > 4 * H) & (Y < teeth) & (np.abs(Z - 12 * H) < 2 * H), SHAPE
    )
    field = _field(solid)
    return field, evened.along_rims(field, GRID, SURFACE_OFFSET, *_mesh(field))


def test_teeth_as_high_as_the_steps_of_the_lattice_go_from_the_rim_of_a_sheet_and_its_size_stays(toothed):
    field, even = toothed
    assert _rim(field).std() > 0.0009 and _rim(even).std() < 0.0002
    assert _rim(even).mean() == pytest.approx(_rim(field).mean(), abs=0.001)
    before, after = (meshops.volume(*_mesh(f)) for f in (field, even))
    assert after == pytest.approx(before, rel=0.03)


def _read(field, places):
    return ndimage.map_coordinates(field, places.T, order=1, mode="nearest")


def _walked(field, index, ways, at, weight):
    total, last = weight[0] * field[tuple(at.T)], np.array(field.shape) - 1
    for sign in (1.0, -1.0):
        place, way = at.astype(float), sign * ways[index[tuple((at // evened.CELL).T)]]
        for k in range(1, len(weight)):
            place += way
            total += weight[k] * _read(field, place)
            there = index[tuple(np.clip(np.rint(place).astype(int), 0, last).T // evened.CELL)]
            on = ways[there]
            turn = on[:, 0] * way[:, 0] + on[:, 1] * way[:, 1] + on[:, 2] * way[:, 2]
            way = np.where(((there >= 0) & (np.abs(turn) > 0.7))[:, None], on * np.sign(turn)[:, None], way)
    return total


def test_the_rims_are_those_of_a_plain_walk_along_them(toothed, monkeypatch):
    field = toothed[0]
    monkeypatch.setattr(parallel, "jobs", lambda: 3)
    monkeypatch.setattr(evened, "SOME", 700)
    fast = evened.along_rims(field, GRID, SURFACE_OFFSET, *_mesh(field))
    monkeypatch.setattr(evened, "_total", _walked)
    slow = evened.along_rims(field, GRID, SURFACE_OFFSET, *_mesh(field))
    assert field.dtype == np.float32 and np.array_equal(fast, slow) and (fast != field).sum() > 5000


def test_the_ways_the_faces_around_a_cell_look_are_those_of_a_plain_count(toothed):
    V, F = _mesh(toothed[0])
    index, ways, rim = evened._runs(V, F, GRID)
    h, shape = GRID.h * evened.CELL, tuple(-(-n // evened.CELL) + 1 for n in GRID.shape)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = np.linalg.norm(n, axis=1)
    n = n / area[:, None]
    at = np.ravel_multi_index(((V[F].mean(axis=1) - GRID.origin) / h).astype(int).clip(0, np.array(shape) - 1).T, shape)
    held = np.zeros(shape, bool)
    held.ravel()[at] = True
    held = ndimage.binary_dilation(held, np.ones((3, 3, 3)))
    assert np.array_equal(index >= 0, held) and np.array_equal(index[held], np.arange(len(rim)))
    turns = np.empty((len(rim), 3, 3))
    for i, j in np.ndindex(3, 3):
        share = np.bincount(at, area * n[:, i] * n[:, j], held.size).reshape(shape).astype(np.float32)
        turns[:, i, j] = ndimage.gaussian_filter(share, evened.LOOK / h, mode="constant", truncate=3)[held]
    values, found = np.linalg.eigh(turns)
    values = np.maximum(values, 0) / np.maximum(values.sum(axis=1, keepdims=True), 1e-30)
    expected = evened._ramp(values[:, 1], evened.RIM)
    expected *= 1 - evened._ramp(values[:, 0] / np.maximum(values[:, 1], 1e-9), evened.END)
    assert np.allclose(rim, expected, rtol=0, atol=1e-9) and (rim > 0.5).sum() > 100
    some = rim > 0.02
    assert np.abs((ways * found[:, :, 0]).sum(axis=1))[some].min() > 1 - 1e-9


def test_the_cells_beside_a_rim_are_found_in_order_however_many_they_are(toothed):
    field, (V, F) = toothed[0], _mesh(toothed[0])
    index, _, rim = evened._runs(V, F, GRID)
    for band in (evened.BAND * H, 1.0):
        at = np.argwhere(np.abs(field - SURFACE_OFFSET) < band)
        cell = index[tuple((at // evened.CELL).T)]
        expected = at[(cell >= 0) & (rim[cell] > 0.02)]
        assert np.array_equal(evened._beside_rims(field, SURFACE_OFFSET, band, index, rim, 0.02), expected)
    assert len(expected) > field.size // 8


@pytest.mark.parametrize("sigma, truncate, shape", [(2.4, 3, (30, 17, 9)), (5, 6, (20, 41)), (1.3, 4, (7, 1, 30))])
def test_a_field_is_blurred_as_far_as_asked(sigma, truncate, shape):
    field = np.random.default_rng(0).random(shape, np.float32)
    expected = ndimage.gaussian_filter(field, sigma, mode="nearest", truncate=truncate)
    assert np.array_equal(evened.blurred(field, sigma, truncate), expected)


def test_a_face_costs_what_the_slopes_of_the_field_say(toothed):
    field, (V, F) = toothed[0], _mesh(toothed[0])
    surface = evened.Surface(field, GRID, SURFACE_OFFSET)
    corners = (V + np.random.default_rng(0).normal(0, H / 2, V.shape))[F]
    corners[0, 2] = corners[0, 1]
    blurred = ndimage.gaussian_filter(field, evened.BLUR)

    def slope(places):
        ahead, behind = ([_read(blurred, places + side * step) for step in np.eye(3)] for side in (1, -1))
        return np.stack([a - b for a, b in zip(ahead, behind)], axis=1) / 2

    points = np.einsum("sk,nkx->nsx", evened.SAMPLES, corners)
    wanted = slope(GRID.index(points.reshape(-1, 3)))
    wanted = (wanted / np.maximum(np.linalg.norm(wanted, axis=1, keepdims=True), 1e-12)).reshape(points.shape)
    assert np.allclose(surface.normals(points), wanted, rtol=0, atol=1e-6)
    n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    twice = np.linalg.norm(n, axis=1)
    off = 2 - 2 * np.einsum("nx,nsx->n", n / np.maximum(twice, 1e-15)[:, None], wanted) / len(evened.SAMPLES)
    longest = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
    thin = np.maximum(1 - twice / np.maximum(longest, 1e-12) / evened.THIN, 0)
    expected = twice / 2 * off + evened.SLIVER * thin**2 + evened.OVER * (off > 2)
    assert np.allclose(surface.misfit(corners), expected, rtol=0, atol=1e-12) and (off > 2).any() and thin[0] == 1


def test_the_ripple_is_added_where_it_keeps_the_side(toothed):
    field = toothed[0]
    out = field + evened.ripple(X, Y, Z).astype(np.float32)
    stays = (out < SURFACE_OFFSET) != (field < SURFACE_OFFSET)
    assert np.array_equal(evened.rippled(field, GRID, SURFACE_OFFSET), np.where(stays, field, out)) and stays.any()


def test_a_surface_read_far_from_itself_is_smoothed_whole(toothed):
    field, (V, F) = toothed[0], _mesh(toothed[0])
    surface = evened.Surface(field, GRID, SURFACE_OFFSET)
    far = V[F[:50]] + [0, 0, 9 * H]
    near = surface.normals(V), surface.misfit(V[F])
    assert np.isnan(surface.blurred).mean() > 0.3
    found = surface.normals(far), surface.misfit(far)
    assert not np.isnan(surface.blurred).any() and all(np.isfinite(values).all() for values in found)
    assert np.array_equal(surface.normals(V), near[0]) and np.array_equal(surface.misfit(V[F]), near[1])


def test_a_thin_cord_keeps_its_girth():
    solid = np.broadcast_to((Y - 30 * H) ** 2 + (Z - 12 * H) ** 2 < (2 * H) ** 2, SHAPE) & (X > 5 * H) & (X < 65 * H)
    field = _field(solid)
    even = evened.along_rims(field, GRID, SURFACE_OFFSET, *_mesh(field))
    girth = [(f[20:50] < SURFACE_OFFSET).sum() for f in (field, even)]
    assert girth[1] == pytest.approx(girth[0], rel=0.05)


def test_a_neck_that_would_be_cut_through_stays_and_what_is_lost_elsewhere_stays_lost():
    ends, across = (np.abs(X - 0.02) < 0.012) | (np.abs(X - 0.065) < 0.012), np.abs(Y - 0.035)
    solid = np.broadcast_to((ends & (across < 0.02) | (across < 2 * H)) & (np.abs(Z - 12 * H) < 2 * H), SHAPE)
    field = _field(solid & (X > 0.008) & (X < 0.077))
    out = np.where((np.abs(X - 0.0425) < 0.004) | (across > 0.017), np.maximum(field, 2 * SURFACE_OFFSET + H), field)
    assert ndimage.label(out < SURFACE_OFFSET)[1] == 2
    kept = holes.kept(field, evened._without_crumbs(field, out, SURFACE_OFFSET), SURFACE_OFFSET, H)
    assert ndimage.label(kept < SURFACE_OFFSET)[1] == 1
    assert (kept < SURFACE_OFFSET)[34, 28, 12] and not (kept < SURFACE_OFFSET)[:, (across > 0.017)[0, :, 0]].any()


def test_a_crumb_that_breaks_off_goes_and_a_small_part_of_its_own_stays():
    own = np.broadcast_to((X > 0.075) & (X < 0.081) & (Y < 0.014), SHAPE)
    large = (X > 0.008) & (X < 0.07) & (np.abs(Z - 12 * H) < 4 * H)
    field = _field((large | own & (np.abs(Z - 12 * H) < 2 * H)) & (Y > 0.006))
    cut = (np.abs(X - 0.062) < 0.002) & (Y < 0.018) | (np.abs(Y - 0.016) < 0.002) & (X > 0.060)
    out = np.where(cut & ~own, H, field)
    parts = [ndimage.label(f < SURFACE_OFFSET)[1] for f in (field, out)]
    assert parts == [2, 3]
    kept = holes.kept(field, evened._without_crumbs(field, out, SURFACE_OFFSET), SURFACE_OFFSET, H)
    kept, count = ndimage.label(kept < SURFACE_OFFSET)
    assert count == 2 and (kept > 0)[own].any()


def _hill(at):
    return 0.012 + 0.006 * np.exp(-((at[..., 0] - 0.044) ** 2 + (at[..., 1] - 0.037) ** 2) / 0.02**2)


def _pitted():
    n = 7
    x, y = np.meshgrid(np.linspace(0.012, 0.074, n), np.linspace(0.012, 0.062, n), indexing="ij")
    top = np.stack([x, y], axis=-1)
    height = _hill(top)
    height[3, 3] -= 0.002
    V = np.concatenate(
        [np.dstack([top, height]).reshape(-1, 3), np.dstack([top, np.full((n, n), 0.006)]).reshape(-1, 3)]
    )
    at = np.arange(n * n).reshape(n, n)
    a, b, c, d = (k.ravel() for k in (at[:-1, :-1], at[1:, :-1], at[1:, 1:], at[:-1, 1:]))
    roof = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return V, meshops.shell_faces(roof)[1], 3 * n + 3


def _under_the_hill():
    solid = (X > 0.012) & (X < 0.074) & (Y > 0.012) & (Y < 0.062) & (Z > 0.006)
    solid = solid & (Z < _hill(np.stack(np.broadcast_arrays(X, Y), axis=-1)))
    return evened.Surface(_field(np.broadcast_to(solid, SHAPE)), GRID, SURFACE_OFFSET)


def test_a_pit_is_lifted_onto_the_surface_and_points_without_fault_stay():
    V, F, pit = _pitted()
    surface = _under_the_hill()
    P, G = evened.settled(V, F, surface, np.zeros(len(V), bool))
    assert len(G) == len(F) and meshops.edge_stats(G) == (0, 0)
    before, after = (surface.misfit(points[faces]).sum() for points, faces in ((V, F), (P, G)))
    assert after < 0.7 * before
    assert np.linalg.norm(P[pit] - V[pit]) > 0.001
    assert (np.linalg.norm(P - V, axis=1) == 0).mean() > 0.5


def test_what_faces_cost_is_remembered_until_they_change(monkeypatch):
    (V, F, _), surface, asked, misfit = _pitted(), _under_the_hill(), [], evened.Surface.misfit
    V = V + 0.0015 * np.sin(1e4 * V @ [[1.0, 0.7, 0.2], [0.4, 1.0, 0.9], [0.8, 0.3, 1.0]])
    monkeypatch.setattr(
        evened.Surface, "misfit", lambda own, corners: asked.append(len(corners)) or misfit(own, corners)
    )
    P, G = evened.settled(V, F, surface, np.zeros(len(V), bool))
    remembering = sum(asked)
    monkeypatch.setattr(evened, "_forget", lambda turned, *_: turned.fill(np.nan))
    Q, K = evened.settled(V, F, surface, np.zeros(len(V), bool))
    assert np.array_equal(P, Q) and np.array_equal(G, K) and not np.array_equal(F, G)
    assert remembering < 0.9 * (sum(asked) - remembering)


@with_blender
def test_half_of_a_body_is_cut_in_the_middle_has_a_row_of_points_beside_it_and_is_closed():
    grid = voxel.Grid((-35, 0, 0), SHAPE, H)
    x, hole = X - 35 * H, (np.abs(Y - 0.035) < 0.005) & (np.abs(Z - 0.015) < 0.003)
    solid = (np.abs(x) < 0.03) & (np.abs(Y - 0.035) < 0.02) & (np.abs(Z - 0.015) < 0.008) & ~hole
    field = _field(np.broadcast_to(solid, SHAPE))
    V, F = voxel.mesh(field, grid, level=SURFACE_OFFSET)
    P, G = closed.capped(*evened.lined(*evened.half(V, F), -0.0037))
    assert meshops.edge_stats(G) == (0, 0) and P[:, 0].max() == 0
    side = np.sign(P[G][:, :, 0] + 0.0037)
    assert not ((side > 0).any(axis=1) & (side < 0).any(axis=1)).any()
    assert meshops.volume(P, G) == pytest.approx(meshops.volume(V, F) / 2, rel=0.01)


@with_blender
def test_a_long_smooth_muscle_has_no_long_edges():
    from pipeline import blender_ops

    solid = np.broadcast_to(
        (Y - 0.0375) ** 2 / 0.016**2 + (Z - 0.015) ** 2 / 0.009**2 < 1 - ((X - 0.044) / 0.038) ** 4, SHAPE
    )
    field = _field(solid)
    surface = evened.Surface(field, GRID, SURFACE_OFFSET)
    V, F = blender_ops.decimate(*_mesh(field), 60)
    P, G = evened.short(V, F, surface)
    P, G = evened.settled(P, G, surface, np.zeros(len(P), bool))
    before, after = (np.linalg.norm(v[f] - v[np.roll(f, -1, axis=1)], axis=2).max() for v, f in ((V, F), (P, G)))
    assert before > 1.1 * evened.SPLIT > 1.1 * after
    assert meshops.edge_stats(G) == (0, 0)


@with_blender
def test_edges_are_short_beside_a_joint_and_as_they_were_elsewhere():
    from pipeline import blender_ops

    solid = np.broadcast_to((Y - 0.0375) ** 2 + (Z - 0.015) ** 2 < 0.007**2 * (1 - ((X - 0.044) / 0.038) ** 4), SHAPE)
    field = _field(solid)
    surface = evened.Surface(field, GRID, SURFACE_OFFSET)
    V, F = blender_ops.decimate(*_mesh(field), 60)
    joint, within, longest = np.array([[0.030, 0.0375, 0.015]]), 0.016, 0.006
    P, G = evened.finer(V, F, surface, [(joint, within, longest)])
    edges, ends = meshops.edges_of(G)[0], np.linalg.norm(P - joint, axis=1)
    long = np.linalg.norm(P[edges[:, 0]] - P[edges[:, 1]], axis=1)
    near = np.linalg.norm(P[edges].mean(axis=1) - joint, axis=1) < within
    assert near.any() and long[near].max() <= longest < 2 * longest < long[~near].max()
    assert np.array_equal(P[: len(V)], V) and ends[len(V) :].max() < within + longest
    assert np.abs(voxel.interpolated(field, GRID.index(P[len(V) :]).T) - SURFACE_OFFSET).max() < 0.0002
    assert meshops.edge_stats(G) == (0, 0)


def test_the_narrow_side_of_a_tendon_does_not_turn_over_in_a_bend_once_its_edges_are_short():
    along = 0.010 * np.arange(-5, 6)
    V = np.stack([0 * along, along, np.where(np.arange(11) % 2, -0.017, -0.020)], axis=1)
    F = np.array([(k, k + 1, k + 2) if k % 2 else (k + 1, k, k + 2) for k in range(9)])

    class Flat:
        onto = staticmethod(np.asarray)

    def turned_over(V, F, degrees):
        angle = np.radians(degrees) * np.clip(0.5 - V[:, 1] / 0.040, 0, 1)
        y, z = np.cos(angle) * V[:, 1] + np.sin(angle) * V[:, 2], np.cos(angle) * V[:, 2] - np.sin(angle) * V[:, 1]
        (ay, by, cy), (az, bz, cz) = y[F].T, z[F].T
        return int(((by - ay) * (cz - az) <= (bz - az) * (cy - ay)).sum())

    hinge = np.zeros((1, 3))
    short = evened.finer(V, F, Flat, [(hinge, 0.040, 0.012), (hinge, 0.028, 0.008)])
    assert turned_over(V, F, 0) == 0 < turned_over(V, F, 60)
    assert [turned_over(*short, bend) for bend in (0, 60, 100, 145)] == [0, 0, 0, 0]


def test_a_face_turned_over_costs_more_than_two_slivers():
    solid = np.broadcast_to((X > 0.01) & (X < 0.07) & (Y > 0.01) & (Y < 0.06) & (np.abs(Z - 12 * H) < 4 * H), SHAPE)
    surface = evened.Surface(_field(solid), GRID, SURFACE_OFFSET)
    top = 16 * H
    flat = np.array([[0.030, 0.030, top], [0.033, 0.030, top], [0.030, 0.032, top]])
    sliver = np.array([[0.030, 0.030, top], [0.040, 0.030, top], [0.035, 0.030, top]])
    right, over, thin = surface.misfit(np.stack([flat, flat[::-1], sliver]))
    assert over > 2 * thin > 2 * right


def test_points_that_are_held_stay():
    field = _field(
        np.broadcast_to((np.abs(X - 0.04) < 0.02) & (np.abs(Y - 0.035) < 0.02) & (np.abs(Z - 0.015) < 0.006), SHAPE)
    )
    V, F = _mesh(field)
    V = V + 0.0015 * np.sin(1e4 * V @ [[1.0, 0.7, 0.2], [0.4, 1.0, 0.9], [0.8, 0.3, 1.0]])
    held = V[:, 0] > 0.04
    P, _ = evened.settled(V, F, evened.Surface(field, GRID, SURFACE_OFFSET), held)
    away = cKDTree(P).query(V)[0]
    assert (away[held] == 0).all() and (away[~held] > 0).any()


@with_blender
def test_points_close_beside_another_are_merged_and_the_mesh_stays_closed():
    from pipeline import blender_ops

    solid = np.broadcast_to(
        (X - 0.044) ** 2 / 0.036**2 + (Y - 0.037) ** 2 / 0.025**2 + (Z - 0.015) ** 2 / 0.01**2 < 1, SHAPE
    )
    field = _field(solid)
    surface = evened.Surface(field, GRID, SURFACE_OFFSET)
    V, F = blender_ops.decimate(*_mesh(field), 200)
    some = F[::20]
    close = V[some[:, 0]] + 0.0004 * (V[some].mean(axis=1) - V[some[:, 0]]) / 0.005
    new = len(V) + np.arange(len(some))
    a, b, c = some.T
    more = [np.stack(t, axis=1) for t in ((a, b, new), (b, c, new), (c, a, new))]
    W, G = np.concatenate([V, close]), np.concatenate([np.delete(F, np.s_[::20], axis=0), *more])
    P, K = evened.settled(W, G, surface, np.zeros(len(W), bool))
    before, after = (cKDTree(v).query(v, 2)[0][:, 1].min() for v in (W, P))
    assert before < 0.001 < 0.002 < after
    assert meshops.edge_stats(K) == (0, 0)
    assert meshops.volume(P, K) == pytest.approx(meshops.volume(V, F), rel=0.02)
