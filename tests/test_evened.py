import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial import cKDTree

from pipeline import blender_ops, closed, evened, meshops, native, parallel, voxel
from pipeline.lattice import SURFACE_OFFSET, H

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


@pytest.mark.skipif(native.RUSTC is None, reason="needs Rust")
def test_the_rims_are_the_same_in_rust_and_in_numpy(toothed, monkeypatch):
    field = toothed[0]
    monkeypatch.setattr(parallel, "jobs", lambda: 3)
    monkeypatch.setattr(evened, "SOME", 700)
    fast = evened.along_rims(field, GRID, SURFACE_OFFSET, *_mesh(field))
    monkeypatch.setattr(native, "compiled", lambda *_: None)
    slow = evened.along_rims(field, GRID, SURFACE_OFFSET, *_mesh(field))
    assert field.dtype == np.float32 and np.array_equal(fast, slow) and (fast != field).sum() > 5000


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
    kept = evened._with_necks(field, out, SURFACE_OFFSET)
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
    kept, count = ndimage.label(evened._with_necks(field, out, SURFACE_OFFSET) < SURFACE_OFFSET)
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


def test_a_pit_is_lifted_onto_the_surface_and_points_without_fault_stay():
    solid = (X > 0.012) & (X < 0.074) & (Y > 0.012) & (Y < 0.062) & (Z > 0.006)
    solid = solid & (Z < _hill(np.stack(np.broadcast_arrays(X, Y), axis=-1)))
    field = _field(np.broadcast_to(solid, SHAPE))
    V, F, pit = _pitted()
    surface = evened.Surface(field, GRID, SURFACE_OFFSET)
    P, G = evened.settled(V, F, surface, np.zeros(len(V), bool))
    assert len(G) == len(F) and meshops.edge_stats(G) == (0, 0)
    before, after = (surface.misfit(points[faces]).sum() for points, faces in ((V, F), (P, G)))
    assert after < 0.7 * before
    assert np.linalg.norm(P[pit] - V[pit]) > 0.001
    assert (np.linalg.norm(P - V, axis=1) == 0).mean() > 0.5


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


def test_a_long_smooth_muscle_has_no_long_edges():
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


def test_points_close_beside_another_are_merged_and_the_mesh_stays_closed():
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
