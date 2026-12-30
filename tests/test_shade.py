import ctypes

import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial import cKDTree

from pipeline import lattice, meshops, model, rays, shade, voxel
from tests.shapes import box

SHEETS = {"iliotibial_tract": 0.06, "thoracolumbar_fascia": 0.055}
AWAY = 0.01
DARK = 0.25


def _fine(V, F, rounds=4):
    V, F = np.asarray(V, np.float64), np.asarray(F, np.int64)
    for _ in range(rounds):
        mid = (V[F] + V[np.roll(F, -1, axis=1)]) / 2
        V = np.concatenate([V, mid.reshape(-1, 3)])
        V, inverse = np.unique(np.round(V, 9), axis=0, return_inverse=True)
        n = len(inverse) - len(F) * 3
        c, m = inverse[:n][F], inverse[n:].reshape(-1, 3)
        F = np.concatenate([np.stack([c[:, 0], m[:, 0], m[:, 2]], 1), np.stack([m[:, 0], c[:, 1], m[:, 1]], 1),
                            np.stack([m[:, 2], m[:, 1], c[:, 2]], 1), m])  # fmt: skip
    return V, F


def _merged(*parts):
    V = np.concatenate([p[0] for p in parts]).astype(np.float64)
    offsets = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    F = np.concatenate([p[1] + o for p, o in zip(parts, offsets)]).astype(np.int64)
    code = np.concatenate([np.full(len(p[0]), k) for k, p in enumerate(parts)])
    return V, F, code


def test_hidden_by_a_sheet_over_it_and_inside_another():
    block = box((-0.05, -0.05, -0.05), (0.05, 0.05, 0.0))
    sheet = box((-0.03, -0.03, 0.002), (0.03, 0.03, 0.005))
    inner = box((-0.01, -0.01, -0.012), (0.01, 0.01, -0.008))
    V, F, code = _merged(block, sheet, inner)
    points = np.array([[0.0, 0.0, 0.0], [0.045, 0.045, 0.0], [0.0, 0.0, 0.005], [0.0, 0.0, -0.008]])
    normals = np.tile([0.0, 0.0, 1.0], (4, 1))
    own = np.array([0, 0, 1, 2])
    assert shade.hidden(points, normals, own, V, F, code[F[:, 0]]).tolist() == [True, False, False, True]


def test_lines_kept_near_another_structure_outside():
    block = _fine(*box((-0.05, -0.05, -0.05), (0.05, 0.05, 0.0)))
    sheet = _fine(*box((-0.03, -0.03, 0.0), (0.03, 0.03, 0.004)))
    V, F, code = _merged(block, sheet)
    N = meshops.vertex_normals(V, F)
    density = np.zeros((8, 8, 8), np.float32)
    grid = voxel.Grid((0, 0, 0), density.shape, 0.01)
    line = np.ones(len(V))
    kept = shade.seen_lines(V, N, F, code, line, np.ones(len(V), bool), density, grid, np.zeros(len(V), bool))
    rim = np.abs(V[:, :2]).max(1)
    sheet_top = (code == 1) & (V[:, 2] == 0.004)
    assert np.all(kept[sheet_top & (rim < 0.02)] == 0)
    assert np.all(kept[sheet_top & (rim > 0.029)] == 1)
    block_top = (code == 0) & (V[:, 2] == 0.0)
    assert np.all(kept[block_top & (rim > 0.031) & (rim < 0.033)] == 1)
    assert np.all(kept[block_top & (rim < 0.029)] == 1)
    assert np.all(kept[(code == 0) & (V[:, 2] == -0.05)] == 0)


def _met_by_scipy(density, grid, start, way, steps, mirrored=False):
    first = np.full(len(start), len(steps))
    for k in reversed(range(len(steps))):
        q = start + way * steps[k]
        if mirrored:
            q[:, 0] = -np.abs(q[:, 0])
        first[ndimage.map_coordinates(density, grid.index(q).T, order=1, mode="nearest") > 0.5] = k
    return first


def _meets_by_scipy(label):
    big = np.iinfo(label.dtype).max
    highest = ndimage.maximum_filter(label, size=5)
    lowest = ndimage.minimum_filter(np.where(label == 0, big, label), size=5)
    return ((lowest != big) & (highest != lowest)).astype(np.float32)


def _hidden_among_all_faces(points, normals, code, V, F, face_code):
    a, e1, e2 = V[F[:, 0]], V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
    out = np.zeros(len(points), bool)
    for k, (point, way) in enumerate(zip(points, normals)):
        p, t = np.cross(way, e2), point - a
        r = np.cross(t, e1)
        det = (e1 * p).sum(1)
        inverse = 1 / np.where(np.abs(det) > 1e-14, det, np.inf)
        u, w, along = (t * p).sum(1) * inverse, (way * r).sum(1) * inverse, (e2 * r).sum(1) * inverse
        hit = (face_code != code[k]) & (u >= 0) & (w >= 0) & (u + w <= 1) & (along > 0) & (along <= shade.INSIDE)
        if hit.any():
            nearest = np.flatnonzero(hit)[np.argmin(along[hit])]
            out[k] = det[nearest] < 0 or along[nearest] <= shade.OUTSIDE
    return out


def test_the_shading_is_that_of_scipy_and_of_every_face_tried_in_turn(monkeypatch):
    random = np.random.default_rng(3)
    grid = voxel.Grid((-12, -3, 5), (23, 31, 17), 0.0025)
    label = (random.integers(1, 5, grid.shape) * (random.random(grid.shape) < 0.05)).astype(np.uint16)
    density = shade.density(random.random(grid.shape) < 0.2)
    points = grid.world(random.uniform(-3, np.array(grid.shape) + 3, (4000, 3)))
    normals = random.normal(size=points.shape)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    V = grid.world(random.uniform(0, grid.shape, (900, 3)))
    F, face_code, code = random.integers(0, 900, (700, 3)), random.integers(0, 3, 700), random.integers(0, 3, 4000)

    def marched():
        return [shade.occlusion(points, normals, density, grid), shade.open_sky(points, normals, density, grid)]

    found = marched()
    found += [shade.border_field(label), shade.hidden(points, normals, code, V, F, face_code)]
    monkeypatch.setattr(shade, "_met", _met_by_scipy)
    expected = marched()
    expected += [voxel.smoothed(_meets_by_scipy(label), 1.2)]
    expected += [_hidden_among_all_faces(points, normals, code, V, F, face_code)]
    for own, reference in zip(found, expected, strict=True):
        assert len(np.unique(own)) > 1 and np.array_equal(own, reference)


def test_shading_takes_no_field_and_no_labels_of_another_kind():
    grid, points = voxel.Grid((0, 0, 0), (4, 4, 4), 0.01), np.zeros((2, 3))
    with pytest.raises(ctypes.ArgumentError, match="float64 is not .*float32"):
        shade.occlusion(points, points + [0, 0, 1], np.zeros(grid.shape), grid)
    with pytest.raises(ctypes.ArgumentError, match="int32 is not .*uint16"):
        shade.border_field(np.zeros(grid.shape, np.int32))


def test_what_a_pose_uncovers_is_lighter_and_nothing_else():
    block, plate = (
        _fine(*box((-0.08, 0.0, -0.05), (-0.01, 0.05, 0.05))),
        _fine(*box((-0.08, 0.053, -0.05), (-0.01, 0.06, 0.05))),
    )
    parts = [(V, meshops.vertex_normals(V, F), F, np.full((len(V), 1), k), np.ones((len(V), 1)))
             for k, (V, F) in enumerate((block, plate))]  # fmt: skip
    still, lifted = np.tile(np.eye(4), (2, 1, 1)), np.tile(np.eye(4), (2, 1, 1))
    lifted[1, 1, 3] = 0.15
    assert max(more.max() for more in shade.freed(parts, [still])) < 1e-6
    more, _ = shade.freed(parts, [still, lifted])
    V = block[0]
    top = (V[:, 1] > 0.0499) & (np.abs(V[:, 0] + 0.045) < 0.02) & (np.abs(V[:, 2]) < 0.03)
    bottom = V[:, 1] < 1e-6
    assert more[top].min() > 0.2 and more[bottom].max() < 0.02


@pytest.fixture(scope="module")
def built(m):
    body = lattice.load()
    return m, body.grid, shade.density(body.label > 0)


def test_no_lines_through_sheets(built):
    m, grid, density = built
    sid = {i.cell: i.structure.id for i in m.instances}
    codes = {s: k for k, s in enumerate(sorted(set(sid.values())))}
    layers = list(m.layers.values())
    offsets = np.cumsum([0] + [len(layer.V) for layer in layers[:-1]])
    V = np.concatenate([layer.V for layer in layers]).astype(np.float64)
    N = np.concatenate([layer.N for layer in layers]).astype(np.float64)
    F = np.concatenate([layer.F.astype(np.int64) + o for layer, o in zip(layers, offsets)])
    code = np.concatenate([[codes[sid[int(c)]] for c in layer.cell] for layer in layers]).astype(np.int64)
    ao = np.concatenate([layer.occlusion for layer in layers]).astype(np.float64)
    seen = rays.seen(V, F, step=0.002)
    points, face, _ = shade._samples(V, F[seen])
    owner = code[F[seen][face, 0]]
    area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2
    shares = {}
    for name in SHEETS:
        mine = code == codes[name]
        alone = np.ones(len(V))
        alone[mine] = shade.occlusion(V[mine], N[mine], density, grid) ** model.AO_GAMMA
        line = np.clip((1 - ao / np.maximum(alone, 1e-9)) / model.BORDER_STRENGTH, 0, 1)
        faces = np.flatnonzero(seen & mine[F[:, 0]])
        away = faces[cKDTree(points[owner != codes[name]]).query(V[F[faces]].mean(1))[0] > AWAY]
        dark = line[F[away]].mean(1) > DARK
        shares[name] = area[away][dark].sum() / area[away].sum()
    assert all(shares[name] <= limit for name, limit in SHEETS.items()), shares
